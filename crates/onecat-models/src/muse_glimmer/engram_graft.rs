// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Layer-1 Engram Graft GPU state for `MuseGlimmerRank`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::path::Path;
use std::ptr;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, OnecatGemmFp16Desc, OnecatNgramSparseGateDesc, OnecatRmsNormDesc,
    OnecatStream, Session,
};
use onecat_plan::EngramGraftConfig;
use onecat_weights::{
    SafetensorsSource, SourceDtype, WeightSource, bf16_to_fp16_vec, f32_to_fp16_vec,
};
use serde_json::Value;
use tracing::info;

use crate::StepInput;

use super::engram_graft_host::{
    EngramGraftSlotState, load_recipient_id_to_bytes, load_shared_engram_graft_host,
};

pub(super) struct MuseGlimmerEngramGraft {
    alpha: f32,
    gamma: f32,
    gate_bias: f32,
    tau: f32,
    eps: f32,
    d_engram: i32,
    d_model: i32,
    norm_e: DeviceBuffer,
    w_key: DeviceBuffer,
    w_val: DeviceBuffer,
    norm_h: DeviceBuffer,
    norm_k: DeviceBuffer,
    max_tokens: usize,
    d_e_raw: DeviceBuffer,
    d_valid: DeviceBuffer,
    d_e_norm: DeviceBuffer,
    d_k_proj: DeviceBuffer,
    d_v_proj: DeviceBuffer,
    h_e_fp16: Vec<u16>,
    h_valid: Vec<u8>,
    slots: EngramGraftSlotState,
}

pub(super) fn validate_hidden_size(configured: usize, packed: usize) -> Result<()> {
    ensure!(
        configured > 0 && configured == packed && i32::try_from(configured).is_ok(),
        "--engram-graft requires a valid hidden_size matching the pack (model {configured}, pack {packed})"
    );
    Ok(())
}

impl MuseGlimmerEngramGraft {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        sess: &Session,
        cfg: &EngramGraftConfig,
        model_dir: &Path,
        pack_dir: &Path,
        bos_id: i32,
        hidden_size: usize,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let d_engram = EngramGraftConfig::WIDTH as i32;
        let d_model = i32::try_from(hidden_size)?;
        let cap = max_tokens.max(1);
        let src = SafetensorsSource::open(&cfg.adapter_path).with_context(|| {
            format!(
                "opening Engram graft adapter {}",
                cfg.adapter_path.display()
            )
        })?;
        // Reject an incompatible recipient before any adapter upload.
        for name in [
            "layer1.engram_graft.w_key.weight",
            "layer1.engram_graft.w_val.weight",
        ] {
            let meta = src
                .meta(name)
                .with_context(|| format!("engram graft tensor '{name}' missing"))?;
            ensure!(
                meta.shape == [hidden_size, EngramGraftConfig::WIDTH],
                "engram graft tensor '{name}' shape {:?} incompatible with model hidden_size {hidden_size} and donor width {d_engram}",
                meta.shape
            );
        }
        let norm_e = upload_fp16(
            sess,
            &read_fp16_tensor(
                &src,
                "layer1.engram_graft.norm_e.weight",
                &[d_engram as usize],
            )?,
            stream,
        )?;
        let w_key = upload_fp16(
            sess,
            &read_fp16_tensor(
                &src,
                "layer1.engram_graft.w_key.weight",
                &[d_model as usize, d_engram as usize],
            )?,
            stream,
        )?;
        let w_val = upload_fp16(
            sess,
            &read_fp16_tensor(
                &src,
                "layer1.engram_graft.w_val.weight",
                &[d_model as usize, d_engram as usize],
            )?,
            stream,
        )?;
        let norm_h = upload_fp16(
            sess,
            &read_fp16_tensor(
                &src,
                "layer1.engram_graft.norm_h.weight",
                &[d_model as usize],
            )?,
            stream,
        )?;
        let norm_k = upload_fp16(
            sess,
            &read_fp16_tensor(
                &src,
                "layer1.engram_graft.norm_k.weight",
                &[d_model as usize],
            )?,
            stream,
        )?;
        let gate_bias = read_scalar_f32(&src, "layer1.engram_graft.gate_bias").unwrap_or(0.0);
        let gamma = read_scalar_f32(&src, "layer1.engram_graft.gamma").unwrap_or(1.0);
        let tau = calibrated_tau(&src, &cfg.adapter_path);
        let tok_path = [
            model_dir.join("tokenizer.json"),
            pack_dir.join("tokenizer.json"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| anyhow!("tokenizer.json not found in model_dir or pack_dir"))?;
        let id2b = Arc::new(load_recipient_id_to_bytes(&tok_path)?);
        let host = load_shared_engram_graft_host(&cfg.tables_dir)?;
        let d_e_raw = sess.alloc_buffer(cap * d_engram as usize * 2)?;
        let d_valid = sess.alloc_buffer(cap)?;
        let d_e_norm = sess.alloc_buffer(cap * d_engram as usize * 2)?;
        let d_k_proj = sess.alloc_buffer(cap * d_model as usize * 2)?;
        let d_v_proj = sess.alloc_buffer(cap * d_model as usize * 2)?;
        info!(
            adapter = %cfg.adapter_path.display(),
            alpha = cfg.alpha,
            tau,
            gamma,
            gate_bias,
            "MuseGlimmer Engram graft loaded"
        );
        Ok(Self {
            alpha: cfg.alpha,
            gamma,
            gate_bias,
            tau,
            eps: 1e-5,
            d_engram,
            d_model,
            norm_e,
            w_key,
            w_val,
            norm_h,
            norm_k,
            max_tokens: cap,
            d_e_raw,
            d_valid,
            d_e_norm,
            d_k_proj,
            d_v_proj,
            h_e_fp16: vec![0u16; cap * d_engram as usize],
            h_valid: vec![0u8; cap],
            slots: EngramGraftSlotState::new(host, id2b, bos_id),
        })
    }

    pub(super) fn init_host_slots(&mut self, count: usize) {
        self.slots.init_slots(count);
    }

    pub(super) fn is_active(&self) -> bool {
        self.alpha != 0.0
    }

    pub(super) fn reset_slots(&mut self, slots: &[i32]) {
        self.slots.reset_slots(slots);
    }

    pub(super) fn copy_states(&mut self, copies: &[(i32, i32)]) {
        self.slots.copy_states(copies);
    }

    pub(super) fn save_state_tails(&mut self, saves: &[(i32, i32, i32)]) {
        self.slots.save_state_tails(saves);
    }

    pub(super) fn clear_staging(&mut self, num_tokens: usize, stream: OnecatStream) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        ensure!(
            num_tokens <= self.max_tokens,
            "engram graft clear_staging {num_tokens} > capacity {}",
            self.max_tokens
        );
        ops_mem::memset_async(DeviceMutPtr::from_buf(&self.d_valid), 0, num_tokens, stream)
    }

    pub(super) fn stage_step_and_upload(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = input.num_tokens.max(0) as usize;
        self.stage_step_and_upload_padded(input, n, stream)
    }

    pub(super) fn stage_step_and_upload_padded(
        &mut self,
        input: &StepInput,
        padded_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.is_active() {
            return Ok(());
        }
        let n = input.num_tokens.max(0) as usize;
        let total = padded_tokens.max(n);
        ensure!(
            total <= self.max_tokens,
            "engram graft step {total} tokens > capacity {}",
            self.max_tokens
        );
        self.ensure_host_capacity(total)?;
        self.slots
            .stage_step(input, &mut self.h_e_fp16, &mut self.h_valid)?;
        for row in n..total {
            self.h_valid[row] = 0;
        }
        self.d_e_raw
            .copy_from_host_slice(&self.h_e_fp16[..total * self.d_engram as usize], stream)?;
        self.d_valid
            .copy_from_host_slice(&self.h_valid[..total], stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_verify_and_upload(
        &mut self,
        state_slots: &[i32],
        token_ids: &[i32],
        actual_b: usize,
        eff_b: usize,
        k1: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.is_active() {
            return Ok(());
        }
        let total = eff_b
            .checked_mul(k1)
            .ok_or_else(|| anyhow!("engram graft verify token count overflow"))?;
        ensure!(
            total <= self.max_tokens,
            "engram graft verify {total} tokens > capacity {}",
            self.max_tokens
        );
        self.ensure_host_capacity(total)?;
        self.slots.stage_verify(
            state_slots,
            token_ids,
            actual_b,
            eff_b,
            k1,
            &mut self.h_e_fp16,
            &mut self.h_valid,
        )?;
        self.d_e_raw
            .copy_from_host_slice(&self.h_e_fp16[..total * self.d_engram as usize], stream)?;
        self.d_valid
            .copy_from_host_slice(&self.h_valid[..total], stream)?;
        Ok(())
    }

    pub(super) fn commit_verify_sync(&mut self, accept_indices: &[i32]) {
        self.slots.commit_verify_sync(accept_indices);
    }

    pub(super) fn apply_layer1_graft(
        &self,
        sess: &Session,
        d_residual: &DeviceBuffer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.is_active() || num_tokens <= 0 {
            return Ok(());
        }
        ensure!(
            (num_tokens as usize) <= self.max_tokens,
            "engram graft apply {num_tokens} tokens > capacity {}",
            self.max_tokens
        );
        ops_norm::rms_norm_fp16(
            &OnecatRmsNormDesc {
                input: self.d_e_raw.as_ptr(),
                weight: self.norm_e.as_ptr(),
                output: self.d_e_norm.as_mut_ptr(),
                num_tokens,
                hidden_size: self.d_engram,
                eps: self.eps,
                gemma_style: false,
                ..Default::default()
            },
            stream,
        )?;
        for (w, out) in [(&self.w_key, &self.d_k_proj), (&self.w_val, &self.d_v_proj)] {
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: self.d_e_norm.as_ptr(),
                    b: w.as_ptr(),
                    bias: ptr::null(),
                    c: out.as_mut_ptr(),
                    m: num_tokens,
                    n: self.d_model,
                    k: self.d_engram,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                    row_invariant: false,
                },
                stream,
            )?;
        }
        ops_norm::ngram_sparse_gate_add_fp16(
            &OnecatNgramSparseGateDesc {
                hidden_inout: d_residual.as_mut_ptr(),
                k_proj: self.d_k_proj.as_ptr(),
                v_proj: self.d_v_proj.as_ptr(),
                norm_h_w: self.norm_h.as_ptr(),
                norm_k_w: self.norm_k.as_ptr(),
                valid_mask: self.d_valid.as_ptr() as *const u8,
                num_tokens,
                hidden_size: self.d_model,
                eps: self.eps,
                gate_bias: self.gate_bias,
                tau: self.tau,
                scale: self.alpha * self.gamma,
            },
            stream,
        )
    }

    fn ensure_host_capacity(&mut self, rows: usize) -> Result<()> {
        let need_e = rows
            .checked_mul(self.d_engram as usize)
            .ok_or_else(|| anyhow!("engram graft host capacity overflow"))?;
        if self.h_e_fp16.len() < need_e {
            self.h_e_fp16.resize(need_e, 0);
        }
        if self.h_valid.len() < rows {
            self.h_valid.resize(rows, 0);
        }
        Ok(())
    }
}

fn upload_fp16(sess: &Session, host: &[u16], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(host.len() * 2)?;
    buf.copy_from_host_slice(host, stream)?;
    Ok(buf)
}

fn bytes_to_u16(raw: &[u8]) -> Result<Vec<u16>> {
    ensure!(
        raw.len().is_multiple_of(2),
        "FP16 byte length {} is odd",
        raw.len()
    );
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn read_fp16_tensor(src: &SafetensorsSource, name: &str, expected: &[usize]) -> Result<Vec<u16>> {
    let meta = src
        .meta(name)
        .ok_or_else(|| anyhow!("engram graft tensor '{name}' missing"))?;
    ensure!(
        meta.shape == expected,
        "engram graft tensor '{name}' shape {:?} != expected {expected:?}",
        meta.shape
    );
    let mut raw = vec![0u8; meta.byte_len];
    src.read_tensor_bytes(name, &mut raw)?;
    match meta.dtype {
        SourceDtype::F16 => bytes_to_u16(&raw),
        SourceDtype::Bf16 => bytes_to_u16(&bf16_to_fp16_vec(&raw)?),
        SourceDtype::F32 => bytes_to_u16(&f32_to_fp16_vec(&raw)?),
        other => bail!("engram graft tensor '{name}' unsupported dtype {other:?}"),
    }
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as f32;
    if exp == 0 {
        sign * (mant / 1024.0) * 2f32.powi(-14)
    } else if exp == 31 {
        if mant == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + mant / 1024.0) * 2f32.powi(exp - 15)
    }
}

fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn read_scalar_f32(src: &SafetensorsSource, name: &str) -> Option<f32> {
    let meta = src.meta(name)?;
    if !meta.shape.is_empty() && meta.shape != [1] {
        return None;
    }
    let mut raw = vec![0u8; meta.byte_len];
    src.read_tensor_bytes(name, &mut raw).ok()?;
    match meta.dtype {
        SourceDtype::F32 if raw.len() == 4 => {
            Some(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
        }
        SourceDtype::Bf16 if raw.len() == 2 => {
            Some(bf16_bits_to_f32(u16::from_le_bytes([raw[0], raw[1]])))
        }
        SourceDtype::F16 if raw.len() == 2 => {
            Some(f16_bits_to_f32(u16::from_le_bytes([raw[0], raw[1]])))
        }
        _ => None,
    }
}

fn calibrated_tau(src: &SafetensorsSource, adapter_path: &Path) -> f32 {
    if let Some(v) = src
        .metadata()
        .get("calibrated_tau")
        .and_then(|s| s.trim().parse::<f32>().ok())
    {
        return v;
    }
    if let Some(parent) = adapter_path.parent() {
        let cfg_path = parent.join("config.json");
        if cfg_path.is_file()
            && let Ok(text) = std::fs::read_to_string(&cfg_path)
            && let Ok(root) = serde_json::from_str::<Value>(&text)
            && let Some(v) = root.get("calibrated_tau").and_then(Value::as_f64)
        {
            return v as f32;
        }
    }
    0.40
}
