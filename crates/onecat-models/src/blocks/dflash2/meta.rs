// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The metadata tensor of a DFlash2 drafter and what the sizes of its engine follow from.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatStream};
use onecat_plan::KvCodecKind;
use onecat_weights::WeightArena;

use super::{DFLASH2_LEGACY_META_LEN, DFLASH2_MAX_TARGETS, df_kv_bytes_per_block};

/// Returns `true` when `arena` contains packed DFlash2 weights (`dflash2.meta` or `dflash2.config_meta`
/// alongside `dflash2.fc.*`).
#[inline]
pub fn has_dflash2_weights(arena: &WeightArena) -> bool {
    (arena.has("dflash2.meta") || arena.has("dflash2.config_meta"))
        && (arena.has("dflash2.fc.weight")
            || arena.has("dflash2.fc.weight_packed")
            || arena.has("dflash2.fc.qweight"))
}

/// Reads and parses `dflash2.meta` (or legacy `dflash2.config_meta`) from `WeightArena`.
/// Returns `Ok(None)` when no DFlash2 weights are packed in the checkpoint.
pub fn detect_dflash2_meta(
    arena: &WeightArena,
    stream: OnecatStream,
) -> Result<Option<DFlash2Meta>> {
    if !has_dflash2_weights(arena) {
        return Ok(None);
    }
    let Some((meta_desc, meta_ptr)) = arena
        .get_opt("dflash2.meta")
        .or_else(|| arena.get_opt("dflash2.config_meta"))
    else {
        return Ok(None);
    };
    let meta_len = meta_desc.shape.first().copied().unwrap_or(0) as usize;
    if meta_len < DFLASH2_LEGACY_META_LEN {
        bail!(
            "dflash2 metadata tensor too short: got {meta_len} i32s, need >= {DFLASH2_LEGACY_META_LEN}"
        );
    }
    let raw = ops_mem::read_device_vec::<i32>(DevicePtr::from_raw(meta_ptr), meta_len, stream)?;
    parse_dflash2_meta_slice(&raw).map(Some)
}

/// Parses a raw `i32` metadata slice (20-element legacy or 22-element v2.2.1 layout).
pub fn parse_dflash2_meta_slice(raw: &[i32]) -> Result<DFlash2Meta> {
    if raw.len() < DFLASH2_LEGACY_META_LEN {
        bail!(
            "dflash2 metadata slice too short: got {}, need >= {DFLASH2_LEGACY_META_LEN}",
            raw.len()
        );
    }
    let num_layers = raw[0] as usize;
    let hidden_size = raw[1];
    let intermediate_size = raw[2] as usize;
    let num_attention_heads = raw[3] as usize;
    let num_key_value_heads = raw[4] as usize;
    let head_dim = raw[5];
    let block_size = (raw[6] as usize).max(2);
    let mask_token_id = raw[7];
    let conv_taps = raw[8].max(1);
    let conv_group_size = raw[9].max(1);
    let sliding_window = raw[10].max(0);
    let num_targets = (raw[11] as usize).clamp(1, DFLASH2_MAX_TARGETS);
    if num_layers == 0 || hidden_size <= 0 || head_dim <= 0 || num_attention_heads == 0 {
        bail!(
            "invalid dflash2 metadata dims: layers={num_layers}, hidden={hidden_size}, heads={num_attention_heads}, head_dim={head_dim}"
        );
    }
    let mut target_layer_ids = Vec::with_capacity(num_targets);
    for &id in raw.iter().skip(12).take(num_targets) {
        if id < 0 {
            bail!("invalid negative target_layer_id {id} in dflash2 metadata");
        }
        target_layer_ids.push(id as usize);
    }
    // Legacy 20-element Qwen4 packs default to `is_causal = true`; v2.2.1 packs encode raw[20].
    let is_causal = raw.get(20).copied().unwrap_or(1) != 0;
    let rope_theta = raw
        .get(21)
        .copied()
        .filter(|&bits| bits != 0)
        .map(|bits| f32::from_bits(bits as u32) as f64)
        .filter(|t| t.is_finite() && *t > 0.0);

    Ok(DFlash2Meta {
        num_layers,
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        block_size,
        mask_token_id,
        conv_taps,
        conv_group_size,
        sliding_window,
        target_layer_ids,
        is_causal,
        rope_theta,
    })
}

/// Parsed DFlash2 architectural metadata loaded from `dflash2.meta` (or legacy `dflash2.config_meta`).
#[derive(Debug, Clone)]
pub struct DFlash2Meta {
    pub num_layers: usize,
    pub hidden_size: i32,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: i32,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub conv_taps: i32,
    pub conv_group_size: i32,
    pub sliding_window: i32,
    /// 0-based target decoder layer indices whose outputs are tapped (`len <= 8`).
    pub target_layer_ids: Vec<usize>,
    /// Whether draft self-attention over `[ctx_kv | query_block]` is causal (`true` for Qwen4,
    /// `false` for bidirectional DFlash2 such as `Qwen3.8-27B-DFlash2`).
    pub is_causal: bool,
    /// Optional explicit RoPE base frequency; `None` inherits the host model's `rope_theta`.
    pub rope_theta: Option<f64>,
}

impl DFlash2Meta {
    /// Maximum number of speculative draft tokens per round (`block_size - 1`, >= 1).
    #[inline]
    pub fn max_steps(&self) -> usize {
        self.block_size.saturating_sub(1).max(1)
    }

    /// DFlash2 KV cache bytes consumed per physical KV block across all draft layers.
    #[inline]
    pub fn kv_bytes_per_block(
        &self,
        tp_size: usize,
        block_size: usize,
        kv_codec: KvCodecKind,
    ) -> usize {
        let eff_codec = onecat_plan::resolve_dflash2_draft_kv_codec(kv_codec, true, false);
        df_kv_bytes_per_block(
            self.num_layers,
            self.num_key_value_heads,
            self.head_dim as usize,
            tp_size,
            block_size,
            eff_codec,
        )
    }

    /// Conservative VRAM estimate for DFlash2 runtime scratch, aux tap buffers, and optional
    /// FP16->INT8 QPN8 packed weights (`has_fp16_weights = false` skips ~2.6 GiB phantom QPN8
    /// charge for NVFP4/FP8 drafters whose projections are never QPN8-repacked), including
    /// `m8_attn_conv`, `m8_mlp_conv`, QPN8 FP16 scales, and `step_io`/slab metadata.
    pub fn estimate_scratch_vram_bytes_ex(
        &self,
        tp_size: usize,
        df_max_batch: usize,
        max_step_tokens: usize,
        has_fp16_weights: bool,
    ) -> usize {
        let tp = tp_size.max(1);
        let h = self.hidden_size as usize;
        let k1 = self.max_steps() + 1;
        let max_df_toks = df_max_batch.max(1) * k1;
        let n_taps = self.target_layer_ids.len().max(1);
        let ctx_chunk_cap = max_step_tokens.clamp(1, 512);
        let inter_local = (self.intermediate_size / tp).max(1);
        let q_dim_local = (self.num_attention_heads / tp).max(1) * (self.head_dim as usize);
        let kv_dim_local = (self.num_key_value_heads / tp).max(1) * (self.head_dim as usize);
        let conv_groups = h / (self.conv_group_size.max(1) as usize);
        let conv_n = 2 * (self.conv_taps.max(1) as usize) * conv_groups;

        // Aux taps (full max_step_tokens) + sub-chunked aux concat & ctx_hidden (<= 512 rows)
        let tap_bytes = n_taps * max_step_tokens * h * 2 + (n_taps + 1) * ctx_chunk_cap * h * 2;
        let kv_tmp_bytes = ctx_chunk_cap.max(max_df_toks) * kv_dim_local * 4
            + max_df_toks * self.num_layers * 2 * kv_dim_local * 2;
        let draft_act_bytes =
            max_df_toks * (h * 12 + q_dim_local * 4 + inter_local * 6 + conv_n * 4);

        // QPN8 packed copies of FP16 DFlash2 projections (~1 B/param codes + 1/64 FP16 scales),
        // including `m8_attn_conv` and `m8_mlp_conv` per layer.
        let qpn8_bytes = if has_fp16_weights {
            let fc_qpn8 = h * (n_taps * h);
            let per_layer_qpn8 = (q_dim_local + 2 * kv_dim_local) * h
                + 2 * kv_dim_local * h
                + h * q_dim_local
                + 2 * conv_n * h
                + 3 * inter_local * h;
            let all_ctx_kv_qpn8 = self.num_layers * 2 * kv_dim_local * h;
            let code_bytes = fc_qpn8 + self.num_layers * per_layer_qpn8 + all_ctx_kv_qpn8;
            code_bytes + code_bytes / 64
        } else {
            0
        };

        // Add 96 MiB alignment / metadata slabs / step_io / graph pool safety margin.
        tap_bytes + kv_tmp_bytes + draft_act_bytes + qpn8_bytes + 96 * 1024 * 1024
    }

    /// Conservative VRAM estimate assuming FP16 DFlash2 linear projections.
    pub fn estimate_scratch_vram_bytes(
        &self,
        tp_size: usize,
        df_max_batch: usize,
        max_step_tokens: usize,
    ) -> usize {
        self.estimate_scratch_vram_bytes_ex(tp_size, df_max_batch, max_step_tokens, true)
    }
}
