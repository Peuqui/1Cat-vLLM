// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash sparse-MLA block in absorbed (latent) form. The model is NoPE:
// there is no rotary part, so the cached latent serves as key and as value (`K == V`).
//
//   q_a      = rms_norm(q_a_proj(x))                              [T, q_lora]
//   kv_c     = rms_norm(kv_a_proj(x))                             [T, latent]  (the cached row)
//   q_latent = q_b_proj(q_a)[t, h, :nope] @ uk[h]                 [T, H, latent]
//   o_latent = softmax(q_latent . kv_c[topk] * scale) @ kv_c[topk]
//   out      = o_proj(o_latent[t, h] @ uv[h])                     [T, hidden]
//
// The top-k lists come from the indexer; this block takes them as input.

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16HeadBatchedDesc, OnecatMlaAttnDesc,
    OnecatPagedLatentWriteDesc, OnecatRmsNormDesc, OnecatStream, Session,
};
use onecat_plan::ModelConfig;
use onecat_weights::WeightArena;

use super::{Glm5Exec, Glm5Workspace};
use crate::LinearWeight;

/// Scratch of the split-K decode attention (at most 8 tokens: 4096 slots of m, l and a FP32 row).
const ATTN_WORKSPACE_BYTES: usize = 4096 * (512 * 4 + 2 * 4) + 512;

/// Model-level numbers of one MLA layer, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5MlaSpec {
    pub hidden_size: i32,
    pub num_heads: i32,
    pub q_lora_rank: i32,
    pub latent: i32,
    pub nope: i32,
    pub v_head_dim: i32,
    pub rms_eps: f32,
}

impl Glm5MlaSpec {
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        Self {
            hidden_size: cfg.hidden_size as i32,
            num_heads: cfg.num_attention_heads as i32,
            q_lora_rank: cfg.mla_q_lora_rank as i32,
            latent: cfg.mla_kv_lora_rank as i32,
            nope: cfg.mla_qk_nope_head_dim as i32,
            v_head_dim: cfg.mla_v_head_dim as i32,
            rms_eps: cfg.rms_norm_eps,
        }
    }

    /// Without a rotary part the query width is the `nope` width.
    pub fn softmax_scale(&self) -> f32 {
        (self.nope as f32).powf(-0.5)
    }
}

/// Paged latent cache of one MLA layer: `[num_blocks, block_size, latent]` FP16.
pub struct Glm5MlaCache {
    latent: DeviceBuffer,
    pub block_size: i32,
    pub num_blocks: i32,
}

impl Glm5MlaCache {
    pub fn new(
        sess: &Session,
        spec: &Glm5MlaSpec,
        block_size: i32,
        num_blocks: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let bytes = num_blocks as usize * block_size as usize * spec.latent as usize * 2;
        Ok(Self {
            latent: sess.alloc_zeroed(bytes, stream)?,
            block_size,
            num_blocks,
        })
    }
}

/// The tokens of one step. All pointers are `i32` on the device: `block_table`
/// `[num_seqs, max_blocks_per_seq]`, `token_to_seq` and `positions` `[num_tokens]`, and
/// `topk_indices` `[num_tokens, topk]` (visible positions; entries below 0 or beyond the token's
/// position are skipped).
#[derive(Debug, Clone, Copy)]
pub struct Glm5MlaBatch {
    pub block_table: DevicePtr,
    pub token_to_seq: DevicePtr,
    pub positions: DevicePtr,
    pub topk_indices: DevicePtr,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
    pub topk: i32,
}

/// Per-step activations of the MLA block, sized for `max_tokens`.
pub struct Glm5MlaScratch {
    max_tokens: i32,
    q_a: DeviceBuffer,
    q_a_normed: DeviceBuffer,
    kv_c: DeviceBuffer,
    q: DeviceBuffer,
    q_latent: DeviceBuffer,
    o_latent: DeviceBuffer,
    o_heads: DeviceBuffer,
    attn_workspace: DeviceBuffer,
}

impl Glm5MlaScratch {
    pub fn new(sess: &Session, spec: &Glm5MlaSpec, max_tokens: i32) -> Result<Self> {
        let t = max_tokens as usize;
        let heads = spec.num_heads as usize;
        let (latent, nope) = (spec.latent as usize, spec.nope as usize);
        let v = spec.v_head_dim as usize;
        Ok(Self {
            max_tokens,
            q_a: sess.alloc_buffer(t * spec.q_lora_rank as usize * 2)?,
            q_a_normed: sess.alloc_buffer(t * spec.q_lora_rank as usize * 2)?,
            kv_c: sess.alloc_buffer(t * latent * 2)?,
            q: sess.alloc_buffer(t * heads * nope * 2)?,
            q_latent: sess.alloc_buffer(t * heads * latent * 2)?,
            o_latent: sess.alloc_buffer(t * heads * latent * 2)?,
            o_heads: sess.alloc_buffer(t * heads * v * 2)?,
            attn_workspace: sess.alloc_buffer(ATTN_WORKSPACE_BYTES)?,
        })
    }
}

/// Weights of `layers.{l}.self_attn` (a sparse-MLA layer) bound into the arena. The indexer
/// tensors of the same prefix belong to the indexer block.
pub struct Glm5MlaLayer {
    spec: Glm5MlaSpec,
    q_a_proj: LinearWeight,
    q_b_proj: LinearWeight,
    kv_a_proj: LinearWeight,
    o_proj: LinearWeight,
    q_a_norm: DevicePtr,
    kv_a_norm: DevicePtr,
    /// `[heads, nope, latent]`.
    uk: DevicePtr,
    /// `[heads, latent, v]`.
    uv: DevicePtr,
}

impl Glm5MlaLayer {
    /// Binds layer `layer` from `arena`; the tensors are those `pack_glm5_stage` writes.
    pub fn resolve(arena: &WeightArena, spec: &Glm5MlaSpec, layer: usize) -> Result<Self> {
        let attn = format!("layers.{layer}.self_attn");
        let linear = |name: &str, n: i32, k: i32| -> Result<LinearWeight> {
            let weight = LinearWeight::resolve(arena, &format!("{attn}.{name}"))?;
            if (weight.out_features(), weight.in_features()) != (n, k) {
                bail!(
                    "'{attn}.{name}' is [{}, {}], expected [{n}, {k}]",
                    weight.out_features(),
                    weight.in_features()
                );
            }
            Ok(weight)
        };
        let tensor = |name: &str, shape: &[i64]| -> Result<DevicePtr> {
            let (meta, ptr) = arena.get(&format!("{attn}.{name}"))?;
            if meta.shape != shape {
                bail!(
                    "'{attn}.{name}' has shape {:?}, expected {shape:?}",
                    meta.shape
                );
            }
            Ok(DevicePtr::from_raw(ptr))
        };
        let heads = i64::from(spec.num_heads);
        let (latent, nope, v) = (
            i64::from(spec.latent),
            i64::from(spec.nope),
            i64::from(spec.v_head_dim),
        );
        Ok(Self {
            spec: *spec,
            q_a_proj: linear("q_a_proj", spec.q_lora_rank, spec.hidden_size)?,
            q_b_proj: linear("q_b_proj", spec.num_heads * spec.nope, spec.q_lora_rank)?,
            kv_a_proj: linear("kv_a_proj_with_mqa", spec.latent, spec.hidden_size)?,
            o_proj: linear("o_proj", spec.hidden_size, spec.num_heads * spec.v_head_dim)?,
            q_a_norm: tensor("q_a_layernorm.weight", &[i64::from(spec.q_lora_rank)])?,
            kv_a_norm: tensor("kv_a_layernorm.weight", &[latent])?,
            uk: tensor("kv_b_proj_uk.weight", &[heads, nope, latent])?,
            uv: tensor("kv_b_proj_uv.weight", &[heads, latent, v])?,
        })
    }

    /// `out = o_proj(attention(...))` for `x`, `out` of `[num_tokens, hidden]` FP16. Writes the
    /// tokens' latent rows into `cache` first, so a token sees itself and its predecessors.
    pub fn forward(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5MlaScratch,
        cache: &Glm5MlaCache,
        batch: &Glm5MlaBatch,
        x: DevicePtr,
        out: DeviceMutPtr,
    ) -> Result<()> {
        let Glm5Exec {
            sess,
            workspace,
            stream,
        } = *exec;
        let num_tokens = batch.num_tokens;
        if num_tokens > scratch.max_tokens {
            bail!(
                "{num_tokens} tokens exceed the MLA scratch of {}",
                scratch.max_tokens
            );
        }
        self.project(exec, scratch, x, num_tokens)?;
        self.write_latent(scratch, cache, batch, stream)?;
        self.attend(sess, scratch, cache, batch, stream)?;
        self.o_proj.forward(
            sess,
            scratch.o_heads.as_ptr(),
            out.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            Glm5Workspace::BYTES,
            stream,
        )
    }

    /// Low-rank query, the cached latent row and the query in latent space.
    fn project(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5MlaScratch,
        x: DevicePtr,
        num_tokens: i32,
    ) -> Result<()> {
        let Glm5Exec {
            sess,
            workspace,
            stream,
        } = *exec;
        let spec = &self.spec;
        let ws = workspace.ptr();
        let rms = |input: &DeviceBuffer, weight: DevicePtr, output: &DeviceBuffer, width: i32| {
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: input.as_ptr(),
                    weight: weight.as_ptr(),
                    output: output.as_mut_ptr(),
                    num_tokens,
                    hidden_size: width,
                    eps: spec.rms_eps,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )
        };
        self.q_a_proj.forward(
            sess,
            x.as_ptr(),
            scratch.q_a.as_mut_ptr(),
            num_tokens,
            ws.as_mut_ptr(),
            Glm5Workspace::BYTES,
            stream,
        )?;
        rms(
            &scratch.q_a,
            self.q_a_norm,
            &scratch.q_a_normed,
            spec.q_lora_rank,
        )?;
        self.kv_a_proj.forward(
            sess,
            x.as_ptr(),
            scratch.kv_c.as_mut_ptr(),
            num_tokens,
            ws.as_mut_ptr(),
            Glm5Workspace::BYTES,
            stream,
        )?;
        rms(&scratch.kv_c, self.kv_a_norm, &scratch.kv_c, spec.latent)?;
        self.q_b_proj.forward(
            sess,
            scratch.q_a_normed.as_ptr(),
            scratch.q.as_mut_ptr(),
            num_tokens,
            ws.as_mut_ptr(),
            Glm5Workspace::BYTES,
            stream,
        )?;
        ops_linear::gemm_fp16_head_batched(
            sess,
            &OnecatGemmFp16HeadBatchedDesc {
                x: scratch.q.as_ptr(),
                w: self.uk.as_ptr(),
                out: scratch.q_latent.as_mut_ptr(),
                m: num_tokens,
                heads: spec.num_heads,
                k: spec.nope,
                n: spec.latent,
            },
            stream,
        )
    }

    fn write_latent(
        &self,
        scratch: &Glm5MlaScratch,
        cache: &Glm5MlaCache,
        batch: &Glm5MlaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mla::attn_paged_latent_write_fp16(
            &OnecatPagedLatentWriteDesc {
                src_fp16: scratch.kv_c.as_ptr(),
                kv_cache_fp16: cache.latent.as_mut_ptr(),
                block_table: batch.block_table.as_ptr().cast(),
                token_to_seq: batch.token_to_seq.as_ptr().cast(),
                positions: batch.positions.as_ptr().cast(),
                num_tokens: batch.num_tokens,
                max_blocks_per_seq: batch.max_blocks_per_seq,
                block_size: cache.block_size,
                ratio: 1,
                dim: self.spec.latent,
            },
            stream,
        )
    }

    /// Latent attention over the top-k rows, then the value projection of every head.
    fn attend(
        &self,
        sess: &Session,
        scratch: &Glm5MlaScratch,
        cache: &Glm5MlaCache,
        batch: &Glm5MlaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        let spec = &self.spec;
        ops_mla::attn_mla_latent_fp16(
            sess,
            &OnecatMlaAttnDesc {
                q_fp16: scratch.q_latent.as_ptr(),
                comp_cache_fp16: cache.latent.as_ptr(),
                block_table: batch.block_table.as_ptr().cast(),
                token_to_seq: batch.token_to_seq.as_ptr().cast(),
                positions: batch.positions.as_ptr().cast(),
                topk_indices: batch.topk_indices.as_ptr().cast(),
                out_fp16: scratch.o_latent.as_mut_ptr(),
                workspace: scratch.attn_workspace.as_mut_ptr(),
                workspace_bytes: scratch.attn_workspace.len(),
                num_tokens: batch.num_tokens,
                num_q_heads: spec.num_heads,
                head_dim: spec.latent,
                max_blocks_per_seq: batch.max_blocks_per_seq,
                block_size: cache.block_size,
                ratio: 1,
                window_size: 0,
                topk: batch.topk,
                softmax_scale: spec.softmax_scale(),
                ..Default::default()
            },
            stream,
        )?;
        ops_linear::gemm_fp16_head_batched(
            sess,
            &OnecatGemmFp16HeadBatchedDesc {
                x: scratch.o_latent.as_ptr(),
                w: self.uv.as_ptr(),
                out: scratch.o_heads.as_mut_ptr(),
                m: batch.num_tokens,
                heads: spec.num_heads,
                k: spec.latent,
                n: spec.v_head_dim,
            },
            stream,
        )
    }
}
