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
// The top-k lists come from the layer's indexer (`indexer.rs`), which runs on the same input.

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, DeviceView, OnecatGemmFp16HeadBatchedDesc,
    OnecatMlaLatentInt8Desc, OnecatRmsNormDesc, OnecatStream, Session,
};
use onecat_plan::{
    GlmTpDims, IndexerOwned, MlaScratchSlots, ModelConfig, check_kv_scale_width,
    glm_kv_scale_bytes, glm_kv_value_bytes,
};
use onecat_weights::WeightArena;

use super::indexer::{Int8Rows, store_int8_rows};
use super::kv_copy::{BlockBytes, DevicePairs, copy_block_bytes};
use super::{
    Glm5Exec, Glm5IndexerBatch, Glm5IndexerCache, Glm5IndexerLayer, Glm5IndexerScratch,
    Glm5IndexerSpec, Glm5Workspace,
};
use crate::blocks::scratch_arena::ScratchArena;
use onecat_weights::LinearWeight;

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
    pub indexer: Glm5IndexerSpec,
}

impl Glm5MlaSpec {
    /// The numbers of one rank of a stage of `tp.width` cards: `num_heads` is the rank's share of
    /// the attention heads; the latent KV heads and the indexer's weights stay whole.
    pub fn from_model_config(cfg: &ModelConfig, tp: &GlmTpDims) -> Self {
        Self {
            hidden_size: cfg.hidden_size as i32,
            num_heads: tp.mla_heads as i32,
            q_lora_rank: cfg.mla_q_lora_rank as i32,
            latent: cfg.mla_kv_lora_rank as i32,
            nope: cfg.mla_qk_nope_head_dim as i32,
            v_head_dim: cfg.mla_v_head_dim as i32,
            rms_eps: cfg.rms_norm_eps,
            indexer: Glm5IndexerSpec::from_model_config(cfg),
        }
    }

    /// The MLA geometry the planner sizes the scratch with; the stage's scratch takes it from
    /// `Glm5LayerSpec::scratch_dims`, this is the tests' view of one MLA layer.
    #[cfg(test)]
    pub fn dims(&self) -> onecat_plan::MlaDims {
        onecat_plan::MlaDims {
            heads: self.num_heads as usize,
            q_lora_rank: self.q_lora_rank as usize,
            latent: self.latent as usize,
            nope: self.nope as usize,
            v_head_dim: self.v_head_dim as usize,
        }
    }

    /// Without a rotary part the query width is the `nope` width.
    pub fn softmax_scale(&self) -> f32 {
        (self.nope as f32).powf(-0.5)
    }
}

/// Paged latent cache of one MLA layer, `[num_blocks, block_size, latent]` INT8 with one FP32
/// scale per 64 values (`[num_blocks, block_size, latent / 64]`), and the indexer's pooled-key
/// cache over the same blocks.
pub struct Glm5MlaCache {
    pub(super) latent: DeviceBuffer,
    pub(super) latent_scales: DeviceBuffer,
    pub(super) indexer: Glm5IndexerCache,
    pub block_size: i32,
    pub num_blocks: i32,
    /// Bytes of one block in `latent` and in `latent_scales`.
    pub(super) latent_block_bytes: usize,
    pub(super) latent_scale_block_bytes: usize,
}

impl Glm5MlaCache {
    /// `num_slots` sequence slots keep an indexer ring of `ring_size` tokens each.
    pub fn new(
        sess: &Session,
        spec: &Glm5MlaSpec,
        block_size: i32,
        num_blocks: i32,
        num_slots: i32,
        ring_size: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        let rows = num_blocks as usize * block_size as usize;
        let width = spec.latent as usize;
        check_kv_scale_width("latent", width)?;
        Ok(Self {
            latent: sess.alloc_zeroed(glm_kv_value_bytes(rows, width), stream)?,
            latent_scales: sess.alloc_zeroed(glm_kv_scale_bytes(rows, width), stream)?,
            indexer: Glm5IndexerCache::new(
                sess,
                &spec.indexer,
                block_size,
                num_blocks,
                num_slots,
                ring_size,
                stream,
            )?,
            block_size,
            num_blocks,
            latent_block_bytes: glm_kv_value_bytes(block_size as usize, width),
            latent_scale_block_bytes: glm_kv_scale_bytes(block_size as usize, width),
        })
    }

    /// Copies the blocks of `pairs` in every per-block buffer of the layer: the latent rows and
    /// their scales, the pooled indexer keys and their scales.
    pub(super) fn copy_blocks(&self, pairs: &DevicePairs, stream: OnecatStream) -> Result<()> {
        copy_block_bytes(
            &BlockBytes {
                buffer: &self.latent,
                bytes_per_block: self.latent_block_bytes,
            },
            pairs,
            stream,
        )?;
        copy_block_bytes(
            &BlockBytes {
                buffer: &self.latent_scales,
                bytes_per_block: self.latent_scale_block_bytes,
            },
            pairs,
            stream,
        )?;
        self.indexer.copy_blocks(pairs, stream)
    }
}

/// The tokens of one step. All pointers are `i32` on the device: `block_table`
/// `[num_seqs, max_blocks_per_seq]`, `state_slots` `[num_seqs]` (the indexer ring slot of each
/// sequence), `token_to_seq` and `positions` `[num_tokens]`.
#[derive(Debug, Clone, Copy)]
pub struct Glm5MlaBatch {
    pub block_table: DevicePtr,
    pub state_slots: DevicePtr,
    pub token_to_seq: DevicePtr,
    pub positions: DevicePtr,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
}

impl Glm5MlaBatch {
    fn indexer(&self) -> Glm5IndexerBatch {
        Glm5IndexerBatch {
            block_table: self.block_table,
            state_slots: self.state_slots,
            token_to_seq: self.token_to_seq,
            positions: self.positions,
            num_seqs: self.num_seqs,
            num_tokens: self.num_tokens,
            max_blocks_per_seq: self.max_blocks_per_seq,
        }
    }
}

/// Per-step activations of the MLA block, sized for `max_tokens`.
pub struct Glm5MlaScratch {
    max_tokens: i32,
    q_a: DeviceView,
    q_a_normed: DeviceView,
    pub(super) kv_c: DeviceView,
    q: DeviceView,
    q_latent: DeviceView,
    o_latent: DeviceView,
    o_heads: DeviceView,
    attn_workspace: DeviceView,
    pub(super) indexer: Glm5IndexerScratch,
}

impl Glm5MlaScratch {
    /// The per-head attention output `[tokens, heads * v_head_dim]` FP16 of the last step: what
    /// the tests compare before the output projection sums the heads.
    #[cfg(test)]
    pub(super) fn o_heads(&self) -> DevicePtr {
        self.o_heads.ptr()
    }

    /// Cuts the buffers at `slots` (all zero-sized for a stage without MLA layer); `owned` is what
    /// the indexer's owned-block lists were sized for.
    pub fn from_slots(
        arena: &ScratchArena,
        max_tokens: i32,
        max_pools: i32,
        score_rows: i32,
        owned: IndexerOwned,
        slots: &MlaScratchSlots,
    ) -> Result<Self> {
        Ok(Self {
            max_tokens,
            q_a: arena.view(slots.q_a)?,
            q_a_normed: arena.view(slots.q_a_normed)?,
            kv_c: arena.view(slots.kv_c)?,
            q: arena.view(slots.q)?,
            q_latent: arena.view(slots.q_latent)?,
            o_latent: arena.view(slots.o_latent)?,
            o_heads: arena.view(slots.o_heads)?,
            attn_workspace: arena.view(slots.attn_workspace)?,
            indexer: Glm5IndexerScratch::from_slots(
                arena,
                max_tokens,
                max_pools,
                score_rows,
                owned,
                &slots.indexer,
            )?,
        })
    }
}

/// Weights of `layers.{l}.self_attn` (a sparse-MLA layer) bound into the arena, indexer included.
pub struct Glm5MlaLayer {
    spec: Glm5MlaSpec,
    indexer: Glm5IndexerLayer,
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
        // Every tensor the MLA kernels read through a raw pointer is FP16.
        let tensor = |name: &str, shape: &[i64]| -> Result<DevicePtr> {
            super::hc::bind_tensor(arena, &format!("{attn}.{name}"), super::hc::FP16, shape)
        };
        let heads = i64::from(spec.num_heads);
        let (latent, nope, v) = (
            i64::from(spec.latent),
            i64::from(spec.nope),
            i64::from(spec.v_head_dim),
        );
        Ok(Self {
            spec: *spec,
            indexer: Glm5IndexerLayer::resolve(arena, &spec.indexer, layer)?,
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
    ///
    /// `comm`: the stage's communicator for the indexer's rows, `None` for one card.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5MlaScratch,
        cache: &Glm5MlaCache,
        batch: &Glm5MlaBatch,
        x: DevicePtr,
        out: DeviceMutPtr,
        comm: Option<&Comm>,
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
        self.indexer.select(
            exec,
            &scratch.indexer,
            &cache.indexer,
            &batch.indexer(),
            x,
            scratch.q_a_normed.ptr(),
            comm,
        )?;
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
        let rms = |input: &DeviceView, weight: DevicePtr, output: &DeviceView, width: i32| {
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
        store_int8_rows(
            scratch.kv_c.ptr(),
            &cache.latent,
            &cache.latent_scales,
            &batch.indexer(),
            Int8Rows {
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
        ops_mla::attn_mla_latent_int8(
            sess,
            &OnecatMlaLatentInt8Desc {
                q_fp16: scratch.q_latent.as_ptr(),
                comp_cache_i8: cache.latent.as_ptr(),
                comp_scales_fp32: cache.latent_scales.as_ptr().cast(),
                block_table: batch.block_table.as_ptr().cast(),
                token_to_seq: batch.token_to_seq.as_ptr().cast(),
                positions: batch.positions.as_ptr().cast(),
                topk_indices: scratch.indexer.topk_indices().as_ptr().cast(),
                out_fp16: scratch.o_latent.as_mut_ptr(),
                workspace: scratch.attn_workspace.as_mut_ptr(),
                workspace_bytes: scratch.attn_workspace.len(),
                num_tokens: batch.num_tokens,
                num_q_heads: spec.num_heads,
                head_dim: spec.latent,
                max_blocks_per_seq: batch.max_blocks_per_seq,
                block_size: cache.block_size,
                topk: spec.indexer.row_width(),
                softmax_scale: spec.softmax_scale(),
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
