// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash sparse indexer with pooled keys. It picks, for every token, the
// cached positions the MLA block attends to.
//
//   q       = rotate(wq_b(q_a))                       [T, 32, 128]   (Hadamard-128, 1/sqrt(128))
//   k       = layer_norm(wk(x))                       [T, 128]       (with bias)
//   gate    = compress_gate(x)                        [T, 128]
//   weights = weights_proj(x) / sqrt(128 * 32)        [T, 32]        (FP32)
//
// Every `pool` tokens close a pooled key: per dimension a softmax over `gate + ape[slot]` weights
// the keys of the pool, then the Hadamard rotation (see `onecat_glm_kpool_update_fp16`). Token
// scores are `sum_h weights[h] * relu(q[h] . pooled_key)` over the complete pools; the best
// `topk / pool` pools are expanded to their tokens, followed by the tokens after the last complete
// pool. The pooled keys live in an FP16 paged cache next to the latent cache.

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    DeviceBuffer, DevicePtr, OnecatGemmFp16Desc, OnecatGlmKpoolDesc, OnecatGlmKpoolExpandDesc,
    OnecatHadamard128Desc, OnecatMlaIndexPartialDesc, OnecatMlaTopkCausalDesc,
    OnecatPagedLatentWriteDesc, OnecatStream, OnecatVisionLayerNormDesc, Session,
};
use onecat_plan::{
    INDEXER_SCORES_BUDGET_BYTES, IndexerDims, IndexerScratchBytes, ModelConfig, indexer_row_width,
    indexer_score_rows, indexer_scores_bytes, indexer_scratch_bytes, indexer_topk_pools,
};
use onecat_weights::WeightArena;

use super::Glm5Exec;

/// The checkpoint's `k_norm` is a plain `nn.LayerNorm` with PyTorch's default epsilon; the
/// config carries no key for it.
const K_NORM_EPS: f32 = 1e-6;

/// Model-level numbers of the indexer, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5IndexerSpec {
    pub hidden_size: i32,
    pub q_lora_rank: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    /// Selected tokens (a multiple of `pool`); the pools chosen are `topk / pool`.
    pub topk: i32,
    /// Tokens per pooled key.
    pub pool: i32,
}

impl Glm5IndexerSpec {
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        Self {
            hidden_size: cfg.hidden_size as i32,
            q_lora_rank: cfg.mla_q_lora_rank as i32,
            num_heads: cfg.index_n_heads as i32,
            head_dim: cfg.index_head_dim as i32,
            topk: cfg.index_topk as i32,
            pool: cfg.index_kpool as i32,
        }
    }

    pub fn topk_pools(&self) -> i32 {
        indexer_topk_pools(self.topk as usize, self.pool as usize) as i32
    }

    /// Width of a top-k row: the selected pools plus the tokens after the last complete pool.
    pub fn row_width(&self) -> i32 {
        indexer_row_width(self.topk as usize, self.pool as usize) as i32
    }

    /// Bytes of the pooled keys (FP16) of one cache block of `block_size` tokens.
    pub fn pool_bytes_per_block(&self, block_size: i32) -> usize {
        (block_size / self.pool) as usize * self.head_dim as usize * 2
    }

    /// Pools that fit `max_context` tokens.
    pub fn pools_for(&self, max_context: i32) -> i32 {
        max_context / self.pool
    }

    /// The indexer geometry the planner sizes the scratch with.
    pub fn dims(&self) -> IndexerDims {
        IndexerDims {
            heads: self.num_heads as usize,
            head_dim: self.head_dim as usize,
            topk: self.topk as usize,
            pool: self.pool as usize,
        }
    }

    /// Pools of `max_context` tokens, the rows of them the score buffer holds (at most
    /// `scores_budget_bytes`) and the sizes of all buffers: the one formula the runner and the
    /// planner share.
    pub fn scratch_bytes(
        &self,
        max_tokens: i32,
        max_context: i32,
        scores_budget_bytes: u64,
    ) -> (i32, i32, IndexerScratchBytes) {
        let max_pools = self.pools_for(max_context);
        let rows = indexer_score_rows(max_tokens as usize, max_pools as usize, scores_budget_bytes);
        let scores = indexer_scores_bytes(rows, max_pools as usize);
        let bytes = indexer_scratch_bytes(max_tokens as usize, &self.dims(), scores);
        (max_pools, rows as i32, bytes)
    }
}

/// Pooled-key cache of one layer: the paged pool rows `[num_blocks, block_size / pool, head_dim]`
/// and, per sequence slot, the ring of the latest keys and gates that the next pool needs.
pub struct Glm5IndexerCache {
    pub(super) pools: DeviceBuffer,
    pub(super) ring_k: DeviceBuffer,
    pub(super) ring_gate: DeviceBuffer,
    pub block_size: i32,
    pub ring_size: i32,
}

impl Glm5IndexerCache {
    /// `ring_size` is a multiple of `pool` that covers the pool plus the tokens a step may
    /// speculate (`onecat_plan::indexer_ring_tokens`).
    pub fn new(
        sess: &Session,
        spec: &Glm5IndexerSpec,
        block_size: i32,
        num_blocks: i32,
        num_slots: i32,
        ring_size: i32,
        stream: OnecatStream,
    ) -> Result<Self> {
        if block_size % spec.pool != 0 || ring_size % spec.pool != 0 || ring_size < spec.pool {
            bail!(
                "block size {block_size} and ring size {ring_size} must be multiples of the pool {}",
                spec.pool
            );
        }
        let dim = spec.head_dim as usize;
        let ring_bytes = num_slots as usize * ring_size as usize * dim * 2;
        Ok(Self {
            pools: sess.alloc_zeroed(
                num_blocks as usize * spec.pool_bytes_per_block(block_size),
                stream,
            )?,
            ring_k: sess.alloc_zeroed(ring_bytes, stream)?,
            ring_gate: sess.alloc_zeroed(ring_bytes, stream)?,
            block_size,
            ring_size,
        })
    }
}

/// The tokens of one step. All pointers are `i32` on the device: `block_table`
/// `[num_seqs, max_blocks_per_seq]`, `state_slots` `[num_seqs]` (the ring slot of each
/// sequence), `token_to_seq` and `positions` `[num_tokens]`.
#[derive(Debug, Clone, Copy)]
pub struct Glm5IndexerBatch {
    pub block_table: DevicePtr,
    pub state_slots: DevicePtr,
    pub token_to_seq: DevicePtr,
    pub positions: DevicePtr,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
}

/// Per-step activations of the indexer, sized for `max_tokens` and contexts of `max_pools` pools.
pub struct Glm5IndexerScratch {
    max_tokens: i32,
    max_pools: i32,
    /// Rows the score buffer holds, i.e. the rows `pick` scores per pass.
    pub(super) score_rows: i32,
    q: DeviceBuffer,
    pub(super) q_rotated: DeviceBuffer,
    k: DeviceBuffer,
    k_normed: DeviceBuffer,
    gate: DeviceBuffer,
    pub(super) weights: DeviceBuffer,
    pooled: DeviceBuffer,
    scores: DeviceBuffer,
    pool_topk: DeviceBuffer,
    pub(super) topk: DeviceBuffer,
}

impl Glm5IndexerScratch {
    /// The score buffer takes `INDEXER_SCORES_BUDGET_BYTES`, the share the planner reserved.
    pub fn new(
        sess: &Session,
        spec: &Glm5IndexerSpec,
        max_tokens: i32,
        max_context: i32,
    ) -> Result<Self> {
        Self::with_scores_budget(
            sess,
            spec,
            max_tokens,
            max_context,
            INDEXER_SCORES_BUDGET_BYTES,
        )
    }

    /// Like `new` with an explicit byte budget for the pool scores; `pick` scores that many rows
    /// per pass.
    pub fn with_scores_budget(
        sess: &Session,
        spec: &Glm5IndexerSpec,
        max_tokens: i32,
        max_context: i32,
        scores_budget_bytes: u64,
    ) -> Result<Self> {
        let (max_pools, score_rows, bytes) =
            spec.scratch_bytes(max_tokens, max_context, scores_budget_bytes);
        Self::from_bytes(sess, max_tokens, max_pools, score_rows, &bytes)
    }

    /// Allocates the buffers with the sizes `bytes` gives (all zero, with no pools and no score
    /// rows, for a stage without MLA layer).
    pub fn from_bytes(
        sess: &Session,
        max_tokens: i32,
        max_pools: i32,
        score_rows: i32,
        bytes: &IndexerScratchBytes,
    ) -> Result<Self> {
        Ok(Self {
            max_tokens,
            max_pools,
            score_rows,
            q: sess.alloc_buffer(bytes.q)?,
            q_rotated: sess.alloc_buffer(bytes.q_rotated)?,
            k: sess.alloc_buffer(bytes.k)?,
            k_normed: sess.alloc_buffer(bytes.k_normed)?,
            gate: sess.alloc_buffer(bytes.gate)?,
            weights: sess.alloc_buffer(bytes.weights)?,
            pooled: sess.alloc_buffer(bytes.pooled)?,
            scores: sess.alloc_buffer(bytes.scores)?,
            pool_topk: sess.alloc_buffer(bytes.pool_topk)?,
            topk: sess.alloc_buffer(bytes.topk)?,
        })
    }

    /// Bytes allocated, for the comparison with the planner's formula.
    #[cfg(test)]
    pub(super) fn allocated_bytes(&self) -> usize {
        [
            &self.q,
            &self.q_rotated,
            &self.k,
            &self.k_normed,
            &self.gate,
            &self.weights,
            &self.pooled,
            &self.scores,
            &self.pool_topk,
            &self.topk,
        ]
        .iter()
        .map(|buffer| buffer.len())
        .sum()
    }

    /// The selected positions of the last `select`: `[num_tokens, row_width]` `i32`, -1 where a
    /// slot is empty.
    pub fn topk_indices(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.topk)
    }
}

/// Weights of `layers.{l}.self_attn.indexer` bound into the arena (all FP16).
pub struct Glm5IndexerLayer {
    spec: Glm5IndexerSpec,
    wq_b: DevicePtr,
    wk: DevicePtr,
    weights_proj: DevicePtr,
    k_norm_weight: DevicePtr,
    k_norm_bias: DevicePtr,
    compress_gate: DevicePtr,
    compress_ape: DevicePtr,
}

impl Glm5IndexerLayer {
    /// Binds layer `layer` from `arena`; the tensors are those `pack_glm5_stage` writes.
    pub fn resolve(arena: &WeightArena, spec: &Glm5IndexerSpec, layer: usize) -> Result<Self> {
        let prefix = format!("layers.{layer}.self_attn.indexer");
        let tensor = |name: &str, shape: &[i32]| -> Result<DevicePtr> {
            let (meta, ptr) = arena.get(&format!("{prefix}.{name}"))?;
            let want: Vec<i64> = shape.iter().map(|&d| i64::from(d)).collect();
            if meta.shape != want {
                bail!(
                    "'{prefix}.{name}' has shape {:?}, expected {want:?}",
                    meta.shape
                );
            }
            Ok(DevicePtr::from_raw(ptr))
        };
        let (heads, dim) = (spec.num_heads, spec.head_dim);
        Ok(Self {
            spec: *spec,
            wq_b: tensor("wq_b.weight", &[heads * dim, spec.q_lora_rank])?,
            wk: tensor("wk.weight", &[dim, spec.hidden_size])?,
            weights_proj: tensor("weights_proj.weight", &[heads, spec.hidden_size])?,
            k_norm_weight: tensor("k_norm.weight", &[dim])?,
            k_norm_bias: tensor("k_norm.bias", &[dim])?,
            compress_gate: tensor("index_kpool_compress_gate", &[dim, spec.hidden_size])?,
            compress_ape: tensor("index_kpool_compress_ape", &[spec.pool, dim])?,
        })
    }

    /// Picks the positions of every token of `batch` into `scratch.topk_indices()`. `x` is the
    /// layer input `[num_tokens, hidden]` and `q_a_normed` the normed low-rank query
    /// `[num_tokens, q_lora_rank]`, both FP16. Stores the step's pooled keys in `cache` first, so
    /// a token sees the pool it closes.
    pub fn select(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5IndexerScratch,
        cache: &Glm5IndexerCache,
        batch: &Glm5IndexerBatch,
        x: DevicePtr,
        q_a_normed: DevicePtr,
    ) -> Result<()> {
        let num_tokens = batch.num_tokens;
        if num_tokens > scratch.max_tokens {
            bail!(
                "{num_tokens} tokens exceed the indexer scratch of {}",
                scratch.max_tokens
            );
        }
        self.project(exec, scratch, x, q_a_normed, num_tokens)?;
        self.store_pools(exec.stream, scratch, cache, batch)?;
        pick_topk(exec, &self.spec, scratch, cache, batch)
    }

    fn gemm(&self, sess: &Session, stream: OnecatStream, desc: OnecatGemmFp16Desc) -> Result<()> {
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                accumulate_fp32: true,
                ..desc
            },
            stream,
        )
    }

    /// Query, key, gate and head weights of every token.
    fn project(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5IndexerScratch,
        x: DevicePtr,
        q_a_normed: DevicePtr,
        num_tokens: i32,
    ) -> Result<()> {
        let Glm5Exec { sess, stream, .. } = *exec;
        let spec = &self.spec;
        let (heads, dim) = (spec.num_heads, spec.head_dim);
        let linear =
            |a: DevicePtr, b: DevicePtr, c: &DeviceBuffer, n: i32, k: i32| OnecatGemmFp16Desc {
                a: a.as_ptr(),
                b: b.as_ptr(),
                c: c.as_mut_ptr(),
                m: num_tokens,
                n,
                k,
                alpha: 1.0,
                beta: 0.0,
                ..Default::default()
            };
        self.gemm(
            sess,
            stream,
            linear(
                q_a_normed,
                self.wq_b,
                &scratch.q,
                heads * dim,
                spec.q_lora_rank,
            ),
        )?;
        ops_mla::hadamard128_fp16(
            &OnecatHadamard128Desc {
                input_fp16: scratch.q.as_ptr(),
                output_fp16: scratch.q_rotated.as_mut_ptr(),
                num_rows: num_tokens * heads,
                scale: (dim as f32).powf(-0.5),
            },
            stream,
        )?;
        self.gemm(
            sess,
            stream,
            linear(x, self.wk, &scratch.k, dim, spec.hidden_size),
        )?;
        ops_vision::layernorm_fp16(
            &OnecatVisionLayerNormDesc {
                input: scratch.k.as_ptr(),
                residual_in: std::ptr::null(),
                gamma: self.k_norm_weight.as_ptr(),
                beta: self.k_norm_bias.as_ptr(),
                output: scratch.k_normed.as_mut_ptr(),
                residual_out: std::ptr::null_mut(),
                num_tokens,
                hidden_size: dim,
                eps: K_NORM_EPS,
            },
            stream,
        )?;
        self.gemm(
            sess,
            stream,
            linear(x, self.compress_gate, &scratch.gate, dim, spec.hidden_size),
        )?;
        // The head weights fold in the scale of the logits, `1 / sqrt(head_dim * heads)`.
        self.gemm(
            sess,
            stream,
            OnecatGemmFp16Desc {
                alpha: ((dim * heads) as f32).powf(-0.5),
                out_fp32: true,
                ..linear(
                    x,
                    self.weights_proj,
                    &scratch.weights,
                    heads,
                    spec.hidden_size,
                )
            },
        )
    }

    /// Compresses the pools that close in this step and writes them into the paged cache.
    fn store_pools(
        &self,
        stream: OnecatStream,
        scratch: &Glm5IndexerScratch,
        cache: &Glm5IndexerCache,
        batch: &Glm5IndexerBatch,
    ) -> Result<()> {
        let spec = &self.spec;
        ops_mla::glm_kpool_update_fp16(
            &OnecatGlmKpoolDesc {
                k_fp16: scratch.k_normed.as_ptr(),
                gate_fp16: scratch.gate.as_ptr(),
                ape_fp16: self.compress_ape.as_ptr(),
                positions: batch.positions.as_ptr().cast(),
                token_to_seq: batch.token_to_seq.as_ptr().cast(),
                state_slots: batch.state_slots.as_ptr().cast(),
                ring_k_fp16: cache.ring_k.as_mut_ptr(),
                ring_gate_fp16: cache.ring_gate.as_mut_ptr(),
                pooled_fp16: scratch.pooled.as_mut_ptr(),
                num_tokens: batch.num_tokens,
                pool_size: spec.pool,
                ring_size: cache.ring_size,
            },
            stream,
        )?;
        ops_mla::attn_paged_latent_write_fp16(
            &OnecatPagedLatentWriteDesc {
                src_fp16: scratch.pooled.as_ptr(),
                kv_cache_fp16: cache.pools.as_mut_ptr(),
                block_table: batch.block_table.as_ptr().cast(),
                token_to_seq: batch.token_to_seq.as_ptr().cast(),
                positions: batch.positions.as_ptr().cast(),
                num_tokens: batch.num_tokens,
                max_blocks_per_seq: batch.max_blocks_per_seq,
                block_size: cache.block_size,
                ratio: spec.pool,
                dim: spec.head_dim,
            },
            stream,
        )
    }
}

/// Scores every complete pool, keeps the best ones and expands them to token positions.
///
/// The rows are independent, so they are scored in passes of `scratch.score_rows` through the
/// one score buffer; only the expansion runs once over all rows. This bounds the buffer by the
/// planner's budget instead of `max_tokens x max_context`.
pub(super) fn pick_topk(
    exec: &Glm5Exec,
    spec: &Glm5IndexerSpec,
    scratch: &Glm5IndexerScratch,
    cache: &Glm5IndexerCache,
    batch: &Glm5IndexerBatch,
) -> Result<()> {
    let Glm5Exec { sess, stream, .. } = *exec;
    let page_size_comp = cache.block_size / spec.pool;
    let q_row_bytes = (spec.num_heads * spec.head_dim) as usize * 2;
    let weights_row_bytes = spec.num_heads as usize * 4;
    let pool_topk_row_bytes = spec.topk_pools() as usize * 4;
    let q_rotated = DevicePtr::from_buf(&scratch.q_rotated);
    let weights = DevicePtr::from_buf(&scratch.weights);
    let pool_topk = DevicePtr::from_buf(&scratch.pool_topk);
    let mut first = 0;
    while first < batch.num_tokens {
        let rows = scratch.score_rows.min(batch.num_tokens - first);
        let first_row = first as usize;
        let row_ints = |ptr: DevicePtr| ptr.elem_add::<i32>(first_row).as_ptr().cast();
        let token_to_seq = row_ints(batch.token_to_seq);
        let positions = row_ints(batch.positions);
        ops_mla::attn_mla_index_score_partial(
            sess,
            &OnecatMlaIndexPartialDesc {
                q_idx_fp16: q_rotated.byte_add(first_row * q_row_bytes).as_ptr(),
                k_idx_cache_fp16: cache.pools.as_ptr(),
                q_weights_fp32: weights
                    .byte_add(first_row * weights_row_bytes)
                    .as_ptr()
                    .cast(),
                block_table: batch.block_table.as_ptr().cast(),
                token_to_seq,
                positions,
                out_scores: scratch.scores.as_mut_ptr(),
                num_rows: rows,
                idx_heads: spec.num_heads,
                page_size_comp,
                max_blocks_per_seq: batch.max_blocks_per_seq,
                ratio: spec.pool,
                max_comp_len: scratch.max_pools,
            },
            stream,
        )?;
        ops_mla::attn_mla_index_topk_causal(
            &OnecatMlaTopkCausalDesc {
                scores: scratch.scores.as_ptr(),
                positions,
                out_topk_i32: pool_topk
                    .byte_add(first_row * pool_topk_row_bytes)
                    .as_ptr()
                    .cast_mut()
                    .cast(),
                num_rows: rows,
                ratio: spec.pool,
                max_comp_len: scratch.max_pools,
                max_pages_cap: batch.max_blocks_per_seq * page_size_comp,
                topk: spec.topk_pools(),
            },
            stream,
        )?;
        first += rows;
    }
    ops_mla::glm_kpool_expand_topk(
        &OnecatGlmKpoolExpandDesc {
            pool_topk: scratch.pool_topk.as_ptr().cast(),
            positions: batch.positions.as_ptr().cast(),
            out_topk: scratch.topk.as_mut_ptr().cast(),
            num_rows: batch.num_tokens,
            topk_pools: spec.topk_pools(),
            pool_size: spec.pool,
        },
        stream,
    )
}
