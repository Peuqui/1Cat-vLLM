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
// the keys of the pool, then the Hadamard rotation (see `onecat_pooled_key_update_fp16`). Token
// scores are `sum_h weights[h] * relu(q[h] . pooled_key)` over the complete pools; the best
// `topk / pool` pools are expanded to their tokens, followed by the tokens after the last complete
// pool. The pooled keys live in an INT8 paged cache (one FP32 scale per 64 values) next to the
// latent cache; the scorer is the INT8 kernel in its Mode A, which writes FP16 scores.

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mla as ops_mla;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceBuffer, DevicePtr, DeviceView, OnecatDtype, OnecatGemmFp16Desc,
    OnecatHadamard128Desc, OnecatMlaIndexInt8Desc, OnecatMlaTopkCausalDesc, OnecatMlaTopkLocalDesc,
    OnecatPagedLatentInt8WriteDesc, OnecatPooledKeyDesc, OnecatPooledKeyExpandDesc, OnecatStream,
    OnecatVisionLayerNormDesc, Session,
};
use onecat_plan::{
    IndexerDims, IndexerOwned, IndexerScratchBytes, IndexerScratchSlots, ModelConfig,
    check_kv_scale_width, glm_kv_scale_bytes, glm_kv_value_bytes, indexer_row_width,
    indexer_rows_split, indexer_score_rows, indexer_scores_bytes, indexer_scratch_bytes,
    indexer_topk_pools,
};
use onecat_weights::WeightArena;

use super::Glm5Exec;
use super::kv_copy::{BlockBytes, DevicePairs, copy_block_bytes};
use crate::blocks::scratch_arena::ScratchArena;

/// The reference model builds `k_norm` as a LayerNorm with eps 1e-6; the config carries no key
/// for it.
const K_NORM_EPS: f32 = 1e-6;

/// Score columns one vector of the multi-CTA top-k spans: it reads a row in 16-byte steps.
const SCORES_PER_VECTOR: i32 = 8;

/// Most rows of a pass that the local top-k answers, the decode steps: up to this it can split a
/// row over several CTAs (`kMlaTopkMctaMaxRows`), where the causal top-k runs one CTA per row.
const DECODE_TOPK_MAX_ROWS: i32 = 64;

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

    /// Pooled keys of one cache block of `block_size` tokens.
    pub fn pools_per_block(&self, block_size: i32) -> usize {
        (block_size / self.pool) as usize
    }

    /// Pool columns of a score row for `max_context` tokens: the context's pools, padded so that
    /// every row of the score buffer starts 16-byte aligned, as the multi-CTA top-k needs it. The
    /// padded columns are behind every position and are never ranked.
    pub fn pools_for(&self, max_context: i32) -> i32 {
        (max_context / self.pool + SCORES_PER_VECTOR - 1) / SCORES_PER_VECTOR * SCORES_PER_VECTOR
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
        owned: IndexerOwned,
    ) -> (i32, i32, IndexerScratchBytes) {
        let max_pools = self.pools_for(max_context);
        let rows = indexer_score_rows(max_tokens as usize, max_pools as usize, scores_budget_bytes);
        let scores = indexer_scores_bytes(rows, max_pools as usize);
        let bytes = indexer_scratch_bytes(max_tokens as usize, &self.dims(), scores, owned);
        (max_pools, rows as i32, bytes)
    }
}

/// Pooled-key cache of one layer: the paged INT8 pool rows `[num_blocks, block_size / pool,
/// head_dim]` with their FP32 scales `[num_blocks, block_size / pool, head_dim / 64]` and, per
/// sequence slot, the ring of the latest keys and gates that the next pool needs.
pub struct Glm5IndexerCache {
    pub(super) pools: DeviceBuffer,
    pub(super) pool_scales: DeviceBuffer,
    pub(super) ring_k: DeviceBuffer,
    pub(super) ring_gate: DeviceBuffer,
    pub block_size: i32,
    pub ring_size: i32,
    /// Bytes of one block in `pools` and in `pool_scales`.
    pub(super) pool_block_bytes: usize,
    pub(super) pool_scale_block_bytes: usize,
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
        check_kv_scale_width("pooled indexer key", dim)?;
        let ring_bytes = num_slots as usize * ring_size as usize * dim * 2;
        let pools = num_blocks as usize * spec.pools_per_block(block_size);
        Ok(Self {
            pools: sess.alloc_zeroed(glm_kv_value_bytes(pools, dim), stream)?,
            pool_scales: sess.alloc_zeroed(glm_kv_scale_bytes(pools, dim), stream)?,
            ring_k: sess.alloc_zeroed(ring_bytes, stream)?,
            ring_gate: sess.alloc_zeroed(ring_bytes, stream)?,
            block_size,
            ring_size,
            pool_block_bytes: glm_kv_value_bytes(spec.pools_per_block(block_size), dim),
            pool_scale_block_bytes: glm_kv_scale_bytes(spec.pools_per_block(block_size), dim),
        })
    }

    /// Copies the blocks of `pairs` in the pooled keys and their scales. The rings belong to the
    /// sequence slot, not to a block.
    pub(super) fn copy_blocks(&self, pairs: &DevicePairs, stream: OnecatStream) -> Result<()> {
        copy_block_bytes(
            &BlockBytes {
                buffer: &self.pools,
                bytes_per_block: self.pool_block_bytes,
            },
            pairs,
            stream,
        )?;
        copy_block_bytes(
            &BlockBytes {
                buffer: &self.pool_scales,
                bytes_per_block: self.pool_scale_block_bytes,
            },
            pairs,
            stream,
        )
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
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
}

/// Per-step activations of the indexer, sized for `max_tokens` tokens of `max_seqs` sequences with
/// block tables of `max_blocks_per_seq` entries, and contexts of `max_pools` pools.
pub struct Glm5IndexerScratch {
    max_tokens: i32,
    max_seqs: i32,
    max_blocks_per_seq: i32,
    max_pools: i32,
    /// Rows the score buffer holds, i.e. the rows `pick` scores per pass.
    pub(super) score_rows: i32,
    q: DeviceView,
    pub(super) q_rotated: DeviceView,
    k: DeviceView,
    k_normed: DeviceView,
    gate: DeviceView,
    pub(super) weights: DeviceView,
    pooled: DeviceView,
    scores: DeviceView,
    owned_lb: DeviceView,
    owned_counts: DeviceView,
    pub(super) pool_topk: DeviceView,
    pub(super) topk: DeviceView,
}

impl Glm5IndexerScratch {
    /// Refuses a batch the buffers were not sized for: more tokens, more sequences or a wider block
    /// table would write past the end of the scratch (the kernel strides the owned-block lists by
    /// the table width).
    pub(super) fn check_batch(&self, batch: &Glm5IndexerBatch) -> Result<()> {
        let (tokens, seqs, blocks) = (batch.num_tokens, batch.num_seqs, batch.max_blocks_per_seq);
        if tokens > self.max_tokens {
            bail!(
                "{tokens} tokens exceed the indexer scratch of {}",
                self.max_tokens
            );
        }
        if seqs > self.max_seqs {
            bail!(
                "{seqs} sequences exceed the owned-block lists of {}",
                self.max_seqs
            );
        }
        if blocks > self.max_blocks_per_seq {
            bail!(
                "block tables of {blocks} entries exceed the owned-block lists of {}",
                self.max_blocks_per_seq
            );
        }
        Ok(())
    }

    /// Cuts the buffers at `slots` (all zero-sized, with no pools and no score rows, for a stage
    /// without MLA layer); `owned` is what the owned-block lists were sized for.
    pub fn from_slots(
        arena: &ScratchArena,
        max_tokens: i32,
        max_pools: i32,
        score_rows: i32,
        owned: IndexerOwned,
        slots: &IndexerScratchSlots,
    ) -> Result<Self> {
        Ok(Self {
            max_tokens,
            max_seqs: owned.seqs as i32,
            max_blocks_per_seq: owned.blocks_per_seq as i32,
            max_pools,
            score_rows,
            q: arena.view(slots.q)?,
            q_rotated: arena.view(slots.q_rotated)?,
            k: arena.view(slots.k)?,
            k_normed: arena.view(slots.k_normed)?,
            gate: arena.view(slots.gate)?,
            weights: arena.view(slots.weights)?,
            pooled: arena.view(slots.pooled)?,
            scores: arena.view(slots.scores)?,
            owned_lb: arena.view(slots.owned_lb)?,
            owned_counts: arena.view(slots.owned_counts)?,
            pool_topk: arena.view(slots.pool_topk)?,
            topk: arena.view(slots.topk)?,
        })
    }

    /// The selected positions of the last `select`: `[num_tokens, row_width]` `i32`, -1 where a
    /// slot is empty.
    pub fn topk_indices(&self) -> DevicePtr {
        self.topk.ptr()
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
        // Every tensor the indexer kernels read through a raw pointer is FP16.
        let tensor = |name: &str, shape: &[i32]| -> Result<DevicePtr> {
            let want: Vec<i64> = shape.iter().map(|&d| i64::from(d)).collect();
            super::hc::bind_tensor(arena, &format!("{prefix}.{name}"), super::hc::FP16, &want)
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
    ///
    /// `comm`: the stage's communicator, `None` for one card. The ranks of a stage hold the same
    /// indexer, so a step with many rows over a long context shares them (`indexer_rows_split`);
    /// every rank of the stage must pass its communicator then.
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5IndexerScratch,
        cache: &Glm5IndexerCache,
        batch: &Glm5IndexerBatch,
        x: DevicePtr,
        q_a_normed: DevicePtr,
        comm: Option<&Comm>,
    ) -> Result<()> {
        scratch.check_batch(batch)?;
        self.project(exec, scratch, x, q_a_normed, batch.num_tokens)?;
        self.store_pools(exec.stream, scratch, cache, batch)?;
        let context_tokens = batch.max_blocks_per_seq as usize * cache.block_size as usize;
        let split = comm.filter(|comm| {
            indexer_rows_split(
                batch.num_tokens as usize,
                context_tokens,
                comm.world_size() as usize,
            )
        });
        pick_topk(exec, &self.spec, scratch, cache, batch, split)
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
            |a: DevicePtr, b: DevicePtr, c: &DeviceView, n: i32, k: i32| OnecatGemmFp16Desc {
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
        ops_mla::pooled_key_update_fp16(
            &OnecatPooledKeyDesc {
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
        store_int8_rows(
            scratch.pooled.ptr(),
            &cache.pools,
            &cache.pool_scales,
            batch,
            Int8Rows {
                block_size: cache.block_size,
                ratio: spec.pool,
                dim: spec.head_dim,
            },
            stream,
        )
    }
}

/// Block ids that mean "no DCP dummy block" to the INT8 kernels (GLM runs without DCP).
const NO_DUMMY_BLOCK: i32 = -1;

/// How the rows of one INT8 cache are laid out: `block_size` tokens per block, one row per
/// `ratio` tokens, `dim` values per row.
#[derive(Debug, Clone, Copy)]
pub(super) struct Int8Rows {
    pub block_size: i32,
    pub ratio: i32,
    pub dim: i32,
}

/// Quantises the FP16 rows `src` (one per token that closes a row) into the paged INT8 cache
/// `values` with the per-64-group FP32 `scales`.
pub(super) fn store_int8_rows(
    src: DevicePtr,
    values: &DeviceBuffer,
    scales: &DeviceBuffer,
    batch: &Glm5IndexerBatch,
    rows: Int8Rows,
    stream: OnecatStream,
) -> Result<()> {
    ops_mla::attn_paged_latent_write_int8(
        &OnecatPagedLatentInt8WriteDesc {
            src_fp16: src.as_ptr(),
            kv_cache_i8: values.as_mut_ptr(),
            kv_scales_fp32: scales.as_mut_ptr().cast(),
            block_table: batch.block_table.as_ptr().cast(),
            token_to_seq: batch.token_to_seq.as_ptr().cast(),
            positions: batch.positions.as_ptr().cast(),
            num_tokens: batch.num_tokens,
            max_blocks_per_seq: batch.max_blocks_per_seq,
            block_size: rows.block_size,
            ratio: rows.ratio,
            dim: rows.dim,
            dcp_size: 1,
            dcp_rank: 0,
            virtual_dummy_block: NO_DUMMY_BLOCK,
            phys_dummy_block: NO_DUMMY_BLOCK,
        },
        stream,
    )
}

/// The passes of `num_tokens` rows through a score buffer of `score_rows` rows, as `(first row,
/// rows)`. A buffer without a row would never get through the rows, so it is refused.
pub(super) fn score_passes(score_rows: i32, num_tokens: i32) -> Result<Vec<(i32, i32)>> {
    if score_rows < 1 {
        bail!("the indexer scratch holds {score_rows} score rows, a pass needs at least one");
    }
    Ok((0..num_tokens)
        .step_by(score_rows as usize)
        .map(|first| (first, score_rows.min(num_tokens - first)))
        .collect())
}

/// Scores every complete pool, keeps the best ones and expands them to token positions.
///
/// The rows are independent, so they are scored in passes of `scratch.score_rows` through the
/// one score buffer; only the expansion runs once over all rows. This bounds the buffer by the
/// planner's budget instead of `max_tokens x max_context`.
///
/// `split`: the communicator of the stage's cards when its ranks share the rows: every rank must
/// pass it, with the same batch. Each rank then scores its `1 / width` of the rows and the ranks
/// swap their selected pools, so the result on every rank is the one of the whole batch on one
/// card, byte for byte.
pub(super) fn pick_topk(
    exec: &Glm5Exec,
    spec: &Glm5IndexerSpec,
    scratch: &Glm5IndexerScratch,
    cache: &Glm5IndexerCache,
    batch: &Glm5IndexerBatch,
    split: Option<&Comm>,
) -> Result<()> {
    match split {
        None => rank_rows(
            exec,
            spec,
            scratch,
            cache,
            batch,
            0..batch.num_tokens,
            false,
        )?,
        Some(comm) => rank_share(exec, spec, scratch, cache, batch, comm)?,
    }
    ops_mla::pooled_key_expand_topk(
        &OnecatPooledKeyExpandDesc {
            pool_topk: scratch.pool_topk.as_ptr().cast(),
            positions: batch.positions.as_ptr().cast(),
            out_topk: scratch.topk.as_mut_ptr().cast(),
            num_rows: batch.num_tokens,
            topk_pools: spec.topk_pools(),
            pool_size: spec.pool,
        },
        exec.stream,
    )
}

/// This rank's `1 / width` of the rows, then the swap of every rank's pools: rank `r` ranks the
/// rows `r * per .. (r + 1) * per` and all-gathers them in place; the fewer than `width` rows
/// after them every rank ranks itself, so the gather stays equal slices.
fn rank_share(
    exec: &Glm5Exec,
    spec: &Glm5IndexerSpec,
    scratch: &Glm5IndexerScratch,
    cache: &Glm5IndexerCache,
    batch: &Glm5IndexerBatch,
    comm: &Comm,
) -> Result<()> {
    let width = comm.world_size();
    let per_rank = batch.num_tokens / width;
    let own = comm.rank() * per_rank;
    rank_rows(
        exec,
        spec,
        scratch,
        cache,
        batch,
        own..own + per_rank,
        false,
    )?;
    rank_rows(
        exec,
        spec,
        scratch,
        cache,
        batch,
        width * per_rank..batch.num_tokens,
        per_rank > 0,
    )?;
    let topk_pools = spec.topk_pools() as usize;
    ops_comm::all_gather(
        comm,
        scratch
            .pool_topk
            .ptr()
            .byte_add(own as usize * topk_pools * std::mem::size_of::<i32>()),
        scratch.pool_topk.mut_ptr(),
        per_rank as usize * topk_pools,
        OnecatDtype::ONECAT_DTYPE_INT32,
        exec.stream,
    )
}

/// Scores and ranks the rows `range` of the batch into `scratch.pool_topk`. The first pass of a
/// batch on a card compacts the logical blocks each sequence owns into the owned-block lists; the
/// later passes reuse them, as does the first one here when `owned_ready` says they are built.
fn rank_rows(
    exec: &Glm5Exec,
    spec: &Glm5IndexerSpec,
    scratch: &Glm5IndexerScratch,
    cache: &Glm5IndexerCache,
    batch: &Glm5IndexerBatch,
    range: Range<i32>,
    owned_ready: bool,
) -> Result<()> {
    /// `q_is_ag_layout` bit: take the owned-block lists of an earlier pass.
    const REUSE_OWNED_BLOCKS: i32 = 0x10;
    let Glm5Exec { sess, stream, .. } = *exec;
    let passes = score_passes(scratch.score_rows, range.len() as i32)?;
    let page_size_comp = cache.block_size / spec.pool;
    let q_row_bytes = (spec.num_heads * spec.head_dim) as usize * 2;
    let weights_row_bytes = spec.num_heads as usize * 4;
    let pool_topk_row_bytes = spec.topk_pools() as usize * 4;
    let q_rotated = scratch.q_rotated.ptr();
    let weights = scratch.weights.ptr();
    let pool_topk = scratch.pool_topk.ptr();
    for (offset, rows) in passes {
        let first_row = (range.start + offset) as usize;
        let reuse = owned_ready || offset > 0;
        let row_ints = |ptr: DevicePtr| ptr.elem_add::<i32>(first_row).as_ptr().cast();
        let token_to_seq = row_ints(batch.token_to_seq);
        let positions = row_ints(batch.positions);
        ops_mla::attn_mla_index_score_int8_dcp(
            sess,
            &OnecatMlaIndexInt8Desc {
                q_idx_fp16: q_rotated.byte_add(first_row * q_row_bytes).as_ptr(),
                k_idx_cache_i8: cache.pools.as_ptr(),
                k_idx_scales_fp32: cache.pool_scales.as_ptr().cast(),
                q_weights_fp32: weights
                    .byte_add(first_row * weights_row_bytes)
                    .as_ptr()
                    .cast(),
                block_table: batch.block_table.as_ptr().cast(),
                token_to_seq,
                positions,
                cand_blocks: std::ptr::null(),
                out_scores_fp16: scratch.scores.as_mut_ptr(),
                out_blk_max_fp16: std::ptr::null_mut(),
                out_owned_lb: scratch.owned_lb.as_mut_ptr().cast(),
                out_owned_counts: scratch.owned_counts.as_mut_ptr().cast(),
                num_seqs: batch.num_seqs,
                num_rows: rows,
                idx_heads: spec.num_heads,
                page_size_comp,
                max_blocks_per_seq: batch.max_blocks_per_seq,
                max_owned_blocks: batch.max_blocks_per_seq,
                ratio: spec.pool,
                max_comp_len: scratch.max_pools,
                score_stride: scratch.max_pools,
                num_cand_blocks: 0,
                dcp_size: 1,
                dcp_rank: 0,
                virtual_dummy_block: NO_DUMMY_BLOCK,
                phys_dummy_block: NO_DUMMY_BLOCK,
                q_is_ag_layout: if reuse { REUSE_OWNED_BLOCKS } else { 0 },
            },
            stream,
        )?;
        let out_topk_i32: *mut i32 = pool_topk
            .byte_add(first_row * pool_topk_row_bytes)
            .as_ptr()
            .cast_mut()
            .cast();
        // Both rank the same way (pools above the pivot in ascending order, then the pivot's
        // ties ascending, -1 behind them), so the selected pools are the same byte for byte.
        if rows <= DECODE_TOPK_MAX_ROWS {
            ops_mla::attn_mla_index_topk_local(
                &OnecatMlaTopkLocalDesc {
                    scores_fp16: scratch.scores.as_ptr(),
                    token_to_seq,
                    positions,
                    owned_lb: scratch.owned_lb.as_ptr().cast(),
                    owned_counts: scratch.owned_counts.as_ptr().cast(),
                    cand_blocks: std::ptr::null(),
                    out_topk_i32,
                    out_pairs_u64: std::ptr::null_mut(),
                    num_rows: rows,
                    score_stride: scratch.max_pools,
                    max_owned_blocks: batch.max_blocks_per_seq,
                    page_size_comp,
                    ratio: spec.pool,
                    elem_group_size: 1,
                    num_cand_blocks: 0,
                    topk: spec.topk_pools(),
                },
                stream,
            )?;
        } else {
            ops_mla::attn_mla_index_topk_causal_fp16(
                &OnecatMlaTopkCausalDesc {
                    scores: scratch.scores.as_ptr(),
                    positions,
                    out_topk_i32,
                    num_rows: rows,
                    ratio: spec.pool,
                    max_comp_len: scratch.max_pools,
                    max_pages_cap: batch.max_blocks_per_seq * page_size_comp,
                    topk: spec.topk_pools(),
                },
                stream,
            )?;
        }
    }
    Ok(())
}
