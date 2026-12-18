// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Byte sizes of the activation scratch of one GLM-5.3 (Glm5Next) pipeline stage.
//
// The one formula of every scratch buffer: `onecat-models/src/glm5` allocates each buffer with the
// size computed here (`Glm5StageScratch::new` and the block scratches below it), and
// `glm_stage_budget` reserves their sum. `onecat-models` depends on this crate, so a change of a
// buffer is a change of one function here, and a cross-crate test compares the sum with what the
// runner allocated. A scratch of a layer kind the stage does not hold has size zero (all fields
// `Default`), like the embedding buffer of a stage that is not the first.

use onecat_ops::ssm as ops_ssm;

use crate::model_config::{LayerKind, ModelConfig};

/// Residual streams per token (mHC).
pub const GLM_HC_STREAMS: usize = 4;
/// Columns of the mHC mixes: pre (4), post (4), comb (4 x 4).
pub const GLM_HC_MIX_COLS: usize = 24;
/// Values of one mHC `*_scale` vector (pre, post, comb).
pub const GLM_HC_SCALES: usize = 3;
/// Width of one low-rank gate branch of the KDA block (`f_a`, `g_a`).
pub const GLM_KDA_GATE_RANK: usize = 128;
/// Scratch of the FP8 / NVFP4 GEMMs and the grouped expert kernel, one per stage.
pub const GLM_WORKSPACE_BYTES: usize = 256 * 1024 * 1024;
/// Scratch of the split-K decode attention (at most 8 tokens: 4096 slots of m, l and a FP32 row).
pub const GLM_ATTN_WORKSPACE_BYTES: usize = 4096 * (512 * 4 + 2 * 4) + 512;

/// Bytes of the mHC mixes of the block that is currently open.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HcScratchBytes {
    pub mixes: usize,
    pub pre: usize,
    pub post: usize,
    pub comb: usize,
}

impl HcScratchBytes {
    pub fn total(&self) -> usize {
        self.mixes + self.pre + self.post + self.comb
    }
}

pub fn hc_scratch_bytes(tokens: usize) -> HcScratchBytes {
    HcScratchBytes {
        mixes: tokens * GLM_HC_MIX_COLS * 4,
        pre: tokens * GLM_HC_STREAMS * 4,
        post: tokens * GLM_HC_STREAMS * 4,
        comb: tokens * GLM_HC_STREAMS * GLM_HC_STREAMS * 4,
    }
}

/// Activations of the KDA block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KdaScratchBytes {
    pub qkv: usize,
    pub qkv_conv: usize,
    pub bfg: usize,
    pub f_a: usize,
    pub g_a: usize,
    pub g_raw: usize,
    pub gate: usize,
    pub recurrent: usize,
    pub normed: usize,
    /// Workspace of the chunked prefill kernel, sized for all `tokens` of one step.
    pub chunk: usize,
}

impl KdaScratchBytes {
    pub fn total(&self) -> usize {
        self.qkv
            + self.qkv_conv
            + self.bfg
            + self.f_a
            + self.g_a
            + self.g_raw
            + self.gate
            + self.recurrent
            + self.normed
            + self.chunk
    }
}

/// Columns of the `b | f_a | g_a` projection: one beta per head, then the two gate branches.
pub fn kda_bfg_width(heads: usize) -> usize {
    heads + 2 * GLM_KDA_GATE_RANK
}

pub fn kda_scratch_bytes(tokens: usize, heads: usize, head_dim: usize) -> KdaScratchBytes {
    let inner = heads * head_dim;
    KdaScratchBytes {
        qkv: tokens * 3 * inner * 2,
        qkv_conv: tokens * 3 * inner * 2,
        bfg: tokens * kda_bfg_width(heads) * 2,
        f_a: tokens * GLM_KDA_GATE_RANK * 2,
        g_a: tokens * GLM_KDA_GATE_RANK * 2,
        g_raw: tokens * inner * 2,
        gate: tokens * inner * 2,
        recurrent: tokens * inner * 4,
        normed: tokens * inner * 2,
        // The kernel owns the layout; a count beyond `i32` is far past any device's memory, so the
        // saturated size makes the allocation fail instead of sizing a smaller buffer.
        chunk: ops_ssm::kda_chunk_workspace_bytes(
            i32::try_from(tokens).unwrap_or(i32::MAX),
            i32::try_from(heads).unwrap_or(i32::MAX),
        ),
    }
}

/// Activations of a gated MLP (the dense MLP and the shared expert).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlpScratchBytes {
    pub gate_up: usize,
    pub mid: usize,
    pub out: usize,
}

impl MlpScratchBytes {
    pub fn total(&self) -> usize {
        self.gate_up + self.mid + self.out
    }
}

pub fn mlp_scratch_bytes(tokens: usize, hidden: usize, inter: usize) -> MlpScratchBytes {
    MlpScratchBytes {
        gate_up: tokens * 2 * inter * 2,
        mid: tokens * inter * 2,
        out: tokens * hidden * 2,
    }
}

/// Selected pools of the indexer: `topk` tokens in pools of `pool` tokens.
pub fn indexer_topk_pools(topk: usize, pool: usize) -> usize {
    topk / pool
}

/// Width of an indexer top-k row: the selected pools plus the tokens after the last complete pool.
pub fn indexer_row_width(topk: usize, pool: usize) -> usize {
    topk + pool - 1
}

/// Bytes of the pool-score buffer of `rows` rows over `max_pools` pools (FP32).
pub fn indexer_scores_bytes(rows: usize, max_pools: usize) -> usize {
    rows * max_pools * 4
}

/// Activations of the sparse indexer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexerScratchBytes {
    pub q: usize,
    pub q_rotated: usize,
    pub k: usize,
    pub k_normed: usize,
    pub gate: usize,
    pub weights: usize,
    pub pooled: usize,
    pub scores: usize,
    pub pool_topk: usize,
    pub topk: usize,
}

impl IndexerScratchBytes {
    pub fn total(&self) -> usize {
        self.q
            + self.q_rotated
            + self.k
            + self.k_normed
            + self.gate
            + self.weights
            + self.pooled
            + self.scores
            + self.pool_topk
            + self.topk
    }
}

/// The indexer geometry of a layer.
#[derive(Debug, Clone, Copy)]
pub struct IndexerDims {
    pub heads: usize,
    pub head_dim: usize,
    pub topk: usize,
    pub pool: usize,
}

/// `scores_bytes` is the size of the pool-score buffer (`indexer_scores_bytes`).
pub fn indexer_scratch_bytes(
    tokens: usize,
    dims: &IndexerDims,
    scores_bytes: usize,
) -> IndexerScratchBytes {
    let (heads, dim) = (dims.heads, dims.head_dim);
    IndexerScratchBytes {
        q: tokens * heads * dim * 2,
        q_rotated: tokens * heads * dim * 2,
        k: tokens * dim * 2,
        k_normed: tokens * dim * 2,
        gate: tokens * dim * 2,
        weights: tokens * heads * 4,
        pooled: tokens * dim * 2,
        scores: scores_bytes,
        pool_topk: tokens * indexer_topk_pools(dims.topk, dims.pool) * 4,
        topk: tokens * indexer_row_width(dims.topk, dims.pool) * 4,
    }
}

/// Activations of the sparse-MLA block, its indexer included.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlaScratchBytes {
    pub q_a: usize,
    pub q_a_normed: usize,
    pub kv_c: usize,
    pub q: usize,
    pub q_latent: usize,
    pub o_latent: usize,
    pub o_heads: usize,
    pub attn_workspace: usize,
    pub indexer: IndexerScratchBytes,
}

impl MlaScratchBytes {
    pub fn total(&self) -> usize {
        self.q_a
            + self.q_a_normed
            + self.kv_c
            + self.q
            + self.q_latent
            + self.o_latent
            + self.o_heads
            + self.attn_workspace
            + self.indexer.total()
    }
}

/// The MLA geometry of a layer (the indexer's is `IndexerDims`).
#[derive(Debug, Clone, Copy)]
pub struct MlaDims {
    pub heads: usize,
    pub q_lora_rank: usize,
    pub latent: usize,
    pub nope: usize,
    pub v_head_dim: usize,
}

pub fn mla_scratch_bytes(
    tokens: usize,
    dims: &MlaDims,
    indexer: IndexerScratchBytes,
) -> MlaScratchBytes {
    let t = tokens;
    MlaScratchBytes {
        q_a: t * dims.q_lora_rank * 2,
        q_a_normed: t * dims.q_lora_rank * 2,
        kv_c: t * dims.latent * 2,
        q: t * dims.heads * dims.nope * 2,
        q_latent: t * dims.heads * dims.latent * 2,
        o_latent: t * dims.heads * dims.latent * 2,
        o_heads: t * dims.heads * dims.v_head_dim * 2,
        attn_workspace: GLM_ATTN_WORKSPACE_BYTES,
        indexer,
    }
}

/// Activations of the MoE block: the router and the shared expert's MLP.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeScratchBytes {
    pub router_logits: usize,
    pub expert_ids: usize,
    pub expert_weights: usize,
    pub shared: MlpScratchBytes,
}

impl MoeScratchBytes {
    pub fn total(&self) -> usize {
        self.router_logits + self.expert_ids + self.expert_weights + self.shared.total()
    }
}

pub fn moe_scratch_bytes(
    tokens: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    shared_inter: usize,
) -> MoeScratchBytes {
    MoeScratchBytes {
        router_logits: tokens * num_experts * 4,
        expert_ids: tokens * top_k * 4,
        expert_weights: tokens * top_k * 4,
        shared: mlp_scratch_bytes(tokens, hidden, shared_inter),
    }
}

/// The model numbers the scratch sizes follow from, as `config.json` gives them.
#[derive(Debug, Clone, Copy)]
pub struct GlmScratchDims {
    pub hidden: usize,
    pub kda_heads: usize,
    pub kda_head_dim: usize,
    pub mla: MlaDims,
    pub indexer: IndexerDims,
    pub num_experts: usize,
    pub top_k: usize,
    pub shared_inter: usize,
    pub dense_inter: usize,
}

impl GlmScratchDims {
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        Self {
            hidden: cfg.hidden_size,
            kda_heads: cfg.linear_num_value_heads,
            kda_head_dim: cfg.linear_value_head_dim,
            mla: MlaDims {
                heads: cfg.num_attention_heads,
                q_lora_rank: cfg.mla_q_lora_rank,
                latent: cfg.mla_kv_lora_rank,
                nope: cfg.mla_qk_nope_head_dim,
                v_head_dim: cfg.mla_v_head_dim,
            },
            indexer: IndexerDims {
                heads: cfg.index_n_heads,
                head_dim: cfg.index_head_dim,
                topk: cfg.index_topk,
                pool: cfg.index_kpool,
            },
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            shared_inter: cfg.shared_expert_intermediate_size,
            dense_inter: cfg.intermediate_size,
        }
    }
}

/// Which parts of the model a stage holds, and so which scratch it needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmStageLayers {
    /// Holds the embedding (the embedded rows are staged in scratch).
    pub is_first: bool,
    pub has_kda: bool,
    pub has_mla: bool,
    /// At least one layer with a dense MLP (`first_k_dense_replace`).
    pub has_dense: bool,
    /// At least one layer with a MoE.
    pub has_moe: bool,
}

impl GlmStageLayers {
    /// The layers `first_layer..first_layer + num_layers` of the model, as `config.json` types them.
    pub fn from_model_config(
        cfg: &ModelConfig,
        first_layer: usize,
        num_layers: usize,
        is_first: bool,
    ) -> Self {
        let layers = first_layer..first_layer + num_layers;
        let has_kind = |kind: LayerKind| cfg.layer_types[layers.clone()].contains(&kind);
        let dense = |layer: usize| cfg.dense_mlp_layers.get(layer).copied().unwrap_or(false);
        Self {
            is_first,
            has_kda: has_kind(LayerKind::KdaAttention),
            has_mla: has_kind(LayerKind::MlaAttention),
            has_dense: layers.clone().any(dense),
            has_moe: layers.clone().any(|layer| !dense(layer)),
        }
    }
}

/// Every scratch buffer of a stage (`Glm5StageScratch`), in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlmStageScratchBytes {
    pub hc: HcScratchBytes,
    pub workspace: usize,
    /// Each of the layer's input and output rows, `[T, hidden]` FP16.
    pub block_row: usize,
    pub kda: KdaScratchBytes,
    pub mla: MlaScratchBytes,
    pub dense: MlpScratchBytes,
    pub moe: MoeScratchBytes,
    /// The mHC streams `[T, 4, hidden]` FP32.
    pub streams: usize,
    pub embedded: usize,
}

impl GlmStageScratchBytes {
    pub fn total(&self) -> usize {
        self.hc.total()
            + self.workspace
            + 2 * self.block_row
            + self.kda.total()
            + self.mla.total()
            + self.dense.total()
            + self.moe.total()
            + self.streams
            + self.embedded
    }
}

/// Scratch of the layers of a stage, which every layer reuses: only the kinds in `layers` get one.
/// `scores_bytes` is the indexer's pool-score buffer (the runner's from its context, the
/// planner's the cap `INDEXER_SCORES_BUDGET_BYTES`).
pub fn glm_stage_scratch_bytes(
    dims: &GlmScratchDims,
    layers: &GlmStageLayers,
    tokens: usize,
    scores_bytes: usize,
) -> GlmStageScratchBytes {
    let hidden = dims.hidden;
    GlmStageScratchBytes {
        hc: hc_scratch_bytes(tokens),
        workspace: GLM_WORKSPACE_BYTES,
        block_row: tokens * hidden * 2,
        kda: if layers.has_kda {
            kda_scratch_bytes(tokens, dims.kda_heads, dims.kda_head_dim)
        } else {
            KdaScratchBytes::default()
        },
        mla: if layers.has_mla {
            mla_scratch_bytes(
                tokens,
                &dims.mla,
                indexer_scratch_bytes(tokens, &dims.indexer, scores_bytes),
            )
        } else {
            MlaScratchBytes::default()
        },
        dense: if layers.has_dense {
            mlp_scratch_bytes(tokens, hidden, dims.dense_inter)
        } else {
            MlpScratchBytes::default()
        },
        moe: if layers.has_moe {
            moe_scratch_bytes(
                tokens,
                hidden,
                dims.num_experts,
                dims.top_k,
                dims.shared_inter,
            )
        } else {
            MoeScratchBytes::default()
        },
        streams: tokens * GLM_HC_STREAMS * hidden * 4,
        embedded: if layers.is_first {
            tokens * hidden * 2
        } else {
            0
        },
    }
}

/// Scratch of the last stage's LM head for `rows` logit rows, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmHeadScratchBytes {
    /// The `pre` weights of the stream average, `[rows, 4]` FP32.
    pub quarter: usize,
    /// The streams of the picked rows, `[rows, 4, hidden]` FP32.
    pub picked: usize,
    /// The normalised stream average, `[rows, hidden]` FP16.
    pub normed: usize,
    /// What `UnifiedLmHead` allocates for a single-device head: the last-hidden rows, the FP16
    /// logits and the local and gathered argmax buffers.
    pub lm_head: usize,
}

impl GlmHeadScratchBytes {
    pub fn total(&self) -> usize {
        self.quarter + self.picked + self.normed + self.lm_head
    }
}

pub fn glm_head_scratch_bytes(rows: usize, hidden: usize, vocab: usize) -> GlmHeadScratchBytes {
    GlmHeadScratchBytes {
        quarter: rows * GLM_HC_STREAMS * 4,
        picked: rows * GLM_HC_STREAMS * hidden * 4,
        normed: rows * hidden * 2,
        lm_head: rows * hidden * 2 + rows * vocab * 2 + 4 * rows * 4,
    }
}
