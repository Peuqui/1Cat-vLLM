// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Byte sizes of the activation scratch of one GLM-5.3 (Glm5Next) pipeline stage.
//
// The one formula of every scratch buffer: `onecat-models/src/glm5` cuts each buffer out of the
// stage's one scratch allocation at the offset `GlmStageScratchBytes::layout` computes here
// (`scratch_layout.rs`: buffers of different phases share memory), and `glm_stage_budget` reserves
// `GlmStageScratchBytes::total`. `onecat-models` depends on this crate, so a change of a buffer is
// a change of one function here, and a cross-crate test compares the total with what the runner
// allocated. A scratch of a layer kind the stage does not hold has size zero (all fields
// `Default`), like the embedding buffer of a stage that is not the first.

use onecat_ops::ssm as ops_ssm;

use crate::model_config::{LayerKind, ModelConfig};
use crate::scratch_layout::{PersistentScratch, ScratchLayout, ScratchPhase, ScratchSlot};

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
pub struct HcScratch<T> {
    pub mixes: T,
    pub pre: T,
    pub post: T,
    pub comb: T,
}

/// Sizes of the mHC scratch; `HcScratchSlots` is where each buffer sits in the stage allocation.
pub type HcScratchBytes = HcScratch<usize>;
pub type HcScratchSlots = HcScratch<ScratchSlot>;

impl HcScratchBytes {
    /// All persistent: `post` and `comb` carry the mixes of a collapse into its expand, and the
    /// small rest stays out of the phase bookkeeping.
    pub fn place(
        &self,
        mut place: impl FnMut(&'static str, usize) -> ScratchSlot,
    ) -> HcScratchSlots {
        HcScratchSlots {
            mixes: place("hc.mixes", self.mixes),
            pre: place("hc.pre", self.pre),
            post: place("hc.post", self.post),
            comb: place("hc.comb", self.comb),
        }
    }
}

pub fn hc_scratch_bytes(tokens: usize) -> HcScratchBytes {
    HcScratch {
        mixes: tokens * GLM_HC_MIX_COLS * 4,
        pre: tokens * GLM_HC_STREAMS * 4,
        post: tokens * GLM_HC_STREAMS * 4,
        comb: tokens * GLM_HC_STREAMS * GLM_HC_STREAMS * 4,
    }
}

/// Activations of the KDA block.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KdaScratch<T> {
    pub qkv: T,
    pub qkv_conv: T,
    pub bfg: T,
    pub f_a: T,
    pub g_a: T,
    pub g_raw: T,
    pub gate: T,
    pub recurrent: T,
    pub normed: T,
    /// Workspace of the chunked prefill kernel, sized for all `tokens` of one step.
    pub chunk: T,
}

pub type KdaScratchBytes = KdaScratch<usize>;
pub type KdaScratchSlots = KdaScratch<ScratchSlot>;

impl KdaScratchBytes {
    /// Nothing of the KDA block outlives its attention: the output goes to `block_out`.
    pub fn place(
        &self,
        mut place: impl FnMut(&'static str, usize) -> ScratchSlot,
    ) -> KdaScratchSlots {
        KdaScratchSlots {
            qkv: place("kda.qkv", self.qkv),
            qkv_conv: place("kda.qkv_conv", self.qkv_conv),
            bfg: place("kda.bfg", self.bfg),
            f_a: place("kda.f_a", self.f_a),
            g_a: place("kda.g_a", self.g_a),
            g_raw: place("kda.g_raw", self.g_raw),
            gate: place("kda.gate", self.gate),
            recurrent: place("kda.recurrent", self.recurrent),
            normed: place("kda.normed", self.normed),
            chunk: place("kda.chunk", self.chunk),
        }
    }
}

/// Columns of the `b | f_a | g_a` projection: one beta per head, then the two gate branches.
pub fn kda_bfg_width(heads: usize) -> usize {
    heads + 2 * GLM_KDA_GATE_RANK
}

pub fn kda_scratch_bytes(tokens: usize, heads: usize, head_dim: usize) -> KdaScratchBytes {
    let inner = heads * head_dim;
    KdaScratch {
        qkv: tokens * 3 * inner * 2,
        qkv_conv: tokens * 3 * inner * 2,
        bfg: tokens * kda_bfg_width(heads) * 2,
        f_a: tokens * GLM_KDA_GATE_RANK * 2,
        g_a: tokens * GLM_KDA_GATE_RANK * 2,
        g_raw: tokens * inner * 2,
        gate: tokens * inner * 2,
        recurrent: tokens * inner * 4,
        normed: tokens * inner * 2,
        // The kernel owns the layout, sized for the most sequences a chunked step of `tokens` can
        // have; a count beyond `i32` is far past any device's memory, so the saturated size makes
        // the allocation fail instead of sizing a smaller buffer.
        chunk: {
            let tokens = i32::try_from(tokens).unwrap_or(i32::MAX);
            ops_ssm::kda_chunk_workspace_bytes(
                tokens,
                ops_ssm::kda_chunk_max_seqs(tokens),
                i32::try_from(heads).unwrap_or(i32::MAX),
            )
        },
    }
}

/// Activations of a gated MLP (the dense MLP and the shared expert).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlpScratch<T> {
    pub gate_up: T,
    pub mid: T,
    pub out: T,
}

pub type MlpScratchBytes = MlpScratch<usize>;
pub type MlpScratchSlots = MlpScratch<ScratchSlot>;

impl MlpScratchBytes {
    /// `what` names the owner (`dense` or `shared`) in the placement list.
    pub fn place(
        &self,
        what: [&'static str; 3],
        mut place: impl FnMut(&'static str, usize) -> ScratchSlot,
    ) -> MlpScratchSlots {
        MlpScratchSlots {
            gate_up: place(what[0], self.gate_up),
            mid: place(what[1], self.mid),
            out: place(what[2], self.out),
        }
    }
}

pub fn mlp_scratch_bytes(tokens: usize, hidden: usize, inter: usize) -> MlpScratchBytes {
    MlpScratch {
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

/// Bytes of one pool score: the INT8 indexer kernel writes FP16.
pub const GLM_INDEXER_SCORE_BYTES: usize = 2;

/// Bytes of the pool-score buffer of `rows` rows over `max_pools` pools.
pub fn indexer_scores_bytes(rows: usize, max_pools: usize) -> usize {
    rows * max_pools * GLM_INDEXER_SCORE_BYTES
}

/// What the indexer's owned-block compaction (Mode A of the INT8 scorer) keeps per sequence: the
/// logical blocks of the sequence it owns and their count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerOwned {
    pub seqs: usize,
    pub blocks_per_seq: usize,
}

/// Activations of the sparse indexer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexerScratch<T> {
    pub q: T,
    pub q_rotated: T,
    pub k: T,
    pub k_normed: T,
    pub gate: T,
    pub weights: T,
    pub pooled: T,
    pub scores: T,
    pub owned_lb: T,
    pub owned_counts: T,
    pub pool_topk: T,
    pub topk: T,
}

pub type IndexerScratchBytes = IndexerScratch<usize>;
pub type IndexerScratchSlots = IndexerScratch<ScratchSlot>;

impl IndexerScratchBytes {
    pub fn place(
        &self,
        mut place: impl FnMut(&'static str, usize) -> ScratchSlot,
    ) -> IndexerScratchSlots {
        IndexerScratchSlots {
            q: place("idx.q", self.q),
            q_rotated: place("idx.q_rotated", self.q_rotated),
            k: place("idx.k", self.k),
            k_normed: place("idx.k_normed", self.k_normed),
            gate: place("idx.gate", self.gate),
            weights: place("idx.weights", self.weights),
            pooled: place("idx.pooled", self.pooled),
            scores: place("idx.scores", self.scores),
            owned_lb: place("idx.owned_lb", self.owned_lb),
            owned_counts: place("idx.owned_counts", self.owned_counts),
            pool_topk: place("idx.pool_topk", self.pool_topk),
            topk: place("idx.topk", self.topk),
        }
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

/// `scores_bytes` is the size of the pool-score buffer (`indexer_scores_bytes`). Both live in the
/// MLA phase: the owned-block lists are written and read by the indexer of one layer.
pub fn indexer_scratch_bytes(
    tokens: usize,
    dims: &IndexerDims,
    scores_bytes: usize,
    owned: IndexerOwned,
) -> IndexerScratchBytes {
    let (heads, dim) = (dims.heads, dims.head_dim);
    IndexerScratch {
        q: tokens * heads * dim * 2,
        q_rotated: tokens * heads * dim * 2,
        k: tokens * dim * 2,
        k_normed: tokens * dim * 2,
        gate: tokens * dim * 2,
        weights: tokens * heads * 4,
        pooled: tokens * dim * 2,
        scores: scores_bytes,
        owned_lb: owned.seqs * owned.blocks_per_seq * 4,
        owned_counts: owned.seqs * 4,
        pool_topk: tokens * indexer_topk_pools(dims.topk, dims.pool) * 4,
        topk: tokens * indexer_row_width(dims.topk, dims.pool) * 4,
    }
}

/// Activations of the sparse-MLA block, its indexer included.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MlaScratch<T> {
    pub q_a: T,
    pub q_a_normed: T,
    pub kv_c: T,
    pub q: T,
    pub q_latent: T,
    pub o_latent: T,
    pub o_heads: T,
    pub attn_workspace: T,
    pub indexer: IndexerScratch<T>,
}

pub type MlaScratchBytes = MlaScratch<usize>;
pub type MlaScratchSlots = MlaScratch<ScratchSlot>;

impl MlaScratchBytes {
    /// Nothing of the MLA block outlives its attention: the output goes to `block_out`.
    pub fn place(
        &self,
        mut place: impl FnMut(&'static str, usize) -> ScratchSlot,
    ) -> MlaScratchSlots {
        MlaScratchSlots {
            q_a: place("mla.q_a", self.q_a),
            q_a_normed: place("mla.q_a_normed", self.q_a_normed),
            kv_c: place("mla.kv_c", self.kv_c),
            q: place("mla.q", self.q),
            q_latent: place("mla.q_latent", self.q_latent),
            o_latent: place("mla.o_latent", self.o_latent),
            o_heads: place("mla.o_heads", self.o_heads),
            attn_workspace: place("mla.attn_workspace", self.attn_workspace),
            indexer: self.indexer.place(&mut place),
        }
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
    MlaScratch {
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
pub struct MoeScratch<T> {
    pub router_logits: T,
    pub expert_ids: T,
    pub expert_weights: T,
    pub shared: MlpScratch<T>,
}

pub type MoeScratchBytes = MoeScratch<usize>;
pub type MoeScratchSlots = MoeScratch<ScratchSlot>;

impl MoeScratchBytes {
    /// The routed output goes to `block_out`; the shared expert's own output is consumed inside
    /// the MoE forward.
    pub fn place(
        &self,
        mut place: impl FnMut(&'static str, usize) -> ScratchSlot,
    ) -> MoeScratchSlots {
        MoeScratchSlots {
            router_logits: place("moe.router_logits", self.router_logits),
            expert_ids: place("moe.expert_ids", self.expert_ids),
            expert_weights: place("moe.expert_weights", self.expert_weights),
            shared: self
                .shared
                .place(["shared.gate_up", "shared.mid", "shared.out"], &mut place),
        }
    }
}

pub fn moe_scratch_bytes(
    tokens: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    shared_inter: usize,
) -> MoeScratchBytes {
    MoeScratch {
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

/// Phases of a stage's scratch: the groups of buffers that are alive one at a time. The layers
/// of a stage run one after another on ONE stream (no second stream or event exists in
/// `onecat-models/src/glm5`; a test keeps it that way), so the KDA attention of a layer is over
/// before the next MLA attention starts and vice versa, and a layer has a dense MLP or a MoE,
/// never both, and its FFN is over before the next layer's attention starts. What crosses a
/// phase (`block_in`, `block_out`, the mHC mixes, the streams) is persistent.
pub const GLM_PHASE_KDA: ScratchPhase = ScratchPhase(0);
pub const GLM_PHASE_MLA: ScratchPhase = ScratchPhase(1);
pub const GLM_PHASE_DENSE: ScratchPhase = ScratchPhase(2);
pub const GLM_PHASE_MOE: ScratchPhase = ScratchPhase(3);

/// Where every scratch buffer of a stage sits in its one allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmStageScratchSlots {
    pub hc: HcScratchSlots,
    pub workspace: ScratchSlot,
    pub block_in: ScratchSlot,
    pub block_out: ScratchSlot,
    pub streams: ScratchSlot,
    pub embedded: ScratchSlot,
    pub kda: KdaScratchSlots,
    pub mla: MlaScratchSlots,
    pub dense: MlpScratchSlots,
    pub moe: MoeScratchSlots,
}

/// The layout of a stage's scratch: the planner sums `layout.total()` and the runner allocates
/// that size and cuts its buffers at `slots`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmStageScratchLayout {
    pub slots: GlmStageScratchSlots,
    pub layout: ScratchLayout,
}

impl GlmStageScratchBytes {
    /// Bytes of the stage's scratch allocation.
    pub fn total(&self) -> usize {
        self.layout().layout.total()
    }

    pub fn layout(&self) -> GlmStageScratchLayout {
        let mut persistent = PersistentScratch::new();
        let hc = self.hc.place(|name, bytes| persistent.place(name, bytes));
        let workspace = persistent.place("workspace", self.workspace);
        let block_in = persistent.place("block_in", self.block_row);
        let block_out = persistent.place("block_out", self.block_row);
        let streams = persistent.place("streams", self.streams);
        let embedded = persistent.place("embedded", self.embedded);
        let mut phased = persistent.into_phases();
        let kda = self
            .kda
            .place(|name, bytes| phased.place(GLM_PHASE_KDA, name, bytes));
        let mla = self
            .mla
            .place(|name, bytes| phased.place(GLM_PHASE_MLA, name, bytes));
        let dense = self.dense.place(
            ["dense.gate_up", "dense.mid", "dense.out"],
            |name, bytes| phased.place(GLM_PHASE_DENSE, name, bytes),
        );
        let moe = self
            .moe
            .place(|name, bytes| phased.place(GLM_PHASE_MOE, name, bytes));
        GlmStageScratchLayout {
            slots: GlmStageScratchSlots {
                hc,
                workspace,
                block_in,
                block_out,
                streams,
                embedded,
                kda,
                mla,
                dense,
                moe,
            },
            layout: phased.finish(),
        }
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
    owned: IndexerOwned,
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
                indexer_scratch_bytes(tokens, &dims.indexer, scores_bytes, owned),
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

/// Bytes of the aux tap buffer of a stage that holds `slots` taps (its own and the ones the
/// handover brought): `[slots][tokens, hidden]` FP16. The one formula of `AuxTaps` in
/// `onecat-models` and of a planner that budgets it.
pub fn aux_taps_bytes(slots: usize, tokens: usize, hidden: usize) -> usize {
    slots * tokens * hidden * 2
}
