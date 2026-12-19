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

use crate::glm_scratch_steps::{DENSE, MlpSteps, kda, mla, moe};
use crate::model_config::{LayerKind, ModelConfig};
use crate::scratch_layout::{
    PersistentScratch, PhasedScratch, ScratchLayout, ScratchPhase, ScratchSlot, ScratchSteps,
};

/// The placement callback of a `place` method: name, size and the steps of the buffer's phase it is
/// alive in (`glm_scratch_steps.rs`); a persistent placement ignores the steps.
pub type PlaceFn<'a> = dyn FnMut(&'static str, usize, ScratchSteps) -> ScratchSlot + 'a;

/// Residual streams per token (mHC).
pub const GLM_HC_STREAMS: usize = 4;
/// Columns of the mHC mixes: pre (4), post (4), comb (4 x 4).
pub const GLM_HC_MIX_COLS: usize = 24;
/// Values of one mHC `*_scale` vector (pre, post, comb).
pub const GLM_HC_SCALES: usize = 3;
/// Width of one low-rank gate branch of the KDA block (`f_a`, `g_a`).
pub const GLM_KDA_GATE_RANK: usize = 128;
/// Scratch of the FP8 / NVFP4 GEMMs and the grouped expert kernel, one per block kind of a stage
/// (the blocks of a layer run one after another and each one's lives in its own phase).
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
    pub fn place(&self, place: &mut PlaceFn) -> HcScratchSlots {
        let mut all = |name, bytes| place(name, bytes, ScratchSteps::ALL);
        HcScratchSlots {
            mixes: all("hc.mixes", self.mixes),
            pre: all("hc.pre", self.pre),
            post: all("hc.post", self.post),
            comb: all("hc.comb", self.comb),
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
    /// Scratch of the block's GEMMs.
    pub workspace: T,
}

pub type KdaScratchBytes = KdaScratch<usize>;
pub type KdaScratchSlots = KdaScratch<ScratchSlot>;

impl KdaScratchBytes {
    /// Nothing of the KDA block outlives its attention: the output goes to `block_out`. The
    /// largest buffers come first: the packing is first-fit in this order.
    pub fn place(&self, place: &mut PlaceFn) -> KdaScratchSlots {
        let chunk = place("kda.chunk", self.chunk, kda::CHUNK);
        let gate = place("kda.gate", self.gate, kda::GATE);
        let normed = place("kda.normed", self.normed, kda::NORMED);
        let qkv = place("kda.qkv", self.qkv, kda::QKV);
        let qkv_conv = place("kda.qkv_conv", self.qkv_conv, kda::QKV_CONV);
        let g_raw = place("kda.g_raw", self.g_raw, kda::G_RAW);
        let recurrent = place("kda.recurrent", self.recurrent, kda::RECURRENT);
        let workspace = place("kda.workspace", self.workspace, kda::WORKSPACE);
        let bfg = place("kda.bfg", self.bfg, kda::BFG);
        let f_a = place("kda.f_a", self.f_a, kda::F_A);
        let g_a = place("kda.g_a", self.g_a, kda::G_A);
        KdaScratchSlots {
            qkv,
            qkv_conv,
            bfg,
            f_a,
            g_a,
            g_raw,
            gate,
            recurrent,
            normed,
            chunk,
            workspace,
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
        workspace: GLM_WORKSPACE_BYTES,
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
    /// `what` names the owner (`dense` or `shared`) in the placement list; `steps` is when the
    /// owner's kernels launch.
    pub(crate) fn place(
        &self,
        what: [&'static str; 3],
        steps: &MlpSteps,
        place: &mut PlaceFn,
    ) -> MlpScratchSlots {
        MlpScratchSlots {
            gate_up: place(what[0], self.gate_up, steps.gate_up),
            mid: place(what[1], self.mid, steps.mid),
            out: place(what[2], self.out, steps.out),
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
    pub fn place(&self, place: &mut PlaceFn) -> IndexerScratchSlots {
        let mut within = |name, bytes| place(name, bytes, mla::INDEXER);
        let scores = within("idx.scores", self.scores);
        let q = within("idx.q", self.q);
        let q_rotated = within("idx.q_rotated", self.q_rotated);
        let pool_topk = within("idx.pool_topk", self.pool_topk);
        let k = within("idx.k", self.k);
        let k_normed = within("idx.k_normed", self.k_normed);
        let gate = within("idx.gate", self.gate);
        let weights = within("idx.weights", self.weights);
        let pooled = within("idx.pooled", self.pooled);
        let owned_lb = within("idx.owned_lb", self.owned_lb);
        let owned_counts = within("idx.owned_counts", self.owned_counts);
        let topk = place("idx.topk", self.topk, mla::INDEXER_TOPK);
        IndexerScratchSlots {
            q,
            q_rotated,
            k,
            k_normed,
            gate,
            weights,
            pooled,
            scores,
            owned_lb,
            owned_counts,
            pool_topk,
            topk,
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
    /// Scratch of the block's GEMMs.
    pub workspace: T,
}

pub type MlaScratchBytes = MlaScratch<usize>;
pub type MlaScratchSlots = MlaScratch<ScratchSlot>;

impl MlaScratchBytes {
    /// Nothing of the MLA block outlives its attention: the output goes to `block_out`. The
    /// largest buffers come first: the packing is first-fit in this order.
    pub fn place(&self, place: &mut PlaceFn) -> MlaScratchSlots {
        let o_heads = place("mla.o_heads", self.o_heads, mla::O_HEADS);
        let q_latent = place("mla.q_latent", self.q_latent, mla::Q_LATENT);
        let o_latent = place("mla.o_latent", self.o_latent, mla::O_LATENT);
        let workspace = place("mla.workspace", self.workspace, mla::WORKSPACE);
        let q = place("mla.q", self.q, mla::Q);
        let indexer = self.indexer.place(place);
        let q_a = place("mla.q_a", self.q_a, mla::Q_A);
        let q_a_normed = place("mla.q_a_normed", self.q_a_normed, mla::Q_A_NORMED);
        let kv_c = place("mla.kv_c", self.kv_c, mla::KV_C);
        let attn_workspace = place(
            "mla.attn_workspace",
            self.attn_workspace,
            mla::ATTN_WORKSPACE,
        );
        MlaScratchSlots {
            q_a,
            q_a_normed,
            kv_c,
            q,
            q_latent,
            o_latent,
            o_heads,
            attn_workspace,
            indexer,
            workspace,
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
        workspace: GLM_WORKSPACE_BYTES,
    }
}

/// Activations of the MoE block: the router and the shared expert's MLP.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeScratch<T> {
    pub router_logits: T,
    pub expert_ids: T,
    pub expert_weights: T,
    pub shared: MlpScratch<T>,
    /// Scratch of the shared expert's GEMMs and the routed experts' kernel.
    pub workspace: T,
}

pub type MoeScratchBytes = MoeScratch<usize>;
pub type MoeScratchSlots = MoeScratch<ScratchSlot>;

impl MoeScratchBytes {
    /// The routed output goes to `block_out`; the shared expert's own output is consumed inside
    /// the MoE forward.
    pub fn place(&self, place: &mut PlaceFn) -> MoeScratchSlots {
        let workspace = place("moe.workspace", self.workspace, moe::WORKSPACE);
        let shared = self.shared.place(
            ["shared.gate_up", "shared.mid", "shared.out"],
            &moe::SHARED_EXPERT,
            place,
        );
        MoeScratchSlots {
            router_logits: place("moe.router_logits", self.router_logits, moe::ROUTER_LOGITS),
            expert_ids: place("moe.expert_ids", self.expert_ids, moe::ROUTING),
            expert_weights: place("moe.expert_weights", self.expert_weights, moe::ROUTING),
            shared,
            workspace,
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
        workspace: GLM_WORKSPACE_BYTES,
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
    /// Holds the last layer: the LM head runs after it, with a workspace of its own.
    pub is_last: bool,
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
            is_last: layers.end == cfg.num_hidden_layers,
        }
    }
}

/// Every scratch buffer of a stage (`Glm5StageScratch`), in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GlmStageScratchBytes {
    pub hc: HcScratchBytes,
    /// Each of the layer's input and output rows, `[T, hidden]` FP16.
    pub block_row: usize,
    pub kda: KdaScratchBytes,
    pub mla: MlaScratchBytes,
    pub dense: MlpScratchBytes,
    /// Scratch of the dense MLP's GEMMs.
    pub dense_workspace: usize,
    pub moe: MoeScratchBytes,
    /// The mHC streams `[T, 4, hidden]` FP32.
    pub streams: usize,
    pub embedded: usize,
    /// Scratch of the LM head's GEMM, on the last stage.
    pub head_workspace: usize,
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
/// The LM head, after the last layer.
pub const GLM_PHASE_HEAD: ScratchPhase = ScratchPhase(4);
/// The embedding lookup and the stream initialisation, before the first layer.
pub const GLM_PHASE_EMBED: ScratchPhase = ScratchPhase(5);

/// Where every scratch buffer of a stage sits in its one allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmStageScratchSlots {
    pub hc: HcScratchSlots,
    pub block_in: ScratchSlot,
    pub block_out: ScratchSlot,
    pub streams: ScratchSlot,
    pub embedded: ScratchSlot,
    pub kda: KdaScratchSlots,
    pub mla: MlaScratchSlots,
    pub dense: MlpScratchSlots,
    pub dense_workspace: ScratchSlot,
    pub moe: MoeScratchSlots,
    pub head_workspace: ScratchSlot,
}

/// The layout of a stage's scratch: the planner sums `layout.total()` and the runner allocates
/// that size and cuts its buffers at `slots`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmStageScratchLayout {
    pub slots: GlmStageScratchSlots,
    pub layout: ScratchLayout,
}

/// A placement callback for the buffers of `phase`; without `share` every buffer of every phase
/// gets memory of its own (`GlmStageScratchBytes::layout_disjoint`).
fn placer<'a>(
    phased: &'a mut PhasedScratch,
    phase: ScratchPhase,
    share: bool,
) -> impl FnMut(&'static str, usize, ScratchSteps) -> ScratchSlot + 'a {
    move |name, bytes, steps| {
        if share {
            phased.place_during(phase, name, bytes, steps)
        } else {
            phased.place(GLM_PHASE_KDA, name, bytes)
        }
    }
}

impl GlmStageScratchBytes {
    /// Bytes of the stage's scratch allocation.
    pub fn total(&self) -> usize {
        self.layout().layout.total()
    }

    /// Where the buffers sit: those of different phases, and of one phase when their steps do not
    /// meet, share memory.
    pub fn layout(&self) -> GlmStageScratchLayout {
        self.layout_of(true)
    }

    /// The same buffers, none of them sharing memory with another: the reference the tests run the
    /// shared layout against (the results must be bit for bit the same).
    pub fn layout_disjoint(&self) -> GlmStageScratchLayout {
        self.layout_of(false)
    }

    fn layout_of(&self, share: bool) -> GlmStageScratchLayout {
        let mut persistent = PersistentScratch::new();
        let hc = self
            .hc
            .place(&mut |name, bytes, _| persistent.place(name, bytes));
        let block_in = persistent.place("block_in", self.block_row);
        let block_out = persistent.place("block_out", self.block_row);
        let streams = persistent.place("streams", self.streams);
        let mut phased = persistent.into_phases();
        let kda = self
            .kda
            .place(&mut placer(&mut phased, GLM_PHASE_KDA, share));
        let mla = self
            .mla
            .place(&mut placer(&mut phased, GLM_PHASE_MLA, share));
        let dense = self.dense.place(
            ["dense.gate_up", "dense.mid", "dense.out"],
            &DENSE,
            &mut placer(&mut phased, GLM_PHASE_DENSE, share),
        );
        let dense_workspace = placer(&mut phased, GLM_PHASE_DENSE, share)(
            "dense.workspace",
            self.dense_workspace,
            DENSE.workspace,
        );
        let moe = self
            .moe
            .place(&mut placer(&mut phased, GLM_PHASE_MOE, share));
        let head_workspace = placer(&mut phased, GLM_PHASE_HEAD, share)(
            "head.workspace",
            self.head_workspace,
            ScratchSteps::ALL,
        );
        let embedded = placer(&mut phased, GLM_PHASE_EMBED, share)(
            "embedded",
            self.embedded,
            ScratchSteps::ALL,
        );
        GlmStageScratchLayout {
            slots: GlmStageScratchSlots {
                hc,
                block_in,
                block_out,
                streams,
                embedded,
                kda,
                mla,
                dense,
                dense_workspace,
                moe,
                head_workspace,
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
        dense_workspace: if layers.has_dense {
            GLM_WORKSPACE_BYTES
        } else {
            0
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
        head_workspace: if layers.is_last {
            GLM_WORKSPACE_BYTES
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
