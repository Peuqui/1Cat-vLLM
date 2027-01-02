// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// When each scratch buffer of a GLM-5.3 (Glm5Next) block is alive.
//
// `glm_scratch.rs` places the buffers of a block in the memory of its phase (`scratch_layout.rs`);
// buffers whose steps do not meet share memory. A step is one kernel launch of the block's forward
// pass, in launch order; a buffer is alive from the step that writes it to the last one that reads
// it (both included: a kernel never reads and writes one address through two buffers). The tables
// below follow the forward passes of the KDA, sparse-MLA, dense-MLP and MoE blocks; a block that
// launches another kernel or reads a buffer later than its table says must change the table.
// `glm_scratch_launch_tests.rs` lists every launch with what it reads and writes and holds the
// layout against that list.
//
// The `*_WORKSPACE` steps are those whose kernel is handed the block's GEMM / expert workspace;
// the memory of the workspace is free to the other buffers in between.

use crate::scratch_layout::ScratchSteps;

const fn at(step: u8) -> ScratchSteps {
    ScratchSteps::at(step)
}

const fn span(first: u8, last: u8) -> ScratchSteps {
    ScratchSteps::span(first, last)
}

/// Launches of a KDA layer's forward pass.
pub(crate) mod kda {
    use super::{ScratchSteps, at, span};

    const QKV_GEMM: u8 = 0;
    const BFG_GEMM: u8 = 1;
    const SLICE_F: u8 = 2;
    const SLICE_G: u8 = 3;
    const F_B_GEMM: u8 = 4;
    const CONV: u8 = 5;
    const DELTA_RULE: u8 = 6;
    // The output gate comes after the delta rule, so its buffer does not add to the largest step.
    const G_B_GEMM: u8 = 7;
    const GATED_NORM: u8 = 8;
    const O_PROJ: u8 = 9;

    pub const QKV: ScratchSteps = span(QKV_GEMM, CONV);
    pub const QKV_CONV: ScratchSteps = span(CONV, DELTA_RULE);
    pub const BFG: ScratchSteps = span(BFG_GEMM, DELTA_RULE);
    pub const F_A: ScratchSteps = span(SLICE_F, F_B_GEMM);
    pub const G_A: ScratchSteps = span(SLICE_G, G_B_GEMM);
    pub const G_RAW: ScratchSteps = span(F_B_GEMM, DELTA_RULE);
    pub const GATE: ScratchSteps = span(G_B_GEMM, GATED_NORM);
    pub const RECURRENT: ScratchSteps = span(DELTA_RULE, GATED_NORM);
    pub const NORMED: ScratchSteps = span(GATED_NORM, O_PROJ);
    // The chunked prefill kernel's workspace lives only while the delta rule runs.
    pub const CHUNK: ScratchSteps = at(DELTA_RULE);
    // The FP8 linears; the gate projections in between are FP16 and take no workspace.
    pub const WORKSPACE: ScratchSteps = at(QKV_GEMM).or(at(O_PROJ));
}

/// Launches of a sparse MLA layer's forward pass, its indexer's `select` as one step.
pub(crate) mod mla {
    use super::{ScratchSteps, at, span};

    const Q_A_GEMM: u8 = 0;
    const Q_A_NORM: u8 = 1;
    const KV_A_GEMM: u8 = 2;
    // Step 3 is the norm of `kv_c`, in place.
    const Q_B_GEMM: u8 = 4;
    const Q_UP: u8 = 5;
    const SELECT: u8 = 6;
    const WRITE_LATENT: u8 = 7;
    const ATTEND: u8 = 8;
    const V_UP: u8 = 9;
    const O_PROJ: u8 = 10;

    pub const Q_A: ScratchSteps = span(Q_A_GEMM, Q_A_NORM);
    /// Read by the indexer's `select`.
    pub const Q_A_NORMED: ScratchSteps = span(Q_A_NORM, SELECT);
    pub const KV_C: ScratchSteps = span(KV_A_GEMM, WRITE_LATENT);
    pub const Q: ScratchSteps = span(Q_B_GEMM, Q_UP);
    pub const Q_LATENT: ScratchSteps = span(Q_UP, ATTEND);
    pub const O_LATENT: ScratchSteps = span(ATTEND, V_UP);
    pub const O_HEADS: ScratchSteps = span(V_UP, O_PROJ);
    pub const ATTN_WORKSPACE: ScratchSteps = at(ATTEND);
    /// What the indexer's `select` works in: all of it is alive inside that one step.
    pub const INDEXER: ScratchSteps = at(SELECT);
    /// The indexer's result, read by the attention.
    pub const INDEXER_TOPK: ScratchSteps = span(SELECT, ATTEND);
    pub const WORKSPACE: ScratchSteps = at(Q_A_GEMM)
        .or(at(KV_A_GEMM))
        .or(at(Q_B_GEMM))
        .or(at(O_PROJ));
}

/// The launches of a gated MLP's forward pass: the `gate_up` GEMM at `first`, the
/// activation, the `down` GEMM, then `first + 3` stands for the kernel that reads its output.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlpSteps {
    pub gate_up: ScratchSteps,
    pub mid: ScratchSteps,
    pub out: ScratchSteps,
    pub workspace: ScratchSteps,
}

impl MlpSteps {
    pub const fn from(first: u8) -> Self {
        Self {
            gate_up: span(first, first + 1),
            mid: span(first + 1, first + 2),
            out: span(first + 2, first + 3),
            workspace: at(first).or(at(first + 2)),
        }
    }
}

/// The dense MLP of a layer: its output is read by the mHC expand right after.
pub(crate) const DENSE: MlpSteps = MlpSteps::from(0);

/// Launches of a MoE layer's forward pass.
pub(crate) mod moe {
    use super::{MlpSteps, ScratchSteps, at, span};

    const ROUTER_GEMM: u8 = 0;
    const ROUTE: u8 = 1;
    const SHARED: u8 = 2;
    /// Three launches of the shared expert, then the routed experts read its output.
    const EXPERTS: u8 = SHARED + 3;

    pub const ROUTER_LOGITS: ScratchSteps = span(ROUTER_GEMM, ROUTE);
    pub const ROUTING: ScratchSteps = span(ROUTE, EXPERTS);
    pub const SHARED_EXPERT: MlpSteps = MlpSteps::from(SHARED);
    pub const WORKSPACE: ScratchSteps = SHARED_EXPERT.workspace.or(at(EXPERTS));
}
