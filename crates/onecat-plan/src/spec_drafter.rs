// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The block drafter of a pipeline-parallel speculative run, as the planner sees
// it: where its pack lives, its geometry, and what it costs on the last stage (weights, sliding-
// window KV ring, runtime scratch). Resolved once from the pack's manifest; the runner is built
// from the same value, so planned and allocated bytes cannot drift apart.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use onecat_ops::spec as ops_spec;
use serde::{Deserialize, Serialize};

use crate::accel::OnecwPackProbe;
use crate::capacity::blocks_for_context;
use crate::draft_ring::DraftRingLayout;
use crate::drafter_scratch::DrafterScratchBytes;
use crate::glm_budget::glm_state_slots;
use crate::glm_weights::GLM5_DRAFTER_EMBEDDING;
use crate::tp_split::split_extent;

/// Bytes in front of the ring in a prefix window: the positions of the sequence it holds.
pub const DRAFT_WINDOW_HEADER_BYTES: usize = 16;
/// Tokens per page of the drafter's KV ring.
pub const DRAFT_RING_PAGE: usize = 16;

/// Candidates per mask row of the DFlash2 candidate selector (`selector_top_k` of the checkpoint).
pub const SELECTOR_TOP_K: usize = 16;

/// The drafter pack of a run and what its sizes follow from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrafterPlan {
    /// The directory holding the drafter's `rank0.1cw`, or the source it is going to be packed
    /// from (`PackManifest::source`).
    pub dir: PathBuf,
    /// Bytes the pack's tensors take on the card (weights, norms, convs, the target embedding).
    pub arena_bytes: u64,
    /// Bytes of `arena_bytes` that are the target's embedding table (`GLM5_DRAFTER_EMBEDDING`);
    /// 0 for a pack without one. With `--embed-on-host` the loader keeps these bytes in host RAM,
    /// so they leave the card's weights.
    pub embedding_bytes: u64,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// The block of the checkpoint: the anchor plus `block_size - 1` mask rows.
    pub block_size: usize,
    /// Taps of a layer's convolutions, and the hidden values one of their groups spans.
    pub conv_taps: usize,
    pub conv_group_size: usize,
    /// Positions of context the drafter attends to.
    pub sliding_window: i32,
    /// Target layers after which the drafter's taps are taken, ascending.
    pub tap_layers: Vec<usize>,
    /// Rank of the candidate selector the pack carries (rows of its hidden projection); 0 when the
    /// pack has none.
    pub selector_rank: usize,
    /// Arena bytes of the dense FP16 tensors of each `DraftRowProjection` over all layers, in the
    /// order of `DraftRowProjection::ALL`; 0 for a projection the pack stores in another form.
    pub draft_row_fp16_bytes: [u64; DraftRowProjection::COUNT],
    /// What one card of the last stage holds of the heads and the FFN width: the pack is cut for
    /// the cards of that stage, and each loads one rank of it.
    pub rank: DrafterRankDims,
}

impl DrafterPlan {
    /// The plan of the drafter described by `probe`, found in `dir`; `None` when the manifest
    /// carries no complete DFlash2 geometry, an error for a pack whose header names a number of
    /// cards its heads and FFN width cannot be cut for (`DrafterRankDims::new`).
    pub(crate) fn from_probe(dir: PathBuf, probe: &OnecwPackProbe) -> Option<Result<Self>> {
        let meta = probe.df_meta?;
        let dim = |index: usize| usize::try_from(meta[index]).ok().filter(|&v| v > 0);
        let taps = usize::try_from(meta[11])
            .ok()
            .filter(|&n| (1..=8).contains(&n))?;
        let tap_layers: Vec<usize> = meta[12..12 + taps]
            .iter()
            .map(|&layer| usize::try_from(layer).ok())
            .collect::<Option<_>>()?;
        let (num_layers, hidden_size, intermediate_size) = (dim(0)?, dim(1)?, dim(2)?);
        let (num_heads, num_kv_heads, head_dim, block_size) = (dim(3)?, dim(4)?, dim(5)?, dim(6)?);
        // As the engine reads them (`parse_dflash2_meta_slice`): a pack that names none has one.
        let at_least_one = |index: usize| usize::try_from(meta[index].max(1)).ok();
        let (conv_taps, conv_group_size) = (at_least_one(8)?, at_least_one(9)?);
        let rank = DrafterRankDims::new(
            num_heads,
            num_kv_heads,
            intermediate_size,
            head_dim,
            probe.tp_size,
        )
        .with_context(|| format!("the drafter pack in '{}'", dir.display()));
        // Dense FP16 in every layer, or the projection counts as stored in another form; Q's INT8
        // copy needs K and V dense as well.
        let kv_dense = probe.df_kv_fp16_layers == [num_layers; DRAFTER_KV_PARTS.len()];
        let draft_row_fp16_bytes = DraftRowProjection::ALL.map(|projection| {
            let found = probe.df_row_fp16[projection as usize];
            let dense =
                found.layers == num_layers && (projection != DraftRowProjection::Q || kv_dense);
            if dense { found.arena_bytes } else { 0 }
        });
        Some(rank.map(|rank| Self {
            dir,
            arena_bytes: probe.arena_bytes,
            embedding_bytes: probe.df_embedding_bytes,
            num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            block_size,
            conv_taps,
            conv_group_size,
            sliding_window: meta[10].max(0),
            tap_layers,
            selector_rank: probe.df_selector_rank,
            draft_row_fp16_bytes,
            rank,
        }))
    }

    /// Whether the loader keeps the pack's embedding table in host RAM: the plan asked for
    /// `--embed-on-host` and the pack carries the table.
    fn embedding_on_host(&self, embed_on_host: bool) -> bool {
        embed_on_host && self.embedding_bytes > 0
    }

    /// Rows of a round of `max_batch` sequences: the anchor and the drafts of the checkpoint's
    /// block for each.
    fn round_rows(&self, max_batch: usize) -> usize {
        max_batch.max(1) * (self.max_steps() + 1)
    }

    /// Outputs of the INT8 copy the GEMM of `projection` reads on one card of the last stage, and
    /// its inputs. Q is packed together with K and V.
    fn draft_row_copy(&self, projection: DraftRowProjection) -> (usize, usize) {
        let h = self.hidden_size;
        let DrafterRankDims {
            q_dim,
            kv_dim,
            intermediate,
            ..
        } = self.rank;
        match projection {
            DraftRowProjection::AttnConv | DraftRowProjection::MlpConv => (self.conv_cols(), h),
            DraftRowProjection::Q => (q_dim + 2 * kv_dim, h),
            DraftRowProjection::O => (h, q_dim),
            DraftRowProjection::GateUp => (2 * intermediate, h),
            DraftRowProjection::Down => (h, intermediate),
        }
    }

    /// The projections whose FP16 tensors no GEMM of a round of `max_batch` sequences reads: the
    /// pack stores them as dense FP16, the engine makes an INT8 copy of them, and that copy serves
    /// every row count of a round (`qpn8_serves`). The loader keeps their FP16 off the card
    /// (`host_resident_tensors`) and the engine packs the INT8 copy from there.
    pub fn int8_only(&self, max_batch: usize) -> Vec<DraftRowProjection> {
        let rows = self.round_rows(max_batch);
        DraftRowProjection::ALL
            .into_iter()
            .filter(|&projection| {
                let (outputs, inputs) = self.draft_row_copy(projection);
                self.draft_row_fp16_bytes[projection as usize] > 0
                    && qpn8_copy_bytes(outputs, inputs).is_some()
                    && qpn8_serves(rows, outputs.max(inputs))
            })
            .collect()
    }

    /// The tensors of the pack the loader keeps in host RAM (`LoadOptions::host_resident`): the
    /// embedding table when the plan asked for `--embed-on-host`, which the drafter reads from
    /// there, and the FP16 of the `int8_only` projections, which the engine gives up once it has
    /// packed their INT8 copy. The one list the planner's bytes and the runner's load follow.
    pub fn host_resident_tensors(&self, embed_on_host: bool, max_batch: usize) -> Vec<String> {
        let embedding = self
            .embedding_on_host(embed_on_host)
            .then(|| GLM5_DRAFTER_EMBEDDING.to_string());
        let int8_only = self.int8_only(max_batch);
        let fp16 = (0..self.num_layers).flat_map(|layer| {
            int8_only
                .iter()
                .map(move |projection| projection.fp16_tensor(layer))
        });
        embedding.into_iter().chain(fp16).collect()
    }

    /// Bytes the pack takes on the card: its arena without what `host_resident_tensors` keeps in
    /// host RAM.
    pub fn vram_arena_bytes(&self, embed_on_host: bool, max_batch: usize) -> u64 {
        let embedding = if self.embedding_on_host(embed_on_host) {
            self.embedding_bytes
        } else {
            0
        };
        let int8_only: u64 = self
            .int8_only(max_batch)
            .into_iter()
            .map(|projection| self.draft_row_fp16_bytes[projection as usize])
            .sum();
        self.arena_bytes
            .saturating_sub(embedding)
            .saturating_sub(int8_only)
    }

    /// Drafts per round the checkpoint was trained for.
    pub fn max_steps(&self) -> usize {
        self.block_size.saturating_sub(1).max(1)
    }

    /// The ring of KV pages of `slots` sequence slots; `verify_tokens` positions beyond the
    /// committed ones are written by one round.
    pub fn ring(&self, slots: usize, verify_tokens: usize) -> Option<DraftRingLayout> {
        DraftRingLayout::new(self.sliding_window, DRAFT_RING_PAGE, slots, verify_tokens)
    }

    /// The drafter of a run of `max_batch` sequences in flight and `mtp_steps` drafts, with the
    /// bytes of its KV ring, which keeps a slot per sequence and one for the dummy sequence. Fails
    /// for a ring the drafter cannot keep. The planner asks before any budget, so the run fails
    /// with the drafter's name and not as a card that is too small.
    pub(crate) fn for_run(&self, max_batch: usize, mtp_steps: usize) -> Result<RunDrafter<'_>> {
        let slots = glm_state_slots(max_batch) as usize;
        let ring_bytes = self.ring_kv_bytes(slots, 1 + mtp_steps).with_context(|| {
            format!(
                "the drafter in {} keeps no KV ring for a window of {} positions, {slots} \
                     sequence slots and rounds of {} tokens (pages of {DRAFT_RING_PAGE})",
                self.dir.display(),
                self.sliding_window,
                1 + mtp_steps
            )
        })?;
        Ok(RunDrafter {
            plan: self,
            ring_bytes,
        })
    }

    /// Bytes of the drafter's KV on one card of the last stage for `slots` sequence slots (FP16 K
    /// and V of the card's KV heads, every layer); `None` when there is no such ring.
    pub fn ring_kv_bytes(&self, slots: usize, verify_tokens: usize) -> Option<u64> {
        let blocks = self.ring(slots, verify_tokens)?.blocks();
        (blocks as u64).checked_mul(self.kv_page_bytes())
    }

    /// Bytes of one ring page on one card: FP16 K and V of the card's KV heads, every layer.
    fn kv_page_bytes(&self) -> u64 {
        (self.num_layers * 2 * DRAFT_RING_PAGE * self.rank.kv_dim * 2) as u64
    }

    /// Host bytes of the drafter's share of one prefix snapshot on one card of the last stage: the
    /// ring of the sequence and which positions it holds (`PrefixWindows` in `onecat-models`).
    pub fn prefix_window_bytes(&self, verify_tokens: usize) -> Option<u64> {
        let pages = self.ring(1, verify_tokens)?.pages as u64;
        Some(DRAFT_WINDOW_HEADER_BYTES as u64 + pages * self.kv_page_bytes())
    }

    /// Bytes of the candidate selector's buffers on one card of the last stage for `max_batch`
    /// sequences: the card's Top-K lists, the projected hidden rows and the edge scores of every
    /// draft row, and on a stage of several cards the packed lists the cards exchange (the card's
    /// own, one of every card, and the merged values and ids), plus once the INT8 copy of the
    /// hidden projection. 0 without a selector. `SelectorBufferBytes` in `onecat-models` is the
    /// same formula without the copy.
    pub fn selector_bytes(&self, max_batch: usize) -> u64 {
        if self.selector_rank == 0 {
            return 0;
        }
        let width = self.rank.width;
        let rows = max_batch.max(1) * self.max_steps();
        let lists = 2 * rows * SELECTOR_TOP_K * 4;
        let exchanged = if width > 1 {
            (1 + width) * rows * SELECTOR_TOP_K * 8 + 2 * rows * SELECTOR_TOP_K * 4
        } else {
            0
        };
        let projected = rows * self.selector_rank * 2;
        let scores = rows * SELECTOR_TOP_K * SELECTOR_TOP_K * 4;
        // `SpecCandidateSelector::new` packs the projection of the hidden rows.
        let copy = qpn8_copy_bytes(self.selector_rank, self.hidden_size)
            .map_or(0, |copy| copy.codes + copy.scales);
        (lists + exchanged + projected + scores) as u64 + copy
    }

    /// Columns of a layer's two convolution projections: both sides of every tap of every group.
    fn conv_cols(&self) -> usize {
        2 * self.conv_taps * (self.hidden_size / self.conv_group_size)
    }

    /// `(outputs, inputs)` of every projection the engine keeps an INT8 copy of on one card of
    /// the last stage: the tap projection, the context K/V of all layers in one piece (the engine
    /// builds it for heads of `ALL_LAYER_CTX_KV_HEAD_DIMS`), and per layer Q/K/V together, K/V
    /// together, the output projection, the two convolution projections and the FFN's two.
    fn int8_copy_shapes(&self) -> Vec<(usize, usize)> {
        let h = self.hidden_size;
        let DrafterRankDims {
            q_dim,
            kv_dim,
            intermediate,
            ..
        } = self.rank;
        let mut shapes = vec![(h, self.tap_layers.len().max(1) * h)];
        if self.keeps_all_layer_ctx_kv() {
            shapes.push((self.num_layers * 2 * kv_dim, h));
        }
        for _ in 0..self.num_layers {
            shapes.extend([
                (q_dim + 2 * kv_dim, h),
                (2 * kv_dim, h),
                (h, q_dim),
                (self.conv_cols(), h),
                (self.conv_cols(), h),
                (2 * intermediate, h),
                (h, intermediate),
            ]);
        }
        shapes
    }

    /// Whether the engine projects the context K/V of all layers in one piece
    /// (`m8_all_ctx_kv` in `onecat-models`): its INT8 copy exists and with it the buffer the
    /// piece is projected into.
    fn keeps_all_layer_ctx_kv(&self) -> bool {
        ALL_LAYER_CTX_KV_HEAD_DIMS.contains(&self.head_dim)
            && qpn8_copy_bytes(self.num_layers * 2 * self.rank.kv_dim, self.hidden_size).is_some()
    }

    /// What a context commit and a round of `max_batch` sequences work in on one card of the last
    /// stage: a phase of the stage's scratch, not part of `engine_bytes`.
    pub fn scratch_bytes(&self, max_batch: usize, max_step_tokens: usize) -> DrafterScratchBytes {
        DrafterScratchBytes::new(
            max_step_tokens,
            self.round_rows(max_batch),
            self.tap_layers.len().max(1),
            self.hidden_size,
            &self.rank,
        )
    }

    /// What the drafter's engine and its runner allocate on one card of the last stage, buffer by
    /// buffer (the engine is `SharedDFlash2Engine` in `onecat-models`), for `max_batch`
    /// sequences, steps of `max_step_tokens` tokens and a context of `max_context` positions. The
    /// taps themselves are the stage's own, the KV ring is `ring_kv_bytes` and the memory of one
    /// step `scratch_bytes`. The rows of a round are those of the checkpoint's block, so a run of
    /// fewer drafts per round is counted with a few rows more than it holds.
    pub fn engine_bytes(
        &self,
        max_batch: usize,
        max_step_tokens: usize,
        max_context: usize,
    ) -> DrafterEngineBytes {
        let h = self.hidden_size;
        let seqs = max_batch.max(1);
        let steps = self.max_steps();
        let rows = seqs * (steps + 1);
        let DrafterRankDims {
            q_dim,
            kv_dim,
            intermediate,
            ..
        } = self.rank;
        let all_layer_ctx_kv = if self.keeps_all_layer_ctx_kv() {
            rows * self.num_layers * 2 * kv_dim * 2
        } else {
            0
        };
        // Residual (FP32), embedding, hidden and convolution output of every row, Q and the
        // attention output, the FFN's gate/up and middle, the hidden rows of the drafts.
        let activations = rows * (h * 10 + q_dim * 4 + intermediate * 6) + seqs * steps * h * 2;
        // The convolution coefficients, the SwiGLU's scratch and row scales, the metadata slabs
        // of a round (5 and 13 lists of `slab` i32), the id lists and the split-K counters of the
        // draft attention (one per query head of each sequence).
        let slab = rows.max(seqs + 1).max(64).next_multiple_of(64);
        let round_scratch = rows * self.conv_cols() * 2
            + ops_spec::silu_mul_scratch_bytes(rows as i32, intermediate as i32)
            + rows * 4
            + (5 + 13) * slab * 4
            + (steps + 1) * seqs * steps * 4
            + seqs * steps * 4
            + rows * 4
            + seqs * (q_dim / self.head_dim) * 4;
        let (mut int8_codes, mut int8_scales) = (0u64, 0u64);
        for (outputs, inputs) in self.int8_copy_shapes() {
            if let Some(copy) = qpn8_copy_bytes(outputs, inputs) {
                int8_codes += copy.codes;
                int8_scales += copy.scales;
            }
        }
        // The page table of a round's sequence and the positions and ring rows of a commit.
        let runner = blocks_for_context(max_context, DRAFT_RING_PAGE) * 4 + 2 * max_step_tokens * 4;
        let rope_row = self.head_dim * 4;
        // The rows of a step and of a round, and the row numbers of the longer of the two.
        let rope_rows = (max_step_tokens + rows) * rope_row + max_step_tokens.max(rows) * 4;
        DrafterEngineBytes {
            all_layer_kv: all_layer_ctx_kv as u64,
            activations: activations as u64,
            round_scratch: round_scratch as u64,
            int8_codes,
            int8_scales,
            rope_rows: rope_rows as u64,
            selector: self.selector_bytes(max_batch),
            runner: runner as u64,
        }
    }
}

/// The drafter as one run budgets it (`DrafterPlan::for_run`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RunDrafter<'a> {
    pub plan: &'a DrafterPlan,
    /// Bytes of its KV ring on one card of the last stage, for the run's sequence slots.
    pub ring_bytes: u64,
}

/// Head sizes the engine builds the one-piece context K/V of all layers for.
pub const ALL_LAYER_CTX_KV_HEAD_DIMS: [usize; 2] = [64, 128];

/// The projections of a drafter layer that only the draft rows of a round go through; the context
/// of a step goes through the tap projection and K/V.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftRowProjection {
    AttnConv,
    Q,
    O,
    MlpConv,
    GateUp,
    Down,
}

impl DraftRowProjection {
    pub const COUNT: usize = 6;

    pub const ALL: [Self; Self::COUNT] = [
        Self::AttnConv,
        Self::Q,
        Self::O,
        Self::MlpConv,
        Self::GateUp,
        Self::Down,
    ];

    /// The projection's name inside a layer of the pack.
    fn part(self) -> &'static str {
        match self {
            Self::AttnConv => "attention_conv.kernel_projection",
            Self::Q => "self_attn.q_proj",
            Self::O => "self_attn.o_proj",
            Self::MlpConv => "mlp_conv.kernel_projection",
            Self::GateUp => "mlp.gate_up_proj",
            Self::Down => "mlp.down_proj",
        }
    }

    /// Name of the projection of layer `layer` in the pack, without the suffix of its tensors.
    pub fn stem(self, layer: usize) -> String {
        format!("{DRAFTER_LAYER_PREFIX}{layer}.{}", self.part())
    }

    /// The tensor of the projection when the pack stores it as dense FP16.
    pub fn fp16_tensor(self, layer: usize) -> String {
        format!("{}{DENSE_WEIGHT_SUFFIX}", self.stem(layer))
    }

    /// The projection named `part` inside a layer (`self_attn.q_proj`).
    pub(crate) fn of_part(part: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.part() == part)
    }
}

/// What the tensors of a drafter layer are named after, up to the layer's index.
pub(crate) const DRAFTER_LAYER_PREFIX: &str = "dflash2.layers.";

/// K and V inside a layer: Q's INT8 copy is packed together with theirs.
pub(crate) const DRAFTER_KV_PARTS: [&str; 2] = ["self_attn.k_proj", "self_attn.v_proj"];

/// Suffix of a projection's tensor that is not quantized.
const DENSE_WEIGHT_SUFFIX: &str = ".weight";

/// The projection a tensor inside a layer (`self_attn.q_proj.weight`) is the unquantized weight
/// of; `None` for any other tensor.
pub(crate) fn dense_part(layer_tensor: &str) -> Option<&str> {
    layer_tensor.strip_suffix(DENSE_WEIGHT_SUFFIX)
}

/// Rows up to which the engine's INT8 (QPN8) GEMM serves a projection of any width.
const QPN8_ROWS: usize = 40;

/// Rows up to which it serves a projection with a side of at least `QPN8_WIDE_SIDE`.
const QPN8_WIDE_ROWS: usize = 128;
const QPN8_WIDE_SIDE: usize = 4096;

/// Whether a GEMM of `rows` rows goes through the INT8 (QPN8) copy of a projection when the copy
/// exists. `wide_side` is the larger of the projection's outputs and inputs; the per-layer context
/// K/V, whose FP16 stays on the card, goes by its outputs alone. The planner keeps the FP16 of a
/// projection off the card when no round reads it; the runner has to dispatch by the same rule.
pub fn qpn8_serves(rows: usize, wide_side: usize) -> bool {
    rows <= QPN8_ROWS || (rows <= QPN8_WIDE_ROWS && wide_side >= QPN8_WIDE_SIDE)
}

/// Inputs one scale of an INT8 (QPN8) copy covers.
const QPN8_SCALE_GROUP: usize = 128;

/// The outputs of an INT8 (QPN8) copy come in multiples of this.
const QPN8_OUTPUT_MULTIPLE: usize = 32;

/// The INT8 (QPN8) copy the drafter's engine makes of an FP16 projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qpn8CopyBytes {
    /// One code per weight.
    pub codes: u64,
    /// One FP16 scale per output and group of `QPN8_SCALE_GROUP` inputs.
    pub scales: u64,
}

/// The INT8 copy of a projection of `outputs` x `inputs`; `None` for a shape that has no copy.
/// The buffers are those `pack_m8_concat` in `onecat-models` allocates.
pub fn qpn8_copy_bytes(outputs: usize, inputs: usize) -> Option<Qpn8CopyBytes> {
    let packs = outputs > 0
        && inputs > 0
        && inputs.is_multiple_of(QPN8_SCALE_GROUP)
        && outputs.is_multiple_of(QPN8_OUTPUT_MULTIPLE);
    packs.then(|| Qpn8CopyBytes {
        codes: (outputs * inputs) as u64,
        scales: ((inputs / QPN8_SCALE_GROUP) * outputs * 2) as u64,
    })
}

/// The device buffers of a drafter's engine and runner on one card of the last stage, by what
/// they hold (`DrafterPlan::engine_bytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrafterEngineBytes {
    /// The context K/V of up to a round's rows, of all layers in one piece.
    pub all_layer_kv: u64,
    /// The activations of the draft rows.
    pub activations: u64,
    /// Convolution coefficients, the SwiGLU's scratch and the lists of a round.
    pub round_scratch: u64,
    /// The INT8 codes of the projections.
    pub int8_codes: u64,
    /// The scales of those codes.
    pub int8_scales: u64,
    /// The cos/sin rows: of every position of the context, or of a step and of a round with their
    /// row numbers.
    pub rope_rows: u64,
    /// The candidate selector's buffers.
    pub selector: u64,
    /// The runner's page table and commit lists.
    pub runner: u64,
}

impl DrafterEngineBytes {
    pub fn total(&self) -> u64 {
        self.all_layer_kv
            + self.activations
            + self.round_scratch
            + self.int8_codes
            + self.int8_scales
            + self.rope_rows
            + self.selector
            + self.runner
    }
}

/// What one card of a stage of `width` cards holds of the drafter's heads and widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrafterRankDims {
    /// Cards of the stage.
    pub width: usize,
    /// Query heads of the card times the head width.
    pub q_dim: usize,
    /// KV heads of the card times the head width.
    pub kv_dim: usize,
    /// Width of the card's FFN.
    pub intermediate: usize,
}

impl DrafterRankDims {
    /// The cut of a drafter of `num_heads` query and `num_kv_heads` KV heads of `head_dim` and an
    /// FFN of `intermediate_size` for a stage of `width` cards, as the DFlash2 packer makes it
    /// (`pack_dflash2_sharded_phase` in `onecat-weights`): query heads and the FFN width divide by
    /// the cards; the KV heads divide by them too, or every card holds one head when the cards are
    /// a multiple of the heads. Fails for any other width, naming the dimension. The engine's own
    /// estimates (`DFlash2Meta::estimate_scratch_vram_bytes`, `df_kv_bytes_per_block` in
    /// `onecat-models`) count the same heads for every width this rule admits.
    pub fn new(
        num_heads: usize,
        num_kv_heads: usize,
        intermediate_size: usize,
        head_dim: usize,
        width: usize,
    ) -> Result<Self> {
        let q_heads = split_extent(num_heads, width, "drafter query heads")?;
        let intermediate = split_extent(intermediate_size, width, "drafter FFN width")?;
        let kv_heads = if num_kv_heads.is_multiple_of(width) {
            num_kv_heads / width
        } else if width.is_multiple_of(num_kv_heads) {
            1
        } else {
            bail!(
                "drafter KV heads {num_kv_heads} do not divide into {width} equal slices, and \
                 {width} cards are not a multiple of them"
            );
        };
        Ok(Self {
            width,
            q_dim: q_heads * head_dim,
            kv_dim: kv_heads * head_dim,
            intermediate,
        })
    }
}
