// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM stage budget deducts the DFlash2 drafter: its pack and the tap copies
// from the weights and workspace of the stage that holds them, and with them the KV blocks.
//
// The expected numbers are worked out here from the GLM drafter's geometry, not read back from the
// formulas under test.

use std::path::PathBuf;

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::config::EngineConfig;
use crate::fixtures::{glm_config, pp_config, v100};
use crate::glm_budget;
use crate::glm_weights::GlmWeightLayout;
use crate::pp_stages::StageShare;
use crate::spec_drafter::{DraftRowProjection, DrafterPlan, DrafterRankDims, SpecBudget};
use crate::stage_layout::StageLayout;
use crate::{ModelConfig, ModelFamily, VramBudget};

const MIB: u64 = 1024 * 1024;
const MTP_STEPS: usize = 6;
const PREFILL_CHUNK: usize = 1024;
/// Bytes of the real drafter pack's arena, the embedding included.
pub(crate) const PACK_BYTES: u64 = 3_610_938_368;
/// The target embedding in the pack: 154 880 rows of 4096 FP16 values.
pub(crate) const EMBEDDING_BYTES: u64 = 154_880 * 4096 * 2;

/// The GLM-5.3-Flash drafter: 5 layers, hidden 4096, FFN 12288, 32 query and 8 KV heads of 128,
/// a block of 8, a window of 2048 and taps after layers 5, 14, 24, 33 and 42. Cut for one card.
fn drafter() -> DrafterPlan {
    drafter_cut_for(1)
}

/// The same drafter as a pack cut for the `width` cards of a last stage. Its draft-row projections
/// count as stored in a form that stays on the card; `draft_row_fp16_tests.rs` has the dense pack.
pub(crate) fn drafter_cut_for(width: usize) -> DrafterPlan {
    DrafterPlan {
        dir: PathBuf::from("/packs/dflash2"),
        arena_bytes: PACK_BYTES,
        embedding_bytes: EMBEDDING_BYTES,
        num_layers: 5,
        hidden_size: 4096,
        intermediate_size: 12288,
        num_heads: 32,
        num_kv_heads: 8,
        head_dim: 128,
        block_size: 8,
        conv_taps: 2,
        conv_group_size: 16,
        sliding_window: 2048,
        tap_layers: vec![5, 14, 24, 33, 42],
        selector_rank: 256,
        draft_row_fp16_bytes: [0; DraftRowProjection::COUNT],
        rank: DrafterRankDims::new(32, 8, 12288, 128, width).unwrap(),
    }
}

/// The context the test budgets are sized for.
pub(crate) const MAX_CONTEXT: usize = 8192;

/// Where the GLM drafter's cos/sin rows come from, as its runner sets it.
const ROPE_PER_STEP: bool = ModelFamily::Glm5Next.dflash2_rope_rows_per_step();

/// What the engine and the runner of this drafter allocate on a card that holds `kv` and `q`
/// values of K/V and Q heads and an FFN of `ffn`, without the selector: every buffer by its shape,
/// for a round of 8 rows (the anchor and 7 drafts), steps of `STEP_TOKENS` and `context` positions.
fn engine_by_hand(kv: u64, q: u64, ffn: u64, context: u64) -> u64 {
    let h = 4096u64;
    // The five taps concatenated per row, and the context projected from them (FP16).
    let taps = 6 * STEP_TOKENS * h * 2;
    // K and V of a step, and of the 8 draft rows of all 5 layers in one piece (FP16).
    let step_kv = STEP_TOKENS * kv * 4 + 8 * 5 * 2 * kv * 2;
    // Per row: the FP32 residual, embedding, hidden and convolution output, Q and the attention
    // output, the FFN's gate/up and middle; and the hidden rows of the 7 drafts.
    let activations = 8 * (h * 10 + q * 4 + ffn * 6) + 7 * h * 2;
    // The convolutions' 2 sides x 2 taps x 256 groups of coefficients per row (FP16), the SwiGLU's
    // scratch (its kernel's layout), a row scale per row, two metadata slabs of 5 and 13 lists of
    // 64 i32, the mask rows of every round length (8 lists of 7), the draft and the verify ids.
    let conv_cols = 2 * 2 * (h / 16);
    assert_eq!(conv_cols, 1024);
    let round = 8 * conv_cols * 2
        + onecat_ops::spec::silu_mul_scratch_bytes(8, ffn as i32) as u64
        + 8 * 4
        + (5 + 13) * 64 * 4
        + 8 * 7 * 4
        + 7 * 4
        + 8 * 4;
    // INT8 copies, a code per weight: the tap projection, per layer Q/K/V together, K/V together,
    // the output projection, the two convolution projections and the FFN's two, and the K/V of
    // all layers in one piece.
    let codes = h * 5 * h
        + 5 * ((q + 2 * kv) * h + 2 * kv * h + h * q + 2 * conv_cols * h + 3 * ffn * h)
        + 5 * 2 * kv * h;
    // Their scales: FP16, one per output and 128 inputs. The inputs are the hidden size, but for
    // the tap projection (the five taps), the output projection (Q) and the FFN's down (FFN).
    let groups = h / 128;
    let scales = 2
        * ((5 * groups) * h
            + 5 * (groups * ((q + 2 * kv) + 2 * kv + 2 * conv_cols + 2 * ffn)
                + (q / 128) * h
                + (ffn / 128) * h)
            + groups * 5 * 2 * kv);
    // The cos/sin rows of a step and of the round, 128 FP32 values each, and a row number (i32)
    // per row of the longer of the two: the GLM drafter keeps no table of every position.
    let rope = (STEP_TOKENS + 8) * 128 * 4 + STEP_TOKENS * 4;
    // The runner: a 128 MiB workspace, an i32 per page of 16 positions and one for the padding
    // page, and the positions and ring rows of a commit.
    let runner = 128 * MIB + (context.div_ceil(16) + 1) * 4 + 2 * STEP_TOKENS * 4;
    taps + step_kv + activations + round + codes + scales + rope + runner
}

/// The cut per card is the DFlash2 packer's: query heads and the FFN width divide by the cards,
/// the KV heads divide by them or every card holds one. A width that fits neither is refused with
/// the dimension named and not counted with a rounded share.
#[test]
fn the_cut_per_card_divides_or_names_what_does_not() {
    let dims = |heads, kv_heads, ffn, width| DrafterRankDims::new(heads, kv_heads, ffn, 128, width);
    let cut = |width, q_dim, kv_dim, intermediate| DrafterRankDims {
        width,
        q_dim,
        kv_dim,
        intermediate,
    };
    assert_eq!(dims(32, 8, 12288, 1).unwrap(), cut(1, 4096, 1024, 12288));
    assert_eq!(dims(32, 8, 12288, 2).unwrap(), cut(2, 2048, 512, 6144));
    // As many cards as KV heads, and more: one head on every card.
    assert_eq!(dims(32, 8, 12288, 8).unwrap(), cut(8, 512, 128, 1536));
    assert_eq!(dims(32, 8, 12288, 16).unwrap(), cut(16, 256, 128, 768));
    assert_eq!(dims(32, 1, 12288, 2).unwrap(), cut(2, 2048, 128, 6144));

    let refused = |heads, kv_heads, ffn, width| dims(heads, kv_heads, ffn, width).unwrap_err();
    assert_eq!(
        refused(6, 4, 12288, 4).to_string(),
        "drafter query heads 6 do not divide into 4 equal slices"
    );
    assert_eq!(
        refused(32, 8, 12289, 2).to_string(),
        "drafter FFN width 12289 do not divide into 2 equal slices"
    );
    assert_eq!(
        refused(32, 3, 12288, 2).to_string(),
        "drafter KV heads 3 do not divide into 2 equal slices, and 2 cards are not a multiple of \
         them"
    );
    assert_eq!(
        refused(32, 8, 12288, 0).to_string(),
        "drafter query heads 32 do not divide into 0 equal slices"
    );
}

/// The plan of a pack is cut for the cards its header names: a pack of two ranks plans half the
/// heads, and a header whose cards do not fit the manifest's heads fails with the pack's place.
#[test]
fn the_plan_of_a_pack_is_cut_for_the_cards_its_header_names() {
    let probe = |tp_size: usize, kv_heads: i32| {
        let mut meta = [0i32; 22];
        meta[..7].copy_from_slice(&[5, 4096, 12288, 32, kv_heads, 128, 8]);
        meta[8..17].copy_from_slice(&[2, 16, 2048, 5, 5, 14, 24, 33, 42]);
        OnecwPackProbe {
            tp_size,
            df_meta: Some(meta),
            ..OnecwPackProbe::default()
        }
    };
    let plan = |tp_size, kv_heads| {
        DrafterPlan::from_probe(PathBuf::from("/packs/dflash2"), &probe(tp_size, kv_heads))
            .expect("the manifest carries the whole geometry")
    };
    assert_eq!(plan(1, 8).unwrap().rank, drafter().rank);
    let two = plan(2, 8).unwrap();
    assert_eq!(two.rank, drafter_cut_for(2).rank);
    assert_eq!((two.num_heads, two.num_kv_heads), (32, 8));
    assert_eq!((two.conv_taps, two.conv_group_size), (2, 16));
    // A manifest that names no convolution is read as the engine reads it: one tap, groups of one.
    let mut bare = probe(1, 8);
    bare.df_meta.as_mut().unwrap()[8..10].fill(0);
    let bare = DrafterPlan::from_probe(PathBuf::from("/packs/dflash2"), &bare)
        .expect("the convolution is not part of the required geometry")
        .unwrap();
    assert_eq!((bare.conv_taps, bare.conv_group_size), (1, 1));
    assert_eq!(
        format!("{:#}", plan(2, 3).unwrap_err()),
        "the drafter pack in '/packs/dflash2': drafter KV heads 3 do not divide into 2 equal \
         slices, and 2 cards are not a multiple of them"
    );
}

#[test]
fn a_drafter_whose_ring_cannot_hold_a_round_is_refused_by_name() {
    assert!(drafter().check_rounds(MTP_STEPS).is_ok());
    let no_window = DrafterPlan {
        sliding_window: 0,
        ..drafter()
    };
    let err = no_window.check_rounds(MTP_STEPS).unwrap_err().to_string();
    assert!(
        err.contains("/packs/dflash2") && err.contains("window of 0 positions"),
        "{err}"
    );
    // A round of one token more than a page of the ring.
    let err = drafter()
        .check_rounds(crate::DRAFT_RING_PAGE)
        .unwrap_err()
        .to_string();
    assert!(err.contains("rounds of 17 tokens"), "{err}");
}

fn stage_budget(share: StageShare, with_drafter: bool) -> (VramBudget, ModelConfig) {
    stage_budget_of(share, with_drafter.then(drafter).as_ref())
}

fn stage_budget_of(share: StageShare, plan: Option<&DrafterPlan>) -> (VramBudget, ModelConfig) {
    stage_budget_embed(share, plan, false)
}

/// The budget of `share` with the drafter `plan`, the embedding on the card or in host RAM.
fn stage_budget_embed(
    share: StageShare,
    plan: Option<&DrafterPlan>,
    embed_on_host: bool,
) -> (VramBudget, ModelConfig) {
    stage_budget_at(1, share, plan, embed_on_host)
}

/// The budget of `share` on one card of a stage of `width` cards.
fn stage_budget_at(
    width: usize,
    share: StageShare,
    plan: Option<&DrafterPlan>,
    embed_on_host: bool,
) -> (VramBudget, ModelConfig) {
    stage_budget_for(width, MAX_CONTEXT, share, plan, embed_on_host)
}

/// The budget of `share` on one card for a context of `max_context` tokens.
fn stage_budget_ctx(
    max_context: usize,
    share: StageShare,
    plan: Option<&DrafterPlan>,
) -> (VramBudget, ModelConfig) {
    stage_budget_for(1, max_context, share, plan, false)
}

pub(crate) fn stage_budget_for(
    width: usize,
    max_context: usize,
    share: StageShare,
    plan: Option<&DrafterPlan>,
    embed_on_host: bool,
) -> (VramBudget, ModelConfig) {
    let cfg = glm_config().unwrap();
    let mut config = EngineConfig {
        max_concurrency: 1,
        max_context,
        stage_layout: StageLayout::uniform(width, 2).unwrap(),
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    };
    config.host_memory.embed_on_host = embed_on_host;
    let spec = SpecBudget::new(SpecAccelPolicy::DFlash2Parallel, MTP_STEPS).with_drafter(plan);
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &GlmWeightLayout::new(&cfg, width).unwrap(),
        spec,
        1,
        PREFILL_CHUNK,
        false,
        0,
        share,
        49152 * MIB,
        48800 * MIB,
    );
    (budget, cfg)
}

/// A last stage of 5 layers (40..45) on a 48 GiB card, which holds the drafter and has room left
/// for KV afterwards. (The real stage 4 of the 14,7,7,7,10 split has 10 layers and about 3 GB of
/// KV before the drafter: see the report.)
pub(crate) fn last_stage() -> StageShare {
    StageShare {
        first_layer: 40,
        num_layers: 5,
        is_first: false,
        is_last: true,
    }
}

/// The selector's buffers for 7 draft rows, rank 256 and top 16.
const SELECTOR_BYTES: u64 = 2 * 7 * 16 * 4 + 7 * 256 * 2 + 7 * 16 * 16 * 4;

/// The step the scratch is sized for: the prefill chunk is larger than a verify step.
const STEP_TOKENS: u64 = PREFILL_CHUNK as u64;

#[test]
fn the_last_stage_pays_for_the_drafters_pack_ring_scratch_and_taps() {
    let (without, cfg) = stage_budget(last_stage(), false);
    let (with, _) = stage_budget(last_stage(), true);
    let hidden = cfg.hidden_size as u64;

    // The pack counts as weights.
    assert_eq!(
        with.estimated_weights_bytes - without.estimated_weights_bytes,
        PACK_BYTES
    );

    // Taps held on the last stage: all five, FP16 [step tokens, hidden].
    let taps = 5 * STEP_TOKENS * hidden * 2;
    // KV ring: 2 state slots (one sequence plus the dummy); a round writes 7 positions beyond the
    // committed ones, so a slot needs ceil((2048 + 7 + 15) / 16) = 130 pages, plus one dummy page.
    let pages_per_slot = (2048u64 + 7 + 15).div_ceil(16);
    assert_eq!(pages_per_slot, 130);
    let blocks = pages_per_slot * 2 + 1;
    // K and V of 5 layers, 16 tokens, 8 heads of 128, FP16.
    let block_bytes = 5 * 2 * 16 * 8 * 128 * 2;
    let ring = blocks * block_bytes;
    // The engine's and the runner's buffers (the taps themselves are the stage's, counted above)
    // and the candidate selector's (7 draft rows: two Top-16 lists of FP32, the FP16 projection to
    // rank 256 and the 16 x 16 FP32 edge scores). Nothing else: no margin stands in for a buffer.
    let engine = engine_by_hand(1024, 4096, 12288, MAX_CONTEXT as u64) + SELECTOR_BYTES;
    assert_eq!(
        with.activation_workspace_bytes - without.activation_workspace_bytes,
        taps + ring + engine
    );

    // The deducted bytes come off the KV: whole blocks of the stage's MLA layers.
    let deducted = PACK_BYTES + taps + ring + engine;
    let lost = (without.num_kv_blocks - with.num_kv_blocks) as u64;
    let expected = deducted / with.kv_block_bytes;
    assert!(
        lost == expected || lost == expected + 1,
        "{lost} KV blocks lost, {deducted} bytes at {} per block expected {expected}",
        with.kv_block_bytes
    );
    assert!(lost > 0);
}

/// One card of a last stage of two holds half the drafter's heads and FFN width (16 query and 4
/// KV heads of 128, FFN 6144): the ring, the context K/V, the activations and the INT8 copies of
/// the divided projections follow that, the taps, the tap projection, the workspace and the margin
/// do not. The pack counts as the arena of the rank's own file says.
#[test]
fn a_card_of_a_last_stage_of_two_pays_for_its_share_of_the_drafter() {
    let (without, cfg) = stage_budget_at(2, last_stage(), None, false);
    let (with, _) = stage_budget_at(2, last_stage(), Some(&drafter_cut_for(2)), false);
    let hidden = cfg.hidden_size as u64;
    assert_eq!(
        with.estimated_weights_bytes - without.estimated_weights_bytes,
        PACK_BYTES
    );

    let taps = 5 * STEP_TOKENS * hidden * 2;
    // The same 261 ring pages as on one card, with 4 KV heads.
    let ring = 261 * (5 * 2 * 16 * 4 * 128 * 2);
    let h = 4096u64;
    // The lists the two cards exchange: the card's own packed list, one of each card, and the
    // merged values and ids.
    let exchanged = (1 + 2) * 7 * 16 * 8 + 2 * 7 * 16 * 4;
    let engine = engine_by_hand(512, 2048, 6144, MAX_CONTEXT as u64) + SELECTOR_BYTES + exchanged;
    assert_eq!(
        with.activation_workspace_bytes - without.activation_workspace_bytes,
        taps + ring + engine
    );

    // Against one card alone: the ring halves, the engine's scratch shrinks by the divided parts.
    let (alone_without, _) = stage_budget_at(1, last_stage(), None, false);
    let (alone_with, _) = stage_budget_at(1, last_stage(), Some(&drafter()), false);
    let alone = alone_with.activation_workspace_bytes - alone_without.activation_workspace_bytes;
    // The halves of the ring, of the K/V of a step, of the Q and FFN activations, of the SwiGLU's
    // scratch, of the codes of the divided projections, and of their scales: 32 groups of the
    // hidden inputs for the outputs that went (Q/K/V, K/V, gate/up, K/V of all layers), and the
    // groups that went of the output projection (16 of 32) and of the FFN's down (48 of 96).
    let silu = |ffn: i32| onecat_ops::spec::silu_mul_scratch_bytes(8, ffn) as u64;
    let saved = 261 * (5 * 2 * 16 * 4 * 128 * 2)
        + (STEP_TOKENS * 512 * 4 + 8 * 5 * 2 * 512 * 2)
        + 8 * (2048 * 4 + 6144 * 6)
        + (silu(12288) - silu(6144))
        + 5 * ((2048 + 2 * 512) * h + 2 * 512 * h + h * 2048 + 3 * 6144 * h)
        + 5 * 2 * 512 * h
        + 2 * (5 * (32 * ((2048 + 2 * 512) + 2 * 512 + 2 * 6144) + 16 * h + 48 * h)
            + 32 * 5 * 2 * 512)
        - exchanged;
    assert_eq!(alone - (taps + ring + engine), saved);
}

/// The GLM drafter keeps a page-table entry for every 16 positions of the context, so a longer
/// context costs the last stage those bytes. Its cos/sin rows are those of a step, the same at
/// every context; a drafter that keeps the table of every position pays 128 FP32 values for each.
#[test]
fn the_drafters_page_table_grows_with_the_context_and_its_position_rows_do_not() {
    let cost_at = |max_context: usize| {
        let (without, _) = stage_budget_ctx(max_context, last_stage(), None);
        let (with, _) = stage_budget_ctx(max_context, last_stage(), Some(&drafter()));
        with.activation_workspace_bytes - without.activation_workspace_bytes
    };
    // 50 000 - 512 pages of one i32.
    assert_eq!(cost_at(800_000) - cost_at(MAX_CONTEXT), (50_000 - 512) * 4);
    let rope_rows = |max_context: usize, per_step: bool| {
        drafter()
            .engine_bytes(1, 1024, max_context, per_step)
            .rope_rows
    };
    // A step of 1024 positions and a round of 8 rows, and the row numbers of the step.
    assert_eq!(rope_rows(800_000, true), (1024 + 8) * 128 * 4 + 1024 * 4);
    assert_eq!(rope_rows(MAX_CONTEXT, true), rope_rows(800_000, true));
    // A round longer than a step numbers its own rows.
    assert_eq!(
        drafter().engine_bytes(1, 4, MAX_CONTEXT, true).rope_rows,
        (4 + 8) * 128 * 4 + 8 * 4
    );
    // The table of every position.
    assert_eq!(rope_rows(800_000, false), 409_600_000);
    assert_eq!(rope_rows(MAX_CONTEXT, false), 8192 * 128 * 4);
}

/// The INT8 copies of the projections are counted buffer by buffer: 1120 MiB of codes and 17.5 MiB
/// of scales on one card, of which the ten convolution projections hold 40 MiB and 0.625 MiB.
#[test]
fn the_int8_copies_of_every_projection_are_counted() {
    let bytes = drafter().engine_bytes(1, 1024, MAX_CONTEXT, ROPE_PER_STEP);
    assert_eq!(bytes.int8_codes, 1120 * MIB);
    assert_eq!(bytes.int8_scales, 35 * MIB / 2);
    // With one coefficient per side a convolution projection has 2 outputs, no multiple of 32:
    // the engine keeps no copy of it, and the plan counts none.
    let one_coefficient = DrafterPlan {
        conv_taps: 1,
        conv_group_size: 4096,
        ..drafter()
    };
    let without = one_coefficient.engine_bytes(1, 1024, MAX_CONTEXT, ROPE_PER_STEP);
    assert_eq!(bytes.int8_codes - without.int8_codes, 40 * MIB);
    assert_eq!(bytes.int8_codes - without.int8_codes, 10 * 1024 * 4096);
    assert_eq!(bytes.int8_scales - without.int8_scales, 10 * 32 * 1024 * 2);
}

#[test]
fn the_selector_is_counted_only_when_the_pack_carries_one() {
    let plain = DrafterPlan {
        selector_rank: 0,
        ..drafter()
    };
    assert_eq!(SELECTOR_BYTES, 11_648);
    assert_eq!(drafter().selector_bytes(1), SELECTOR_BYTES);
    assert_eq!(plain.selector_bytes(1), 0);
    let engine = |plan: &DrafterPlan| plan.engine_bytes(1, 1024, MAX_CONTEXT, ROPE_PER_STEP);
    assert_eq!(engine(&drafter()).selector, SELECTOR_BYTES);
    assert_eq!(
        engine(&drafter()).total() - engine(&plain).total(),
        SELECTOR_BYTES
    );
    // Rows grow with the batch.
    assert_eq!(drafter().selector_bytes(3), 3 * SELECTOR_BYTES);

    let (without, _) = stage_budget_of(last_stage(), Some(&plain));
    let (with, _) = stage_budget_of(last_stage(), Some(&drafter()));
    assert_eq!(
        with.activation_workspace_bytes - without.activation_workspace_bytes,
        SELECTOR_BYTES
    );
}

#[test]
fn a_stage_before_the_last_holds_only_the_taps_it_has_seen() {
    // Stage 1 (layers 14..21) has the taps after layers 5 and 14 behind it or in it, so it holds
    // two; it has no drafter.
    let share = StageShare {
        first_layer: 14,
        num_layers: 7,
        is_first: false,
        is_last: false,
    };
    let (without, cfg) = stage_budget(share, false);
    let (with, _) = stage_budget(share, true);
    assert_eq!(
        with.estimated_weights_bytes,
        without.estimated_weights_bytes
    );
    assert_eq!(
        with.activation_workspace_bytes - without.activation_workspace_bytes,
        2 * STEP_TOKENS * cfg.hidden_size as u64 * 2
    );
}

/// `max_context == 0` resolves to at most the model's own context, and the runner sizes the
/// drafter's tables for the resolved one: the plan counts them for the model's context, not for
/// no position.
#[test]
fn an_auto_context_counts_the_drafters_tables_for_the_models_own_context() {
    let cost_at = |max_context: usize| {
        let (without, _) = stage_budget_ctx(max_context, last_stage(), None);
        let (with, _) = stage_budget_ctx(max_context, last_stage(), Some(&drafter()));
        with.activation_workspace_bytes - without.activation_workspace_bytes
    };
    let native = glm_config().unwrap().max_position_embeddings;
    assert!(native > MAX_CONTEXT);
    assert_eq!(cost_at(0), cost_at(native));
    assert!(cost_at(0) > cost_at(MAX_CONTEXT));
}

#[test]
fn without_a_drafter_the_budget_is_unchanged() {
    let (plain, _) = stage_budget(last_stage(), false);
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 1,
        max_context: MAX_CONTEXT,
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    };
    let again = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &GlmWeightLayout::new(&cfg, 1).unwrap(),
        SpecBudget::new(SpecAccelPolicy::DFlash2Parallel, MTP_STEPS),
        1,
        PREFILL_CHUNK,
        false,
        0,
        last_stage(),
        49152 * MIB,
        48800 * MIB,
    );
    assert_eq!(plain.num_kv_blocks, again.num_kv_blocks);
    assert_eq!(plain.estimated_weights_bytes, again.estimated_weights_bytes);
}

/// With `--embed-on-host` the drafter's embedding table leaves the card: the last stage counts
/// the pack without it, and the KV blocks it frees are the table's bytes (to whole blocks).
#[test]
fn the_drafters_embedding_is_not_counted_on_the_card_with_embed_on_host() {
    let plan = drafter();
    assert_eq!(plan.vram_arena_bytes(false, 1), PACK_BYTES);
    assert_eq!(plan.vram_arena_bytes(true, 1), PACK_BYTES - EMBEDDING_BYTES);
    let (on_card, _) = stage_budget_embed(last_stage(), Some(&plan), false);
    let (on_host, _) = stage_budget_embed(last_stage(), Some(&plan), true);
    assert_eq!(
        on_card.estimated_weights_bytes - on_host.estimated_weights_bytes,
        EMBEDDING_BYTES
    );
    let gained = (on_host.num_kv_blocks - on_card.num_kv_blocks) as u64;
    let expected = EMBEDDING_BYTES / on_host.kv_block_bytes;
    assert!(
        gained == expected || gained == expected + 1,
        "{gained} KV blocks gained, {EMBEDDING_BYTES} bytes at {} per block expected {expected}",
        on_host.kv_block_bytes
    );
}

/// A pack without the table has nothing to keep on the host, whatever the flag says.
#[test]
fn a_pack_without_the_embedding_keeps_all_its_bytes_on_the_card() {
    let plan = DrafterPlan {
        embedding_bytes: 0,
        ..drafter()
    };
    assert!(plan.host_resident_tensors(true, 1).is_empty());
    assert_eq!(plan.vram_arena_bytes(true, 1), PACK_BYTES);
}
