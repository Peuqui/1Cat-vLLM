// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM stage budget deducts the DFlash2 drafter: its pack and the tap copies
// from the weights and workspace of the stage that holds them, and with them the KV blocks.
//
// The expected numbers are worked out here from the GLM drafter's geometry, not read back from the
// formulas under test.

use std::path::PathBuf;

use crate::accel::SpecAccelPolicy;
use crate::config::EngineConfig;
use crate::fixtures::{glm_config, pp_config, v100};
use crate::glm_budget;
use crate::glm_weights::GlmWeightLayout;
use crate::pp_stages::StageShare;
use crate::spec_drafter::{DrafterPlan, SpecBudget};
use crate::{ModelConfig, VramBudget};

const MIB: u64 = 1024 * 1024;
const MTP_STEPS: usize = 6;
const PREFILL_CHUNK: usize = 1024;
/// Bytes of the real drafter pack's arena, the embedding included.
const PACK_BYTES: u64 = 3_610_938_368;
/// The target embedding in the pack: 154 880 rows of 4096 FP16 values.
const EMBEDDING_BYTES: u64 = 154_880 * 4096 * 2;

/// The GLM-5.3-Flash drafter: 5 layers, hidden 4096, FFN 12288, 32 query and 8 KV heads of 128,
/// a block of 8, a window of 2048 and taps after layers 5, 14, 24, 33 and 42.
fn drafter() -> DrafterPlan {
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
        sliding_window: 2048,
        tap_layers: vec![5, 14, 24, 33, 42],
        selector_rank: 256,
    }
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
    let cfg = glm_config().unwrap();
    let mut config = EngineConfig {
        max_concurrency: 1,
        max_context: 8192,
        ..pp_config(&[v100(0), v100(1)])
    };
    config.host_memory.embed_on_host = embed_on_host;
    let spec = SpecBudget::new(SpecAccelPolicy::DFlash2Parallel, MTP_STEPS).with_drafter(plan);
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &GlmWeightLayout::new(&cfg).unwrap(),
        spec,
        1,
        PREFILL_CHUNK,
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
fn last_stage() -> StageShare {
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
    // Engine scratch: 6 tap-sized buffers (the five taps concatenated per row and the projected
    // context; the taps themselves are the stage's, counted above), the context K/V of a step,
    // the draft activations of 8 rows, the INT8 copies of every projection, the candidate
    // selector's buffers (7 draft rows:
    // two Top-16 lists of FP32, the FP16 projection to rank 256 and the 16 x 16 FP32 edge scores),
    // a 128 MiB workspace and a 64 MiB margin.
    let (h, kv, q, ffn) = (4096u64, 1024u64, 4096u64, 12288u64);
    let engine = 6 * STEP_TOKENS * h * 2
        + (STEP_TOKENS * kv * 4 + 8 * 5 * 2 * kv * 2)
        + 8 * (h * 12 + q * 4 + ffn * 6)
        + (h * 5 * h + 5 * ((q + 2 * kv) * h + 2 * kv * h + h * q + 3 * ffn * h) + 5 * 2 * kv * h)
        + SELECTOR_BYTES
        + 128 * MIB
        + 64 * MIB;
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

/// A ring of more than `i32::MAX` token rows has no size; it must leave no KV block instead of
/// overflowing into a small number.
#[test]
fn a_drafter_ring_without_a_size_counts_as_more_than_any_card() {
    let endless = DrafterPlan {
        sliding_window: i32::MAX,
        ..drafter()
    };
    assert_eq!(endless.ring_kv_bytes(2, 1 + MTP_STEPS), None);
    let (budget, _) = stage_budget_of(last_stage(), Some(&endless));
    assert_eq!(budget.num_kv_blocks, 0);
    assert_eq!(budget.activation_workspace_bytes, u64::MAX);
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
    assert_eq!(
        drafter().engine_scratch_bytes(1, 1024) - plain.engine_scratch_bytes(1, 1024),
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

#[test]
fn without_a_drafter_the_budget_is_unchanged() {
    let (plain, _) = stage_budget(last_stage(), false);
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 1,
        max_context: 8192,
        ..pp_config(&[v100(0), v100(1)])
    };
    let again = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &GlmWeightLayout::new(&cfg).unwrap(),
        SpecBudget::new(SpecAccelPolicy::DFlash2Parallel, MTP_STEPS),
        1,
        PREFILL_CHUNK,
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
    assert_eq!(plan.vram_arena_bytes(false), PACK_BYTES);
    assert_eq!(plan.vram_arena_bytes(true), PACK_BYTES - EMBEDDING_BYTES);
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
    assert!(!plan.embedding_on_host(true));
    assert_eq!(plan.vram_arena_bytes(true), PACK_BYTES);
}

/// The drafter engine drafts for one sequence however many the plan serves: from one to four
/// sequences only the drafter's KV ring grows.
#[test]
fn more_sequences_grow_the_drafters_ring_and_nothing_else_of_it() {
    let cfg = glm_config().unwrap();
    let drafter_bytes = |max_concurrency: usize| {
        let config = EngineConfig {
            max_concurrency,
            max_context: 8192,
            ..pp_config(&[v100(0), v100(1)])
        };
        let budget = |plan: Option<&DrafterPlan>| {
            let spec =
                SpecBudget::new(SpecAccelPolicy::DFlash2Parallel, MTP_STEPS).with_drafter(plan);
            glm_budget::glm_stage_budget(
                &config,
                &cfg,
                &GlmWeightLayout::new(&cfg).unwrap(),
                spec,
                1,
                PREFILL_CHUNK,
                0,
                last_stage(),
                49152 * MIB,
                48800 * MIB,
            )
            .activation_workspace_bytes
        };
        budget(Some(&drafter())) - budget(None)
    };
    let ring = |sequences: usize| {
        let slots = glm_budget::glm_state_slots(sequences) as usize;
        drafter().ring_kv_bytes(slots, 1 + MTP_STEPS).unwrap()
    };
    assert_eq!(drafter_bytes(4) - drafter_bytes(1), ring(4) - ring(1));
}
