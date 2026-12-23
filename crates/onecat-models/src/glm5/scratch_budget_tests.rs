// SPDX-License-Identifier: Apache-2.0
// The planner (`onecat-plan`, `glm_scratch.rs`) sizes the activation scratch of a GLM stage from
// formulas and the runner allocates it from the same ones; this module allocates the real scratch
// for the numbers of the real GLM-5.3-Flash `config.json` and compares the bytes with the planner's
// layout total, for a stage with and without a dense layer and for stages missing the other layer kinds.
// A buffer that is added or resized on one side only turns the test red. Needs one GPU
// (`GLM5_TEST_GPU`, default 0); no checkpoint. `the_kda_chunk_workspace_costs_no_runner_a_byte`
// compares layouts only and needs neither.

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, Session, device_free_vram};
use onecat_plan::fixtures::{glm_config, pp_config, rtx8000, v100};
use onecat_plan::{
    EngineConfig, GLM_KDA_CHUNK_MIN_WINDOW, GlmScratchBytes, GlmScratchDims, GlmStageLayers,
    GlmStageScratchBytes, GlmTpDims, INDEXER_SCORES_BUDGET_BYTES, KdaScratchBytes, ModelConfig,
    PARTNER_SESSION_BYTES, SM70ExecutionPlan, VALID_TP_WIDTHS, glm_head_scratch_bytes,
    glm_split_rows, glm_stage_scratch_bytes, glm_state_slots, indexer_score_rows,
    indexer_scores_bytes, kda_slot_bytes,
};

use super::head::lm_head_config;
use super::test_support::session;
use super::{
    Glm5HeadCapacity, Glm5LayerSpec, Glm5RunnerConfig, Glm5ScratchPlan, Glm5StageCapacity,
    Glm5StageScratch,
};
use crate::blocks::{HybridGdnPool, LmHeadWeight, UnifiedLmHead};

const MAX_TOKENS: i32 = 64;
const MAX_CONTEXT: i32 = 8192;
const MAX_SEQS: i32 = 4;

fn capacity() -> Glm5StageCapacity {
    Glm5StageCapacity {
        max_tokens: MAX_TOKENS,
        max_context: MAX_CONTEXT,
        max_seqs: MAX_SEQS,
        block_size: 16,
        num_blocks: 2,
        indexer_ring: 4,
        prefill_overlap: false,
    }
}

/// The planner's sum for `layers`, from the config alone: the indexer's score buffer is what its
/// budget allows at `MAX_CONTEXT`.
fn planned_bytes(cfg: &ModelConfig, layers: &GlmStageLayers, width: usize) -> usize {
    planned_scratch(cfg, layers, width, MAX_TOKENS as usize).total()
}

/// The planner's buffers for steps of `tokens` rows.
fn planned_scratch(
    cfg: &ModelConfig,
    layers: &GlmStageLayers,
    width: usize,
    tokens: usize,
) -> GlmStageScratchBytes {
    let max_pools = MAX_CONTEXT as usize / cfg.index_kpool;
    let rows = indexer_score_rows(tokens, max_pools, INDEXER_SCORES_BUDGET_BYTES);
    glm_stage_scratch_bytes(
        &GlmScratchDims::from_model_config(cfg, &GlmTpDims::new(cfg, width).expect("a width")),
        layers,
        tokens,
        indexer_scores_bytes(rows, max_pools),
        capacity().owned(),
    )
}

fn allocated_bytes(cfg: &ModelConfig, layers: &GlmStageLayers, width: usize) -> Result<usize> {
    let sess = session()?;
    let spec = Glm5LayerSpec::from_model_config(cfg, &GlmTpDims::new(cfg, width)?);
    let scratch =
        Glm5StageScratch::for_layers(&sess, &spec, layers, &capacity(), sess.compute_stream())?;
    Ok(scratch.allocated_bytes())
}

fn stage(cfg: &ModelConfig, range: std::ops::Range<usize>) -> GlmStageLayers {
    GlmStageLayers::from_model_config(cfg, range.start, range.len(), range.start == 0).unwrap()
}

/// The stage ranges of the split tests: the first one (dense MLP), a single MLA layer, a middle
/// one and the last one (with the head).
const SPLIT_RANGES: [std::ops::Range<usize>; 4] = [0..3, 3..4, 10..17, 30..45];

/// Step sizes of the split tests: one where the halves are longer than the step, and the prefill
/// chunks in use.
const SPLIT_STEPS: [usize; 3] = [64, 1024, 2048];

/// The partitions the planner sums for a stage of `width` cards at `tokens` rows.
fn planned_partitions(
    cfg: &ModelConfig,
    layers: &GlmStageLayers,
    width: usize,
    tokens: usize,
    overlap: bool,
) -> GlmScratchBytes {
    GlmScratchBytes {
        one_pass: planned_scratch(cfg, layers, width, tokens),
        half: glm_split_rows(overlap, width, tokens)
            .map(|rows| planned_scratch(cfg, &layers.of_half(), width, rows)),
    }
}

/// Without a GPU: the partitions the runner plans for a stage are the planner's, for every TP width,
/// stage range and step size, and a stage of one card or without the overlap plans none.
#[test]
fn the_runner_plans_the_partitions_of_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let mut splitting = 0;
    for width in VALID_TP_WIDTHS {
        let spec = Glm5LayerSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, width)?);
        for range in SPLIT_RANGES {
            let layers = stage(&cfg, range.clone());
            for (tokens, overlap) in SPLIT_STEPS
                .into_iter()
                .flat_map(|tokens| [(tokens, false), (tokens, true)])
            {
                let plan = Glm5ScratchPlan::new(
                    &spec,
                    &layers,
                    tokens as i32,
                    MAX_CONTEXT,
                    capacity().owned(),
                )
                .with_halves(&spec, &layers, overlap, MAX_CONTEXT);
                let planned = planned_partitions(&cfg, &layers, width, tokens, overlap);
                let what =
                    format!("layers {range:?}, width {width}, step {tokens}, overlap {overlap}");
                assert_eq!(plan.partitions(), planned, "{what}");
                splitting += usize::from(planned.half.is_some());
            }
        }
    }
    // Three widths of two or more cards, every range and step, with the overlap on.
    assert_eq!(splitting, 3 * SPLIT_RANGES.len() * SPLIT_STEPS.len());
    Ok(())
}

/// A stage of two or more cards that splits its prefill holds both partitions in one allocation of
/// the planner's size, and the scratch of both halves; a stage of one card, and one without the
/// overlap, holds neither. With steps of 64 rows the halves hold 96 each, so the split partition is
/// the larger one.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn scratch_of_a_splitting_stage_matches_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let sess = session()?;
    let mut splitting = 0;
    for width in VALID_TP_WIDTHS {
        let spec = Glm5LayerSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, width)?);
        for range in SPLIT_RANGES {
            let layers = stage(&cfg, range.clone());
            for (tokens, overlap) in SPLIT_STEPS
                .into_iter()
                .flat_map(|tokens| [(tokens, false), (tokens, true)])
            {
                let capacity = Glm5StageCapacity {
                    max_tokens: tokens as i32,
                    prefill_overlap: overlap,
                    ..capacity()
                };
                let stream = sess.compute_stream();
                let scratch =
                    Glm5StageScratch::for_layers(&sess, &spec, &layers, &capacity, stream)?;
                let planned = planned_partitions(&cfg, &layers, width, tokens, overlap);
                let what =
                    format!("layers {range:?}, width {width}, step {tokens}, overlap {overlap}");
                assert_eq!(scratch.allocated_bytes(), planned.total(), "{what}");
                assert_eq!(
                    scratch.split_halves().is_some(),
                    width > 1 && overlap,
                    "{what}"
                );
                if planned.half.is_some() {
                    splitting += 1;
                    if tokens == 64 {
                        assert!(planned.total() > planned.one_pass.total(), "{what}");
                    }
                }
            }
        }
    }
    assert_eq!(splitting, 3 * SPLIT_RANGES.len() * SPLIT_STEPS.len());
    Ok(())
}

/// The session half B takes: what it allocates on the card, with a GEMM of each cuBLAS route the
/// GLM layers take (`cublasGemmEx` with the handle's own workspace pool, cuBLASLt with the
/// session's), stays within the planner's reserve.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn the_session_of_half_b_fits_the_planners_reserve() -> Result<()> {
    const ROWS: i32 = 576;
    const HIDDEN: i32 = 4096;
    let main = session()?;
    let device = main.device_id();
    let input = main.alloc_buffer(ROWS as usize * HIDDEN as usize * 2)?;
    let output = main.alloc_buffer(ROWS as usize * HIDDEN as usize * 4)?;
    let gemms = |session: &Session| -> Result<()> {
        let stream = session.compute_stream();
        for fp32 in [false, true] {
            ops_linear::gemm_fp16(
                session,
                &OnecatGemmFp16Desc {
                    a: DevicePtr::from_buf(&input).as_ptr(),
                    b: DevicePtr::from_buf(&input).as_ptr(),
                    bias: std::ptr::null(),
                    c: DeviceMutPtr::from_buf(&output).as_mut_ptr(),
                    m: ROWS,
                    n: ROWS,
                    k: HIDDEN,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: fp32,
                    accumulate_fp32: fp32,
                },
                stream,
            )?;
        }
        ops_mem::stream_sync(stream)?;
        Ok(())
    };
    // The main session runs the GEMMs first: their kernels are loaded once per card and are no
    // part of what a second session takes.
    gemms(&main)?;
    let before = device_free_vram(device)?;
    let half_b = Session::new(device)?;
    gemms(&half_b)?;
    let taken = before.saturating_sub(device_free_vram(device)?);
    eprintln!(
        "the session of half B takes {taken} bytes, the planner reserves {PARTNER_SESSION_BYTES}"
    );
    assert!(
        taken > 0 && taken <= PARTNER_SESSION_BYTES as u64,
        "{taken}"
    );
    Ok(())
}

/// The scratch of a stage of two cards: the planner's sum for one rank equals what the rank
/// allocates, and an MLA stage needs less than on one card because the rank holds half of the heads
/// (`q`, `q_latent`, `o_latent`, `o_heads`).
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn scratch_of_a_stage_of_two_cards_matches_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    for range in [0..3, 3..4, 10..17] {
        let layers = stage(&cfg, range.clone());
        let two = allocated_bytes(&cfg, &layers, 2)?;
        assert_eq!(
            two,
            planned_bytes(&cfg, &layers, 2),
            "layers {range:?} at width 2"
        );
        let one = allocated_bytes(&cfg, &layers, 1)?;
        assert!(
            two < one,
            "layers {range:?}: {two} B on a rank of two, {one} B on one card"
        );
        eprintln!("layers {range:?}: scratch {one} B on one card, {two} B per rank of two");
    }
    Ok(())
}

/// Layers 10..17 of the 5-stage plan: five KDA and two MLA layers, no dense MLP.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn scratch_of_a_stage_without_dense_layer_matches_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let layers = stage(&cfg, 10..17);
    assert!(layers.has_kda && layers.has_mla && layers.has_moe);
    assert!(!layers.has_dense && !layers.is_first);
    assert_eq!(
        allocated_bytes(&cfg, &layers, 1)?,
        planned_bytes(&cfg, &layers, 1)
    );
    Ok(())
}

/// Layers 0..10: the embedding, three dense layers and MoE layers after them.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn scratch_of_a_stage_with_dense_layers_matches_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let layers = stage(&cfg, 0..10);
    assert!(layers.has_dense && layers.has_moe && layers.is_first);
    assert_eq!(
        allocated_bytes(&cfg, &layers, 1)?,
        planned_bytes(&cfg, &layers, 1)
    );

    // Without the dense layer the stage allocates what the planner gives it for that, too.
    let without_dense = GlmStageLayers {
        has_dense: false,
        ..layers
    };
    assert_eq!(
        allocated_bytes(&cfg, &without_dense, 1)?,
        planned_bytes(&cfg, &without_dense, 1)
    );
    Ok(())
}

/// Stages that miss a layer kind allocate nothing for it: layers 0..3 are KDA with dense MLPs
/// (no MLA, no MoE), layer 3 alone is MLA with a MoE (no KDA, no dense).
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn stages_without_a_layer_kind_allocate_no_scratch_for_it() -> Result<()> {
    let cfg = glm_config()?;
    let kda_dense = stage(&cfg, 0..3);
    assert!(kda_dense.has_kda && kda_dense.has_dense);
    assert!(!kda_dense.has_mla && !kda_dense.has_moe);
    assert_eq!(
        allocated_bytes(&cfg, &kda_dense, 1)?,
        planned_bytes(&cfg, &kda_dense, 1)
    );
    let mla_moe = stage(&cfg, 3..4);
    assert!(mla_moe.has_mla && mla_moe.has_moe);
    assert!(!mla_moe.has_kda && !mla_moe.has_dense);
    assert_eq!(
        allocated_bytes(&cfg, &mla_moe, 1)?,
        planned_bytes(&cfg, &mla_moe, 1)
    );
    Ok(())
}

/// The last stage's head: the `UnifiedLmHead` buffers of a rank of a stage of one and of two cards
/// (the head cut by vocabulary rows, with the gather buffer of the full logits) equal the planner's
/// term (the other three buffers of `Glm5Head` are allocated from the same function).
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn lm_head_buffers_match_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let sess = session()?;
    let rows = 4;
    let capacity = Glm5HeadCapacity {
        max_logit_rows: rows,
        lm_head_policy: onecat_plan::LmHeadAccelPolicy::Fp16Sharded,
        top1_policy: onecat_plan::LmHeadTop1Policy::DeviceArgmax,
    };
    // Only the weight's pointer decides that the head is active; it is never read here.
    let weight = sess.alloc_buffer(16)?;
    for width in [1, 2] {
        let tp = GlmTpDims::new(&cfg, width)?;
        for rank in 0..width {
            let head = UnifiedLmHead::new(
                &sess,
                lm_head_config(
                    cfg.vocab_size as i32,
                    cfg.hidden_size as i32,
                    &capacity,
                    &tp,
                    rank,
                    LmHeadWeight::RawFp16(onecat_ops::DevicePtr::from_buf(&weight)),
                ),
                sess.compute_stream(),
            )?;
            assert_eq!(head.is_sharded(), width > 1);
            let allocated: usize = [
                &head.d_last_hidden,
                &head.d_logits,
                &head.d_full_logits,
                &head.d_local_max_vals,
                &head.d_local_max_ids,
                &head.d_gather_max_vals,
                &head.d_gather_max_ids,
                &head.d_local_argmax_packed,
                &head.d_gather_argmax_packed,
                &head.d_verify_tokens,
            ]
            .iter()
            .map(|buffer| buffer.len())
            .sum();
            assert_eq!(
                allocated,
                glm_head_scratch_bytes(rows, cfg.hidden_size, cfg.vocab_size, &tp).lm_head,
                "width {width} rank {rank}"
            );
        }
    }
    Ok(())
}

/// The planner's slot count of the recurrent state and the indexer rings is the physical slot
/// count of the `HybridGdnPool` the runner allocates for `max_batch` sequences, and one KDA slot
/// costs what the planner counts.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn state_slots_match_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &super::stage_tests::whole_stage(&cfg));
    let sess = session()?;
    let max_batch = 4;
    let pool = HybridGdnPool::alloc(
        &sess,
        &spec.kda.pool_config(1, max_batch, 0),
        sess.compute_stream(),
    )?;
    assert_eq!(pool.phys_total_slots as u64, glm_state_slots(max_batch));
    let layer = &pool.layers[0];
    assert_eq!(
        (layer.conv_state.len() + layer.ssm_state.len()) as u64,
        glm_state_slots(max_batch) * kda_slot_bytes(&cfg, cfg.linear_num_value_heads)
    );
    Ok(())
}

/// The scratch a runner cuts for `layers` and `capacity` (`Glm5ScratchPlan`, with the indexer's
/// score buffer and owned-block lists of that capacity) is no byte larger than without the
/// workspace of the chunked KDA prefill. Returns the window of the slot in chunks.
fn chunk_window_of_a_free_workspace(
    spec: &Glm5LayerSpec,
    layers: &GlmStageLayers,
    capacity: &Glm5StageCapacity,
) -> i32 {
    let what = format!("{layers:?}, {capacity:?}");
    let plan = Glm5ScratchPlan::new(
        spec,
        layers,
        capacity.max_tokens,
        capacity.max_context,
        capacity.owned(),
    );
    let without = GlmStageScratchBytes {
        kda: KdaScratchBytes {
            chunk: 0,
            ..plan.bytes.kda
        },
        ..plan.bytes
    };
    let layout = plan.bytes.layout();
    assert_eq!(
        layout.layout.total(),
        without.layout().layout.total(),
        "{what}"
    );
    let slot = layout.slots.kda.chunk;
    assert!(slot.bytes >= plan.bytes.kda.chunk, "{what}");
    let window = ops_ssm::kda_chunk_window_chunks(slot.bytes, spec.kda.num_heads);
    // Chunks of the longest sequence the chunk kernel can take in a step: none below its shortest.
    let full = ops_ssm::kda_chunk_count(&[0, capacity.max_tokens], 1)
        .unwrap()
        .chunks;
    assert!(
        window >= GLM_KDA_CHUNK_MIN_WINDOW.min(full),
        "{what}: a window of {window} chunks"
    );
    window
}

/// The workspace of the chunked KDA prefill costs no runner a byte: with the sizes a runner really
/// asks for (the score buffer of its context, the owned-block lists of its sequences), not only
/// with the planner's upper bounds, every stage shape with KDA layers keeps the scratch it has
/// without that workspace and runs a window of at least `GLM_KDA_CHUNK_MIN_WINDOW` chunks. The
/// stages of the five-card plan are among them, with the config the runner takes from the plan.
/// No GPU.
#[test]
fn the_kda_chunk_workspace_costs_no_runner_a_byte() -> Result<()> {
    const STEP_TOKENS: [i32; 8] = [1, 64, 256, 512, 1024, 2048, 4096, 8192];
    const CONTEXTS: [i32; 4] = [256, 8192, 65_536, 1_048_576];
    const SEQUENCES: [i32; 3] = [1, 4, 64];
    let cfg = glm_config()?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1)?);
    let mut smallest: Option<(i32, String)> = None;
    let mut note = |window: i32, max_tokens: i32, what: String| {
        if max_tokens >= GLM_KDA_CHUNK_MIN_WINDOW * ops_ssm::KDA_CHUNK_TOKENS
            && smallest.as_ref().is_none_or(|(least, _)| window < *least)
        {
            smallest = Some((window, what));
        }
    };
    let mut shapes = 0;
    for flags in 0u8..32 {
        let held = |bit: u8| flags & (1 << bit) != 0;
        let layers = GlmStageLayers {
            is_first: held(0),
            has_kda: true,
            has_mla: held(1),
            has_dense: held(2),
            has_moe: held(3),
            is_last: held(4),
        };
        for max_tokens in STEP_TOKENS {
            for max_context in CONTEXTS {
                for max_seqs in SEQUENCES {
                    let capacity = Glm5StageCapacity {
                        max_tokens: max_tokens.max(max_seqs),
                        max_context,
                        max_seqs,
                        block_size: 16,
                        num_blocks: 2,
                        indexer_ring: 4,
                        prefill_overlap: false,
                    };
                    let window = chunk_window_of_a_free_workspace(&spec, &layers, &capacity);
                    note(
                        window,
                        capacity.max_tokens,
                        format!("{layers:?}, {capacity:?}"),
                    );
                    shapes += 1;
                }
            }
        }
    }
    assert_eq!(
        shapes,
        32 * STEP_TOKENS.len() * CONTEXTS.len() * SEQUENCES.len()
    );

    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        ..pp_config(&cards)?
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &cfg)?;
    let runner = Glm5RunnerConfig::from_plan(&plan, &cfg)?;
    let stages = &plan.pp_stages.as_ref().expect("pipeline plan").stages;
    let mut with_kda = 0;
    for planned in stages {
        let layers = stage(
            &cfg,
            planned.first_layer..planned.first_layer + planned.num_layers,
        );
        if !layers.has_kda {
            continue;
        }
        with_kda += 1;
        let capacity = Glm5StageCapacity {
            max_tokens: runner.max_step_tokens as i32,
            max_context: runner.max_context as i32,
            max_seqs: runner.max_batch as i32,
            block_size: runner.block_size as i32,
            num_blocks: runner.kv_blocks as i32,
            indexer_ring: 4,
            prefill_overlap: false,
        };
        let window = chunk_window_of_a_free_workspace(&spec, &layers, &capacity);
        eprintln!(
            "stage {} of the five-card plan ({} tokens per step, context {}): window of {window} chunks",
            planned.stage, capacity.max_tokens, capacity.max_context
        );
        note(
            window,
            capacity.max_tokens,
            format!("stage {} of the five-card plan", planned.stage),
        );
    }
    assert!(with_kda > 0, "no stage of the five-card plan holds KDA");
    let (window, what) = smallest.expect("no step of a minimum window");
    eprintln!("smallest window of a step of at least the minimum window: {window} chunks ({what})");
    Ok(())
}
