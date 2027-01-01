// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the GLM-5.3-Flash pipeline-stage runner with real weights. Environment as in
// `stage_tests.rs`; the tests are `#[ignore]`d: they need the checkpoint.
//
// * metadata: what `prepare_step`, `prepare_graph_capture` and `prepare_graph_replay` leave on the
//   device (tokens, positions, block table, slots, token-to-sequence map) and the slot reset.
// * first stage: the runner (embedding, four layers, three steps of 20, 1 and 3 tokens) against the
//   reference `Glm5Stage` path on the same weights, compared on the streams the stage hands over;
//   a prefill of 150 tokens shows that the runner hands its KDA layers the chunk count of the step.
// * last stage: the runner (layer 44, LM head) fed through the handover buffer against the
//   reference `Glm5Stage` followed by `Glm5Head`, compared on the logits; greedy argmax on top.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig};

use super::stage_tests::{load_arena, pack_config, token_ids};
use super::test_support::{
    activations, checkpoint, download, f16_to_f32, f32s, read_streams, session, upload, whole_stage,
};
use super::{
    Glm5Head, Glm5HeadCapacity, Glm5LayerSpec, Glm5Runner, Glm5RunnerConfig, Glm5Stage,
    Glm5StageCapacity, Glm5StageScratch, Glm5StageState,
};
use crate::blocks::HybridGdnPool;
use crate::{ModelRunner, PipelineStage, StepInput, VisionStepInput};

const SLOT: i32 = 1;
const BLOCK_TABLE: [i32; 4] = [3, 1, 2, 0];
pub(super) const BLOCK_SIZE: usize = 16;
pub(super) const MAX_CONTEXT: usize = 64;
pub(super) const MAX_BATCH: usize = 4;
pub(super) const MAX_STEP_TOKENS: usize = 24;
pub(super) const STREAMS: usize = 4;

/// A config whose KV budget is exactly the four table blocks plus the padding block.
pub(super) fn config(cfg: &ModelConfig) -> Glm5RunnerConfig {
    Glm5RunnerConfig {
        tp: whole_stage(cfg).expect("a stage of one card divides every dimension"),
        max_step_tokens: MAX_STEP_TOKENS,
        max_batch: MAX_BATCH,
        max_context: MAX_CONTEXT,
        prefix_slots: 0,
        block_size: BLOCK_SIZE,
        kv_blocks: BLOCK_TABLE.len() + 1,
        spec_tokens: 0,
        tap_layers: Vec::new(),
        drafter_host_tensors: Vec::new(),
        drafter_scratch: None,
        lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
        top1_policy: LmHeadTop1Policy::DeviceArgmax,
        two_part_min_tokens: None,
    }
}

pub(super) fn empty_step() -> StepInput {
    StepInput {
        token_ids: Vec::new(),
        positions: Vec::new(),
        slot_mapping: Vec::new(),
        block_table: Vec::new(),
        max_blocks_per_seq: 0,
        seq_lens: Vec::new(),
        query_start_loc: Vec::new(),
        state_slots: Vec::new(),
        reset_state_slots: Vec::new(),
        logit_token_indices: Vec::new(),
        num_seqs: 0,
        num_tokens: 0,
        max_q_len: 0,
        max_kv_len: 0,
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

/// One sequence's part of a step.
pub(super) struct Row<'a> {
    pub(super) slot: i32,
    /// Its KV blocks; every row of a step names as many.
    pub(super) blocks: &'a [i32],
    pub(super) start: usize,
    pub(super) tokens: &'a [i32],
    pub(super) reset: bool,
}

/// The step of the sequences `rows`, one after the other. No logit rows are asked for.
pub(super) fn sequences_step(rows: &[Row]) -> StepInput {
    let mut step = empty_step();
    step.query_start_loc.push(0);
    for row in rows {
        let end = row.start + row.tokens.len();
        step.token_ids.extend_from_slice(row.tokens);
        step.positions.extend((row.start..end).map(|p| p as i32));
        step.block_table.extend_from_slice(row.blocks);
        step.max_blocks_per_seq = row.blocks.len() as i32;
        step.seq_lens.push(end as i32);
        step.query_start_loc.push(step.token_ids.len() as i32);
        step.state_slots.push(row.slot);
        if row.reset {
            step.reset_state_slots.push(row.slot);
        }
        step.max_q_len = step.max_q_len.max(row.tokens.len() as i32);
        step.max_kv_len = step.max_kv_len.max(end as i32);
    }
    step.num_seqs = rows.len() as i32;
    step.num_tokens = step.token_ids.len() as i32;
    step.is_pure_decode = step.max_q_len == 1;
    step
}

/// One sequence in `SLOT` continuing at `start` with `tokens`.
pub(super) fn single_sequence_step(tokens: &[i32], start: usize, reset: bool) -> StepInput {
    sequences_step(&[Row {
        slot: SLOT,
        blocks: &BLOCK_TABLE,
        start,
        tokens,
        reset,
    }])
}

pub(super) fn device_ints(sess: &Session, buf: &DeviceBuffer, len: usize) -> Result<Vec<i32>> {
    download::<i32>(sess, buf, len)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn step_metadata_lands_on_the_device() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "43,2", 1)?;
    let mut runner = Glm5Runner::new(&sess, arena, &cfg, &config(&cfg), 0)?;
    assert_eq!(runner.usable_kv_blocks(), BLOCK_TABLE.len());
    assert_eq!(runner.usable_gdn_slots(), MAX_BATCH);

    // Slot 2 holds state of an earlier sequence, slot 0 too; only slot 2 is reset.
    let conv_slot_bytes = runner.kda_pool.conv_slot_bytes;
    ops_mem::memset_async(
        DeviceMutPtr::from_buf(&runner.kda_pool.layers[0].conv_state),
        0x11,
        MAX_BATCH * conv_slot_bytes,
        stream,
    )?;

    // Two sequences: 5 new tokens at position 0 in slot 2, 3 new tokens from position 7 in slot 0.
    let step = StepInput {
        token_ids: vec![10, 11, 12, 13, 14, 20, 21, 22],
        positions: vec![0, 1, 2, 3, 4, 7, 8, 9],
        block_table: vec![3, 1, 2, 0, 1, 0, -1, -1],
        max_blocks_per_seq: 4,
        seq_lens: vec![5, 10],
        query_start_loc: vec![0, 5, 8],
        state_slots: vec![2, 0],
        reset_state_slots: vec![2],
        logit_token_indices: vec![4, 7],
        num_seqs: 2,
        num_tokens: 8,
        max_q_len: 5,
        max_kv_len: 10,
        ..empty_step()
    };
    runner.prepare_step(&sess, &step, stream)?;
    let io = &runner.step_io;
    assert_eq!(device_ints(&sess, &io.d_token_ids, 8)?, step.token_ids);
    assert_eq!(device_ints(&sess, &io.d_positions, 8)?, step.positions);
    assert_eq!(device_ints(&sess, &io.d_block_table, 8)?, step.block_table);
    assert_eq!(device_ints(&sess, &io.d_seq_lens, 2)?, step.seq_lens);
    assert_eq!(
        device_ints(&sess, &io.d_query_start_loc, 3)?,
        step.query_start_loc
    );
    assert_eq!(device_ints(&sess, &io.d_state_slots, 2)?, [2, 0]);
    assert_eq!(
        device_ints(&sess, &io.d_token_to_seq, 8)?,
        [0, 0, 0, 0, 0, 1, 1, 1]
    );
    let conv = download::<u8>(
        &sess,
        &runner.kda_pool.layers[0].conv_state,
        MAX_BATCH * conv_slot_bytes,
    )?;
    let slot = |s: usize| &conv[s * conv_slot_bytes..(s + 1) * conv_slot_bytes];
    assert!(slot(2).iter().all(|&b| b == 0), "slot 2 was not reset");
    assert!(slot(0).iter().all(|&b| b == 0x11), "slot 0 was reset");
    assert!(slot(3).iter().all(|&b| b == 0x11), "slot 3 was reset");

    // Graph capture and replay of a decode bucket of 4 with two real sequences.
    let dims = runner.prepare_graph_capture(&sess, MAX_BATCH, stream)?;
    assert_eq!((dims.num_seqs, dims.num_tokens), (4, 4));
    assert_eq!(
        dims.max_blocks_per_seq,
        (MAX_CONTEXT / BLOCK_SIZE + 1) as i32
    );
    let decode = StepInput {
        token_ids: vec![30, 31],
        positions: vec![7, 9],
        block_table: vec![3, 1, 2, 0, 1, 0, -1, -1],
        max_blocks_per_seq: 4,
        seq_lens: vec![8, 10],
        query_start_loc: vec![0, 1, 2],
        state_slots: vec![2, 0],
        num_seqs: 2,
        num_tokens: 2,
        max_q_len: 1,
        max_kv_len: 10,
        is_pure_decode: true,
        ..empty_step()
    };
    runner.prepare_graph_replay(&sess, &decode, MAX_BATCH, stream)?;
    let io = &runner.step_io;
    let stride = dims.max_blocks_per_seq as usize;
    let (dummy_block, dummy_slot) = (BLOCK_TABLE.len() as i32, MAX_BATCH as i32);
    assert_eq!(device_ints(&sess, &io.d_token_ids, 4)?, [30, 31, 0, 0]);
    assert_eq!(device_ints(&sess, &io.d_positions, 4)?, [7, 9, 0, 0]);
    assert_eq!(device_ints(&sess, &io.d_seq_lens, 4)?, [8, 10, 1, 1]);
    assert_eq!(
        device_ints(&sess, &io.d_query_start_loc, 5)?,
        [0, 1, 2, 3, 4]
    );
    assert_eq!(
        device_ints(&sess, &io.d_state_slots, 4)?,
        [2, 0, dummy_slot, dummy_slot]
    );
    assert_eq!(device_ints(&sess, &io.d_token_to_seq, 4)?, [0, 1, 2, 3]);
    let table = device_ints(&sess, &io.d_block_table, 4 * stride)?;
    assert_eq!(&table[..4], [3, 1, 2, 0]);
    assert_eq!(table[4], -1, "the stale entry beyond the row's blocks");
    assert_eq!(&table[stride..stride + 2], [1, 0]);
    for row in [2, 3] {
        assert_eq!(table[row * stride], dummy_block, "padding row {row}");
        assert!(
            table[row * stride + 1..(row + 1) * stride]
                .iter()
                .all(|&b| b == -1)
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_runner_matches_the_stage() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "4,41", 0)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let layers = 0..4;
    let reference_arena = load_arena(&sess, &checkpoint, "4,41", 0)?;
    let reference = Glm5Stage::resolve(&sess, &reference_arena, &cfg, &spec, layers.clone())?;
    let cap = Glm5StageCapacity {
        max_tokens: MAX_STEP_TOKENS as i32,
        max_context: MAX_CONTEXT as i32,
        max_seqs: MAX_BATCH as i32,
        block_size: BLOCK_SIZE as i32,
        num_blocks: BLOCK_TABLE.len() as i32,
        indexer_ring: 16,
        drafter: None,
    };
    let pool = HybridGdnPool::alloc(&sess, &reference.kda_pool_config(MAX_BATCH, 0), stream)?;
    let scratch = Glm5StageScratch::new(&sess, &reference, &cap, stream)?;
    let state = Glm5StageState::new(&sess, &reference, &cap, &pool, stream)?;

    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "4,41", 0)?,
        &cfg,
        &config(&cfg),
        0,
    )?;
    assert!(runner.is_first_stage() && !runner.is_last_stage());
    assert_eq!(runner.stage_layers(), layers);
    let bytes_per_token = STREAMS * hidden * 4;
    assert_eq!(runner.handover_recv_bytes_per_token(), 0);
    assert_eq!(runner.handover_send_nbytes(7), 7 * bytes_per_token);
    let (egress, capacity) = runner.handover_egress();
    assert_eq!(capacity, MAX_STEP_TOKENS * bytes_per_token);
    assert_eq!(runner.handover_ingress().1, 0);

    let steps = [20usize, 1, 3];
    let ids = token_ids(steps.iter().sum(), cfg.vocab_size);
    let mut consumed = 0usize;
    for (n, &tokens) in steps.iter().enumerate() {
        let step = single_sequence_step(&ids[consumed..consumed + tokens], consumed, n == 0);
        // Reference: the same metadata, uploaded by hand.
        let positions = upload(&sess, &step.positions)?;
        let (ref_tokens, table, slots, offsets, sequences) = (
            upload(&sess, &step.token_ids)?,
            upload(&sess, &BLOCK_TABLE)?,
            upload(&sess, &[SLOT])?,
            upload(&sess, &step.query_start_loc)?,
            upload(&sess, &vec![0i32; tokens])?,
        );
        let batch = super::Glm5Batch {
            block_table: DevicePtr::from_buf(&table),
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets),
            token_to_seq: DevicePtr::from_buf(&sequences),
            positions: DevicePtr::from_buf(&positions),
            num_seqs: 1,
            num_tokens: tokens as i32,
            max_blocks_per_seq: BLOCK_TABLE.len() as i32,
            kda_chunks: ops_ssm::kda_chunk_count(&step.query_start_loc, 1)?,
            kda_replay: None,
        };
        reference.forward(
            &sess,
            &scratch,
            &state,
            &batch,
            DevicePtr::from_buf(&ref_tokens),
            None,
            stream,
        )?;

        runner.prepare_step(&sess, &step, stream)?;
        let logits = runner.forward_prepared(&sess, None, step.forward_dims(), None, stream)?;
        assert!(logits.is_null(), "a first stage has no logits");
        ops_mem::stream_sync(stream)?;

        let want = read_streams(&sess, scratch.streams().ptr(), tokens, hidden)?;
        let got = read_streams(&sess, egress, tokens, hidden)?;
        let (want_f, got_f) = (f32s(&want), f32s(&got));
        let rms = (want_f.iter().map(|v| v * v).sum::<f32>() / want_f.len() as f32).sqrt();
        let diff = want_f
            .iter()
            .zip(&got_f)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "step {n} ({tokens} tokens): streams rms {rms:.4}, largest difference {diff:e}, bit-identical {}",
            want == got
        );
        assert!(rms > 1e-2, "the streams are degenerate");
        // Runner and stage launch the same kernels on the same weights, state and metadata: the
        // streams are the same bits, not merely close.
        assert!(
            want == got,
            "step {n}: runner and stage streams differ, largest difference {diff:e}"
        );
        consumed += tokens;
    }
    Ok(())
}

/// A runner counts what the KDA chunk kernel takes of the step it prepares and hands the count
/// to the one forward of that step: a first stage (three KDA layers) over a prefill of 150 tokens
/// gives the bits of the reference stage with the count of the step and, where the library has
/// the chunk kernel, not those of the reference stage without a count, whose KDA layers run the
/// recurrent kernel alone. A graph capture drops the count of a step whose forward did not run.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_runner_stages_the_kda_chunk_count_of_a_step_for_its_forward() -> Result<()> {
    const TOKENS: usize = 150;
    const CONTEXT: usize = 256;
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "4,41", 0)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let table: Vec<i32> = (0..(CONTEXT / BLOCK_SIZE) as i32).collect();
    let ids = token_ids(TOKENS, cfg.vocab_size);
    let step = StepInput {
        block_table: table.clone(),
        max_blocks_per_seq: table.len() as i32,
        ..single_sequence_step(&ids, 0, true)
    };
    let counted = ops_ssm::kda_chunk_count(&step.query_start_loc, step.num_seqs)?;
    assert_eq!((counted.seqs, counted.chunks), (1, 2));
    let none = ops_ssm::KdaChunkCount::default();

    // Reference: the stage on the same metadata, uploaded by hand, from a fresh state.
    let reference_arena = load_arena(&sess, &checkpoint, "4,41", 0)?;
    let reference = Glm5Stage::resolve(&sess, &reference_arena, &cfg, &spec, 0..4)?;
    let cap = Glm5StageCapacity {
        max_tokens: TOKENS as i32,
        max_context: CONTEXT as i32,
        max_seqs: MAX_BATCH as i32,
        block_size: BLOCK_SIZE as i32,
        num_blocks: table.len() as i32,
        indexer_ring: 16,
        drafter: None,
    };
    let scratch = Glm5StageScratch::new(&sess, &reference, &cap, stream)?;
    let positions = upload(&sess, &step.positions)?;
    let (ref_tokens, d_table, slots, offsets, sequences) = (
        upload(&sess, &step.token_ids)?,
        upload(&sess, &table)?,
        upload(&sess, &[SLOT])?,
        upload(&sess, &step.query_start_loc)?,
        upload(&sess, &[0i32; TOKENS])?,
    );
    let reference_streams = |kda_chunks: ops_ssm::KdaChunkCount| -> Result<_> {
        let pool = HybridGdnPool::alloc(&sess, &reference.kda_pool_config(MAX_BATCH, 0), stream)?;
        let state = Glm5StageState::new(&sess, &reference, &cap, &pool, stream)?;
        reference.forward(
            &sess,
            &scratch,
            &state,
            &super::Glm5Batch {
                block_table: DevicePtr::from_buf(&d_table),
                state_slots: DevicePtr::from_buf(&slots),
                query_start_loc: DevicePtr::from_buf(&offsets),
                token_to_seq: DevicePtr::from_buf(&sequences),
                positions: DevicePtr::from_buf(&positions),
                num_seqs: 1,
                num_tokens: TOKENS as i32,
                max_blocks_per_seq: table.len() as i32,
                kda_chunks,
                kda_replay: None,
            },
            DevicePtr::from_buf(&ref_tokens),
            None,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        read_streams(&sess, scratch.streams().ptr(), TOKENS, hidden)
    };

    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "4,41", 0)?,
        &cfg,
        &Glm5RunnerConfig {
            max_step_tokens: TOKENS,
            max_context: CONTEXT,
            prefix_slots: 0,
            kv_blocks: table.len() + 1,
            spec_tokens: 0,
            tap_layers: Vec::new(),
            drafter_host_tensors: Vec::new(),
            drafter_scratch: None,
            ..config(&cfg)
        },
        0,
    )?;
    let (egress, _) = runner.handover_egress();
    runner.prepare_step(&sess, &step, stream)?;
    assert_eq!(runner.staged_kda_chunks, counted);
    runner.forward_prepared(&sess, None, step.forward_dims(), None, stream)?;
    ops_mem::stream_sync(stream)?;
    assert_eq!(runner.staged_kda_chunks, none, "the forward took the count");
    let got = read_streams(&sess, egress, TOKENS, hidden)?;
    assert!(
        got == reference_streams(counted)?,
        "runner and stage with the count of the step differ"
    );
    let recurrent = reference_streams(none)?;
    if ops_ssm::kda_chunk_prefill_available() {
        assert!(
            got != recurrent,
            "the runner's KDA layers ran the recurrent kernel alone"
        );
    } else {
        assert!(got == recurrent, "a library without the chunk kernel");
    }

    runner.prepare_step(&sess, &step, stream)?;
    assert_eq!(runner.staged_kda_chunks, counted);
    runner.prepare_graph_capture(&sess, MAX_BATCH, stream)?;
    assert_eq!(runner.staged_kda_chunks, none, "a capture keeps no count");
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn last_stage_runner_matches_stage_and_head() -> Result<()> {
    let checkpoint = checkpoint()?;
    const TOKENS: usize = 3;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let vocab = cfg.vocab_size;
    let sess = session()?;
    let stream = sess.compute_stream();
    let layers = 43..45;
    let runner_config = config(&cfg);

    let reference_arena = load_arena(&sess, &checkpoint, "43,2", 1)?;
    let reference = Glm5Stage::resolve(&sess, &reference_arena, &cfg, &spec, layers.clone())?;
    let cap = Glm5StageCapacity {
        max_tokens: MAX_STEP_TOKENS as i32,
        max_context: MAX_CONTEXT as i32,
        max_seqs: MAX_BATCH as i32,
        block_size: BLOCK_SIZE as i32,
        num_blocks: BLOCK_TABLE.len() as i32,
        indexer_ring: 16,
        drafter: None,
    };
    let pool = HybridGdnPool::alloc(&sess, &reference.kda_pool_config(MAX_BATCH, 0), stream)?;
    let scratch = Glm5StageScratch::new(&sess, &reference, &cap, stream)?;
    let state = Glm5StageState::new(&sess, &reference, &cap, &pool, stream)?;
    let head = Glm5Head::new(
        &sess,
        &reference_arena,
        &cfg,
        &spec.hc,
        &Glm5HeadCapacity {
            max_logit_rows: MAX_BATCH,
            lm_head_policy: runner_config.lm_head_policy,
            top1_policy: runner_config.top1_policy,
        },
        &whole_stage(&cfg)?,
        0,
        stream,
    )?;

    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "43,2", 1)?,
        &cfg,
        &runner_config,
        0,
    )?;
    assert!(!runner.is_first_stage() && runner.is_last_stage());
    let bytes_per_token = STREAMS * hidden * 4;
    assert_eq!(runner.handover_recv_bytes_per_token(), bytes_per_token);
    assert_eq!(runner.handover_send_nbytes(TOKENS as i32), 0);
    let (ingress, capacity) = runner.handover_ingress();
    assert_eq!(capacity, MAX_STEP_TOKENS * bytes_per_token);
    assert_eq!(runner.handover_egress().1, 0);

    // Four different streams per token as the previous stage would hand over.
    let streams: Vec<f32> = activations(TOKENS * STREAMS, hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    ops_mem::memcpy_h2d_slice_async(scratch.streams().mut_ptr(), &streams, stream)?;
    ops_mem::memcpy_h2d_slice_async(ingress, &streams, stream)?;

    let step = StepInput {
        logit_token_indices: vec![2],
        ..single_sequence_step(&[0; TOKENS], 0, true)
    };
    let positions = upload(&sess, &step.positions)?;
    let (ref_tokens, table, slots, offsets, sequences) = (
        upload(&sess, &step.token_ids)?,
        upload(&sess, &BLOCK_TABLE)?,
        upload(&sess, &[SLOT])?,
        upload(&sess, &step.query_start_loc)?,
        upload(&sess, &[0i32; TOKENS])?,
    );
    let batch = super::Glm5Batch {
        block_table: DevicePtr::from_buf(&table),
        state_slots: DevicePtr::from_buf(&slots),
        query_start_loc: DevicePtr::from_buf(&offsets),
        token_to_seq: DevicePtr::from_buf(&sequences),
        positions: DevicePtr::from_buf(&positions),
        num_seqs: 1,
        num_tokens: TOKENS as i32,
        max_blocks_per_seq: BLOCK_TABLE.len() as i32,
        kda_chunks: ops_ssm::kda_chunk_count(&step.query_start_loc, 1)?,
        kda_replay: None,
    };
    reference.forward(
        &sess,
        &scratch,
        &state,
        &batch,
        DevicePtr::from_buf(&ref_tokens),
        None,
        stream,
    )?;
    head.run(
        &sess,
        scratch.workspace(),
        scratch.streams().ptr(),
        1,
        TOKENS as i32,
        Some(&[2]),
        stream,
    )?;

    runner.prepare_step(&sess, &step, stream)?;
    let logits = runner.forward_prepared(
        &sess,
        None,
        step.forward_dims(),
        Some(&step.logit_token_indices),
        stream,
    )?;
    assert_eq!(logits, runner.logits_ptr());
    assert!(!logits.is_null());
    let argmax_out = sess.alloc_zeroed(4, stream)?;
    runner.greedy_argmax_prepared(None, 1, argmax_out.as_mut_ptr().cast(), stream)?;
    ops_mem::stream_sync(stream)?;

    let mut want = vec![0u8; vocab * 2];
    ops_mem::memcpy_d2h_slice_async(
        &mut want,
        DevicePtr::from_buf(&head.lm_head.d_logits),
        stream,
    )?;
    let mut got = vec![0u8; vocab * 2];
    ops_mem::memcpy_d2h_slice_async(&mut got, DevicePtr::from_raw(logits), stream)?;
    ops_mem::stream_sync(stream)?;
    let to_f32 = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect()
    };
    let (want_f, got_f) = (to_f32(&want), to_f32(&got));
    let largest = want_f.iter().copied().map(f32::abs).fold(0f32, f32::max);
    let diff = want_f
        .iter()
        .zip(&got_f)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let argmax = want_f
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as i32);
    let device_argmax = device_ints(&sess, &argmax_out, 1)?[0];
    eprintln!(
        "logits largest |value| {largest:.3}, largest difference {diff:e}, bit-identical {}, argmax reference {argmax:?} runner {device_argmax}",
        want == got
    );
    assert!(largest > 1.0, "the logits are degenerate");
    // The head of the runner and the reference head run the same kernels on the same streams.
    assert!(
        want == got,
        "runner and reference logits differ, largest difference {diff:e}"
    );
    assert_eq!(argmax, Some(device_argmax));
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_stage_without_the_head_refuses_logit_calls() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "4,41", 0)?;
    let sess = session()?;
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "4,41", 0)?,
        &cfg,
        &config(&cfg),
        0,
    )?;
    let stream = sess.compute_stream();
    assert!(runner.logits_ptr().is_null());
    let err = runner
        .greedy_argmax_prepared(None, 1, std::ptr::null_mut(), stream)
        .unwrap_err();
    assert!(err.to_string().contains("not the last stage"), "{err}");
    let err = runner
        .prepare_mtp_draft_capture(&sess, 1, stream)
        .unwrap_err();
    assert!(err.to_string().contains("not supported"), "{err}");
    // No state snapshots and no decode-frontier checkpoints: the engine then reuses no prefix of
    // this model, whose KDA state a reused block would not carry.
    assert!(cfg.has_recurrent_prefix_state());
    assert_eq!(runner.num_gdn_prefix_slots(), 0);
    assert!(!runner.supports_decode_frontier_checkpoints());
    Ok(())
}

/// Only the first stage's pack holds the vision tower: a later stage refuses a step with an image
/// instead of running it without.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_stage_without_a_tower_refuses_a_step_with_an_image() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "44,1", 1)?;
    let sess = session()?;
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "44,1", 1)?,
        &cfg,
        &config(&cfg),
        0,
    )?;
    let stream = sess.compute_stream();
    assert!(!runner.has_vision_tower());
    let image = VisionStepInput {
        image: std::sync::Arc::new(onecat_vision::RgbImage {
            data: Vec::new(),
            width: 0,
            height: 0,
        }),
        video_frames: Vec::new(),
        content_hash: 0,
        grid_thw: None,
        step_token_positions: vec![0],
        precomputed_embeds_fp16: None,
    };
    let step = StepInput {
        vision_inputs: vec![image],
        ..single_sequence_step(&[1], 0, true)
    };
    let err = runner.prepare_step(&sess, &step, stream).unwrap_err();
    assert!(err.to_string().contains("hold no vision tower"), "{err}");
    Ok(())
}

/// Layer 44 alone is a KDA layer: the stage has no MLA cache, so it allocates no KV block and does
/// not limit the shared block count of the engine.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_stage_without_mla_allocates_no_kv_blocks() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let hidden = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?)
        .hc
        .hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "44,1", 1)?,
        &cfg,
        &config(&cfg),
        0,
    )?;
    assert_eq!(runner.usable_kv_blocks(), usize::MAX);
    assert!(runner.is_last_stage());

    let streams: Vec<f32> = activations(STREAMS, hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    ops_mem::memcpy_h2d_slice_async(runner.handover_ingress().0, &streams, stream)?;
    let step = single_sequence_step(&[0], 0, true);
    runner.prepare_step(&sess, &step, stream)?;
    let logits = runner.forward_prepared(&sess, None, step.forward_dims(), None, stream)?;
    ops_mem::stream_sync(stream)?;
    assert!(!logits.is_null());
    Ok(())
}
