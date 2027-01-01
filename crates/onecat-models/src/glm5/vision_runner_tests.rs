// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the runner of the first stage with pictures, across sequences, steps and graph
// captures, on the GLM-5.3-Flash checkpoint (environment as in `stage_tests.rs`; `#[ignore]`d).
//
// The reference is the stage itself on the metadata of each step, its embeddings scattered into by a
// tower in buffers of its own: the same kernels on the same shapes, so the same bits.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DevicePtr, GraphCache, Session};
use onecat_plan::ModelConfig;
use onecat_vision::{GlmTowerParams, RgbImage, VisionModelMetadata, VisionWorkspace};
use onecat_weights::WeightArena;

use super::runner::glm_tower_bridge;
use super::runner_tests::{
    BLOCK_SIZE, MAX_BATCH, MAX_CONTEXT, Row, config, sequences_step, single_sequence_step,
};
use super::stage_tests::{load_arena, pack_config, stage_of, token_ids};
use super::test_support::{checkpoint, read_streams, session, upload, whole_stage};
use super::vision_tests::{IMAGE_TOKENS, SPLIT, image, other_image, step_input_cut};
use super::{Glm5Batch, Glm5LayerSpec, Glm5Runner, Glm5RunnerConfig, Glm5StageCapacity};
use crate::blocks::VisionBridge;
use crate::{ModelRunner, PipelineStage, StageSpeculator, StepInput, VisionStepInput};

/// Blocks of one sequence: all of its context.
const BLOCKS_PER_SEQ: usize = MAX_CONTEXT / BLOCK_SIZE;
const CONTENT_HASH: u64 = 0x0dd_1a6e;

/// The first stage's pack and what a runner and its reference are built from.
struct FirstStage {
    sess: Session,
    cfg: ModelConfig,
    arena: WeightArena,
    hidden: usize,
    checkpoint: std::path::PathBuf,
}

impl FirstStage {
    fn load() -> Result<Self> {
        let checkpoint = checkpoint()?;
        let sess = session()?;
        let arena = load_arena(&sess, &checkpoint, SPLIT, 0)?;
        let cfg = pack_config(&checkpoint, SPLIT, 0)?;
        let hidden = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?)
            .hc
            .hidden_size as usize;
        Ok(Self {
            sess,
            cfg,
            arena,
            hidden,
            checkpoint,
        })
    }

    /// A runner of the stage for steps of `max_step_tokens` over `sequences` sequences.
    fn runner(&self, max_step_tokens: usize, sequences: usize) -> Result<Glm5Runner> {
        Glm5Runner::new(
            &self.sess,
            load_arena(&self.sess, &self.checkpoint, SPLIT, 0)?,
            &self.cfg,
            &Glm5RunnerConfig {
                max_step_tokens,
                kv_blocks: sequences * BLOCKS_PER_SEQ + 1,
                ..config(&self.cfg)
            },
            0,
        )
    }

    /// The tower in buffers of its own.
    fn bridge(&self) -> Result<VisionBridge> {
        let dir: &Path = &self.checkpoint;
        glm_tower_bridge(
            &self.arena,
            &VisionModelMetadata::from_model_dirs(dir, Path::new(""), true)?,
            &GlmTowerParams::from_model_dirs(dir, Path::new(""))?,
            self.hidden as i32,
            VisionWorkspace::empty(&self.sess)?,
        )
    }

    /// The streams of each of `steps`, run one after the other on one fresh state.
    fn reference(&self, bridge: &mut VisionBridge, steps: &[&StepInput]) -> Result<Vec<Vec<u8>>> {
        let (sess, stream) = (&self.sess, self.sess.compute_stream());
        let spec = Glm5LayerSpec::from_model_config(&self.cfg, &whole_stage(&self.cfg)?);
        let first = steps.first().context("no step")?;
        let cap = Glm5StageCapacity {
            max_tokens: steps
                .iter()
                .map(|s| s.num_tokens)
                .max()
                .context("no step")?,
            max_context: MAX_CONTEXT as i32,
            max_seqs: MAX_BATCH as i32,
            block_size: BLOCK_SIZE as i32,
            num_blocks: first.block_table.len() as i32,
            indexer_ring: 16,
            drafter: None,
        };
        let stage = stage_of(sess, &self.arena, &self.cfg, &spec, 0..2, &cap, stream)?;
        let mut streams = Vec::new();
        for step in steps {
            bridge.prepare_prefill(sess, false, &step.vision_inputs, stream)?;
            let sequences: Vec<i32> = step
                .query_start_loc
                .windows(2)
                .zip(0..)
                .flat_map(|(range, seq)| std::iter::repeat_n(seq, (range[1] - range[0]) as usize))
                .collect();
            let (tokens, table, slots, offsets, sequences, positions) = (
                upload(sess, &step.token_ids)?,
                upload(sess, &step.block_table)?,
                upload(sess, &step.state_slots)?,
                upload(sess, &step.query_start_loc)?,
                upload(sess, &sequences)?,
                upload(sess, &step.positions)?,
            );
            let batch = Glm5Batch {
                block_table: DevicePtr::from_buf(&table),
                state_slots: DevicePtr::from_buf(&slots),
                query_start_loc: DevicePtr::from_buf(&offsets),
                token_to_seq: DevicePtr::from_buf(&sequences),
                positions: DevicePtr::from_buf(&positions),
                num_seqs: step.num_seqs,
                num_tokens: step.num_tokens,
                max_blocks_per_seq: step.max_blocks_per_seq,
                kda_chunks: ops_ssm::kda_chunk_count(&step.query_start_loc, step.num_seqs)?,
                kda_replay: None,
            };
            stage.stage.forward_with(
                sess,
                &stage.scratch,
                &stage.state,
                &batch,
                DevicePtr::from_buf(&tokens),
                None,
                stream,
                |embedded| bridge.scatter_if_pending(embedded, step.num_tokens, stream),
                |_| Ok(()),
            )?;
            ops_mem::stream_sync(stream)?;
            streams.push(read_streams(
                sess,
                stage.scratch.streams().ptr(),
                step.num_tokens as usize,
                self.hidden,
            )?);
        }
        Ok(streams)
    }

    /// The streams the runner hands over for `step`.
    fn handed_over(&self, runner: &mut Glm5Runner, step: &StepInput) -> Result<Vec<u8>> {
        let (sess, stream) = (&self.sess, self.sess.compute_stream());
        runner.prepare_step(sess, step, stream)?;
        runner.forward_prepared(sess, None, step.forward_dims(), None, stream)?;
        ops_mem::stream_sync(stream)?;
        let (egress, _) = runner.handover_egress();
        read_streams(sess, egress, step.num_tokens as usize, self.hidden)
    }
}

/// Whether `a` and `b` hold the same bytes for row `row` of a step of `rows` rows.
fn same_row(a: &[u8], b: &[u8], rows: usize, row: usize) -> bool {
    let bytes = a.len() / rows;
    a[row * bytes..(row + 1) * bytes] == b[row * bytes..(row + 1) * bytes]
}

/// Two sequences in one step, each with a picture of its own.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_runner_places_the_pictures_of_two_sequences_in_one_step() -> Result<()> {
    const TOKENS: usize = MAX_CONTEXT;
    const FIRST_ROWS: [usize; 2] = [4, TOKENS + 2];
    let stage = FirstStage::load()?;
    let ids = token_ids(2 * TOKENS, stage.cfg.vocab_size);
    let blocks: Vec<i32> = (0..(2 * BLOCKS_PER_SEQ) as i32).collect();
    let rows: Vec<Row> = (0..2)
        .map(|seq| Row {
            slot: seq as i32,
            blocks: &blocks[seq * BLOCKS_PER_SEQ..][..BLOCKS_PER_SEQ],
            start: 0,
            tokens: &ids[seq * TOKENS..][..TOKENS],
            reset: true,
        })
        .collect();
    let text_step = sequences_step(&rows);
    let picture = |seq: usize| {
        step_input_cut(
            CONTENT_HASH + seq as u64,
            0..IMAGE_TOKENS,
            FIRST_ROWS[seq] as i32,
        )
    };
    let image_step = StepInput {
        vision_inputs: vec![
            VisionStepInput {
                image: Arc::new(image()),
                ..picture(0)
            },
            VisionStepInput {
                image: Arc::new(other_image()),
                ..picture(1)
            },
        ],
        ..sequences_step(&rows)
    };

    let mut bridge = stage.bridge()?;
    let want_text = stage.reference(&mut bridge, &[&text_step])?.remove(0);
    let want = stage.reference(&mut bridge, &[&image_step])?.remove(0);
    for first in FIRST_ROWS {
        for row in first..first + IMAGE_TOKENS {
            assert!(
                !same_row(&want, &want_text, 2 * TOKENS, row),
                "row {row} holds a picture and equals the text"
            );
        }
    }
    let mut runner = stage.runner(2 * TOKENS, 2)?;
    assert!(
        stage.handed_over(&mut runner, &image_step)? == want,
        "the runner's streams of the two sequences are not the reference's"
    );
    Ok(())
}

/// A picture cut by a chunk boundary: its first tokens in one step, the rest in the next, which the
/// embedding cache serves.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_runner_places_a_picture_over_two_steps() -> Result<()> {
    const STEP: usize = 32;
    const FIRST_ROW: usize = 4;
    const IN_FIRST_STEP: usize = STEP - FIRST_ROW;
    let stage = FirstStage::load()?;
    let ids = token_ids(2 * STEP, stage.cfg.vocab_size);
    let first = StepInput {
        vision_inputs: vec![step_input_cut(
            CONTENT_HASH,
            0..IN_FIRST_STEP,
            FIRST_ROW as i32,
        )],
        ..single_sequence_step(&ids[..STEP], 0, true)
    };
    let second = StepInput {
        vision_inputs: vec![step_input_cut(CONTENT_HASH, IN_FIRST_STEP..IMAGE_TOKENS, 0)],
        ..single_sequence_step(&ids[STEP..], STEP, false)
    };
    let second_as_text = single_sequence_step(&ids[STEP..], STEP, false);

    let mut bridge = stage.bridge()?;
    let want = stage.reference(&mut bridge, &[&first, &second])?;
    assert_eq!(bridge.cache_hits(), 1, "the second step hits the cache");
    let without = stage.reference(&mut bridge, &[&first, &second_as_text])?;
    for row in 0..IMAGE_TOKENS - IN_FIRST_STEP {
        assert!(
            !same_row(&want[1], &without[1], STEP, row),
            "row {row} of the second step holds the picture and equals the text"
        );
    }

    let mut runner = stage.runner(STEP, 1)?;
    for (n, (step, want)) in [&first, &second].into_iter().zip(&want).enumerate() {
        assert!(
            &stage.handed_over(&mut runner, step)? == want,
            "the runner's streams of step {n} are not the reference's"
        );
    }
    let vision = runner.vision.as_ref().context("no tower")?;
    assert_eq!(vision.cache_hits(), 1, "the second step hits the cache");
    Ok(())
}

/// A decode graph captured after a step with a picture does not record its scatter: the replay
/// equals that of a capture before which the pending rows were dropped by hand.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_graph_captured_after_a_picture_step_holds_no_scatter() -> Result<()> {
    const PROMPT: usize = 32;
    const BUCKET: usize = 4;
    const GRAPH_KEY: u64 = BUCKET as u64;
    let stage = FirstStage::load()?;
    let ids = token_ids(PROMPT + 1, stage.cfg.vocab_size);
    let prefill = StepInput {
        vision_inputs: vec![step_input_cut(CONTENT_HASH, 0..PROMPT, 0)],
        ..single_sequence_step(&ids[..PROMPT], 0, true)
    };
    let decode = single_sequence_step(&ids[PROMPT..], PROMPT, false);
    let replay = |dropped_by_hand: bool| -> Result<Vec<u8>> {
        let (sess, stream) = (&stage.sess, stage.sess.compute_stream());
        let mut runner = stage.runner(PROMPT, 1)?;
        stage.handed_over(&mut runner, &prefill)?;
        if dropped_by_hand {
            runner.vision.as_mut().context("no tower")?.clear_pending();
        }
        let graphs = GraphCache::new(sess)?;
        let dims = runner.prepare_graph_capture(sess, BUCKET, stream)?;
        // As the engine does: one eager run on the dummy metadata, then the capture.
        runner.forward_prepared(sess, None, dims, None, stream)?;
        ops_mem::stream_sync(stream)?;
        graphs.begin_capture(stream)?;
        runner.forward_prepared(sess, None, dims, None, stream)?;
        graphs.end_capture(GRAPH_KEY, stream)?;
        runner.prepare_graph_replay(sess, &decode, BUCKET, stream)?;
        graphs.launch(GRAPH_KEY, stream)?;
        ops_mem::stream_sync(stream)?;
        let (egress, _) = runner.handover_egress();
        read_streams(sess, egress, 1, stage.hidden)
    };
    let want = replay(true)?;
    assert!(
        replay(false)? == want,
        "the graph captured after a picture step differs: it holds the scatter of that step"
    );
    Ok(())
}

/// A verify behind a picture scatters none of its rows into the draft tokens, and what it computes
/// depends on the picture the prompt showed: the drafts are judged against it.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_verify_behind_a_picture_scatters_nothing_and_depends_on_it() -> Result<()> {
    const PROMPT: usize = 60;
    const VERIFY: usize = 4;
    let stage = FirstStage::load()?;
    let ids = token_ids(PROMPT + VERIFY, stage.cfg.vocab_size);
    let verify = single_sequence_step(&ids[PROMPT..], PROMPT, false);
    let run = |picture: RgbImage, content_hash: u64, dropped_by_hand: bool| -> Result<Vec<u8>> {
        // The picture starts the prompt: its rows would fall on the verify's if they stayed.
        let prefill = StepInput {
            vision_inputs: vec![VisionStepInput {
                image: Arc::new(picture),
                ..step_input_cut(content_hash, 0..IMAGE_TOKENS, 0)
            }],
            ..single_sequence_step(&ids[..PROMPT], 0, true)
        };
        let (sess, stream) = (&stage.sess, stage.sess.compute_stream());
        let mut runner = Glm5Runner::new(
            sess,
            load_arena(sess, &stage.checkpoint, SPLIT, 0)?,
            &stage.cfg,
            &Glm5RunnerConfig {
                max_step_tokens: PROMPT,
                kv_blocks: BLOCKS_PER_SEQ + 1,
                spec_tokens: VERIFY - 1,
                ..config(&stage.cfg)
            },
            0,
        )?;
        stage.handed_over(&mut runner, &prefill)?;
        if dropped_by_hand {
            runner.vision.as_mut().context("no tower")?.clear_pending();
        }
        runner.prepare_step(sess, &verify, stream)?;
        runner.set_verify_save_rollback_state(true);
        runner.forward_prepared(sess, None, verify.forward_dims(), None, stream)?;
        runner.set_verify_save_rollback_state(false);
        ops_mem::stream_sync(stream)?;
        let (egress, _) = runner.handover_egress();
        read_streams(sess, egress, VERIFY, stage.hidden)
    };
    let want = run(image(), CONTENT_HASH, true)?;
    assert!(
        run(image(), CONTENT_HASH, false)? == want,
        "the verify behind a picture differs: rows of the picture were scattered into its tokens"
    );
    assert!(
        run(other_image(), CONTENT_HASH + 1, false)? != want,
        "the verify does not depend on the picture of the prompt"
    );
    Ok(())
}
