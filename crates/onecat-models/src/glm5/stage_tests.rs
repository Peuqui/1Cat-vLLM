// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the GLM-5.3-Flash pipeline stage with real weights.
//
// `GLM_CHECKPOINT_DIR` and `GLM5_TEST_PACK_DIR` as in the other tests (the packs of these tests
// are made next to it); `GLM5_TEST_GPU` picks the device. The tests are `#[ignore]`d: they need
// the checkpoint.
//
// * chain: layers 0..4 as one stage against the same layers as two stages with the streams copied
//   between them, over three steps (20, 1, 3 tokens) so the states of both stages carry on.
// * head: the last stage (layer 44) and the LM head against a CPU computation of the layer, the
//   stream average, the norm and the logits of two selected rows.

use std::ops::Range;
use std::path::{Path, PathBuf};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DevicePtr, OnecatStream, Session};
use onecat_plan::{EngineConfig, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig};
use onecat_weights::WeightArena;

use super::kda_reference::{Reference as KdaReference, SequenceState};
use super::layer_tests::{HyperConn, STREAMS, expand};
use super::moe_tests::{Nvfp4Experts, Reference as MoeReference, reference_block};
use super::test_support::{
    Fp8Linear, Gpu, activations, checkpoint, download, ensure_pack, f16_round, f16_to_f32, f16s,
    load_rank_pack, load_reference_rank, pack_dir_beside, read_streams_f32, rel_rms, session,
    upload, whole_stage,
};
use super::{
    Glm5Batch, Glm5Head, Glm5HeadCapacity, Glm5LayerScratch, Glm5LayerSpec, Glm5ScratchPlan,
    Glm5Stage, Glm5StageCapacity, Glm5StageScratch, Glm5StageState,
};
use crate::blocks::HybridGdnPool;

pub(super) const SLOT: i32 = 1;
/// Twenty blocks of 16 tokens: room for two chunked KDA steps (128 tokens or more each) and the
/// steps between them.
pub(super) const BLOCK_TABLE: [i32; 20] = [
    3, 1, 2, 0, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18,
];

pub(super) fn capacity(max_tokens: i32) -> Glm5StageCapacity {
    Glm5StageCapacity {
        max_tokens,
        max_context: BLOCK_TABLE.len() as i32 * 16,
        max_seqs: 4,
        block_size: 16,
        num_blocks: BLOCK_TABLE.len() as i32,
        indexer_ring: 16,
        drafter: None,
    }
}

fn pack_dir(split: &str, stage: usize) -> Result<PathBuf> {
    pack_dir_beside("GLM5_TEST_PACK_DIR", split, stage)
}

fn load_pack(sess: &Session, dir: &Path) -> Result<WeightArena> {
    load_rank_pack(sess, None, dir, 0, 1)
}

pub(super) fn load_arena(
    sess: &Session,
    checkpoint: &Path,
    split: &str,
    stage: usize,
) -> Result<WeightArena> {
    let dir = pack_dir(split, stage)?;
    ensure_pack(checkpoint, &dir, split, stage)?;
    load_pack(sess, &dir)
}

/// The pack `load_arena` loads, as it is stored, for the CPU references.
pub(super) fn load_reference_arena(
    sess: &Session,
    checkpoint: &Path,
    split: &str,
    stage: usize,
) -> Result<WeightArena> {
    let dir = pack_dir(split, stage)?;
    ensure_pack(checkpoint, &dir, split, stage)?;
    load_reference_rank(sess, None, &dir, 0, 1)
}

/// The model config of the stage's pack: what the engine plans and builds the stage from, the
/// vision tower of the pack included. The pack is made first if it is not there.
pub(super) fn pack_config(checkpoint: &Path, split: &str, stage: usize) -> Result<ModelConfig> {
    let pack_dir = pack_dir(split, stage)?;
    ensure_pack(checkpoint, &pack_dir, split, stage)?;
    config_of_pack(checkpoint, &pack_dir)
}

/// `pack_config` for a pack that is already there, such as one of a stage of several cards.
pub(super) fn config_of_pack(checkpoint: &Path, pack_dir: &Path) -> Result<ModelConfig> {
    ModelConfig::from_engine_config(&EngineConfig {
        model_path: checkpoint.to_owned(),
        pack_dir: pack_dir.to_owned(),
        ..EngineConfig::default()
    })
}

/// Token ids spread over the vocabulary.
pub(super) fn token_ids(count: usize, vocab: usize) -> Vec<i32> {
    (0..count)
        .map(|i| ((i * 7919 + 13) % vocab) as i32)
        .collect()
}

pub(super) struct StepBuffers {
    tokens: onecat_ops::DeviceBuffer,
    block_table: onecat_ops::DeviceBuffer,
    slots: onecat_ops::DeviceBuffer,
    offsets: onecat_ops::DeviceBuffer,
    blocks: usize,
    sequences: onecat_ops::DeviceBuffer,
    positions: onecat_ops::DeviceBuffer,
    /// What the KDA chunk kernel takes of the step, counted from its offsets.
    kda_chunks: ops_ssm::KdaChunkCount,
}

impl StepBuffers {
    pub(super) fn new(sess: &Session, ids: &[i32], start: usize) -> Result<Self> {
        Self::with_block_table(sess, ids, start, &BLOCK_TABLE)
    }

    /// `new` for a sequence whose blocks are `table`, for steps longer than `BLOCK_TABLE` holds.
    pub(super) fn with_block_table(
        sess: &Session,
        ids: &[i32],
        start: usize,
        table: &[i32],
    ) -> Result<Self> {
        let tokens = ids.len();
        let offsets = [0, tokens as i32];
        Ok(Self {
            tokens: upload(sess, ids)?,
            block_table: upload(sess, table)?,
            blocks: table.len(),
            slots: upload(sess, &[SLOT])?,
            offsets: upload(sess, &offsets)?,
            kda_chunks: ops_ssm::kda_chunk_count(&offsets, 1)?,
            sequences: upload(sess, &vec![0i32; tokens])?,
            positions: upload(
                sess,
                &(start as i32..(start + tokens) as i32).collect::<Vec<_>>(),
            )?,
        })
    }

    pub(super) fn batch(&self, tokens: usize) -> Glm5Batch {
        Glm5Batch {
            block_table: DevicePtr::from_buf(&self.block_table),
            state_slots: DevicePtr::from_buf(&self.slots),
            query_start_loc: DevicePtr::from_buf(&self.offsets),
            token_to_seq: DevicePtr::from_buf(&self.sequences),
            positions: DevicePtr::from_buf(&self.positions),
            num_seqs: 1,
            num_tokens: tokens as i32,
            max_blocks_per_seq: self.blocks as i32,
            kda_chunks: self.kda_chunks,
            kda_replay: None,
        }
    }

    pub(super) fn token_ids(&self) -> DevicePtr {
        DevicePtr::from_buf(&self.tokens)
    }
}

/// A stage with its scratch and state; `SLOT` is the highest sequence slot the tests use. The pool
/// holds the KDA state the stage views, so it stays with the stage.
pub(super) struct TestStage {
    pub(super) stage: Glm5Stage,
    pub(super) scratch: Glm5StageScratch,
    pub(super) state: Glm5StageState,
    _pool: HybridGdnPool,
}

pub(super) fn stage_of(
    sess: &Session,
    arena: &WeightArena,
    cfg: &ModelConfig,
    spec: &Glm5LayerSpec,
    layers: Range<usize>,
    cap: &Glm5StageCapacity,
    stream: OnecatStream,
) -> Result<TestStage> {
    let stage = Glm5Stage::resolve(sess, arena, cfg, spec, layers)?;
    let pool = HybridGdnPool::alloc(sess, &stage.kda_pool_config(SLOT as usize + 1, 0), stream)?;
    let scratch = Glm5StageScratch::new(sess, &stage, cap, stream)?;
    let state = Glm5StageState::new(sess, &stage, cap, &pool, stream)?;
    Ok(TestStage {
        stage,
        scratch,
        state,
        _pool: pool,
    })
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn two_stages_match_one_stage_over_the_same_layers() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let gpu_arena = |split: &str, stage: usize| load_arena(&sess, &checkpoint, split, stage);
    let (arena_all, arena_a, arena_b) = (
        gpu_arena("4,41", 0)?,
        gpu_arena("2,2,41", 0)?,
        gpu_arena("2,2,41", 1)?,
    );
    let steps = [20usize, 1, 3];
    let cap = capacity(*steps.iter().max().unwrap_or(&1) as i32);
    let all = stage_of(&sess, &arena_all, &cfg, &spec, 0..4, &cap, stream)?;
    let first = stage_of(&sess, &arena_a, &cfg, &spec, 0..2, &cap, stream)?;
    let second = stage_of(&sess, &arena_b, &cfg, &spec, 2..4, &cap, stream)?;
    assert!(all.stage.is_first() && first.stage.is_first() && !second.stage.is_first());
    let reference_arena = load_reference_arena(&sess, &checkpoint, "4,41", 0)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };

    let ids = token_ids(steps.iter().sum(), cfg.vocab_size);
    let mut consumed = 0usize;
    for (step, &tokens) in steps.iter().enumerate() {
        let buffers = StepBuffers::new(&sess, &ids[consumed..consumed + tokens], consumed)?;
        let (batch, token_ids) = (buffers.batch(tokens), buffers.token_ids());
        for stage in [&all, &first] {
            stage.stage.forward(
                &sess,
                &stage.scratch,
                &stage.state,
                &batch,
                token_ids,
                None,
                stream,
            )?;
        }
        ops_mem::memcpy_d2d_async(
            second.scratch.streams().mut_ptr(),
            first.scratch.streams().ptr(),
            tokens * STREAMS * hidden * 4,
            stream,
        )?;
        second.stage.forward(
            &sess,
            &second.scratch,
            &second.state,
            &batch,
            token_ids,
            None,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        let (one, two) = (
            read_streams_f32(gpu.sess, all.scratch.streams().ptr(), tokens, hidden)?,
            read_streams_f32(gpu.sess, second.scratch.streams().ptr(), tokens, hidden)?,
        );
        let rms = (one.iter().map(|v| v * v).sum::<f32>() / one.len() as f32).sqrt();
        let differing = one
            .iter()
            .zip(&two)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!("step {step} ({tokens} tokens): streams rms {rms:.4}, {differing} values differ");
        assert!(rms > 1e-2, "the streams are degenerate");
        // Two stages run the same kernels on the same rows as one: the streams are bit equal.
        assert_eq!(differing, 0, "step {step}: stages differ");
        consumed += tokens;
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn last_stage_matches_the_cpu_logits() -> Result<()> {
    let checkpoint = checkpoint()?;
    const LAYER: usize = 44;
    const TOKENS: usize = 3;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "44,1", 1)?;
    // The reference reads the RAW experts; `arena` is rewritten in place by `stage_of`.
    let reference_arena = load_reference_arena(&sess, &checkpoint, "44,1", 1)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };
    let cap = capacity(TOKENS as i32);
    let last = stage_of(&sess, &arena, &cfg, &spec, LAYER..LAYER + 1, &cap, stream)?;
    assert!(!last.stage.is_first());
    let head = Glm5Head::new(
        &sess,
        &arena,
        &cfg,
        &spec.hc,
        &Glm5HeadCapacity {
            max_logit_rows: 2,
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
        },
        &whole_stage(&cfg)?,
        0,
        stream,
    )?;

    // Four different streams per token as the previous stage would hand over.
    let host: Vec<f32> = activations(TOKENS * STREAMS, hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    ops_mem::memcpy_h2d_slice_async(last.scratch.streams().mut_ptr(), &host, stream)?;
    let rows = [0i32, 2];
    let buffers = StepBuffers::new(&sess, &[0; TOKENS], 0)?;
    last.stage.forward(
        &sess,
        &last.scratch,
        &last.state,
        &buffers.batch(TOKENS),
        buffers.token_ids(),
        None,
        stream,
    )?;
    head.run(
        &sess,
        last.scratch.workspace(),
        last.scratch.streams().ptr(),
        rows.len() as i32,
        TOKENS as i32,
        Some(&rows),
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    let vocab = cfg.vocab_size;
    let got = f16s(&gpu.copy_out(DevicePtr::from_buf(&head.lm_head.d_logits), 2 * vocab * 2)?);

    // CPU: layer 44 (KDA + mHC + MoE), stream average, final norm, LM head.
    let prefix = format!("layers.{LAYER}");
    let attention = KdaReference::load(&gpu, &spec.kda, &format!("{prefix}.self_attn"))?;
    let hc_attn = HyperConn::load(&gpu, &format!("{prefix}.hc_attn"))?;
    let hc_ffn = HyperConn::load(&gpu, &format!("{prefix}.hc_ffn"))?;
    let input_norm = f16s(&gpu.whole(&format!("{prefix}.input_layernorm.weight"))?);
    let post_norm = f16s(&gpu.whole(&format!("{prefix}.post_attention_layernorm.weight"))?);
    let moe = MoeReference::load(&gpu, &format!("{prefix}.mlp"))?;
    let experts = Nvfp4Experts::load(
        &gpu,
        &format!("{prefix}.mlp.experts"),
        hidden,
        cfg.moe_intermediate_size,
    )?;
    let rounded = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(f16_round).collect() };

    let mut sequence = SequenceState::new(&spec.kda);
    let mut after_attention = Vec::new();
    for t in 0..TOKENS {
        let streams: Vec<Vec<f32>> = (0..STREAMS)
            .map(|s| host[(t * STREAMS + s) * hidden..][..hidden].to_vec())
            .collect();
        let mixes = hc_attn.mixes(&streams, &spec.hc);
        let block_in = rounded(hc_attn.collapse(&streams, &mixes, &input_norm, spec.hc.rms_eps));
        let block_out = rounded(attention.token(&block_in, &mut sequence));
        after_attention.push(expand(&streams, &mixes, &block_out));
    }
    let mut block_ins = Vec::new();
    let mut mixes_ffn = Vec::new();
    for streams in &after_attention {
        let mixes = hc_ffn.mixes(streams, &spec.hc);
        block_ins.push(rounded(hc_ffn.collapse(
            streams,
            &mixes,
            &post_norm,
            spec.hc.rms_eps,
        )));
        mixes_ffn.push(mixes);
    }
    let (_, moe_out, _) = reference_block(
        &moe,
        &experts,
        &block_ins,
        &spec.moe,
        cfg.moe_intermediate_size,
    )?;
    let final_norm = f16s(&gpu.whole("norm.weight")?);
    let lm_head = Fp8Linear::load(&gpu, "lm_head")?;
    assert_eq!((lm_head.n, lm_head.k), (vocab, hidden));
    let mut want = Vec::new();
    for &row in &rows {
        let t = row as usize;
        let streams = expand(
            &after_attention[t],
            &mixes_ffn[t],
            &rounded(moe_out[t].clone()),
        );
        let mean: Vec<f32> = (0..hidden)
            .map(|d| streams.iter().map(|s| s[d]).sum::<f32>() / STREAMS as f32)
            .collect();
        let rms =
            (mean.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + cfg.rms_norm_eps).sqrt();
        let normed: Vec<f32> = mean
            .iter()
            .zip(&final_norm)
            .map(|(v, w)| f16_round(v / rms * w))
            .collect();
        want.extend(lm_head.apply(&normed));
    }

    for (r, (got, want)) in got.chunks(vocab).zip(want.chunks(vocab)).enumerate() {
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
        };
        let err = rel_rms(got, want);
        eprintln!(
            "row {r}: logits rel rms err {err:.5}, argmax device {:?} reference {:?}",
            argmax(got),
            argmax(want)
        );
        // The CPU reference rounds to FP16 where the kernels hand a buffer on, not inside them;
        // the bound leaves room for that rounding (seen: below 5e-4 on V100 and RTX 8000).
        assert!(err < 3e-3, "row {r}: logits error {err}");
        assert_eq!(argmax(got), argmax(want), "row {r}: argmax differs");
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_step_longer_than_the_scratch_is_refused_before_anything_is_written() -> Result<()> {
    const PATTERN: u8 = 0xA5;
    const CLAIMED: i32 = 8;
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "4,41", 0)?;
    let mut first = stage_of(&sess, &arena, &cfg, &spec, 0..1, &capacity(CLAIMED), stream)?;
    // A scratch that claims `CLAIMED` tokens in buffers laid out for more: a step one token too
    // long stays inside the allocation even when nothing refuses it.
    let layers = first.stage.scratch_layers();
    let plan = |max_tokens: i32| {
        let cap = capacity(max_tokens);
        Glm5ScratchPlan::new(&spec, &layers, max_tokens, cap.max_context, cap.owned())
    };
    let claimed = plan(CLAIMED);
    let layout = plan(4 * CLAIMED).bytes.layout();
    let slots = [
        layout.slots.embedded,
        layout.slots.streams,
        layout.slots.hc.pre,
    ];
    let layer_slots = plan(4 * CLAIMED).bytes.layout().slots;
    first.scratch = Glm5StageScratch::from_layout(&sess, &claimed, layout, stream)?;
    for slot in slots {
        let view = first.scratch.arena.view(slot)?;
        ops_mem::memset_async(view.mut_ptr(), i32::from(PATTERN), view.len(), stream)?;
    }
    let untouched = |what: &str| -> Result<()> {
        ops_mem::stream_sync(stream)?;
        for (name, slot) in ["embedded", "streams", "pre"].into_iter().zip(slots) {
            let view = first.scratch.arena.view(slot)?;
            let bytes = download::<u8>(&sess, view.ptr(), view.len())?;
            assert!(
                bytes.iter().all(|&b| b == PATTERN),
                "{what}: {name} was written"
            );
        }
        Ok(())
    };

    let tokens = CLAIMED as usize + 1;
    let buffers = StepBuffers::new(&sess, &token_ids(tokens, cfg.vocab_size), 0)?;
    let refused = first.stage.forward(
        &sess,
        &first.scratch,
        &first.state,
        &buffers.batch(tokens),
        buffers.token_ids(),
        None,
        stream,
    );
    assert!(refused.is_err_and(|err| err.to_string().contains("exceed the mHC scratch")));
    untouched("the stage")?;

    // The stream initialisation refuses on its own as well.
    let layer = Glm5LayerScratch::from_slots(&first.scratch.arena, &claimed, &layer_slots)?;
    let embedding = first.scratch.arena.view(slots[0])?;
    let streams = first.scratch.arena.view(slots[1])?;
    let refused = layer.hc().init_streams(
        &spec.hc,
        embedding.ptr(),
        streams.mut_ptr(),
        tokens as i32,
        stream,
    );
    assert!(refused.is_err_and(|err| err.to_string().contains("exceed the mHC scratch")));
    untouched("init_streams")
}
