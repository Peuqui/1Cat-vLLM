// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the shared DFlash2 engine with the GLM-5.3-Flash drafter
// (5 layers, hidden 4096, inter 12288, 32/8/128, block 8, taps 5/14/24/33/42, window 2048,
// 2-tap convolutions over groups of 16, bidirectional).
//
// Needs the packed drafter (`GLM_DFLASH2_PACK_DIR`, a directory holding `rank0.1cw` of
// `pack_dflash2` over `GLM-5.3-Flash-DFlash2-Drafter-1.2B-FP8-Block128`) and the target checkpoint
// (`GLM_CHECKPOINT_DIR`, only for the embedding rows of the query block); `GLM5_TEST_GPU` picks the
// device. The tests are `#[ignore]`d (run with `--ignored`) and fail when the environment is unset.
//
// The engine runs its context path (`populate_context_kv`) and the layers of one draft round on
// synthetic taps; every layer is compared with the CPU FP32 reference of `glm_reference.rs`, both
// as a free-running chain ("chain") and fed with the GPU's own previous layer ("layer").

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, DeviceView, GraphCache, OnecatStream, Session,
};
use onecat_plan::{DrafterStepScratch, KvCodecKind, ModelFamily};
use onecat_weights::{LoadOptions, WeightArena, f32_to_f16};

use super::draft_pass::DraftPass;
use super::glm_compare::{check_report, dims_of, print_report, reference_layers};
use super::{
    DFlash2DraftHeadMode, DFlash2HostConfig, DFlash2Meta, SharedDFlash2Engine, detect_dflash2_meta,
};
use crate::MtpRoundInput;
use crate::glm5::test_support::{Gpu, Lcg, download, f16_to_f32};

pub(super) const HIDDEN: usize = 4096;
const VOCAB: usize = 154_880;
pub(super) const KV_BLOCK: usize = 16;
pub(super) const TOTAL_BLOCKS: usize = 160;
const MAX_POS: usize = 4096;
pub(super) const STEP_TOKENS: usize = 1024;
const ANCHOR_ID: usize = 1000;
const MASK_ID: usize = 154_856;
const WORKSPACE_BYTES: usize = 256 << 20;
const EMBED_NAME: &str = "model.language_model.embed_tokens.weight";

pub(super) struct Case {
    pub(super) name: &'static str,
    /// Rows of the query block (anchor plus mask rows).
    pub(super) k1: usize,
    /// Context rows (= position of the anchor).
    pub(super) ctx_len: usize,
    /// Standard deviation of the synthetic taps.
    pub(super) sigma: f32,
}

pub(super) const CASES: [Case; 4] = [
    Case {
        name: "k1=7 ctx=300",
        k1: 7,
        ctx_len: 300,
        sigma: 1.0,
    },
    Case {
        name: "k1=7 ctx=2100 (window cuts the context)",
        k1: 7,
        ctx_len: 2100,
        sigma: 1.0,
    },
    Case {
        name: "k1=8 ctx=300 (spec_paged_gqa route)",
        k1: 8,
        ctx_len: 300,
        sigma: 1.0,
    },
    Case {
        name: "k1=7 ctx=64 taps x64 (range stress)",
        k1: 7,
        ctx_len: 64,
        sigma: 64.0,
    },
];

fn physical_block(logical: usize) -> usize {
    (logical * 7 + 3) % (TOTAL_BLOCKS - 1)
}

pub(super) fn slot_of(pos: usize) -> i32 {
    (physical_block(pos / KV_BLOCK) * KV_BLOCK + pos % KV_BLOCK) as i32
}

/// Embedding rows of the target (`model.language_model.embed_tokens.weight`, BF16) as FP16 bits.
fn embedding_rows(checkpoint: &Path, ids: &[usize]) -> Result<Vec<Vec<u16>>> {
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(
        checkpoint.join("model.safetensors.index.json"),
    )?)?;
    let shard = index["weight_map"][EMBED_NAME]
        .as_str()
        .context("embedding tensor missing from the index")?;
    let mut file = File::open(checkpoint.join(shard))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    let mut header = vec![0u8; u64::from_le_bytes(len) as usize];
    file.read_exact(&mut header)?;
    let header: serde_json::Value = serde_json::from_slice(&header)?;
    let entry = &header[EMBED_NAME];
    if entry["dtype"] != "BF16" || entry["shape"][1] != HIDDEN {
        bail!("unexpected embedding tensor {entry}");
    }
    let begin = entry["data_offsets"][0].as_u64().context("offsets")?;
    let data_start = 8 + header_len(&len);
    ids.iter()
        .map(|&id| {
            file.seek(SeekFrom::Start(
                data_start + begin + (id * HIDDEN * 2) as u64,
            ))?;
            let mut raw = vec![0u8; HIDDEN * 2];
            file.read_exact(&mut raw)?;
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32_to_f16(f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)))
                .collect())
        })
        .collect()
}

fn header_len(len: &[u8; 8]) -> u64 {
    u64::from_le_bytes(*len)
}

/// Uniform taps of standard deviation `sigma` with three outlier channels of 30x the amplitude
/// (target hidden states carry a few such channels).
pub(super) fn synthetic_taps(rows: usize, slot: usize, sigma: f32) -> Vec<u16> {
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15 ^ (slot as u64 + 1));
    let outliers = [
        (slot * 331 + 7) % HIDDEN,
        (slot * 577 + 91) % HIDDEN,
        4000 - slot,
    ];
    (0..rows * HIDDEN)
        .map(|i| {
            let boost = if outliers.contains(&(i % HIDDEN)) {
                30.0
            } else {
                1.0
            };
            f32_to_f16(rng.unit() * 12f32.sqrt() * sigma * boost)
        })
        .collect()
}

pub(super) struct Rig<'a> {
    pub(super) sess: &'a Session,
    pub(super) meta: &'a DFlash2Meta,
    pub(super) gpu: Gpu<'a>,
    pub(super) embed: DeviceBuffer,
    pub(super) embed_rows: Vec<Vec<u16>>,
    pub(super) workspace: DeviceBuffer,
}

pub(super) fn host_config(
    k1: usize,
    kv_codec: KvCodecKind,
    down_row_scale_floor: f32,
) -> DFlash2HostConfig {
    DFlash2HostConfig {
        hidden_size: HIDDEN as i32,
        vocab_size: VOCAB as i32,
        rms_eps: 1e-5,
        gemma_rms_norm: false,
        rope_theta: 10_000.0,
        tp_size: 1,
        rank: 0,
        kv_codec,
        block_size: KV_BLOCK as i32,
        total_kv_blocks: TOTAL_BLOCKS,
        max_pos: MAX_POS,
        max_step_tokens: STEP_TOKENS,
        max_batch: 1,
        max_blocks_per_seq_cap: MAX_POS / KV_BLOCK,
        dummy_kv_block: (TOTAL_BLOCKS - 1) as i32,
        draft_d2h_slots: 0,
        dummy_gdn_slot: 0,
        phys_dummy_gdn_slot: 0,
        df_max_batch: 1,
        df_steps: k1 - 1,
        target_layer_ids: None,
        mask_token_id: None,
        external_aux_taps: false,
        draft_head_mode: DFlash2DraftHeadMode::HotNvfp4OrFp16,
        mlp_down_row_scale_floor: down_row_scale_floor,
    }
}

/// The engine as the GLM runner builds it: a context step runs in one pass of a scratch that holds
/// all of it (`init_with_step_scratch`), here one of the test's own.
pub(super) fn init_glm_engine(
    sess: &Session,
    arena: &WeightArena,
    meta: &DFlash2Meta,
    host: DFlash2HostConfig,
    stream: OnecatStream,
) -> Result<SharedDFlash2Engine> {
    let taps = meta.target_layer_ids.len();
    let kv_dim = meta.num_key_value_heads * meta.head_dim as usize;
    let step = DrafterStepScratch::new(host.max_step_tokens, taps, HIDDEN, kv_dim)
        .try_map(|&bytes| anyhow::Ok(DeviceView::of(Arc::new(sess.alloc_buffer(bytes)?))))?;
    SharedDFlash2Engine::init_with_step_scratch(sess, arena, meta, host, step, stream)
}

/// What the layer buffers of the engine hold after one layer.
pub(super) struct Snapshot {
    pub(super) residual: Vec<f32>,
    pub(super) hidden: Vec<f32>,
    pub(super) gate_up_max: f32,
    pub(super) row_scale_max: f32,
    /// Largest finite residual (actual units; the FP16 down output is this divided by the row scale).
    pub(super) residual_max: f32,
    pub(super) q_max: f32,
    pub(super) attn_max: f32,
    /// Names of the buffers that hold NaN or Inf (empty when all values are finite).
    pub(super) nonfinite: Vec<&'static str>,
}

fn max_abs(values: &[f32]) -> f32 {
    values.iter().fold(0f32, |m, v| m.max(v.abs()))
}

impl Rig<'_> {
    fn snapshot(&self, engine: &SharedDFlash2Engine, rows: usize) -> Result<Snapshot> {
        let stream = self.sess.compute_stream();
        ops_mem::stream_sync(stream)?;
        let inter = engine.shared.inter_local as usize;
        let residual = download::<f32>(
            self.sess,
            DevicePtr::from_buf(&engine.d_draft_residual),
            rows * HIDDEN,
        )?;
        let hidden = f16s_of(&download::<u16>(
            self.sess,
            DevicePtr::from_buf(&engine.d_draft_hidden),
            rows * HIDDEN,
        )?);
        let gate_up = f16s_of(&download::<u16>(
            self.sess,
            DevicePtr::from_buf(&engine.d_draft_gate_up),
            rows * 2 * inter,
        )?);
        let row_scales = download::<f32>(
            self.sess,
            DevicePtr::from_buf(&engine.d_draft_row_scales),
            rows,
        )?;
        let q_dim = (engine.shared.local_q_heads * engine.shared.head_dim) as usize;
        let q = f16s_of(&download::<u16>(
            self.sess,
            DevicePtr::from_buf(&engine.d_draft_q),
            rows * q_dim,
        )?);
        let attn = f16s_of(&download::<u16>(
            self.sess,
            DevicePtr::from_buf(&engine.d_draft_attn_out),
            rows * q_dim,
        )?);
        let bad: Vec<usize> = (0..residual.len())
            .filter(|&i| !residual[i].is_finite())
            .collect();
        if let Some(&first) = bad.first() {
            eprintln!(
                "residual: {} non-finite values, first at row {} col {} = {}, finite max {}",
                bad.len(),
                first / HIDDEN,
                first % HIDDEN,
                residual[first],
                max_abs(
                    &residual
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .collect::<Vec<_>>()
                )
            );
        }
        let nonfinite = [
            ("residual", &residual),
            ("hidden", &hidden),
            ("gate_up", &gate_up),
            ("q", &q),
            ("attn_out", &attn),
        ]
        .iter()
        .filter(|(_, v)| !v.iter().all(|x| x.is_finite()))
        .map(|(name, _)| *name)
        .collect();
        Ok(Snapshot {
            gate_up_max: max_abs(&gate_up),
            row_scale_max: max_abs(&row_scales),
            residual_max: max_abs(
                &residual
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .collect::<Vec<_>>(),
            ),
            q_max: max_abs(&q),
            attn_max: max_abs(&attn),
            residual,
            hidden,
            nonfinite,
        })
    }
}

pub(super) fn f16s_of(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f16_to_f32(b)).collect()
}

/// Engine for one case with its context KV filled from `taps` (`[slot][ctx_len * 4096]`).
pub(super) fn fill_context(
    rig: &Rig<'_>,
    engine: &SharedDFlash2Engine,
    taps: &[Vec<u16>],
    ctx_len: usize,
) -> Result<()> {
    let stream = rig.sess.compute_stream();
    let positions: Vec<i32> = (0..ctx_len as i32).collect();
    let slots: Vec<i32> = (0..ctx_len).map(slot_of).collect();
    let d_positions = rig.sess.alloc_buffer(ctx_len * 4)?;
    let d_slots = rig.sess.alloc_buffer(ctx_len * 4)?;
    d_positions.copy_from_host_slice(&positions, stream)?;
    d_slots.copy_from_host_slice(&slots, stream)?;
    for start in (0..ctx_len).step_by(STEP_TOKENS) {
        let n = STEP_TOKENS.min(ctx_len - start);
        for (tap, buf) in taps.iter().zip(&engine.d_aux_taps) {
            buf.copy_from_host_slice(&tap[start * HIDDEN..(start + n) * HIDDEN], stream)?;
        }
        engine.populate_context_kv(
            rig.sess,
            n as i32,
            DevicePtr::from_buf(&d_positions).byte_add(start * 4),
            DevicePtr::from_buf(&d_slots).byte_add(start * 4),
            &rig.workspace,
            stream,
        )?;
    }
    ops_mem::stream_sync(stream)?;
    Ok(())
}

/// Metadata of the round (positions, slots, block table) for the query block after the context.
fn round_input(case: &Case) -> MtpRoundInput {
    let blocks = MAX_POS / KV_BLOCK;
    MtpRoundInput {
        num_seqs: 1,
        mtp_steps: (case.k1 - 1) as i32,
        last_accepted_tokens: vec![ANCHOR_ID as i32],
        base_kv_lens: vec![case.ctx_len as i32],
        verify_slot_mapping: (0..case.k1).map(|t| slot_of(case.ctx_len + t)).collect(),
        block_table: (0..blocks).map(|b| physical_block(b) as i32).collect(),
        max_blocks_per_seq: blocks as i32,
        max_kv_len: (case.ctx_len + case.k1) as i32,
        state_slots: vec![0],
        out_state_slots: vec![0; case.k1],
        mtp_seq_slots: vec![0],
        materialize_logits: false,
        rope_pos_deltas: Vec::new(),
        draft_sampling: Vec::new(),
        plain: false,
        lora_adapter_ids: Vec::new(),
        override_draft_tokens: Vec::new(),
    }
}

/// Prepares the round of `case` (metadata, block table, workspace) and hands its pass to `run`.
pub(super) fn with_round<R>(
    rig: &Rig<'_>,
    engine: &mut SharedDFlash2Engine,
    case: &Case,
    run: impl FnOnce(&SharedDFlash2Engine, &DraftPass<'_>) -> Result<R>,
) -> Result<R> {
    let stream = rig.sess.compute_stream();
    let graphs = GraphCache::new(rig.sess)?;
    let block_table = rig.sess.alloc_buffer(MAX_POS / KV_BLOCK * 4)?;
    let layout = engine.prepare_draft_round(
        rig.sess,
        &graphs,
        &round_input(case),
        None,
        &block_table,
        stream,
    )?;
    engine.check_round_shape(layout.eff_b, layout.active_k)?;
    let pass = engine.draft_pass(
        rig.sess,
        None,
        None,
        &block_table,
        &rig.workspace,
        layout.eff_b,
        layout.active_k,
        (case.ctx_len + case.k1) as i32,
        layout.dst_stride as i32,
        stream,
    );
    run(engine, &pass)
}

/// Runs one case on the engine and returns the per-layer snapshots.
fn run_draft_layers(
    rig: &Rig<'_>,
    engine: &mut SharedDFlash2Engine,
    case: &Case,
) -> Result<Vec<Snapshot>> {
    with_round(rig, engine, case, |engine, pass| {
        assert_eq!(
            pass.use_spec_paged_gqa,
            case.k1 == 8,
            "{}: the round takes the other attention route",
            case.name
        );
        let rope = engine.draft_embed(pass, DevicePtr::from_buf(&rig.embed), None)?;
        let mut snaps = vec![rig.snapshot(engine, case.k1)?];
        for d in 0..rig.meta.num_layers {
            engine.draft_layer(pass, rope, d)?;
            snaps.push(rig.snapshot(engine, case.k1)?);
        }
        Ok(snaps)
    })
}

pub(super) fn setup_rig<'a>(
    sess: &'a Session,
    arena: &'a WeightArena,
    meta: &'a DFlash2Meta,
    checkpoint: &Path,
) -> Result<Rig<'a>> {
    let stream = sess.compute_stream();
    let embed_rows = embedding_rows(checkpoint, &[ANCHOR_ID, MASK_ID])?;
    let embed = sess.alloc_zeroed(VOCAB * HIDDEN * 2, stream)?;
    for (row, id) in embed_rows.iter().zip([ANCHOR_ID, MASK_ID]) {
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&embed, id * HIDDEN * 2),
            row,
            stream,
        )?;
    }
    Ok(Rig {
        sess,
        meta,
        gpu: Gpu { sess, arena },
        embed,
        embed_rows,
        workspace: sess.alloc_buffer(WORKSPACE_BYTES)?,
    })
}

pub(super) fn open_session() -> Result<Session> {
    let device = std::env::var("GLM5_TEST_GPU").map_or(0, |v| v.parse().expect("GLM5_TEST_GPU"));
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    Ok(sess)
}

pub(super) fn load_pack(sess: &Session, dir: &Path) -> Result<(WeightArena, DFlash2Meta)> {
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(sess, None, dir, 0, 1, &load)?;
    let meta = detect_dflash2_meta(&arena, sess.compute_stream())?
        .context("the pack holds no DFlash2 metadata")?;
    Ok((arena, meta))
}

/// The packed drafter and the target checkpoint of the environment; these tests are `#[ignore]`d
/// and fail loudly when run (`--ignored`) without them.
pub(super) fn env_paths() -> Result<(PathBuf, PathBuf)> {
    let pack =
        std::env::var_os("GLM_DFLASH2_PACK_DIR").context("GLM_DFLASH2_PACK_DIR must be set")?;
    let checkpoint =
        std::env::var_os("GLM_CHECKPOINT_DIR").context("GLM_CHECKPOINT_DIR must be set")?;
    Ok((pack.into(), checkpoint.into()))
}

#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn pack_carries_the_glm_drafter_shapes() -> Result<()> {
    let (pack, _) = env_paths()?;
    let sess = open_session()?;
    let (arena, meta) = load_pack(&sess, &pack)?;
    assert_eq!(
        (
            meta.num_layers,
            meta.hidden_size,
            meta.intermediate_size,
            meta.num_attention_heads,
            meta.num_key_value_heads,
            meta.head_dim,
            meta.block_size
        ),
        (5, 4096, 12288, 32, 8, 128, 8)
    );
    assert_eq!(meta.target_layer_ids, [5, 14, 24, 33, 42]);
    assert_eq!(
        (
            meta.sliding_window,
            meta.conv_taps,
            meta.conv_group_size,
            meta.mask_token_id
        ),
        (2048, 2, 16, MASK_ID as i32)
    );
    assert!(!meta.is_causal);
    assert_eq!(meta.rope_theta, Some(10_000.0));
    assert!(arena.has("dflash2.candidate_selector.predecessor_codebook"));
    Ok(())
}

/// The GLM drafter runs with `HotNvfp4OrFp16` heads, and its pack carries the candidate selector
/// tensors: the engine holds the selector (at rank 256, top 16) whatever the head mode.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn the_engine_loads_the_selector_the_pack_carries() -> Result<()> {
    let (pack, _) = env_paths()?;
    let sess = open_session()?;
    let (arena, meta) = load_pack(&sess, &pack)?;
    let host = host_config(
        7,
        KvCodecKind::Fp16,
        ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
    );
    assert_eq!(host.draft_head_mode, DFlash2DraftHeadMode::HotNvfp4OrFp16);
    let engine = init_glm_engine(&sess, &arena, &meta, host, sess.compute_stream())?;
    let selector = engine
        .candidate_selector
        .as_ref()
        .context("the engine of a pack with selector tensors holds no selector")?;
    assert_eq!((selector.rank_dim, selector.top_k), (256, 16));
    assert_eq!(selector.max_steps, 6);
    Ok(())
}

/// Runs one case of `CASES` against the reference.
fn check_case(index: usize) -> Result<()> {
    let (pack, checkpoint) = env_paths()?;
    let case = &CASES[index];
    let sess = open_session()?;
    let (arena, meta) = load_pack(&sess, &pack)?;
    let rig = setup_rig(&sess, &arena, &meta, &checkpoint)?;
    let taps: Vec<Vec<u16>> = (0..meta.target_layer_ids.len())
        .map(|slot| synthetic_taps(case.ctx_len, slot, case.sigma))
        .collect();
    let mut engine = init_glm_engine(
        &sess,
        &arena,
        &meta,
        host_config(
            case.k1,
            KvCodecKind::Fp16,
            ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
        ),
        sess.compute_stream(),
    )?;
    fill_context(&rig, &engine, &taps, case.ctx_len)?;
    let snaps = run_draft_layers(&rig, &mut engine, case)?;
    let dims = dims_of(&meta, case);
    let (reports, kv) = reference_layers(&rig, &engine, &dims, &taps, &snaps)?;
    print_report(case, &reports, &kv, &snaps);
    check_report(case, &reports, &kv, &snaps);
    Ok(())
}

/// Negative control of the GLM `dflash2_mlp_down_row_scale_floor` capability: at a floor of 1 (the Qwen setting) the `down_proj`
/// output of layer 0 overflows FP16 on the window-cut case.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn down_output_overflows_without_headroom() -> Result<()> {
    let (pack, checkpoint) = env_paths()?;
    let case = &CASES[1];
    let sess = open_session()?;
    let (arena, meta) = load_pack(&sess, &pack)?;
    let rig = setup_rig(&sess, &arena, &meta, &checkpoint)?;
    let taps: Vec<Vec<u16>> = (0..meta.target_layer_ids.len())
        .map(|slot| synthetic_taps(case.ctx_len, slot, case.sigma))
        .collect();
    let mut engine = init_glm_engine(
        &sess,
        &arena,
        &meta,
        host_config(case.k1, KvCodecKind::Fp16, 1.0),
        sess.compute_stream(),
    )?;
    fill_context(&rig, &engine, &taps, case.ctx_len)?;
    let snaps = run_draft_layers(&rig, &mut engine, case)?;
    assert!(
        snaps[1].nonfinite.contains(&"residual"),
        "layer 0 stayed finite without headroom: the floor is not needed"
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn engine_block_7_context_300() -> Result<()> {
    check_case(0)
}

#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn engine_block_7_window_cuts_context() -> Result<()> {
    check_case(1)
}

#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn engine_block_8_spec_paged_gqa() -> Result<()> {
    check_case(2)
}

#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn engine_block_7_range_stress() -> Result<()> {
    check_case(3)
}

/// An engine that reads the taps from the target's own buffers (`external_aux_taps`) writes the
/// same context KV as one that copies them into its own: every byte of every layer's K and V cache.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn external_taps_fill_the_same_context_kv_as_the_engines_own() -> Result<()> {
    let (pack, _) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let floor = ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor();
    let ctx_len = 300;
    let taps: Vec<Vec<u16>> = (0..meta.target_layer_ids.len())
        .map(|slot| synthetic_taps(ctx_len, slot, 1.0))
        .collect();
    let positions: Vec<i32> = (0..ctx_len as i32).collect();
    let slots: Vec<i32> = (0..ctx_len).map(slot_of).collect();
    let d_positions = sess.alloc_buffer(ctx_len * 4)?;
    let d_slots = sess.alloc_buffer(ctx_len * 4)?;
    d_positions.copy_from_host_slice(&positions, stream)?;
    d_slots.copy_from_host_slice(&slots, stream)?;
    let workspace = sess.alloc_buffer(WORKSPACE_BYTES)?;

    let own = init_glm_engine(
        &sess,
        &arena,
        &meta,
        host_config(7, KvCodecKind::Fp16, floor),
        stream,
    )?;
    for (tap, buf) in taps.iter().zip(&own.d_aux_taps) {
        buf.copy_from_host_slice(tap, stream)?;
    }
    own.populate_context_kv(
        &sess,
        ctx_len as i32,
        DevicePtr::from_buf(&d_positions),
        DevicePtr::from_buf(&d_slots),
        &workspace,
        stream,
    )?;

    let external = init_glm_engine(
        &sess,
        &arena,
        &meta,
        DFlash2HostConfig {
            external_aux_taps: true,
            ..host_config(7, KvCodecKind::Fp16, floor)
        },
        stream,
    )?;
    assert!(
        external.d_aux_taps.is_empty(),
        "the engine allocated taps of its own"
    );
    let target_taps: Vec<DeviceBuffer> = taps
        .iter()
        .map(|tap| {
            let buf = sess.alloc_buffer(tap.len() * 2)?;
            buf.copy_from_host_slice(tap, stream)?;
            Ok(buf)
        })
        .collect::<Result<_>>()?;
    let pointers: Vec<DevicePtr> = target_taps.iter().map(DevicePtr::from_buf).collect();
    external.populate_context_kv_from_external_taps(
        &sess,
        &pointers,
        ctx_len as i32,
        DevicePtr::from_buf(&d_positions),
        DevicePtr::from_buf(&d_slots),
        &workspace,
        stream,
    )?;

    for (layer, (a, b)) in own
        .shared
        .k_caches
        .iter()
        .zip(&external.shared.k_caches)
        .chain(own.shared.v_caches.iter().zip(&external.shared.v_caches))
        .enumerate()
    {
        let bytes_a = download::<u8>(&sess, DevicePtr::from_buf(a), a.len())?;
        let bytes_b = download::<u8>(&sess, DevicePtr::from_buf(b), b.len())?;
        assert!(bytes_a == bytes_b, "context KV cache {layer} differs");
        assert!(
            bytes_a.iter().any(|&byte| byte != 0),
            "nothing was written to context KV cache {layer}"
        );
    }
    Ok(())
}
