// SPDX-License-Identifier: Apache-2.0
// Shared helpers of the GLM-5.3-Flash GPU tests: the test environment (checkpoint, packs, card),
// number formats, arena readback, an FP8 CPU reference linear, deterministic activations and the
// stage pack.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_ops::DeviceView;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use onecat_plan::{
    GlmStageLayers, INDEXER_SCORES_BUDGET_BYTES, IndexerOwned, ModelConfig, PersistentScratch,
    PlaceFn, hc_scratch_bytes, kda_scratch_bytes, mla_scratch_bytes, moe_scratch_bytes, test_env,
};
use onecat_weights::{
    Glm5PackOptions, WeightArena, f32_to_f16, pack_glm5_drafter, pack_glm5_stage,
};
use rayon::prelude::*;

use super::layer::Glm5ScratchPlan;
use super::layer_tests::STREAMS;
use super::{
    Glm5HcScratch, Glm5IndexerScratch, Glm5IndexerSpec, Glm5KdaScratch, Glm5KdaSpec, Glm5KdaState,
    Glm5LayerScratch, Glm5LayerSpec, Glm5MlaCache, Glm5MlaScratch, Glm5MlaSpec, Glm5MoeScratch,
    Glm5MoeSpec, Glm5Workspace,
};
use crate::blocks::scratch_arena::ScratchArena;
use crate::blocks::{HybridGdnPool, Nvfp4ExpertsPrepack};

/// The GLM-5.3-Flash checkpoint (`GLM_CHECKPOINT_DIR`); a test that calls it is `#[ignore]`d.
pub(crate) fn checkpoint() -> Result<PathBuf> {
    test_env::require_path("GLM_CHECKPOINT_DIR")
}

/// `{base}/../stage{stage}-{split}` with commas as dashes, next to the pack directory that the
/// environment variable `var` names.
pub(crate) fn pack_dir_beside(var: &str, split: &str, stage: usize) -> Result<PathBuf> {
    let base = test_env::require_path(var)?;
    let parent = base
        .parent()
        .with_context(|| format!("{var} has no parent directory"))?;
    Ok(parent.join(format!("stage{stage}-{}", split.replace(',', "-"))))
}

/// A session on the test card (`GLM5_TEST_GPU`, device 0 when unset), bound to this thread.
pub(crate) fn session() -> Result<Session> {
    let sess = Session::new(test_env::gpu_device()?)?;
    sess.bind_thread()?;
    Ok(sess)
}

/// Runs `bind` (a `resolve` of layers) with the expert prepack of `sess`'s card and waits for it.
/// The arena it binds is rewritten in place: read CPU references from a second, unbound arena.
pub(crate) fn bind_prepacked<T>(
    sess: &Session,
    cfg: &ModelConfig,
    bind: impl FnOnce(&mut Nvfp4ExpertsPrepack, OnecatStream) -> Result<T>,
) -> Result<T> {
    bind_prepacked_for(
        sess,
        cfg.hidden_size as i32,
        cfg.moe_intermediate_size as i32,
        bind,
    )
}

/// Like `bind_prepacked` for the routed experts of a rank that holds `moe_inter` of their width.
pub(crate) fn bind_prepacked_for<T>(
    sess: &Session,
    hidden_size: i32,
    moe_inter: i32,
    bind: impl FnOnce(&mut Nvfp4ExpertsPrepack, OnecatStream) -> Result<T>,
) -> Result<T> {
    let stream = sess.compute_stream();
    let mut prepack = Nvfp4ExpertsPrepack::new(sess, hidden_size, moe_inter)?;
    let started = std::time::Instant::now();
    let bound = bind(&mut prepack, stream)?;
    let layers = prepack.finish(stream)?;
    eprintln!(
        "expert prepack: {layers} MoE layer(s) in {:.3} s",
        started.elapsed().as_secs_f64()
    );
    Ok(bound)
}

pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

pub(crate) fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((byte >> 3) & 0xf);
    let man = f32::from(byte & 7);
    if exp == 0 {
        sign * man / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

/// MXFP8 scales: E8M0 exponent bytes `e` are exactly `2^(e - 127)`, `0` is the subnormal
/// `2^-127` and `255` is NaN (bit-identical to the kernel's `e8m0_to_f32`).
pub(super) fn e8m0_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .iter()
        .map(|&e| match e {
            0 => f32::from_bits(1 << 22),
            255 => f32::NAN,
            e => f32::from_bits(u32::from(e) << 23),
        })
        .collect()
}

pub(crate) fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// FP16 tensor bytes as f32 values.
pub(crate) fn f16s(bytes: &[u8]) -> Vec<f32> {
    u16s(bytes).into_iter().map(f16_to_f32).collect()
}

/// Reads tensors of a loaded arena back to the host.
pub(crate) struct Gpu<'a> {
    pub(crate) sess: &'a Session,
    pub(crate) arena: &'a WeightArena,
}

/// `len` bytes at `src` on the device, read back on the compute stream.
pub(crate) fn copy_out(sess: &Session, src: DevicePtr, len: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; len];
    ops_mem::memcpy_d2h_slice_async(&mut out, src, sess.compute_stream())?;
    ops_mem::stream_sync(sess.compute_stream())?;
    Ok(out)
}

/// The streams `[tokens, 4, hidden]` FP32 at `src`, as bytes.
pub(crate) fn read_streams(
    sess: &Session,
    src: DevicePtr,
    tokens: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    copy_out(sess, src, tokens * STREAMS * hidden * 4)
}

/// The streams `[tokens, 4, hidden]` FP32 at `src`, as values.
pub(crate) fn read_streams_f32(
    sess: &Session,
    src: DevicePtr,
    tokens: usize,
    hidden: usize,
) -> Result<Vec<f32>> {
    Ok(f32s(&read_streams(sess, src, tokens, hidden)?))
}

impl Gpu<'_> {
    pub(crate) fn copy_out(&self, src: DevicePtr, len: usize) -> Result<Vec<u8>> {
        copy_out(self.sess, src, len)
    }

    /// `len` bytes of arena tensor `name`, starting at `offset`.
    pub(crate) fn tensor(&self, name: &str, offset: usize, len: usize) -> Result<Vec<u8>> {
        let (_, ptr) = self.arena.get(name)?;
        self.copy_out(DevicePtr::from_raw(ptr).byte_add(offset), len)
    }

    pub(crate) fn whole(&self, name: &str) -> Result<Vec<u8>> {
        let (meta, _) = self.arena.get(name)?;
        self.tensor(name, 0, meta.nbytes as usize)
    }
}

/// FP8 linear `[n, k]` with block-128 (FP32) or MXFP8 (`[n, k/32]`, E8M0 bytes) scales, dequantised
/// row by row. The block shape follows from the scale shape, like the loader derives it.
pub(crate) struct Fp8Linear {
    codes: Vec<u8>,
    scales: Vec<f32>,
    pub(crate) n: usize,
    pub(crate) k: usize,
    block_n: usize,
    block_k: usize,
}

impl Fp8Linear {
    pub(crate) fn load(gpu: &Gpu, prefix: &str) -> Result<Self> {
        let (meta, _) = gpu.arena.get(&format!("{prefix}.weight"))?;
        let (scale_meta, _) = gpu.arena.get(&format!("{prefix}.weight_scale_inv"))?;
        let (n, k) = (meta.shape[0] as usize, meta.shape[1] as usize);
        let (scale_rows, scale_cols) = (scale_meta.shape[0] as usize, scale_meta.shape[1] as usize);
        Ok(Self {
            codes: gpu.whole(&format!("{prefix}.weight"))?,
            scales: if scale_meta.dtype == OnecatDtype::ONECAT_DTYPE_UINT8 {
                e8m0_to_f32s(&gpu.whole(&format!("{prefix}.weight_scale_inv"))?)
            } else {
                f32s(&gpu.whole(&format!("{prefix}.weight_scale_inv"))?)
            },
            n,
            k,
            block_n: n / scale_rows,
            block_k: k / scale_cols,
        })
    }

    pub(crate) fn apply(&self, x: &[f32]) -> Vec<f32> {
        let blocks_k = self.k / self.block_k;
        (0..self.n)
            .into_par_iter()
            .map(|row| {
                let scale_row = &self.scales[(row / self.block_n) * blocks_k..][..blocks_k];
                let codes = &self.codes[row * self.k..][..self.k];
                codes
                    .iter()
                    .zip(x)
                    .enumerate()
                    .map(|(col, (&c, &xv))| e4m3_to_f32(c) * scale_row[col / self.block_k] * xv)
                    .sum()
            })
            .collect()
    }
}

/// Deterministic FP16 activations of magnitude ~0.1 to 2, like normalised hidden states.
pub(crate) fn activations(tokens: usize, hidden: usize) -> Vec<u16> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    (0..tokens * hidden)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let sign = ((state >> 63) as u16) << 15;
            let exp = 11 + ((state >> 20) % 6) as u16;
            sign | (exp << 10) | ((state >> 40) & 0x3ff) as u16
        })
        .collect()
}

/// Runs `rank_fn(rank, session, communicator)` on one thread per card of a stage of `width` cards
/// (`GLM5_TEST_TP_GPUS`) and returns what each rank returned. The ranks meet
/// in the all-reduces of the code they run, so every rank must make the same calls.
pub(crate) fn on_cards<T: Send>(
    width: usize,
    rank_fn: impl Fn(usize, &Session, &Comm) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let sessions = tp_devices(width)?
        .into_iter()
        .map(|device| Ok(Session::new(device)?))
        .collect::<Result<Vec<_>>>()?;
    let comms = Comm::create_local_p2p(&sessions)?;
    std::thread::scope(|scope| {
        let rank_fn = &rank_fn;
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(comms)
            .enumerate()
            .map(|(rank, (sess, comm))| {
                scope.spawn(move || -> Result<T> {
                    sess.bind_thread()?;
                    rank_fn(rank, &sess, &comm)
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(rank, handle)| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("rank {rank} panicked"))?
            })
            .collect()
    })
}

/// A test run again in a child process: how it ended, and what it printed.
pub(crate) struct ChildRun {
    pub(crate) status: ExitStatus,
    /// Standard output and standard error together.
    pub(crate) output: String,
}

/// Runs `test` (the full path of an `#[ignore]`d test of this binary) in a child process with `env`
/// set. For a run that ends a card's CUDA context on purpose (a kernel that traps): the context is
/// unusable afterwards, so the rest of the tests must not share the process. A child that has not
/// ended within `timeout` is killed and is an error.
pub(crate) fn run_test_in_child(
    test: &str,
    env: &[(&str, &str)],
    timeout: Duration,
) -> Result<ChildRun> {
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "--include-ignored",
            "--exact",
            test,
            "--nocapture",
            "--test-threads=1",
        ])
        .envs(env.iter().copied())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // The pipes are drained while the child runs, or a chatty child would block on a full pipe.
    let readers: Vec<_> = [
        child
            .stdout
            .take()
            .map(|pipe| Box::new(pipe) as Box<dyn std::io::Read + Send>),
        child
            .stderr
            .take()
            .map(|pipe| Box::new(pipe) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    .map(|mut pipe| {
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = std::io::Read::read_to_string(&mut pipe, &mut text);
            text
        })
    })
    .collect();
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if started.elapsed() > timeout {
            child.kill()?;
            child.wait()?;
            bail!("the child process of {test} did not end within {timeout:?}");
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    let output = readers
        .into_iter()
        .map(|reader| reader.join().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(ChildRun { status, output })
}

/// Packs `layer_split` stage `stage` of `checkpoint` into `pack_dir` unless a pack is already there.
pub(crate) fn ensure_pack(
    checkpoint: &Path,
    pack_dir: &Path,
    layer_split: &str,
    stage: usize,
) -> Result<()> {
    ensure_pack_for_width(checkpoint, pack_dir, layer_split, stage, 1)
}

/// Like `ensure_pack` for a stage of `width` cards (`rank0.1cw` .. `rank{width-1}.1cw`).
pub(crate) fn ensure_pack_for_width(
    checkpoint: &Path,
    pack_dir: &Path,
    layer_split: &str,
    stage: usize,
    width: usize,
) -> Result<()> {
    if pack_dir.join(format!("rank{}.1cw", width - 1)).is_file() {
        return Ok(());
    }
    let opts = Glm5PackOptions {
        tp: width,
        pp_size: layer_split.split(',').count(),
        pp_stage: stage,
        layer_split: Some(layer_split.to_string()),
        ..Glm5PackOptions::default()
    };
    pack_glm5_stage(checkpoint, pack_dir, &opts)?;
    Ok(())
}

/// Runs `rank_fn(rank, session, communicator)` on one thread per card of a stage of `width` cards
/// (`GLM5_TEST_TP_GPUS`) and returns what each rank returned. The ranks meet
/// in the all-reduces of the code they run, so every rank must make the same calls.
pub(crate) fn on_cards<T: Send>(
    width: usize,
    rank_fn: impl Fn(usize, &Session, &Comm) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let sessions = tp_devices(width)?
        .into_iter()
        .map(|device| Ok(Session::new(device)?))
        .collect::<Result<Vec<_>>>()?;
    let comms = Comm::create_local_p2p(&sessions)?;
    std::thread::scope(|scope| {
        let rank_fn = &rank_fn;
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(comms)
            .enumerate()
            .map(|(rank, (sess, comm))| {
                scope.spawn(move || -> Result<T> {
                    sess.bind_thread()?;
                    rank_fn(rank, &sess, &comm)
                })
            })
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(rank, handle)| {
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("rank {rank} panicked"))?
            })
            .collect()
    })
}

/// The pack of stage `stage` of `layer_split` for a stage of `width` cards, made on demand in
/// `GLM5_TEST_TP_PACKS_DIR` (a directory of its own for every split, stage and width).
pub(crate) fn tp_pack(
    checkpoint: &Path,
    layer_split: &str,
    stage: usize,
    width: usize,
) -> Result<PathBuf> {
    let dir = test_env::require_path("GLM5_TEST_TP_PACKS_DIR")?.join(format!(
        "stage{stage}-{}-tp{width}",
        layer_split.replace(',', "-")
    ));
    ensure_pack_for_width(checkpoint, &dir, layer_split, stage, width)?;
    Ok(dir)
}

/// The drafter pack for a last stage of `width` cards, made on demand from the drafter checkpoint
/// (`GLM_DFLASH2_DRAFTER_DIR`) and the embedding of `checkpoint` in `GLM5_TEST_TP_PACKS_DIR`.
pub(crate) fn drafter_pack(checkpoint: &Path, width: usize) -> Result<PathBuf> {
    let dir = test_env::require_path("GLM5_TEST_TP_PACKS_DIR")?.join(format!("drafter-tp{width}"));
    if !dir.join(format!("rank{}.1cw", width - 1)).is_file() {
        pack_glm5_drafter(
            &test_env::require_path("GLM_DFLASH2_DRAFTER_DIR")?,
            checkpoint,
            &dir,
            width,
        )?;
    }
    Ok(dir)
}

/// The cards of a tensor-parallel test, one per rank: `GLM5_TEST_TP_GPUS`, e.g. `1,3`.
pub(crate) fn tp_devices(width: usize) -> Result<Vec<i32>> {
    let devices = test_env::require("GLM5_TEST_TP_GPUS")?
        .split(',')
        .map(|device| {
            device
                .trim()
                .parse::<i32>()
                .context("GLM5_TEST_TP_GPUS is a list of device indices")
        })
        .collect::<Result<Vec<_>>>()?;
    anyhow::ensure!(
        devices.len() >= width,
        "GLM5_TEST_TP_GPUS names {} cards, the test needs {width}",
        devices.len()
    );
    Ok(devices[..width].to_vec())
}

// Scratches that own an allocation. The stage and the runner cut theirs from the stage's scratch
// arena; only the tests of one block at a time need a scratch of its own.

impl ScratchArena {
    /// An arena for one block on its own: `declare` places the block's buffers, all persistent, and
    /// returns what the block cuts its views from.
    pub(crate) fn standalone<S>(
        sess: &Session,
        declare: impl FnOnce(&mut PlaceFn) -> S,
    ) -> Result<(Self, S)> {
        let mut persistent = PersistentScratch::new();
        let slots = declare(&mut |name, bytes, _| persistent.place(name, bytes));
        let arena = Self::alloc(sess, &persistent.into_phases().finish())?;
        Ok((arena, slots))
    }
}

impl Glm5Workspace {
    /// A workspace with an allocation of its own.
    pub(crate) fn new(sess: &Session) -> Result<Self> {
        Ok(Self(DeviceView::of(std::sync::Arc::new(
            sess.alloc_buffer(Self::BYTES)?,
        ))))
    }
}

impl Glm5HcScratch {
    pub(crate) fn new(sess: &Session, max_tokens: i32) -> Result<Self> {
        let bytes = hc_scratch_bytes(max_tokens as usize);
        let (arena, slots) = ScratchArena::standalone(sess, |place| bytes.place(place))?;
        Self::from_slots(&arena, max_tokens, &slots)
    }
}

impl Glm5MoeScratch {
    pub(crate) fn new(sess: &Session, spec: &Glm5MoeSpec, max_tokens: i32) -> Result<Self> {
        let bytes = moe_scratch_bytes(
            max_tokens as usize,
            spec.hidden_size as usize,
            spec.num_experts as usize,
            spec.top_k as usize,
            spec.shared_inter as usize,
        );
        let (arena, slots) = ScratchArena::standalone(sess, |place| bytes.place(place))?;
        Self::from_slots(&arena, max_tokens, &slots)
    }
}

impl Glm5KdaScratch {
    pub(crate) fn new(sess: &Session, spec: &Glm5KdaSpec, max_tokens: i32) -> Result<Self> {
        let bytes = kda_scratch_bytes(
            max_tokens as usize,
            spec.num_heads as usize,
            spec.head_dim as usize,
        );
        let (arena, slots) = ScratchArena::standalone(sess, |place| bytes.place(place))?;
        Self::from_slots(&arena, max_tokens, &slots)
    }
}

impl Glm5MlaScratch {
    /// `max_context` bounds the positions the indexer scores, `owned` sizes its owned-block lists;
    /// the indexer's buffers are included.
    pub(crate) fn new(
        sess: &Session,
        spec: &Glm5MlaSpec,
        max_tokens: i32,
        max_context: i32,
        owned: IndexerOwned,
    ) -> Result<Self> {
        let (max_pools, score_rows, indexer_bytes) =
            spec.indexer
                .scratch_bytes(max_tokens, max_context, INDEXER_SCORES_BUDGET_BYTES, owned);
        let bytes = mla_scratch_bytes(max_tokens as usize, &spec.dims(), indexer_bytes);
        let (arena, slots) = ScratchArena::standalone(sess, |place| bytes.place(place))?;
        Self::from_slots(&arena, max_tokens, max_pools, score_rows, owned, &slots)
    }
}

impl Glm5IndexerScratch {
    /// The score buffer takes `INDEXER_SCORES_BUDGET_BYTES`, the share the planner reserved;
    /// `owned` sizes the owned-block lists for the sequences and context the scratch serves.
    pub(crate) fn new(
        sess: &Session,
        spec: &Glm5IndexerSpec,
        max_tokens: i32,
        max_context: i32,
        owned: IndexerOwned,
    ) -> Result<Self> {
        Self::with_scores_budget(
            sess,
            spec,
            max_tokens,
            max_context,
            INDEXER_SCORES_BUDGET_BYTES,
            owned,
        )
    }

    /// Like `new` with an explicit byte budget for the pool scores; `pick` scores that many rows
    /// per pass.
    pub(crate) fn with_scores_budget(
        sess: &Session,
        spec: &Glm5IndexerSpec,
        max_tokens: i32,
        max_context: i32,
        scores_budget_bytes: u64,
        owned: IndexerOwned,
    ) -> Result<Self> {
        let (max_pools, score_rows, bytes) =
            spec.scratch_bytes(max_tokens, max_context, scores_budget_bytes, owned);
        let (arena, slots) = ScratchArena::standalone(sess, |place| bytes.place(place))?;
        Self::from_slots(&arena, max_tokens, max_pools, score_rows, owned, &slots)
    }
}

impl Glm5LayerScratch {
    /// Without the stage's streams and embedded rows. `max_context` bounds the positions the
    /// indexer of the MLA layers scores.
    pub(crate) fn new(
        sess: &Session,
        spec: &Glm5LayerSpec,
        max_tokens: i32,
        max_context: i32,
        layers: &GlmStageLayers,
        owned: IndexerOwned,
    ) -> Result<Self> {
        let mut plan = Glm5ScratchPlan::new(spec, layers, max_tokens, max_context, owned);
        plan.bytes.streams = 0;
        plan.bytes.embedded = 0;
        let layout = plan.bytes.layout();
        let arena = ScratchArena::alloc(sess, &layout.layout)?;
        Self::from_slots(&arena, &plan, &layout.slots)
    }
}

/// The pool of one KDA layer with `usable_slots` sequence slots and the state viewing it; the pool
/// must outlive the state.
pub(crate) fn kda_state(
    sess: &Session,
    spec: &Glm5KdaSpec,
    usable_slots: usize,
    stream: onecat_ops::OnecatStream,
) -> Result<(HybridGdnPool, Glm5KdaState)> {
    let pool = HybridGdnPool::alloc(sess, &spec.pool_config(1, usable_slots, 0), stream)?;
    let state = Glm5KdaState::from_pool_layer(spec, &pool.layers[0], pool.phys_total_slots)?;
    Ok((pool, state))
}

pub(crate) fn upload<T: Copy>(sess: &Session, host: &[T]) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(std::mem::size_of_val(host))?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, sess.compute_stream())?;
    Ok(buf)
}

/// `silu(min(gate, limit)) * clamp(up, -limit, limit)`, the SwiGLU of the checkpoint.
pub(crate) fn swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    silu(gate.min(limit)) * up.clamp(-limit, limit)
}

pub(crate) fn mid_activation(gate_up: &[f32], limit: f32) -> Vec<f32> {
    let inter = gate_up.len() / 2;
    (0..inter)
        .map(|i| swiglu(gate_up[i], gate_up[inter + i], limit))
        .collect()
}

/// Deterministic pseudo-random numbers for test inputs.
pub(crate) struct Lcg(pub(crate) u64);

impl Lcg {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// Uniform in `[-0.5, 0.5)`.
    pub(crate) fn unit(&mut self) -> f32 {
        (self.next() % 1_000_000) as f32 / 1_000_000.0 - 0.5
    }

    /// Uniform in `0..bound`.
    pub(crate) fn below(&mut self, bound: usize) -> usize {
        (self.next() as usize) % bound
    }

    /// Fisher-Yates shuffle.
    pub(crate) fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

pub(crate) fn random_f16(rng: &mut Lcg, count: usize) -> Vec<u16> {
    (0..count).map(|_| f32_to_f16(rng.unit())).collect()
}

pub(crate) fn halves(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f16_to_f32(b)).collect()
}

pub(crate) fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (err / norm).sqrt()
}

/// Reads `len` elements of a device buffer back to the host.
pub(crate) fn download<T: Copy + Default>(
    sess: &Session,
    buf: impl Into<DevicePtr>,
    len: usize,
) -> Result<Vec<T>> {
    let mut host = vec![T::default(); len];
    ops_mem::memcpy_d2h_slice_async(&mut host, buf.into(), sess.compute_stream())?;
    ops_mem::stream_sync(sess.compute_stream())?;
    Ok(host)
}

#[test]
fn e8m0_scales_match_the_kernel_at_the_edges() {
    let v = e8m0_to_f32s(&[0, 1, 127, 254, 255]);
    assert_eq!(v[0], 2f32.powi(-127));
    assert_eq!(v[1], 2f32.powi(-126));
    assert_eq!(v[2], 1.0);
    assert_eq!(v[3], 2f32.powi(127));
    assert!(v[4].is_nan());
}

/// A value as the device holds it after the FP16 rounding of a block boundary.
pub(crate) fn f16_round(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

/// `f16_round` of every value.
pub(crate) fn f16_rounded(values: Vec<f32>) -> Vec<f32> {
    values.into_iter().map(f16_round).collect()
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x * rsqrt(mean(x^2) + eps) * weight` in f32.
pub(crate) fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let rstd = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * rstd * w).collect()
}

/// `y = W x` for `W` of `[n, k]` row-major, a row per rayon task.
pub(crate) fn matvec(w: &[f32], x: &[f32], k: usize) -> Vec<f32> {
    w.par_chunks(k)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// The scale the attention multiplies a code with: `dequant_i8x8_fast` rounds it to FP16 while it
/// is within 1e-4 to 32768.
fn kernel_scale(scale: f32) -> f32 {
    if (1e-4..=32768.0).contains(&scale) {
        f16_to_f32(onecat_weights::f32_to_f16(scale))
    } else {
        scale
    }
}

/// One cached value as the attention reads it: the code times the scale, rounded to FP16.
fn dequantised(code: f32, scale: f32) -> f32 {
    f16_to_f32(onecat_weights::f32_to_f16(code * kernel_scale(scale)))
}

/// The rows the INT8 cache holds for `row` (FP16 values as f32), read back as the attention
/// reads them: per 64 values one scale `amax / 127` (1 for an all-zero group), codes rounded to
/// nearest even, dequantised to FP16. The host mirror of `attn_paged_latent_write_int8` and of
/// `dequant_i8x8_fast`.
pub(super) fn int8_group64_roundtrip(row: &[f32]) -> Vec<f32> {
    row.chunks(onecat_plan::GLM_KV_SCALE_GROUP)
        .flat_map(|group| {
            let amax = group.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (scale, inv_scale) = if amax > 1e-8 {
                (amax * (1.0 / 127.0), 127.0 / amax)
            } else {
                (1.0, 0.0)
            };
            group
                .iter()
                .map(move |v| {
                    let code = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0);
                    dequantised(code, scale)
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The latent rows of positions `positions` of one sequence as the device cache holds them
/// (dequantised the way the attention reads them): the device's own rows, not a host rounding of
/// the reference. `block_table` maps a position's block of `block_size` rows to its cache block.
pub(super) fn cached_latent_rows(
    sess: &Session,
    cache: &Glm5MlaCache,
    block_table: &[i32],
    block_size: usize,
    positions: Range<usize>,
) -> Result<Vec<Vec<f32>>> {
    let width = onecat_plan::GLM_KV_SCALE_GROUP;
    let total_rows = cache.num_blocks as usize * block_size;
    let latent_width = cache.latent.len() / total_rows;
    let codes: Vec<i8> = download(sess, DevicePtr::from_buf(&cache.latent), cache.latent.len())?;
    let scales: Vec<f32> = download(
        sess,
        DevicePtr::from_buf(&cache.latent_scales),
        cache.latent_scales.len() / 4,
    )?;
    let groups = latent_width / width;
    Ok(positions
        .map(|position| {
            let row =
                block_table[position / block_size] as usize * block_size + position % block_size;
            (0..latent_width)
                .map(|i| {
                    dequantised(
                        f32::from(codes[row * latent_width + i]),
                        scales[row * groups + i / width],
                    )
                })
                .collect()
        })
        .collect())
}
