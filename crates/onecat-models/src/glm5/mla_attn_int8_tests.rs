// SPDX-License-Identifier: Apache-2.0
// GPU tests of the INT8 latent MLA attention entry (`onecat_attn_mla_latent_int8`) over a latent
// cache written by `onecat_attn_paged_latent_write_int8` (512 INT8 per row, one FP32 scale per 64).
//
// Runs only when `GLM5_TEST_GPU` names a device. Shapes follow `mla_attn_tests.rs` (GLM-5.3-Flash:
// latent 512, 64 and 12 heads, top-k width 2051 with -1 and future entries, shuffled physical
// blocks). The source rows are Gaussian with every fourth 64-group holding one outlier (x20), the
// case where a per-group format loses most. Three questions are answered per case:
//   (a) does the kernel match a CPU attention over the rows it should read (kernel error only),
//   (b) how far is the INT8 result from the exact FP16 attention, next to the FP16 kernel's own error,
//   (c) is INT8 at least as accurate as the V1 cache format (FP8 e4m3, power-of-two scale per 64).

use anyhow::Result;
use onecat_ops::mla::{attn_mla_latent_fp16, attn_mla_latent_int8, attn_paged_latent_write_int8};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatMlaAttnDesc, OnecatMlaLatentInt8Desc,
    OnecatPagedLatentInt8WriteDesc, Session,
};
use onecat_weights::f32_to_f16;

use super::mla_attn_tests::{
    BLOCK_SIZE, LATENT, SOFTMAX_SCALE, Shape, Token, reference, test_session, topk_list,
};
use super::test_support::{Lcg, download, f16_to_f32, halves, rel_rms, upload};

const GROUP: usize = 64;
const GROUPS: usize = LATENT / GROUP;

/// Standard normal by Box-Muller.
fn gauss(rng: &mut Lcg) -> f32 {
    let u1 = rng.unit() + 0.5 + 1e-6;
    let u2 = rng.unit() + 0.5;
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn gauss_f16(rng: &mut Lcg, count: usize, sigma: f32) -> Vec<u16> {
    (0..count).map(|_| f32_to_f16(sigma * gauss(rng))).collect()
}

/// Latent rows: Gaussian, with one element x20 in every fourth group.
fn latent_rows(rng: &mut Lcg, len: usize) -> Vec<u16> {
    let mut rows = gauss_f16(rng, len * LATENT, 1.0);
    for group in (0..len * GROUPS).step_by(4) {
        let at = group * GROUP + (rng.next() as usize) % GROUP;
        rows[at] = f32_to_f16(20.0 * f16_to_f32(rows[at]));
    }
    rows
}

/// FP8 e4m3fn value nearest to `x` (ties to even), saturating at 448.
fn e4m3_round(x: f32) -> f32 {
    let magnitude = x.abs().min(448.0);
    if magnitude == 0.0 {
        return 0.0;
    }
    let exponent = (magnitude.log2().floor() as i32).max(-6);
    let step = 2f32.powi(exponent - 3);
    ((magnitude / step).round_ties_even() * step).copysign(x)
}

/// V1 cache format (`fp8_kv.py`): per 64 values scale `2^ceil(log2(amax / 448))`, value divided
/// by it and clamped to +-448, rounded to e4m3. Returns the values read back.
fn e4m3_roundtrip(row: &[f32]) -> Vec<f32> {
    row.chunks(GROUP)
        .flat_map(|group| {
            let amax = group.iter().fold(1e-4f32, |m, v| m.max(v.abs()));
            let scale = (amax / 448.0).log2().ceil().exp2();
            group
                .iter()
                .map(move |v| e4m3_round((v / scale).clamp(-448.0, 448.0)) * scale)
                .collect::<Vec<_>>()
        })
        .collect()
}

pub(super) struct Caches {
    fp16: DeviceBuffer,
    int8: DeviceBuffer,
    scales: DeviceBuffer,
    block_table: DeviceBuffer,
    /// Per sequence, the source rows (FP16 values as f32).
    exact: Vec<Vec<f32>>,
    /// The rows the INT8 cache holds, dequantised to FP16 as the kernel does.
    pub(super) int8_rows: Vec<Vec<f32>>,
    e4m3_rows: Vec<Vec<f32>>,
}

fn build_caches(sess: &Session, rng: &mut Lcg, shape: &Shape) -> Result<Caches> {
    let rows: Vec<Vec<u16>> = shape
        .seq_len
        .iter()
        .map(|&len| latent_rows(rng, len))
        .collect();
    build_caches_from_rows(sess, shape, &rows)
}

/// Caches over the given FP16 source rows of each sequence (`shape.seq_len[s]` rows each).
pub(super) fn build_caches_from_rows(
    sess: &Session,
    shape: &Shape,
    source: &[Vec<u16>],
) -> Result<Caches> {
    let seqs = shape.seq_len.len();
    let (blocks, max_blocks) = (seqs * shape.max_blocks, shape.max_blocks);
    // Physical block of logical block `b` of sequence `s`: reversed inside the sequence's range.
    let physical = |s: usize, b: usize| (s * max_blocks + (max_blocks - 1 - b)) as i32;
    let table: Vec<i32> = (0..seqs)
        .flat_map(|s| (0..max_blocks).map(move |b| physical(s, b)))
        .collect();
    let slot = |s: usize, pos: usize| {
        physical(s, pos / BLOCK_SIZE) as usize * BLOCK_SIZE + pos % BLOCK_SIZE
    };

    let mut fp16 = vec![0u16; blocks * BLOCK_SIZE * LATENT];
    let (mut src, mut token_to_seq, mut positions) = (Vec::new(), Vec::new(), Vec::new());
    let mut exact = Vec::new();
    for (s, (&len, rows)) in shape.seq_len.iter().zip(source).enumerate() {
        for pos in 0..len {
            fp16[slot(s, pos) * LATENT..][..LATENT]
                .copy_from_slice(&rows[pos * LATENT..][..LATENT]);
            token_to_seq.push(s as i32);
            positions.push(pos as i32);
        }
        exact.push(halves(rows));
        src.extend_from_slice(rows);
    }

    let total_tokens = positions.len() as i32;
    let int8 = sess.alloc_buffer(blocks * BLOCK_SIZE * LATENT)?;
    let scales = sess.alloc_buffer(blocks * BLOCK_SIZE * GROUPS * 4)?;
    let block_table = upload(sess, &table)?;
    let (src_dev, token_to_seq, positions) = (
        upload(sess, &src)?,
        upload(sess, &token_to_seq)?,
        upload(sess, &positions)?,
    );
    attn_paged_latent_write_int8(
        &OnecatPagedLatentInt8WriteDesc {
            src_fp16: DevicePtr::from_buf(&src_dev).as_ptr(),
            kv_cache_i8: DeviceMutPtr::from_buf(&int8).as_mut_ptr(),
            kv_scales_fp32: DeviceMutPtr::from_buf(&scales).as_mut_ptr().cast(),
            block_table: DevicePtr::from_buf(&block_table).as_ptr().cast(),
            token_to_seq: DevicePtr::from_buf(&token_to_seq).as_ptr().cast(),
            positions: DevicePtr::from_buf(&positions).as_ptr().cast(),
            num_tokens: total_tokens,
            max_blocks_per_seq: max_blocks as i32,
            block_size: BLOCK_SIZE as i32,
            ..OnecatPagedLatentInt8WriteDesc::default()
        },
        sess.compute_stream(),
    )?;

    let codes = download::<u8>(sess, &int8, blocks * BLOCK_SIZE * LATENT)?;
    let group_scales = download::<f32>(sess, &scales, blocks * BLOCK_SIZE * GROUPS)?;
    let int8_rows = shape
        .seq_len
        .iter()
        .enumerate()
        .map(|(s, &len)| {
            (0..len)
                .flat_map(|pos| {
                    let row = slot(s, pos);
                    (0..LATENT).map(move |d| (row, d))
                })
                .map(|(row, d)| {
                    let value = f32::from(codes[row * LATENT + d] as i8)
                        * group_scales[row * GROUPS + d / GROUP];
                    f16_to_f32(f32_to_f16(value))
                })
                .collect()
        })
        .collect();
    let e4m3_rows = exact.iter().map(|rows| e4m3_roundtrip(rows)).collect();
    Ok(Caches {
        fp16: upload(sess, &fp16)?,
        int8,
        scales,
        block_table,
        exact,
        int8_rows,
        e4m3_rows,
    })
}

/// Inputs of one attention call; both entries read the same query, top-k lists and block table.
pub(super) struct Batch {
    heads: usize,
    tokens: Vec<Token>,
    q_f32: Vec<f32>,
    q: DeviceBuffer,
    token_to_seq: DeviceBuffer,
    positions: DeviceBuffer,
    topk: DeviceBuffer,
    out: DeviceBuffer,
    workspace: DeviceBuffer,
}

impl Batch {
    fn new(sess: &Session, rng: &mut Lcg, heads: usize, tokens: Vec<Token>) -> Result<Self> {
        let q_host = gauss_f16(rng, tokens.len() * heads * LATENT, 2.0);
        Self::with_query(sess, heads, tokens, &q_host)
    }

    /// A batch over the given FP16 query `[tokens, heads, LATENT]`.
    pub(super) fn with_query(
        sess: &Session,
        heads: usize,
        tokens: Vec<Token>,
        q_host: &[u16],
    ) -> Result<Self> {
        let ids = |f: fn(&Token) -> i32| tokens.iter().map(f).collect::<Vec<_>>();
        let topk: Vec<i32> = tokens.iter().flat_map(|t| t.topk.iter().copied()).collect();
        Ok(Self {
            heads,
            q_f32: halves(q_host),
            q: upload(sess, q_host)?,
            token_to_seq: upload(sess, &ids(|t| t.seq as i32))?,
            positions: upload(sess, &ids(|t| t.pos as i32))?,
            topk: upload(sess, &topk)?,
            out: sess.alloc_buffer(tokens.len() * heads * LATENT * 2)?,
            workspace: sess.alloc_buffer(64 << 20)?,
            tokens,
        })
    }

    fn out_len(&self) -> usize {
        self.tokens.len() * self.heads * LATENT
    }

    fn fp16_desc(&self, shape: &Shape, caches: &Caches) -> OnecatMlaAttnDesc {
        OnecatMlaAttnDesc {
            q_fp16: DevicePtr::from_buf(&self.q).as_ptr(),
            comp_cache_fp16: DevicePtr::from_buf(&caches.fp16).as_ptr(),
            block_table: DevicePtr::from_buf(&caches.block_table).as_ptr().cast(),
            token_to_seq: DevicePtr::from_buf(&self.token_to_seq).as_ptr().cast(),
            positions: DevicePtr::from_buf(&self.positions).as_ptr().cast(),
            topk_indices: DevicePtr::from_buf(&self.topk).as_ptr().cast(),
            out_fp16: DeviceMutPtr::from_buf(&self.out).as_mut_ptr(),
            workspace: DeviceMutPtr::from_buf(&self.workspace).as_mut_ptr(),
            workspace_bytes: self.workspace.len(),
            num_tokens: self.tokens.len() as i32,
            num_q_heads: self.heads as i32,
            head_dim: LATENT as i32,
            max_blocks_per_seq: shape.max_blocks as i32,
            block_size: BLOCK_SIZE as i32,
            ratio: 1,
            window_size: 0,
            topk: shape.topk as i32,
            softmax_scale: SOFTMAX_SCALE,
            ..OnecatMlaAttnDesc::default()
        }
    }

    pub(super) fn int8_desc(&self, shape: &Shape, caches: &Caches) -> OnecatMlaLatentInt8Desc {
        OnecatMlaLatentInt8Desc {
            q_fp16: DevicePtr::from_buf(&self.q).as_ptr(),
            comp_cache_i8: DevicePtr::from_buf(&caches.int8).as_ptr(),
            comp_scales_fp32: DevicePtr::from_buf(&caches.scales).as_ptr().cast(),
            block_table: DevicePtr::from_buf(&caches.block_table).as_ptr().cast(),
            token_to_seq: DevicePtr::from_buf(&self.token_to_seq).as_ptr().cast(),
            positions: DevicePtr::from_buf(&self.positions).as_ptr().cast(),
            topk_indices: DevicePtr::from_buf(&self.topk).as_ptr().cast(),
            out_fp16: DeviceMutPtr::from_buf(&self.out).as_mut_ptr(),
            workspace: DeviceMutPtr::from_buf(&self.workspace).as_mut_ptr(),
            workspace_bytes: self.workspace.len(),
            num_tokens: self.tokens.len() as i32,
            num_q_heads: self.heads as i32,
            head_dim: LATENT as i32,
            max_blocks_per_seq: shape.max_blocks as i32,
            block_size: BLOCK_SIZE as i32,
            topk: shape.topk as i32,
            softmax_scale: SOFTMAX_SCALE,
        }
    }

    pub(super) fn read_out(&self, sess: &Session) -> Result<Vec<f32>> {
        Ok(halves(&download::<u16>(sess, &self.out, self.out_len())?))
    }
}

fn check_case(
    sess: &Session,
    shape: &Shape,
    caches: &Caches,
    batch: &Batch,
    label: &str,
) -> Result<()> {
    attn_mla_latent_fp16(sess, &batch.fp16_desc(shape, caches), sess.compute_stream())?;
    let fp16_out = batch.read_out(sess)?;
    attn_mla_latent_int8(sess, &batch.int8_desc(shape, caches), sess.compute_stream())?;
    let int8_out = batch.read_out(sess)?;

    let cpu = |rows: &[Vec<f32>]| reference(&batch.q_f32, rows, &batch.tokens, batch.heads);
    let (exact, deq, e4m3) = (
        cpu(&caches.exact),
        cpu(&caches.int8_rows),
        cpu(&caches.e4m3_rows),
    );
    let kernel_error = rel_rms(&int8_out, &deq);
    let int8_vs_fp16 = rel_rms(&int8_out, &fp16_out);
    let (int8_error, fp16_error) = (rel_rms(&int8_out, &exact), rel_rms(&fp16_out, &exact));
    let (int8_cpu_error, e4m3_error) = (rel_rms(&deq, &exact), rel_rms(&e4m3, &exact));
    println!(
        "INT8 latent attention {label}, {} heads, {} tokens: kernel vs CPU on read rows {kernel_error:.2e}; \
         INT8 vs FP16 kernel {int8_vs_fp16:.2e}; vs exact: INT8 kernel {int8_error:.2e}, \
         INT8 CPU {int8_cpu_error:.2e}, e4m3 CPU {e4m3_error:.2e}, FP16 kernel {fp16_error:.2e}",
        batch.heads,
        batch.tokens.len()
    );
    assert!(kernel_error < 2e-3, "{label}: kernel error {kernel_error}");
    assert!(
        int8_cpu_error <= e4m3_error && int8_error <= e4m3_error,
        "{label}: INT8 error {int8_error} (CPU {int8_cpu_error}) exceeds e4m3 error {e4m3_error}"
    );
    Ok(())
}

/// Decode with one token and with four tokens (split-K, 16 and 8 splits), and a prefill of 1024
/// tokens, for 64 and 12 heads.
fn check_shape(sess: &Session, shape: &Shape, label: &str) -> Result<()> {
    let mut rng = Lcg(0x2545_f491_4f6c_dd1d);
    let caches = build_caches(sess, &mut rng, shape)?;
    let tail = |rng: &mut Lcg, per_seq: usize, seqs: usize| -> Vec<Token> {
        (0..seqs)
            .flat_map(|seq| {
                let len = shape.seq_len[seq];
                (len.saturating_sub(per_seq)..len).map(move |pos| (seq, pos))
            })
            .map(|(seq, pos)| Token {
                seq,
                pos,
                topk: topk_list(rng, pos, shape.topk),
            })
            .collect()
    };
    for heads in [64, 12] {
        for (name, per_seq, seqs) in [
            ("decode T=1", 1, 1),
            ("decode T=4", 2, 2),
            ("prefill T=1024", 512, 2),
        ] {
            let tokens = tail(&mut rng, per_seq, seqs);
            let batch = Batch::new(sess, &mut rng, heads, tokens)?;
            check_case(sess, shape, &caches, &batch, &format!("{label} {name}"))?;
        }
    }
    Ok(())
}

#[test]
fn int8_latent_attention_matches_the_cpu_reference() -> Result<()> {
    let Some(sess) = test_session()? else {
        return Ok(());
    };
    let shape = Shape {
        seq_len: vec![57, 33],
        max_blocks: 4,
        topk: 24,
    };
    check_shape(&sess, &shape, "short")
}

/// The top-k width the indexer produces (`index_topk` plus the tail of a pool).
#[test]
fn int8_latent_attention_matches_the_cpu_reference_with_a_full_width_top_k() -> Result<()> {
    let Some(sess) = test_session()? else {
        return Ok(());
    };
    let shape = Shape {
        seq_len: vec![2615, 2301],
        max_blocks: 164,
        topk: 2051,
    };
    check_shape(&sess, &shape, "long")
}

/// Mean time of `run` in microseconds over `REPS` calls after `WARMUP` calls, CUDA events.
fn time_us(sess: &Session, mut run: impl FnMut() -> Result<()>) -> Result<f32> {
    const WARMUP: usize = 10;
    const REPS: usize = 100;
    let stream = sess.compute_stream();
    for _ in 0..WARMUP {
        run()?;
    }
    let (start, end) = (Event::new(sess, true)?, Event::new(sess, true)?);
    start.record(stream)?;
    for _ in 0..REPS {
        run()?;
    }
    end.record(stream)?;
    end.sync()?;
    Ok(Event::elapsed_us(&start, &end)? / REPS as f32)
}

/// Measurement only (no assertion): `cargo test ... -- --ignored --nocapture`.
#[test]
#[ignore = "timing measurement, run on request"]
fn int8_latent_attention_timing_against_fp16() -> Result<()> {
    let Some(sess) = test_session()? else {
        return Ok(());
    };
    let shape = Shape {
        seq_len: vec![2615, 2301],
        max_blocks: 164,
        topk: 2051,
    };
    let mut rng = Lcg(0x2545_f491_4f6c_dd1d);
    let caches = build_caches(&sess, &mut rng, &shape)?;
    for (name, per_seq, seqs) in [("decode T=1", 1, 1), ("prefill T=1024", 512, 2)] {
        let tokens: Vec<Token> = (0..seqs)
            .flat_map(|seq| {
                let len = shape.seq_len[seq];
                (len - per_seq..len).map(move |pos| (seq, pos))
            })
            .map(|(seq, pos)| Token {
                seq,
                pos,
                topk: topk_list(&mut rng, pos, shape.topk),
            })
            .collect();
        let batch = Batch::new(&sess, &mut rng, 64, tokens)?;
        let (fp16_desc, int8_desc) = (
            batch.fp16_desc(&shape, &caches),
            batch.int8_desc(&shape, &caches),
        );
        let stream = sess.compute_stream();
        // Alternating pairs, so drift of clocks or foreign load hits both entries alike.
        for pair in 1..=5 {
            let fp16 = time_us(&sess, || attn_mla_latent_fp16(&sess, &fp16_desc, stream))?;
            let int8 = time_us(&sess, || attn_mla_latent_int8(&sess, &int8_desc, stream))?;
            println!(
                "TIMING {name}, 64 heads, top-k 2051, pair {pair}: FP16 {fp16:.1} us, INT8 {int8:.1} us per call"
            );
        }
    }
    Ok(())
}
