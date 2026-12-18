// SPDX-License-Identifier: Apache-2.0
// GPU tests of the indexer helper kernels of GLM-5.3-Flash against independent CPU references:
// the Hadamard-128 rotation, the pooled-key compression with its tail ring, and the expansion of
// top-k pool ids to token positions.
//
// Runs only when `GLM5_TEST_GPU` names a device.

use anyhow::Result;
use onecat_ops::mla::{glm_kpool_expand_topk, glm_kpool_update_fp16, hadamard128_fp16};
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGlmKpoolDesc, OnecatGlmKpoolExpandDesc, OnecatHadamard128Desc,
    Session,
};

use super::test_support::{Lcg, download, halves, random_f16, rel_rms, upload};

pub(super) const DIM: usize = 128;
pub(super) const POOL: usize = 4;
const RING: usize = 16;

fn test_session() -> Result<Option<Session>> {
    let Some(device) = std::env::var("GLM5_TEST_GPU")
        .ok()
        .map(|v| v.parse::<i32>().expect("GLM5_TEST_GPU"))
    else {
        return Ok(None);
    };
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    Ok(Some(sess))
}

/// Unnormalized Sylvester Hadamard transform in f64: `H[i][j] = (-1)^popcount(i & j)`.
pub(super) fn hadamard(x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            x.iter()
                .enumerate()
                .map(|(j, v)| {
                    if (i & j).count_ones() % 2 == 0 {
                        *v
                    } else {
                        -*v
                    }
                })
                .sum()
        })
        .collect()
}

#[test]
fn hadamard_matches_the_cpu_reference() -> Result<()> {
    let Some(sess) = test_session()? else {
        return Ok(());
    };
    let mut rng = Lcg(0x1234_5678_9abc_def1);
    let rows = 37;
    let scale = (DIM as f32).powf(-0.5);
    let input = random_f16(&mut rng, rows * DIM);
    let (x, out) = (upload(&sess, &input)?, sess.alloc_buffer(rows * DIM * 2)?);
    let desc = OnecatHadamard128Desc {
        input_fp16: DevicePtr::from_buf(&x).as_ptr(),
        output_fp16: DeviceMutPtr::from_buf(&out).as_mut_ptr(),
        num_rows: rows as i32,
        scale,
    };
    hadamard128_fp16(&desc, sess.compute_stream())?;
    let got = halves(&download::<u16>(&sess, &out, rows * DIM)?);
    let input = halves(&input);
    let want: Vec<f32> = input
        .chunks(DIM)
        .flat_map(|row| {
            let row: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            hadamard(&row)
                .into_iter()
                .map(|v| (v * f64::from(scale)) as f32)
        })
        .collect();
    let err = rel_rms(&got, &want);
    println!("Hadamard-128: relative RMS error {err:.2e}");
    assert!(err < 1e-3, "relative RMS error {err}");
    Ok(())
}

/// One sequence of the batch: `len` tokens that start at position `start`.
struct Run {
    seq: usize,
    start: usize,
    len: usize,
}

/// Full per-token history of a sequence (what the ring and the batch together must reproduce).
pub(super) struct History {
    pub(super) key: Vec<f32>,
    pub(super) gate: Vec<f32>,
}

/// Pooled key of the pool that ends at `pos`, from the complete history.
pub(super) fn pooled_reference(history: &History, ape: &[f32], pos: usize) -> Vec<f32> {
    let mut pooled = vec![0f64; DIM];
    for d in 0..DIM {
        let scores: Vec<f64> = (0..POOL)
            .map(|slot| {
                let q = pos + 1 - POOL + slot;
                f64::from(history.gate[q * DIM + d] + ape[slot * DIM + d])
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let norm: f64 = weights.iter().sum();
        pooled[d] = (0..POOL)
            .map(|slot| {
                let q = pos + 1 - POOL + slot;
                weights[slot] / norm * f64::from(history.key[q * DIM + d])
            })
            .sum();
    }
    hadamard(&pooled)
        .into_iter()
        .map(|v| (v / (DIM as f64).sqrt()) as f32)
        .collect()
}

#[test]
fn pooled_keys_match_the_cpu_reference_across_chunks() -> Result<()> {
    let Some(sess) = test_session()? else {
        return Ok(());
    };
    let mut rng = Lcg(0x0bad_cafe_f00d_1234);
    let total = [61usize, 40];
    let key_bits: Vec<Vec<u16>> = total
        .iter()
        .map(|&n| random_f16(&mut rng, n * DIM))
        .collect();
    let gate_bits: Vec<Vec<u16>> = total
        .iter()
        .map(|&n| random_f16(&mut rng, n * DIM))
        .collect();
    let histories: Vec<History> = key_bits
        .iter()
        .zip(&gate_bits)
        .map(|(k, g)| History {
            key: halves(k),
            gate: halves(g),
        })
        .collect();
    let ape_bits = random_f16(&mut rng, POOL * DIM);
    let ape = halves(&ape_bits);
    let ape_buf = upload(&sess, &ape_bits)?;

    // Ring slots are not the sequence numbers, so the slot lookup is exercised.
    let state_slots = upload(&sess, &[1i32, 0])?;
    let ring_k = sess.alloc_buffer(2 * RING * DIM * 2)?;
    let ring_gate = sess.alloc_buffer(2 * RING * DIM * 2)?;

    // Chunks that start inside a pool, a long chunk beyond the ring, a decode token and a chunk
    // of one sequence next to a decode token of the other.
    let steps: [&[Run]; 6] = [
        &[
            Run {
                seq: 0,
                start: 0,
                len: 10,
            },
            Run {
                seq: 1,
                start: 0,
                len: 6,
            },
        ],
        &[
            Run {
                seq: 0,
                start: 10,
                len: 6,
            },
            Run {
                seq: 1,
                start: 6,
                len: 1,
            },
        ],
        &[Run {
            seq: 0,
            start: 16,
            len: 40,
        }],
        &[
            Run {
                seq: 0,
                start: 56,
                len: 3,
            },
            Run {
                seq: 1,
                start: 7,
                len: 30,
            },
        ],
        &[
            Run {
                seq: 0,
                start: 59,
                len: 1,
            },
            Run {
                seq: 1,
                start: 37,
                len: 1,
            },
        ],
        &[
            Run {
                seq: 0,
                start: 60,
                len: 1,
            },
            Run {
                seq: 1,
                start: 38,
                len: 2,
            },
        ],
    ];
    let mut compared = 0;
    for (step, runs) in steps.iter().enumerate() {
        let mut key_rows = Vec::new();
        let mut gate_rows = Vec::new();
        let (mut positions, mut token_to_seq) = (Vec::new(), Vec::new());
        for run in *runs {
            for pos in run.start..run.start + run.len {
                key_rows.extend_from_slice(&key_bits[run.seq][pos * DIM..][..DIM]);
                gate_rows.extend_from_slice(&gate_bits[run.seq][pos * DIM..][..DIM]);
                positions.push(pos as i32);
                token_to_seq.push(run.seq as i32);
            }
        }
        let tokens = positions.len();
        let pooled = sess.alloc_buffer(tokens * DIM * 2)?;
        // The uploads must outlive the asynchronous kernel (a temporary would free them under it).
        let d_keys = upload(&sess, &key_rows)?;
        let d_gates = upload(&sess, &gate_rows)?;
        let d_positions = upload(&sess, &positions)?;
        let d_token_to_seq = upload(&sess, &token_to_seq)?;
        let desc = OnecatGlmKpoolDesc {
            k_fp16: DevicePtr::from_buf(&d_keys).as_ptr(),
            gate_fp16: DevicePtr::from_buf(&d_gates).as_ptr(),
            ape_fp16: DevicePtr::from_buf(&ape_buf).as_ptr(),
            positions: DevicePtr::from_buf(&d_positions).as_ptr().cast(),
            token_to_seq: DevicePtr::from_buf(&d_token_to_seq).as_ptr().cast(),
            state_slots: DevicePtr::from_buf(&state_slots).as_ptr().cast(),
            ring_k_fp16: DeviceMutPtr::from_buf(&ring_k).as_mut_ptr(),
            ring_gate_fp16: DeviceMutPtr::from_buf(&ring_gate).as_mut_ptr(),
            pooled_fp16: DeviceMutPtr::from_buf(&pooled).as_mut_ptr(),
            num_tokens: tokens as i32,
            pool_size: POOL as i32,
            ring_size: RING as i32,
        };
        glm_kpool_update_fp16(&desc, sess.compute_stream())?;
        let got = halves(&download::<u16>(&sess, &pooled, tokens * DIM)?);
        for (t, (&pos, &seq)) in positions.iter().zip(&token_to_seq).enumerate() {
            if !(pos as usize + 1).is_multiple_of(POOL) {
                continue;
            }
            let want = pooled_reference(&histories[seq as usize], &ape, pos as usize);
            let err = rel_rms(&got[t * DIM..][..DIM], &want);
            assert!(
                err < 1e-3,
                "step {step}, sequence {seq}, position {pos}: relative RMS error {err}"
            );
            compared += 1;
        }
    }
    println!("pooled keys: {compared} pools match the reference");
    // Sequence 0 closes pools at 3, 7, .. 59 (15), sequence 1 at 3, 7, .. 39 (10).
    assert_eq!(compared, 25);
    Ok(())
}

#[test]
fn expansion_lists_pool_tokens_and_the_tail() -> Result<()> {
    let Some(sess) = test_session()? else {
        return Ok(());
    };
    let topk_pools = 5;
    let width = (topk_pools + 1) * POOL - 1;
    // Position 14: pools 0..=2 are complete, tokens 12..=14 are the tail. Position 15: pool 3
    // closes, the tail is empty. Position 2: no pool yet. A negative position is an idle row.
    let positions = [14i32, 15, 2, -1];
    let pool_topk: Vec<i32> = vec![
        2, 0, -1, 1, -1, //
        3, 1, 0, -1, -1, //
        -1, -1, -1, -1, -1, //
        0, 1, 2, 3, 4,
    ];
    let out = sess.alloc_buffer(positions.len() * width * 4)?;
    // The uploads must outlive the asynchronous kernel (a temporary would free them under it).
    let (d_pool_topk, d_positions) = (upload(&sess, &pool_topk)?, upload(&sess, &positions)?);
    let desc = OnecatGlmKpoolExpandDesc {
        pool_topk: DevicePtr::from_buf(&d_pool_topk).as_ptr().cast(),
        positions: DevicePtr::from_buf(&d_positions).as_ptr().cast(),
        out_topk: DeviceMutPtr::from_buf(&out).as_mut_ptr().cast(),
        num_rows: positions.len() as i32,
        topk_pools: topk_pools as i32,
        pool_size: POOL as i32,
    };
    glm_kpool_expand_topk(&desc, sess.compute_stream())?;
    let got = download::<i32>(&sess, &out, positions.len() * width)?;
    for (row, &pos) in positions.iter().enumerate() {
        let mut want = Vec::new();
        for &pool in &pool_topk[row * topk_pools..][..topk_pools] {
            for o in 0..POOL as i32 {
                want.push(if pos >= 0 && pool >= 0 {
                    pool * POOL as i32 + o
                } else {
                    -1
                });
            }
        }
        let tail_start = if pos >= 0 {
            (pos + 1) / POOL as i32 * POOL as i32
        } else {
            0
        };
        for t in 0..POOL as i32 - 1 {
            want.push(if pos >= 0 && tail_start + t <= pos {
                tail_start + t
            } else {
                -1
            });
        }
        assert_eq!(&got[row * width..][..width], &want[..], "row {row}");
    }
    Ok(())
}
