// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the GLM-5.3-Flash sparse indexer (layer 3, real weights) against an independent CPU
// reference.
//
// Set `GLM_CHECKPOINT_DIR` (for `config.json`) and `GLM5_TEST_PACK_DIR` (a directory that holds, or
// receives, the `3,1,41` stage-1 pack); `GLM5_TEST_GPU` picks the device (default 0). The test is
// `#[ignore]`d: it needs the checkpoint.
//
// Two sequences run through four steps over a pooled-key cache of shuffled physical blocks.
// Sequence A grows beyond `index_topk` tokens, so the selection has to drop pools; sequence B stays
// below it, so it keeps every visible pool. Chunk lengths that do not divide the pool exercise the
// tail ring. A token's row must list the tokens of its best pools (up to ties between nearly equal
// scores) followed by the tokens after its last complete pool.
//
// A second test holds the four FP16 projections to their single steps: a row of a verify round has
// the bytes of the same token projected alone (MTP=0 == MTP_K).

use anyhow::Result;
use onecat_ops::DevicePtr;
use onecat_plan::{ModelConfig, glm_indexer_owned, test_env};
use onecat_weights::{LoadOptions, WeightArena};
use rayon::prelude::*;

use super::indexer_kernel_tests::{DIM, History, POOL, hadamard, pooled_reference};
use super::latent_rows::int8_group64_roundtrip;
use super::test_support::{
    Gpu, Lcg, activations, checkpoint, download, ensure_pack, f16_round, f16_to_f32, f16s,
    load_reference_rank, matvec, session, upload,
};
use super::{
    Glm5Exec, Glm5IndexerCache, Glm5IndexerLayer, Glm5IndexerScratch, Glm5IndexerSpec,
    Glm5MlaBatch, Glm5Workspace,
};

const LAYER: usize = 3;
const SPLIT: &str = "3,1,41";
const BLOCK_SIZE: i32 = 64;
const MAX_BLOCKS: i32 = 48;
const RING: i32 = 16;
const MAX_CONTEXT: i32 = 3000;
/// Tokens of each sequence per step.
const STEPS: [[usize; 2]; 4] = [[1499, 300], [1101, 400], [1, 1], [3, 2]];
/// Every n-th token of a step is checked, plus its last token.
const CHECK_STRIDE: usize = 97;

/// The layer's indexer tensors in f32 (the FP16 values the device holds).
struct Reference {
    wq_b: Vec<f32>,
    wk: Vec<f32>,
    weights_proj: Vec<f32>,
    k_norm_weight: Vec<f32>,
    k_norm_bias: Vec<f32>,
    compress_gate: Vec<f32>,
    ape: Vec<f32>,
    spec: Glm5IndexerSpec,
}

impl Reference {
    fn load(gpu: &Gpu, spec: &Glm5IndexerSpec) -> Result<Self> {
        let get = |name: &str| -> Result<Vec<f32>> {
            Ok(f16s(&gpu.whole(&format!(
                "layers.{LAYER}.self_attn.indexer.{name}"
            ))?))
        };
        Ok(Self {
            wq_b: get("wq_b.weight")?,
            wk: get("wk.weight")?,
            weights_proj: get("weights_proj.weight")?,
            k_norm_weight: get("k_norm.weight")?,
            k_norm_bias: get("k_norm.bias")?,
            compress_gate: get("index_kpool_compress_gate")?,
            ape: get("index_kpool_compress_ape")?,
            spec: *spec,
        })
    }

    /// Normed key and gate of one token.
    fn key_and_gate(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let hidden = self.spec.hidden_size as usize;
        let k: Vec<f32> = matvec(&self.wk, x, hidden)
            .into_iter()
            .map(f16_round)
            .collect();
        let mean = k.iter().sum::<f32>() / DIM as f32;
        let var = k.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / DIM as f32;
        let inv = (var + 1e-6).sqrt().recip();
        let normed = k
            .iter()
            .zip(self.k_norm_weight.iter().zip(&self.k_norm_bias))
            .map(|(v, (g, b))| f16_round((v - mean) * inv * g + b))
            .collect();
        let gate = matvec(&self.compress_gate, x, hidden)
            .into_iter()
            .map(f16_round)
            .collect();
        (normed, gate)
    }

    /// Rotated queries `[heads, DIM]` and head weights of one token.
    fn query_and_weights(&self, x: &[f32], q_a: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (heads, hidden) = (self.spec.num_heads as usize, self.spec.hidden_size as usize);
        let q = matvec(&self.wq_b, q_a, self.spec.q_lora_rank as usize);
        let rotated = q
            .chunks(DIM)
            .flat_map(|head| {
                let head: Vec<f64> = head.iter().map(|&v| f64::from(f16_round(v))).collect();
                hadamard(&head)
                    .into_iter()
                    .map(|v| f16_round((v / (DIM as f64).sqrt()) as f32))
            })
            .collect();
        let scale = ((DIM * heads) as f32).powf(-0.5);
        let weights = matvec(&self.weights_proj, x, hidden)
            .into_iter()
            .map(|w| w * scale)
            .collect();
        (rotated, weights)
    }
}

/// Score of every complete pool for one token.
fn pool_scores(q: &[f32], weights: &[f32], pools: &[Vec<f32>]) -> Vec<f32> {
    pools
        .iter()
        .map(|pool| {
            q.chunks(DIM)
                .zip(weights)
                .map(|(head, w)| {
                    w * head
                        .iter()
                        .zip(pool)
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .max(0.0)
                })
                .sum()
        })
        .collect()
}

/// Checks one device row against the scores of the pools visible to the token.
fn check_row(row: &[i32], pos: usize, scores: &[f32], topk_pools: usize, what: &str) {
    let pool = POOL as i32;
    let body = topk_pools * POOL;
    let selected: Vec<usize> = row[..body]
        .chunks(POOL)
        .filter(|group| group[0] >= 0)
        .map(|group| {
            let first = group[0];
            assert_eq!(first % pool, 0, "{what}: group starts mid-pool");
            for (o, &token) in group.iter().enumerate() {
                assert_eq!(token, first + o as i32, "{what}: group {group:?}");
            }
            (first / pool) as usize
        })
        .collect();
    let visible = scores.len();
    assert_eq!(
        selected.len(),
        visible.min(topk_pools),
        "{what}: pool count"
    );
    let mut unique = selected.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), selected.len(), "{what}: repeated pool");
    assert!(
        selected.iter().all(|&p| p < visible),
        "{what}: pool beyond the context"
    );
    if visible > topk_pools {
        let mut sorted = scores.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = sorted[topk_pools - 1];
        let scale = sorted[0].abs().max(1e-6);
        let tolerance = 5e-3 * scale;
        for &p in &selected {
            assert!(scores[p] >= kth - tolerance, "{what}: pool {p} is too weak");
        }
        for (p, &s) in scores.iter().enumerate() {
            if s > kth + tolerance {
                assert!(selected.contains(&p), "{what}: strong pool {p} missing");
            }
        }
    }
    let tail_start = (pos + 1) / POOL * POOL;
    for (o, &token) in row[body..].iter().enumerate() {
        let want = if tail_start + o <= pos {
            (tail_start + o) as i32
        } else {
            -1
        };
        assert_eq!(token, want, "{what}: tail slot {o}");
    }
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 1 pack (3,1,41, made on demand)"]
fn indexer_matches_the_cpu_reference() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 1)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5IndexerSpec::from_model_config(&cfg);
    assert_eq!(
        (
            spec.hidden_size,
            spec.q_lora_rank,
            spec.num_heads,
            spec.head_dim,
            spec.topk,
            spec.pool
        ),
        (4096, 1536, 32, 128, 2048, 4)
    );

    let sess = session()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    let reference_arena = load_reference_rank(&sess, None, &pack_dir, 0, 1)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };
    let layer = Glm5IndexerLayer::resolve(&arena, &spec, LAYER)?;
    let reference = Reference::load(&gpu, &spec)?;
    let (hidden, q_rank) = (spec.hidden_size as usize, spec.q_lora_rank as usize);
    let max_tokens = 1800;
    let scratch = Glm5IndexerScratch::new(
        &sess,
        &spec,
        max_tokens,
        MAX_CONTEXT,
        glm_indexer_owned(2, MAX_CONTEXT as usize, BLOCK_SIZE as usize),
    )?;
    let workspace = Glm5Workspace::new(&sess)?;
    let blocks = 2 * MAX_BLOCKS;
    let cache = Glm5IndexerCache::new(&sess, &spec, BLOCK_SIZE, blocks, 2, RING, stream)?;

    // Shuffled physical blocks: sequence A takes the first half of the table, B the second.
    let mut table: Vec<i32> = (0..blocks).collect();
    Lcg(0x9e37_79b9_7f4a_7c15).shuffle(&mut table);
    let block_table = upload(&sess, &table)?;
    // The ring slots are not the sequence numbers.
    let state_slots = upload(&sess, &[1i32, 0])?;

    let total: [usize; 2] = [0, 1].map(|s| STEPS.iter().map(|step| step[s]).sum());
    let all_x = activations(total[0] + total[1], hidden);
    let all_q_a = activations(total[0] + total[1], q_rank);
    let base = [0, total[0]];
    let mut histories: [History; 2] = [0, 1].map(|_| History {
        key: Vec::new(),
        gate: Vec::new(),
    });
    let mut consumed = [0usize; 2];

    for (step, counts) in STEPS.iter().enumerate() {
        let (mut host_x, mut host_q_a) = (Vec::new(), Vec::new());
        let (mut sequences, mut positions) = (Vec::new(), Vec::new());
        for (seq, &count) in counts.iter().enumerate() {
            for i in 0..count {
                let pos = consumed[seq] + i;
                host_x.extend_from_slice(&all_x[(base[seq] + pos) * hidden..][..hidden]);
                host_q_a.extend_from_slice(&all_q_a[(base[seq] + pos) * q_rank..][..q_rank]);
                sequences.push(seq as i32);
                positions.push(pos as i32);
            }
        }
        let tokens = sequences.len();
        let x_buf = upload(&sess, &host_x)?;
        let q_a_buf = upload(&sess, &host_q_a)?;
        // The uploads must outlive the asynchronous kernels (a temporary would free them under them).
        let d_token_to_seq = upload(&sess, &sequences)?;
        let d_positions = upload(&sess, &positions)?;
        let batch = Glm5MlaBatch {
            block_table: DevicePtr::from_buf(&block_table),
            state_slots: DevicePtr::from_buf(&state_slots),
            token_to_seq: DevicePtr::from_buf(&d_token_to_seq),
            positions: DevicePtr::from_buf(&d_positions),
            num_seqs: 2,
            num_tokens: tokens as i32,
            max_blocks_per_seq: MAX_BLOCKS,
        };
        let exec = Glm5Exec {
            sess: &sess,
            workspace: &workspace,
            stream,
        };
        layer.select(
            &exec,
            &scratch,
            &cache,
            &batch,
            DevicePtr::from_buf(&x_buf),
            DevicePtr::from_buf(&q_a_buf),
            None,
        )?;
        let width = spec.row_width() as usize;
        let rows: Vec<i32> = gpu
            .copy_out(scratch.topk_indices(), tokens * width * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();

        // The reference sees the keys of this step before it selects, like the device.
        let x_f32: Vec<f32> = host_x.iter().map(|&b| f16_to_f32(b)).collect();
        let q_a_f32: Vec<f32> = host_q_a.iter().map(|&b| f16_to_f32(b)).collect();
        let keys: Vec<(Vec<f32>, Vec<f32>)> = (0..tokens)
            .into_par_iter()
            .map(|t| reference.key_and_gate(&x_f32[t * hidden..][..hidden]))
            .collect();
        for (t, (key, gate)) in keys.iter().enumerate() {
            let history = &mut histories[sequences[t] as usize];
            assert_eq!(history.key.len(), positions[t] as usize * DIM);
            history.key.extend_from_slice(key);
            history.gate.extend_from_slice(gate);
        }
        let mut checked = 0;
        for (seq, &count) in counts.iter().enumerate() {
            let first = sequences
                .iter()
                .position(|&s| s as usize == seq)
                .unwrap_or(0);
            for i in (0..count).filter(|i| i % CHECK_STRIDE == 0 || i + 1 == count) {
                let t = first + i;
                let pos = positions[t] as usize;
                let pools: Vec<Vec<f32>> = (0..(pos + 1) / POOL)
                    .map(|p| {
                        // The cache holds the pooled key INT8; the scorer reads it back.
                        int8_group64_roundtrip(
                            &pooled_reference(&histories[seq], &reference.ape, p * POOL + POOL - 1)
                                .into_iter()
                                .map(f16_round)
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect();
                let (q, weights) = reference.query_and_weights(
                    &x_f32[t * hidden..][..hidden],
                    &q_a_f32[t * q_rank..][..q_rank],
                );
                let scores = pool_scores(&q, &weights, &pools);
                check_row(
                    &rows[t * width..][..width],
                    pos,
                    &scores,
                    spec.topk_pools() as usize,
                    &format!("step {step}, sequence {seq}, position {pos}"),
                );
                checked += 1;
            }
        }
        println!("indexer step {step} ({tokens} tokens): {checked} rows match the reference");
        for (seq, &count) in counts.iter().enumerate() {
            consumed[seq] += count;
        }
    }
    Ok(())
}

/// The passes of `pick_topk` cover every row once, the last one with the rest; a score buffer
/// without a row is refused (the loop over it would not end). No card needed.
#[test]
fn score_passes_cover_the_rows_and_need_a_score_row() {
    use super::indexer::score_passes;
    assert_eq!(score_passes(5, 12).unwrap(), vec![(0, 5), (5, 5), (10, 2)]);
    assert_eq!(score_passes(4096, 300).unwrap(), vec![(0, 300)]);
    assert_eq!(score_passes(1, 2).unwrap(), vec![(0, 1), (1, 1)]);
    assert!(score_passes(3, 0).unwrap().is_empty());
    for rows in [0, -1] {
        let err = score_passes(rows, 12).unwrap_err().to_string();
        assert!(err.contains("score rows"), "{err}");
    }
}

/// A score row holds the context's pools padded to a multiple of 8, the stride the multi-CTA
/// top-k reads. No card needed.
#[test]
fn the_score_rows_start_16_byte_aligned() {
    let spec = super::Glm5IndexerSpec {
        hidden_size: 4096,
        q_lora_rank: 1536,
        num_heads: 32,
        head_dim: 128,
        topk: 2048,
        pool: 4,
    };
    // 959 504 tokens are 239 876 pools of four.
    assert_eq!(spec.pools_for(959_504), 239_880);
    assert_eq!(spec.pools_for(1024), 256);
    assert_eq!(spec.pools_for(4), 8);
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 1 pack (3,1,41, made on demand)"]
fn each_projection_gives_a_row_the_bytes_of_its_single_step() -> Result<()> {
    const ROWS: usize = 8;
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 1)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5IndexerSpec::from_model_config(&cfg);
    let sess = session()?;
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    let layer = Glm5IndexerLayer::resolve(&arena, &spec, LAYER)?;
    let scratch = Glm5IndexerScratch::new(
        &sess,
        &spec,
        ROWS as i32,
        MAX_CONTEXT,
        glm_indexer_owned(1, MAX_CONTEXT as usize, BLOCK_SIZE as usize),
    )?;
    let workspace = Glm5Workspace::new(&sess)?;
    let exec = Glm5Exec {
        sess: &sess,
        workspace: &workspace,
        stream: sess.compute_stream(),
    };
    let (hidden, q_rank) = (spec.hidden_size as usize, spec.q_lora_rank as usize);
    let (heads, dim) = (spec.num_heads as usize, spec.head_dim as usize);
    let x = upload(&sess, &activations(ROWS, hidden))?;
    let q_a = upload(&sess, &activations(ROWS, q_rank))?;
    // The query, the key before its norm, the gate and the FP32 head weights of `rows` tokens from
    // token `first` on, as bytes, one token after the other in each.
    let project = |first: usize, rows: usize| -> Result<[Vec<u8>; 4]> {
        layer.project(
            &exec,
            &scratch,
            DevicePtr::from_buf_offset(&x, first * hidden * 2),
            DevicePtr::from_buf_offset(&q_a, first * q_rank * 2),
            rows as i32,
        )?;
        Ok([
            download(&sess, scratch.q.ptr(), rows * heads * dim * 2)?,
            download(&sess, scratch.k.ptr(), rows * dim * 2)?,
            download(&sess, scratch.gate.ptr(), rows * dim * 2)?,
            download(&sess, scratch.weights.ptr(), rows * heads * 4)?,
        ])
    };
    let singles = (0..ROWS)
        .map(|row| project(row, 1))
        .collect::<Result<Vec<_>>>()?;
    let mut differences = Vec::new();
    for rows in 2..=ROWS {
        let all = project(0, rows)?;
        for (part, name) in ["query", "key", "gate", "weights"].into_iter().enumerate() {
            let width = all[part].len() / rows;
            for (row, bytes) in all[part].chunks(width).enumerate() {
                if bytes != singles[row][part] {
                    differences.push(format!("{rows} rows, row {row}: {name}"));
                }
            }
        }
    }
    assert!(
        differences.is_empty(),
        "{} differences from the single steps:\n{}",
        differences.len(),
        differences.join("\n")
    );
    Ok(())
}
