// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the stage-capacity layer split: optimality against brute force and the
// even split when no stage is better off.

use super::*;

/// Deterministic pseudo-random numbers (LCG), so failures reproduce.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }
}

/// Stage model of the search tests: weights and KV bytes per layer, a fixed cost on the first
/// (embedding) and last (head) stage, and the free bytes of each stage's card.
struct ToyPipeline {
    weight: Vec<u64>,
    kv_per_block: Vec<u64>,
    first_fixed: u64,
    last_fixed: u64,
    card: Vec<u64>,
}

impl ToyPipeline {
    fn blocks(&self, first: usize, count: usize, stage: usize) -> usize {
        let range = first..first + count;
        let mut fixed = 0;
        if stage == 0 {
            fixed += self.first_fixed;
        }
        if stage + 1 == self.card.len() {
            fixed += self.last_fixed;
        }
        let used: u64 = self.weight[range.clone()].iter().sum::<u64>() + fixed;
        let kv: u64 = self.kv_per_block[range].iter().sum();
        self.card[stage]
            .saturating_sub(used)
            .checked_div(kv)
            .unwrap_or(u64::MAX) as usize
    }

    fn min_blocks(&self, counts: &[usize]) -> usize {
        let mut first = 0;
        counts
            .iter()
            .enumerate()
            .map(|(stage, &n)| {
                let blocks = self.blocks(first, n, stage);
                first += n;
                blocks
            })
            .min()
            .unwrap_or(0)
    }
}

fn all_splits(layers: usize, stages: usize) -> Vec<Vec<usize>> {
    if stages == 1 {
        return vec![vec![layers]];
    }
    (1..=layers - (stages - 1))
        .flat_map(|head| {
            all_splits(layers - head, stages - 1)
                .into_iter()
                .map(move |mut tail| {
                    tail.insert(0, head);
                    tail
                })
        })
        .collect()
}

#[test]
fn layer_split_matches_the_brute_force_optimum_on_random_pipelines() {
    let mut rng = Lcg(7);
    for case in 0..300 {
        let stages = 2 + rng.next(4) as usize;
        let layers = stages + rng.next(9) as usize;
        let pipeline = ToyPipeline {
            weight: (0..layers).map(|_| 50 + rng.next(400)).collect(),
            kv_per_block: (0..layers).map(|_| rng.next(5)).collect(),
            first_fixed: rng.next(300),
            last_fixed: rng.next(300),
            card: (0..stages).map(|_| 600 + rng.next(2500)).collect(),
        };
        let found = optimal_layer_split(layers, stages, &|f, n, s| pipeline.blocks(f, n, s))
            .expect("enough layers for every stage");
        assert_eq!(found.iter().sum::<usize>(), layers, "case {case}");
        assert!(found.iter().all(|&n| n > 0), "case {case}: {found:?}");
        let best = all_splits(layers, stages)
            .iter()
            .map(|counts| pipeline.min_blocks(counts))
            .max()
            .unwrap();
        assert_eq!(pipeline.min_blocks(&found), best, "case {case}: {found:?}");
    }
}

#[test]
fn layer_split_needs_a_layer_per_stage() {
    assert!(optimal_layer_split(3, 4, &|_, _, _| 1).is_none());
    assert!(optimal_layer_split(4, 0, &|_, _, _| 1).is_none());
}

#[test]
fn equal_stages_get_an_even_split_when_blocks_do_not_depend_on_the_layer() {
    // Every split reaches the same count, so balancing must land on the even one.
    let split = optimal_layer_split(40, 4, &|_, _, _| 100).unwrap();
    assert_eq!(split, vec![10, 10, 10, 10]);
    let split = optimal_layer_split(45, 5, &|_, _, _| 100).unwrap();
    assert_eq!(split, vec![9, 9, 9, 9, 9]);
}
