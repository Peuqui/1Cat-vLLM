// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Layer layout of DeepSeek-V4.1 shared by the planner and the stage runner: which
// layers compress their KV, which layer owns the compressed cache the next layers read, and which
// compressed caches one pipeline stage holds.

/// Compression ratio of the layer's KV (0: no compressed cache).
#[inline]
pub fn dsv41_compress_ratio(layer: usize) -> i32 {
    if layer < 2 {
        0
    } else if layer < 20 {
        2
    } else if layer < 40 {
        1
    } else {
        0
    }
}

/// Layers that build a compressed KV cache the following layers read.
#[inline]
pub fn dsv41_is_kv_source(layer: usize) -> bool {
    matches!(layer, 2 | 8 | 14 | 20)
}

/// The layer whose compressed KV cache `layer` reads.
#[inline]
pub fn dsv41_kv_source_of(layer: usize) -> Option<usize> {
    if layer < 2 {
        None
    } else if layer < 8 {
        Some(2)
    } else if layer < 14 {
        Some(8)
    } else if layer < 20 {
        Some(14)
    } else if layer < 40 {
        Some(20)
    } else {
        None
    }
}

/// The default layer splits of the 40-layer checkpoint on two to four stages: every stage starts at
/// a cut the stage runner accepts (20 for two stages, 14 and 28 for three). The plan and the packer
/// (`onecat_weights::resolve_pp_partition` without `--layer-split`) both take them from here; other
/// stage and layer counts have none.
pub fn dsv41_default_pp_split(num_layers: usize, pp_size: usize) -> Option<Vec<usize>> {
    match (num_layers, pp_size) {
        (40, 2) => Some(vec![20, 20]),
        (40, 3) => Some(vec![14, 14, 12]),
        (40, 4) => Some(vec![8, 12, 12, 8]),
        _ => None,
    }
}

/// Ratios of the compressed KV caches the stage running layers `first_layer..end_layer` holds, in
/// slot order: the cache its first layer imports from the previous stage (when that layer reads a
/// source it does not own), then one per KV source inside the range.
pub fn dsv41_stage_comp_cache_ratios(first_layer: usize, end_layer: usize) -> Vec<i32> {
    let imported = (first_layer > 0
        && dsv41_compress_ratio(first_layer) > 0
        && !dsv41_is_kv_source(first_layer))
    .then(|| dsv41_kv_source_of(first_layer))
    .flatten()
    .map(dsv41_compress_ratio);
    imported
        .into_iter()
        .chain(
            (first_layer..end_layer)
                .filter(|&layer| dsv41_is_kv_source(layer))
                .map(dsv41_compress_ratio),
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_stage_holds_three_ratio_two_caches_and_one_ratio_one_cache() {
        assert_eq!(dsv41_stage_comp_cache_ratios(0, 40), vec![2, 2, 2, 1]);
    }

    #[test]
    fn an_even_four_stage_split_gives_every_stage_one_comp_row_per_token() {
        let rows_per_token = |first: usize, end: usize| -> f64 {
            dsv41_stage_comp_cache_ratios(first, end)
                .iter()
                .map(|&r| 1.0 / f64::from(r))
                .sum()
        };
        for (first, end) in [(0, 10), (10, 20), (20, 30), (30, 40)] {
            assert_eq!(rows_per_token(first, end), 1.0, "layers {first}..{end}");
        }
    }

    #[test]
    fn a_stage_that_starts_inside_a_source_group_imports_the_source_cache() {
        // Layers 10..13 read the cache of layer 8, which the previous stage owns.
        assert_eq!(dsv41_stage_comp_cache_ratios(10, 14), vec![2]);
        assert_eq!(dsv41_stage_comp_cache_ratios(8, 14), vec![2]);
        assert_eq!(dsv41_stage_comp_cache_ratios(10, 20), vec![2, 2]);
    }
}
