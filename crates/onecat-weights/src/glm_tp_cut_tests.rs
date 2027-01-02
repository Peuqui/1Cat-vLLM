// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The byte moves of the per-tensor cuts, on matrices whose every element names its own place.

use super::*;

fn entry(name: &str, shape: &[i64], element: usize) -> PreparedRepEntry {
    let elements: i64 = shape.iter().product();
    PreparedRepEntry {
        name: name.to_string(),
        bytes: (0..elements as usize * element).map(|i| i as u8).collect(),
        dtype: "uint8",
        layout: "row_major",
        shape: shape.to_vec(),
    }
}

fn slices(cut: &CutEntry) -> Vec<Vec<u8>> {
    (0..2).map(|r| cut.bytes.of(r).unwrap().to_vec()).collect()
}

#[test]
fn rows_go_to_the_ranks_in_order() {
    let cut = cut_entry(entry("t", &[4, 3], 1), TpSplit::Rows, 2).unwrap();
    assert_eq!(cut.shape, [2, 3]);
    assert_eq!(
        slices(&cut),
        [(0..6).collect::<Vec<u8>>(), (6..12).collect()]
    );
}

/// The cuts hold for every width of a stage: `[8, 8]` single bytes, element `i` at row `i / 8`
/// and column `i % 8`.
#[test]
fn four_and_eight_ranks_each_get_their_rows_and_columns() {
    for width in [4usize, 8] {
        let per = 8 / width;
        let rows = cut_entry(entry("t", &[8, 8], 1), TpSplit::Rows, width).unwrap();
        assert_eq!(rows.shape, [per as i64, 8]);
        let cols = cut_entry(entry("t", &[8, 8], 1), TpSplit::Cols, width).unwrap();
        assert_eq!(cols.shape, [8, per as i64]);
        for rank in 0..width {
            let own_rows: Vec<u8> = (rank * per * 8..(rank + 1) * per * 8)
                .map(|i| i as u8)
                .collect();
            assert_eq!(
                rows.bytes.of(rank).unwrap(),
                own_rows.as_slice(),
                "rows, width {width}, rank {rank}"
            );
            let own_cols: Vec<u8> = (0..8)
                .flat_map(|row| {
                    (rank * per..(rank + 1) * per).map(move |col| (row * 8 + col) as u8)
                })
                .collect();
            assert_eq!(
                cols.bytes.of(rank).unwrap(),
                own_cols.as_slice(),
                "columns, width {width}, rank {rank}"
            );
        }
    }
    // Sixteen divided rows and two replicated ones on four ranks: the last rank holds rows 12..16
    // and the tail.
    let split = TpSplit::RowsThenReplicated { replicated_rows: 2 };
    let cut = cut_entry(entry("t", &[18, 1], 1), split, 4).unwrap();
    assert_eq!(cut.shape, [6, 1]);
    assert_eq!(cut.bytes.of(3).unwrap(), [12u8, 13, 14, 15, 16, 17]);
}

#[test]
fn columns_go_to_the_ranks_in_order_whatever_the_element_size() {
    // `[2, 4]` elements of 2 bytes: rank 0 holds columns 0 and 1 of each row.
    let cut = cut_entry(entry("t", &[2, 4], 2), TpSplit::Cols, 2).unwrap();
    assert_eq!(cut.shape, [2, 2]);
    assert_eq!(
        slices(&cut),
        [
            vec![0, 1, 2, 3, 8, 9, 10, 11],
            vec![4, 5, 6, 7, 12, 13, 14, 15]
        ]
    );
}

#[test]
fn the_replicated_rows_follow_the_divided_ones_on_every_rank() {
    // Six rows of one byte: four divided between two ranks, then two every rank holds whole.
    let split = TpSplit::RowsThenReplicated { replicated_rows: 2 };
    let cut = cut_entry(entry("t", &[6, 1], 1), split, 2).unwrap();
    assert_eq!(cut.shape, [4, 1]);
    assert_eq!(slices(&cut), [vec![0, 1, 4, 5], vec![2, 3, 4, 5]]);
}

#[test]
fn a_tensor_of_more_dimensions_divides_its_leading_dimension() {
    // `[heads, nope, latent]`: four heads become two per rank.
    let cut = cut_entry(entry("uk", &[4, 2, 3], 1), TpSplit::Rows, 2).unwrap();
    assert_eq!(cut.shape, [2, 2, 3]);
    assert_eq!(
        slices(&cut),
        [(0..12).collect::<Vec<u8>>(), (12..24).collect()]
    );
    // A vector divides its length.
    let vector = cut_entry(entry("v", &[8], 4), TpSplit::Rows, 2).unwrap();
    assert_eq!(vector.shape, [4]);
    assert_eq!(vector.bytes.nbytes(), 16);
}

#[test]
fn a_stage_of_one_card_and_a_replicated_tensor_keep_one_copy() {
    for (split, width) in [(TpSplit::Rows, 1), (TpSplit::Replicated, 2)] {
        let cut = cut_entry(entry("t", &[4, 3], 1), split, width).unwrap();
        assert!(matches!(cut.bytes, RankBytes::Whole(_)));
        assert_eq!(cut.shape, [4, 3]);
    }
}

#[test]
fn an_axis_that_does_not_divide_is_refused_naming_the_tensor() {
    let err = cut_entry(
        entry("layers.3.self_attn.o_proj.weight", &[4, 3], 1),
        TpSplit::Cols,
        2,
    )
    .err()
    .unwrap();
    assert!(
        format!("{err:#}").contains("layers.3.self_attn.o_proj.weight"),
        "{err:#}"
    );
    assert!(cut_entry(entry("t", &[3, 2], 1), TpSplit::Rows, 2).is_err());
}

#[test]
fn a_stacked_tensor_is_cut_part_by_part() {
    // Two parts of four rows: rank 0 holds the first two rows of each, not the first four rows.
    let parts = vec![entry("a", &[4, 1], 1), entry("b", &[4, 1], 1)];
    let parts: Vec<_> = parts
        .into_iter()
        .map(|mut p| {
            if p.name == "b" {
                p.bytes = p.bytes.iter().map(|b| b + 100).collect();
            }
            p
        })
        .collect();
    let cut = cut_stacked(parts, "ab".to_string(), TpSplit::Rows, 2).unwrap();
    assert_eq!(cut.shape, [4, 1]);
    assert_eq!(slices(&cut), [vec![0, 1, 100, 101], vec![2, 3, 102, 103]]);
}

#[test]
fn replicated_rows_at_the_tail_of_a_stack_stay_the_tail_of_the_stacked_tensor() {
    // `b` has a row per head (four), `f_a` and `g_a` two rows each every rank holds whole.
    let mut f_a = entry("f_a", &[2, 1], 1);
    f_a.bytes = vec![50, 51];
    let mut g_a = entry("g_a", &[2, 1], 1);
    g_a.bytes = vec![60, 61];
    let split = TpSplit::RowsThenReplicated { replicated_rows: 4 };
    let cut = cut_stacked(
        vec![entry("b", &[4, 1], 1), f_a, g_a],
        "bfg".to_string(),
        split,
        2,
    )
    .unwrap();
    assert_eq!(cut.shape, [6, 1]);
    assert_eq!(
        slices(&cut),
        [vec![0, 1, 50, 51, 60, 61], vec![2, 3, 50, 51, 60, 61]]
    );
}

#[test]
fn parts_that_do_not_match_are_not_stacked() {
    let narrow = entry("a", &[2, 3], 1);
    let wide = entry("b", &[2, 4], 1);
    assert!(cut_stacked(vec![narrow, wide], "ab".to_string(), TpSplit::Rows, 2).is_err());
}

#[test]
fn a_scale_grid_that_does_not_tile_the_cut_is_refused() {
    // MXFP8 weight [256, 128] with a scale byte per 32 columns.
    check_scale_follows_weight("mx", (256, 128), (256, 4), TpSplit::Cols, 2).unwrap();
    // Block-128: a 256 x 256 weight tiles into 2 x 2 blocks; two ranks hold one block row each.
    check_scale_follows_weight("b", (256, 256), (2, 2), TpSplit::Rows, 2).unwrap();
    // 128 rows are one block row: half of it is no whole block.
    let err =
        check_scale_follows_weight("small", (128, 256), (1, 2), TpSplit::Rows, 2).unwrap_err();
    assert!(format!("{err:#}").contains("small"), "{err:#}");
    // 64 columns per rank are two MXFP8 blocks, 16 are half of one.
    assert!(check_scale_follows_weight("narrow", (8, 32), (8, 1), TpSplit::Cols, 2).is_err());
    // Weight and grid both divide by two, but eight scale rows do not tile twelve weight rows: a
    // rank's six weight rows are not its four scale rows times a whole block.
    let err = check_scale_follows_weight("ragged", (12, 32), (8, 1), TpSplit::Rows, 2).unwrap_err();
    assert!(format!("{err:#}").contains("scale blocks"), "{err:#}");
}

/// A grid without rows or columns has no block size: it is named, not divided by.
#[test]
fn an_empty_scale_grid_is_refused_by_name() {
    for (weight, scales) in [((0, 128), (0, 4)), ((256, 0), (2, 0)), ((256, 128), (0, 4))] {
        let err =
            check_scale_follows_weight("empty", weight, scales, TpSplit::Rows, 2).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "'empty': a {} x {} scale grid holds no scale for the {} x {} weight",
                scales.0, scales.1, weight.0, weight.1
            )
        );
    }
}
