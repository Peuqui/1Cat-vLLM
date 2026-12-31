// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Test code: which tokens of a stage the router sent to other experts in two runs of the same
// tokens, and the comparison of the two runs without the rows such a token changes.

use super::test_support::rel_rms;

/// Where the router picked other experts in the run `routes_r` than in the run `routes_p`:
/// `(MoE layer, token)`. Both are the lists a run recorded for `tokens` tokens, one list of `top_k`
/// expert ids per token for every MoE layer of the stage.
pub(super) fn routing_flips(
    routes_p: &[Vec<i32>],
    routes_r: &[Vec<i32>],
    tokens: usize,
    moe: bool,
) -> Vec<(usize, usize)> {
    assert_eq!(
        !routes_r.is_empty(),
        moe,
        "MoE layers ran as the stage says"
    );
    assert_eq!(routes_p.len(), routes_r.len(), "MoE layers of the runs");
    let sorted = |ids: &[i32]| {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids
    };
    let mut flips = Vec::new();
    for (layer, (p, r)) in routes_p.iter().zip(routes_r).enumerate() {
        let top_k = p.len() / tokens;
        for (token, (p, r)) in p.chunks_exact(top_k).zip(r.chunks_exact(top_k)).enumerate() {
            if sorted(p) != sorted(r) {
                flips.push((layer, token));
            }
        }
    }
    flips
}

/// The lists of two recorded steps joined per MoE layer: the tokens of A, then those of B.
pub(super) fn joined_routes(routes_a: &[Vec<i32>], routes_b: &[Vec<i32>]) -> Vec<Vec<i32>> {
    assert_eq!(routes_a.len(), routes_b.len(), "MoE layers in A and B");
    routes_a
        .iter()
        .zip(routes_b)
        .map(|(a, b)| [a.as_slice(), b.as_slice()].concat())
        .collect()
}

/// The tokens that flipped, when every flip is in the last layer of the stage and that layer has
/// the experts: they write only the row of their own token, so the rows of the other tokens still
/// compare. A flip in an earlier layer reaches the tokens after it through attention, and `None`
/// says the case compares nothing.
pub(super) fn own_row_flip_tokens(
    flips: &[(usize, usize)],
    moe_layers: usize,
    moe_last: bool,
) -> Option<Vec<usize>> {
    let last = moe_layers.checked_sub(1).filter(|_| moe_last)?;
    flips
        .iter()
        .all(|&(layer, _)| layer == last)
        .then(|| flips.iter().map(|&(_, token)| token).collect())
}

/// `rel_rms` over the rows of `row_floats` values each, without the rows `skip` names.
pub(super) fn rel_rms_without_rows(
    got: &[f32],
    want: &[f32],
    row_floats: usize,
    skip: &[usize],
) -> f32 {
    let kept = |rows: &[f32]| -> Vec<f32> {
        rows.chunks_exact(row_floats)
            .enumerate()
            .filter(|(row, _)| !skip.contains(row))
            .flat_map(|(_, values)| values.iter().copied())
            .collect()
    };
    rel_rms(&kept(got), &kept(want))
}
