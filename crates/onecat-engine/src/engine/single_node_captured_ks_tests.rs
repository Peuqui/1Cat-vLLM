// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit test of the cross-rank intersection of captured speculative widths.

use super::super::types::intersect_captured_spec_ks;
use super::tests::mock_wake_report;

#[test]
fn intersect_captured_spec_ks_intersects_across_ranks_and_sorts() {
    let mut r0 = mock_wake_report(0);
    let mut r1 = mock_wake_report(1);
    r0.mtp_steps = 7;
    r1.mtp_steps = 7;
    r0.captured_spec_ks = vec![(4, vec![1, 7, 3]), (1, vec![7, 3, 1]), (8, vec![7, 3])];
    r1.captured_spec_ks = vec![(1, vec![3, 7]), (4, vec![7, 3, 1])];
    assert_eq!(
        intersect_captured_spec_ks(&[r0, r1], 7),
        vec![(1, vec![7, 3]), (4, vec![7, 3, 1])]
    );
}
