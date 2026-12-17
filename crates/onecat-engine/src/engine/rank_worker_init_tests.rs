// SPDX-License-Identifier: Apache-2.0
// Tests of `rank_worker_init`.

use super::{resolve_spec_capture_widths, should_clear_gdn_buf_on_evict};

#[test]
fn gdn_host_buf_cleared_only_when_l2_slot_reassigned_to_different_hash() {
    assert!(!should_clear_gdn_buf_on_evict(None, 0xAAAA));
    assert!(!should_clear_gdn_buf_on_evict(Some(0xAAAA), 0xAAAA));
    assert!(should_clear_gdn_buf_on_evict(Some(0xAAAA), 0xBBBB));
}

#[test]
fn resolve_spec_capture_widths_respects_track_a_and_sanitizes_track_b() {
    assert!(resolve_spec_capture_widths(0, true, vec![7, 3, 1]).is_empty());
    assert_eq!(
        resolve_spec_capture_widths(7, false, vec![7, 3, 1]),
        vec![7]
    );
    assert_eq!(
        resolve_spec_capture_widths(7, true, vec![1, 7, 3, 3, 0, 9]),
        vec![7, 3, 1]
    );
    assert_eq!(resolve_spec_capture_widths(4, true, vec![]), vec![4]);
}
