// SPDX-License-Identifier: Apache-2.0
// The size rule the stage handover relies on: every lane of a stage holds the same number of tokens.

use onecat_models::HandoverLane;

use super::stage_transport::ensure_equal_lane_tokens;

fn lane(bytes_per_token: usize, tokens: usize) -> HandoverLane<()> {
    HandoverLane {
        bytes_per_token,
        buffer: (),
        capacity: bytes_per_token * tokens,
    }
}

#[test]
fn lanes_of_equal_token_capacity_pass_whatever_their_width() {
    ensure_equal_lane_tokens("egress", &[lane(64, 4096), lane(8, 4096), lane(2, 4096)]).unwrap();
    ensure_equal_lane_tokens("egress", &[lane(64, 4096)]).unwrap();
    ensure_equal_lane_tokens::<()>("egress", &[]).unwrap();
}

#[test]
fn a_lane_that_holds_fewer_tokens_is_rejected_whichever_position_it_has() {
    for lanes in [
        [lane(64, 4096), lane(8, 100)],
        [lane(64, 100), lane(8, 4096)],
    ] {
        let err = ensure_equal_lane_tokens("ingress", &lanes).unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("ingress") && text.contains("different token counts"),
            "{text}"
        );
    }
}

#[test]
fn a_lane_without_bytes_per_token_is_rejected() {
    let err = ensure_equal_lane_tokens("egress", &[lane(64, 10), lane(0, 10)]).unwrap_err();
    assert!(err.to_string().contains("no bytes per token"), "{err}");
}
