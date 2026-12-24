// SPDX-License-Identifier: Apache-2.0
// Tests of `create_prefill_partners`: when no partner (session and communicator of half B) is built,
// and that a switch that cannot take effect aborts instead of being ignored. These cases return
// before any device is touched, so they run without a GPU.

use super::{create_prefill_partners, reject_prefill_overlap_on_compiled_backend};

#[test]
fn no_partner_is_built_while_the_switch_is_off() {
    for devices in [&[0, 1][..], &[0][..]] {
        let partners = create_prefill_partners(devices, "Qwen4Moe", true, 0).unwrap();
        assert_eq!(partners.len(), devices.len());
        assert!(partners.iter().all(Option::is_none));
    }
}

#[test]
fn the_switch_on_one_gpu_aborts_the_boot_with_the_reason() {
    let err = create_prefill_partners(&[0], "Qwen4Moe", true, 2048)
        .err()
        .unwrap();
    assert!(err.to_string().contains("tensor parallelism"), "{err}");
}

#[test]
fn the_switch_for_a_family_without_the_overlap_aborts_the_boot_with_the_reason() {
    let err = create_prefill_partners(&[0, 1], "Gemma4", false, 2048)
        .err()
        .unwrap();
    let msg = err.to_string();
    assert!(msg.contains("no effect") && msg.contains("Gemma4"), "{msg}");
}

#[test]
fn a_compiled_graph_backend_rejects_the_switch_and_boots_without_it() {
    assert!(reject_prefill_overlap_on_compiled_backend(0).is_ok());
    let error = reject_prefill_overlap_on_compiled_backend(512).unwrap_err();
    assert!(
        error.to_string().contains("compiled-graph backend"),
        "{error}"
    );
}
