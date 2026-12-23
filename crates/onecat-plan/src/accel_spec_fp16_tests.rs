// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The probe of a drafter pack counts the dense FP16 tensors of the projections
// only draft rows go through: the planner keeps their FP16 off the card where no round reads it.
// A child of `accel_spec_tests.rs`, whose pack writer it uses.

use serde_json::{Value, json};

use super::{TempDir, dflash2_manifest, probe_onecw_pack, write_onecw_manifest};
use crate::spec_drafter::DraftRowProjection;

fn weight(layer: usize, part: &str, dtype: &str, layout: &str, nbytes: u64) -> Value {
    json!({
        "name": format!("dflash2.layers.{layer}.{part}.weight"),
        "dtype": dtype,
        "layout": layout,
        "nbytes": nbytes,
    })
}

/// A projection counts with the layers that store it as raw FP16 and with their bytes padded to the
/// tensor alignment; a quantized form, another layout and the other tensors of a layer do not.
#[test]
fn the_probe_counts_the_dense_fp16_projections_of_the_draft_rows() {
    let dir = TempDir::new("drafter_row_fp16");
    let mut tensors = dflash2_manifest(&[]);
    for layer in 0..2 {
        tensors.extend([
            weight(layer, "self_attn.q_proj", "fp16", "row_major", 1000),
            weight(layer, "self_attn.k_proj", "fp16", "row_major", 512),
            weight(layer, "mlp.gate_up_proj", "fp16", "", 4096),
        ]);
    }
    tensors.extend([
        // V is dense in one layer only, the down projection too.
        weight(0, "self_attn.v_proj", "fp16", "row_major", 512),
        weight(1, "self_attn.v_proj", "fp8_e4m3", "row_major", 256),
        weight(0, "mlp.down_proj", "fp16", "row_major", 2048),
        weight(1, "mlp.down_proj", "fp8_e4m3", "row_major", 1024),
        // Not raw, and not a projection of the draft rows.
        weight(0, "self_attn.o_proj", "fp16", "awq_qpn", 256),
        weight(0, "self_attn.q_norm", "fp16", "row_major", 256),
        json!({ "name": "dflash2.layers.0.mlp.gate_up_proj.weight_scale", "dtype": "fp16",
                "layout": "row_major", "nbytes": 256 }),
    ]);
    write_onecw_manifest(&dir.0.join("rank0.1cw"), &tensors);
    let probe = probe_onecw_pack(&dir.0).unwrap();
    let found = |projection: DraftRowProjection| {
        let found = probe.df_row_fp16[projection as usize];
        (found.layers, found.arena_bytes)
    };
    assert_eq!(found(DraftRowProjection::Q), (2, 2 * 1024));
    assert_eq!(found(DraftRowProjection::GateUp), (2, 2 * 4096));
    assert_eq!(found(DraftRowProjection::Down), (1, 2048));
    for none in [
        DraftRowProjection::O,
        DraftRowProjection::AttnConv,
        DraftRowProjection::MlpConv,
    ] {
        assert_eq!(found(none), (0, 0), "{none:?}");
    }
    assert_eq!(probe.df_kv_fp16_layers, [2, 1]);
}
