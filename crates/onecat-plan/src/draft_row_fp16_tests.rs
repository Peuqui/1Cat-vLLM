// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The FP16 of a drafter projection that no round reads stays off the card: the
// rule (`qpn8_serves`), the projections it names for a round and their bytes.
//
// The expected numbers are worked out here from the GLM drafter's geometry, not read back from the
// formulas under test.

use std::path::PathBuf;

use crate::accel::{DenseFp16Tensors, OnecwPackProbe};
use crate::glm_drafter_budget_tests::{
    EMBEDDING_BYTES, MAX_CONTEXT, PACK_BYTES, drafter_cut_for, last_stage, stage_budget_for,
};
use crate::spec_drafter::{
    DraftRowProjection, DrafterPlan, DrafterRankDims, qpn8_copy_bytes, qpn8_serves,
};

use DraftRowProjection::{AttnConv, Down, GateUp, MlpConv, O, Q};

const MIB: u64 = 1024 * 1024;

/// The GLM drafter as its packer writes it, every projection dense FP16, cut for the `width` cards
/// of a last stage. Per projection the bytes of the five layers: outputs x inputs FP16 values.
pub(crate) fn dense_drafter(width: usize) -> DrafterPlan {
    let plan = drafter_cut_for(width);
    let (q, ffn) = (plan.rank.q_dim as u64, plan.rank.intermediate as u64);
    let layers = |outputs: u64, inputs: u64| 5 * outputs * inputs * 2;
    DrafterPlan {
        // In the order of `DraftRowProjection::ALL`. A convolution projection has 2 sides x 2 taps
        // x 256 groups of outputs; the FFN's first projection has gate and up.
        draft_row_fp16_bytes: [
            layers(1024, 4096),
            layers(q, 4096),
            layers(4096, q),
            layers(1024, 4096),
            layers(2 * ffn, 4096),
            layers(4096, ffn),
        ],
        ..plan
    }
}

/// The INT8 GEMM serves up to 40 rows of any projection and up to 128 rows of one with a side of
/// at least 4096.
#[test]
fn the_int8_gemm_serves_forty_rows_and_wide_projections_up_to_128() {
    assert!(qpn8_serves(1, 32));
    assert!(qpn8_serves(40, 32));
    assert!(!qpn8_serves(41, 32));
    assert!(!qpn8_serves(41, 4095));
    assert!(qpn8_serves(41, 4096));
    assert!(qpn8_serves(128, 4096));
    assert!(!qpn8_serves(129, 4096));
    assert!(!qpn8_serves(129, 1 << 20));
}

/// A projection has an INT8 copy when its inputs are whole groups of 128 and its outputs a multiple
/// of 32: one code per weight, and an FP16 scale per output and group.
#[test]
fn only_whole_scale_groups_and_output_multiples_have_an_int8_copy() {
    let copy = qpn8_copy_bytes(1024, 4096).unwrap();
    assert_eq!((copy.codes, copy.scales), (1024 * 4096, 32 * 1024 * 2));
    assert!(qpn8_copy_bytes(1024, 4096 + 64).is_none());
    assert!(qpn8_copy_bytes(1024 + 16, 4096).is_none());
    assert!(qpn8_copy_bytes(0, 4096).is_none());
    assert!(qpn8_copy_bytes(1024, 0).is_none());
}

/// The array of a plan is indexed by the projection, in the order of `ALL`.
#[test]
fn the_projections_index_their_bytes_in_the_order_of_all() {
    for (index, projection) in DraftRowProjection::ALL.into_iter().enumerate() {
        assert_eq!(projection as usize, index);
    }
    assert_eq!(DraftRowProjection::ALL.len(), DraftRowProjection::COUNT);
}

/// A round of one sequence has 8 rows: the INT8 copy serves all six projections, and their FP16
/// leaves the card. On one card that is 1840 MiB of the pack (Q and O 160 MiB each, the two
/// convolution projections 40 MiB each, the FFN 960 and 480 MiB); on a card of two 960 MiB (Q, O
/// and the FFN halve, the convolution projections are not cut).
#[test]
fn a_round_of_one_sequence_reads_no_fp16_of_the_draft_rows() {
    let one = dense_drafter(1);
    assert_eq!(one.int8_only(1), DraftRowProjection::ALL);
    assert_eq!(
        one.draft_row_fp16_bytes,
        [40, 160, 160, 40, 960, 480].map(|mib| mib * MIB)
    );
    assert_eq!(one.vram_arena_bytes(false, 1), PACK_BYTES - 1840 * MIB);
    assert_eq!(
        one.vram_arena_bytes(true, 1),
        PACK_BYTES - EMBEDDING_BYTES - 1840 * MIB
    );
    let two = dense_drafter(2);
    assert_eq!(two.int8_only(1), DraftRowProjection::ALL);
    assert_eq!(two.vram_arena_bytes(false, 1), PACK_BYTES - 960 * MIB);
}

/// Rounds of more sequences have more rows. Up to 40 rows (5 sequences) nothing changes. From 41
/// to 128 rows the INT8 copy serves a projection with a side of at least 4096, outputs or inputs:
/// every projection of this drafter reads or writes its hidden size of 4096, also those with fewer
/// outputs (the convolution projections 1024, Q with K and V 3072 on a card of two). Beyond 128
/// rows every FP16 is read and stays on the card.
#[test]
fn wider_rounds_keep_the_fp16_the_int8_copy_does_not_serve() {
    let (one, two) = (dense_drafter(1), dense_drafter(2));
    assert_eq!(one.int8_only(5), DraftRowProjection::ALL);
    for max_batch in [6, 16] {
        assert_eq!(one.int8_only(max_batch), DraftRowProjection::ALL);
        assert_eq!(two.int8_only(max_batch), DraftRowProjection::ALL);
    }
    assert_eq!(one.vram_arena_bytes(false, 6), PACK_BYTES - 1840 * MIB);
    assert_eq!(two.vram_arena_bytes(false, 6), PACK_BYTES - 960 * MIB);
    assert!(one.int8_only(17).is_empty());
    assert_eq!(one.vram_arena_bytes(false, 17), PACK_BYTES);
}

/// The copy the GEMM of Q reads holds K and V as well, so its outputs are those of all three: a
/// drafter with a hidden size of 2048, 16 query and 8 KV heads has 2048 + 2 x 1024 = 4096 of them
/// on one card, and a round of 41 to 128 rows reads no FP16 of Q. O (2048 x 2048) and the
/// convolution projections (512 x 2048) have no side of 4096; Down has one in its inputs only.
#[test]
fn the_copy_of_q_counts_the_outputs_of_k_and_v() {
    let narrow = DrafterPlan {
        hidden_size: 2048,
        num_heads: 16,
        rank: DrafterRankDims::new(16, 8, 12288, 128, 1).unwrap(),
        ..dense_drafter(1)
    };
    assert_eq!((narrow.rank.q_dim, narrow.rank.kv_dim), (2048, 1024));
    assert_eq!(narrow.int8_only(6), [Q, GateUp, Down]);
}

/// A projection the pack stores in another form has no FP16 to keep off the card, and neither has
/// one whose shape has no INT8 copy (a convolution of one tap and one group has 2 outputs).
#[test]
fn a_projection_without_dense_fp16_or_without_an_int8_copy_stays_on_the_card() {
    let mut other_form = dense_drafter(1);
    other_form.draft_row_fp16_bytes[GateUp as usize] = 0;
    assert_eq!(other_form.int8_only(1), [AttnConv, Q, O, MlpConv, Down]);
    assert_eq!(
        other_form.vram_arena_bytes(false, 1),
        PACK_BYTES - (1840 - 960) * MIB
    );

    let no_copy = DrafterPlan {
        conv_taps: 1,
        conv_group_size: 4096,
        ..dense_drafter(1)
    };
    assert_eq!(no_copy.int8_only(1), [Q, O, GateUp, Down]);
}

/// The engine projects the context K/V of all layers in one piece for heads of 64 and of 128, not
/// for others: 8 rows of 5 layers' K and V in FP16, besides the piece's INT8 copy.
#[test]
fn the_one_piece_context_kv_is_counted_for_heads_of_64_and_128() {
    let engine = |head_dim: usize| {
        let plan = DrafterPlan {
            head_dim,
            rank: DrafterRankDims::new(32, 8, 12288, head_dim, 1).unwrap(),
            ..dense_drafter(1)
        };
        plan.engine_bytes(1, 512, MAX_CONTEXT)
    };
    let kv_piece = |head_dim: u64| 8 * 5 * 2 * (8 * head_dim) * 2;
    assert_eq!(engine(64).all_layer_kv, kv_piece(64));
    assert_eq!(engine(128).all_layer_kv, kv_piece(128));
    assert_eq!(engine(32).all_layer_kv, 0);
    // One code per weight. Per layer: Q/K/V, K/V, O, the two convolution projections (1024) and
    // the FFN's two (24576 and 12288); then the tap projection and, for 64, the one piece.
    let codes = |q: u64, kv: u64, piece: u64| {
        let layer = (q + 2 * kv) + 2 * kv + q + 2 * 1024 + 24576 + 12288;
        4096 * (5 * layer + 5 * 4096 + piece)
    };
    assert_eq!(engine(64).int8_codes, codes(2048, 512, 5 * 2 * 512));
    assert_eq!(engine(32).int8_codes, codes(1024, 256, 0));
}

/// The last stage's weights shrink by the FP16 it does not load, and the KV blocks it gains are
/// those bytes (to whole blocks).
#[test]
fn the_last_stage_plans_kv_over_the_fp16_it_does_not_load() {
    let budget =
        |plan: &DrafterPlan| stage_budget_for(1, MAX_CONTEXT, last_stage(), Some(plan), false).0;
    let (on_card, lean) = (budget(&drafter_cut_for(1)), budget(&dense_drafter(1)));
    assert_eq!(
        on_card.activation_workspace_bytes - lean.activation_workspace_bytes,
        1840 * MIB
    );
    let gained = (lean.num_kv_blocks - on_card.num_kv_blocks) as u64;
    let expected = 1840 * MIB / lean.kv_block_bytes;
    assert!(
        gained == expected || gained == expected + 1,
        "{gained} KV blocks gained, 1840 MiB at {} per block expected {expected}",
        lean.kv_block_bytes
    );
}

/// The plan of a pack takes a projection as dense only when every layer stores it so, and Q only
/// when K and V, which its INT8 copy is packed with, are dense in every layer too.
#[test]
fn the_plan_of_a_pack_takes_only_projections_dense_in_every_layer() {
    let probe = |rows: [usize; 6], kv: [usize; 2]| {
        let mut meta = [0i32; 22];
        meta[..7].copy_from_slice(&[5, 4096, 12288, 32, 8, 128, 8]);
        meta[8..17].copy_from_slice(&[2, 16, 2048, 5, 5, 14, 24, 33, 42]);
        OnecwPackProbe {
            tp_size: 1,
            df_meta: Some(meta),
            df_row_fp16: rows.map(|layers| DenseFp16Tensors {
                layers,
                arena_bytes: 1024 * layers as u64,
            }),
            df_kv_fp16_layers: kv,
            ..OnecwPackProbe::default()
        }
    };
    let bytes = |rows, kv| {
        DrafterPlan::from_probe(PathBuf::from("/packs/dflash2"), &probe(rows, kv))
            .expect("the manifest carries the whole geometry")
            .unwrap()
            .draft_row_fp16_bytes
    };
    assert_eq!(bytes([5; 6], [5, 5]), [5120; 6]);
    // Four layers of the first convolution projection and none of the down projection.
    assert_eq!(
        bytes([4, 5, 5, 5, 5, 0], [5, 5]),
        [0, 5120, 5120, 5120, 5120, 0]
    );
    // V is not dense in one layer: Q has no INT8 copy to stand in for its FP16.
    assert_eq!(bytes([5; 6], [5, 4]), [5120, 0, 5120, 5120, 5120, 5120]);
    assert_eq!(bytes([5; 6], [0, 5]), [5120, 0, 5120, 5120, 5120, 5120]);
}

/// The engine resolves a projection by the names the planner reads it by.
#[test]
fn a_projection_is_named_after_its_layer_and_its_dense_tensor_reads_back() {
    assert_eq!(Q.stem(3), "dflash2.layers.3.self_attn.q_proj");
    assert_eq!(Down.fp16_tensor(0), "dflash2.layers.0.mlp.down_proj.weight");
    for projection in DraftRowProjection::ALL {
        let tensor = projection.fp16_tensor(4);
        let part = tensor
            .strip_prefix("dflash2.layers.4.")
            .and_then(crate::spec_drafter::dense_part);
        assert_eq!(part.and_then(DraftRowProjection::of_part), Some(projection));
    }
}
