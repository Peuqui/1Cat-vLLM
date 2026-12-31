// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The inputs of a draft round behind a prefix hit without a drafter window: the ring pages before
// the sequence's own are left out, and every token keeps its position for RoPE, which is the base
// length of its sequence plus the RoPE shift.

use super::*;

#[test]
fn hidden_pages_shorten_the_attention_and_keep_the_positions() {
    let anchor = Anchor {
        ring_slot: 1,
        token: 5,
        pos: 2100,
    };
    // The round writes positions 2100..2108, which end in page 131.
    let blocks: Vec<i32> = (1000..1132).collect();
    let slots: Vec<i32> = (0..8).collect();
    for hidden in [0, 2, 128] {
        let round = round_input(anchor, slots.clone(), &blocks, hidden);
        let hidden_rows = (hidden * DRAFT_RING_PAGE) as i32;
        assert_eq!(round.base_kv_lens[0] + round.rope_pos_deltas[0], 2100);
        assert_eq!(round.base_kv_lens, [2100 - hidden_rows]);
        assert_eq!(round.max_kv_len, 2100 - hidden_rows + 8);
        assert_eq!(round.block_table, &blocks[hidden..]);
        assert_eq!(round.max_blocks_per_seq as usize, blocks.len() - hidden);
        assert_eq!((round.mtp_steps, round.out_state_slots.len()), (7, 8));
    }
}
