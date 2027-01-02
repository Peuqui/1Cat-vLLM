// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — GPU test: `DraftTicket` pads to the speculator's own draft block.

use anyhow::Result;
use onecat_ops::{Event, PinnedBuf, Session};

use super::draft_ticket::DraftD2hSlot;
use super::{DraftD2hRing, DraftTicket};

fn ticket_over(
    sess: &Session,
    host_drafts: &[i32],
    block_size: usize,
    eff_steps: usize,
    actual_b: usize,
) -> Result<DraftTicket> {
    let mut slots = Vec::new();
    // The last slot is claimed first and holds other drafts: a ticket that reads the wrong one shows.
    for sign in [1, -1] {
        let of_slot: Vec<i32> = host_drafts.iter().map(|&draft| sign * draft).collect();
        let mut h_buf = PinnedBuf::filled(host_drafts.len(), 0i32)?;
        h_buf.copy_from_slice(&of_slot);
        slots.push(DraftD2hSlot {
            ev_d2h_done: Event::new(sess, false)?,
            h_buf,
            h_vtoks: PinnedBuf::filled(4, 0i32)?,
        });
    }
    let ring = DraftD2hRing::new(slots);
    let _other_round = ring.claim()?;
    Ok(DraftTicket {
        slot: ring.claim()?,
        actual_b,
        eff_steps,
        block_size,
        vtoks_len: 0,
    })
}

#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn short_round_is_zero_padded_to_the_block_of_the_speculator() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    // Block of 6 (a wider speculator than DSpark's 5); two sequences drafted 3 tokens each.
    let drafts = ticket_over(&sess, &[11, 12, 13, 21, 22, 23], 6, 3, 2)?.finish()?;
    assert_eq!(drafts, [11, 12, 13, 0, 0, 0, 21, 22, 23, 0, 0, 0]);
    Ok(())
}

#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn full_round_is_returned_unpadded() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let drafts = ticket_over(&sess, &[1, 2, 3, 4, 5, 6, 7, 8], 4, 4, 2)?.finish()?;
    assert_eq!(drafts, [1, 2, 3, 4, 5, 6, 7, 8]);
    Ok(())
}
