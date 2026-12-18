// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GPU test: `DraftTicket` pads to the speculator's own draft block.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use onecat_ops::{Event, PinnedBuf, Session};

use super::{DraftD2hRing, DraftD2hSlot, DraftTicket};
use crate::PP_RING_SLOTS;

fn ticket_over(
    sess: &Session,
    host_drafts: &[i32],
    block_size: usize,
    eff_steps: usize,
    actual_b: usize,
) -> Result<DraftTicket> {
    let mut slots = Vec::with_capacity(PP_RING_SLOTS);
    for _ in 0..PP_RING_SLOTS {
        let mut h_buf = PinnedBuf::filled(host_drafts.len(), 0i32)?;
        h_buf.copy_from_slice(host_drafts);
        slots.push(Mutex::new(DraftD2hSlot {
            ev_d2h_done: Event::new(sess, false)?,
            h_buf,
            h_vtoks: PinnedBuf::filled(4, 0i32)?,
        }));
    }
    let slots: [Mutex<DraftD2hSlot>; PP_RING_SLOTS] = slots
        .try_into()
        .map_err(|_| anyhow::anyhow!("ring length"))?;
    Ok(DraftTicket {
        slot: 0,
        actual_b,
        eff_steps,
        block_size,
        vtoks_len: 0,
        ring: Arc::new(DraftD2hRing { slots }),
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
