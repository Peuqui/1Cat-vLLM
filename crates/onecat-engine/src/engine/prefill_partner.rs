// SPDX-License-Identifier: Apache-2.0
// Session and communicator of half B of the prefill micro-batch overlap, one pair per rank.

use std::thread;

use anyhow::Result;
use onecat_models::PrefillPartner;
use onecat_ops::{Comm, Session};

/// Creates the partner session of every rank and one communicator over all of them. Half B reduces
/// through its own communicator, because the channels of one communicator carry a single
/// collective at a time. Without overlap (`min_tokens == 0`), on one GPU or for a family that does
/// not run the overlap (`family_uses_partner`) there is no partner.
pub(super) fn create_prefill_partners(
    devices: &[i32],
    family_uses_partner: bool,
    min_tokens: usize,
) -> Result<Vec<Option<PrefillPartner>>> {
    if devices.len() < 2 || min_tokens == 0 || !family_uses_partner {
        return Ok(devices.iter().map(|_| None).collect());
    }
    let sessions: Vec<Session> = thread::scope(|s| {
        let handles: Vec<_> = devices
            .iter()
            .copied()
            .map(|dev_id| s.spawn(move || Ok(Session::new(dev_id)?)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| {
                    Err(anyhow::anyhow!("partner Session::new thread panicked"))
                })
            })
            .collect::<Result<Vec<Session>>>()
    })?;
    let comms = Comm::create_local_p2p(&sessions)?;
    Ok(sessions
        .into_iter()
        .zip(comms)
        .map(|(sess, comm)| Some(PrefillPartner::new(sess, Some(comm))))
        .collect())
}
