// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Sessions per device and the session/communicator pair of half B of the prefill micro-batch overlap.

use std::thread;

use anyhow::{Result, bail};
use onecat_models::{PartnerHome, PrefillPartner, PrefillPartnerHome};
use onecat_ops::{Comm, Session};

/// The partners of the ranks of one pipeline stage, as [`create_prefill_partners`] makes them. The
/// switch holds for the whole pipeline: a stage of one card has no all-reduce to hide and runs every
/// step in one pass, without a partner.
pub(crate) fn create_stage_prefill_partners(
    devices: &[i32],
    family: &str,
    family_uses_partner: bool,
    min_tokens: usize,
) -> Result<Vec<Option<PrefillPartnerHome>>> {
    let min_tokens = if devices.len() < 2 { 0 } else { min_tokens };
    create_prefill_partners(devices, family, family_uses_partner, min_tokens)
}

/// Creates the partner session of every rank and one communicator over all of them. Half B reduces
/// through its own communicator, because the channels of one communicator carry a single
/// collective at a time. Without the switch (`min_tokens == 0`) there is no partner; with it, a
/// layout or family that cannot run the overlap aborts the boot instead of ignoring the switch.
pub(super) fn create_prefill_partners(
    devices: &[i32],
    family: &str,
    family_uses_partner: bool,
    min_tokens: usize,
) -> Result<Vec<Option<PrefillPartnerHome>>> {
    if min_tokens == 0 {
        return Ok(devices.iter().map(|_| None).collect());
    }
    if devices.len() < 2 {
        bail!("--prefill-overlap-min-tokens {min_tokens} needs tensor parallelism (--tp > 1)");
    }
    if !family_uses_partner {
        bail!("--prefill-overlap-min-tokens {min_tokens} has no effect for {family}");
    }
    let sessions = create_sessions(devices)?;
    let comms = Comm::create_local_p2p(&sessions)?;
    sessions
        .into_iter()
        .zip(comms)
        .map(|(sess, comm)| {
            Ok(Some(PartnerHome::new(PrefillPartner::new(
                sess,
                Some(comm),
            )?)))
        })
        .collect()
}

/// One session per device; created in parallel when there are several, because the context setup of
/// each device is slow and independent.
pub(super) fn create_sessions(devices: &[i32]) -> Result<Vec<Session>> {
    if devices.len() < 2 {
        return devices
            .iter()
            .map(|&dev_id| Ok(Session::new(dev_id)?))
            .collect();
    }
    thread::scope(|s| {
        let handles: Vec<_> = devices
            .iter()
            .copied()
            .map(|dev_id| s.spawn(move || Ok(Session::new(dev_id)?)))
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("Session::new thread panicked")))
            })
            .collect()
    })
}

#[cfg(test)]
#[path = "prefill_partner_tests.rs"]
mod tests;
