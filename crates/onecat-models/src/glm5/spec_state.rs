// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash: taking back the KDA state of rejected draft tokens.
//
// A verify step does not advance the KDA state (convolution history and delta-rule matrices). The
// kernels record the raw inputs of its tokens per state slot instead, and the next step replays
// the accepted ones before it runs its own tokens (`ops_ssm.h`, `OnecatKdaRecurrentDesc` and
// `OnecatSconvStepDesc`). So accepting a draft costs no state copy and the state of a slot equals
// the one of a run that only saw the accepted tokens, bit for bit; a step that is no verify flushes
// the pending replay first (`Glm5Stage::flush_kda_replay`).
//
// The MLA layers need nothing of the sort: the latent cache, the pooled indexer keys and the
// indexer rings are addressed by position, so the next step overwrites what a rejected token wrote
// before any query can read it (the ring holds `index_kpool - 1` older tokens plus a whole verify,
// `indexer_ring_tokens`).

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::Glm5KdaSpec;

/// The replay rows of one step on the device, `[num_seqs]` `i32` each: how many recorded tokens a
/// sequence replays first and which of the two recording sides holds them. `tokens` is the number
/// of tokens each sequence of the step verifies (0 for a flush); the step must have exactly that
/// many, because the kernels record no more than the capacity and would otherwise lose tokens.
#[derive(Debug, Clone, Copy)]
pub struct KdaReplayRows {
    pub lens: DevicePtr,
    pub sides: DevicePtr,
    pub tokens: i32,
}

/// The recording buffers of one KDA layer: `[slots]` slots of the convolution inputs and of the
/// delta-rule inputs (`ops_ssm::sconv_replay_slot_bytes`, `ops_ssm::kda_replay_slot_bytes`).
#[derive(Debug, Clone, Copy)]
pub struct KdaReplayLayer {
    pub(super) conv: DeviceMutPtr,
    pub(super) recurrent: DeviceMutPtr,
    pub(super) capacity: i32,
}

/// Where a state slot stands between two steps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SlotReplay {
    /// Recorded tokens the next step replays (the accepted ones of the last verify).
    pending: i32,
    /// The side the next step replays from.
    side: i32,
    /// Tokens of a verify that is not committed yet (0: none).
    verified: i32,
}

/// Host bookkeeping of the replay, per state slot: which tokens the next step replays from where,
/// and that every verify is committed before the slot runs again.
#[derive(Debug, Clone)]
pub struct KdaReplayTracker {
    capacity: i32,
    slots: Vec<SlotReplay>,
}

/// Replay rows of one step on the host, in the order of the step's sequences.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KdaReplayPlan {
    pub lens: Vec<i32>,
    pub sides: Vec<i32>,
}

impl KdaReplayTracker {
    /// `num_slots` state slots, each verifying at most `capacity` tokens per step.
    pub fn new(num_slots: usize, capacity: i32) -> Self {
        Self {
            capacity,
            slots: vec![SlotReplay::default(); num_slots],
        }
    }

    fn slot_mut(slots: &mut [SlotReplay], slot: i32) -> Result<&mut SlotReplay> {
        let count = slots.len();
        usize::try_from(slot)
            .ok()
            .and_then(|index| slots.get_mut(index))
            .ok_or_else(|| anyhow::anyhow!("state slot {slot} outside the {count} replay slots"))
    }

    /// A verify step of `tokens` tokens per sequence on `slots`: replays what each slot has
    /// pending, records into the other side. Every earlier verify of these slots must be committed.
    /// An error leaves the tracker as it was (the same for `commit` and `flush`).
    pub fn verify(&mut self, slots: &[i32], tokens: i32) -> Result<KdaReplayPlan> {
        if tokens < 1 || tokens > self.capacity {
            bail!(
                "a verify of {tokens} tokens per sequence, the replay records 1..={}",
                self.capacity
            );
        }
        let mut plan = KdaReplayPlan::default();
        let mut next = self.slots.clone();
        for &slot in slots {
            let state = Self::slot_mut(&mut next, slot)?;
            if state.verified != 0 {
                bail!("state slot {slot} verifies again before its last verify was committed");
            }
            plan.lens.push(state.pending);
            plan.sides.push(state.side);
            *state = SlotReplay {
                pending: 0,
                side: state.side ^ 1,
                verified: tokens,
            };
        }
        self.slots = next;
        Ok(plan)
    }

    /// `accept_idx[i] + 1` tokens of the last verify of `slots[i]` stay (the anchor and the
    /// accepted drafts); the next step replays them.
    pub fn commit(&mut self, slots: &[i32], accept_idx: &[i32]) -> Result<()> {
        if slots.len() != accept_idx.len() {
            bail!(
                "{} state slots but {} accept indices",
                slots.len(),
                accept_idx.len()
            );
        }
        let mut next = self.slots.clone();
        for (&slot, &accepted) in slots.iter().zip(accept_idx) {
            let state = Self::slot_mut(&mut next, slot)?;
            if state.verified == 0 {
                bail!("state slot {slot} commits without a verify");
            }
            if accepted < 0 || accepted >= state.verified {
                bail!(
                    "state slot {slot}: accept index {accepted} outside its verify of {} tokens",
                    state.verified
                );
            }
            state.pending = accepted + 1;
            state.verified = 0;
        }
        self.slots = next;
        Ok(())
    }

    /// The replay a step that is no verify needs first (`None`: nothing pending on `slots`).
    pub fn flush(&mut self, slots: &[i32]) -> Result<Option<KdaReplayPlan>> {
        let mut plan = KdaReplayPlan::default();
        let mut any = false;
        let mut next = self.slots.clone();
        for &slot in slots {
            let state = Self::slot_mut(&mut next, slot)?;
            if state.verified != 0 {
                bail!("state slot {slot} runs a plain step before its last verify was committed");
            }
            any |= state.pending > 0;
            plan.lens.push(state.pending);
            plan.sides.push(state.side);
            state.pending = 0;
        }
        self.slots = next;
        Ok(any.then_some(plan))
    }

    /// Forgets the recorded tokens of `slots` (a new sequence or a freed slot).
    pub fn reset(&mut self, slots: &[i32]) -> Result<()> {
        let mut next = self.slots.clone();
        for &slot in slots {
            *Self::slot_mut(&mut next, slot)? = SlotReplay::default();
        }
        self.slots = next;
        Ok(())
    }
}

/// The verify recordings of every KDA layer of a stage, the tracker and the device rows the
/// kernels read. The rows buffer has a fixed address, so a captured verify graph reads the rows
/// uploaded before each replay.
pub struct Glm5KdaReplay {
    capacity: i32,
    max_rows: usize,
    conv: Vec<DeviceBuffer>,
    recurrent: Vec<DeviceBuffer>,
    /// `[lens[max_rows] | sides[max_rows]]` `i32`.
    rows: DeviceBuffer,
    tracker: KdaReplayTracker,
}

impl Glm5KdaReplay {
    /// Recordings of `num_layers` KDA layers for `num_slots` state slots, `capacity` verify tokens
    /// per sequence and up to `max_rows` sequences per step.
    pub fn new(
        sess: &Session,
        spec: &Glm5KdaSpec,
        num_layers: usize,
        num_slots: usize,
        capacity: i32,
        max_rows: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let (conv_bytes, recurrent_bytes) = Self::slot_bytes(spec, capacity);
        if conv_bytes == 0 || recurrent_bytes == 0 || max_rows == 0 {
            bail!("KDA replay needs a capacity ({capacity}) and rows ({max_rows})");
        }
        let alloc = |bytes: usize| -> Result<Vec<DeviceBuffer>> {
            (0..num_layers)
                .map(|_| Ok(sess.alloc_zeroed(num_slots * bytes, stream)?))
                .collect()
        };
        Ok(Self {
            capacity,
            max_rows,
            conv: alloc(conv_bytes)?,
            recurrent: alloc(recurrent_bytes)?,
            rows: sess.alloc_zeroed(2 * max_rows * 4, stream)?,
            tracker: KdaReplayTracker::new(num_slots, capacity),
        })
    }

    /// Bytes per state slot of the convolution and the delta-rule recordings of one layer.
    pub fn slot_bytes(spec: &Glm5KdaSpec, capacity: i32) -> (usize, usize) {
        (
            ops_ssm::sconv_replay_slot_bytes(3 * spec.num_heads * spec.head_dim, capacity),
            ops_ssm::kda_replay_slot_bytes(spec.num_heads, capacity),
        )
    }

    /// Bytes all layers hold, for the comparison with the planner.
    #[cfg(test)]
    pub fn allocated_bytes(&self) -> usize {
        self.conv
            .iter()
            .chain(&self.recurrent)
            .map(DeviceBuffer::len)
            .sum()
    }

    pub fn num_layers(&self) -> usize {
        self.conv.len()
    }

    /// The buffers of KDA layer `index` of the stage.
    pub fn layer(&self, index: usize) -> Result<KdaReplayLayer> {
        match (self.conv.get(index), self.recurrent.get(index)) {
            (Some(conv), Some(recurrent)) => Ok(KdaReplayLayer {
                conv: DeviceMutPtr::from_buf(conv),
                recurrent: DeviceMutPtr::from_buf(recurrent),
                capacity: self.capacity,
            }),
            _ => bail!(
                "KDA layer {index} outside the {} replay layers",
                self.conv.len()
            ),
        }
    }

    /// The device rows for a verify step of `tokens` tokens per sequence on `slots`.
    pub fn begin_verify(
        &mut self,
        slots: &[i32],
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<KdaReplayRows> {
        self.check_rows(slots)?;
        // The tracker advances only once the rows are on the device.
        let mut next = self.tracker.clone();
        let plan = next.verify(slots, tokens)?;
        let rows = self.upload(&plan, tokens, stream)?;
        self.tracker = next;
        Ok(rows)
    }

    /// The rows a verify graph of `tokens` tokens per sequence reads, without touching the tracker.
    /// The buffer has a fixed address, so the graph captured with these rows replays with whatever
    /// `begin_verify` uploaded before the launch.
    pub fn capture_rows(&self, tokens: i32) -> KdaReplayRows {
        KdaReplayRows {
            lens: DevicePtr::from_buf(&self.rows),
            sides: DevicePtr::from_buf_offset(&self.rows, self.max_rows * 4),
            tokens,
        }
    }

    /// Records that `accept_idx[i] + 1` tokens of the last verify of `slots[i]` stay.
    pub fn commit(&mut self, slots: &[i32], accept_idx: &[i32]) -> Result<()> {
        self.tracker.commit(slots, accept_idx)
    }

    /// The device rows of the replay a plain step on `slots` needs first, if any.
    pub fn begin_flush(
        &mut self,
        slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Option<KdaReplayRows>> {
        self.check_rows(slots)?;
        let mut next = self.tracker.clone();
        let Some(plan) = next.flush(slots)? else {
            return Ok(None);
        };
        let rows = self.upload(&plan, 0, stream)?;
        self.tracker = next;
        Ok(Some(rows))
    }

    /// Forgets the recorded tokens of `slots`.
    pub fn reset(&mut self, slots: &[i32]) -> Result<()> {
        self.tracker.reset(slots)
    }

    fn check_rows(&self, slots: &[i32]) -> Result<()> {
        if slots.len() > self.max_rows {
            bail!(
                "{} sequences exceed the {} replay rows",
                slots.len(),
                self.max_rows
            );
        }
        Ok(())
    }

    /// Writes the plan into the rows buffer, zero-padded. The host copy is pageable, so it may be
    /// dropped as soon as the call returns.
    fn upload(
        &self,
        plan: &KdaReplayPlan,
        tokens: i32,
        stream: OnecatStream,
    ) -> Result<KdaReplayRows> {
        let mut host = vec![0i32; 2 * self.max_rows];
        host[..plan.lens.len()].copy_from_slice(&plan.lens);
        host[self.max_rows..self.max_rows + plan.sides.len()].copy_from_slice(&plan.sides);
        self.rows.copy_from_host_slice(&host, stream)?;
        Ok(KdaReplayRows {
            lens: DevicePtr::from_buf(&self.rows),
            sides: DevicePtr::from_buf_offset(&self.rows, self.max_rows * 4),
            tokens,
        })
    }
}
