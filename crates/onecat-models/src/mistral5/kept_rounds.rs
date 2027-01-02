// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rounds of drafts that keep their tokens' inputs instead of a recurrence state for each
//! (`onecat_gdp_verify`). A sequence's stored state is the one before its last round; the next
//! round goes over the tokens that held. Whoever else needs the state has it made here first.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGdpReplayDesc, OnecatGdpStepDesc, OnecatStream};
use onecat_plan::ModelConfig;
use onecat_plan::gdp_rounds::gdp_kept_layer_bytes;

use crate::blocks::Unstored;

use super::types::{Mistral5GdpWeights, Mistral5MixerWeights, Mistral5Rank, Mistral5Shared};

/// `OnecatGdpReplayDesc::plan` of a sequence: how many tokens of its last round held, and the pool's
/// `seat << 1 | side`, negative for a place without a sequence.
pub(super) fn plan_of(held: i32, rmap: i32) -> i32 {
    if rmap < 0 {
        return 0;
    }
    held | ((rmap & 1) << 4) | (((rmap >> 1) + 1) << 5)
}

/// Slots of the recurrence pool: those the scheduler has, those that take memory, and the bytes a
/// layer keeps of its rounds. `own` are one a sequence; the scheduler has more for the states after
/// every draft of `seats` sequences, and they take none if the rounds are kept.
pub(super) fn gdn_slots(
    c: &ModelConfig,
    tp: usize,
    own: usize,
    seats: usize,
    mtp_steps: usize,
) -> (usize, usize, usize) {
    let all = own + seats * (mtp_steps + 1);
    let kept = gdp_kept_layer_bytes(c, tp, seats, mtp_steps);
    if kept > 0 && c.num_gdn_layers() > 0 && ops_ssm::has_gdp_verify() {
        (all, own, kept)
    } else {
        (all, all, 0)
    }
}

impl Mistral5Shared {
    /// What every step of one recurrent layer has in common.
    pub(super) fn gdp_layer_desc(
        &self,
        gdp: &Mistral5GdpWeights,
        layer: usize,
    ) -> OnecatGdpStepDesc {
        let state = &self.gdn_pool.layers[layer];
        OnecatGdpStepDesc {
            conv_weight: gdp.conv1d_weight.as_ptr(),
            conv_bias: gdp.conv1d_bias.as_ptr(),
            a_log: gdp.a_log.as_ptr(),
            dt_bias: gdp.dt_bias.as_ptr(),
            o_norm_weight: gdp.o_norm.as_ptr(),
            conv_state: state.conv_state.as_mut_ptr(),
            ssm_state: state.ssm_state.as_mut_ptr(),
            num_k_heads: self.local_k_heads,
            num_v_heads: self.local_v_heads,
            k_head_dim: self.gdp_k_dim,
            v_head_dim: self.gdp_v_dim,
            householder_rank: self.gdp_rank,
            conv_kernel: self.gdp_conv_kernel,
            rms_eps: self.ctx.rms_eps,
            qk_l2_eps: 1e-6,
            decay_lower_bound: 0.0,
            dt_bias_fp32: true,
            norm_before_gate: false,
            per_channel_norm_weight: true,
            ..Default::default()
        }
    }
}

impl Mistral5Rank {
    /// Stores the states of `log_slots` that are still a round behind.
    pub(super) fn store_states_behind(
        &mut self,
        log_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let behind = self.shared.gdn_pool.take_pending_replays_shared(log_slots);
        let states: Vec<_> = behind
            .into_iter()
            .map(|(phys, held, rmap)| (Unstored { phys, held, rmap }, phys))
            .collect();
        self.make_states(&states, stream)
    }

    /// Copies states to prefix slots, those between two stored ones included.
    pub(super) fn save_states(
        &mut self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        let missing = self.shared.gdn_pool.save_stored_states(copies, stream)?;
        self.make_states(&missing, stream)
    }

    /// Goes from each stored state over the kept tokens behind it, to the physical slot beside it.
    fn make_states(&self, states: &[(Unstored, i32)], stream: OnecatStream) -> Result<()> {
        let sh = &self.shared;
        let seats = sh.gdn_pool.rbuf_nmax() as i32;
        for some in states.chunks(self.max_batch.max(1)) {
            let n = some.len();
            let mut numbers: Vec<i32> = some.iter().map(|(s, _)| s.phys).collect();
            numbers.extend(some.iter().map(|(_, to)| to));
            numbers.extend(some.iter().map(|(s, _)| plan_of(s.held, s.rmap)));
            let d = &self.d_gdn_moves;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(d), &numbers, stream)?;
            let at = |i: usize| DevicePtr::from_buf_offset(d, i * n * 4).as_typed_ptr::<i32>();
            for block in &sh.weights.blocks {
                let (Mistral5MixerWeights::Gdp(gdp), Some(layer)) =
                    (&block.mixer, block.spec.gdp_layer_idx)
                else {
                    continue;
                };
                let Some(kept) = sh.gdn_pool.kept_inputs(layer) else {
                    continue;
                };
                let step = OnecatGdpStepDesc {
                    state_slots: at(0),
                    num_seqs: n as i32,
                    ..sh.gdp_layer_desc(gdp, layer)
                };
                let replay = OnecatGdpReplayDesc {
                    kept: kept.as_mut_ptr(),
                    plan: at(2),
                    to_slots: at(1),
                    seats,
                };
                ops_ssm::gdp_verify(&step, &replay, stream)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_says_what_held_where_and_nothing_for_an_unused_place() {
        assert_eq!(plan_of(0, -1), 0);
        assert_eq!(plan_of(0, 0), 1 << 5);
        assert_eq!(plan_of(3, 7 << 1 | 1), 3 | 1 << 4 | 8 << 5);
    }
}
