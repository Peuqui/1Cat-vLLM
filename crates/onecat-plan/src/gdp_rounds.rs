// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What rounds of drafts take beside the recurrence state of each sequence (Mistral 5): the inputs
//! of their tokens (`onecat_gdp_verify`), or a state after every token.

use onecat_ops::DeviceInfo;

use crate::mistral5_config::{gdp_conv_channels, mistral5_gdp_slot_bytes_per_rank};
use crate::model_config::ModelConfig;

/// Bytes a layer keeps of the rounds of `seats` sequences, per rank: of every channel of the
/// convolution, every decay and every beta eight FP16 numbers, for this round and for the last one.
/// 0 for a recurrence of another shape than `onecat_gdp_verify` was written for.
pub fn gdp_kept_layer_bytes(c: &ModelConfig, tp: usize, seats: usize, mtp_steps: usize) -> usize {
    let shape = [
        c.linear_key_head_dim,
        c.linear_value_head_dim,
        c.gdp_householder_rank,
        c.linear_conv_kernel_dim,
    ];
    let taken = shape == [128, 64, 3, 4]
        && c.linear_num_key_heads == c.linear_num_value_heads
        && (1..5).contains(&mtp_steps);
    if !taken {
        return 0;
    }
    let factors = c.linear_num_value_heads / tp.max(1) * (1 + c.gdp_householder_rank);
    2 * seats * (gdp_conv_channels(c, tp) + factors) * 16
}

/// What the rounds of `seats` sequences take in all layers, per rank.
pub(crate) fn round_state_bytes(
    c: &ModelConfig,
    gpu: &DeviceInfo,
    tp: usize,
    seats: usize,
    mtp_steps: usize,
) -> u64 {
    if mtp_steps == 0 {
        return 0;
    }
    let kept = gdp_kept_layer_bytes(c, tp, seats, mtp_steps);
    if kept > 0 && (gpu.sm_major, gpu.sm_minor) == (7, 0) {
        return (c.num_gdn_layers() * kept) as u64;
    }
    let slots = (seats * (mtp_steps + 1)) as u64;
    slots.saturating_mul(mistral5_gdp_slot_bytes_per_rank(c, tp))
}
