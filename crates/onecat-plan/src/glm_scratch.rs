// SPDX-License-Identifier: Apache-2.0
// Geometry of the GLM-5.3 mHC and KDA blocks shared by the weight layout and the scratch sizes.

/// Residual streams per token (mHC).
pub const GLM_HC_STREAMS: usize = 4;
/// Columns of the mHC mixes: pre (4), post (4), comb (4 x 4).
pub const GLM_HC_MIX_COLS: usize = 24;
/// Values of one mHC `*_scale` vector (pre, post, comb).
pub const GLM_HC_SCALES: usize = 3;
/// Width of one low-rank gate branch of the KDA block (`f_a`, `g_a`).
pub const GLM_KDA_GATE_RANK: usize = 128;
