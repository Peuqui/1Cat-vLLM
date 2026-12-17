// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash (`Glm5Next`): KDA + sparse-MLA hybrid with 288-expert NVFP4 MoE.
//
// Built layer by layer on the shared blocks; every part is checked against an independent
// reference before the next is added.

mod kda;
#[cfg(test)]
mod kda_tests;
mod moe;
#[cfg(test)]
mod moe_tests;
#[cfg(test)]
mod test_support;

pub use kda::{Glm5KdaBatch, Glm5KdaLayer, Glm5KdaScratch, Glm5KdaSpec, Glm5KdaState, reset_slot};
pub use moe::{Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec};
