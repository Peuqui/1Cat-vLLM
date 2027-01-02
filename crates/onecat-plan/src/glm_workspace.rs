// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Bytes of the kernel workspace of each block of a GLM-5.3 (Glm5Next) stage: what its FP8 GEMMs
//! and its grouped expert kernel need to run a step without cutting it up. A block of a smaller
//! workspace still computes, but in several launches or with another kernel; a larger one changes
//! nothing and takes memory from the KV cache.

use onecat_ops::moe as ops_moe;
use onecat_ops::ssm as ops_ssm;

use crate::glm_scratch::MlaDims;
use crate::vision_buffers::dequant_workspace_bytes;

/// Columns the FP8 GEMM (`onecat_gemm_fp8`) rounds its chunks to for the weight layouts of the
/// GLM pack (`fp8_block32`, `fp8_mx32`; a QPN8 weight would need 32): a workspace that holds the
/// weight rounded up to them runs it in one chunk.
const FP8_CHUNK_COLUMNS: usize = 8;

/// The most any of the FP8 linears `[out, inn]` needs: they run one after another.
fn fp8_workspace_bytes(linears: &[(usize, usize)]) -> usize {
    linears
        .iter()
        .map(|&(out, inn)| dequant_workspace_bytes(out.next_multiple_of(FP8_CHUNK_COLUMNS), inn))
        .max()
        .unwrap_or(0)
}

/// The KDA block: `q|k|v` and the output projection (the gate projections are FP16).
pub(crate) fn kda_workspace_bytes(heads: usize, head_dim: usize, hidden: usize) -> usize {
    let inner = heads * head_dim;
    fp8_workspace_bytes(&[(3 * inner, hidden), (hidden, inner)])
}

/// The smallest window, in chunks, a stage runs the chunked prefill with: a stage whose scratch
/// has no hole for it grows by the difference (no stage shape of `glm_scratch_layout_tests`
/// does). Every window boundary costs a launch pair and a round trip of the state through
/// its slot, and with a window of 4 chunks the chunked prefill of a step of many sequences was
/// slower than the recurrent kernel; from 7 chunks on no measured step is (`test_kda_chunk --bench`
/// times the windows next to the recurrent kernel).
pub const GLM_KDA_CHUNK_MIN_WINDOW: i32 = 7;

/// The least bytes of the chunked prefill kernel's workspace for steps of up to `tokens` tokens:
/// the kernel owns the layout and the rule, sized for a window of `GLM_KDA_CHUNK_MIN_WINDOW`
/// chunks (or the full chunks of `tokens`, when those are fewer), and nothing where no step is
/// long enough for a sequence that kernel takes. The size does not grow with the step beyond the
/// window, so clamping a token count past `i32` does not change it. A head count past `i32`,
/// which no model has, is clamped too, and the answer is then not the size for that count. A
/// stage whose library has no chunk kernel gets the buffer too: it lies in a hole and takes no
/// byte.
pub(crate) fn kda_chunk_bytes(tokens: usize, heads: usize) -> usize {
    ops_ssm::kda_chunk_workspace_bytes(
        i32::try_from(tokens).unwrap_or(i32::MAX),
        i32::try_from(heads).unwrap_or(i32::MAX),
        GLM_KDA_CHUNK_MIN_WINDOW,
    )
}

/// The MLA block: the two down projections, the query up projection and the output projection.
pub(crate) fn mla_workspace_bytes(dims: &MlaDims, hidden: usize) -> usize {
    fp8_workspace_bytes(&[
        (dims.q_lora_rank, hidden),
        (dims.latent, hidden),
        (dims.heads * dims.nope, dims.q_lora_rank),
        (hidden, dims.heads * dims.v_head_dim),
    ])
}

/// A gated MLP of intermediate width `inter`: the dense MLP and the shared expert.
pub(crate) fn mlp_workspace_bytes(hidden: usize, inter: usize) -> usize {
    fp8_workspace_bytes(&[(2 * inter, hidden), (hidden, inter)])
}

/// The MoE block for steps of up to `tokens` tokens: the shared expert's GEMMs and the routed
/// experts' kernel, whose layout the backend library owns. Counts past `i32` are clamped for the
/// library call. The library may multiply rows by `top_k` in `int32`, so its answer for a count
/// anywhere near that range is not a size to rely on; a step is orders of magnitude below it.
pub(crate) fn moe_workspace_bytes(
    tokens: usize,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    shared_inter: usize,
    expert_inter: usize,
) -> usize {
    let int = |value: usize| i32::try_from(value).unwrap_or(i32::MAX);
    let experts = ops_moe::moe_nvfp4_grouped_workspace_bytes(
        int(tokens),
        int(num_experts),
        int(top_k),
        int(hidden),
        int(expert_inter),
    );
    experts.max(mlp_workspace_bytes(hidden, shared_inter))
}

/// The least the LM head's FP8 GEMM computes in chunks with: one chunk of columns. The head takes
/// the whole arena as a hole buffer, which no smaller size would make it do.
pub(crate) fn head_workspace_least_bytes(hidden: usize) -> usize {
    dequant_workspace_bytes(FP8_CHUNK_COLUMNS, hidden)
}
