// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for GDN delta-rule and sconv/residual-blend ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatAttnResStackDesc, OnecatGdnSplitDesc, OnecatGdnStepDesc, OnecatGdnVerify3In1Desc,
    OnecatKdaChunkDesc, OnecatKdaRecurrentDesc, OnecatLoopControllerDesc, OnecatSconvDynamicDesc,
    OnecatSconvResidualDesc, OnecatSconvStepDesc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn gdn_forward(sess: &Session, desc: &OnecatGdnStepDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_forward_vk(
    sess: &Session,
    desc: &OnecatGdnStepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_forward_vk(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_split_qkvz_ba(desc: &OnecatGdnSplitDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_split_qkvz_ba(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn gdn_verify_fused_3in1(
    sess: &Session,
    desc: &OnecatGdnVerify3In1Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_gdn_verify_fused_3in1(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ssm_gdn_sigmoid_gate_fp16(
    out_inout: DeviceMutPtr,
    z: DevicePtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ssm_gdn_sigmoid_gate_fp16(out_inout.as_mut_ptr(), z.as_ptr(), numel, stream)
    })?;
    Ok(())
}

#[inline]
pub fn sconv_forward(
    sess: &Session,
    desc: &OnecatSconvStepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Bytes of one state slot of `OnecatSconvStepDesc::replay_inputs`: the inputs of up to
/// `capacity` verify tokens over `channels` channels, which the next verify step replays.
#[inline]
pub fn sconv_replay_slot_bytes(channels: i32, capacity: i32) -> usize {
    unsafe { ffi::onecat_sconv_replay_slot_bytes(channels, capacity) }
}

/// The delta rule token by token. With `desc.replay_inputs` set it is a verify step: it replays the
/// accepted tokens of the previous verify into the state first and leaves its own tokens recorded
/// instead of applied (see `ops_ssm.h`).
#[inline]
pub fn kda_recurrent_forward(desc: &OnecatKdaRecurrentDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_kda_recurrent_forward(desc, stream) })?;
    Ok(())
}

/// Bytes of one state slot of `OnecatKdaRecurrentDesc::replay_inputs` for `num_heads` heads and up
/// to `capacity` verify tokens.
#[inline]
pub fn kda_replay_slot_bytes(num_heads: i32, capacity: i32) -> usize {
    unsafe { ffi::onecat_kda_replay_slot_bytes(num_heads, capacity) }
}

/// Tokens of one chunk of the chunked KDA prefill (the kernel's chunk length). A sequence shorter
/// than this fills no chunk, which is why the chunked kernel only pays off from this many tokens
/// per sequence (the same rule as the GDN chunk prefill in `gdn_decode.cu`).
pub const KDA_CHUNK_TOKENS: i32 = 64;

/// Whether `num_tokens` tokens over `num_seqs` sequences are worth the chunked KDA prefill: every
/// sequence fills a chunk on average. Fewer tokens per sequence (decode, verify, short tails) stay
/// on the recurrent kernel. The only place that decides this.
pub fn kda_chunk_prefill_applies(num_tokens: i32, num_seqs: i32) -> bool {
    num_seqs > 0 && i64::from(num_tokens) >= i64::from(KDA_CHUNK_TOKENS) * i64::from(num_seqs)
}

/// The most sequences a step of `num_tokens` tokens can have when it takes the chunked prefill
/// (`kda_chunk_prefill_applies`), at least 1: what the workspace of such a step is sized for,
/// since `kda_chunk_workspace_bytes` grows with the sequence count.
pub fn kda_chunk_max_seqs(num_tokens: i32) -> i32 {
    (num_tokens / KDA_CHUNK_TOKENS).max(1)
}

/// Chunked KDA prefill: the same maths and the same state update as `kda_recurrent_forward`, on the
/// tensor cores. `desc.workspace` must hold `kda_chunk_workspace_bytes` and the gate floor must be
/// at least -5.4; otherwise the call fails (there is no fallback to the recurrent kernel).
#[inline]
pub fn kda_chunk_prefill_forward(desc: &OnecatKdaChunkDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_kda_chunk_prefill_forward(desc, stream) })?;
    Ok(())
}

/// Workspace bytes `kda_chunk_prefill_forward` needs for `num_tokens` tokens over `num_seqs` sequences.
#[inline]
pub fn kda_chunk_workspace_bytes(num_tokens: i32, num_seqs: i32, num_heads: i32) -> usize {
    unsafe { ffi::onecat_kda_chunk_workspace_bytes(num_tokens, num_seqs, num_heads) }
}

/// `out = rms_norm(x) * weight * sigmoid(gate)` per row of 128 values (the KDA head size).
#[inline]
pub fn kda_gated_rmsnorm(
    x_fp32: DevicePtr,
    gate: DevicePtr,
    weight: DevicePtr,
    out: DeviceMutPtr,
    num_rows: i32,
    eps: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_kda_gated_rmsnorm(
            x_fp32.as_ptr(),
            gate.as_ptr(),
            weight.as_ptr(),
            out.as_mut_ptr(),
            num_rows,
            eps,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_res_blend_fp16(
    prev: DevicePtr,
    cur: DevicePtr,
    alpha: DevicePtr,
    out: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_res_blend_fp16(
            prev.as_ptr(),
            cur.as_ptr(),
            alpha.as_ptr(),
            out.as_mut_ptr(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn sconv_residual_forward(
    sess: &Session,
    desc: &OnecatSconvResidualDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_residual_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn sconv_residual_verify(
    sess: &Session,
    desc: &OnecatSconvResidualDesc,
    out_state_slots: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_sconv_residual_verify(
            sess.raw(),
            desc,
            out_state_slots.as_typed_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn sconv_dynamic_forward(
    sess: &Session,
    desc: &OnecatSconvDynamicDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_sconv_dynamic_forward(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn sconv_dynamic_verify(
    sess: &Session,
    desc: &OnecatSconvDynamicDesc,
    out_state_slots: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_sconv_dynamic_verify(
            sess.raw(),
            desc,
            out_state_slots.as_typed_ptr::<i32>(),
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_res_stack_mix(desc: &OnecatAttnResStackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_res_stack_mix(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_controller_pair_norm(
    desc: &OnecatLoopControllerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_loop_controller_pair_norm(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn loop_controller_blend_norm(
    desc: &OnecatLoopControllerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_loop_controller_blend_norm(desc, stream) })?;
    Ok(())
}
