// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The all-reduce of a block's output in row chunks, each chunk's sum under the
// compute of the next. This is the one place of the GLM model code with a second stream and
// events, and `single_stream_tests` names it as the exception, for this reason: the stage scratch
// arena lets the buffers of different phases share memory, which is sound only while nothing runs
// beside a layer's kernels. Here the all-reduce of chunk A runs beside the compute of chunk B, and
// it touches nothing but `block_out` (rows of chunk A) and the collective's own staging.
// `block_out` is a persistent buffer, shared with no phase
// (`block_out_is_persistent_and_shares_no_byte`, `onecat-plan/src/glm_scratch_steps_tests.rs`),
// and the compute of chunk B uses the scratch of its phase and the rows of chunk B.
//
// Two blocks use it: the MoE block (`forward_in_chunks`: the experts of chunk B) and the
// attention of a KDA layer (`Glm5Layer::forward_attention_in_chunks`: the attention of chunk B).
// Both start the sum of a chunk with `start_reduce` as soon as its rows are written and wait for
// all of them with `finish_reduce` before the rows are read.
//
// Whether the sum leaves the compute units to the next chunk depends on the collective's path. On
// a host-mapped PCIe group the SM kernels occupy the card while they move the data; the copy path
// (`--comm-copy-path`) moves it with the copy engines and only sums on the SMs.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, Event, OnecatStream, Session};

use super::layer::{Glm5LayerScratch, Glm5LayerSpec, sum_over_stage};
use super::{Glm5Exec, Glm5MoeLayer};

/// The hand-over between the compute stream and the comm stream of a stage.
pub struct Glm5ReduceHandoff {
    chunk_ready: Event,
    reduced: Event,
}

impl Glm5ReduceHandoff {
    pub fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            chunk_ready: Event::new(sess, false)?,
            reduced: Event::new(sess, false)?,
        })
    }
}

/// Starts the all-reduce of `rows` rows at `buf` on the comm stream, behind everything the
/// compute stream has queued so far. Only one collective is in flight at a time and the ranks
/// issue them in the same order.
#[allow(clippy::too_many_arguments)]
pub(super) fn start_reduce(
    spec: &Glm5LayerSpec,
    sess: &Session,
    handoff: &Glm5ReduceHandoff,
    comm: Option<&Comm>,
    what: &str,
    buf: DeviceMutPtr,
    rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    let comm_stream = sess.comm_stream();
    handoff.chunk_ready.record(stream)?;
    ops_mem::stream_wait_event(comm_stream, &handoff.chunk_ready)?;
    sum_over_stage(spec, comm, what, buf, rows, comm_stream)
}

/// Makes the compute stream wait for the last sum started by `start_reduce`.
pub(super) fn finish_reduce(
    sess: &Session,
    handoff: &Glm5ReduceHandoff,
    stream: OnecatStream,
) -> Result<()> {
    handoff.reduced.record(sess.comm_stream())?;
    ops_mem::stream_wait_event(stream, &handoff.reduced)
}

/// The MoE block over `chunks` row chunks of `num_tokens` rows. The all-reduce of a chunk runs on
/// the comm stream (the copy engines and a short sum kernel) while the compute stream goes on
/// with the experts of the next chunk; the compute stream waits for the last sum before it goes
/// on to the mHC expand.
pub(super) fn forward_in_chunks(
    spec: &Glm5LayerSpec,
    exec: &Glm5Exec,
    moe: &Glm5MoeLayer,
    scratch: &Glm5LayerScratch,
    num_tokens: i32,
    comm: Option<&Comm>,
    chunks: i32,
) -> Result<()> {
    let (sess, stream) = (exec.sess, exec.stream);
    let row_bytes = spec.hc.hidden_size as usize * 2;
    let rows_per_chunk = (num_tokens + chunks - 1) / chunks;
    let mut first_row = 0;
    while first_row < num_tokens {
        let rows = rows_per_chunk.min(num_tokens - first_row);
        let offset = first_row as usize * row_bytes;
        let block_out = scratch.block_out.mut_ptr().byte_add(offset);
        moe.forward(
            exec,
            &scratch.moe,
            scratch.block_in.ptr().byte_add(offset),
            block_out,
            rows,
        )?;
        start_reduce(
            spec,
            sess,
            &scratch.handoff,
            comm,
            "GLM MoE output all_reduce",
            block_out,
            rows,
            stream,
        )?;
        first_row += rows;
    }
    finish_reduce(sess, &scratch.handoff, stream)
}
