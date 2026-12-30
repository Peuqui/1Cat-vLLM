// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Five PP stages on real NCCL links, each a mock stage that runs the real `StageTransport`, the real
// `PpIbRecvWorker` and the real `AuxTaps` capture kernel: every stage fills its streams buffer with
// a pattern per layer and takes the taps of its own layers. The test checks, hop by hop, that the
// taps taken so far arrive byte for byte and that the main run (the streams) is not disturbed by the
// lanes packed behind it, on the ring path (up to 4096 tokens) and on the direct path (above). The
// send gate sits between the stages as in production, with the byte count of each side.
//
// Needs one card per stage, as in production: `PP_TAPS_TEST_DEVICES` lists their device ids (after
// `CUDA_VISIBLE_DEVICES`), stage `i` runs on the `i`-th. Two stages sharing a card would block each
// other in NCCL's spinning kernels. The tests are `#[ignore]`d for that reason. On a mixed PCIe box
// run them with `CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1`: without it the first message hangs.
// One more test is a stage of two cards: `PP_TAPS_TEST_TP_DEVICES` lists them.

use std::ffi::c_void;
use std::net::{Ipv4Addr, SocketAddr};
use std::ops::Range;
use std::sync::{Arc, mpsc};
use std::thread;

use anyhow::{Result, bail};
use onecat_models::blocks::AuxTapPlan;
use onecat_models::blocks::AuxTaps;
use onecat_models::{
    GraphCaptureDims, HandoverLane, ModelRunner, PP_ASYNC_MAX_TOKENS, PipelineStage, StepInput,
};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, ONECAT_NCCL_ID_BYTES, OnecatStream, Session,
    Stream, stream_sync,
};
use onecat_plan::test_env;
use onecat_weights::gguf_dequant::f32_to_f16;

use super::ib_gate::{
    PpGateInit, PpIbSendGateShared, PpIbSendGateWorker, bind_recv_gate_listener,
    establish_pp_gate_links, should_gate_prefill_ib,
};
use super::ib_ring::{PpIbRecvShared, PpIbRecvWorker, create_pp_link_comms};
use super::stage_transport::StageTransport;

const TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];
const TOTAL_LAYERS: usize = 45;
const STREAMS: usize = 4;

/// Mock stage: the streams buffer is ingress and egress like `Glm5Runner`'s, the taps are real.
struct TapStage {
    index: usize,
    pp_size: usize,
    layers: Range<usize>,
    hidden: usize,
    streams: DeviceBuffer,
    taps: Option<AuxTaps>,
}

impl TapStage {
    fn stream_bytes_per_token(&self) -> usize {
        STREAMS * self.hidden * 4
    }
}

impl ModelRunner for TapStage {
    fn prepare_step(&mut self, _: &Session, _: &StepInput, _: OnecatStream) -> Result<()> {
        bail!("mock stage")
    }
    fn forward_prepared(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: GraphCaptureDims,
        _: Option<&[i32]>,
        _: OnecatStream,
    ) -> Result<*const c_void> {
        bail!("mock stage")
    }
    fn prepare_graph_capture(
        &mut self,
        _: &Session,
        _: usize,
        _: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        bail!("mock stage")
    }
    fn prepare_graph_replay(
        &mut self,
        _: &Session,
        _: &StepInput,
        _: usize,
        _: OnecatStream,
    ) -> Result<()> {
        bail!("mock stage")
    }
    fn logits_ptr(&self) -> *const c_void {
        std::ptr::null()
    }
    fn greedy_argmax_prepared(
        &mut self,
        _: Option<&Comm>,
        _: i32,
        _: *mut i32,
        _: OnecatStream,
    ) -> Result<()> {
        bail!("mock stage")
    }
    fn gather_full_logits(
        &mut self,
        _: Option<&Comm>,
        _: i32,
        _: OnecatStream,
    ) -> Result<*const c_void> {
        bail!("mock stage")
    }
    fn graph_max_kv_len(&self) -> i32 {
        0
    }
    fn usable_kv_blocks(&self) -> usize {
        0
    }
    fn usable_gdn_slots(&self) -> usize {
        0
    }
}

impl PipelineStage for TapStage {
    fn is_first_stage(&self) -> bool {
        self.index == 0
    }
    fn is_last_stage(&self) -> bool {
        self.index + 1 == self.pp_size
    }
    fn stage_layers(&self) -> Range<usize> {
        self.layers.clone()
    }
    fn handover_recv_bytes_per_token(&self) -> usize {
        if self.is_first_stage() {
            0
        } else {
            self.stream_bytes_per_token()
        }
    }
    fn handover_send_nbytes(&self, num_tokens: i32) -> usize {
        if self.is_last_stage() {
            0
        } else {
            num_tokens as usize * self.stream_bytes_per_token()
        }
    }
    fn handover_ingress(&self) -> (DeviceMutPtr, usize) {
        if self.is_first_stage() {
            (DeviceMutPtr::null(), 0)
        } else {
            (DeviceMutPtr::from_buf(&self.streams), self.streams.len())
        }
    }
    fn handover_egress(&self) -> (DevicePtr, usize) {
        if self.is_last_stage() {
            (DevicePtr::null(), 0)
        } else {
            (DevicePtr::from_buf(&self.streams), self.streams.len())
        }
    }
    fn handover_aux_ingress(&self) -> Vec<HandoverLane<DeviceMutPtr>> {
        self.taps
            .as_ref()
            .map_or_else(Vec::new, AuxTaps::ingress_lanes)
    }
    fn handover_aux_egress(&self) -> Vec<HandoverLane<DevicePtr>> {
        if self.is_last_stage() {
            return Vec::new();
        }
        self.taps
            .as_ref()
            .map_or_else(Vec::new, AuxTaps::egress_lanes)
    }
}

/// Stream values of a layer, distinct per layer and token.
fn pattern(count: usize, layer: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(layer as u32 * 97)
                >> 8;
            (x % 40_001) as f32 / 4.0 - 5_000.0
        })
        .collect()
}

/// The tap of `layer` for `tokens` tokens as the kernel computes it.
fn reference_tap(layer: usize, tokens: usize, hidden: usize) -> Vec<u16> {
    let streams = pattern(tokens * STREAMS * hidden, layer);
    let mut out = Vec::with_capacity(tokens * hidden);
    for row in streams.chunks(STREAMS * hidden) {
        for i in 0..hidden {
            let sum = ((row[i] + row[hidden + i]) + row[2 * hidden + i]) + row[3 * hidden + i];
            out.push(f32_to_f16(sum * 0.25));
        }
    }
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn read_bytes(src: DevicePtr, len: usize, stream: OnecatStream) -> Result<Vec<u8>> {
    let mut host = vec![0u8; len];
    ops_mem::memcpy_d2h_slice_async(&mut host, src, stream)?;
    stream_sync(stream)?;
    Ok(host)
}

struct Geometry {
    partition: Vec<usize>,
    hidden: usize,
    max_tokens: usize,
    messages: Vec<usize>,
}

/// One stage thread; returns once every message went through and was checked.
fn run_stage(
    index: usize,
    device: i32,
    layers: Range<usize>,
    geometry: &Geometry,
    link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
    gate_init: PpGateInit,
) -> Result<()> {
    let pp_size = geometry.partition.len();
    let hidden = geometry.hidden;
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let recv_stream = Stream::new(&sess, true)?;
    let send_stream = Stream::new(&sess, true)?;
    let (recv_comm, send_comm) = create_pp_link_comms(
        &sess,
        index,
        pp_size,
        link_uids,
        recv_stream.raw(),
        send_stream.raw(),
    )?;

    let (recv_gate, send_gate_sock) = establish_pp_gate_links(index, pp_size, gate_init)?;
    let send_gate = match send_gate_sock {
        Some(sock) => {
            let (gate, rx) = PpIbSendGateShared::new(&sess, &sock)?;
            let bind_sess = Some(Session::new(device)?);
            let worker = PpIbSendGateWorker::spawn(index, bind_sess, sock, Arc::clone(&gate), rx)?;
            Some((gate, worker))
        }
        None => None,
    };

    let plan = AuxTapPlan::new(&TAP_LAYERS, layers.clone(), TOTAL_LAYERS)?;
    let recv_bytes_per_token = if index == 0 {
        0
    } else {
        STREAMS * hidden * 4 + plan.received() * hidden * 2
    };
    let taps = AuxTaps::alloc(&sess, plan, hidden as i32, geometry.max_tokens, stream)?;
    let stage = TapStage {
        index,
        pp_size,
        layers: layers.clone(),
        hidden,
        streams: sess.alloc_zeroed(geometry.max_tokens * STREAMS * hidden * 4, stream)?,
        taps,
    };
    let mut transport = StageTransport::new(&sess, &stage, 0, 1, index, pp_size)?;
    transport.attach_send_comm(send_comm);
    let shared = Arc::new(PpIbRecvShared::new(&sess)?);
    let (ring_ptrs, full_lanes, slot_bytes, message_bytes_per_token) = transport.recv_ring_info();
    assert_eq!(message_bytes_per_token, recv_bytes_per_token);
    let worker = match recv_comm {
        Some(comm) => Some(PpIbRecvWorker::spawn(
            index,
            Some(Session::new(device)?),
            comm,
            recv_stream,
            ring_ptrs,
            full_lanes,
            slot_bytes,
            0,
            recv_gate,
            Arc::clone(&shared),
        )?),
        None => None,
    };

    let (mut async_gen, mut send_gen) = (0u64, 0usize);
    for (step_seq, &tokens) in geometry.messages.iter().enumerate() {
        let step_seq = step_seq as u64;
        let is_async = tokens <= PP_ASYNC_MAX_TOKENS;
        if let Some(worker) = &worker {
            let gen_for_ring = is_async.then_some(async_gen);
            let nbytes = tokens * message_bytes_per_token;
            let gated = should_gate_prefill_ib(nbytes);
            worker.post_recv(step_seq, nbytes, gen_for_ring, gated)?;
            if let Some(gen_value) = gen_for_ring {
                let slot = (gen_value as usize) & 1;
                shared.wait_recv_posted(step_seq)?;
                shared.wait_recv_event_on_compute(slot, stream)?;
                transport.stage_recv_slot_to_graph(&stage, slot, tokens as i32, stream)?;
                shared.record_consumed_on_compute(slot, gen_value, stream)?;
                stream_sync(stream)?;
                async_gen += 1;
            } else {
                stream_sync(stream)?;
                shared.mark_full_buf_free(step_seq);
                shared.wait_recv_posted(step_seq)?;
            }
            check_received(&stage, &layers, tokens, stream)?;
        }

        // The forward: every layer rewrites the streams, the taps of this stage's layers are taken.
        for layer in layers.clone() {
            let values = pattern(tokens * STREAMS * hidden, layer);
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&stage.streams),
                &values,
                stream,
            )?;
            if let Some(taps) = &stage.taps {
                taps.capture_after_layer(
                    layer,
                    DevicePtr::from_buf(&stage.streams),
                    0..tokens,
                    stream,
                )?;
            }
        }
        stream_sync(stream)?;

        let gated = should_gate_prefill_ib(transport.send_nbytes(tokens as i32));
        let open_gate = |slot: usize| match &send_gate {
            Some((gate, _)) if gated => gate.notify_when_ready(slot, step_seq, stream),
            _ => Ok(()),
        };
        if stage.is_last_stage() {
            check_all_taps(&stage, tokens, stream)?;
        } else if is_async {
            let slot = send_gen & 1;
            send_gen += 1;
            if !transport.stage_graph_to_send_slot(&stage, slot, tokens as i32, stream)? {
                bail!(
                    "stage {index}: a message of {tokens} tokens was not staged in the send ring"
                );
            }
            open_gate(slot)?;
            stream_sync(stream)?;
            transport.send_ring_slot(&stage, slot, tokens as i32, send_stream.raw())?;
            stream_sync(send_stream.raw())?;
        } else {
            open_gate(0)?;
            transport.send_graph_egress(&stage, tokens as i32, send_stream.raw())?;
            stream_sync(send_stream.raw())?;
        }
    }
    // Close the links together: destroying one end blocks until the peer destroys its end.
    drop(worker);
    drop(transport);
    Ok(())
}

/// After a receive: the streams are the last layer of the stage before, and slot `k` holds tap `k`.
fn check_received(
    stage: &TapStage,
    layers: &Range<usize>,
    tokens: usize,
    stream: OnecatStream,
) -> Result<()> {
    let hidden = stage.hidden;
    let previous_layer = layers.start - 1;
    let main = read_bytes(
        DevicePtr::from_buf(&stage.streams),
        tokens * STREAMS * hidden * 4,
        stream,
    )?;
    if main != f32_bytes(&pattern(tokens * STREAMS * hidden, previous_layer)) {
        bail!(
            "stage {}: the streams of {tokens} tokens differ after the handover",
            stage.index
        );
    }
    let taps = stage.taps.as_ref().map_or(0, |t| t.plan().received());
    for (k, &tap_layer) in TAP_LAYERS.iter().enumerate().take(taps) {
        let slot = stage.taps.as_ref().expect("received taps").slot(k)?;
        let got = read_bytes(slot, tokens * hidden * 2, stream)?;
        let want: Vec<u8> = reference_tap(tap_layer, tokens, hidden)
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();
        if got != want {
            bail!(
                "stage {}: tap {k} (layer {tap_layer}) of {tokens} tokens differs after the handover",
                stage.index
            );
        }
    }
    Ok(())
}

/// The last stage holds every tap of the model.
fn check_all_taps(stage: &TapStage, tokens: usize, stream: OnecatStream) -> Result<()> {
    let taps = stage.taps.as_ref().expect("the last stage holds taps");
    if taps.plan().held() != TAP_LAYERS.len() {
        bail!("the last stage holds {} taps", taps.plan().held());
    }
    for (k, &layer) in TAP_LAYERS.iter().enumerate() {
        let got = read_bytes(taps.slot(k)?, tokens * stage.hidden * 2, stream)?;
        let want: Vec<u8> = reference_tap(layer, tokens, stage.hidden)
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect();
        if got != want {
            bail!("last stage: tap {k} (layer {layer}) of {tokens} tokens differs");
        }
    }
    Ok(())
}

fn run_pipeline(geometry: Geometry) -> Result<()> {
    let devices: Vec<i32> = test_env::require("PP_TAPS_TEST_DEVICES")?
        .split(',')
        .map(|d| d.parse().expect("PP_TAPS_TEST_DEVICES"))
        .collect();
    let pp_size = geometry.partition.len();
    assert_eq!(devices.len(), pp_size, "one card per stage");
    let link_uids = (0..pp_size - 1)
        .map(|_| ops_comm::get_nccl_unique_id())
        .collect::<Result<Vec<_>>>()?;
    let mut listeners = vec![None];
    let mut gate_addrs = vec![None];
    for _ in 1..pp_size {
        let (listener, port) = bind_recv_gate_listener(false)?;
        listeners.push(Some(listener));
        gate_addrs.push(Some(SocketAddr::from((Ipv4Addr::LOCALHOST, port))));
    }
    let geometry = Arc::new(geometry);
    let link_uids = Arc::new(link_uids);
    let mut start = 0;
    let (done_tx, done_rx) = mpsc::channel();
    for (index, &len) in geometry.partition.iter().enumerate() {
        let layers = start..start + len;
        start += len;
        let (geometry, link_uids) = (Arc::clone(&geometry), Arc::clone(&link_uids));
        let (device, done_tx) = (devices[index], done_tx.clone());
        let gate_init = PpGateInit {
            recv_listener: listeners[index].take(),
            next_stage_addr: gate_addrs.get(index + 1).copied().flatten(),
        };
        thread::spawn(move || {
            let result = run_stage(index, device, layers, &geometry, &link_uids, gate_init);
            // The receiver is gone only after the test already failed.
            let _ = done_tx.send((index, result));
        });
    }
    for _ in 0..pp_size {
        let (index, result) = done_rx.recv()?;
        if let Err(error) = result {
            // The other stages wait for this one in NCCL kernels nobody can cancel, so they would
            // hang the test binary: report the failure and end the process.
            eprintln!("stage {index} failed: {error:#}");
            std::process::exit(1);
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES: one device id per stage (five cards)"]
fn taps_arrive_byte_exact_on_the_production_partition() -> Result<()> {
    run_pipeline(Geometry {
        partition: vec![14, 7, 7, 7, 10],
        hidden: 4096,
        max_tokens: 64,
        messages: vec![37, 1, 64, 7, 5],
    })
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES: one device id per stage (five cards)"]
fn taps_arrive_byte_exact_when_a_stage_runs_no_tap_layer() -> Result<()> {
    run_pipeline(Geometry {
        partition: vec![10, 7, 7, 11, 10],
        hidden: 4096,
        max_tokens: 64,
        messages: vec![37, 1, 64, 7, 5],
    })
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES: one device id per stage (five cards)"]
fn taps_arrive_byte_exact_on_an_even_partition() -> Result<()> {
    run_pipeline(Geometry {
        partition: vec![9, 9, 9, 9, 9],
        hidden: 4096,
        max_tokens: 64,
        messages: vec![64, 2, 33],
    })
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES: one device id per stage (five cards)"]
fn taps_arrive_byte_exact_on_the_ring_and_the_direct_path() -> Result<()> {
    // Narrow hidden size so that messages above the ring limit stay small; 4150 and 4200 tokens go
    // straight between the lane buffers, 3 tokens in between go through a ring slot.
    run_pipeline(Geometry {
        partition: vec![10, 7, 7, 11, 10],
        hidden: 256,
        max_tokens: 4200,
        messages: vec![4150, 3, 4200, 4096, 4097],
    })
}

/// The streams alone reach the 4 MiB of the send gate with 64 tokens, with one tap behind them with
/// 59 and with two with 53: in between a sender that counts the streams alone sends no readiness
/// token, and the next stage waits for it until the read times out.
#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES: one device id per stage (five cards)"]
fn the_send_gate_opens_when_the_taps_carry_the_message_over_its_threshold() -> Result<()> {
    run_pipeline(Geometry {
        partition: vec![10, 7, 7, 11, 10],
        hidden: 4096,
        max_tokens: 64,
        messages: vec![52, 53, 58, 59, 63, 64, 1],
    })
}

#[test]
#[ignore = "needs PP_TAPS_TEST_TP_DEVICES: the two cards of one TP2 stage"]
fn the_ranks_of_a_stage_receive_every_lane_from_rank_zero() -> Result<()> {
    const HIDDEN: usize = 64;
    const TOKENS: usize = 40;
    // The second of two stages: it receives the streams and the taps of layers 5 and 14.
    let layers = 24..TOTAL_LAYERS;
    let sessions = test_env::require("PP_TAPS_TEST_TP_DEVICES")?
        .split(',')
        .map(|d| Ok(Session::new(d.parse().expect("PP_TAPS_TEST_TP_DEVICES"))?))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(sessions.len(), 2, "one card per rank");
    let comms = Comm::create_local_p2p(&sessions)?;
    thread::scope(|scope| {
        let ranks: Vec<_> = sessions
            .into_iter()
            .zip(comms)
            .enumerate()
            .map(|(rank, (sess, comm))| {
                let layers = layers.clone();
                scope.spawn(move || -> Result<()> {
                    sess.bind_thread()?;
                    let stream = sess.compute_stream();
                    let plan = AuxTapPlan::new(&TAP_LAYERS, layers.clone(), TOTAL_LAYERS)?;
                    let stage = TapStage {
                        index: 1,
                        pp_size: 2,
                        layers: layers.clone(),
                        hidden: HIDDEN,
                        streams: sess.alloc_zeroed(TOKENS * STREAMS * HIDDEN * 4, stream)?,
                        taps: AuxTaps::alloc(&sess, plan, HIDDEN as i32, TOKENS, stream)?,
                    };
                    let transport = StageTransport::new(&sess, &stage, rank, 2, 1, 2)?;
                    // Only rank 0 holds the received message.
                    if rank == 0 {
                        let main = pattern(TOKENS * STREAMS * HIDDEN, layers.start - 1);
                        ops_mem::memcpy_h2d_slice_async(
                            DeviceMutPtr::from_buf(&stage.streams),
                            &main,
                            stream,
                        )?;
                        for (lane, &layer) in stage.handover_aux_ingress().iter().zip(&TAP_LAYERS) {
                            let tap = reference_tap(layer, TOKENS, HIDDEN);
                            ops_mem::memcpy_h2d_slice_async(lane.buffer, &tap, stream)?;
                            // The copy reads `tap` until the stream gets there.
                            stream_sync(stream)?;
                        }
                        stream_sync(stream)?;
                    }
                    transport.broadcast_recv_tp(&stage, Some(&comm), TOKENS as i32, stream)?;
                    check_received(&stage, &layers, TOKENS, stream)
                })
            })
            .collect();
        ranks
            .into_iter()
            .try_for_each(|rank| rank.join().expect("a rank panicked"))
    })
}
