// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — What the coordinator does with a broken stage or a reply out of order.

use std::net::{Shutdown, TcpListener, TcpStream};
use std::thread::{self, JoinHandle};

use super::*;
use crate::pp_worker::wire::{StageStepReply, TAG_TOKENS};

/// A connected pair of loopback sockets: the coordinator's end and the stage's.
fn socket_pair() -> (TcpStream, TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let coordinator = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    (coordinator, listener.accept().unwrap().0)
}

/// A context-only prefill chunk of `seq`, whose reply the coordinator does not wait for.
fn stream_prefill_chunk(cluster: &mut Cluster, seq: &Seq) {
    let n = seq.prompt.len() as i32;
    let mut step = wire_step(
        seq.prompt.clone(),
        (0..n).collect(),
        vec![0, n],
        vec![seq.slot],
        false,
    );
    step.input.logit_token_indices.clear();
    cluster.step(step);
}

/// The last stage answers the first frame under the id of another one.
fn with_a_reply_out_of_order() -> (Cluster, JoinHandle<usize>) {
    let mut cluster = Cluster::new(true, false);
    let (sock, mut stage) = socket_pair();
    // A coordinator that reads where it must not fails the test instead of hanging it.
    sock.set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    cluster.coord.peer_streams = vec![sock];
    // Returns the number of frames the stage got, once the coordinator closes the connection.
    let frames = thread::spawn(move || {
        read_frame(&mut stage).unwrap();
        let reply = StageStepReply::Standard {
            tokens: Vec::new(),
            logprobs: Vec::new(),
        };
        write_frame(&mut stage, TAG_TOKENS, &reply.encode_tagged(5)).unwrap();
        let mut frames = 1;
        while read_frame(&mut stage).is_ok() {
            frames += 1;
        }
        frames
    });
    (cluster, frames)
}

#[test]
fn a_prefill_reply_out_of_order_ends_the_cluster() {
    let (mut cluster, _) = with_a_reply_out_of_order();
    let seq = Seq::new(0, 1);
    stream_prefill_chunk(&mut cluster, &seq);
    assert!(cluster.coord.failure().is_none());
    // The drain between two steps finds it; the loop asks for the failure.
    cluster.coord.release_finished_slot(seq.slot);
    let reason = cluster.coord.failure().unwrap();
    assert!(reason.contains("micro-batch 5, expected 0"), "{reason}");
}

#[test]
fn no_step_runs_after_the_cluster_failed() {
    let (mut cluster, frames) = with_a_reply_out_of_order();
    let seq = Seq::new(0, 1);
    stream_prefill_chunk(&mut cluster, &seq);
    cluster.coord.drain_in_flight_if_any();
    let step = wire_step(vec![1], vec![11], vec![0, 1], vec![0], true);
    let result = cluster.coord.execute_step_multi(Arc::new(step), true);
    let error = result.err().unwrap().to_string();
    assert!(error.contains("micro-batch 5, expected 0"), "{error}");
    cluster.coord.peer_streams[0]
        .shutdown(Shutdown::Write)
        .unwrap();
    assert_eq!(frames.join().unwrap(), 1, "the failed cluster sent a step");
}
