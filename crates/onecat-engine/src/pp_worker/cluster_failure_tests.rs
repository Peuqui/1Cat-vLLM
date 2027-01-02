// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — What the coordinator does with a broken stage or a reply out of order.

use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::*;
use crate::pp_worker::wire::{StageStepReply, TAG_TOKENS, read_frame};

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
    let result = cluster
        .coord
        .execute_step_multi(Arc::new(step), true, &[], &[]);
    let error = result.err().unwrap().to_string();
    assert!(error.contains("micro-batch 5, expected 0"), "{error}");
    cluster.coord.peer_streams[0]
        .shutdown(Shutdown::Write)
        .unwrap();
    assert_eq!(frames.join().unwrap(), 1, "the failed cluster sent a step");
}

/// A cluster of three stages whose last one never replies, and the socket of the middle one.
fn with_a_middle_stage() -> (Cluster, TcpStream) {
    let mut cluster = Cluster::of_stages(3, true, false);
    let (to_middle, middle) = socket_pair();
    let (to_last, mut last) = socket_pair();
    thread::spawn(move || while read_frame(&mut last).is_ok() {});
    cluster.coord.peer_streams = vec![to_middle, to_last];
    let failure = cluster.coord.failure.clone();
    failure
        .watch_middle_stages(&cluster.coord.peer_streams)
        .unwrap();
    cluster.coord.stage0_pool.end_steps_with(failure);
    (cluster, middle)
}

/// The same cluster for the tests of the coordinator loop.
pub(crate) fn coordinator_with_a_middle_stage() -> (PpCoordinator, TcpStream) {
    let (cluster, middle) = with_a_middle_stage();
    (cluster.coord, middle)
}

/// The error of a step that waits for the last stage while `end` befalls the middle one.
fn error_of_a_step(end: impl FnOnce(TcpStream) + Send + 'static) -> String {
    let (mut cluster, mut middle) = with_a_middle_stage();
    thread::spawn(move || {
        read_frame(&mut middle).unwrap();
        end(middle);
    });
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let step = wire_step(vec![1], vec![11], vec![0, 1], vec![0], true);
        let result = cluster
            .coord
            .execute_step_multi(Arc::new(step), true, &[], &[]);
        let _ = tx.send(result.err().unwrap().to_string());
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("the step must end with the middle stage")
}

#[test]
fn the_end_of_a_middle_stage_ends_the_step_that_waits_for_the_last_one() {
    let error = error_of_a_step(drop);
    assert!(error.contains("PP stage 1 ended"), "{error}");
}

#[test]
fn the_error_of_a_middle_stage_reaches_the_coordinator() {
    let error = error_of_a_step(|mut middle| {
        let frame = StageStepReply::encode_error("rank 0 has no memory left");
        write_frame(&mut middle, TAG_TOKENS, &frame).unwrap();
    });
    assert!(error.contains("PP stage 1 ended"), "{error}");
    assert!(error.contains("rank 0 has no memory left"), "{error}");
}

#[test]
fn stages_that_close_after_the_shutdown_are_no_failure() {
    let (mut cluster, mut middle) = with_a_middle_stage();
    let failure = cluster.coord.failure.clone();
    cluster.coord.shutdown();
    assert_eq!(read_frame(&mut middle).unwrap().0, TAG_SHUTDOWN);
    drop(middle);
    // Longer than the watcher needs to see the closed connection.
    thread::sleep(Duration::from_millis(100));
    assert!(failure.reason().is_none());
}

#[test]
fn stages_that_close_after_the_bounded_shutdown_are_no_failure() {
    let (mut cluster, mut middle) = with_a_middle_stage();
    let failure = cluster.coord.failure.clone();
    cluster.coord.shutdown_with_deadline(Duration::from_secs(1));
    assert_eq!(read_frame(&mut middle).unwrap().0, TAG_SHUTDOWN);
    drop(middle);
    // Longer than the watcher needs to see the closed connection.
    thread::sleep(Duration::from_millis(100));
    assert!(failure.reason().is_none());
}
