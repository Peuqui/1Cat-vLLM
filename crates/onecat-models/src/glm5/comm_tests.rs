// SPDX-License-Identifier: Apache-2.0
// GPU test and measurement of the all-reduce that sums a block output over the two cards of a
// stage (`sum_over_stage`): the output of `tokens` rows of the hidden width in FP16, summed in
// place over the cards `GLM5_TEST_TP_GPUS`. Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
// `NCCL_P2P_DISABLE=1`. `#[ignore]`d: it needs two cards.

use std::sync::Barrier;
use std::time::Instant;

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, Session};

use super::test_support::{download, f16_to_f32, tp_devices, upload};

const HIDDEN: usize = 4096;
const WARMUP: usize = 3;
const ITERATIONS: usize = 23;

/// FP16 bits of a small integer.
/// The 1-minute load average of the host, which the copy path of the all-reduce reacts to.
fn load_average() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|text| text.split_whitespace().next().unwrap_or("?").to_string())
        .unwrap_or_else(|_| "?".to_string())
}

fn half_bits(value: u16) -> u16 {
    match value {
        1 => 0x3c00,
        2 => 0x4000,
        _ => unreachable!("only the values 1 and 2 are summed"),
    }
}

/// Median wall seconds of one all-reduce of `tokens` rows on one rank, for every size in `sizes`,
/// and whether the sum was right.
fn rank_run(
    sess: &Session,
    comm: &Comm,
    rank: usize,
    sizes: &[usize],
    barrier: &Barrier,
) -> Result<Vec<f64>> {
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let mut medians = Vec::new();
    for &tokens in sizes {
        let count = tokens * HIDDEN;
        let buf = upload(sess, &vec![half_bits(rank as u16 + 1); count])?;
        let mut seconds = Vec::new();
        for iteration in 0..ITERATIONS {
            // The buffer holds the sum after the first call: refill it so every call sums
            // the same inputs and no half overflows.
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&buf),
                &vec![half_bits(rank as u16 + 1); count],
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            // A device barrier aligns the ranks, so the timer holds only the all-reduce and
            // not the start skew between the two threads.
            comm.barrier(stream)?;
            ops_mem::stream_sync(stream)?;
            barrier.wait();
            let started = Instant::now();
            ops_comm::all_reduce(
                comm,
                DevicePtr::from_buf(&buf),
                DeviceMutPtr::from_buf(&buf),
                count,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            if iteration >= WARMUP {
                seconds.push(started.elapsed().as_secs_f64());
            }
        }
        let sums: Vec<u16> = download(sess, DevicePtr::from_buf(&buf), count)?;
        ensure!(
            sums.iter().all(|&bits| f16_to_f32(bits) == 3.0),
            "{tokens} tokens: the sum of 1 and 2 is not 3 everywhere"
        );
        seconds.sort_by(f64::total_cmp);
        medians.push(seconds[seconds.len() / 2]);
    }
    Ok(medians)
}

#[test]
#[ignore = "needs GLM5_TEST_TP_GPUS: two cards"]
fn all_reduce_of_a_block_output_over_two_cards() -> Result<()> {
    let devices = tp_devices(2)?;
    let sizes = [64usize, 256, 512, 1024, 2048, 4096];
    let sessions = devices
        .iter()
        .map(|&device| Ok(Session::new(device)?))
        .collect::<Result<Vec<_>>>()?;
    let comms = Comm::create_local_p2p(&sessions)?;
    let barrier = Barrier::new(2);
    let load_before = load_average();
    let runs: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(comms)
            .enumerate()
            .map(|(rank, (sess, comm))| {
                let (sizes, barrier) = (&sizes, &barrier);
                scope.spawn(move || rank_run(&sess, &comm, rank, sizes, barrier))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a rank panicked")))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    eprintln!(
        "host load, 1 min: {load_before} before, {} after the runs",
        load_average()
    );
    for (index, &tokens) in sizes.iter().enumerate() {
        let mib = (tokens * HIDDEN * 2) as f64 / (1 << 20) as f64;
        let ms = runs[0][index] * 1e3;
        eprintln!(
            "all-reduce, cards {devices:?}, {tokens} tokens ({mib:.1} MiB FP16): rank 0 {ms:.3} ms, \
             rank 1 {:.3} ms, {:.2} GB/s of payload per rank (median of {}; lower ms is better)",
            runs[1][index] * 1e3,
            mib * 1.048576 / ms,
            ITERATIONS - WARMUP,
        );
    }
    Ok(())
}
