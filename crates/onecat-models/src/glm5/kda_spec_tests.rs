// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the KDA verify replay (`spec_state.rs`): after verify steps with partial acceptance
// the short-convolution history and the delta-rule state of every slot are the bits of a run that
// saw only the accepted tokens, one token per step through the plain kernels.
//
// GLM shapes (64 heads of 128, convolution width 4, 7 verify tokens), random inputs and states, no
// checkpoint. The tests need a GPU (device `GLM5_TEST_GPU`, 0 when unset) and are `#[ignore]`d.

use anyhow::Result;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatKdaRecurrentDesc, OnecatSconvStepDesc, Session};
use onecat_weights::f32_to_f16;

use super::test_support::{Lcg, download, random_f16, session, upload};
use super::{Glm5KdaReplay, Glm5KdaSpec, KdaReplayPlan, KdaReplayTracker};

const HEADS: usize = 64;
const DIM: usize = 128;
const INNER: usize = HEADS * DIM;
const CHANNELS: usize = 3 * INNER;
/// `beta | f_a | g_a` as the GLM projection lays it out; the kernel reads the first `HEADS`.
const BETA_STRIDE: usize = HEADS + 2 * 128;
const CAPACITY: i32 = 7;
const NUM_SLOTS: usize = 3;
/// The two sequences of a step run on slots 0 and 2; slot 1 must stay untouched.
const SLOTS: [i32; 2] = [0, 2];
const ROUNDS: usize = 3;

fn spec() -> Glm5KdaSpec {
    Glm5KdaSpec {
        hidden_size: 4096,
        num_heads: HEADS as i32,
        head_dim: DIM as i32,
        conv_width: 4,
        gate_lower_bound: -5.0,
        rms_eps: 1e-6,
    }
}

/// Weights shared by both runs.
struct Weights {
    conv: DeviceBuffer,
    a_log: DeviceBuffer,
    dt_bias: DeviceBuffer,
}

impl Weights {
    fn new(sess: &Session, rng: &mut Lcg) -> Result<Self> {
        let a_log: Vec<f32> = (0..HEADS).map(|_| rng.unit() * 2.0 - 0.5).collect();
        let dt_bias: Vec<f32> = (0..INNER).map(|_| rng.unit()).collect();
        Ok(Self {
            conv: upload(sess, &random_f16(rng, CHANNELS * 4))?,
            a_log: upload(sess, &a_log)?,
            dt_bias: upload(sess, &dt_bias)?,
        })
    }
}

/// The inputs of one token: the projection before the convolution, the raw gate and beta.
#[derive(Clone)]
struct Token {
    qkv: Vec<u16>,
    g_raw: Vec<u16>,
    bfg: Vec<u16>,
}

impl Token {
    fn random(rng: &mut Lcg) -> Self {
        Self {
            qkv: (0..CHANNELS)
                .map(|_| f32_to_f16(rng.unit() * 4.0))
                .collect(),
            g_raw: (0..INNER).map(|_| f32_to_f16(rng.unit() * 6.0)).collect(),
            bfg: (0..BETA_STRIDE)
                .map(|_| f32_to_f16(rng.unit() * 4.0))
                .collect(),
        }
    }
}

/// Convolution history and delta-rule state of the slots, with the recordings of a verify run.
struct Run {
    conv: DeviceBuffer,
    ssm: DeviceBuffer,
    replay: Option<Glm5KdaReplay>,
}

/// What a step produced: the convolution output (FP16 bits) and the delta-rule output (FP32 bits)
/// per token, in the step's token order.
struct StepOut {
    conv: Vec<Vec<u16>>,
    out: Vec<Vec<u32>>,
}

impl Run {
    fn new(sess: &Session, init_conv: &[u16], init_ssm: &[f32], verify: bool) -> Result<Self> {
        let stream = sess.compute_stream();
        let replay = verify
            .then(|| Glm5KdaReplay::new(sess, &spec(), 1, NUM_SLOTS, CAPACITY, SLOTS.len(), stream))
            .transpose()?;
        Ok(Self {
            conv: upload(sess, init_conv)?,
            ssm: upload(sess, init_ssm)?,
            replay,
        })
    }

    /// One step of `seqs` (`(slot, tokens)`) through the convolution and the delta rule; `rows` makes
    /// it a verify step (or, without tokens, a flush).
    fn step(
        &self,
        sess: &Session,
        weights: &Weights,
        seqs: &[(i32, &[Token])],
        rows: Option<&KdaReplayPlan>,
    ) -> Result<StepOut> {
        let stream = sess.compute_stream();
        let tokens: Vec<&Token> = seqs.iter().flat_map(|(_, t)| t.iter()).collect();
        let num_tokens = tokens.len();
        let mut offsets = vec![0i32];
        for (_, t) in seqs {
            offsets.push(offsets.last().copied().unwrap_or(0) + t.len() as i32);
        }
        let slots: Vec<i32> = seqs.iter().map(|(slot, _)| *slot).collect();
        // One element more, so a flush (no tokens) still uploads a buffer.
        let flat = |pick: fn(&Token) -> &[u16]| -> Vec<u16> {
            let mut all: Vec<u16> = tokens
                .iter()
                .flat_map(|t| pick(t).iter().copied())
                .collect();
            all.push(0);
            all
        };
        let (qkv, g_raw, bfg) = (
            upload(sess, &flat(|t| t.qkv.as_slice()))?,
            upload(sess, &flat(|t| t.g_raw.as_slice()))?,
            upload(sess, &flat(|t| t.bfg.as_slice()))?,
        );
        let qkv_conv = sess.alloc_buffer((num_tokens * CHANNELS).max(1) * 2)?;
        let out = sess.alloc_buffer((num_tokens * INNER).max(1) * 4)?;
        let (slots_buf, offsets_buf) = (upload(sess, &slots)?, upload(sess, &offsets)?);
        let rows_buf = rows
            .map(|plan| -> Result<_> {
                Ok((upload(sess, &plan.lens)?, upload(sess, &plan.sides)?))
            })
            .transpose()?;
        let layer = match (&self.replay, &rows_buf) {
            (Some(replay), Some(_)) => Some(replay.layer(0)?),
            (_, None) => None,
            (None, Some(_)) => anyhow::bail!("replay rows for a run without recordings"),
        };
        let lens = rows_buf
            .as_ref()
            .map_or(std::ptr::null(), |(lens, _)| lens.as_ptr().cast());
        let sides = rows_buf
            .as_ref()
            .map_or(std::ptr::null(), |(_, sides)| sides.as_ptr().cast());
        ops_ssm::sconv_forward(
            sess,
            &OnecatSconvStepDesc {
                input: qkv.as_ptr(),
                weight: weights.conv.as_ptr(),
                conv_state: self.conv.as_mut_ptr(),
                state_slots: slots_buf.as_ptr().cast(),
                query_start_loc: offsets_buf.as_ptr().cast(),
                output: qkv_conv.as_mut_ptr(),
                replay_inputs: layer.map_or(std::ptr::null_mut(), |l| l.conv.as_mut_ptr()),
                replay_lens: lens,
                num_seqs: seqs.len() as i32,
                num_tokens: num_tokens as i32,
                channels: CHANNELS as i32,
                kernel_size: 4,
                replay_capacity: layer.map_or(0, |l| l.capacity),
                apply_silu: true,
                ..Default::default()
            },
            stream,
        )?;
        let flush = num_tokens == 0;
        let some_if = |buf: &DeviceBuffer| {
            if flush {
                std::ptr::null()
            } else {
                buf.as_ptr()
            }
        };
        ops_ssm::kda_recurrent_forward(
            &OnecatKdaRecurrentDesc {
                qkv: some_if(&qkv_conv),
                g_raw: some_if(&g_raw),
                beta_raw: some_if(&bfg),
                a_log: weights.a_log.as_ptr(),
                dt_bias: weights.dt_bias.as_ptr(),
                ssm_state: self.ssm.as_mut_ptr(),
                state_slots: slots_buf.as_ptr().cast(),
                query_start_loc: offsets_buf.as_ptr().cast(),
                output: if flush {
                    std::ptr::null_mut()
                } else {
                    out.as_mut_ptr()
                },
                replay_inputs: layer.map_or(std::ptr::null_mut(), |l| l.recurrent.as_mut_ptr()),
                replay_lens: lens,
                replay_sides: sides,
                num_seqs: seqs.len() as i32,
                num_tokens: num_tokens as i32,
                num_heads: HEADS as i32,
                head_dim: DIM as i32,
                qkv_row_stride: CHANNELS as i32,
                beta_row_stride: BETA_STRIDE as i32,
                replay_capacity: layer.map_or(0, |l| l.capacity),
                chunk_tokens: 0,
                lower_bound: -5.0,
                scale: (DIM as f32).powf(-0.5),
            },
            stream,
        )?;
        let conv: Vec<u16> = download(sess, DevicePtr::from_buf(&qkv_conv), num_tokens * CHANNELS)?;
        let out: Vec<f32> = download(sess, DevicePtr::from_buf(&out), num_tokens * INNER)?;
        Ok(StepOut {
            conv: conv.chunks(CHANNELS).map(<[u16]>::to_vec).collect(),
            out: out
                .chunks(INNER)
                .map(|row| row.iter().map(|v| v.to_bits()).collect())
                .collect(),
        })
    }

    /// The state of all slots: convolution history (FP16 bits) and delta rule (FP32 bits).
    fn state(&self, sess: &Session) -> Result<(Vec<u16>, Vec<u32>)> {
        let conv = download(
            sess,
            DevicePtr::from_buf(&self.conv),
            NUM_SLOTS * CHANNELS * 3,
        )?;
        let ssm: Vec<f32> = download(
            sess,
            DevicePtr::from_buf(&self.ssm),
            NUM_SLOTS * HEADS * DIM * DIM,
        )?;
        Ok((conv, ssm.iter().map(|v| v.to_bits()).collect()))
    }
}

/// Random history and state for every slot, the start of both runs.
fn initial_state(rng: &mut Lcg) -> (Vec<u16>, Vec<f32>) {
    let conv = random_f16(rng, NUM_SLOTS * CHANNELS * 3);
    let ssm = (0..NUM_SLOTS * HEADS * DIM * DIM)
        .map(|_| rng.unit() * 0.2)
        .collect();
    (conv, ssm)
}

/// Joins the per-sequence plans of the tracker (each verifies its own length) into one step.
fn join(plans: &[KdaReplayPlan]) -> KdaReplayPlan {
    KdaReplayPlan {
        lens: plans.iter().flat_map(|p| p.lens.clone()).collect(),
        sides: plans.iter().flat_map(|p| p.sides.clone()).collect(),
    }
}

/// The round after which the cells flush: a verify then starts on a slot that was flushed.
const FLUSH_AFTER_ROUND: usize = 1;

/// A flush step (no tokens) for `SLOTS`: applies the replay the tracker has pending.
fn flush_step(
    sess: &Session,
    weights: &Weights,
    run: &Run,
    tracker: &mut KdaReplayTracker,
) -> Result<()> {
    let flush = tracker
        .flush(&SLOTS)?
        .ok_or_else(|| anyhow::anyhow!("nothing to flush after a commit"))?;
    run.step(
        sess,
        weights,
        &[(SLOTS[0], &[]), (SLOTS[1], &[])],
        Some(&flush),
    )?;
    Ok(())
}

/// Verifies `ROUNDS` rounds in which the sequences verify `verify[s]` tokens and keep
/// `accept[s] + 1`, with a flush after round `FLUSH_AFTER_ROUND` and one at the end; compares
/// outputs and states with the reference after every step. Returns what differs (empty: nothing).
/// With `replay_one_short` the replay of every round after the first covers one token too few
/// (the mutation the check must catch).
fn check_cell(
    sess: &Session,
    weights: &Weights,
    rng: &mut Lcg,
    verify: [usize; 2],
    accept: [usize; 2],
    replay_one_short: bool,
) -> Result<Vec<String>> {
    let (init_conv, init_ssm) = initial_state(rng);
    let spec_run = Run::new(sess, &init_conv, &init_ssm, true)?;
    let reference = Run::new(sess, &init_conv, &init_ssm, false)?;
    let mut tracker = KdaReplayTracker::new(NUM_SLOTS, CAPACITY);
    let cell = format!("verify {verify:?}, accept {accept:?}");
    let mut differences = Vec::new();
    for round in 0..ROUNDS {
        let drafted: Vec<Vec<Token>> = verify
            .iter()
            .map(|&n| (0..n).map(|_| Token::random(rng)).collect())
            .collect();
        let mut plans = SLOTS
            .iter()
            .zip(verify)
            .map(|(&slot, n)| tracker.verify(&[slot], n as i32))
            .collect::<Result<Vec<_>>>()?;
        if replay_one_short {
            for len in plans.iter_mut().flat_map(|plan| plan.lens.iter_mut()) {
                *len = (*len - 1).max(0);
            }
        }
        let seqs: Vec<(i32, &[Token])> = SLOTS
            .iter()
            .zip(&drafted)
            .map(|(&slot, tokens)| (slot, tokens.as_slice()))
            .collect();
        let got = spec_run.step(sess, weights, &seqs, Some(&join(&plans)))?;

        // The replay at the start of this verify committed the last round, and the verify itself
        // writes no state: the slots stand at the reference.
        if spec_run.state(sess)? != reference.state(sess)? {
            differences.push(format!("{cell}: state after the verify of round {round}"));
        }
        // The reference applies only the kept tokens, one per step; their outputs must match.
        let mut first = 0;
        for (s, &slot) in SLOTS.iter().enumerate() {
            for (i, token) in drafted[s][..=accept[s]].iter().enumerate() {
                let want =
                    reference.step(sess, weights, &[(slot, std::slice::from_ref(token))], None)?;
                if got.conv[first + i] != want.conv[0] {
                    differences.push(format!("{cell}: round {round}, seq {s}, token {i}: conv"));
                }
                if got.out[first + i] != want.out[0] {
                    differences.push(format!("{cell}: round {round}, seq {s}, token {i}: output"));
                }
            }
            first += verify[s];
        }
        let accept_idx: Vec<i32> = accept.iter().map(|&a| a as i32).collect();
        tracker.commit(&SLOTS, &accept_idx)?;
        if round == FLUSH_AFTER_ROUND {
            flush_step(sess, weights, &spec_run, &mut tracker)?;
            if spec_run.state(sess)? != reference.state(sess)? {
                differences.push(format!("{cell}: state after the flush of round {round}"));
            }
        }
    }
    flush_step(sess, weights, &spec_run, &mut tracker)?;
    let (conv, ssm) = spec_run.state(sess)?;
    if (conv.clone(), ssm.clone()) != reference.state(sess)? {
        differences.push(format!("{cell}: state after the final flush"));
    }
    // Slot 1 never ran: still the initial bits.
    let ssm_slot = HEADS * DIM * DIM;
    let init_bits: Vec<u32> = init_ssm[ssm_slot..2 * ssm_slot]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    if conv[CHANNELS * 3..2 * CHANNELS * 3] != init_conv[CHANNELS * 3..2 * CHANNELS * 3]
        || ssm[ssm_slot..2 * ssm_slot] != init_bits[..]
    {
        differences.push(format!("{cell}: slot 1 changed"));
    }
    Ok(differences)
}

/// Matrix n x a: the first sequence verifies n = 1..7 tokens and keeps a + 1 of them for every
/// a in 0..n, the second at the same time another length, over three rounds with a flush in
/// between and one at the end.
#[test]
#[ignore = "needs a GPU (device GLM5_TEST_GPU, 0 when unset)"]
fn kda_verify_replay_matches_a_run_of_the_accepted_tokens() -> Result<()> {
    let sess = session()?;
    let mut rng = Lcg(0x5eed_1234_abcd_0007);
    let weights = Weights::new(&sess, &mut rng)?;
    let mut cells = 0;
    for n in 1..=CAPACITY as usize {
        for a in 0..n {
            let other = 1 + (n + 2) % CAPACITY as usize;
            let differences = check_cell(
                &sess,
                &weights,
                &mut rng,
                [n, other],
                [a, (a + 1) % other],
                false,
            )?;
            assert!(differences.is_empty(), "{differences:#?}");
            cells += 1;
        }
    }
    assert_eq!(cells, 28, "n = 1..7 with a in 0..n");
    Ok(())
}

/// The check catches a replay that covers one accepted token too few: it is what a kernel (or a
/// host plan) that loses a token would do, so the matrix above can fail.
#[test]
#[ignore = "needs a GPU (device GLM5_TEST_GPU, 0 when unset)"]
fn replaying_one_token_too_few_is_caught() -> Result<()> {
    let sess = session()?;
    let mut rng = Lcg(0x0bad_5eed_0000_0003);
    let weights = Weights::new(&sess, &mut rng)?;
    for (verify, accept) in [([CAPACITY as usize; 2], [2, 3]), ([4, 5], [0, 4])] {
        let differences = check_cell(&sess, &weights, &mut rng, verify, accept, true)?;
        assert!(
            !differences.is_empty(),
            "a replay one token short passed for verify {verify:?}, accept {accept:?}"
        );
    }
    Ok(())
}

/// The replay buffers of a layer hold exactly the bytes of the kernels' slot layout.
#[test]
#[ignore = "needs a GPU (device GLM5_TEST_GPU, 0 when unset)"]
fn kda_replay_bytes_match_the_kernel_layout() -> Result<()> {
    let sess = session()?;
    let replay = Glm5KdaReplay::new(
        &sess,
        &spec(),
        2,
        NUM_SLOTS,
        CAPACITY,
        4,
        sess.compute_stream(),
    )?;
    let (conv, recurrent) = Glm5KdaReplay::slot_bytes(&spec(), CAPACITY);
    assert_eq!(replay.allocated_bytes(), 2 * NUM_SLOTS * (conv + recurrent));
    // The kernels' layout: two sides of k | g | beta and one copy of v per token, then the
    // convolution inputs, each slot on 256 bytes.
    let (capacity, token) = (CAPACITY as usize, 2 * INNER + HEADS);
    assert_eq!(recurrent, (2 * capacity * token + capacity * INNER) * 2);
    assert_eq!(conv, capacity * CHANNELS * 2);
    Ok(())
}

#[test]
fn tracker_replays_what_the_last_verify_kept() -> Result<()> {
    let mut tracker = KdaReplayTracker::new(3, 7);
    let plan = tracker.verify(&[0, 2], 7)?;
    assert_eq!((plan.lens, plan.sides), (vec![0, 0], vec![0, 0]));
    tracker.commit(&[0, 2], &[2, 6])?;
    let plan = tracker.verify(&[2, 0], 4)?;
    assert_eq!((plan.lens, plan.sides), (vec![7, 3], vec![1, 1]));
    tracker.commit(&[0, 2], &[0, 3])?;
    let plan = tracker.verify(&[0], 7)?;
    assert_eq!((plan.lens, plan.sides), (vec![1], vec![0]));
    tracker.commit(&[0], &[6])?;
    let flush = tracker.flush(&[0, 2])?;
    assert_eq!(
        flush,
        Some(KdaReplayPlan {
            lens: vec![7, 4],
            sides: vec![1, 0],
        })
    );
    assert_eq!(
        tracker.flush(&[0, 2])?,
        None,
        "a flush leaves nothing pending"
    );
    Ok(())
}

#[test]
fn tracker_rejects_what_would_lose_or_invent_tokens() -> Result<()> {
    let mut tracker = KdaReplayTracker::new(3, 7);
    assert!(
        tracker.verify(&[0], 8).is_err(),
        "more tokens than recorded"
    );
    assert!(tracker.verify(&[0], 0).is_err(), "a verify without tokens");
    assert!(tracker.verify(&[3], 1).is_err(), "slot outside the pool");
    assert!(tracker.commit(&[0], &[0]).is_err(), "commit without verify");
    tracker.verify(&[0], 3)?;
    assert!(tracker.verify(&[0], 3).is_err(), "verify before the commit");
    assert!(tracker.flush(&[0]).is_err(), "plain step before the commit");
    assert!(
        tracker.commit(&[0], &[3]).is_err(),
        "accepting a token never verified"
    );
    assert!(
        tracker.commit(&[0], &[-2]).is_err(),
        "an accept index below the rejection"
    );
    assert!(tracker.commit(&[0, 2], &[0]).is_err(), "length mismatch");
    tracker.commit(&[0], &[2])?;
    tracker.reset(&[0])?;
    assert_eq!(tracker.flush(&[0])?, None, "a reset slot replays nothing");
    Ok(())
}

/// A rejected round leaves nothing to replay: the state holds what was there before its verify.
#[test]
fn tracker_keeps_no_token_of_a_rejected_verify() -> Result<()> {
    let mut tracker = KdaReplayTracker::new(3, 7);
    tracker.verify(&[0], 4)?;
    tracker.commit(&[0], &[2])?;
    let plan = tracker.verify(&[0], 4)?;
    assert_eq!(
        plan.lens,
        vec![3],
        "the rejected round replays the accepted three"
    );
    tracker.commit(&[0], &[-1])?;
    assert_eq!(
        tracker.flush(&[0])?,
        None,
        "none of the rejected round is replayed"
    );
    let plan = tracker.verify(&[0], 4)?;
    assert_eq!(plan.lens, vec![0]);
    Ok(())
}

/// A step that fails on a later slot leaves the earlier ones as they were: slot 1 has two accepted
/// tokens pending on side 1, slot 0 is verifying, slot 2 is idle.
#[test]
fn tracker_errors_change_nothing() -> Result<()> {
    let fresh = || -> Result<KdaReplayTracker> {
        let mut tracker = KdaReplayTracker::new(3, 7);
        tracker.verify(&[1], 2)?;
        tracker.commit(&[1], &[1])?;
        tracker.verify(&[0], 3)?;
        Ok(tracker)
    };
    let pending_of_slot_1 =
        |tracker: &mut KdaReplayTracker| -> Result<Option<KdaReplayPlan>> { tracker.flush(&[1]) };
    let expected = Some(KdaReplayPlan {
        lens: vec![2],
        sides: vec![1],
    });

    let mut tracker = fresh()?;
    assert!(tracker.verify(&[1, 0], 2).is_err(), "slot 0 is verifying");
    assert_eq!(pending_of_slot_1(&mut tracker)?, expected, "verify");

    let mut tracker = fresh()?;
    assert!(tracker.flush(&[1, 0]).is_err(), "slot 0 is verifying");
    assert_eq!(pending_of_slot_1(&mut tracker)?, expected, "flush");

    let mut tracker = fresh()?;
    assert!(
        tracker.commit(&[0, 2], &[1, 0]).is_err(),
        "slot 2 has no verify"
    );
    tracker.commit(&[0], &[1])?;

    let mut tracker = fresh()?;
    assert!(
        tracker.reset(&[1, 3]).is_err(),
        "slot 3 is outside the pool"
    );
    assert_eq!(pending_of_slot_1(&mut tracker)?, expected, "reset");
    Ok(())
}
