// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Unit tests of the prefill cut (`plan_split`): which steps are split and where.

use super::{
    PartnerHome, PartnerLease, SPLIT_ROW_ALIGN, partner_capacity, plan_split,
    resolve_split_min_tokens, save_rows, then_always,
};
use crate::StepInput;

/// A single-sequence prefill chunk of `n` rows at KV positions `start..start + n`.
pub(crate) fn prefill_step(n: usize, start: usize) -> StepInput {
    StepInput {
        token_ids: (0..n as i32).collect(),
        positions: (start as i32..(start + n) as i32).collect(),
        slot_mapping: (0..n as i32).map(|i| 1000 + i).collect(),
        block_table: vec![7, 8, 9],
        max_blocks_per_seq: 3,
        seq_lens: vec![(start + n) as i32],
        query_start_loc: vec![0, n as i32],
        state_slots: vec![4],
        reset_state_slots: vec![4],
        logit_token_indices: vec![n as i32 - 1],
        num_seqs: 1,
        num_tokens: n as i32,
        max_q_len: n as i32,
        max_kv_len: (start + n) as i32,
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

#[test]
fn a_plain_prefill_is_cut_at_an_aligned_row_and_half_b_continues_the_sequence() {
    let input = prefill_step(8500, 100);
    let plan = plan_split(&input, 2048, 8500).unwrap();

    // The first half is half the rows, rounded down to the alignment; B takes the rest.
    assert_eq!(plan.tokens_a, 4224);
    assert_eq!(plan.tokens_a % SPLIT_ROW_ALIGN, 0);
    assert_eq!(plan.tokens_a + plan.tokens_b, 8500);
    // Half A ends where half B starts: A attends over the KV before B's rows.
    assert_eq!(plan.seq_len_a, 8600 - plan.tokens_b as i32);
    assert_eq!(plan.total_max_kv_len, 8600);

    let b = &plan.step_b;
    assert_eq!(b.num_tokens as usize, plan.tokens_b);
    assert_eq!(b.token_ids, input.token_ids[plan.tokens_a..]);
    assert_eq!(b.positions, input.positions[plan.tokens_a..]);
    assert_eq!(b.slot_mapping, input.slot_mapping[plan.tokens_a..]);
    assert_eq!(b.seq_lens, input.seq_lens);
    assert_eq!(b.query_start_loc, vec![0, plan.tokens_b as i32]);
    assert_eq!(b.logit_token_indices, vec![plan.tokens_b as i32 - 1]);
    // Half B must not zero the recurrent state half A has just written.
    assert!(b.reset_state_slots.is_empty());
    assert_eq!(b.state_slots, input.state_slots);
}

#[test]
fn chunks_below_the_minimum_are_not_split() {
    let input = prefill_step(2047, 0);
    assert!(plan_split(&input, 2048, 4096).is_none());
    assert!(plan_split(&prefill_step(2048, 0), 2048, 4096).is_some());
}

#[test]
fn only_plain_single_sequence_prefill_is_split() {
    let mut decode = prefill_step(4096, 0);
    decode.is_pure_decode = true;
    assert!(plan_split(&decode, 2048, 4096).is_none());

    let mut two_seqs = prefill_step(4096, 0);
    two_seqs.num_seqs = 2;
    assert!(plan_split(&two_seqs, 2048, 4096).is_none());

    let mut mrope = prefill_step(4096, 0);
    mrope.mrope_positions = Some(vec![[0; 3]; 4096]);
    assert!(plan_split(&mrope, 2048, 4096).is_none());

    let mut lora = prefill_step(4096, 0);
    lora.lora_adapter_ids = vec![0];
    assert!(plan_split(&lora, 2048, 4096).is_none());

    let mut deltas = prefill_step(4096, 0);
    deltas.rope_pos_deltas = vec![3];
    assert!(plan_split(&deltas, 2048, 4096).is_none());
}

#[test]
fn half_b_must_fit_the_partner_scratch() {
    let input = prefill_step(4096, 0);
    // Half B holds 2048 rows.
    assert!(plan_split(&input, 2048, 2048).is_some());
    assert!(plan_split(&input, 2048, 2047).is_none());
    // The capacity the partner is built with always admits the largest chunk.
    assert!(plan_split(&input, 2048, partner_capacity(4096)).is_some());
}

#[test]
fn a_lease_returns_the_partner_when_the_runner_is_dropped_so_a_later_build_gets_it_again() {
    let home = PartnerHome::new(String::from("session-and-comm"));
    let lease = home.lease().unwrap();
    assert_eq!(&*lease, "session-and-comm");
    // While a runner holds it, nobody else can take it.
    assert!(home.lease().is_err());
    drop(lease);
    assert_eq!(&*home.lease().unwrap(), "session-and-comm");
}

#[test]
fn a_failed_build_gives_the_partner_back() {
    // The wake path leases the partner, then the runner constructor fails and drops it.
    let home = PartnerHome::new(7_u32);
    let failed_build = |lease: PartnerLease<u32>| -> anyhow::Result<()> {
        let _held_by_the_half_built_runner = lease;
        anyhow::bail!("out of memory while building the runner")
    };
    assert!(failed_build(home.lease().unwrap()).is_err());
    assert_eq!(*home.lease().unwrap(), 7);
}

#[test]
fn a_switch_without_effect_is_an_error_and_an_effective_one_keeps_its_value() {
    assert_eq!(
        resolve_split_min_tokens(0, "Qwen4-MoE", &["tensor parallel size is 1"]).unwrap(),
        0
    );
    assert_eq!(
        resolve_split_min_tokens(2048, "Qwen4-MoE", &[]).unwrap(),
        2048
    );
    let err = resolve_split_min_tokens(
        2048,
        "Qwen4-MoE",
        &["tensor parallel size is 1", "DFlash2 speculation is active"],
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("2048") && err.contains("no effect for Qwen4-MoE"),
        "{err}"
    );
    assert!(
        err.contains("tensor parallel size is 1, DFlash2 speculation is active"),
        "{err}"
    );
}

/// The join of half B and the switch back to the kernels run after a failed step too, and their own
/// failure never hides the error of the step.
#[test]
fn the_cleanup_runs_after_a_failed_step_and_keeps_its_error() {
    let mut cleanups = 0;
    let ok = then_always(
        || Ok(3),
        "joining half B",
        || {
            cleanups += 1;
            Ok(())
        },
    );
    assert_eq!(ok.unwrap(), 3);
    let failed = then_always::<u8>(
        || Err(anyhow::anyhow!("layer 7 failed")),
        "joining half B",
        || {
            cleanups += 1;
            Ok(())
        },
    );
    assert_eq!(failed.unwrap_err().to_string(), "layer 7 failed");
    assert_eq!(cleanups, 2);

    let busy = || Err(anyhow::anyhow!("stream still busy"));
    let only_cleanup = then_always(|| Ok(3), "joining half B", busy).unwrap_err();
    assert_eq!(only_cleanup.to_string(), "stream still busy");
    let both = then_always::<u8>(
        || Err(anyhow::anyhow!("layer 7 failed")),
        "joining half B",
        busy,
    );
    let both = format!("{:#}", both.unwrap_err());
    assert!(
        both.contains("layer 7 failed") && both.contains("joining half B failed too"),
        "{both}"
    );
}

/// Half B of the prefill overlap issues from the compute stream of its session for the life of the
/// session; every other stream would take one of the four copy-path slots of the partner communicator
/// for good, and a rank that sleeps and wakes rebuilds the sync each time. Five rebuilds must keep
/// the same stream. Needs a GPU: `cargo test -p onecat-models -- --ignored half_b_keeps_one_stream`.
#[test]
#[ignore = "needs a GPU"]
fn half_b_keeps_one_stream_over_five_sleep_wake_cycles() {
    use onecat_ops::Session;

    use super::{PartnerHome, PrefillPartner, SplitSync};

    let sess = Session::new(0).unwrap();
    let compute_stream = sess.compute_stream();
    let home = PartnerHome::new(PrefillPartner::new(sess, None).unwrap());
    for cycle in 0..5 {
        let sync = SplitSync::new(home.lease().unwrap(), 4).unwrap();
        assert_eq!(sync.stream_b(), compute_stream, "cycle {cycle}");
        // Dropping the sync is the sleep: the partner is home again for the next wake.
    }
    assert!(home.lease().is_ok());
}

/// A single pass checks for a cancel before the head (`check_before_head`, a lockstep point of all
/// ranks); the split has to do the same, or ranks that cancel at the last layer disagree about the
/// number of checkpoints. Needs a GPU: `cargo test -p onecat-models -- --ignored the_split_checks`.
#[test]
#[ignore = "needs a GPU"]
fn the_split_checks_for_a_cancel_before_the_head_like_a_single_pass() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use onecat_ops::{Event, Session};

    use super::{PartnerHome, PrefillPartner, SplitSync};
    use crate::blocks::{LayerCancelPacer, StepCancelContext, StepCancelGate};

    let home = PartnerHome::new(PrefillPartner::new(Session::new(0).unwrap(), None).unwrap());
    let sync = SplitSync::new(home.lease().unwrap(), 2).unwrap();
    let events = [
        Event::new(sync.sess_b(), false).unwrap(),
        Event::new(sync.sess_b(), false).unwrap(),
    ];
    let stream = sync.stream_b();
    let run = |cancel_at_layer: Option<usize>| {
        let flag = Arc::new(AtomicBool::new(false));
        let gate = StepCancelGate::new(1, vec![Arc::clone(&flag)]).unwrap();
        let mut pacer = LayerCancelPacer::new(
            Some(StepCancelContext::new(&gate, 0, &events)),
            crate::blocks::CANCEL_PACER_MIN_TOKENS,
        );
        sync.run_layers(
            2,
            &mut pacer,
            stream,
            |_, after_attention| after_attention(),
            |i| {
                if cancel_at_layer == Some(i) {
                    flag.store(true, Ordering::Release);
                }
                Ok(())
            },
        )
        .unwrap()
    };
    assert!(run(None), "without a cancel the split completes");
    // Cancelled while the last layer is issued: only the check before the head sees it.
    assert!(
        !run(Some(1)),
        "a cancel during the last layer aborts before the head"
    );
}

#[test]
fn a_save_in_half_b_counts_from_the_end_of_half_a_and_any_other_disarms_the_split() {
    // 300 rows: A takes 128, B the other 172.
    let armed = || plan_split(&prefill_step(300, 0), 256, 300);

    let mut pending = armed();
    assert_eq!(save_rows(&mut pending, 290, 300), (162, 172));
    assert!(pending.is_some(), "half B makes the save");

    // Inside half A or at its end the step runs as one pass.
    for rows in [2, 128] {
        let mut pending = armed();
        assert_eq!(save_rows(&mut pending, rows, 300), (rows, 300));
        assert!(pending.is_none(), "a save after {rows} rows must disarm");
    }

    let mut unarmed = None;
    assert_eq!(save_rows(&mut unarmed, 290, 300), (290, 300));
}

/// A prefix state is saved inside the prompt pass (`SplitSave`). With the split armed half B makes
/// the save; the state it leaves in the prefix slot, the state at the end and every output row are
/// those of a single pass, bit for bit. Two GDN layers, so B saves layer 0 while A runs layer 1.
/// Needs a GPU: `cargo test -p onecat-models -- --ignored half_b_saves_the_state`.
#[test]
#[ignore = "needs a GPU"]
fn half_b_saves_the_state_a_single_pass_saves() {
    use onecat_ops::mem as ops_mem;
    use onecat_ops::ssm as ops_ssm;
    use onecat_ops::{
        DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGdnStepDesc, OnecatStream, Session,
    };

    use super::{PartnerHome, PrefillPartner, SplitSync, save_rows};
    use crate::blocks::{GdnPoolConfig, HybridGdnPool, LayerCancelPacer, SplitSave, SplitSavePlan};

    const LAYERS: usize = 2;
    const WORKSPACE: usize = 128 << 20;
    let (n, saved_after) = (300usize, 290i32);

    let sess = Session::new(0).unwrap();
    let stream = sess.compute_stream();
    let pool = HybridGdnPool::alloc(
        &sess,
        &GdnPoolConfig {
            num_layers: LAYERS,
            k_heads_local: 4,
            v_heads_local: 8,
            k_head_dim: 128,
            v_head_dim: 128,
            conv_kernel: 4,
            usable_slots: 1,
            phys_usable_slots: 0,
            enable_prefix_cache: true,
            prefix_budget_bytes: 64 << 20,
        },
        stream,
    )
    .unwrap();
    let (qkv, v, heads) = (
        pool.qkv_dim_local as usize,
        pool.v_dim_local as usize,
        pool.v_heads_local as usize,
    );
    let prefix = pool.mapper.lock().unwrap().logical_prefix_start();
    let slot = pool.map_logical_slots_to_phys(&[0]).unwrap()[0];

    // Deterministic FP16 values between 1/8 and 1, both signs.
    let fp16 = |len: usize, seed: usize| -> DeviceBuffer {
        let values: Vec<u16> = (0..len)
            .map(|i| {
                let x = i
                    .wrapping_mul(7919)
                    .wrapping_add(seed.wrapping_mul(104_729));
                0x3000 + (x % 0x0c00) as u16 + (((x >> 7) & 1) as u16) * 0x8000
            })
            .collect();
        let buf = sess.alloc_zeroed(len * 2, stream).unwrap();
        buf.copy_from_host_slice(&values, stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
        buf
    };
    let (d_qkv, d_z) = (fp16(n * qkv, 1), fp16(n * v, 2));
    let (d_b, d_a) = (fp16(n * heads, 3), fp16(n * heads, 4));
    let conv_weight = fp16(qkv * 4, 5);
    let words = |values: &[i32]| -> DeviceBuffer {
        let buf = sess.alloc_zeroed(values.len() * 4, stream).unwrap();
        buf.copy_from_host_slice(values, stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
        buf
    };
    let a_log = words(&vec![(-1.0f32).to_bits() as i32; heads]);
    let dt_bias = words(&vec![(-3.0f32).to_bits() as i32; heads]);
    let norm_weight = {
        let buf = sess.alloc_zeroed(128 * 2, stream).unwrap();
        buf.copy_from_host_slice(&[0x3c00u16; 128], stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
        buf
    };
    let d_slot = words(&[slot]);
    let tokens_a = plan_split(&prefill_step(n, 0), n, n).unwrap().tokens_a;
    let q_first = words(&[0, 64]);
    let q_whole = words(&[0, n as i32]);
    let q_a = words(&[0, tokens_a as i32]);
    let q_b = words(&[0, (n - tokens_a) as i32]);

    // One GDN call over `rows` rows from chunk row `first`.
    let gdn = |sess: &Session,
               layer: usize,
               ws: &DeviceBuffer,
               out: &DeviceBuffer,
               first: usize,
               rows: i32,
               starts: DevicePtr,
               stream: OnecatStream| {
        let at = |buf: &DeviceBuffer, width: usize| {
            DeviceMutPtr::from_buf_offset(buf, first * width * 2).as_mut_ptr()
        };
        let state = &pool.layers[layer];
        ops_ssm::gdn_forward(
            sess,
            &OnecatGdnStepDesc {
                qkv: at(&d_qkv, qkv),
                z: at(&d_z, v),
                b: at(&d_b, heads),
                a: at(&d_a, heads),
                conv_weight: conv_weight.as_ptr(),
                conv_bias: std::ptr::null(),
                a_log: a_log.as_ptr(),
                dt_bias: dt_bias.as_ptr(),
                norm_weight: norm_weight.as_ptr(),
                conv_state: state.conv_state.as_mut_ptr(),
                ssm_state: state.ssm_state.as_mut_ptr(),
                state_slots: d_slot.as_ptr().cast(),
                out_state_slots: std::ptr::null(),
                query_start_loc: starts.as_typed_ptr::<i32>(),
                output: at(out, v),
                workspace: ws.as_mut_ptr(),
                workspace_bytes: WORKSPACE,
                num_seqs: 1,
                num_tokens: rows,
                num_k_heads: pool.k_heads_local,
                num_v_heads: pool.v_heads_local,
                k_head_dim: pool.k_head_dim,
                v_head_dim: pool.v_head_dim,
                conv_kernel: pool.conv_kernel,
                rms_eps: 1e-6,
                dt_bias_fp32: true,
                gemma_norm: false,
            },
            stream,
        )
    };

    let ws_main = sess.alloc_zeroed(WORKSPACE, stream).unwrap();
    let outputs = || -> Vec<DeviceBuffer> {
        (0..LAYERS)
            .map(|_| sess.alloc_zeroed(n * v * 2, stream).unwrap())
            .collect()
    };
    // Every run starts from the same state: all slots zero, then 64 rows in the active slot.
    let restart = |out: &[DeviceBuffer]| {
        for (layer, state) in pool.layers.iter().enumerate() {
            for buf in [&state.conv_state, &state.ssm_state] {
                ops_mem::memset_async(DeviceMutPtr::from_buf(buf), 0, buf.len(), stream).unwrap();
            }
            let starts = DevicePtr::from_buf(&q_first);
            gdn(&sess, layer, &ws_main, &out[layer], 0, 64, starts, stream).unwrap();
        }
    };
    let read = |ptr: DevicePtr, bytes: usize| -> Vec<u8> {
        let mut host = vec![0u8; bytes];
        ops_mem::memcpy_d2h_slice_async(&mut host, ptr, stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
        host
    };
    // State of one logical slot in every layer.
    let states = |logical: i32| -> Vec<Vec<u8>> {
        let s = pool.map_logical_slots_to_phys(&[logical]).unwrap()[0] as usize;
        pool.layers
            .iter()
            .flat_map(|l| {
                [
                    (&l.conv_state, pool.conv_slot_bytes),
                    (&l.ssm_state, pool.ssm_slot_bytes),
                ]
                .map(|(buf, bytes)| read(DevicePtr::from_buf_offset(buf, s * bytes), bytes))
            })
            .collect()
    };
    let rows_of = |out: &[DeviceBuffer]| -> Vec<Vec<u8>> {
        out.iter()
            .map(|o| read(DevicePtr::from_buf(o), n * v * 2))
            .collect()
    };
    let copy = |layer: usize, s: &SplitSave, stream: OnecatStream| {
        let (src, dst) = s.physical;
        pool.copy_layer_slot(layer, src, dst, stream)
    };

    // The single pass that saves after `rows` rows.
    let single = |rows: i32| {
        let out = outputs();
        restart(&out);
        let mut plan = SplitSavePlan::alloc(&sess, stream).unwrap();
        plan.set(&pool, [0, prefix], rows, n as i32, stream)
            .unwrap();
        let save = plan.take();
        for (layer, o) in out.iter().enumerate() {
            SplitSave::run(
                save.as_ref(),
                n as i32,
                DevicePtr::from_buf(&q_whole),
                |first, rows, starts| {
                    let first = first as usize;
                    gdn(&sess, layer, &ws_main, o, first, rows, starts, stream)
                },
                |s| copy(layer, s, stream),
            )
            .unwrap();
        }
        (states(prefix), states(0), rows_of(&out))
    };
    let reference = single(saved_after);

    // The split: half B makes the save, on its own stream and with its own query starts.
    let home = PartnerHome::new(PrefillPartner::new(Session::new(0).unwrap(), None).unwrap());
    let sync = SplitSync::new(home.lease().unwrap(), LAYERS).unwrap();
    let stream_b = sync.stream_b();
    let ws_b = sync.sess_b().alloc_zeroed(WORKSPACE, stream_b).unwrap();
    let out = outputs();
    restart(&out);
    let mut pending = plan_split(&prefill_step(n, 0), n, n);
    let (rows_b, tokens_b) = save_rows(&mut pending, saved_after, n as i32);
    assert_eq!((rows_b, tokens_b), (162, 172));
    let mut plan = SplitSavePlan::alloc(&sess, stream).unwrap();
    plan.set(&pool, [0, prefix], rows_b, tokens_b, stream)
        .unwrap();
    let save = plan.take();
    sync.fork(stream).unwrap();
    let mut pacer = LayerCancelPacer::new(None, n as i32);
    let completed = sync
        .issue_then_join(stream, || {
            sync.run_layers(
                LAYERS,
                &mut pacer,
                stream,
                |layer, after_attention| {
                    let starts = DevicePtr::from_buf(&q_a);
                    let rows = tokens_a as i32;
                    gdn(&sess, layer, &ws_main, &out[layer], 0, rows, starts, stream)?;
                    after_attention()
                },
                |layer| {
                    SplitSave::run(
                        save.as_ref(),
                        tokens_b,
                        DevicePtr::from_buf(&q_b),
                        |first, rows, starts| {
                            let first = tokens_a + first as usize;
                            let sess_b = sync.sess_b();
                            gdn(
                                sess_b,
                                layer,
                                &ws_b,
                                &out[layer],
                                first,
                                rows,
                                starts,
                                stream_b,
                            )
                        },
                        |s| copy(layer, s, stream_b),
                    )
                },
            )
        })
        .unwrap();
    assert!(completed, "no cancel");
    let split = (states(prefix), states(0), rows_of(&out));

    assert!(split.0 == reference.0, "saved state");
    assert!(split.1 == reference.1, "state at the end");
    assert!(split.2 == reference.2, "output rows");
    // The comparison can tell the rows apart: the save is neither the end nor one row off.
    assert!(
        reference.0 != reference.1,
        "the save is taken before the end"
    );
    assert!(single(saved_after + 1).0 != reference.0, "one row later");
}
