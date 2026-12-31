// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the step of a last stage with a drafter behind a prefix hit: `execute_pp_rank_step`
// runs a mock stage that records the calls it gets. The drafter's window has to be restored with
// the state snapshot before the forward, and saved after the drafter has taken the step's context,
// which is after the state itself is saved (saving the state forgets the window of its slot). With
// a host tier, a snapshot is a state and a window: one slot is saved, demoted to host memory and
// promoted again in consecutive frames.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Barrier, Mutex};

use anyhow::{Result, anyhow, bail};
use onecat_kv::{StateL2DemoteOp, StateL2PromoteOp};
use onecat_models::glm5::glm_spec_profile;
use onecat_models::{
    DraftTicket, GraphCaptureDims, ModelRunner, PipelineStage, SpecProfile, StageSpeculator,
    StepInput,
};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr,
    OnecatStream, Session,
};
use onecat_plan::fixtures::glm_config;
use onecat_plan::{PdRole, PrefixStateBudget, PrefixStateKind, test_env};
use onecat_weights::SharedHostTensors;

use super::stage_step::execute_pp_rank_step;
use super::stage_transport::StageTransport;
use super::stage_worker::{PinnedI32Buf, StageAsyncState, StageSamplerBufs};
use super::wire::{STEP_MODE_PREFILL_CTX_ONLY, STEP_MODE_PREFILL_SPEC};
use super::wire_codec::{PpStepWire, PpWireFrame, PrefixControlDelta};
use super::wire_ext::StateTierOps;
use crate::engine::host_state_slab::HostStateSlab;
use crate::engine::prefix_state_reuse_tests::pp_plan;

const DRAFTS: usize = 7;
/// The snapshot a hit resumes from, the sequence's state slot and the snapshot the step takes.
const HIT: (i32, i32) = (10, 0);
const SAVE: (i32, i32) = (0, 11);
/// A snapshot of the mock stage: which step wrote its state and which its drafter window.
type Snapshot = [u8; 2];

/// A first and last stage with a drafter that does nothing but record what it is asked to do.
struct RecordingStage {
    profile: SpecProfile,
    calls: Mutex<Vec<String>>,
    /// The step that runs, which its saves are stamped with.
    step: u8,
    snapshots: Mutex<HashMap<usize, Snapshot>>,
}

impl RecordingStage {
    fn snapshot(&self, slot: usize) -> Snapshot {
        self.snapshots
            .lock()
            .ok()
            .and_then(|s| s.get(&slot).copied())
            .unwrap_or_default()
    }

    fn set_snapshot(&self, slot: usize, snapshot: Snapshot) {
        if let Ok(mut snapshots) = self.snapshots.lock() {
            snapshots.insert(slot, snapshot);
        }
    }

    fn record(&self, call: impl Into<String>) {
        if let Ok(mut calls) = self.calls.lock() {
            calls.push(call.into());
        }
    }
}

impl ModelRunner for RecordingStage {
    fn prepare_step(&mut self, _: &Session, _: &StepInput, _: OnecatStream) -> Result<()> {
        self.record("prepare_step");
        Ok(())
    }
    fn forward_prepared(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: GraphCaptureDims,
        _: Option<&[i32]>,
        _: OnecatStream,
    ) -> Result<*const c_void> {
        self.record("forward");
        Ok(std::ptr::null())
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
        self.record("sample");
        Ok(())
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
    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], _: OnecatStream) -> Result<()> {
        self.record(format!("restore_state {copies:?}"));
        Ok(())
    }
    fn save_gdn_states(&mut self, copies: &[(i32, i32)], _: OnecatStream) -> Result<()> {
        self.record(format!("save_state {copies:?}"));
        // The state alone: the window of the slot is forgotten until the drafter saves one.
        for &(_, prefix) in copies {
            self.set_snapshot(prefix as usize, [self.step, 0]);
        }
        Ok(())
    }
    fn num_gdn_prefix_slots(&self) -> usize {
        2
    }
    fn gdn_host_bytes_per_slot(&self) -> usize {
        size_of::<Snapshot>()
    }
    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst: HostMutPtr,
        _: OnecatStream,
        _: &Event,
    ) -> Result<usize> {
        self.record(format!("demote {slot}"));
        dst.copy_from_slice(&self.snapshot(slot));
        Ok(size_of::<Snapshot>())
    }
    fn prefetch_gdn_slot_from_host_async(
        &self,
        src: HostPtr,
        slot: usize,
        _: OnecatStream,
        _: &Event,
    ) -> Result<usize> {
        self.record(format!("promote {slot}"));
        let mut snapshot = Snapshot::default();
        snapshot.copy_from_slice(src.as_slice(size_of::<Snapshot>()));
        self.set_snapshot(slot, snapshot);
        Ok(size_of::<Snapshot>())
    }
    fn draft_prefix_sync(
        &mut self,
        _: &StepInput,
        copies: &[(i32, i32)],
        restore: bool,
        _: OnecatStream,
    ) -> Result<()> {
        let what = if restore { "restore" } else { "save" };
        self.record(format!("{what}_window {copies:?}"));
        if !restore {
            for &(_, prefix) in copies {
                let prefix = prefix as usize;
                let [state, _] = self.snapshot(prefix);
                self.set_snapshot(prefix, [state, self.step]);
            }
        }
        Ok(())
    }
}

impl PipelineStage for RecordingStage {
    fn is_first_stage(&self) -> bool {
        true
    }
    fn is_last_stage(&self) -> bool {
        true
    }
    fn stage_layers(&self) -> Range<usize> {
        0..1
    }
    fn handover_recv_bytes_per_token(&self) -> usize {
        0
    }
    fn handover_send_nbytes(&self, _: i32) -> usize {
        0
    }
    fn handover_ingress(&self) -> (DeviceMutPtr, usize) {
        (DeviceMutPtr::null(), 0)
    }
    fn handover_egress(&self) -> (DevicePtr, usize) {
        (DevicePtr::null(), 0)
    }
    fn speculator(&mut self) -> Option<&mut dyn StageSpeculator> {
        Some(self)
    }
    fn speculator_ref(&self) -> Option<&dyn StageSpeculator> {
        Some(self)
    }
}

impl StageSpeculator for RecordingStage {
    fn has_draft(&self) -> bool {
        true
    }
    fn spec_profile(&self) -> &SpecProfile {
        &self.profile
    }
    fn verify_max_batch(&self) -> usize {
        1
    }
    fn has_verify_rollback_state(&self) -> bool {
        false
    }
    fn set_verify_save_rollback_state(&mut self, _: bool) {}
    fn snapshot_verify_rollback_by_slot(&self, _: &[i32], _: usize, _: OnecatStream) -> Result<()> {
        bail!("mock stage")
    }
    fn verify_commit_accept(
        &mut self,
        _: &[i32],
        _: &[i32],
        _: i32,
        _: OnecatStream,
    ) -> Result<()> {
        bail!("mock stage")
    }
    fn prepare_verify_replay(
        &mut self,
        _: &Session,
        _: &StepInput,
        _: usize,
        _: usize,
        _: OnecatStream,
    ) -> Result<()> {
        bail!("mock stage")
    }
    fn prepare_verify_capture(
        &mut self,
        _: &Session,
        _: usize,
        _: usize,
        _: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        bail!("mock stage")
    }
    fn end_verify_capture(&mut self) {}
    fn verify_tokens_buf(&self) -> Option<&DeviceBuffer> {
        None
    }
    fn materialize_verify_logits_fp16(&self, _: &Session, _: i32, _: OnecatStream) -> Result<()> {
        bail!("mock stage")
    }
    fn load_draft(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: &Path,
        _: usize,
        _: &Arc<SharedHostTensors>,
    ) -> Result<bool> {
        bail!("mock stage")
    }
    fn capture_draft_graphs(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: &[usize],
        _: Option<&Barrier>,
        _: OnecatStream,
    ) -> Result<Vec<usize>> {
        bail!("mock stage")
    }
    fn draft_set_direct_aux_capture(&mut self, _: i32) {}
    fn draft_clear_aux_capture(&mut self) {}
    fn draft_stage_verify_ctx_meta(
        &mut self,
        _: &StepInput,
        _: usize,
        _: OnecatStream,
    ) -> Result<usize> {
        bail!("mock stage")
    }
    fn draft_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        _: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.record("prepare_context");
        Ok((
            vec![input.state_slots[0]; input.positions.len()],
            input.positions.clone(),
        ))
    }
    fn draft_wait_prev_verify_tokens(&self, _: OnecatStream) -> Result<()> {
        Ok(())
    }
    fn draft_record_verify_done(&self, _: OnecatStream) -> Result<()> {
        bail!("mock stage")
    }
    fn draft_launch_staged_ctx_commit(
        &self,
        _: &Session,
        _: Option<&Comm>,
        _: usize,
        _: OnecatStream,
    ) -> Result<()> {
        bail!("mock stage")
    }
    fn draft_commit_context(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: &[i32],
        _: &[i32],
        _: OnecatStream,
    ) -> Result<()> {
        self.record("commit_context");
        Ok(())
    }
    fn draft_enqueue_greedy(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: Option<&DeviceBuffer>,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        bail!("mock stage")
    }
    fn draft_enqueue(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: &[i32],
        _: &[i32],
        _: &[i32],
        _: usize,
        _: OnecatStream,
        _: Option<&Event>,
    ) -> Result<Option<DraftTicket>> {
        bail!("mock stage")
    }
    fn draft_block(
        &mut self,
        _: &Session,
        _: Option<&Comm>,
        _: &[i32],
        _: &[i32],
        _: &[i32],
        _: OnecatStream,
    ) -> Result<Vec<i32>> {
        self.record("draft");
        Ok(vec![0; DRAFTS])
    }
}

/// A prefill step of three tokens behind a hit that also takes a snapshot.
fn hit_frame(mode: u8) -> PpWireFrame {
    let mut step = PpStepWire::empty_flush();
    step.input.token_ids = vec![1, 2, 3];
    step.input.positions = vec![64, 65, 66];
    step.input.state_slots = vec![HIT.1];
    step.input.seq_lens = vec![67];
    step.input.query_start_loc = vec![0, 3];
    step.input.logit_token_indices = vec![2];
    step.input.num_seqs = 1;
    step.input.num_tokens = 3;
    step.input.max_q_len = 3;
    step.input.max_kv_len = 67;
    step.input.is_pure_decode = false;
    step.restore_state_copies = vec![HIT];
    step.save_state_copies = vec![SAVE];
    PpWireFrame {
        step,
        mode,
        micro_batch_id: 0,
        commit_slots: Vec::new(),
        commit_accept_idx: Vec::new(),
        kv_copy_src: Vec::new(),
        kv_copy_dst: Vec::new(),
        prefix_deltas: Vec::new(),
    }
}

/// A stage and what the step function keeps for it between frames.
struct Rig {
    stage: RecordingStage,
    transport: StageTransport,
    graph_cache: GraphCache,
    sampler: StageSamplerBufs,
    async_state: StageAsyncState,
    slab: Option<HostStateSlab>,
    lockstep_gen: u64,
}

impl Rig {
    fn new(sess: &Session) -> Result<Self> {
        let stream = sess.compute_stream();
        let stage = RecordingStage {
            profile: glm_spec_profile(DRAFTS)?,
            calls: Mutex::new(Vec::new()),
            step: 0,
            snapshots: Mutex::new(HashMap::new()),
        };
        Ok(Self {
            transport: StageTransport::new(sess, &stage, 0, 1, 0, 1)?,
            graph_cache: GraphCache::new(sess)?,
            sampler: StageSamplerBufs {
                d_out_tokens: sess.alloc_zeroed(64 * 4, stream)?,
                h_out_tokens: PinnedI32Buf::new_zeroed(64)?,
            },
            async_state: StageAsyncState::new(sess, false)?,
            slab: None,
            lockstep_gen: 0,
            stage,
        })
    }

    /// A rig whose rank has a host tier for two snapshots.
    fn with_host_tier(sess: &Session) -> Result<Self> {
        let mut rig = Self::new(sess)?;
        let bytes = size_of::<Snapshot>();
        let mut plan = pp_plan(PdRole::Colocated);
        plan.prefix_state = PrefixStateBudget {
            kind: PrefixStateKind::Recurrent,
            host_bytes_per_slot: bytes as u64,
            l2_host_slots: 2,
            l2_host_bytes_per_rank: 2 * bytes as u64,
            ..PrefixStateBudget::default()
        };
        rig.slab = HostStateSlab::alloc_prepinned(
            sess,
            0,
            &plan,
            &glm_config()?,
            &mut rig.stage,
            sess.compute_stream(),
        )?;
        Ok(rig)
    }

    /// The calls the stage gets for `frame`.
    fn calls_of(&mut self, sess: &Session, frame: &PpWireFrame) -> Result<Vec<String>> {
        let stream = sess.compute_stream();
        execute_pp_rank_step(
            0,
            1,
            sess,
            None,
            &mut self.stage,
            &self.transport,
            &self.graph_cache,
            &mut self.sampler,
            &mut self.slab,
            &mut self.async_state,
            &Barrier::new(1),
            &AtomicBool::new(true),
            &AtomicU64::new(0),
            &mut self.lockstep_gen,
            0,
            None,
            None,
            None,
            frame,
            128,
            stream,
            None,
        )?;
        onecat_ops::stream_sync(stream)?;
        Ok(std::mem::take(
            &mut *self
                .stage
                .calls
                .lock()
                .map_err(|_| anyhow!("calls poisoned"))?,
        ))
    }
}

#[test]
#[ignore = "needs a card (GLM5_TEST_GPU)"]
fn a_hit_restores_the_drafter_window_and_the_step_saves_it_after_the_state() -> Result<()> {
    let sess = Session::new(test_env::gpu_device()?)?;
    sess.bind_thread()?;
    let before = [
        "prepare_step".to_string(),
        "prepare_context".to_string(),
        format!("restore_state {:?}", [HIT]),
        format!("restore_window {:?}", [HIT]),
        "forward".to_string(),
        format!("save_state {:?}", [SAVE]),
    ];
    let commit = [
        "commit_context".to_string(),
        format!("save_window {:?}", [SAVE]),
    ];

    let want: Vec<String> = before
        .iter()
        .cloned()
        .chain(["sample".to_string()])
        .chain(commit.iter().cloned())
        .chain(["draft".to_string()])
        .collect();
    let frame = hit_frame(STEP_MODE_PREFILL_SPEC);
    assert_eq!(Rig::new(&sess)?.calls_of(&sess, &frame)?, want);

    let want: Vec<String> = before.iter().chain(&commit).cloned().collect();
    let frame = hit_frame(STEP_MODE_PREFILL_CTX_ONLY);
    assert_eq!(Rig::new(&sess)?.calls_of(&sess, &frame)?, want);
    Ok(())
}

/// A step of the host tier: demotions and promotions as `(L1 slot, L2 slot)`, the snapshot the step
/// resumes from and the one it takes.
fn tier_frame(
    demotes: &[(usize, usize)],
    promotes: &[(usize, usize)],
    restore: Option<(i32, i32)>,
    save: Option<(i32, i32)>,
) -> PpWireFrame {
    let mut frame = hit_frame(STEP_MODE_PREFILL_SPEC);
    frame.step.restore_state_copies = restore.into_iter().collect();
    frame.step.save_state_copies = save.into_iter().collect();
    let demotes = demotes
        .iter()
        .map(|&(src_l1_slot, l2_state_slot)| StateL2DemoteOp {
            block_hash: 1,
            src_l1_slot,
            l2_state_slot,
            ahead: false,
        })
        .collect();
    let promotes = promotes
        .iter()
        .map(|&(l2_state_slot, dst_l1_slot)| StateL2PromoteOp {
            block_hash: 1,
            l2_state_slot,
            dst_l1_slot,
        })
        .collect();
    frame.prefix_deltas = vec![PrefixControlDelta::StateTier(StateTierOps {
        demotes,
        promotes,
    })];
    frame
}

#[test]
#[ignore = "needs a card (GLM5_TEST_GPU)"]
fn a_snapshot_slot_is_saved_demoted_and_promoted_in_consecutive_frames() -> Result<()> {
    let sess = Session::new(test_env::gpu_device()?)?;
    sess.bind_thread()?;
    let mut rig = Rig::with_host_tier(&sess)?;
    assert!(rig.slab.is_some(), "no host tier");
    let slot = SAVE.1 as usize;
    let mut run = |step: u8, frame: PpWireFrame| {
        rig.stage.step = step;
        let calls = rig.calls_of(&sess, &frame)?;
        anyhow::Ok((calls, rig.stage.snapshot(slot)))
    };

    // Step 1 takes the snapshot: its state, then its window.
    let (_, held) = run(1, tier_frame(&[], &[], None, Some(SAVE)))?;
    assert_eq!(held, [1, 1]);
    // Step 2 demotes it before it writes the slot anew.
    let (calls, held) = run(2, tier_frame(&[(slot, 0)], &[], None, Some(SAVE)))?;
    assert_eq!(held, [2, 2]);
    let at = |calls: &[String], call: &str| calls.iter().position(|c| c.starts_with(call));
    assert!(at(&calls, "demote") < at(&calls, "save_state"), "{calls:?}");
    // Step 3 demotes the second snapshot, brings the first one back into the same slot and
    // resumes from it: the window comes with the state, behind both copies.
    let resume = Some((SAVE.1, HIT.1));
    let (calls, held) = run(3, tier_frame(&[(slot, 1)], &[(0, slot)], resume, None))?;
    assert_eq!(held, [1, 1], "{calls:?}");
    let order = [
        "demote",
        "promote",
        "restore_state",
        "restore_window",
        "forward",
    ];
    let seen: Vec<Option<usize>> = order.iter().map(|call| at(&calls, call)).collect();
    assert!(
        seen.iter().all(Option::is_some) && seen.is_sorted(),
        "{calls:?}"
    );
    // Step 4 gets what step 3 demoted before it overwrote the slot.
    let (_, held) = run(4, tier_frame(&[], &[(1, slot)], resume, None))?;
    assert_eq!(held, [2, 2]);
    Ok(())
}
