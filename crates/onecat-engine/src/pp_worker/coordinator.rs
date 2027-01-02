// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Stage 0 Pipeline-Parallel Coordinator Client & Cluster Handshake.

use std::collections::VecDeque;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_ops::ONECAT_NCCL_ID_BYTES;
use onecat_ops::comm as ops_comm;
use onecat_ops::host::{CpuDmaLatencyGuard, set_tcp_busy_poll};
use onecat_plan::{
    EngineConfig, ModelConfig, SM70ExecutionPlan, STAGING_BLOCKS_PER_SLOT, StageLayout,
    draft_staging_slots,
};
use tracing::info;

use crate::engine::StartupBreakdown;

use super::adaptive_verify::SpecSlotState;
use super::block_table_sync::SlotBlockTableSync;
use super::cluster_boot::{SchedulerLimits, collect_cluster_reports, scheduler_limits};
use super::cluster_failure::ClusterFailure;
use super::frame_maintenance::FrameMaintenance;
use super::ib_gate::{PpGateInit, encode_gate_addr};
use super::pd_ctrl::PdClusterTransport;
use super::radix_sync::{DistributedRadixTracker, largest_micro_batch};
use super::stage_worker::LocalPpStagePool;
use super::suffix_draft::{HybridSuffixDrafter, HybridSuffixStats};
use super::verify_policy::{SpecRuntime, cluster_spec_profile, spec_mtp_steps};
use super::wire::{
    PpStepWire, PpWireFrame, StageStepReply, TAG_CLUSTER_READY, TAG_HELLO, TAG_NCCL_INIT,
    TAG_SHUTDOWN, TAG_STEP, WireReader, WireWriter, parse_master_port, read_frame, write_frame,
};

#[derive(Debug, Clone)]
pub(super) struct InFlightSeq {
    pub(super) slot: i32,
    pub(super) pos: i32,
    pub(super) tok: i32,
    pub(super) seed: u64,
}

#[derive(Debug, Clone)]
pub(super) struct InFlightMb {
    pub(super) micro_batch_id: u32,
    pub(super) verify_k: usize,
    pub(super) seqs: Vec<InFlightSeq>,
}

pub(crate) struct PpClusterGeometry {
    pub(crate) limits: SchedulerLimits,
    pub(crate) usable_kv_blocks: usize,
    pub(crate) usable_gdn_slots: usize,
    pub(crate) num_prefix_slots: usize,
    pub(crate) l2_state_slots: usize,
    pub(crate) captured_buckets: Vec<usize>,
    pub(crate) graph_max_kv_len: i32,
    pub(crate) has_vision_tower: bool,
    pub(crate) pd_transport: Option<Arc<PdClusterTransport>>,
}

pub(crate) struct PpCoordinator {
    pub(super) stage0_pool: LocalPpStagePool,
    pub(super) peer_streams: Vec<TcpStream>, // ordered [stage 1, stage 2, ..., stage pp_size - 1]
    pub(super) pp_size: usize,
    pub(super) dcp_size: usize,
    pub(super) vocab_size: usize,
    pub(super) block_size: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    /// Speculation of the cluster; `Some` exactly when PP speculation is enabled.
    pub(super) spec: Option<SpecRuntime>,
    pub(crate) spec_dynamic: bool,
    pub(super) uses_looped_pp: bool,
    pub(super) loop_b_pending: bool,
    pub(crate) interactive_pp: bool,
    pub(crate) prices: super::round_prices::RoundPrices,
    pub(super) staging_base: i32,
    pub(super) staging_per_slot: usize,
    pub(super) spec_slots: Vec<SpecSlotState>,
    pub(super) in_flight: VecDeque<InFlightMb>,
    /// Micro-batch ids of the prefill frames without a reply yet, oldest first.
    pub(super) in_flight_prefill_replies: VecDeque<u32>,
    pub(super) in_flight_prefill_slots: Vec<i32>,
    pub(super) maintenance: FrameMaintenance,
    pub(super) radix_tracker: DistributedRadixTracker,
    pub(super) bt_tx_sync: SlotBlockTableSync,
    pub(super) suffix_drafter: HybridSuffixDrafter,
    pub(super) spec_rounds: u64,
    pub(super) spec_accepted_tokens: u64,
    pub(super) failure: ClusterFailure,
    _dma_latency_guard: CpuDmaLatencyGuard,
    shutdown_sent: bool,
}

/// Checks a downstream stage's HELLO against the layout this process plans with: the stage must
/// be one of the layout's downstream stages and report that stage's width and the same stage count.
fn check_peer_hello(
    layout: &StageLayout,
    peer_stage: usize,
    peer_tp: usize,
    peer_pp: usize,
) -> Result<()> {
    let pp_size = layout.num_stages();
    if peer_stage == 0 || peer_stage >= pp_size || peer_pp != pp_size {
        bail!(
            "stage={peer_stage} pp={peer_pp} (expected 1..{} / {pp_size})",
            pp_size - 1
        );
    }
    let expected = layout.width(peer_stage)?;
    if peer_tp != expected {
        bail!("TP mismatch from stage {peer_stage}: got tp={peer_tp}, expected {expected}");
    }
    Ok(())
}

impl PpCoordinator {
    pub(crate) fn start(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
    ) -> Result<(Self, StartupBreakdown, PpClusterGeometry)> {
        let t_total = Instant::now();
        let t_boot = Instant::now();
        let pp_size = config.pp_size();
        if pp_size < 2 || config.pp_stage() != 0 {
            bail!(
                "PpCoordinator requires pp_size >= 2 and pp_stage == 0 (got {}/{})",
                config.pp_stage(),
                pp_size
            );
        }

        let dma_latency_guard = CpuDmaLatencyGuard::acquire_zero_latency();
        let bind_port = parse_master_port(config.pp_master.as_deref())?;
        let bind_addr = format!("0.0.0.0:{bind_port}");
        let listener = TcpListener::bind(&bind_addr)
            .with_context(|| format!("Stage 0 failed to bind PP master TCP socket {bind_addr}"))?;
        let pd_listener = if plan.scheduler.pd_role.is_disaggregated() {
            Some(PdClusterTransport::bind_listener(
                config.pp_master.as_deref(),
            )?)
        } else {
            None
        };
        info!(
            bind_addr = %bind_addr,
            pp_size,
            tp_size = config.tp_size(),
            pm_qos_c0 = dma_latency_guard.is_active(),
            "PP Stage 0 listening for downstream stages 1..{}",
            pp_size - 1
        );

        let num_links = model_cfg.family.pp_link_count(pp_size);
        let mut link_uids = Vec::with_capacity(num_links);
        let mut link_uids_wire = Vec::with_capacity(num_links * ONECAT_NCCL_ID_BYTES);
        for _ in 0..num_links {
            let uid = ops_comm::get_nccl_unique_id()?;
            link_uids_wire.extend_from_slice(&uid);
            link_uids.push(uid);
        }

        let uses_looped_pp = model_cfg.family.uses_looped_pp();
        let mut peers: Vec<Option<TcpStream>> = (0..pp_size).map(|_| None).collect();
        let mut peer_gate_addrs: Vec<Option<SocketAddr>> = vec![None; pp_size];
        let mut connected = 0usize;
        while connected < pp_size - 1 {
            let (mut sock, addr) = listener.accept()?;
            let _ = sock.set_nodelay(true);
            let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
            let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
            let (tag, payload) = read_frame(&mut sock)?;
            if tag != TAG_HELLO {
                bail!("unexpected handshake tag {tag} from {addr}");
            }
            let mut r = WireReader::new(&payload);
            let peer_stage = r.u32()? as usize;
            let peer_tp = r.u32()? as usize;
            let peer_pp = r.u32()? as usize;
            let peer_gate_port = if r.remaining() >= 4 {
                u16::try_from(r.u32()?).with_context(|| {
                    format!("invalid PP IB gate port from stage {peer_stage} ({addr})")
                })?
            } else {
                0
            };
            check_peer_hello(&config.stage_layout, peer_stage, peer_tp, peer_pp)
                .with_context(|| format!("invalid PP peer hello from {addr}"))?;
            if peers[peer_stage].is_some() {
                bail!("duplicate connection for PP stage {peer_stage} from {addr}");
            }
            if !uses_looped_pp && peer_gate_port != 0 {
                peer_gate_addrs[peer_stage] = Some(SocketAddr::new(addr.ip(), peer_gate_port));
            }
            info!(peer_stage, %addr, peer_gate_port, "PP stage connected");
            peers[peer_stage] = Some(sock);
            connected += 1;
        }

        let mut peer_streams = Vec::with_capacity(pp_size.saturating_sub(1));
        for (s, peer) in peers.iter_mut().enumerate().take(pp_size).skip(1) {
            let sock = peer
                .take()
                .ok_or_else(|| anyhow::anyhow!("missing TCP connection for PP stage {s}"))?;
            peer_streams.push(sock);
        }

        // Broadcast per-link IB NCCL unique IDs + optional downstream send-gate address.
        for (idx, sock) in peer_streams.iter_mut().enumerate() {
            let stage_id = idx + 1;
            if let Some(gate_addr) = peer_gate_addrs.get(stage_id + 1).copied().flatten() {
                let mut payload = Vec::with_capacity(link_uids_wire.len() + 20);
                payload.extend_from_slice(&link_uids_wire);
                encode_gate_addr(gate_addr, &mut payload);
                write_frame(sock, TAG_NCCL_INIT, &payload)?;
            } else {
                write_frame(sock, TAG_NCCL_INIT, &link_uids_wire)?;
            }
        }

        // Start Stage 0's local pool (runs per-link IB NCCL init + .1cw load + CUDA Graph
        // capture in parallel with Stages 1..PP-1!).
        let stage0_gate = PpGateInit {
            recv_listener: None,
            next_stage_addr: peer_gate_addrs.get(1).copied().flatten(),
        };
        let mut stage0_pool =
            LocalPpStagePool::start(config, model_cfg, plan, &link_uids, stage0_gate, t_boot)?;

        // Collect StageReadyReport from Stages 1..PP-1.
        let all_reports = collect_cluster_reports(
            stage0_pool.report.clone(),
            &mut peer_streams,
            plan.pp_stages.as_ref(),
            model_cfg.num_hidden_layers,
        )?;

        let limits = scheduler_limits(&all_reports).context("no stage reported ready")?;
        let max_concurrency = limits.max_concurrency;
        let raw_usable_kv_blocks = all_reports
            .iter()
            .map(|r| r.usable_kv_blocks)
            .min()
            .unwrap_or(16);
        let usable_gdn_slots = all_reports
            .iter()
            .map(|r| r.usable_gdn_slots)
            .min()
            .unwrap_or(max_concurrency);
        let num_prefix_slots = all_reports
            .iter()
            .map(|r| r.num_prefix_slots)
            .min()
            .unwrap_or(0);
        let l2_state_slots = all_reports
            .iter()
            .map(|r| r.l2_state_slots)
            .min()
            .unwrap_or(0);
        let graph_max_kv_len = all_reports
            .iter()
            .map(|r| r.graph_max_kv_len)
            .min()
            .unwrap_or(16384);

        // Intersect captured CUDA Graph buckets & verify shapes across all stages so every node agrees!
        let mut captured_buckets = all_reports[0].captured_buckets.clone();
        for rep in &all_reports[1..] {
            captured_buckets.retain(|b| rep.captured_buckets.contains(b));
        }
        let mut captured_verify_shapes = all_reports[0].captured_verify_shapes.clone();
        for rep in &all_reports[1..] {
            captured_verify_shapes.retain(|s| rep.captured_verify_shapes.contains(s));
        }

        let dcp_size = plan.dcp_size.max(1);
        let spec_profile = cluster_spec_profile(
            config.mtp_steps,
            all_reports.last().is_some_and(|r| r.has_draft),
            stage0_pool.spec_profile.as_ref(),
        )?;
        let num_spec_slots = draft_staging_slots(usable_gdn_slots.max(max_concurrency));
        let (staging_per_slot, staging_reserve) = if spec_profile.is_some() {
            let ideal = num_spec_slots * STAGING_BLOCKS_PER_SLOT;
            let fallback = num_spec_slots * dcp_size.max(2);
            if raw_usable_kv_blocks > ideal + 16 {
                (STAGING_BLOCKS_PER_SLOT, ideal)
            } else if raw_usable_kv_blocks > fallback + 16 {
                (dcp_size.max(2), fallback)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        let usable_kv_blocks =
            (raw_usable_kv_blocks.saturating_sub(staging_reserve) / dcp_size) * dcp_size;
        let staging_base = usable_kv_blocks as i32;
        let spec_profile = spec_profile.filter(|_| staging_per_slot >= 2);

        let spec_dynamic = config.spec_dynamic && spec_profile.is_some();
        let hybrid_suffix_draft = plan.scheduler.hybrid_suffix_draft && spec_profile.is_some();
        let mtp_steps = spec_mtp_steps(spec_profile.as_ref());
        if spec_profile.is_some() {
            info!(
                pp_size,
                spec_dynamic,
                hybrid_suffix_draft,
                verify_shapes = ?captured_verify_shapes,
                usable_kv_blocks,
                staging_base,
                staging_per_slot,
                staging_reserve,
                "PP speculative verification ENABLED"
            );
        }

        // Send final cluster handshake to Stages 1..PP-1.
        let mut ready_w = WireWriter::with_capacity(64);
        ready_w.u64(usable_kv_blocks as u64);
        ready_w.u32(captured_buckets.len() as u32);
        for &b in &captured_buckets {
            ready_w.u32(b as u32);
        }
        for sock in &mut peer_streams {
            write_frame(sock, TAG_CLUSTER_READY, &ready_w.buf)?;
            let _ = sock.set_read_timeout(Some(Duration::from_secs(300)));
            let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
            let _ = set_tcp_busy_poll(sock, 8_000);
        }

        let pd_transport = if let Some(pd_lis) = pd_listener {
            let stage0_xfer = stage0_pool.pd_xfer_pool().ok_or_else(|| {
                anyhow::anyhow!(
                    "Stage 0 missing PdStageXferPool in {:?} mode",
                    plan.scheduler.pd_role
                )
            })?;
            Some(PdClusterTransport::accept_stages(
                pd_lis,
                stage0_xfer,
                pp_size,
                config.tp_size(),
                dcp_size,
                plan.block_size.max(1),
                spec_profile.is_some(),
            )?)
        } else {
            None
        };

        let boot_s = all_reports.iter().map(|r| r.boot_s).fold(0.0_f64, f64::max);
        let pread_h2d_s = all_reports
            .iter()
            .map(|r| r.pread_h2d_s)
            .fold(0.0_f64, f64::max);
        let broadcast_s = all_reports
            .iter()
            .map(|r| r.broadcast_s)
            .fold(0.0_f64, f64::max);
        let repack_s = all_reports
            .iter()
            .map(|r| r.repack_s)
            .fold(0.0_f64, f64::max);
        let graph_s = all_reports
            .iter()
            .map(|r| r.graph_s)
            .fold(0.0_f64, f64::max);
        let total_file_bytes: u64 = all_reports.iter().map(|r| r.total_file_bytes).sum();
        let aggregate_gb_per_s = if pread_h2d_s > 0.0 {
            (total_file_bytes as f64) / 1e9 / pread_h2d_s
        } else {
            0.0
        };
        let total_ready_s = t_total.elapsed().as_secs_f64();

        let mut mtp_captured_buckets = if spec_profile.is_some() {
            captured_verify_shapes
                .iter()
                .map(|&(vb, vk)| vb * vk)
                .collect::<Vec<usize>>()
        } else {
            Vec::new()
        };
        mtp_captured_buckets.sort_unstable();
        mtp_captured_buckets.dedup();

        let startup = StartupBreakdown {
            boot_s,
            pread_h2d_s,
            broadcast_s,
            repack_s,
            graph_s,
            total_ready_s,
            total_file_bytes,
            aggregate_gb_per_s,
            captured_buckets: captured_buckets.clone(),
            mtp_steps,
            mtp_captured_buckets,
            kv_resident: Default::default(),
            l2_state_slots,
            lm_head_policy: plan.accel.lm_head.policy.as_str().to_string(),
            lm_head_reason: plan.accel.lm_head.reason.clone(),
        };

        let failure = ClusterFailure::default();
        failure.watch_middle_stages(&peer_streams)?;
        stage0_pool.end_steps_with(failure.clone());

        let stage0_has_vision_tower = stage0_pool.has_vision_tower;
        Ok((
            Self {
                stage0_pool,
                peer_streams,
                pp_size,
                dcp_size,
                vocab_size: model_cfg.vocab_size,
                block_size: plan.block_size.max(1),
                graph_max_kv_len,
                captured_buckets: captured_buckets.clone(),
                captured_verify_shapes,
                spec: spec_profile.map(|profile| {
                    SpecRuntime::new(profile, pp_size, uses_looped_pp, spec_dynamic)
                }),
                spec_dynamic,
                uses_looped_pp,
                loop_b_pending: false,
                interactive_pp: plan.scheduler.interactive_pp,
                prices: super::round_prices::RoundPrices::default(),
                staging_base,
                staging_per_slot,
                spec_slots: vec![SpecSlotState::default(); num_spec_slots],
                in_flight: VecDeque::new(),
                in_flight_prefill_replies: VecDeque::new(),
                in_flight_prefill_slots: Vec::new(),
                maintenance: FrameMaintenance::default(),
                radix_tracker: DistributedRadixTracker::new(plan.block_size.max(1)),
                bt_tx_sync: SlotBlockTableSync::default(),
                suffix_drafter: HybridSuffixDrafter::new(hybrid_suffix_draft, num_spec_slots),
                spec_rounds: 0,
                spec_accepted_tokens: 0,
                failure,
                _dma_latency_guard: dma_latency_guard,
                shutdown_sent: false,
            },
            startup,
            PpClusterGeometry {
                limits,
                usable_kv_blocks,
                usable_gdn_slots,
                num_prefix_slots,
                l2_state_slots,
                captured_buckets,
                graph_max_kv_len,
                has_vision_tower: stage0_has_vision_tower,
                pd_transport,
            },
        ))
    }

    /// Longest verify query per sequence of the cluster's speculator (1 without speculation).
    pub(super) fn spec_verify_k(&self) -> usize {
        self.spec
            .as_ref()
            .map_or(1, |spec| spec.profile().verify_k())
    }

    /// Largest decode batch that speculates (0 without speculation).
    pub(super) fn spec_max_concurrency(&self) -> usize {
        self.spec
            .as_ref()
            .map_or(0, |spec| spec.profile().max_concurrency())
    }

    /// Whether `verifying` sequences of a decode step can speculate: every micro-batch they are cut
    /// into has to fit one verify graph and one draft round of the speculator. The looped drafter
    /// declines a larger round on its own (it returns no drafts), so its steps are left as they are.
    pub(super) fn rounds_fit(&self, verifying: usize) -> bool {
        self.spec.as_ref().is_some_and(|spec| {
            self.uses_looped_pp
                || largest_micro_batch(verifying, self.pp_size) <= spec.profile().max_round_seqs()
        })
    }

    /// Verify query length of the next speculative round over the sequences `seq_ids` (1 without
    /// speculation).
    pub(super) fn resolve_verify_k(&self, seq_ids: &[u64]) -> usize {
        self.spec
            .as_ref()
            .map_or(1, |spec| spec.verify_k_for(seq_ids))
    }

    /// Folds a finished verify round of the sequence in `slot` into the width policy.
    pub(super) fn observe_verify_round(
        &mut self,
        slot: i32,
        accepted_tokens: usize,
        verify_k: usize,
    ) {
        if let Some(spec) = &mut self.spec {
            spec.observe(slot, accepted_tokens, verify_k);
        }
    }

    /// Folds a finished verify micro-batch of a decode step over `total_batch` sequences into the
    /// width policy; `rounds` are `(sequence id, accepted tokens)` per sequence of the micro-batch.
    pub(super) fn observe_verify_micro_batch(
        &mut self,
        total_batch: usize,
        verify_k: usize,
        rounds: &[(u64, usize)],
    ) {
        if let Some(spec) = &mut self.spec {
            spec.observe_micro_batch(total_batch, verify_k, rounds);
        }
    }

    /// A state slot starts a new sequence: drops its drafts, staged blocks and acceptance history.
    pub(super) fn reset_spec_slot(&mut self, slot: i32) {
        self.settle_parked_round(slot, None);
        if slot >= 0 && (slot as usize) < self.spec_slots.len() {
            self.spec_slots[slot as usize].clear();
        }
        if let Some(spec) = &mut self.spec {
            spec.reset_slot(slot);
        }
    }

    #[inline]
    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub(crate) fn hybrid_suffix_enabled(&self) -> bool {
        self.suffix_drafter.enabled()
    }

    #[inline]
    pub(crate) fn suffix_slot_matches_seq(&self, slot: i32, seq_id: u64) -> bool {
        self.suffix_drafter.slot_matches_seq(slot, seq_id)
    }

    pub(crate) fn seed_suffix_slot(
        &mut self,
        slot: i32,
        seq_id: u64,
        prompt: &[i32],
        generated: &[i32],
    ) {
        self.suffix_drafter
            .seed_slot(slot, seq_id, prompt, generated);
    }

    #[inline]
    pub(crate) fn hybrid_suffix_stats(&self) -> HybridSuffixStats {
        self.suffix_drafter.stats()
    }

    pub(super) fn record_suffix_step_tokens(&mut self, step: &PpStepWire, tokens: &[i32]) {
        let b = step.input.num_seqs as usize;
        for (s, &tok) in tokens.iter().enumerate().take(b) {
            let slot = step.input.state_slots[s];
            let end = step.input.query_start_loc[s + 1] as usize;
            let last_pos = if end > 0 {
                step.input.positions[end - 1]
            } else {
                0
            };
            if slot >= 0 && last_pos >= 0 {
                self.suffix_drafter
                    .append_at(slot, (last_pos as usize) + 1, &[tok]);
            }
        }
    }

    /// Stores the block a prefill drafted for `slot` as its next round's drafts, refined when the
    /// hybrid suffix index hits.
    pub(super) fn stage_initial_draft(
        &mut self,
        slot: i32,
        last_pos: i32,
        token: i32,
        block: &[i32],
    ) {
        let mut drafts = block.to_vec();
        if last_pos >= 0 {
            self.suffix_drafter
                .append_at(slot, (last_pos as usize) + 1, &[token]);
        }
        let origin = self.suffix_drafter.refine_draft(slot, &mut drafts);
        let st = &mut self.spec_slots[slot as usize];
        st.pending_drafts = Some((last_pos + 1, token, drafts));
        st.pending_draft_origin = origin;
    }

    #[inline]
    pub(super) fn record_suffix_decode_token(
        &mut self,
        step: &PpStepWire,
        orig_i: usize,
        tok: i32,
    ) {
        let slot = step.input.state_slots[orig_i];
        let pos = step.input.positions[orig_i];
        if slot >= 0 && pos >= 0 {
            self.suffix_drafter
                .append_at(slot, (pos as usize) + 1, &[tok]);
        }
    }

    /// Reads the pending initial draft block generated for `slot` at the end of prefill (used by
    /// disaggregated Prefill clusters to ship initial drafts alongside the first token). `None`
    /// when the slot has no drafts or its block is not `N` tokens wide, the width the PD wire
    /// carries.
    pub(crate) fn slot_pending_drafts<const N: usize>(&self, slot: i32) -> Option<[i32; N]> {
        if slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return None;
        }
        self.spec_slots[slot as usize].pending_wire_drafts()
    }

    /// Injects initial drafts received from a remote Prefill cluster into Decode `slot` so Decode
    /// immediately enters the first full-length CUDA-Graph verify with zero warmup step.
    pub(crate) fn inject_pd_initial_drafts(
        &mut self,
        slot: i32,
        pos: i32,
        first_token: i32,
        drafts: &[i32],
    ) {
        if self.spec.is_none() || slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return;
        }
        self.bt_tx_sync.release_slot(slot);
        self.settle_parked_round(slot, None);
        self.suffix_drafter.clear_slot(slot);
        self.spec_slots[slot as usize].start_from_remote_drafts(pos, first_token, drafts);
    }

    pub(super) fn record_radix_step(&mut self, step: &PpStepWire) {
        for delta in self.radix_tracker.observe_step(step) {
            self.maintenance.queue_delta(delta);
        }
    }

    /// Queues `ReleaseSeq` + `ReleaseSlot` deltas for a finished/cancelled/preempted PP slot,
    /// draining any in-flight micro-batch referencing `slot` and clearing its speculative state
    /// so `StageRadixReplica` and the last stage's `SlotPenaltyHistory` stay strictly isolated. A drain
    /// that fails leaves its error in `failure()`.
    pub fn release_finished_slot(&mut self, slot: i32) {
        let slot_in_flight = self
            .in_flight
            .iter()
            .any(|mb| mb.seqs.iter().any(|s| s.slot == slot));
        self.drain_unless_failed(slot_in_flight);
        self.settle_parked_round(slot, None);
        if slot >= 0 && (slot as usize) < self.spec_slots.len() {
            self.spec_slots[slot as usize].clear();
        }
        self.suffix_drafter.clear_slot(slot);
        self.bt_tx_sync.release_slot(slot);
        if let Some(delta) = self.radix_tracker.release_slot(slot) {
            self.maintenance.queue_delta(delta);
        }
        if slot >= 0 {
            self.maintenance.queue_slot_release(slot);
        }
    }

    pub fn drain_in_flight_if_any(&mut self) {
        self.drain_unless_failed(true);
    }

    /// Reads the outstanding prefill replies and, with `verify_rounds`, those of the rounds that
    /// run ahead. The loop reads the error of a failed drain from `failure()`.
    fn drain_unless_failed(&mut self, verify_rounds: bool) {
        let _ = self.run_unless_failed(|coord| {
            coord.drain_in_flight_prefill()?;
            if verify_rounds {
                coord.drain_in_flight()?;
            }
            Ok(())
        });
    }

    /// Serializes `frame` for downstream PP stages `1..P-1` using lockstep per-slot `block_table`
    /// delta compression (cutting 256K `C=32` TCP frames from 524 KB to ~120 bytes).
    pub(super) fn encode_frame_for_peers(&mut self, frame: &PpWireFrame) -> Vec<u8> {
        let bt_deltas = self
            .bt_tx_sync
            .encode_deltas(&frame.step.input, self.block_size);
        frame.encode_with_bt_deltas(bt_deltas.as_deref())
    }

    pub(super) fn dispatch_frame(&mut self, frame: Arc<PpWireFrame>) -> Result<StageStepReply> {
        let _ = self.stage0_pool.submit_local_step(Arc::clone(&frame))?;
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            if let Err(e) = write_frame(sock, TAG_STEP, &payload) {
                let _ = self.stage0_pool.collect_local_step();
                return Err(e)
                    .with_context(|| format!("failed sending TAG_STEP to PP stage {}", idx + 1));
            }
        }
        let _ = self.stage0_pool.collect_local_step()?;
        self.read_reply(frame.micro_batch_id)
    }

    pub(crate) fn shutdown(&mut self) {
        if self.shutdown_sent {
            return;
        }
        self.shutdown_sent = true;
        self.drain_in_flight_if_any();
        if self.spec_rounds > 0 {
            let avg = self.spec_accepted_tokens as f64 / self.spec_rounds as f64;
            info!(
                rounds = self.spec_rounds,
                accepted_tokens = self.spec_accepted_tokens,
                avg_accept_len = format!("{avg:.2}"),
                "PP speculative summary"
            );
            let hs = self.suffix_drafter.stats();
            if hs.is_active() {
                info!(
                    suffix_rounds = hs.suffix_rounds,
                    suffix_accept_rate =
                        format!("{:.1}%", hs.suffix_accept_rate().unwrap_or(0.0) * 100.0),
                    dspark_only_rounds = hs.dspark_only_rounds,
                    dspark_only_accept_rate = format!(
                        "{:.1}%",
                        hs.dspark_only_accept_rate().unwrap_or(0.0) * 100.0
                    ),
                    cooldown_skips = hs.cooldown_skips,
                    "DSpark5 hybrid suffix drafter summary"
                );
            }
        }
        self.failure.expect_closed_connections();
        for sock in &mut self.peer_streams {
            let _ = write_frame(sock, TAG_SHUTDOWN, &[]);
        }
        self.stage0_pool.shutdown();
    }

    /// Bounded fail-fast shutdown: write TAG_SHUTDOWN to each peer with a *per-peer* timeout
    /// derived from the total budget (so a dead peer cannot starve a live one), then return
    /// immediately. Does NOT drain in-flight frames or call `stage0_pool.shutdown()`, both of
    /// which may block indefinitely on a dead downstream stage; the caller is expected to
    /// `_exit(1)` right after so the OS reclaims VRAM and sockets.
    pub(crate) fn shutdown_with_deadline(&mut self, budget: std::time::Duration) {
        if self.shutdown_sent {
            return;
        }
        self.shutdown_sent = true;
        self.failure.expect_closed_connections();
        let start = std::time::Instant::now();
        let peers = self.peer_streams.len().max(1) as u32;
        let per_peer_cap = (budget / peers).max(std::time::Duration::from_millis(200));
        for sock in &mut self.peer_streams {
            let left = budget.saturating_sub(start.elapsed());
            if left.is_zero() {
                break;
            }
            let timeout = left.min(per_peer_cap);
            let _ = sock.set_write_timeout(Some(timeout));
            let _ = write_frame(sock, TAG_SHUTDOWN, &[]);
        }
    }
}

impl Drop for PpCoordinator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
#[path = "kv_copy_order_tests.rs"]
mod kv_copy_order_tests;

#[cfg(test)]
#[path = "state_tier_order_tests.rs"]
mod state_tier_order_tests;

#[cfg(test)]
#[path = "coordinator_sim_tests.rs"]
pub(crate) mod sim_tests;

#[cfg(test)]
#[path = "dspark_mask_seed_tests.rs"]
mod dspark_mask_seed_tests;

#[cfg(test)]
mod hello_tests {
    use super::*;

    #[test]
    fn a_peer_must_report_the_width_of_its_own_stage() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        check_peer_hello(&layout, 1, 2, 3).unwrap();
        check_peer_hello(&layout, 2, 2, 3).unwrap();
        let err = check_peer_hello(&layout, 2, 1, 3).unwrap_err().to_string();
        assert!(
            err.contains("stage 2") && err.contains("got tp=1, expected 2"),
            "{err}"
        );
        // Equal stages keep the check they always had: every peer reports the one width.
        let uniform = StageLayout::uniform(1, 3).unwrap();
        check_peer_hello(&uniform, 2, 1, 3).unwrap();
        assert!(check_peer_hello(&uniform, 1, 2, 3).is_err());
    }

    #[test]
    fn a_peer_outside_the_layout_or_with_another_stage_count_is_rejected() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        assert!(check_peer_hello(&layout, 0, 1, 3).is_err());
        assert!(check_peer_hello(&layout, 3, 2, 3).is_err());
        assert!(check_peer_hello(&layout, 1, 2, 4).is_err());
    }
}
