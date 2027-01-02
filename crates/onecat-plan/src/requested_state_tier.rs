// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The host RAM of GLM's prefix snapshots. GLM is the only family with
//! `l2_state_on_request`, and the sizes here are those of its KDA state.
//!
//! On the cards of the last stage every snapshot slot has a drafter window in pinned host RAM,
//! with or without a host tier. The tier itself exists only when `--hicache-gb` asks for it: that
//! is the budget of all ranks of the pipeline together, every checkpoint being one snapshot on
//! each of them under the same slot number.

use anyhow::{Context, Result, bail};
use tracing::info;

use crate::capacity::VramBudget;
use crate::config::EngineConfig;
use crate::glm_budget::kda_slot_bytes;
use crate::glm_tp::GlmTpDims;
use crate::model_config::{LayerKind, ModelConfig};
use crate::pp_stages::PpStagePlan;
use crate::spec_drafter::DrafterPlan;
use crate::state_pool_budget::{HostRamReading, MAX_L2_HOST_STATE_SLOTS, PrefixStateBudget};

const MIB: f64 = 1024.0 * 1024.0;

/// The bytes of one snapshot (KDA state and the drafter's window of `window` bytes a card of the
/// last stage): what the rank of this process holds of it, and all ranks.
fn snapshot_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    stages: Option<&PpStagePlan>,
    window: u64,
) -> Result<(u64, u64)> {
    let held: Vec<(usize, std::ops::Range<usize>)> = match stages {
        Some(plan) => plan
            .stages
            .iter()
            .map(|s| (s.stage, s.first_layer..s.first_layer + s.num_layers))
            .collect(),
        None => vec![(config.pp_stage(), 0..model_cfg.num_hidden_layers)],
    };
    let (mut own, mut all) = (0, 0);
    for (stage, layers) in held {
        let tp = match stages {
            Some(_) => config.for_stage(stage)?.tp_size(),
            None => config.tp_size(),
        };
        let kda_layers = model_cfg.layer_types[layers]
            .iter()
            .filter(|&&kind| kind == LayerKind::KdaAttention)
            .count() as u64;
        let heads = GlmTpDims::new(model_cfg, tp)?.kda_heads;
        let last = stage + 1 == config.stage_layout.num_stages();
        let rank = kda_layers * kda_slot_bytes(model_cfg, heads) + if last { window } else { 0 };
        all += rank * tp as u64;
        if stage == config.pp_stage() {
            own = rank;
        }
    }
    Ok((own, all))
}

/// Host RAM a requested state pool may pin. It registers its pages with CUDA, and unlike the
/// automatic pool it leaves the page cache of the weights out: they can be read again from disk.
/// An embedding held in host RAM is pinned at load, after this reading.
fn requestable_host_ram_bytes(
    ram: Option<HostRamReading>,
    has_ple_mmap: bool,
    embed_host_bytes: u64,
) -> u64 {
    ram.map_or(0, |ram| ram.cuda_pinnable_bytes(0, has_ple_mmap))
        .saturating_sub(embed_host_bytes)
}

/// `(bytes of one drafter window, cards of the last stage)`; nothing without a drafter.
fn drafter_window(drafter: Option<(&DrafterPlan, usize)>) -> Result<(u64, usize)> {
    let Some((plan, steps)) = drafter else {
        return Ok((0, 0));
    };
    let bytes = plan
        .prefix_window_bytes(1 + steps)
        .context("the drafter keeps no KV ring")?;
    Ok((bytes, plan.rank.width))
}

/// The ranks of the last stage pin `windows` bytes of drafter windows when they start. Only the
/// process of that stage holds them, so only it checks them against the RAM of its host.
fn check_drafter_windows(
    config: &EngineConfig,
    windows: u64,
    card_slots: usize,
    safe_host_ram_bytes: u64,
) -> Result<()> {
    if windows == 0 || config.pp_stage() + 1 != config.stage_layout.num_stages() {
        return Ok(());
    }
    if windows > safe_host_ram_bytes {
        bail!(
            "the drafter windows of {card_slots} prefix snapshots need {:.0} MiB of pinned host \
             RAM, only {:.0} MiB can safely be pinned (available RAM less the system reserve and \
             a host-resident embedding); free host RAM, raise --max-context (fewer snapshot \
             slots) or pass --no-prefix-cache",
            windows as f64 / MIB,
            safe_host_ram_bytes as f64 / MIB
        );
    }
    info!(
        "prefix cache: {:.0} MiB of host RAM pinned for the drafter windows of {card_slots} \
         snapshots on the cards of this stage",
        windows as f64 / MIB
    );
    Ok(())
}

/// `(slots, bytes per rank of this process)` of the host state tier for a budget of `requested_gb`.
/// No request means no tier. A budget too small for one snapshot, or larger than the host RAM
/// that can safely be pinned, is an error. `drafter` comes with its drafts per round; its runner pins
/// one window for each of the `card_slots` snapshots on a card before the tier takes anything, also
/// without a tier, and windows that do not fit that RAM are an error too.
///
/// Every process plans before any process of the pipeline pins (the stages wait for each other
/// in between), so all of them read the host RAM with nothing of the pipeline pinned yet. The tier
/// of all ranks is held against the RAM of one host, which is stricter than needed on several.
fn requested_state_pool(
    requested_gb: f32,
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    stages: Option<&PpStagePlan>,
    drafter: Option<(&DrafterPlan, usize)>,
    card_slots: usize,
    safe_host_ram_bytes: u64,
) -> Result<(usize, u64)> {
    let (window, cards) = drafter_window(drafter)?;
    let windows = (card_slots * cards) as u64 * window;
    check_drafter_windows(config, windows, card_slots, safe_host_ram_bytes)?;
    if requested_gb <= 0.0 {
        return Ok((0, 0));
    }
    let budget = (f64::from(requested_gb) * 1024.0 * MIB) as u64;
    let safe_host_ram_bytes = safe_host_ram_bytes.saturating_sub(windows);
    let (own, all) = snapshot_bytes(config, model_cfg, stages, window)?;
    let slots = budget
        .checked_div(all)
        .map_or(0, |n| (n as usize).min(MAX_L2_HOST_STATE_SLOTS));
    if slots == 0 {
        bail!(
            "--hicache-gb {requested_gb} holds no recurrent state: one snapshot takes {:.0} MiB \
             across all ranks of the pipeline",
            all as f64 / MIB
        );
    }
    let pinned = slots as u64 * all;
    if pinned > safe_host_ram_bytes {
        bail!(
            "--hicache-gb {requested_gb} needs {:.0} MiB of pinned host RAM for {slots} state \
             snapshots, only {:.0} MiB can safely be pinned (available RAM less the system \
             reserve and a host-resident embedding)",
            pinned as f64 / MIB,
            safe_host_ram_bytes as f64 / MIB
        );
    }
    Ok((slots, slots as u64 * own))
}

/// The tier of this process (see [`requested_state_pool`]) from the flags and the RAM of its host.
/// Without the prefix cache or without a slot on the cards there is no snapshot to hold.
pub(crate) fn plan_requested_state_tier(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    stages: Option<&PpStagePlan>,
    drafter: Option<(&DrafterPlan, usize)>,
    card_slots: usize,
    has_ple_mmap: bool,
    embed_host_bytes: u64,
) -> Result<(usize, u64)> {
    let requested_gb = if config.enable_prefix_cache && card_slots > 0 {
        config.host_memory.hicache_cpu_gb
    } else {
        0.0
    };
    let pinnable =
        requestable_host_ram_bytes(HostRamReading::probe(), has_ple_mmap, embed_host_bytes);
    requested_state_pool(
        requested_gb,
        config,
        model_cfg,
        stages,
        drafter,
        card_slots,
        pinnable,
    )
}

/// The snapshot slots on the cards are what the requested context leaves, so both are logged.
pub(crate) fn log_snapshot_slots(
    config: &EngineConfig,
    max_context: usize,
    prefix_state: &PrefixStateBudget,
    vram: &VramBudget,
) {
    if prefix_state.l1_gpu_slots == 0 {
        return;
    }
    info!(
        max_context,
        requested_max_context = config.max_context,
        snapshot_slots = prefix_state.l1_gpu_slots,
        kv_blocks = vram.num_kv_blocks,
        "prefix cache: snapshot slots planned after the requested context"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::glm_config;
    use crate::glm_drafter_budget_tests::drafter_cut_for;
    use crate::glm_three_stage_plan_tests::five_card_plan;
    use crate::stage_layout::StageLayout;

    const GIB: u64 = 1024 * 1024 * 1024;

    /// The config of the rank of `stage` in a pipeline with stage widths 1, 2 and 2.
    fn three_stage_config(stage: usize) -> EngineConfig {
        EngineConfig {
            stage_layout: StageLayout::parse("1,2,2").unwrap(),
            ..EngineConfig::default()
        }
        .for_stage(stage)
        .unwrap()
    }

    #[test]
    fn the_budget_holds_the_snapshots_of_all_ranks_of_the_pipeline() {
        let (model, plan) = (glm_config().unwrap(), five_card_plan(0.97));
        let pool = |stage| {
            requested_state_pool(
                2.0,
                &three_stage_config(stage),
                &model,
                Some(&plan),
                None,
                0,
                8 * GIB,
            )
            .unwrap()
        };
        let slots = pool(0).0;
        let mut pinned = 0;
        for (stage, width) in [(0, 1), (1, 2), (2, 2)] {
            let (stage_slots, bytes) = pool(stage);
            assert_eq!(stage_slots, slots, "every stage counts the same slots");
            pinned += bytes * width;
        }
        assert!(pinned <= 2 * GIB, "{pinned} bytes pinned by all ranks");
        let one = pinned / slots as u64;
        assert!(pinned + one > 2 * GIB, "room for one more snapshot is left");
    }

    #[test]
    fn a_snapshot_carries_the_drafters_window_on_the_last_stage() {
        let (model, plan) = (glm_config().unwrap(), five_card_plan(0.97));
        let drafter = drafter_cut_for(2);
        // 130 pages of 16 rows, K and V of 4 FP16 heads of 128, 5 layers, and the span.
        let window = 130 * 16 * 2 * 4 * 128 * 2 * 5 + 16;
        assert_eq!(drafter.prefix_window_bytes(7), Some(window));
        let pool = |stage, drafter, card_slots, ram| {
            let config = three_stage_config(stage);
            requested_state_pool(2.0, &config, &model, Some(&plan), drafter, card_slots, ram)
        };
        let per_slot = |stage, drafter| {
            let (slots, bytes) = pool(stage, drafter, 3, 8 * GIB).unwrap();
            (slots, bytes / slots as u64)
        };
        let with = Some((&drafter, 6));
        let mut pinned = 0;
        for (stage, width, extra) in [(0, 1, 0), (1, 2, 0), (2, 2, window)] {
            let (slots, bytes) = per_slot(stage, with);
            assert_eq!(slots, 11, "stage {stage}");
            assert_eq!(bytes, per_slot(stage, None).1 + extra, "stage {stage}");
            pinned += slots as u64 * bytes * width;
        }
        assert!(pinned <= 2 * GIB, "{pinned} bytes pinned by all ranks");
        // The windows of the snapshots on the cards are pinned before the tier.
        let on_cards = 3 * 2 * window;
        assert!(pool(0, with, 3, pinned + on_cards).is_ok());
        assert!(pool(0, with, 3, pinned + on_cards - 1).is_err());
    }

    #[test]
    fn no_request_takes_no_host_memory() {
        let (model, plan) = (glm_config().unwrap(), five_card_plan(0.97));
        let pool = requested_state_pool(
            0.0,
            &three_stage_config(0),
            &model,
            Some(&plan),
            None,
            0,
            8 * GIB,
        );
        assert_eq!(pool.unwrap(), (0, 0));
    }

    #[test]
    fn the_drafter_windows_must_fit_the_host_ram_without_a_request() {
        let (model, plan) = (glm_config().unwrap(), five_card_plan(0.97));
        let drafter = drafter_cut_for(2);
        let windows = 16 * 2 * drafter.prefix_window_bytes(7).unwrap();
        let pool = |stage, ram| {
            let config = three_stage_config(stage);
            requested_state_pool(
                0.0,
                &config,
                &model,
                Some(&plan),
                Some((&drafter, 6)),
                16,
                ram,
            )
        };
        assert_eq!(pool(2, windows).unwrap(), (0, 0));
        let short = pool(2, windows - 1).unwrap_err().to_string();
        assert!(short.contains("windows of 16 prefix snapshots"), "{short}");
        assert!(short.contains("--no-prefix-cache"), "{short}");
        // The other stages pin none of them, whatever their hosts have left.
        for stage in [0, 1] {
            assert_eq!(pool(stage, 0).unwrap(), (0, 0), "stage {stage}");
        }
    }

    #[test]
    fn a_budget_without_a_slot_or_without_the_ram_stops_the_start() {
        let (model, plan) = (glm_config().unwrap(), five_card_plan(0.97));
        let fail = |gb, ram| {
            requested_state_pool(
                gb,
                &three_stage_config(0),
                &model,
                Some(&plan),
                None,
                0,
                ram,
            )
            .unwrap_err()
            .to_string()
        };
        let small = fail(0.01, 8 * GIB);
        assert!(small.contains("holds no recurrent state"), "{small}");
        let short = fail(2.0, GIB);
        assert!(
            short.contains("only 1024 MiB can safely be pinned"),
            "{short}"
        );
    }

    /// A service with 30 GiB of RAM, 23 GiB free, an 8 MiB memlock limit and the GLM embedding
    /// in host RAM.
    #[test]
    fn a_requested_pool_does_not_count_the_memlock_limit() {
        let (model, plan) = (glm_config().unwrap(), five_card_plan(0.97));
        let ram = HostRamReading {
            total_bytes: 30 * GIB,
            available_bytes: 23 * GIB,
            memlock_limit_bytes: Some(8 * 1024 * 1024),
        };
        let embed = GIB * 118 / 100;
        let cap = requestable_host_ram_bytes(Some(ram), false, embed);
        assert_eq!(cap, 23 * GIB - 8 * GIB - embed);
        let (slots, _) = requested_state_pool(
            2.0,
            &three_stage_config(0),
            &model,
            Some(&plan),
            None,
            0,
            cap,
        )
        .unwrap();
        assert!(slots > 0);
        // The automatic pool of the other families stays as small as the limit made it.
        assert_eq!(ram.auto_state_pool_bytes(0, false), 6 * 1024 * 1024);
    }
}
