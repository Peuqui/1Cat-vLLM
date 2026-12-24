// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Strongly-Typed SGLang-Aligned Scheduler & Prefix-Cache Policy Configuration.
//
// Keeps `EngineConfig` within its strict <= 25-field structural ceiling while exposing first-class
// typed scheduling, eviction, hybrid-checkpoint, admission-watermark, and state-VRAM ratio knobs.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::prefill_halves::{split_head_rows, split_reduces_on_copy_engines};
use crate::qsa_index::QsaIndexMode;
use crate::short_prompt_chunking::ShortPromptChunking;
use crate::topology::TopologyConfig;
use crate::{ModelConfig, StageLayout};

/// Waiting-queue request ordering strategy (SGLang `--schedule-policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulePolicyKind {
    /// Longest Prefix Match (L1 > L2 warm > cold, shorter-uncached tie-breaker, anti-starvation).
    #[default]
    Lpm,
    /// Strict First-Come First-Served queue ordering (skips RadixTree LPM reordering).
    Fcfs,
}

impl SchedulePolicyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lpm => "lpm",
            Self::Fcfs => "fcfs",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lpm" | "longest_prefix_match" => Ok(Self::Lpm),
            "fcfs" | "fifo" => Ok(Self::Fcfs),
            other => bail!("invalid --schedule-policy '{other}' (expected 'lpm' or 'fcfs')"),
        }
    }
}

/// State-checkpoint eviction strategy in `UnifiedRadixCache` / `HybridPrefixCache`
/// (SGLang `--radix-eviction-policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RadixEvictionPolicyKind {
    /// FlashStates GreedyDual-Size + Aging (`state_cost`): protects long endpoints and shared forks.
    #[default]
    StateCost,
    /// Pure Least-Recently-Used within each checkpoint tier.
    Lru,
}

impl RadixEvictionPolicyKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StateCost => "state_cost",
            Self::Lru => "lru",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "state_cost" | "state-cost" | "flashstates" => Ok(Self::StateCost),
            "lru" => Ok(Self::Lru),
            other => {
                bail!("invalid --radix-eviction-policy '{other}' (expected 'state_cost' or 'lru')")
            }
        }
    }
}

/// Multi-turn recurrent/SWA checkpoint retention granularity
/// (SGLang `--hybrid-cache-checkpoints-level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridCheckpointLevelKind {
    /// Retain terminal endpoints only; aggressively demote linear-parent turns (`level 1`).
    Minimal,
    /// Retain shared forks + terminal endpoints + bounded periodic safety net (`level 2`, default).
    #[default]
    ForkEndpoint,
    /// Retain dense periodic checkpoints without automatic linear-parent demotion (`level 3`).
    Chunked,
}

impl HybridCheckpointLevelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::ForkEndpoint => "fork_endpoint",
            Self::Chunked => "chunked",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "minimal" | "1" | "level1" => Ok(Self::Minimal),
            "fork_endpoint" | "fork-endpoint" | "2" | "level2" => Ok(Self::ForkEndpoint),
            "chunked" | "3" | "level3" => Ok(Self::Chunked),
            other => bail!(
                "invalid --hybrid-checkpoints-level '{other}' (expected 'minimal', 'fork_endpoint', or 'chunked')"
            ),
        }
    }
}

/// Default share of post-headroom free VRAM allocated to hybrid/SWA prefix state snapshots (50%).
/// On DeepSeek-V4.1 PP4 V100-32GB, 50% scales cleanly to the 2,048-slot tier (~2.8–3.2 GiB/GPU)
/// while retaining ~12M–19M tokens of INT8+DCP KV cache.
pub const DEFAULT_PREFIX_STATE_VRAM_RATIO: f32 = 0.50;
pub const MIN_PREFIX_STATE_VRAM_RATIO: f32 = 0.05;
pub const MAX_PREFIX_STATE_VRAM_RATIO: f32 = 0.55;

/// Default SGLang admission conservativeness multiplier (`1.0`).
pub const DEFAULT_SCHEDULE_CONSERVATIVENESS: f32 = 1.0;
pub const MAX_SCHEDULE_CONSERVATIVENESS: f32 = 4.0;

/// Disaggregated Prefill-Decode cluster execution role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PdRole {
    /// Standard colocated serving (runs both prefill and decode locally).
    #[default]
    Colocated,
    /// Dedicated Prefill cluster (computes prompts, produces first token + drafts, exports KV over IB).
    Prefill,
    /// Dedicated Decode cluster (imports delta KV over IB, runs pure uninterrupted Decode/SpecDecode).
    Decode,
}

impl PdRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Colocated => "colocated",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "colocated" | "both" | "default" | "none" => Ok(Self::Colocated),
            "prefill" | "p" => Ok(Self::Prefill),
            "decode" | "d" => Ok(Self::Decode),
            other => {
                bail!("invalid --pd-role '{other}' (expected 'colocated', 'prefill', or 'decode')")
            }
        }
    }

    #[inline]
    pub fn is_disaggregated(self) -> bool {
        !matches!(self, Self::Colocated)
    }
}

/// Strongly-typed SGLang-aligned scheduler & unified prefix-cache configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SchedulerPolicyConfig {
    #[serde(default)]
    pub schedule_policy: SchedulePolicyKind,
    #[serde(default)]
    pub radix_eviction_policy: RadixEvictionPolicyKind,
    #[serde(default)]
    pub hybrid_checkpoints_level: HybridCheckpointLevelKind,
    #[serde(default = "default_schedule_conservativeness")]
    pub schedule_conservativeness: f32,
    #[serde(default = "default_prefix_state_vram_ratio")]
    pub prefix_state_vram_ratio: f32,
    #[serde(default)]
    pub pd_role: PdRole,
    /// Cap private lane scratch while keeping the main prefill chunk unchanged.
    #[serde(default)]
    pub compact_prefill_lane: bool,
    /// Storage of the QSA page index across tensor-parallel ranks.
    #[serde(default)]
    pub qsa_index: QsaIndexMode,
    /// Auto-enable lazy-pinned L2 CPU warm prefix-state pool when `--hicache-gb` is omitted
    /// (zero startup pinning, strictly bounded by container/PLE-safe available host RAM;
    /// explicitly disabled when the user passes `--hicache-gb 0`).
    #[serde(default = "default_auto_l2_state_pool")]
    pub auto_l2_state_pool: bool,
    /// Same-GPU Mini-PD Prefill Lane (`false` via `--no-prefill-lane` prefills every prompt on
    /// the main stream and returns the lane's VRAM reserve to the KV pool).
    #[serde(default = "default_prefill_lane")]
    pub prefill_lane: bool,
    /// Smaller prefill chunks for short prompts (`None`: every prompt uses `--prefill-chunk`).
    #[serde(default)]
    pub short_prompt_chunking: Option<ShortPromptChunking>,
    /// Lockstep Attention-DP x Global-EP and L3 NVMe topology knobs.
    #[serde(default)]
    pub topology: TopologyConfig,
    /// All-reduces of a pipeline stage over the copy engines (`onecat_comm_set_copy_path`)
    /// instead of the SM kernels.
    #[serde(default)]
    pub comm_copy_path: bool,
    /// Minimum prefill chunk length (tokens) that is split into two micro-batches whose layers run
    /// interleaved, so one half's tensor-parallel reduction overlaps the other half's compute
    /// (`0` disables). Takes a layers-only runner of half the chunk (out of the KV cache only) and
    /// a second communicator per rank; see [`Self::validate_prefill_overlap`] for the layouts it
    /// accepts.
    #[serde(default = "default_prefill_overlap_min_tokens")]
    pub prefill_overlap_min_tokens: usize,
}

/// Smallest accepted `prefill_overlap_min_tokens`: the halves are aligned to 64 rows, so anything below
/// two aligned halves would not split.
pub const MIN_PREFILL_OVERLAP_TOKENS: usize = 128;

/// Default for [`SchedulerPolicyConfig::prefill_overlap_min_tokens`]: off. The overlap needs a second
/// activation scratch and a second communicator per rank (less KV cache) and pays where the
/// tensor-parallel reduction is slow, so it is opt-in.
pub const DEFAULT_PREFILL_OVERLAP_MIN_TOKENS: usize = 0;

fn default_prefill_overlap_min_tokens() -> usize {
    DEFAULT_PREFILL_OVERLAP_MIN_TOKENS
}

fn default_schedule_conservativeness() -> f32 {
    DEFAULT_SCHEDULE_CONSERVATIVENESS
}

fn default_prefix_state_vram_ratio() -> f32 {
    DEFAULT_PREFIX_STATE_VRAM_RATIO
}

fn default_auto_l2_state_pool() -> bool {
    true
}

fn default_prefill_lane() -> bool {
    true
}

impl Default for SchedulerPolicyConfig {
    fn default() -> Self {
        Self {
            schedule_policy: SchedulePolicyKind::Lpm,
            radix_eviction_policy: RadixEvictionPolicyKind::StateCost,
            hybrid_checkpoints_level: HybridCheckpointLevelKind::ForkEndpoint,
            schedule_conservativeness: DEFAULT_SCHEDULE_CONSERVATIVENESS,
            prefix_state_vram_ratio: DEFAULT_PREFIX_STATE_VRAM_RATIO,
            pd_role: PdRole::Colocated,
            compact_prefill_lane: false,
            qsa_index: QsaIndexMode::ReplicatedFp16,
            auto_l2_state_pool: true,
            prefill_lane: true,
            short_prompt_chunking: None,
            comm_copy_path: false,
            prefill_overlap_min_tokens: DEFAULT_PREFILL_OVERLAP_MIN_TOKENS,
            topology: TopologyConfig::default(),
        }
    }
}

impl SchedulerPolicyConfig {
    /// Validates numeric bounds before planning or engine startup.
    pub fn validate(&self) -> Result<()> {
        if !self.schedule_conservativeness.is_finite()
            || !(0.0..=MAX_SCHEDULE_CONSERVATIVENESS).contains(&self.schedule_conservativeness)
        {
            bail!(
                "--schedule-conservativeness must be in [0.0, {MAX_SCHEDULE_CONSERVATIVENESS}] (got {})",
                self.schedule_conservativeness
            );
        }
        if !self.prefix_state_vram_ratio.is_finite()
            || !(MIN_PREFIX_STATE_VRAM_RATIO..=MAX_PREFIX_STATE_VRAM_RATIO)
                .contains(&self.prefix_state_vram_ratio)
        {
            bail!(
                "--prefix-state-vram-ratio must be in [{MIN_PREFIX_STATE_VRAM_RATIO}, {MAX_PREFIX_STATE_VRAM_RATIO}] (got {})",
                self.prefix_state_vram_ratio
            );
        }
        Ok(())
    }

    /// `validate`, and the knobs that depend on the number of pipeline stages.
    pub fn validate_for_stages(&self, pp_size: usize) -> Result<()> {
        self.validate()?;
        if self.comm_copy_path && pp_size <= 1 {
            bail!(
                "--comm-copy-path needs --pp > 1: only the pipeline stages switch their \
                 all-reduces to the copy engines"
            );
        }
        Ok(())
    }

    /// Rejects a `prefill_overlap_min_tokens` that could not take effect for this layout, instead of
    /// accepting a switch that silently does nothing. The overlap is verified for tensor parallelism
    /// of two ranks, without decode context parallelism and without the Mini-PD prefill lane (which
    /// runs on NVLink groups); everything else is rejected until it is measured. With pipeline
    /// stages (`--pp > 1`) the family's stages have to split (`pp_stage_splits_prefill`): every
    /// stage of two cards splits its steps, a stage of one card runs them in one pass, and since
    /// such a stage runs the block sequence, `min_tokens` must be long enough for the copy path.
    pub fn validate_prefill_overlap(
        &self,
        layout: &StageLayout,
        model_cfg: &ModelConfig,
        dcp_size: usize,
        prefill_lane_enabled: bool,
        prefill_chunk: usize,
    ) -> Result<()> {
        let min_tokens = self.prefill_overlap_min_tokens;
        if min_tokens == 0 {
            return Ok(());
        }
        if min_tokens < MIN_PREFILL_OVERLAP_TOKENS {
            bail!(
                "--prefill-overlap-min-tokens must be 0 (off) or at least {MIN_PREFILL_OVERLAP_TOKENS}, \
                 so that a chunk gives two halves of whole 64-row blocks (got {min_tokens})"
            );
        }
        let staged = layout.num_stages() > 1;
        if staged && !model_cfg.family.capabilities().pp_stage_splits_prefill {
            bail!(
                "--prefill-overlap-min-tokens {min_tokens} is not supported with --pp > 1 for {}: \
                 its pipeline stages cannot split a prefill step",
                model_cfg.family.as_str()
            );
        }
        let widest = layout.widths().iter().copied().max().unwrap_or(1);
        if widest < 2 {
            bail!("--prefill-overlap-min-tokens {min_tokens} needs tensor parallelism (--tp > 1)");
        }
        if dcp_size > 1 {
            bail!(
                "--prefill-overlap-min-tokens {min_tokens} is not verified with decode context \
                 parallelism (dcp {dcp_size})"
            );
        }
        if widest > 2 {
            bail!(
                "--prefill-overlap-min-tokens {min_tokens} is verified with --tp 2 only (got --tp {widest})"
            );
        }
        if prefill_lane_enabled {
            bail!(
                "--prefill-overlap-min-tokens {min_tokens} is not verified together with the Mini-PD \
                 prefill lane, which is enabled for this layout"
            );
        }
        if min_tokens > prefill_chunk {
            bail!(
                "--prefill-overlap-min-tokens {min_tokens} is larger than the prefill chunk \
                 ({prefill_chunk} tokens), so no chunk would ever split"
            );
        }
        if staged && !split_reduces_on_copy_engines(min_tokens, model_cfg.hidden_size) {
            bail!(
                "--prefill-overlap-min-tokens {min_tokens} is too short for a hidden size of {}: \
                 the first half of {} rows would not reach the 1 MiB from which an all-reduce runs \
                 on the copy engines, which both halves of a split stage need",
                model_cfg.hidden_size,
                split_head_rows(min_tokens)
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{deepseek_config, glm_config};

    #[test]
    fn defaults_and_parsers_match_sglang_contracts() {
        let cfg = SchedulerPolicyConfig::default();
        assert_eq!(cfg.schedule_policy, SchedulePolicyKind::Lpm);
        assert_eq!(
            cfg.radix_eviction_policy,
            RadixEvictionPolicyKind::StateCost
        );
        assert_eq!(
            cfg.hybrid_checkpoints_level,
            HybridCheckpointLevelKind::ForkEndpoint
        );
        assert!((cfg.schedule_conservativeness - 1.0).abs() < 1e-6);
        assert!((cfg.prefix_state_vram_ratio - 0.50).abs() < 1e-6);
        assert!(cfg.validate().is_ok());

        assert_eq!(
            SchedulePolicyKind::parse_str("LPM").unwrap(),
            SchedulePolicyKind::Lpm
        );
        assert_eq!(
            SchedulePolicyKind::parse_str("fcfs").unwrap(),
            SchedulePolicyKind::Fcfs
        );
        assert!(SchedulePolicyKind::parse_str("random").is_err());

        assert_eq!(
            RadixEvictionPolicyKind::parse_str("state_cost").unwrap(),
            RadixEvictionPolicyKind::StateCost
        );
        assert_eq!(
            RadixEvictionPolicyKind::parse_str("lru").unwrap(),
            RadixEvictionPolicyKind::Lru
        );
        assert!(RadixEvictionPolicyKind::parse_str("lfu").is_err());

        assert_eq!(
            HybridCheckpointLevelKind::parse_str("minimal").unwrap(),
            HybridCheckpointLevelKind::Minimal
        );
        assert_eq!(
            HybridCheckpointLevelKind::parse_str("fork_endpoint").unwrap(),
            HybridCheckpointLevelKind::ForkEndpoint
        );
        assert_eq!(
            HybridCheckpointLevelKind::parse_str("chunked").unwrap(),
            HybridCheckpointLevelKind::Chunked
        );
        assert!(HybridCheckpointLevelKind::parse_str("invalid").is_err());

        assert_eq!(cfg.pd_role, PdRole::Colocated);
        assert!(!PdRole::Colocated.is_disaggregated());
        assert!(PdRole::Prefill.is_disaggregated());
        assert!(PdRole::Decode.is_disaggregated());
        assert_eq!(PdRole::parse_str("prefill").unwrap(), PdRole::Prefill);
        assert_eq!(PdRole::parse_str("decode").unwrap(), PdRole::Decode);
        assert_eq!(PdRole::parse_str("colocated").unwrap(), PdRole::Colocated);
        assert!(PdRole::parse_str("unknown").is_err());
    }

    #[test]
    fn validate_rejects_out_of_range_and_non_finite_knobs() {
        for bad in [-0.1, 4.1, f32::NAN, f32::INFINITY] {
            let cfg = SchedulerPolicyConfig {
                schedule_conservativeness: bad,
                ..SchedulerPolicyConfig::default()
            };
            assert!(
                cfg.validate().is_err(),
                "expected error for conservativeness={bad}"
            );
        }
        for bad in [0.0, 0.04, 0.56, f32::NAN, f32::INFINITY] {
            let cfg = SchedulerPolicyConfig {
                prefix_state_vram_ratio: bad,
                ..SchedulerPolicyConfig::default()
            };
            assert!(
                cfg.validate().is_err(),
                "expected error for vram_ratio={bad}"
            );
        }
        let edge = SchedulerPolicyConfig {
            schedule_conservativeness: 0.0,
            prefix_state_vram_ratio: 0.55,
            ..SchedulerPolicyConfig::default()
        };
        assert!(edge.validate().is_ok());
    }

    #[test]
    fn the_copy_path_is_off_by_default_and_needs_a_pipeline() {
        let off = SchedulerPolicyConfig::default();
        assert!(!off.comm_copy_path);
        assert!(off.validate_for_stages(1).is_ok());
        let on = SchedulerPolicyConfig {
            comm_copy_path: true,
            ..off
        };
        let err = on.validate_for_stages(1).unwrap_err().to_string();
        assert!(err.contains("--comm-copy-path needs --pp > 1"), "{err}");
        assert!(on.validate_for_stages(2).is_ok());
    }

    #[test]
    fn the_prefill_overlap_switch_is_rejected_where_it_could_not_split() {
        let with = |min_tokens: usize| SchedulerPolicyConfig {
            prefill_overlap_min_tokens: min_tokens,
            ..SchedulerPolicyConfig::default()
        };
        // A family whose pipeline stages cannot split.
        let other = deepseek_config().unwrap();
        let check = |cfg: SchedulerPolicyConfig, tp, pp, dcp, lane, chunk| {
            let layout = StageLayout::uniform(tp, pp).unwrap();
            cfg.validate_prefill_overlap(&layout, &other, dcp, lane, chunk)
        };
        let reject = |cfg: SchedulerPolicyConfig, tp, pp, dcp, chunk| {
            check(cfg, tp, pp, dcp, false, chunk)
                .unwrap_err()
                .to_string()
        };
        // Off is accepted everywhere; a usable value on tensor parallelism is accepted.
        assert!(check(with(0), 1, 1, 1, false, 4096).is_ok());
        assert!(check(with(0), 4, 1, 1, true, 4096).is_ok());
        assert!(check(with(2048), 2, 1, 1, false, 4096).is_ok());
        assert!(check(with(128), 2, 1, 1, false, 4096).is_ok());
        // 1..=127 gives no two aligned halves.
        for value in [1, 63, 127] {
            assert!(reject(with(value), 2, 1, 1, 4096).contains("at least 128"));
        }
        assert!(reject(with(2048), 1, 1, 1, 4096).contains("tensor parallelism"));
        assert!(reject(with(2048), 2, 2, 1, 4096).contains("--pp > 1"));
        assert!(reject(with(2048), 4, 1, 2, 4096).contains("decode context parallelism"));
        // Not measured beyond two ranks and next to the Mini-PD lane: rejected, never ignored.
        assert!(reject(with(2048), 4, 1, 1, 4096).contains("--tp 2 only"));
        let lane = check(with(2048), 2, 1, 1, true, 4096)
            .unwrap_err()
            .to_string();
        assert!(lane.contains("Mini-PD prefill lane"), "{lane}");
        assert!(reject(with(8192), 2, 1, 1, 4096).contains("larger than the prefill chunk"));
    }

    #[test]
    fn pipeline_stages_that_can_split_take_the_switch_from_256_rows() {
        let glm = glm_config().unwrap();
        let check = |widths: &str, min_tokens: usize| {
            let cfg = SchedulerPolicyConfig {
                prefill_overlap_min_tokens: min_tokens,
                ..SchedulerPolicyConfig::default()
            };
            let layout = StageLayout::parse(widths).unwrap();
            cfg.validate_prefill_overlap(&layout, &glm, 1, false, 4096)
                .map_err(|err| err.to_string())
        };
        // Stages of one card run in one pass beside the ones that split.
        for widths in ["1,2,2", "2,2,1", "2,2"] {
            assert_eq!(check(widths, 256), Ok(()), "{widths}");
        }
        assert!(
            check("1,1,1", 2048)
                .unwrap_err()
                .contains("tensor parallelism")
        );
        assert!(check("1,2,4", 2048).unwrap_err().contains("--tp 2 only"));
        // 4096 values of 2 bytes: a half needs 128 rows to reach 1 MiB, so a step needs 256.
        for min_tokens in [128, 255] {
            let err = check("1,2,2", min_tokens).unwrap_err();
            assert!(err.contains("copy engines"), "{min_tokens}: {err}");
        }
    }
}
