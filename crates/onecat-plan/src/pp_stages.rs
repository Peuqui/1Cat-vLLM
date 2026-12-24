// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pipeline-parallel stage planning: which layers each stage holds and how many
// KV blocks every stage can afford; the shared block pool is the bottleneck stage's.

use std::ops::Range;

use anyhow::{Context, Result, bail};
use onecat_ops::DeviceInfo;
use serde::{Deserialize, Serialize};

use crate::capacity::{
    MIN_KV_BLOCKS, VramBudget, blocks_for_context, loaded_kv_bytes, native_context_tokens,
};
use crate::config::{DEFAULT_PREFIX_SNAPSHOT_SLOTS, EngineConfig};
use crate::deepseek_layout::{
    dsv41_default_pp_split, dsv41_pp_layout_problem, dsv41_stage_comp_cache_ratios,
};
use crate::generic_budget::{
    MAX_PREFIX_POOL_SLOTS, MAX_PREFIX_SNAPSHOT_SLOTS, compute_generic_vram_budget,
};
use crate::glm_budget::{glm_max_batch, glm_stage_budget};
use crate::glm_weights::GlmWeightLayout;
use crate::model_config::{LayerKind, ModelConfig, ModelFamily};
use crate::spec_drafter::SpecBudget;

/// The slice of the model one pipeline stage holds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StageShare {
    pub first_layer: usize,
    pub num_layers: usize,
    /// Holds the embedding.
    pub is_first: bool,
    /// Holds the final norm and the LM head.
    pub is_last: bool,
}

impl StageShare {
    /// A single-stage run holds the whole model.
    pub(crate) fn whole(model_cfg: &ModelConfig) -> Self {
        Self {
            first_layer: 0,
            num_layers: model_cfg.num_hidden_layers,
            is_first: true,
            is_last: true,
        }
    }

    /// Layers of this stage that store a KV cache. Extra KV layers of looped models belong to the
    /// whole-model share only: no looped family supports pipeline parallelism.
    pub(crate) fn kv_layers(&self, model_cfg: &ModelConfig) -> usize {
        let held = model_cfg.layer_types[self.first_layer..self.first_layer + self.num_layers]
            .iter()
            .filter(|&&kind| {
                matches!(
                    kind,
                    LayerKind::FullAttention | LayerKind::QsaAttention | LayerKind::MlaAttention
                )
            })
            .count();
        if self.num_layers == model_cfg.num_hidden_layers {
            held + model_cfg.loop_extra_kv_layers
        } else {
            held
        }
    }

    /// Layers of this stage that hold KDA recurrent state.
    pub(crate) fn kda_layers(&self, model_cfg: &ModelConfig) -> usize {
        model_cfg.layer_types[self.first_layer..self.first_layer + self.num_layers]
            .iter()
            .filter(|&&kind| kind == LayerKind::KdaAttention)
            .count()
    }
}

/// Rows of compressed KV one block of a DeepSeek-V4.1 stage holds: every compressed cache the stage
/// owns or imports stores `block_size / ratio` rows per block.
pub(crate) fn deepseek_v41_comp_rows_per_block(share: StageShare, block_size: u64) -> u64 {
    dsv41_stage_comp_cache_ratios(share.first_layer, share.first_layer + share.num_layers)
        .into_iter()
        .map(|ratio| block_size / u64::try_from(ratio.max(1)).unwrap_or(1))
        .sum()
}

/// The card behind one stage (the smallest card when the stage is tensor-parallel). Only its total
/// VRAM counts: every stage process plans the whole pipeline, so the plan may not depend on the
/// free VRAM each process happens to see (see `EngineConfig::plans_from_total_vram`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct StageCard {
    pub device_id: i32,
    pub total_vram_bytes: u64,
}

/// The card of each pipeline stage, in stage order: stage `s` runs on the cards the stage layout
/// gives it out of the selected list and is limited by the smallest of them. A process that sees
/// only its own stage's cards (one stage per node) cannot know the other stages' cards and plans
/// every stage on the cards it has. Empty without pipeline parallelism.
pub(crate) fn stage_cards(config: &EngineConfig, selected: &[&DeviceInfo]) -> Vec<StageCard> {
    if config.pp_size() <= 1 {
        return Vec::new();
    }
    let per_stage = config
        .stage_groups(selected)
        .unwrap_or_else(|| vec![selected; config.pp_size()]);
    per_stage
        .into_iter()
        .filter_map(|cards| {
            let first = cards.first()?;
            Some(StageCard {
                device_id: first.device_id,
                total_vram_bytes: cards.iter().map(|c| c.total_vram_bytes).min()?,
            })
        })
        .collect()
}

/// One planned pipeline stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpStage {
    pub stage: usize,
    pub device_id: i32,
    pub first_layer: usize,
    pub num_layers: usize,
    /// Layers of this stage that store a KV cache.
    pub kv_layers: usize,
    pub estimated_weights_bytes: u64,
    /// VRAM the plan lets this stage use (`total * gpu_memory_util` of its smallest card).
    pub usable_vram_bytes: u64,
    /// KV blocks this stage can hold; `None` when it has no KV layer.
    pub num_kv_blocks: Option<usize>,
    /// KV bytes of one block over all KV layers of this stage.
    pub kv_block_bytes: u64,
    /// Bytes the stage spends besides weights and KV: activation workspace (the indexer score
    /// buffer included) and recurrent state.
    pub reserved_bytes: u64,
}

impl PpStage {
    /// KV blocks this stage can carry once its weight arena is loaded, from the real arena bytes
    /// and the memory the card has free then (the plan only estimated the weights). Includes the
    /// graph-padding block. Fails loudly when not even the minimum fits.
    pub fn for_loaded_stage(&self, arena_bytes: u64, free_after_load: u64) -> Result<usize> {
        let (_, _, available) = loaded_kv_bytes(
            self.usable_vram_bytes,
            self.estimated_weights_bytes,
            self.reserved_bytes,
            arena_bytes,
            free_after_load,
        );
        let blocks = available.checked_div(self.kv_block_bytes).unwrap_or(0) as usize;
        VramBudget::require_blocks(blocks, MIN_KV_BLOCKS).map_err(|e| {
            anyhow::anyhow!(
                "stage {} (GPU {}): {e}; arena {arena_bytes} B, {free_after_load} B free after load",
                self.stage,
                self.device_id
            )
        })
    }

    /// The execution plan's budget as this stage runs it: `blocks` KV blocks of this stage's own
    /// block size. `shared` is the plan's budget, which describes the bottleneck stage.
    pub fn vram_with_blocks(
        &self,
        shared: &VramBudget,
        blocks: usize,
        block_size: usize,
    ) -> VramBudget {
        VramBudget {
            kv_block_bytes: self.kv_block_bytes,
            kv_cache_bytes: blocks as u64 * self.kv_block_bytes,
            num_kv_blocks: blocks,
            kv_capacity_tokens: blocks.saturating_sub(1).saturating_mul(block_size),
            ..shared.clone()
        }
    }
}

/// How the layers of a loaded stage compare with the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageLayers {
    AsPlanned,
    /// The pack holds other layers than the plan's split gives this stage: it records no split the
    /// plan could follow (`StageLayout::layer_split`), or its tensors contradict the record. The
    /// plan's numbers for the stage are then only an estimate.
    Differs {
        planned: Range<usize>,
    },
}

/// Layer split and per-stage capacity of a pipeline-parallel plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpStagePlan {
    pub stages: Vec<PpStage>,
    /// The stage with the fewest KV blocks; its count is the shared block count.
    pub bottleneck_stage: usize,
}

impl PpStagePlan {
    pub fn layer_counts(&self) -> Vec<usize> {
        self.stages.iter().map(|s| s.num_layers).collect()
    }

    /// The layer counts as the comma list the packers take as `--layer-split`.
    pub fn layer_split(&self) -> String {
        let counts: Vec<String> = self.layer_counts().iter().map(usize::to_string).collect();
        counts.join(",")
    }

    /// The `--layer-split` a pack for this plan needs: `None` where the packer's own default is the
    /// plan's split already ([`pipeline_layer_split`]), so the pack of a family without a split by
    /// card keeps its cache entry.
    pub fn pack_layer_split(&self, model_cfg: &ModelConfig) -> Result<Option<String>> {
        let default = pipeline_layer_split(model_cfg, self.stages.len())?;
        Ok((self.layer_counts() != default).then(|| self.layer_split()))
    }

    fn stage_of(&self, stage: usize) -> Result<&PpStage> {
        self.stages.get(stage).ok_or_else(|| {
            anyhow::anyhow!(
                "pipeline stage {stage} is not in the plan, which has {} stages",
                self.stages.len()
            )
        })
    }

    /// Checks the layers a stage's weights hold against the plan. The layers a stage runs are the
    /// layers its pack holds, so a pack made with another `--layer-split` is the user's choice and
    /// stays valid ([`StageLayers::Differs`]); a plan bound to the split the pack records does not
    /// differ from it. A range outside the model is refused. Other stages' packs are not known to
    /// this process, so overlaps between stages are not checked.
    pub fn check_stage_layers(&self, stage: usize, held: &Range<usize>) -> Result<StageLayers> {
        let planned = self.stage_of(stage)?;
        let planned = planned.first_layer..planned.first_layer + planned.num_layers;
        let num_layers = self.stages.iter().map(|s| s.num_layers).sum::<usize>();
        if held.is_empty() || held.end > num_layers {
            bail!(
                "stage {stage}: the weight pack holds layers {}..{}, which are not within the model's {num_layers} layers",
                held.start,
                held.end
            );
        }
        Ok(if &planned == held {
            StageLayers::AsPlanned
        } else {
            StageLayers::Differs { planned }
        })
    }

    /// Fails unless card `device_id` of `stage` has the planned VRAM free. The stages plan from
    /// total VRAM only, so a card that foreign processes already fill would otherwise run out of
    /// memory in the middle of loading, with no hint at the cause.
    pub fn check_card_free(
        &self,
        stage: usize,
        device_id: i32,
        free_vram_bytes: u64,
    ) -> Result<()> {
        const GIB: f64 = (1u64 << 30) as f64;
        let planned = self.stage_of(stage)?;
        if free_vram_bytes < planned.usable_vram_bytes {
            bail!(
                "stage {stage}: GPU {device_id} has {:.2} GiB free but the plan needs {:.2} GiB; \
                 free the card (another process holds memory on it) or lower --gpu-memory-util \
                 (the CUDA contexts of this process and of the other stage processes on this host \
                 count too, so an empty card can fail at a very high --gpu-memory-util)",
                free_vram_bytes as f64 / GIB,
                planned.usable_vram_bytes as f64 / GIB
            );
        }
        Ok(())
    }

    /// One manifest line: layers, weights and KV blocks per stage, with the bottleneck marked.
    pub fn summary(&self) -> String {
        const GIB: f64 = (1u64 << 30) as f64;
        // A process that sees only its own stage's cards plans every stage on them: naming one GPU
        // per stage would be wrong then.
        let distinct_cards = self
            .stages
            .iter()
            .any(|s| s.device_id != self.stages[0].device_id);
        let stages: Vec<String> = self
            .stages
            .iter()
            .map(|s| {
                let blocks = s
                    .num_kv_blocks
                    .map_or_else(|| "no KV".to_string(), |b| format!("{b} blocks"));
                let mark = if s.stage == self.bottleneck_stage {
                    " <- bottleneck"
                } else {
                    ""
                };
                let card = if distinct_cards {
                    format!("GPU{}", s.device_id)
                } else {
                    "local cards".to_string()
                };
                format!(
                    "s{}={card} layers {}..{} weights~={:.2} GiB {blocks}{mark}",
                    s.stage,
                    s.first_layer,
                    s.first_layer + s.num_layers,
                    s.estimated_weights_bytes as f64 / GIB,
                )
            })
            .collect();
        format!("[8b] PP stages  : {}", stages.join(" | "))
    }

    pub fn num_kv_blocks(&self) -> usize {
        self.stages
            .iter()
            .filter_map(|s| s.num_kv_blocks)
            .min()
            .unwrap_or(0)
    }
}

/// The layer split of a pipeline of `num_stages` stages: the one fact the plan and the packer
/// share. It depends on the model and the stage count alone, never on a runtime flag or a card, so
/// every stage process, every plan and every pack made without `--layer-split` agree, and a flag
/// change cannot invalidate a pack.
///
/// DeepSeek-V4.1 has its own split on two to four stages; every other case is the even split with the
/// earlier stages one layer longer, which keeps the compute of the stages as equal as layers allow.
/// Where that split cuts DeepSeek-V4.1 at a layer the runtime refuses, there is no default.
/// `onecat_weights::resolve_pp_partition(.., None)` must give the same split; a test in onecat-cli
/// pins the two against each other for every stage count.
///
/// GLM-5.3 is the exception: its stages differ in cost and its cards in memory, so the plan splits it
/// by what each card can hold (`optimal_layer_split`). A GLM pack is made with the plan's
/// `--layer-split` (`PpStagePlan::pack_layer_split`) and records it; every later plan follows the
/// record (`StageLayout::layer_split`).
pub fn pipeline_layer_split(model_cfg: &ModelConfig, num_stages: usize) -> Result<Vec<usize>> {
    let num_layers = model_cfg.num_hidden_layers;
    if num_stages == 0 || num_layers < num_stages {
        bail!("cannot split {num_layers} layers over {num_stages} pipeline stages");
    }
    let tuned = match model_cfg.family {
        ModelFamily::DeepseekV41 => dsv41_default_pp_split(num_layers, num_stages),
        _ => None,
    };
    if let Some(counts) = tuned {
        return Ok(counts);
    }
    let (base, extra) = (num_layers / num_stages, num_layers % num_stages);
    let counts: Vec<usize> = (0..num_stages)
        .map(|stage| base + usize::from(stage < extra))
        .collect();
    if model_cfg.family == ModelFamily::DeepseekV41
        && num_layers == 40
        && let Some(problem) = dsv41_pp_layout_problem(&counts)
    {
        bail!(
            "no legal default split of DeepSeek-V4.1 over {num_stages} pipeline stages \
             ({counts:?}): {problem}; pack the model with --layer-split"
        );
    }
    Ok(counts)
}

/// Splits `num_layers` into `num_stages` contiguous, non-empty groups so that the smallest
/// per-stage value of `blocks(first_layer, layer_count, stage)` is as large as possible.
///
/// Layers differ (KDA vs MLA, dense vs sparse feed-forward) and so do cards, so no greedy rule is
/// exact: giving a stage more layers can hand the next stage a heavier first layer. Dynamic
/// programming over (stage, layers placed) is exact for the bottleneck objective: the best value
/// for the first `i` layers on the first `s` stages is the best over the last stage's start `j` of
/// `min(best(s - 1, j), blocks(j, i - j, s - 1))`. Among the splits that reach that optimum a second
/// pass picks the one with the most even layer counts (least sum of squares), because pipeline
/// throughput wants even stages and blocks beyond the minimum are worth nothing: the pool is the
/// minimum over the stages.
pub(crate) fn optimal_layer_split(
    num_layers: usize,
    num_stages: usize,
    blocks: &impl Fn(usize, usize, usize) -> usize,
) -> Option<Vec<usize>> {
    if num_stages == 0 || num_layers < num_stages {
        return None;
    }
    // table[stage][first][count - 1]: every candidate is priced once and used by both passes.
    let table: Vec<Vec<Vec<usize>>> = (0..num_stages)
        .map(|stage| {
            (0..num_layers)
                .map(|first| {
                    (1..=num_layers - first)
                        .map(|count| blocks(first, count, stage))
                        .collect()
                })
                .collect()
        })
        .collect();
    let price = |stage: usize, first: usize, end: usize| table[stage][first][end - first - 1];
    // Layers `[0, end)` must leave a layer for each of the other stages.
    let ends = |stage: usize| (stage + 1)..=(num_layers - (num_stages - 1 - stage));

    // Pass 1: best bottleneck. `best[stage][end]` is None where no split exists.
    let mut best: Vec<Vec<Option<usize>>> = vec![vec![None; num_layers + 1]; num_stages];
    for end in ends(0) {
        best[0][end] = Some(price(0, 0, end));
    }
    for stage in 1..num_stages {
        for end in ends(stage) {
            best[stage][end] = (stage..end)
                .filter_map(|first| best[stage - 1][first].map(|b| b.min(price(stage, first, end))))
                .max();
        }
    }
    let optimum = best[num_stages - 1][num_layers]?;

    // Pass 2: among stages that all keep `optimum` blocks, the most even layer counts.
    let mut evenness: Vec<Vec<Option<(usize, usize)>>> =
        vec![vec![None; num_layers + 1]; num_stages];
    for end in ends(0) {
        if price(0, 0, end) >= optimum {
            evenness[0][end] = Some((end * end, 0));
        }
    }
    for stage in 1..num_stages {
        for end in ends(stage) {
            evenness[stage][end] = (stage..end)
                .filter(|&first| price(stage, first, end) >= optimum)
                .filter_map(|first| {
                    evenness[stage - 1][first].map(|(cost, _)| {
                        let count = end - first;
                        (cost + count * count, first)
                    })
                })
                .min();
        }
    }
    let mut counts = vec![0; num_stages];
    let mut end = num_layers;
    for stage in (0..num_stages).rev() {
        let (_, first) = evenness[stage][end]?;
        counts[stage] = end - first;
        end = first;
    }
    Some(counts)
}

/// Budget of one stage on its card, with the estimator of the model family, and the prefix-state
/// slots the stage can hold next to it.
#[allow(clippy::too_many_arguments)]
fn stage_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    glm_weights: Option<&GlmWeightLayout>,
    spec_budget: SpecBudget<'_>,
    dcp_size: usize,
    prefill_chunk: usize,
    prefill_overlap: bool,
    prefix_ratio: f32,
    snapshot_slots: usize,
    share: StageShare,
    card: &StageCard,
) -> (VramBudget, usize) {
    if let Some(glm_weights) = glm_weights {
        // GLM's snapshot slots are a count `plan_pp_stages` fixes for every stage, not a share of
        // this stage's memory: the stage pays for them and reports the count back.
        let budget = glm_stage_budget(
            config,
            model_cfg,
            glm_weights,
            spec_budget,
            dcp_size,
            prefill_chunk,
            prefill_overlap,
            snapshot_slots,
            share,
            card.total_vram_bytes,
            card.total_vram_bytes,
        );
        (budget, snapshot_slots)
    } else {
        compute_generic_vram_budget(
            config,
            model_cfg,
            spec_budget,
            dcp_size,
            prefill_chunk,
            share,
            card.total_vram_bytes,
            card.total_vram_bytes,
            None,
            prefix_ratio,
        )
    }
}

/// Plans the stages of a pipeline-parallel run on `cards` (one per stage, in stage order) and
/// returns it with the budget of the bottleneck stage, whose block count the whole pipeline shares,
/// and the prefix-state slots of the stage that can hold the fewest (every stage keeps its part of
/// a cached prefix's state, so the pipeline shares that count too).
///
/// GLM with prefix cache sizes its snapshot slots of the KDA state here, one count for all stages
/// (returned as the prefix-state slots, so it becomes `PrefixStateBudget::l1_gpu_slots`): at
/// least one per sequence and by default `DEFAULT_PREFIX_SNAPSHOT_SLOTS`.
/// - With `--max-context`, that context comes first: its blocks are kept, and every block beyond
///   becomes snapshot slots, up to `MAX_PREFIX_SNAPSHOT_SLOTS`. A request the floor of one slot per
///   sequence cannot carry stays unmet here and fails in the plan's capacity check.
/// - Without it, the context is what remains after the default count (the model's own context at
///   most): there is no request to protect, so the slots are reserved first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_pp_stages(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    spec_budget: SpecBudget<'_>,
    dcp_size: usize,
    prefill_chunk: usize,
    prefill_overlap: bool,
    prefix_ratio: f32,
    cards: &[StageCard],
) -> Result<(PpStagePlan, VramBudget, usize)> {
    let glm_weights = (model_cfg.family == ModelFamily::Glm5Next)
        .then(|| GlmWeightLayout::per_stage(model_cfg, &config.stage_layout))
        .transpose()?;
    let plan_with = |snapshot_slots: usize| {
        plan_stages(
            config,
            model_cfg,
            glm_weights.as_deref(),
            spec_budget,
            dcp_size,
            prefill_chunk,
            prefill_overlap,
            prefix_ratio,
            cards,
            snapshot_slots,
        )
    };
    if glm_weights.is_none() || !config.enable_prefix_cache {
        return plan_with(0);
    }
    let floor = glm_max_batch(config.max_concurrency);
    if floor > MAX_PREFIX_POOL_SLOTS {
        bail!(
            "the prefix cache needs one snapshot slot per sequence, but max_concurrency {floor} \
             exceeds the {MAX_PREFIX_POOL_SLOTS} slots a pool holds; lower the concurrency or \
             disable the prefix cache"
        );
    }
    let wanted = floor.max(DEFAULT_PREFIX_SNAPSHOT_SLOTS);
    let ceiling = wanted.max(MAX_PREFIX_SNAPSHOT_SLOTS);
    let mut best = plan_with(floor)?;
    let target_blocks = if config.max_context > 0 {
        blocks_for_context(config.max_context, config.block_size)
    } else {
        let at_wanted = plan_with(wanted)?;
        at_wanted.0.num_kv_blocks().min(blocks_for_context(
            native_context_tokens(model_cfg),
            config.block_size,
        ))
    };
    // Blocks never grow with more slots, so the largest count that keeps the target is a bisection.
    let (mut low, mut high) = (floor, ceiling);
    while low < high {
        let mid = (low + high).div_ceil(2);
        let candidate = plan_with(mid)?;
        if candidate.0.num_kv_blocks() >= target_blocks {
            low = mid;
            best = candidate;
        } else {
            high = mid - 1;
        }
    }
    Ok(best)
}

/// The layer split and budgets of `plan_pp_stages` for a fixed number of snapshot slots.
/// `glm_weights` holds one layout per stage, each sized for the width of its stage
/// (`GlmWeightLayout::per_stage`).
#[allow(clippy::too_many_arguments)]
fn plan_stages(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    glm_weights: Option<&[GlmWeightLayout]>,
    spec_budget: SpecBudget<'_>,
    dcp_size: usize,
    prefill_chunk: usize,
    prefill_overlap: bool,
    prefix_ratio: f32,
    cards: &[StageCard],
    snapshot_slots: usize,
) -> Result<(PpStagePlan, VramBudget, usize)> {
    let num_stages = cards.len();
    // Every stage is priced with the width of its own stage.
    let stage_configs: Vec<EngineConfig> = (0..num_stages)
        .map(|stage| config.for_stage(stage))
        .collect::<Result<_>>()?;
    let share_of = |first_layer: usize, num_layers: usize, stage: usize| StageShare {
        first_layer,
        num_layers,
        is_first: stage == 0,
        is_last: stage + 1 == num_stages,
    };
    let budget_of = |first_layer: usize, num_layers: usize, stage: usize| {
        stage_budget(
            &stage_configs[stage],
            model_cfg,
            glm_weights.map(|layouts| &layouts[stage]),
            spec_budget,
            dcp_size,
            prefill_chunk,
            prefill_overlap,
            prefix_ratio,
            snapshot_slots,
            share_of(first_layer, num_layers, stage),
            &cards[stage],
        )
    };
    let counts = if let Some(bound) = config.stage_layout.layer_split() {
        let total: usize = bound.iter().sum();
        if total != model_cfg.num_hidden_layers {
            bail!(
                "the weight pack's layer split {bound:?} has {total} layers, the model {}",
                model_cfg.num_hidden_layers
            );
        }
        bound.to_vec()
    } else if glm_weights.is_some() {
        // GLM's layers differ (KDA or sparse MLA, dense or routed feed-forward, the embedding and
        // the head on the end stages) and so do the cards of a mixed host, so the even split would
        // leave the smallest card without KV.
        optimal_layer_split(
            model_cfg.num_hidden_layers,
            num_stages,
            &|first, n, stage| budget_of(first, n, stage).0.num_kv_blocks,
        )
        .with_context(|| {
            format!(
                "cannot split {} layers over {num_stages} pipeline stages",
                model_cfg.num_hidden_layers
            )
        })?
    } else {
        pipeline_layer_split(model_cfg, num_stages)?
    };

    let mut first_layer = 0;
    let mut stages = Vec::with_capacity(num_stages);
    let mut budgets = Vec::with_capacity(num_stages);
    let mut prefix_slots = usize::MAX;
    for (stage, &num_layers) in counts.iter().enumerate() {
        let (budget, stage_prefix_slots) = budget_of(first_layer, num_layers, stage);
        prefix_slots = prefix_slots.min(stage_prefix_slots);
        let share = share_of(first_layer, num_layers, stage);
        let kv_layers = share.kv_layers(model_cfg);
        // A stage without KDA layers has no snapshot to hold and would report zero slots, which
        // switches the cache off for the whole pipeline.
        if snapshot_slots > 0 && share.kda_layers(model_cfg) == 0 {
            bail!(
                "pipeline stage {stage} (layers {first_layer}..{}) holds no KDA layer, so the prefix \
                 cache has no snapshot slots on it; use fewer stages or --no-prefix-cache",
                first_layer + num_layers
            );
        }
        stages.push(PpStage {
            stage,
            device_id: cards[stage].device_id,
            first_layer,
            num_layers,
            kv_layers,
            estimated_weights_bytes: budget.estimated_weights_bytes,
            usable_vram_bytes: budget.usable_vram_bytes,
            num_kv_blocks: (kv_layers > 0).then_some(budget.num_kv_blocks),
            kv_block_bytes: budget.kv_block_bytes,
            reserved_bytes: budget.activation_workspace_bytes + budget.gdn_state_bytes,
        });
        budgets.push(budget);
        first_layer += num_layers;
    }
    let bottleneck_stage = (0..num_stages)
        .min_by_key(|&s| stages[s].num_kv_blocks.unwrap_or(usize::MAX))
        .unwrap_or(0);
    let bottleneck_budget = budgets.swap_remove(bottleneck_stage);
    Ok((
        PpStagePlan {
            stages,
            bottleneck_stage,
        },
        bottleneck_budget,
        prefix_slots,
    ))
}

#[cfg(test)]
#[path = "pp_stages_bound_tests.rs"]
mod bound_tests;
#[cfg(test)]
#[path = "pp_stages_glm_tests.rs"]
mod glm_tests;
#[cfg(test)]
#[path = "pp_stages_prefix_tests.rs"]
mod prefix_tests;
#[cfg(test)]
#[path = "pp_stages_split_tests.rs"]
mod split_tests;
#[cfg(test)]
#[path = "pp_stages_tests.rs"]
mod tests;
