// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pipeline-parallel stage planning: which layers each stage holds and how many
// KV blocks every stage can afford; the shared block pool is the bottleneck stage's.

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::DeviceInfo;
use serde::{Deserialize, Serialize};

use crate::accel::SpecAccelPolicy;
use crate::capacity::VramBudget;
use crate::config::EngineConfig;
use crate::deepseek_layout::{dsv41_default_pp_split, dsv41_stage_comp_cache_ratios};
use crate::generic_budget::compute_generic_vram_budget;
use crate::model_config::{LayerKind, ModelConfig, ModelFamily};
use crate::vram_budget::MIN_PLANNED_KV_BLOCKS;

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
    /// VRAM this stage needs on each of its cards: weights, working buffers, recurrent state and
    /// the fewest KV blocks a plan accepts. The stage sizes its KV pool from what it finds free
    /// after loading.
    pub required_vram_bytes: u64,
    /// KV blocks this stage can hold; `None` when it has no KV layer.
    pub num_kv_blocks: Option<usize>,
}

/// How the layers of a loaded stage compare with the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageLayers {
    AsPlanned,
    /// The pack holds other layers than the plan's split gives this stage; the plan's numbers for
    /// the stage are then only an estimate.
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
    /// stays valid ([`StageLayers::Differs`]); only a range outside the model is refused. Other
    /// stages' ranges are not known to this process, so overlaps between stages are not checked.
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

    /// Fails unless card `device_id` of `stage` has the VRAM free that the stage cannot run
    /// without. The stages plan from total VRAM only, so a card that foreign processes already fill
    /// would otherwise run out of memory in the middle of loading, with no hint at the cause.
    pub fn check_card_free(
        &self,
        stage: usize,
        device_id: i32,
        free_vram_bytes: u64,
    ) -> Result<()> {
        const GIB: f64 = (1u64 << 30) as f64;
        let planned = self.stage_of(stage)?;
        if free_vram_bytes < planned.required_vram_bytes {
            bail!(
                "stage {stage}: GPU {device_id} has {:.2} GiB free but the stage needs {:.2} GiB; \
                 free the card (another process holds memory on it) or lower --max-context or \
                 --max-concurrency",
                free_vram_bytes as f64 / GIB,
                planned.required_vram_bytes as f64 / GIB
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
/// DeepSeek-V4.1 takes its legal-cut defaults ([`dsv41_default_pp_split`]); every other case is the
/// even split with the earlier stages one layer longer, which keeps the compute of the stages as
/// equal as layers allow. `onecat_weights::resolve_pp_partition(.., None)` gives the same split (a
/// test in onecat-cli compares them for every stage count) and refuses the stage counts of the
/// 40-layer checkpoint that have no legal default.
pub fn pipeline_layer_split(model_cfg: &ModelConfig, num_stages: usize) -> Result<Vec<usize>> {
    let num_layers = model_cfg.num_hidden_layers;
    if num_stages == 0 || num_layers < num_stages {
        bail!("cannot split {num_layers} layers over {num_stages} pipeline stages");
    }
    let tuned = match model_cfg.family {
        ModelFamily::DeepseekV41 => dsv41_default_pp_split(num_layers, num_stages),
        _ => None,
    };
    Ok(tuned.unwrap_or_else(|| {
        let (base, extra) = (num_layers / num_stages, num_layers % num_stages);
        (0..num_stages)
            .map(|stage| base + usize::from(stage < extra))
            .collect()
    }))
}

/// Budget of one stage on its card, with the prefix-state slots the stage can hold next to it.
#[allow(clippy::too_many_arguments)]
fn stage_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    prefix_ratio: f32,
    share: StageShare,
    card: &StageCard,
) -> (VramBudget, usize) {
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

/// Plans the stages of a pipeline-parallel run on `cards` (one per stage, in stage order) and
/// returns it with the budget of the bottleneck stage, whose block count the whole pipeline shares,
/// and the prefix-state slots of the stage that can hold the fewest (every stage keeps its part of
/// a cached prefix's state, so the pipeline shares that count too).
pub(crate) fn plan_pp_stages(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    prefix_ratio: f32,
    cards: &[StageCard],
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
            spec_budget,
            dcp_size,
            prefill_chunk,
            prefix_ratio,
            share_of(first_layer, num_layers, stage),
            &cards[stage],
        )
    };
    let counts = pipeline_layer_split(model_cfg, num_stages)?;

    let mut first_layer = 0;
    let mut stages = Vec::with_capacity(num_stages);
    let mut budgets = Vec::with_capacity(num_stages);
    let mut prefix_slots = usize::MAX;
    for (stage, &num_layers) in counts.iter().enumerate() {
        let (budget, stage_prefix_slots) = budget_of(first_layer, num_layers, stage);
        prefix_slots = prefix_slots.min(stage_prefix_slots);
        let kv_layers = share_of(first_layer, num_layers, stage).kv_layers(model_cfg);
        stages.push(PpStage {
            stage,
            device_id: cards[stage].device_id,
            first_layer,
            num_layers,
            kv_layers,
            estimated_weights_bytes: budget.estimated_weights_bytes,
            required_vram_bytes: budget.estimated_weights_bytes
                + budget.activation_workspace_bytes
                + budget.gdn_state_bytes
                + MIN_PLANNED_KV_BLOCKS as u64 * budget.kv_block_bytes,
            num_kv_blocks: (kv_layers > 0).then_some(budget.num_kv_blocks),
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
#[path = "pp_stages_tests.rs"]
mod tests;
