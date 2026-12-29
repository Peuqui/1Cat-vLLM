// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Pipeline plans bound to the layer split a weight pack records.

use anyhow::Result;
use onecat_ops::DeviceInfo;

use crate::config::EngineConfig;
use crate::fixtures::{deepseek_config, glm_config, pp_config, rtx8000, v100};
use crate::model_config::ModelConfig;
use crate::plan::SM70ExecutionPlan;
use crate::stage_layout::StageLayout;

/// One stage per card, bound to `split` when one is given.
fn plan_of(
    model: &ModelConfig,
    cards: &[DeviceInfo],
    split: Option<&[usize]>,
) -> Result<SM70ExecutionPlan> {
    plan_on(model, cards, pp_config(cards)?.stage_layout, split)
}

/// The stages of `layout` on `cards`, bound to `split` when one is given.
fn plan_on(
    model: &ModelConfig,
    cards: &[DeviceInfo],
    layout: StageLayout,
    split: Option<&[usize]>,
) -> Result<SM70ExecutionPlan> {
    let mut config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        mtp_steps: 0,
        enable_prefix_cache: false,
        // The planner prices RTX stages here, which the default backend library does not serve.
        strict_plan: false,
        stage_layout: layout,
        ..pp_config(cards)?
    };
    if let Some(split) = split {
        config.stage_layout = config.stage_layout.with_layer_split(split.to_vec())?;
    }
    SM70ExecutionPlan::resolve(&config, cards, model)
}

fn rtx_cards(count: i32) -> Vec<DeviceInfo> {
    (0..count).map(rtx8000).collect()
}

/// A stage counts its blocks after loading from the plan's block size and reserve. A pack with
/// another split than the plan would choose holds other layers, so the plan has to be made for
/// the pack's layers: here stage 1 holds three latent-attention layers, not two.
#[test]
fn a_glm_plan_prices_the_layers_the_pack_holds() {
    let model = glm_config().unwrap();
    let cards = rtx_cards(5);
    let chosen = plan_of(&model, &cards, None).unwrap().pp_stages.unwrap();
    let recorded = [11, 9, 9, 9, 7];
    let bound = plan_of(&model, &cards, Some(&recorded)).unwrap();
    let stages = bound.pp_stages.as_ref().unwrap();
    assert_eq!(stages.layer_counts(), recorded);

    let (held, planned) = (&stages.stages[1], &chosen.stages[1]);
    assert_eq!((held.first_layer, held.kv_layers), (11, 3));
    assert_eq!(planned.kv_layers, 2);
    assert_eq!(held.kv_block_bytes * 2, planned.kv_block_bytes * 3);
    // The same memory after loading holds fewer of the larger blocks: the chosen split's numbers
    // would hand out blocks the card has no room for.
    let free = 6 << 30;
    let arena = held.estimated_weights_bytes;
    let carried = held.for_loaded_stage(arena, free).unwrap();
    let miscounted = planned.for_loaded_stage(arena, free).unwrap();
    assert!(carried < miscounted, "{carried} blocks, {miscounted}");

    // Binding the split the plan chose itself changes no number.
    let same = plan_of(&model, &cards, Some(&chosen.layer_counts())).unwrap();
    assert_eq!(
        serde_json::to_value(same.pp_stages.unwrap()).unwrap(),
        serde_json::to_value(&chosen).unwrap()
    );
}

#[test]
fn a_recorded_split_binds_the_plan_of_every_family() {
    let model = deepseek_config().unwrap();
    let cards = rtx_cards(8);
    let layers = |split| {
        let layout = StageLayout::uniform(2, 4).unwrap();
        let plan = plan_on(&model, &cards, layout, split).unwrap();
        plan.pp_stages.unwrap().layer_counts()
    };
    assert_eq!(layers(None), [8, 12, 12, 8]);
    assert_eq!(layers(Some(&[14, 6, 8, 12])), [14, 6, 8, 12]);
}

#[test]
fn a_split_of_another_layer_count_than_the_model_is_refused() {
    let split = [9, 9, 9, 9, 8];
    let err = plan_of(&glm_config().unwrap(), &rtx_cards(5), Some(&split))
        .unwrap_err()
        .to_string();
    assert!(err.contains("44 layers, the model 45"), "{err}");
}

/// The auto-packer is handed a split only where its own default would cut other stages, so the
/// cached packs of the families with one split keep their name.
#[test]
fn a_pack_is_told_the_split_only_where_the_default_differs() {
    let split_for = |model: &ModelConfig, cards: &[DeviceInfo], bound| {
        let plan = plan_of(model, cards, bound).unwrap();
        plan.pack_layer_split(model).unwrap()
    };
    let glm = glm_config().unwrap();
    let mixed = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    assert_eq!(
        split_for(&glm, &mixed, None).as_deref(),
        Some("9,7,7,11,11")
    );
    assert_eq!(split_for(&glm, &rtx_cards(5), Some(&[9; 5])), None);
    let deepseek = deepseek_config().unwrap();
    let layout = StageLayout::uniform(2, 4).unwrap();
    let plan = plan_on(&deepseek, &rtx_cards(8), layout, None).unwrap();
    assert_eq!(plan.pack_layer_split(&deepseek).unwrap(), None);
}
