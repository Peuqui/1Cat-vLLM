// SPDX-License-Identifier: Apache-2.0
// `Glm5RunnerConfig::from_plan` on a real plan: GLM-5.3-Flash on five cards (three V100 and two
// RTX 8000, devices 1, 3, 4, 0, 2). No GPU needed: `SM70ExecutionPlan::resolve` takes
// the card list as data. The fixtures are those of `onecat-plan/src/pp_stages_tests.rs`.

use anyhow::Result;
use onecat_ops::DeviceInfo;
use onecat_plan::fixtures::{glm_config, pp_config, rtx8000, v100};
use onecat_plan::{
    EngineConfig, GlmScratchDims, HostMemory, SM70ExecutionPlan, StageLayout, glm_max_batch,
};

use super::layer::collective_comm;
use super::runner::check_rank_pack;
use super::{Glm5LayerSpec, Glm5RunnerConfig};
use crate::blocks::resolve_max_batch;

#[test]
fn runner_config_follows_the_pp5_plan_of_five_cards() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        enable_prefix_cache: false,
        ..pp_config(&cards).unwrap()
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    let stages = plan.pp_stages.as_ref().expect("pipeline plan");
    let runner = Glm5RunnerConfig::from_plan(&plan, &glm_config()?)?;
    // Every stage allocates the bottleneck stage's block count, stage 4 (the last RTX) included.
    assert_eq!(runner.kv_blocks, plan.vram.num_kv_blocks);
    assert_eq!(runner.kv_blocks, stages.stages[4].num_kv_blocks.unwrap());
    assert_eq!(runner.block_size, plan.block_size);
    assert_eq!(runner.max_context, plan.max_context);
    assert_eq!(
        runner.max_step_tokens,
        plan.prefill_chunk.max(runner.max_batch)
    );
    // The planner's split of the last stage, the layers the pack of that stage must hold.
    assert_eq!(
        stages.stages[4].first_layer..stages.stages[4].first_layer + stages.stages[4].num_layers,
        34..45
    );
    Ok(())
}

/// The runner takes the snapshot slots the plan reserved, and a plan that reserved none has none
/// to take: the cache is refused there.
#[test]
fn runner_config_takes_the_snapshot_slots_and_refuses_what_it_does_not_serve() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        ..pp_config(&cards).unwrap()
    };
    let mut plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    assert!(plan.enable_prefix_cache);
    let slots = plan.prefix_state.l1_gpu_slots;
    assert!(slots >= plan.max_concurrency);
    assert_eq!(
        Glm5RunnerConfig::from_plan(&plan, &glm_config()?)?.prefix_slots,
        slots
    );

    plan.prefix_state.l1_gpu_slots = 0;
    let error = Glm5RunnerConfig::from_plan(&plan, &glm_config()?)
        .unwrap_err()
        .to_string();
    assert!(error.contains("--no-prefix-cache"), "{error}");
    plan.prefix_state.l1_gpu_slots = slots;
    plan.enable_prefix_cache = false;
    assert_eq!(
        Glm5RunnerConfig::from_plan(&plan, &glm_config()?)?.prefix_slots,
        0
    );
    Ok(())
}

/// The planner's config for a pipeline with the stage widths `widths` (`1,2,2`: one card, then two
/// stages of two cards, on devices 1, 3, 4, 0, 2).
fn wide_config(widths: &str, cards: &[DeviceInfo]) -> Result<EngineConfig> {
    Ok(EngineConfig {
        stage_layout: StageLayout::parse(widths)?,
        max_concurrency: 1,
        gpu_memory_util: 0.97,
        prefill_chunk: 2048,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        enable_prefix_cache: false,
        host_memory: HostMemory {
            embed_on_host: true,
            ..HostMemory::default()
        },
        ..pp_config(cards)?
    })
}

/// A stage of two cards runs half of the heads and half of every intermediate width: the runner's
/// config carries them, the layer specs are cut from them, and the planner's scratch is sized with
/// the same numbers.
#[test]
fn a_stage_of_two_cards_gets_half_the_heads_and_widths() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let model = glm_config()?;
    let config = wide_config("1,2,2", &cards)?;
    // (stage, width, KDA heads, MLA heads, dense inter, shared inter, routed inter)
    for (stage, width, kda, mla, dense, shared, routed) in [
        (0, 1, 64, 64, 12_288, 2048, 2048),
        (1, 2, 32, 32, 6144, 1024, 1024),
        (2, 2, 32, 32, 6144, 1024, 1024),
    ] {
        let plan = SM70ExecutionPlan::resolve(&config.for_stage(stage)?, &cards, &model)?;
        let runner = Glm5RunnerConfig::from_plan(&plan, &model)?;
        let tp = runner.tp;
        assert_eq!(
            (tp.width, tp.kda_heads, tp.mla_heads, tp.dense_inter),
            (width, kda, mla, dense),
            "stage {stage}"
        );
        assert_eq!(
            (tp.shared_inter, tp.moe_inter),
            (shared, routed),
            "stage {stage}"
        );

        let spec = Glm5LayerSpec::from_model_config(&model, &tp);
        assert_eq!(spec.kda.num_heads as usize, kda, "stage {stage}");
        assert_eq!(spec.mla.num_heads as usize, mla, "stage {stage}");
        assert_eq!(spec.dense_inter as usize, dense, "stage {stage}");
        assert_eq!(spec.moe.shared_inter as usize, shared, "stage {stage}");
        // The scratch is the planner's formula at the same width, and agrees with the specs.
        let dims = spec.scratch_dims();
        assert_eq!(dims, GlmScratchDims::from_model_config(&model, &tp));
        assert_eq!(
            (
                dims.kda_heads,
                dims.mla.heads,
                dims.dense_inter,
                dims.shared_inter
            ),
            (kda, mla, dense, shared)
        );
    }
    Ok(())
}

/// A width that does not divide a model dimension is an error naming the dimension, not a runner
/// with rounded-down heads.
#[test]
fn a_width_that_does_not_divide_the_heads_is_an_error_naming_them() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let model = glm_config()?;
    let plan =
        SM70ExecutionPlan::resolve(&wide_config("1,2,2", &cards)?.for_stage(1)?, &cards, &model)?;
    for what in ["KDA value heads", "attention heads"] {
        let mut odd = glm_config()?;
        match what {
            "KDA value heads" => odd.linear_num_value_heads = 63,
            _ => odd.num_attention_heads = 63,
        }
        let error = Glm5RunnerConfig::from_plan(&plan, &odd)
            .unwrap_err()
            .to_string();
        assert!(error.contains("TP2") && error.contains(what), "{error}");
    }
    Ok(())
}

/// A stage of one card starts no collective and needs no communicator; a wider stage without one
/// is an error naming the block that wanted to sum its output.
#[test]
fn only_a_stage_of_several_cards_needs_a_communicator() {
    assert!(
        collective_comm(1, None, "GLM MoE output all_reduce")
            .unwrap()
            .is_none()
    );
    for width in [2, 4, 8] {
        let Err(error) = collective_comm(width, None, "GLM MoE output all_reduce") else {
            panic!("width {width} without a communicator must fail");
        };
        let error = error.to_string();
        assert!(error.contains("GLM MoE output all_reduce"), "{error}");
    }
}

/// The runner of rank `r` takes only the pack file of rank `r` of a pack cut for its stage width.
#[test]
fn a_rank_takes_only_its_own_slice_of_a_pack_of_its_width() {
    assert!(check_rank_pack((0, 1), 0, 1).is_ok());
    assert!(check_rank_pack((1, 2), 1, 2).is_ok());
    // A pack cut for one card cannot serve a stage of two, nor rank 1 the file of rank 0.
    assert!(check_rank_pack((0, 1), 0, 2).is_err());
    assert!(check_rank_pack((0, 2), 1, 2).is_err());
    assert!(check_rank_pack((0, 2), 0, 1).is_err());
    assert!(check_rank_pack((2, 2), 2, 2).is_err());
}

/// The first stage binds its vision tower for one card, so a first stage of two cards builds no
/// runner for a load with a tower; a text-only load and a wider later stage do.
#[test]
fn a_first_stage_of_two_cards_takes_no_vision_tower() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let text = glm_config()?;
    let mut with_tower = glm_config()?;
    with_tower.vision_workspace = Some(Default::default());
    let config = wide_config("2,2,1", &cards)?;
    let first = SM70ExecutionPlan::resolve(&config.for_stage(0)?, &cards, &text)?;
    Glm5RunnerConfig::from_plan(&first, &text)?;
    let error = Glm5RunnerConfig::from_plan(&first, &with_tower)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("first stage of one card") && error.contains("TP2"),
        "{error}"
    );
    let later = SM70ExecutionPlan::resolve(&config.for_stage(1)?, &cards, &text)?;
    Glm5RunnerConfig::from_plan(&later, &with_tower)?;
    Ok(())
}

/// A plan with draft tokens makes a speculative runner: the draft length is the plan's, and the
/// largest step is the verify step of every sequence when that is more than the prefill chunk.
#[test]
fn runner_config_takes_the_draft_length_and_sizes_the_verify_step() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        enable_prefix_cache: false,
        ..pp_config(&cards).unwrap()
    };
    let mut plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    plan.mtp_steps = 3;
    plan.prefill_chunk = 8;
    let runner = Glm5RunnerConfig::from_plan(&plan, &glm_config()?)?;
    assert_eq!(runner.spec_tokens, 3);
    assert_eq!(runner.max_step_tokens, runner.max_batch * (1 + 3));
    Ok(())
}

/// The planner sizes the stages with `glm_max_batch(config.max_concurrency)`, the runner with the
/// same function of the plan's concurrency: the two agree for every concurrency, with the graph
/// buckets (which the shared `resolve_max_batch` of the other families reads) on and off.
#[test]
fn planner_and_runner_share_one_max_batch() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    for (max_concurrency, enable_cudagraph) in [(1, true), (3, true), (4, false), (8, true)] {
        let config = EngineConfig {
            max_concurrency,
            enable_cudagraph,
            enable_prefix_cache: false,
            gpu_memory_util: 0.97,
            // One planner prices the V100 and the RTX stages, which no single backend library serves.
            strict_plan: false,
            ..pp_config(&cards).unwrap()
        };
        let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
        assert_eq!(plan.max_concurrency, max_concurrency);
        let runner = Glm5RunnerConfig::from_plan(&plan, &glm_config()?)?;
        assert_eq!(runner.max_batch, resolve_max_batch(&plan));
        assert_eq!(runner.max_batch, glm_max_batch(max_concurrency));
    }
    Ok(())
}
