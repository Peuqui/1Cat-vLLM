// SPDX-License-Identifier: Apache-2.0
// `Glm5RunnerConfig::from_plan` on a real plan: GLM-5.3-Flash on five cards (three V100 and two
// RTX 8000, devices 1, 3, 4, 0, 2). No GPU needed: `SM70ExecutionPlan::resolve` takes
// the card list as data. The fixtures are those of `onecat-plan/src/pp_stages_tests.rs`.

use anyhow::Result;
use onecat_plan::fixtures::{glm_config, pp_config, rtx8000, v100};
use onecat_plan::{EngineConfig, SM70ExecutionPlan, glm_max_batch};

use super::Glm5RunnerConfig;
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
        ..pp_config(&cards)
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    let stages = plan.pp_stages.as_ref().expect("pipeline plan");
    let runner = Glm5RunnerConfig::from_plan(&plan)?;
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
        ..pp_config(&cards)
    };
    let mut plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    assert!(plan.enable_prefix_cache);
    let slots = plan.prefix_state.l1_gpu_slots;
    assert!(slots >= plan.max_concurrency);
    assert_eq!(Glm5RunnerConfig::from_plan(&plan)?.prefix_slots, slots);

    plan.prefix_state.l1_gpu_slots = 0;
    let error = Glm5RunnerConfig::from_plan(&plan).unwrap_err().to_string();
    assert!(error.contains("--no-prefix-cache"), "{error}");
    plan.prefix_state.l1_gpu_slots = slots;
    plan.enable_prefix_cache = false;
    assert_eq!(Glm5RunnerConfig::from_plan(&plan)?.prefix_slots, 0);
    Ok(())
}

/// A GLM stage is one device, and the first stage binds its vision tower for that device. A plan
/// that gives a stage two devices builds no runner, so no tower runs on one rank of two.
#[test]
fn a_plan_with_two_devices_per_stage_builds_no_runner() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        enable_prefix_cache: false,
        ..pp_config(&cards)
    };
    let mut plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    plan.tp_size = 2;
    let error = Glm5RunnerConfig::from_plan(&plan).unwrap_err().to_string();
    assert!(
        error.contains("one device per pipeline stage") && error.contains("TP=2"),
        "{error}"
    );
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
        ..pp_config(&cards)
    };
    let mut plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    plan.mtp_steps = 3;
    plan.prefill_chunk = 8;
    let runner = Glm5RunnerConfig::from_plan(&plan)?;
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
            ..pp_config(&cards)
        };
        let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
        assert_eq!(plan.max_concurrency, max_concurrency);
        let runner = Glm5RunnerConfig::from_plan(&plan)?;
        assert_eq!(runner.max_batch, resolve_max_batch(&plan));
        assert_eq!(runner.max_batch, glm_max_batch(max_concurrency));
    }
    Ok(())
}
