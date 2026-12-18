// SPDX-License-Identifier: Apache-2.0
// `Glm5RunnerConfig::from_plan` on a real plan: GLM-5.3-Flash on five cards (three V100 and two
// RTX 8000, devices 1, 3, 4, 0, 2). No GPU needed: `SM70ExecutionPlan::resolve` takes
// the card list as data. The fixtures are those of `onecat-plan/src/pp_stages_tests.rs`.

use anyhow::Result;
use onecat_plan::fixtures::{glm_config, pp_config, rtx8000, v100};
use onecat_plan::{DEFAULT_PREFIX_SNAPSHOT_SLOTS, EngineConfig, SM70ExecutionPlan, glm_max_batch};

use super::Glm5RunnerConfig;
use crate::blocks::resolve_max_batch;

#[test]
fn runner_config_follows_the_pp5_plan_of_the_mini() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    let stages = plan.pp_stages.as_ref().expect("pipeline plan");

    // The default config asks for the prefix cache and the plan keeps it: the runner gets the
    // snapshot slots the planner budgeted.
    assert!(config.enable_prefix_cache);
    assert!(plan.enable_prefix_cache);
    let runner = Glm5RunnerConfig::from_plan(&plan)?;
    assert_eq!(runner.prefix_slots, stages.prefix_slots);
    // Four sequences, so four slots are the floor; the planner keeps what the context leaves.
    assert!(runner.prefix_slots >= 4.max(DEFAULT_PREFIX_SNAPSHOT_SLOTS));
    // Every stage allocates the bottleneck stage's block count, stage 4 (the last RTX) included.
    assert_eq!(runner.kv_blocks, plan.vram.num_kv_blocks);
    assert_eq!(runner.kv_blocks, stages.stages[4].num_kv_blocks.unwrap());
    assert_eq!(runner.spec_tokens, plan.mtp_steps);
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

/// `--no-prefix-cache` leaves the runner without snapshot slots.
#[test]
fn runner_config_without_prefix_cache_has_no_snapshot_slots() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        enable_prefix_cache: false,
        ..pp_config(&cards)
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    assert!(!plan.enable_prefix_cache);
    assert_eq!(Glm5RunnerConfig::from_plan(&plan)?.prefix_slots, 0);
    Ok(())
}

/// Without a pipeline plan (one stage) there are no snapshot slots to hand the runner: that is
/// fine without prefix cache and a loud error with it.
#[test]
fn runner_config_needs_the_pipeline_plan_only_for_the_prefix_cache() -> Result<()> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    let mut plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    plan.pp_stages = None;
    let error = Glm5RunnerConfig::from_plan(&plan).unwrap_err().to_string();
    assert!(error.contains("pipeline plan"), "{error}");
    plan.enable_prefix_cache = false;
    assert_eq!(Glm5RunnerConfig::from_plan(&plan)?.prefix_slots, 0);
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
            gpu_memory_util: 0.97,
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
