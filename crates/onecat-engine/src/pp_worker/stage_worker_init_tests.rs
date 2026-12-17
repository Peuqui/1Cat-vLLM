// SPDX-License-Identifier: Apache-2.0
// Guards where the planned-VRAM precondition of a pipeline stage sits. The check needs a card, so
// the placement is verified on the source: a call in the non-pipeline engine path never runs.

const STAGE_INIT: &str = include_str!("stage_worker_init.rs");
const RANK_INIT: &str = include_str!("../engine/rank_worker_init.rs");

#[test]
fn stage_path_checks_the_card_before_loading_weights() {
    let body = STAGE_INIT
        .split("#[cfg(test)]")
        .next()
        .expect("source has a body");
    let check = body
        .find("check_card_free(")
        .expect("the pipeline stage path must check its card is free");
    let load = body
        .find("WeightArena::load_rank(")
        .expect("the stage path loads the arena");
    assert!(check < load, "the card check must precede the weight load");
}

#[test]
fn non_pipeline_engine_path_has_no_pipeline_card_check() {
    // `rank_worker_init` only runs for pp_size == 1 (the PP branch of `OnecatEngine::start`
    // returns before any rank worker is spawned), so a pipeline check there is dead code.
    assert!(!RANK_INIT.contains("check_card_free"));
}

mod loaded_stage_blocks {
    use onecat_plan::fixtures::{glm_config, pp_config, rtx8000, v100};
    use onecat_plan::{EngineConfig, SM70ExecutionPlan};

    use super::super::plan_for_loaded_stage;

    fn mini_plan(pp_stage: usize) -> SM70ExecutionPlan {
        let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
        let config = EngineConfig {
            pp_stage,
            max_concurrency: 4,
            gpu_memory_util: 0.97,
            ..pp_config(&cards)
        };
        SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap()
    }

    #[test]
    fn a_stage_with_a_larger_arena_than_estimated_runs_with_fewer_blocks_than_the_plan() {
        let plan = mini_plan(2);
        let stage = &plan.pp_stages.as_ref().unwrap().stages[2];
        // The plan carries the bottleneck stage's blocks; stage 2 could hold more, but its real
        // arena and the memory left decide. Free memory just covers the estimate.
        let free = stage.usable_vram_bytes - stage.estimated_weights_bytes;
        let fits = plan_for_loaded_stage(&plan, 2, stage.estimated_weights_bytes, free).unwrap();
        assert_eq!(fits.vram.num_kv_blocks, plan.vram.num_kv_blocks);

        // A real arena that leaves the stage room for only half the plan's blocks.
        let grown = (stage.num_kv_blocks.unwrap() - plan.vram.num_kv_blocks / 2) as u64
            * stage.kv_block_bytes;
        let loaded = plan_for_loaded_stage(
            &plan,
            2,
            stage.estimated_weights_bytes + grown,
            free - grown,
        )
        .unwrap();
        assert!(loaded.vram.num_kv_blocks < plan.vram.num_kv_blocks);
        assert_eq!(loaded.vram.kv_block_bytes, stage.kv_block_bytes);
        assert_eq!(
            loaded.vram.kv_capacity_tokens,
            (loaded.vram.num_kv_blocks - 1) * plan.block_size
        );
    }

    #[test]
    fn a_stage_that_cannot_carry_the_minimum_fails_instead_of_allocating_it() {
        let plan = mini_plan(2);
        let stage = &plan.pp_stages.as_ref().unwrap().stages[2];
        assert!(plan_for_loaded_stage(&plan, 2, stage.usable_vram_bytes, 0).is_err());
    }
}
