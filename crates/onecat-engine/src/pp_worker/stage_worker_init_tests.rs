// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The KV blocks a pipeline stage recounts from its real weight arena and the memory free after it.

mod loaded_stage_blocks {
    use std::borrow::Cow;

    use anyhow::bail;
    use onecat_ops::DeviceInfo;
    use onecat_plan::fixtures::{glm_config, pp_config, rtx8000, v100};
    use onecat_plan::{EngineConfig, ModelFamily, SM70ExecutionPlan};

    use super::super::{check_held_layers, plan_after_load, plan_for_loaded_stage};

    fn five_cards() -> [DeviceInfo; 5] {
        [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
    }

    fn five_card_config(pp_stage: usize) -> EngineConfig {
        EngineConfig {
            max_concurrency: 4,
            gpu_memory_util: 0.97,
            mtp_steps: 0,
            enable_prefix_cache: false,
            // One planner prices the V100 and the RTX stages, which no single backend library serves.
            strict_plan: false,
            ..pp_config(&five_cards())
                .unwrap()
                .for_stage(pp_stage)
                .unwrap()
        }
    }

    fn five_card_plan(pp_stage: usize) -> SM70ExecutionPlan {
        let config = five_card_config(pp_stage);
        SM70ExecutionPlan::resolve(&config, &five_cards(), &glm_config().unwrap()).unwrap()
    }

    #[test]
    fn a_stage_with_a_larger_arena_than_estimated_runs_with_fewer_blocks_than_the_plan() {
        let plan = five_card_plan(2);
        let stage = &plan.pp_stages.as_ref().unwrap().stages[2];
        // The plan carries the sizing stage's blocks; stage 2 could hold more, but its real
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
        let plan = five_card_plan(2);
        let stage = &plan.pp_stages.as_ref().unwrap().stages[2];
        assert!(plan_for_loaded_stage(&plan, 2, stage.usable_vram_bytes, 0).is_err());
    }

    #[test]
    fn a_recount_of_a_stage_the_plan_does_not_have_is_refused() {
        let plan = five_card_plan(2);
        let err = plan_for_loaded_stage(&plan, 5, 0, 0)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no pipeline stage 5"), "{err}");
    }

    /// The plan lists neither the CUDA contexts nor the buffers of a collective group. They are
    /// allocated before the weights, so the recount sees them as memory that is no longer free:
    /// as long as they fit the share `gpu_memory_util` leaves it takes nothing from the KV cache.
    #[test]
    fn contexts_and_group_buffers_cost_blocks_only_beyond_the_share_left_free() {
        let plan = five_card_plan(2);
        let stage = &plan.pp_stages.as_ref().unwrap().stages[2];
        let total = five_cards()
            .iter()
            .find(|card| card.device_id == stage.device_id)
            .unwrap()
            .total_vram_bytes;
        let left_free = total - stage.usable_vram_bytes;
        let arena = stage.estimated_weights_bytes;
        let blocks = |taken: u64| {
            stage
                .for_loaded_stage(arena, total - arena - taken)
                .unwrap()
        };
        let planned = stage.num_kv_blocks.unwrap();
        assert_eq!(blocks(left_free / 2), planned);
        assert_eq!(blocks(left_free), planned);
        let beyond = 100 * stage.kv_block_bytes;
        assert!(blocks(left_free + beyond) < planned);
        assert!(planned - blocks(left_free + beyond) <= 101);
    }

    /// Stage 0 runs with the smallest count of the recounted stages, and the context ends where
    /// those blocks end.
    #[test]
    fn the_smallest_recounted_stage_bounds_the_context() {
        // Without an explicit context the plan's limit is what its blocks hold.
        let mut config = five_card_config(0);
        config.max_context = 0;
        let plan =
            SM70ExecutionPlan::resolve(&config, &five_cards(), &glm_config().unwrap()).unwrap();
        let stages = &plan.pp_stages.as_ref().unwrap().stages;
        // Stage 3 finds half the plan's blocks' worth of its own memory taken; the others fit.
        let loaded: Vec<usize> = stages
            .iter()
            .map(|stage| {
                let arena = stage.estimated_weights_bytes;
                let own = stage.num_kv_blocks.unwrap();
                let taken = if stage.stage == 3 {
                    (own - plan.vram.num_kv_blocks / 2) as u64 * stage.kv_block_bytes
                } else {
                    0
                };
                let free = stage.usable_vram_bytes - arena - taken;
                plan_for_loaded_stage(&plan, stage.stage, arena, free)
                    .unwrap()
                    .vram
                    .num_kv_blocks
            })
            .collect();
        let smallest = *loaded.iter().min().unwrap();
        assert_eq!(smallest, loaded[3]);
        assert!(smallest < plan.vram.num_kv_blocks);

        let mut bounded = plan.clone();
        bounded.reconcile_context(&config, smallest).unwrap();
        assert_eq!(bounded.max_context, smallest * plan.block_size);
        // An explicit context above it is refused under a strict plan.
        config.max_context = smallest * plan.block_size + 1;
        config.strict_plan = true;
        assert!(plan.clone().reconcile_context(&config, smallest).is_err());
    }

    /// A stage recounts its blocks from the plan's numbers for its layers: with other layers in the
    /// arena those numbers are wrong, so the stage does not start. A family that keeps the plan's
    /// count runs the pack's layers, as before.
    #[test]
    fn a_recounting_stage_refuses_layers_the_plan_did_not_price() {
        let plan = five_card_plan(2);
        let stages = plan.pp_stages.as_ref().unwrap();
        let own = &stages.stages[2];
        let planned = own.first_layer..own.first_layer + own.num_layers;
        let other = planned.start..planned.end + 1;
        for family in [ModelFamily::Glm5Next, ModelFamily::DeepseekV41] {
            check_held_layers(stages, family, 2, &planned).unwrap();
            // Layers outside the model are refused for every family.
            assert!(check_held_layers(stages, family, 2, &(40..50)).is_err());
        }
        check_held_layers(stages, ModelFamily::DeepseekV41, 2, &other).unwrap();
        let err = check_held_layers(stages, ModelFamily::Glm5Next, 2, &other)
            .unwrap_err()
            .to_string();
        assert!(err.contains("holds layers 16..24"), "{err}");
    }

    /// The recount is new with GLM-5.3. The pipeline stages of the families that ran before it
    /// keep the plan's block count and their card is not measured: nothing was measured for
    /// them. The same loaded stage (an arena that leaves room for half the plan's blocks) goes
    /// through the branch of `load_stage_runner` once per family.
    #[test]
    fn only_glm_stages_recount_their_blocks() {
        let plan = five_card_plan(2);
        let stage = &plan.pp_stages.as_ref().unwrap().stages[2];
        let free = stage.usable_vram_bytes - stage.estimated_weights_bytes;
        let grown = (stage.num_kv_blocks.unwrap() - plan.vram.num_kv_blocks / 2) as u64
            * stage.kv_block_bytes;
        let arena = stage.estimated_weights_bytes + grown;

        assert!(ModelFamily::Glm5Next.capabilities().pp_stage_recounts_kv);
        let glm = plan_after_load(&plan, ModelFamily::Glm5Next, 2, arena, || Ok(free - grown));
        assert!(glm.unwrap().vram.num_kv_blocks < plan.vram.num_kv_blocks);
        // A GLM stage whose card cannot be measured fails instead of keeping the plan.
        let unmeasured =
            plan_after_load(&plan, ModelFamily::Glm5Next, 2, arena, || bail!("no card"));
        assert!(unmeasured.is_err());

        for family in [
            ModelFamily::Qwen35Dense,
            ModelFamily::Gemma4,
            ModelFamily::Qwen4Moe,
            ModelFamily::DeepseekV41,
            ModelFamily::Inkling2,
            ModelFamily::Mistral5,
            ModelFamily::MuseGlimmer,
        ] {
            assert!(!family.capabilities().pp_stage_recounts_kv, "{family:?}");
            let kept = plan_after_load(&plan, family, 2, arena, || {
                bail!("the card of a {family:?} stage was measured")
            })
            .unwrap();
            assert!(matches!(kept, Cow::Borrowed(_)), "{family:?}");
            assert_eq!(kept.vram.num_kv_blocks, plan.vram.num_kv_blocks);
        }
    }
}
