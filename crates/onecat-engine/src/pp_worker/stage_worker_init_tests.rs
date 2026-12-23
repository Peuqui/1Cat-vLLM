// SPDX-License-Identifier: Apache-2.0
// The KV blocks a pipeline stage recounts from its real weight arena and the memory free after it.

mod loaded_stage_blocks {
    use std::borrow::Cow;

    use std::sync::Arc;

    use anyhow::bail;
    use onecat_ops::DeviceInfo;
    use onecat_plan::fixtures::{glm_config, pp_config, rtx8000, v100};
    use onecat_plan::vision_switch::vision_switched_on;
    use onecat_plan::{EngineConfig, ModelConfig, ModelFamily, SM70ExecutionPlan};

    use super::super::{plan_after_load, plan_for_loaded_stage, stage_load_options};

    fn five_cards() -> [DeviceInfo; 5] {
        [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
    }

    fn five_card_config(pp_stage: usize) -> EngineConfig {
        EngineConfig {
            pp_stage,
            max_concurrency: 4,
            gpu_memory_util: 0.97,
            mtp_steps: 0,
            enable_prefix_cache: false,
            // One planner prices the V100 and the RTX stages, which no single backend library serves.
            strict_plan: false,
            ..pp_config(&five_cards())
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

    /// The stage 0 pack of a GLM model carries the vision tower; no stage runs it and the plan
    /// does not count it, so a GLM stage loads without it whatever `ONECAT_VISION` says. A stage
    /// of a family with a tower runner follows the switch.
    #[test]
    fn a_glm_stage_loads_without_the_vision_tower_the_plan_does_not_count() {
        let config = five_card_config(0);
        let plan = five_card_plan(0);
        let glm = glm_config().unwrap();
        let shared = Arc::default();

        let load = stage_load_options(&config, &glm, &plan, &shared);
        assert!(!load.load_vision);
        assert_eq!(load.strict_plan, config.strict_plan);
        assert_eq!(load.host_resident, plan.host_resident_tensors(0));

        let with_tower = ModelConfig {
            family: ModelFamily::Qwen4Moe,
            ..glm
        };
        let load = stage_load_options(&config, &with_tower, &plan, &shared);
        assert_eq!(load.load_vision, vision_switched_on());
    }
}

mod drafter_dir {
    use std::path::PathBuf;

    use onecat_plan::fixtures::{pp_config, v100};
    use onecat_plan::{DrafterPlan, EngineConfig, ModelFamily};

    use super::super::stage_draft_dir;

    /// The last stage loads the pack the plan sized its budget for, not one it finds itself.
    #[test]
    fn the_last_glm_stage_loads_the_drafter_the_plan_budgeted() {
        let pack =
            std::env::temp_dir().join(format!("onecat-stage-drafter-{}", std::process::id()));
        std::fs::create_dir_all(pack.join("dflash2")).unwrap();
        std::fs::write(pack.join("dflash2").join("rank0.1cw"), b"other pack").unwrap();
        let config = EngineConfig {
            pp_stage: 1,
            mtp_steps: 4,
            pack_dir: pack.clone(),
            ..pp_config(&[v100(0), v100(1)])
        };
        let planned = DrafterPlan {
            dir: PathBuf::from("/packs/planned"),
            arena_bytes: 1,
            embedding_bytes: 0,
            num_layers: 5,
            hidden_size: 4096,
            intermediate_size: 12288,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            block_size: 8,
            sliding_window: 2048,
            tap_layers: vec![5],
            selector_rank: 0,
        };
        let loaded = stage_draft_dir(&config, ModelFamily::Glm5Next, Some(&planned));
        let without = stage_draft_dir(&config, ModelFamily::Glm5Next, None);
        std::fs::remove_dir_all(&pack).unwrap();
        assert_eq!(loaded, Some(planned.dir));
        assert_eq!(without, None);
    }
}
