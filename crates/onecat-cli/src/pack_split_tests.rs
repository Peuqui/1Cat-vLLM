// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The layer split between plan and pack: a pack made by a run is cut by the plan's split, and the
// plan of a pack follows the split the pack records.

use std::fs;
use std::path::{Path, PathBuf};

use onecat_plan::fixtures::{deepseek_config, glm_config, pp_config, rtx8000};
use onecat_plan::{EngineConfig, ModelConfig, StageLayout};

use crate::cache_cmd::{PackOverlayArgs, bind_layout_to_pack, resolve_model_and_pack};
use crate::preflight::glm_tests::write_glm_raw;
use crate::preflight::{PreflightModel, resolve_preflight_plan};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("onecat_split_{}_{tag}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn with_record(tag: &str, counts: &[usize]) -> Self {
        let dir = Self::new(tag);
        let info = serde_json::json!({ "pp_partition": counts });
        fs::write(dir.0.join("stage_info.json"), info.to_string()).unwrap();
        dir
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn five_stages() -> StageLayout {
    StageLayout::uniform(1, 5).unwrap()
}

#[test]
fn a_layout_takes_the_split_its_pack_records() {
    let glm = glm_config().unwrap();
    let pack = TempDir::with_record("record", &[9; 5]);
    let last = five_stages().at_stage(4).unwrap();
    let bound = bind_layout_to_pack(last, &pack.0, &glm).unwrap();
    assert_eq!(bound.layer_split(), Some(&[9; 5][..]));
    assert_eq!(bound.own_stage(), 4);

    let short = TempDir::with_record("short", &[22, 23]);
    assert!(bind_layout_to_pack(five_stages(), &short.0, &glm).is_err());
}

/// A DeepSeek-V4.1 pack records its split too, so a run of a pack cut with the user's own
/// `--layer-split` plans with that cut, and a record of another pipeline is refused.
#[test]
fn a_deepseek_pack_with_its_own_split_binds_the_plan_too() {
    let deepseek = deepseek_config().unwrap();
    let pipeline = StageLayout::uniform(1, 2).unwrap();
    let own = TempDir::with_record("deepseek_own", &[25, 15]);
    let bound = bind_layout_to_pack(pipeline, &own.0, &deepseek).unwrap();
    assert_eq!(bound.layer_split(), Some(&[25, 15][..]));
    let err = bind_layout_to_pack(five_stages(), &own.0, &deepseek)
        .unwrap_err()
        .to_string();
    assert!(err.contains("25,15 has 2 entries"), "{err}");
}

#[test]
fn only_a_family_that_needs_the_record_refuses_a_pack_without_it() {
    let pack = TempDir::new("none");
    let err = bind_layout_to_pack(five_stages(), &pack.0, &glm_config().unwrap())
        .unwrap_err()
        .to_string();
    assert!(err.contains("does not record the layer split"), "{err}");
    let deepseek = bind_layout_to_pack(five_stages(), &pack.0, &deepseek_config().unwrap());
    assert_eq!(deepseek.unwrap().layer_split(), None);
    let whole = StageLayout::uniform(2, 1).unwrap();
    assert!(bind_layout_to_pack(whole, &pack.0, &glm_config().unwrap()).is_ok());
}

#[test]
fn a_glm_run_from_packs_drafts_as_many_tokens_as_one_given_the_checkpoint() {
    let steps = |model_cfg: ModelConfig, external_dflash2: bool| {
        PreflightModel {
            effective_model_dir: PathBuf::new(),
            existing_pack_dir: PathBuf::new(),
            model_cfg,
            external_dflash2,
            drafter_manifest: None,
        }
        .default_mtp_steps()
    };
    assert_eq!(steps(glm_config().unwrap(), false), 7);
    assert_eq!(steps(glm_config().unwrap(), true), 7);
    assert_eq!(steps(deepseek_config().unwrap(), false), 4);
}

#[test]
fn the_plan_of_an_existing_pack_follows_its_record() {
    let cards = [0, 1, 2, 3, 4].map(rtx8000);
    let layers = |pack_dir: &Path| {
        let pre = PreflightModel {
            effective_model_dir: PathBuf::new(),
            existing_pack_dir: pack_dir.to_path_buf(),
            model_cfg: glm_config().unwrap(),
            external_dflash2: false,
            drafter_manifest: None,
        };
        let cfg = EngineConfig {
            max_concurrency: 4,
            gpu_memory_util: 0.97,
            enable_prefix_cache: false,
            strict_plan: false,
            ..pp_config(&cards).unwrap()
        };
        let plan = resolve_preflight_plan(&pre, cfg, Some(0), &cards).unwrap();
        plan.pp_stages.unwrap().layer_counts()
    };
    let recorded = [11, 9, 9, 9, 7];
    let pack = TempDir::with_record("plan", &recorded);
    assert_eq!(layers(&pack.0), recorded);
    assert_ne!(layers(Path::new("")), recorded);
}

/// The packer checks the split against the model before it reads a tensor, so a split that does
/// not fit shows that the run's split reaches it.
#[test]
fn a_run_without_a_pack_cuts_the_pack_by_the_split_it_is_given() {
    let tmp = TempDir::new("auto");
    let model = tmp.0.join("GLM-5.3-Flash");
    fs::create_dir_all(&model).unwrap();
    write_glm_raw(&model);
    let layers = ModelConfig::from_model_dir(&model)
        .unwrap()
        .num_hidden_layers;
    let err = resolve_model_and_pack(
        &model,
        None,
        Some(&tmp.0.join("cache")),
        None,
        &StageLayout::uniform(1, 2).unwrap(),
        Some("1,1".to_string()),
        PackOverlayArgs::default(),
    )
    .unwrap_err();
    let text = format!("{err:#}");
    assert!(
        text.contains(&format!("'1,1' sums to 2, expected num_layers={layers}")),
        "{text}"
    );
}
