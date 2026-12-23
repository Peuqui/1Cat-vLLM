// SPDX-License-Identifier: Apache-2.0
// Tests of the strict GLM metadata resolver against the checkpoint's values (`glm_fixture`).

use std::path::Path;

use serde_json::json;

use crate::arch::VisionAdapterConfig;
use crate::glm_fixture::{checkpoint_dir, config_json, processor_config_json};

use super::*;

#[test]
fn glm_checkpoint_dir_yields_glm_ids_budget_and_1d_positions() {
    let dir = checkpoint_dir(
        "meta",
        &[
            ("config.json", config_json()),
            ("processor_config.json", processor_config_json()),
        ],
    )
    .unwrap();
    let result = VisionModelMetadata::from_model_dirs(&dir, Path::new(""));
    std::fs::remove_dir_all(&dir).unwrap();
    let meta = result.unwrap();
    assert_eq!(meta.arch, VisionArch::GlmVl);
    assert_eq!(
        (
            meta.vision_start_token_id,
            meta.vision_end_token_id,
            meta.image_token_id
        ),
        (154830, 154831, 154854)
    );
    assert_eq!(meta.max_image_tokens, 8000);
    assert_eq!(
        (meta.patch_size, meta.temporal_patch_size, meta.merge_size),
        (14, 2, 2)
    );
    // One merged token covers 2 * (14 * 2)^2 = 1568 pixels.
    assert_eq!((meta.min_pixels, meta.max_pixels), (16 * 1568, 8000 * 1568));
    assert_eq!(
        (meta.patch_expand_factor, meta.resize_mode),
        (1, ResizeMode::Pad)
    );
    assert!(!VisionAdapterConfig::for_arch(meta.arch).use_mrope_3d);
}

#[test]
fn glm_metadata_names_every_missing_or_wrong_key() {
    let (config, processor) = (config_json(), processor_config_json());
    assert!(glm_metadata_from_json(&config, &processor).is_ok());

    for key in [
        "image_start_token_id",
        "image_end_token_id",
        "image_token_id",
        "vision_config",
    ] {
        let mut broken = config.clone();
        broken.as_object_mut().unwrap().remove(key);
        let err = glm_metadata_from_json(&broken, &processor)
            .unwrap_err()
            .to_string();
        assert!(err.contains(key), "{key}: {err}");
    }
    for key in [
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "patch_expand_factor",
        "min_image_tokens",
        "max_image_tokens",
    ] {
        let mut broken = processor.clone();
        broken["image_processor"]
            .as_object_mut()
            .unwrap()
            .remove(key);
        let err = glm_metadata_from_json(&config, &broken)
            .unwrap_err()
            .to_string();
        assert!(err.contains(key), "{key}: {err}");
    }
    let err = glm_metadata_from_json(&config, &json!({}))
        .unwrap_err()
        .to_string();
    assert!(err.contains("image_processor"), "{err}");
}

#[test]
fn glm_metadata_rejects_unknown_architecture_and_inconsistent_geometry() {
    let (config, processor) = (config_json(), processor_config_json());

    let mut foreign = config.clone();
    foreign["vision_config"]["model_type"] = json!("qwen3_vl");
    let err = glm_metadata_from_json(&foreign, &processor)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not a GLM vision architecture"), "{err}");

    let mut skewed = processor.clone();
    skewed["image_processor"]["patch_size"] = json!(16);
    let err = glm_metadata_from_json(&config, &skewed)
        .unwrap_err()
        .to_string();
    assert!(err.contains("patch_size"), "{err}");

    let mut inverted = processor.clone();
    inverted["image_processor"]["min_image_tokens"] = json!(9000);
    assert!(glm_metadata_from_json(&config, &inverted).is_err());

    let mut bad_mode = processor.clone();
    bad_mode["image_processor"]["resize_mode"] = json!("crop");
    assert!(glm_metadata_from_json(&config, &bad_mode).is_err());
    let mut stretch = processor;
    stretch["image_processor"]["resize_mode"] = json!("resize");
    assert_eq!(
        glm_metadata_from_json(&config, &stretch)
            .unwrap()
            .resize_mode,
        ResizeMode::Stretch
    );
}

#[test]
fn glm_checkpoint_without_processor_config_is_an_error() {
    let dir = checkpoint_dir("no-processor", &[("config.json", config_json())]).unwrap();
    let result = VisionModelMetadata::from_model_dirs(&dir, Path::new(""));
    std::fs::remove_dir_all(&dir).unwrap();
    let err = result.unwrap_err().to_string();
    assert!(err.contains("processor_config.json"), "{err}");
}

/// The fixture holds the checkpoint's values: the checkpoint's own files resolve to the same
/// metadata.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash checkpoint (config.json, processor_config.json)"]
fn glm_fixture_holds_the_values_of_the_checkpoint() {
    let checkpoint = std::env::var_os("GLM_CHECKPOINT_DIR").expect("GLM_CHECKPOINT_DIR is not set");
    let meta = VisionModelMetadata::from_model_dirs(Path::new(&checkpoint), Path::new("")).unwrap();
    assert_eq!(
        format!("{meta:?}"),
        format!("{:?}", crate::glm_fixture::metadata().unwrap())
    );
}

#[test]
fn glm_tower_params_come_from_the_checkpoint_and_name_every_gap() {
    let (config, processor) = (config_json(), processor_config_json());
    let params = GlmTowerParams::from_json(&config, &processor).unwrap();
    assert_eq!(params.rms_norm_eps, 1e-5);
    assert_eq!(params.swiglu_limit, 10.0);
    assert_eq!(params.image_mean, [0.48145466, 0.4578275, 0.40821073]);
    assert_eq!(params.image_std, [0.26862954, 0.261_302_6, 0.275_777_1]);

    for key in ["rms_norm_eps", "swiglu_limit"] {
        let mut broken = config.clone();
        broken["vision_config"].as_object_mut().unwrap().remove(key);
        let err = GlmTowerParams::from_json(&broken, &processor)
            .unwrap_err()
            .to_string();
        assert!(err.contains(key), "{key}: {err}");
    }
    for key in ["image_mean", "image_std"] {
        let mut broken = processor.clone();
        broken["image_processor"]
            .as_object_mut()
            .unwrap()
            .remove(key);
        let err = GlmTowerParams::from_json(&config, &broken)
            .unwrap_err()
            .to_string();
        assert!(err.contains(key), "{key}: {err}");

        let mut short = processor.clone();
        short["image_processor"][key] = json!([0.5, 0.5]);
        let err = GlmTowerParams::from_json(&config, &short)
            .unwrap_err()
            .to_string();
        assert!(err.contains("3 values"), "{key}: {err}");
    }
}
