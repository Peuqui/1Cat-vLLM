// SPDX-License-Identifier: Apache-2.0
// Test fixture: the values of the GLM-5.3-Flash checkpoint the vision metadata is resolved from.
// Only the keys `load_glm` reads are written here; the checkpoint's files are not shipped.
// Built for this crate's tests and, with the `test-support` feature, for the server's.

use std::path::PathBuf;

use anyhow::Result;
use serde_json::{Value, json};

use crate::load::VisionModelMetadata;
use crate::load_glm::glm_metadata_from_json;

pub const IMAGE_START_TOKEN_ID: i32 = 154_830;
pub const IMAGE_END_TOKEN_ID: i32 = 154_831;
pub const IMAGE_TOKEN_ID: i32 = 154_854;

/// The keys of the checkpoint's `config.json` the resolver reads.
pub fn config_json() -> Value {
    json!({
        "model_type": "glm5_next",
        "image_start_token_id": IMAGE_START_TOKEN_ID,
        "image_end_token_id": IMAGE_END_TOKEN_ID,
        "image_token_id": IMAGE_TOKEN_ID,
        "vision_config": {
            "model_type": "glm5_next_vision",
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
        }
    })
}

/// The keys of the checkpoint's `processor_config.json` the resolver reads.
pub fn processor_config_json() -> Value {
    json!({
        "image_processor": {
            "patch_expand_factor": 1,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "patch_size": 14,
            "min_image_tokens": 16,
            "max_image_tokens": 8000
        }
    })
}

/// The metadata of the checkpoint.
pub fn metadata() -> Result<VisionModelMetadata> {
    glm_metadata_from_json(&config_json(), &processor_config_json())
}

/// A fresh directory named after `tag` that holds `files` (name, content) as JSON files. The
/// caller removes it.
pub fn checkpoint_dir(tag: &str, files: &[(&str, Value)]) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("onecat-glm-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    for (name, content) in files {
        std::fs::write(dir.join(name), serde_json::to_vec(content)?)?;
    }
    Ok(dir)
}
