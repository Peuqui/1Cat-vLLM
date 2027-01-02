// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Test fixture: the values of the GLM-5.3-Flash checkpoint the vision metadata is resolved from.
// `testdata/glm5_next` holds only the keys `load_glm` reads; the checkpoint's files are not
// shipped.

use std::path::PathBuf;

use anyhow::Result;
use serde_json::Value;

use crate::load::VisionModelMetadata;
use crate::load_glm::glm_metadata_from_json;

/// The keys of the checkpoint's `config.json` the resolver reads.
pub(crate) fn config_json() -> Result<Value> {
    Ok(serde_json::from_str(include_str!(
        "../testdata/glm5_next/config.json"
    ))?)
}

/// The keys of the checkpoint's `processor_config.json` the resolver reads.
pub(crate) fn processor_config_json() -> Result<Value> {
    Ok(serde_json::from_str(include_str!(
        "../testdata/glm5_next/processor_config.json"
    ))?)
}

/// The metadata of the checkpoint.
pub(crate) fn metadata() -> Result<VisionModelMetadata> {
    glm_metadata_from_json(&config_json()?, &processor_config_json()?)
}

/// A fresh directory named after `tag` that holds `files` (name, content) as JSON files. The
/// caller removes it.
pub(crate) fn checkpoint_dir(tag: &str, files: &[(&str, Value)]) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("onecat-glm-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    for (name, content) in files {
        std::fs::write(dir.join(name), serde_json::to_vec(content)?)?;
    }
    Ok(dir)
}
