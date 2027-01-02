// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The layer split a pipeline pack was made with: written by the stage packers into the pack's
// `stage_info.json`, read back before a plan is made for the pack.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use anyhow::{Context, Result};
use serde_json::Value;

/// What a stage packer writes next to the rank files.
pub(crate) const STAGE_INFO_FILE: &str = "stage_info.json";
/// Key of the layer count of every stage, in stage order.
pub(crate) const PP_PARTITION_KEY: &str = "pp_partition";

/// The layer count of every pipeline stage the pack at `pack_dir` records; `None` for a pack that
/// records none (a pack of one stage, or one whose packer knows only the default split).
pub fn recorded_layer_split(pack_dir: &Path) -> Result<Option<Vec<usize>>> {
    let path = pack_dir.join(STAGE_INFO_FILE);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).with_context(|| format!("cannot read '{}'", path.display())),
    };
    let info: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("'{}' is not valid JSON", path.display()))?;
    let Some(counts) = info.get(PP_PARTITION_KEY) else {
        return Ok(None);
    };
    serde_json::from_value(counts.clone())
        .map(Some)
        .with_context(|| {
            format!(
                "'{}': {PP_PARTITION_KEY} is not a list of layer counts",
                path.display()
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pack_without_a_record_has_no_split_and_a_broken_record_is_an_error() {
        let dir = std::env::temp_dir().join(format!("onecat_stage_split_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let info = dir.join(STAGE_INFO_FILE);
        assert_eq!(recorded_layer_split(&dir).unwrap(), None);
        fs::write(&info, r#"{"pp_size": 3}"#).unwrap();
        assert_eq!(recorded_layer_split(&dir).unwrap(), None);
        fs::write(&info, r#"{"pp_partition": [10, 14, 21]}"#).unwrap();
        assert_eq!(recorded_layer_split(&dir).unwrap(), Some(vec![10, 14, 21]));
        for broken in [
            r#"{"pp_partition": "10,14,21"}"#,
            r#"{"pp_partition": [10, -1]}"#,
        ] {
            fs::write(&info, broken).unwrap();
            let err = recorded_layer_split(&dir).unwrap_err().to_string();
            assert!(err.contains("not a list of layer counts"), "{err}");
        }
        fs::write(&info, "{").unwrap();
        assert!(recorded_layer_split(&dir).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
