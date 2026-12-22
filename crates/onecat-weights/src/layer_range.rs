// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Which decoder layers a pipeline stage's weight arena holds.

use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::loader::WeightArena;

impl WeightArena {
    /// The decoder layers this arena holds, from its `layers.<n>.*` tensors. This is what a
    /// pipeline stage's pack contains, whichever packer made it.
    pub fn layer_range(&self) -> Result<Range<usize>> {
        layer_range_of(self.tensors.keys().map(String::as_str))
    }
}

/// The decoder layers the pack in `pack_dir` holds, from the manifest of its first rank file and
/// before any weight is loaded. The rank files of one stage hold the same layers.
pub fn pack_layer_range(pack_dir: &Path) -> Result<Range<usize>> {
    let path = WeightArena::rank_file_path(pack_dir, 0);
    let (_, manifest) = WeightArena::read_header_and_manifest(&path)?;
    layer_range_of(manifest.tensors.iter().map(|tensor| tensor.name.as_str()))
        .with_context(|| format!("weight pack file {}", path.display()))
}

/// The one contiguous run of layer indices among tensor names `layers.<n>.*`.
pub(crate) fn layer_range_of<'a>(names: impl Iterator<Item = &'a str>) -> Result<Range<usize>> {
    let mut layers = std::collections::BTreeSet::new();
    for name in names {
        let Some(rest) = name.strip_prefix("layers.") else {
            continue;
        };
        let index = rest.split('.').next().unwrap_or_default();
        layers.insert(
            index
                .parse::<usize>()
                .with_context(|| format!("tensor '{name}' has no layer index"))?,
        );
    }
    let (Some(&first), Some(&last)) = (layers.first(), layers.last()) else {
        bail!("the weight arena holds no `layers.<n>.*` tensor");
    };
    if last + 1 - first != layers.len() {
        bail!("the weight arena's layers are not contiguous: {layers:?}");
    }
    Ok(first..last + 1)
}

#[cfg(test)]
mod tests {
    use super::{layer_range_of, pack_layer_range};
    use crate::onecw_writer::OnecwWriter;

    #[test]
    fn layer_range_is_the_contiguous_run_of_layer_tensors() {
        let names = [
            "embed.weight",
            "layers.34.attn_norm.weight",
            "layers.35.attn_norm.weight",
            "layers.36.ffn.experts.3.w1",
            "mtp.layers.0.norm",
            "lm_head.weight",
        ];
        assert_eq!(layer_range_of(names.into_iter()).unwrap(), 34..37);
        let gap = ["layers.1.a", "layers.3.a"];
        assert!(layer_range_of(gap.into_iter()).is_err());
        assert!(layer_range_of(["embed.weight"].into_iter()).is_err());
    }

    #[test]
    fn a_pack_names_its_layers_in_the_manifest_of_its_first_rank_file() {
        let dir = std::env::temp_dir().join(format!("onecat_pack_layers_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut writer =
            OnecwWriter::create(dir.join("rank0.1cw"), 0, 1, 1, 3, "DeepseekV4", true, false)
                .unwrap();
        let bytes = [0u8; 16];
        for name in [
            "norm.weight",
            "layers.7.attn_norm.weight",
            "layers.8.attn_norm.weight",
        ] {
            writer
                .add_tensor(
                    name,
                    Some(&bytes),
                    "fp16",
                    "row_major",
                    vec![8],
                    16,
                    false,
                    1.0,
                    false,
                )
                .unwrap();
        }
        writer.finish().unwrap();
        let held = pack_layer_range(&dir);
        let missing = pack_layer_range(&dir.join("missing"));
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(held.unwrap(), 7..9);
        assert!(missing.is_err());
    }
}
