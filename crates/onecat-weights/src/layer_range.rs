// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Which decoder layers a pipeline stage's weight arena holds.

use anyhow::{Context, Result, bail};

use crate::loader::WeightArena;

impl WeightArena {
    /// The decoder layers this arena holds, from its `layers.<n>.*` tensors. This is what a
    /// pipeline stage's pack contains, whichever packer made it.
    pub fn layer_range(&self) -> Result<std::ops::Range<usize>> {
        layer_range_of(self.tensors.keys().map(String::as_str))
    }
}

/// The one contiguous run of layer indices among tensor names `layers.<n>.*`.
pub(crate) fn layer_range_of<'a>(
    names: impl Iterator<Item = &'a str>,
) -> Result<std::ops::Range<usize>> {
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
    use super::layer_range_of;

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
}
