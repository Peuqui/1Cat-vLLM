// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Weight overlays `serve`, `bench` and `plan` hand to the auto-pack.

use std::path::PathBuf;

use anyhow::Result;
use onecat_plan::ModelConfig;

/// Optional drafter / embedding / vision-projector overlays for transparent auto-packing in
/// `serve` / `bench` / `plan`.
#[derive(Debug, Clone, Default)]
pub(crate) struct PackOverlayArgs {
    pub(crate) dflash2_dir: Option<PathBuf>,
    pub(crate) dspark_dir: Option<PathBuf>,
    pub(crate) embed_from: Option<PathBuf>,
    pub(crate) mmproj: Option<PathBuf>,
    pub(crate) prepack_qpn2: bool,
    pub(crate) shard_embed: bool,
    /// `--embed-on-host`: the auto-pack writes an embedding its packs share as one host file.
    pub(crate) embed_on_host: bool,
}

impl PackOverlayArgs {
    /// The overlays for the auto-pack: `embed_on_host` resolved for the model as the plan resolves
    /// it, so a pack shares its embedding exactly when the load reads it from the host.
    pub(crate) fn for_pack(self, model_cfg: &ModelConfig, pp: usize) -> Result<Self> {
        let (embed_on_host, _note) = model_cfg.resolve_embed_on_host(self.embed_on_host, pp)?;
        Ok(Self {
            embed_on_host,
            ..self
        })
    }
}

#[cfg(test)]
#[path = "pack_overlays_tests.rs"]
mod tests;
