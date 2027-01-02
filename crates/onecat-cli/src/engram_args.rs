// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use onecat_plan::EngramGraftConfig;
use std::path::PathBuf;

#[derive(clap::Args, Debug, Clone)]
pub(crate) struct EngramArgs {
    /// Engram Graft adapter safetensors file (requires --engram-tables).
    #[arg(long)]
    engram_graft: Option<PathBuf>,
    /// Engram Graft tables directory (requires --engram-graft).
    #[arg(long)]
    engram_tables: Option<PathBuf>,
    /// Engram Graft alpha (default: 1.0).
    #[arg(long, default_value_t = 1.0)]
    engram_graft_alpha: f32,
}

impl EngramArgs {
    pub(crate) fn into_config(self) -> anyhow::Result<Option<EngramGraftConfig>> {
        EngramGraftConfig::from_cli_opt(
            self.engram_graft,
            self.engram_tables,
            self.engram_graft_alpha,
        )
    }
}
