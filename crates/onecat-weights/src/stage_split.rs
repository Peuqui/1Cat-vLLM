// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The layer split a pipeline pack was made with, as the stage packers write it into the pack's
// `stage_info.json`.

/// What a stage packer writes next to the rank files.
pub(crate) const STAGE_INFO_FILE: &str = "stage_info.json";
/// Key of the layer count of every stage, in stage order.
pub(crate) const PP_PARTITION_KEY: &str = "pp_partition";
