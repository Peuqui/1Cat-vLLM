// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Kernel families an execution plan selects, by name.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelSelection {
    pub gemm: String,
    pub attention: String,
    pub moe: String,
    pub ssm: String,
    pub kv_codec: String,
    pub comm: String,
    pub sampler: String,
}
