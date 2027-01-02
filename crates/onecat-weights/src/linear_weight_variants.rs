// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Variants of `LinearWeight::forward`: equal bytes per row, and with a bias.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::{OnecatStream, Session};

use super::LinearWeight;

impl LinearWeight {
    /// [`Self::forward`] with the choice of the `row_invariant` field of the GEMM descriptors for
    /// an FP16 or FP8 weight: a row then has the same bytes whatever `m` is (FP8: 1 to 8 rows of a
    /// QPN8 weight, any other layout but MX32 fails; MX32 runs without the field). The other
    /// formats ignore it.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward_rows(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        row_invariant: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_impl(
            sess,
            input,
            ptr::null(),
            output,
            m,
            workspace,
            workspace_bytes,
            false,
            row_invariant,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward_bias(
        &self,
        sess: &Session,
        input: *const c_void,
        bias: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_impl(
            sess,
            input,
            bias,
            output,
            m,
            workspace,
            workspace_bytes,
            false,
            false,
            stream,
        )
    }
}
