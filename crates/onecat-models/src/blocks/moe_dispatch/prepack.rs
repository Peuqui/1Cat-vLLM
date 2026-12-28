// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Rewriting RAW NVFP4 experts in the weight arena into the layout of the card.

use anyhow::{Result, bail};
use onecat_ops::{OnecatQuantLayout, OnecatStream};

use super::MoeExperts;
use crate::blocks::{Nvfp4ExpertPtrs, Nvfp4ExpertsPrepack};

impl MoeExperts {
    /// Brings NVFP4 experts into the layout of the card: RAW experts are prepacked (their scales in
    /// the format the pack tags them with), experts the loader already converted for the card stay.
    /// Anything else is an error, never a silent fallback to the slow RAW kernel.
    pub(crate) fn prepack_nvfp4(
        &mut self,
        prepack: &mut Nvfp4ExpertsPrepack,
        stream: OnecatStream,
    ) -> Result<()> {
        let MoeExperts::Nvfp4 {
            w13_codes,
            w13_scales,
            w2_codes,
            w2_scales,
            ref mut layout,
            ref mut vec4_interleaved,
            scales,
            num_experts,
            hidden_size,
            inter_size,
            ..
        } = *self
        else {
            bail!("routed experts are {}, not NVFP4", self.format_name());
        };
        let vec4 = prepack.vec4_interleaved();
        if *layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW {
            prepack.prepack_layer(
                &Nvfp4ExpertPtrs {
                    w13_codes,
                    w13_scales,
                    w2_codes,
                    w2_scales,
                },
                num_experts,
                hidden_size,
                inter_size,
                scales,
                stream,
            )?;
            *layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2;
            *vec4_interleaved = vec4;
        } else if *layout != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 {
            bail!("experts have layout {layout:?}, the kernels read NVFP4_QPN2");
        }
        Ok(())
    }
}
