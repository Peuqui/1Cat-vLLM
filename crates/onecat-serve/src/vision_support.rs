// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Whether the served model takes the media of a request.

use anyhow::{Result, bail};
use onecat_vision::VisionArch;

use super::MediaPart;

pub(super) const VIDEO_UNSUPPORTED: &str =
    "video input is not supported for this model; send pictures";

/// Rejects image/video media parts when the running model has no vision tower.
pub fn validate_media_support(
    media_parts: &[MediaPart],
    has_vision_tower: bool,
    arch: VisionArch,
    served_name: &str,
) -> Result<()> {
    let has_visual_media = media_parts
        .iter()
        .any(|p| matches!(p, MediaPart::Image { .. } | MediaPart::Video { .. }));
    if has_visual_media && !has_vision_tower {
        bail!(
            "vision_unsupported: model '{served_name}' does not have a loaded vision tower; image/video inputs are not supported"
        );
    }
    // Before anything is fetched or decoded.
    if !arch.encodes_clips()
        && media_parts
            .iter()
            .any(|p| matches!(p, MediaPart::Video { .. }))
    {
        bail!(VIDEO_UNSUPPORTED);
    }
    Ok(())
}
