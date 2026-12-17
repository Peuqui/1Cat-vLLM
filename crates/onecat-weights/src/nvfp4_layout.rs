// SPDX-License-Identifier: Apache-2.0
//! Weight layout of prepacked NVFP4 MoE experts, chosen per card.
//!
//! The SM70 backend library serves two architectures with different tensor-core
//! instructions, so the prepack at load time packs the weights for the card that
//! will read them (never for device 0): Volta reads QPN2 / VEC4, Turing reads the
//! mma fragment order `FRAG75`. A pipeline-parallel group of V100 and RTX cards
//! therefore prepacks each stage with the layout of its own card.

use anyhow::{Result, bail};
use onecat_ops::{OnecatQuantLayout, Session, device_query};
use onecat_plan::backend::ArchBackend;

/// Prepacked layout read by the NVFP4 MoE kernels of `arch`.
pub fn nvfp4_prepack_layout_for(arch: Option<ArchBackend>) -> Result<OnecatQuantLayout> {
    match arch {
        Some(ArchBackend::Sm70) => Ok(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2),
        Some(ArchBackend::Sm75) => Ok(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75),
        other => bail!("NVFP4 MoE prepack: no kernels for architecture {other:?}"),
    }
}

/// Prepacked layout for the card of `sess`.
pub fn nvfp4_prepack_layout(sess: &Session) -> Result<OnecatQuantLayout> {
    let info = device_query(sess.device_id())?;
    nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(
        info.sm_major,
        info.sm_minor,
    ))
}

/// True for the layouts produced by the prepack (every layout except `RAW`).
pub fn is_nvfp4_prepacked(layout: OnecatQuantLayout) -> bool {
    matches!(
        layout,
        OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 | OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepack_layout_follows_the_card_architecture() {
        assert_eq!(
            nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(7, 0)).unwrap(),
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
        );
        assert_eq!(
            nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(7, 5)).unwrap(),
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75
        );
        assert!(nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(8, 0)).is_err());
        assert!(nvfp4_prepack_layout_for(None).is_err());
        assert!(is_nvfp4_prepacked(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75
        ));
        assert!(is_nvfp4_prepacked(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
        ));
        assert!(!is_nvfp4_prepacked(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW
        ));
    }
}
