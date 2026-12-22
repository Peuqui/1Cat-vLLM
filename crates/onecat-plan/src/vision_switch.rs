// SPDX-License-Identifier: Apache-2.0
//! `ONECAT_VISION=0|off|false|no`: the switch that loads any model without its vision tower, and
//! which tensors it leaves out. Read by the planner (the weight arena it budgets) and by the
//! `.1cw` loader (`onecat_weights::loader_vision`, the arena it allocates), so both agree.

use crate::model_config::ModelFamily;

/// `false` when `ONECAT_VISION` is `0`, `off`, `false` or `no` (any case).
pub fn vision_switched_on() -> bool {
    std::env::var("ONECAT_VISION").map_or(true, |v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Whether a load of a `family` pack puts its vision tensors into the weight arena: the switch is
/// on and the family's runner runs the tower (`ModelCapabilities::runs_vision_tower`). The engine
/// asks this for every load (`LoadOptions::load_vision`); with `false` the loader leaves the
/// tensors out, whichever of the two said so.
pub fn vision_loaded(family: ModelFamily) -> bool {
    vision_switched_on() && family.capabilities().runs_vision_tower
}

const VISION_PREFIXES: &[&str] = &[
    "visual.",
    "model.visual.",
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_tower.",
    "model.vision_tower.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "embed_vision.",
    "model.embed_vision.",
];

/// `true` for tensors that belong to a vision tower or its projector.
pub fn is_vision_tensor(name: &str) -> bool {
    VISION_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Arena bytes `ONECAT_VISION` off leaves out of a pack whose manifest lists these tensors as
/// `(name, nbytes)`: every vision tensor, each padded to the 256-byte tensor alignment. Zero when
/// vision is on.
pub fn vision_bytes_left_out<'a>(tensors: impl Iterator<Item = (&'a str, u64)>) -> u64 {
    if vision_switched_on() {
        return 0;
    }
    tensors
        .filter(|(name, _)| is_vision_tensor(name))
        .map(|(_, nbytes)| nbytes.div_ceil(256) * 256)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::{is_vision_tensor, vision_loaded, vision_switched_on};
    use crate::model_config::ModelFamily;

    /// No GLM stage runs the tower its stage 0 pack carries, so no GLM load holds it, whatever the
    /// switch says. A family with a tower runner follows the switch alone.
    #[test]
    fn a_family_without_a_tower_runner_loads_no_vision_tensors() {
        assert!(!vision_loaded(ModelFamily::Glm5Next));
        for family in [
            ModelFamily::Qwen35Dense,
            ModelFamily::Gemma4,
            ModelFamily::Qwen4Moe,
            ModelFamily::DeepseekV41,
            ModelFamily::Inkling2,
            ModelFamily::Mistral5,
            ModelFamily::MuseGlimmer,
        ] {
            assert_eq!(vision_loaded(family), vision_switched_on(), "{family:?}");
        }
    }

    #[test]
    fn vision_tensors_by_prefix() {
        assert!(is_vision_tensor("visual.blocks.0.attn.qkv.weight"));
        assert!(is_vision_tensor("vision_encoder.patch_conv.weight"));
        assert!(is_vision_tensor("patch_merger.merging_layer.weight"));
        assert!(!is_vision_tensor("model.layers.0.self_attn.q_proj.weight"));
        assert!(!is_vision_tensor("lm_head.weight"));
    }
}
