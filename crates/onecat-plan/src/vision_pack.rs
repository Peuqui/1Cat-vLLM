// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The vision tower of a GLM pipeline, as the planner sees it: the arena bytes and
// the blocks of its tensors. The first stage's pack holds the tensors; the packer records the
// tower in the `stage_info.json` of every stage, so each stage plans the first stage from its own
// pack.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::glm_weights::ONECW_TENSOR_ALIGN;
use crate::vision_switch::is_vision_tensor;
use crate::vision_workspace::VISION_TOWER_PREFIX;

/// The file a stage packer writes next to the rank files.
pub const STAGE_INFO_FILE: &str = "stage_info.json";
/// Its key of the pipeline stage the pack holds.
pub const STAGE_INFO_STAGE: &str = "pp_stage";
/// Its key of the pipeline's vision tower, a `VisionTowerInPack`.
pub const STAGE_INFO_VISION_TOWER: &str = "vision_tower";

/// The vision tower of a pipeline: what a load with vision holds of it on the first stage, and how
/// many transformer blocks it has. A fact of the packed checkpoint; whether a load takes the tower
/// is the caller's question (`vision_switch::vision_switched_on`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionTowerInPack {
    /// Arena bytes of the vision tensors (`is_vision_tensor`, the tensors a load with vision
    /// puts into the arena), each padded to the arena alignment; 0 for a text-only checkpoint.
    pub arena_bytes: u64,
    /// Transformer blocks of the tower (the distinct `visual.blocks.<n>.` indices).
    pub blocks: usize,
}

/// Counts the tower's tensors while the pack probe walks the manifest.
#[derive(Debug, Default)]
pub(crate) struct VisionTowerProbe {
    arena_bytes: u64,
    blocks: BTreeSet<usize>,
}

impl VisionTowerProbe {
    /// One tensor of the pack. A tensor of the tower's block `n` is named `VISION_TOWER_PREFIX`
    /// and then `blocks.<n>.…`.
    pub(crate) fn add(&mut self, tensor: &str, nbytes: u64) {
        if !is_vision_tensor(tensor) {
            return;
        }
        self.arena_bytes += nbytes.next_multiple_of(ONECW_TENSOR_ALIGN);
        let block = tensor
            .strip_prefix(VISION_TOWER_PREFIX)
            .and_then(|tower_tensor| tower_tensor.strip_prefix("blocks."))
            .and_then(|rest| rest.split('.').next())
            .and_then(|index| index.parse().ok());
        if let Some(block) = block {
            self.blocks.insert(block);
        }
    }

    pub(crate) fn finish(self) -> VisionTowerInPack {
        VisionTowerInPack {
            arena_bytes: self.arena_bytes,
            blocks: self.blocks.len(),
        }
    }
}

/// The vision tower among the tensors `(name, nbytes)` of a pack: what the planner counts for a
/// load with vision on top of the text model. The packer records it from the tensors it plans for
/// the first stage; the pack probe counts it from the manifest it reads.
pub fn vision_tower_of_tensors<'a>(
    tensors: impl Iterator<Item = (&'a str, u64)>,
) -> VisionTowerInPack {
    let mut probe = VisionTowerProbe::default();
    for (name, nbytes) in tensors {
        probe.add(name, nbytes);
    }
    probe.finish()
}

/// The vision tower of the pipeline whose stage pack is `pack_dir`: the record of the pack's
/// `stage_info.json`, the same in every stage's pack, so no stage looks for another stage's pack.
/// The pack's own manifest must agree with the record: the first stage holds exactly the recorded
/// tower and a later stage no vision tensor. A pack without the file, without its stage or without
/// the record (a pack written before the packer recorded the tower) is refused by name.
pub(crate) fn vision_tower_of_pipeline(pack_dir: &Path) -> Result<VisionTowerInPack> {
    let info_path = pack_dir.join(STAGE_INFO_FILE);
    let info_bytes = fs::read(&info_path).with_context(|| {
        format!(
            "failed to read {}: the packer writes it next to a stage's rank0.1cw",
            info_path.display()
        )
    })?;
    let info: Value = serde_json::from_slice(&info_bytes)
        .with_context(|| format!("{} is not valid JSON", info_path.display()))?;
    let stage = info
        .get(STAGE_INFO_STAGE)
        .and_then(Value::as_u64)
        .with_context(|| format!("{} has no {STAGE_INFO_STAGE}", info_path.display()))?;
    let record = info.get(STAGE_INFO_VISION_TOWER).with_context(|| {
        format!(
            "{} does not record the pipeline's vision tower ({STAGE_INFO_VISION_TOWER}): the pack \
             was written before the packer recorded it. Pack the stage again, or load it without \
             vision (ONECAT_VISION=0)",
            info_path.display()
        )
    })?;
    let recorded: VisionTowerInPack =
        serde_json::from_value(record.clone()).with_context(|| {
            format!(
                "{STAGE_INFO_VISION_TOWER} in {} is not a vision tower record",
                info_path.display()
            )
        })?;
    let held = crate::accel::probe_onecw_pack(pack_dir)
        .with_context(|| {
            format!(
                "cannot read the manifest of {}",
                pack_dir.join("rank0.1cw").display()
            )
        })?
        .vision_tower;
    let expected = if stage == 0 {
        recorded
    } else {
        VisionTowerInPack::default()
    };
    if held != expected {
        bail!(
            "the pack of pipeline stage {stage} in {} holds {} bytes of vision tensors in {} tower \
             blocks, but {} bytes in {} blocks are expected there ({} records a tower of {} bytes \
             in {} blocks, held by stage 0 only): pack the stage again",
            pack_dir.display(),
            held.arena_bytes,
            held.blocks,
            expected.arena_bytes,
            expected.blocks,
            info_path.display(),
            recorded.arena_bytes,
            recorded.blocks,
        );
    }
    Ok(recorded)
}
