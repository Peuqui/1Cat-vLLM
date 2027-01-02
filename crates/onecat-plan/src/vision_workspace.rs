// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Where a GLM stage places the buffers of its vision tower's encode, and what it
// reserves for them.
//
// A tower that runs on a stage encodes in `prepare_step`, before the layers: its buffers
// (`vision_buffers.rs`) are dead once the rows of the step are staged, so they share the stage's
// scratch arena with the layers' phases (`GLM_PHASE_VISION`). What outlives the encode is
// persistent: the rows the step scatters, which wait behind the replay flush of
// `forward_prepared`, and their positions. Those hold the step's own tokens: an encode batch that
// fits is written into them, and of a larger one (images a chunk boundary cuts, or larger than
// the chunk) only the rows inside the chunk are copied into them out of the encode's own buffer.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::scratch_layout::{ScratchPhase, ScratchSlot, ScratchSteps};
use crate::vision_buffers::{
    VISION_BATCH_MERGED_TOKENS, VISION_ROWS_PER_CHUNK, VisionBufferBytes, VisionBuffers,
    VisionDequantBytes, VisionWorkspaceDims, dequant_workspace_bytes,
};

/// Prefix of the names of the tower's tensors in a `.1cw` pack (stage 0 only): the planner counts
/// them by it and the runner binds them by it.
pub const VISION_TOWER_PREFIX: &str = "visual.";
/// The vision phase of a stage's scratch: encode intermediates, alive between `prepare_step` and
/// the first layer, never together with a layer's buffers.
pub const GLM_PHASE_VISION: ScratchPhase = ScratchPhase(6);

/// Where a stage's scratch holds each buffer.
pub type VisionBufferSlots = VisionBuffers<ScratchSlot>;

/// The launches of `VisionTower::encode_prepared` that touch a buffer, in order: the buffer is
/// alive from the step that writes it to the last that reads it. The blocks repeat the attention
/// and the MLP half, so what one block hands to the next (`hidden`, the RoPE tables) is alive
/// through both halves, and what a half writes before it reads is alive in that half only.
mod steps {
    use crate::scratch_layout::ScratchSteps;

    /// Pixel upload and patchify.
    pub(super) const PATCHIFY: u8 = 0;
    /// The patch embedding.
    pub(super) const EMBED: u8 = 1;
    /// The attention half of a block: per chunk the first norm and QKV, then RoPE, the attention
    /// and the output projection.
    pub(super) const ATTENTION: u8 = 2;
    /// The MLP half of a block: per chunk the second norm, which reads the output projection and
    /// adds it to the residual stream, and the MLP.
    pub(super) const MLP: u8 = 3;
    /// The post norm and the spatial merge.
    pub(super) const MERGE: u8 = 4;
    /// The projector (the gated merger runs its SwiGLU in the MLP buffers). Its output is read
    /// before the next launch that writes a buffer of the phase.
    pub(super) const PROJECT: u8 = 5;

    pub(super) const PIXELS: ScratchSteps = ScratchSteps::at(PATCHIFY);
    pub(super) const PATCHES: ScratchSteps = ScratchSteps::span(PATCHIFY, EMBED);
    /// The RoPE tables are uploaded with the pixels and read by every attention half.
    pub(super) const ROPE: ScratchSteps = ScratchSteps::span(PATCHIFY, MLP);
    /// `hidden` is written by the patch embedding and last read by the post norm or the merge.
    pub(super) const RESIDUAL: ScratchSteps = ScratchSteps::span(EMBED, MERGE);
    /// The chunk of normalized rows of either half.
    pub(super) const NORMED: ScratchSteps = ScratchSteps::span(ATTENTION, MLP);
    pub(super) const IN_ATTENTION: ScratchSteps = ScratchSteps::at(ATTENTION);
    /// `q` holds the attention's output projection for the MLP half.
    pub(super) const PROJECTION: ScratchSteps = ScratchSteps::span(ATTENTION, MLP);
    /// `k` is free after the attention and takes the post norm's output for the merge, so the
    /// merge can write where `q` was.
    pub(super) const KEYS: ScratchSteps = ScratchSteps::at(ATTENTION).or(ScratchSteps::at(MERGE));
    /// The MLP buffers serve the MLP half of the blocks and then the gated merger.
    pub(super) const MLP_BUFFERS: ScratchSteps =
        ScratchSteps::at(MLP).or(ScratchSteps::at(PROJECT));
    /// The merge writes `merged` and the projector reads it.
    pub(super) const MERGED: ScratchSteps = ScratchSteps::span(MERGE, PROJECT);
    pub(super) const PROJECTOR: ScratchSteps = ScratchSteps::at(PROJECT);
    pub(super) const BLOCK_GEMMS: ScratchSteps = ScratchSteps::span(EMBED, MLP);
}

fn steps_of(name: &str) -> ScratchSteps {
    match name {
        "rgb_u8" => steps::PIXELS,
        "patches_fp16" => steps::PATCHES,
        "rope_cos" | "rope_sin" => steps::ROPE,
        "hidden" => steps::RESIDUAL,
        "normed" => steps::NORMED,
        "qkv" | "v" | "attn_out" => steps::IN_ATTENTION,
        "k" => steps::KEYS,
        "q" => steps::PROJECTION,
        "mlp_mid" | "mlp_aux" | "mlp_gate_up" => steps::MLP_BUFFERS,
        "merged" => steps::MERGED,
        "proj_mid" | "merger_scratch" | "projector_workspace" | "vision_embeds" => steps::PROJECTOR,
        "block_workspace" => steps::BLOCK_GEMMS,
        _ => ScratchSteps::ALL,
    }
}

/// The buffers that outlive the encode.
const PERSISTENT: [&str; 2] = ["step_embeds", "vision_positions"];

impl VisionBufferBytes {
    /// Declares the buffers that outlive the encode as persistent.
    pub fn place_persistent(
        &self,
        place: &mut dyn FnMut(&'static str, usize) -> ScratchSlot,
    ) -> [ScratchSlot; 2] {
        [
            place("vision.step_embeds", self.step_embeds),
            place("vision.positions", self.vision_positions),
        ]
    }

    /// Declares the intermediate buffers in the vision phase, each alive in the steps it is used.
    ///
    /// The placement is first-fit in the order of the declarations. Those alive throughout come
    /// first, then the buffers of the launch that needs the most memory, back to back, then the
    /// others in the order their launches follow that one (the launches before it last), the
    /// largest first within a launch: a later buffer takes the place of those dead at its
    /// launches, and the arena is the largest launch when they fit there.
    pub fn place_transient(
        &self,
        place: &mut dyn FnMut(&'static str, usize, ScratchSteps) -> ScratchSlot,
        persistent: [ScratchSlot; 2],
    ) -> VisionBufferSlots {
        const LAUNCHES: u8 = steps::PROJECT + 1;
        let mut slots = VisionBufferSlots::default();
        let bytes = self.fields();
        let names = VisionBuffers::<usize>::NAMES;
        let mut order: Vec<usize> = (0..bytes.len())
            .filter(|&i| !PERSISTENT.contains(&names[i]))
            .collect();
        let alive_in = |i: usize, step: u8| steps_of(names[i]).overlaps(ScratchSteps::at(step));
        let launch_bytes = |step: u8| -> usize {
            order
                .iter()
                .filter(|&&i| alive_in(i, step))
                .map(|&i| *bytes[i])
                .sum()
        };
        let largest = (0..LAUNCHES)
            .max_by_key(|&step| (launch_bytes(step), std::cmp::Reverse(step)))
            .unwrap_or(steps::PATCHIFY);
        // Launches from the largest one to the first in which the buffer is alive.
        let launches_after_largest = |i: usize| {
            (0..LAUNCHES)
                .find(|&after| alive_in(i, (largest + after) % LAUNCHES))
                .unwrap_or(LAUNCHES)
        };
        let keys: Vec<(bool, u8, std::cmp::Reverse<usize>)> = (0..bytes.len())
            .map(|i| {
                let whole_phase = steps_of(names[i]) == ScratchSteps::ALL;
                let after = if whole_phase {
                    0
                } else {
                    launches_after_largest(i)
                };
                (!whole_phase, after, std::cmp::Reverse(*bytes[i]))
            })
            .collect();
        order.sort_by_key(|&i| keys[i]);
        let mut out = slots.fields_mut();
        for i in order {
            *out[i] = place(
                VisionBuffers::<usize>::PLACEMENT_NAMES[i],
                *bytes[i],
                steps_of(VisionBuffers::<usize>::NAMES[i]),
            );
        }
        slots.step_embeds = persistent[0];
        slots.vision_positions = persistent[1];
        slots
    }
}

/// What a stage reserves for its tower: the shape and the largest batch and step it must serve.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionWorkspaceCapacity {
    pub dims: VisionWorkspaceDims,
    /// Most merged tokens one image has (`image_processor.max_image_tokens`).
    pub max_image_tokens: usize,
    /// Fewest merged tokens one image has (`image_processor.min_image_tokens`).
    pub min_image_tokens: usize,
    /// Dequantization workspaces of the largest linears of the blocks and of the projector.
    pub dequant: VisionDequantBytes,
}

fn positive_usize(obj: &Value, key: &str, owner: &str) -> Result<usize> {
    obj.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .with_context(|| format!("{owner}.{key} must be a positive integer"))
}

impl VisionWorkspaceCapacity {
    /// Merged tokens of the largest encode batch: a batch holds `VISION_BATCH_MERGED_TOKENS`
    /// unless one image alone is larger.
    pub fn max_batch_merged_tokens(&self) -> usize {
        VISION_BATCH_MERGED_TOKENS.max(self.max_image_tokens)
    }

    /// The buffers of a stage whose steps have at most `step_tokens` text tokens. A step scatters
    /// one row per image token inside it, so at most `step_tokens` rows: the rows of an image
    /// that lie outside the step are not kept.
    pub fn buffer_bytes(&self, step_tokens: usize) -> VisionBufferBytes {
        let batch_merged = self.max_batch_merged_tokens();
        self.dims.buffer_bytes(
            batch_merged * self.dims.merge_size * self.dims.merge_size,
            batch_merged.div_ceil(self.min_image_tokens.max(1)),
            step_tokens,
            self.dequant,
        )
    }

    /// The bytes and the workspace of the vision tower a GLM pipeline holds, as the pack of any of
    /// its stages records it (`vision_pack::vision_tower_of_pipeline`). `load_vision` is
    /// `vision_switch::vision_switched_on`, the rule the loader follows too: a load without vision
    /// holds no tower, so the plan counts none and the pack is not asked. An empty path and a
    /// directory without a `rank0.1cw` are no pack: there is nothing to load, so no tower either
    /// (the plan of a checkpoint that is not packed yet counts the tower from the checkpoint's
    /// headers, `onecat_weights::planned_glm5_vision_tower`). A pack that records no vision
    /// tensors is a text-only model whatever `config.json` declares: no bytes, no workspace. A
    /// pack with a tower must match `config.json` (`vision_config`, its depth) and have a
    /// `processor_config.json`, or the load fails by name.
    pub fn of_glm_pack(
        config: &Value,
        model_dir: &Path,
        pack_dir: &Path,
        load_vision: bool,
    ) -> Result<(u64, Option<Self>)> {
        if !load_vision || pack_dir.as_os_str().is_empty() || !pack_dir.join("rank0.1cw").is_file()
        {
            return Ok((0, None));
        }
        let tower = crate::vision_pack::vision_tower_of_pipeline(pack_dir)?;
        if tower.arena_bytes == 0 {
            return Ok((0, None));
        }
        let depth = Self::glm_depth(config)
            .context("the pack holds a vision tower, so config.json must describe it")?;
        if tower.blocks != depth {
            bail!(
                "the pack holds {} vision tower blocks but config.json vision_config.depth is {depth}",
                tower.blocks
            );
        }
        Ok((
            tower.arena_bytes,
            Some(Self::glm_from_dirs(config, model_dir, pack_dir)?),
        ))
    }

    /// `glm_from_json` with `processor_config.json` read from the model or the pack folder.
    pub fn glm_from_dirs(config: &Value, model_dir: &Path, pack_dir: &Path) -> Result<Self> {
        let path = [model_dir, pack_dir]
            .iter()
            .filter(|dir| !dir.as_os_str().is_empty())
            .map(|dir| dir.join("processor_config.json"))
            .find(|path| path.is_file())
            .with_context(|| {
                format!(
                    "the vision tower needs a processor_config.json: none in {} or {}",
                    model_dir.display(),
                    pack_dir.display()
                )
            })?;
        let text = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let processor: Value = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse JSON in {}", path.display()))?;
        Self::glm_from_json(config, &processor)
            .with_context(|| format!("vision tower workspace from {}", path.display()))
    }

    /// Transformer blocks of the GLM tower (`vision_config.depth`).
    pub fn glm_depth(config: &Value) -> Result<usize> {
        let vision = config
            .get("vision_config")
            .context("config.json has no vision_config")?;
        positive_usize(vision, "depth", "config.json vision_config")
    }

    /// The shape of the GLM tower from `config.json` (`vision_config`) and `processor_config.json`
    /// (`image_processor`); a missing or zero value is an error naming it.
    pub fn glm_from_json(config: &Value, processor_config: &Value) -> Result<Self> {
        let vision = config
            .get("vision_config")
            .context("config.json has no vision_config")?;
        let processor = processor_config
            .get("image_processor")
            .context("processor_config.json has no image_processor")?;
        let v = |key: &str| positive_usize(vision, key, "config.json vision_config");
        let p = |key: &str| positive_usize(processor, key, "processor_config.json image_processor");
        let (hidden, heads) = (v("hidden_size")?, v("num_heads")?);
        if hidden % heads != 0 {
            bail!("vision hidden_size {hidden} is not a multiple of num_heads {heads}");
        }
        let (out_hidden, projector_hidden) =
            (v("out_hidden_size")?, v("projection_intermediate_size")?);
        let patch = v("patch_size")?;
        let merge = v("spatial_merge_size")?;
        let dims = VisionWorkspaceDims {
            hidden_size: hidden,
            intermediate_size: v("intermediate_size")?,
            head_dim: hidden / heads,
            patch_dim: v("in_channels")? * v("temporal_patch_size")? * patch * patch,
            merge_size: merge,
            projector_hidden_size: projector_hidden,
            text_hidden_size: out_hidden,
            rows_per_chunk: VISION_ROWS_PER_CHUNK,
            gated_blocks: true,
            gated_merger: true,
            has_pos_embed: false,
            qk_norm: true,
            // The views the planner places are never split among ranks.
            split_slack_rows: 0,
            // The blocks of the GLM tower are not kept once for the ranks, so none is fetched.
            fetched_block_bytes: 0,
        };
        // The linears of the tower as `[out, in]`, dequantized one at a time. The planner does not
        // know which of them a pack holds quantized, so it reserves for the largest of each part;
        // the runtime needs the workspace of the largest quantized one, which is at most that.
        let largest = |linears: &[(usize, usize)]| {
            linears
                .iter()
                .map(|&(out, inn)| dequant_workspace_bytes(out, inn))
                .fold(0, usize::max)
        };
        let merged_dim = hidden * merge * merge;
        let dequant = VisionDequantBytes {
            blocks: largest(&[
                (hidden, dims.patch_dim),
                (3 * hidden, hidden),
                (dims.intermediate_size, hidden),
            ]),
            projector: largest(&[
                (out_hidden, merged_dim),
                (out_hidden, out_hidden),
                (projector_hidden, out_hidden),
            ]),
        };
        Ok(Self {
            dims,
            max_image_tokens: p("max_image_tokens")?,
            min_image_tokens: p("min_image_tokens")?,
            dequant,
        })
    }
}
