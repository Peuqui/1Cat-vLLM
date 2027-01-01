// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The vision tower's workspace in the GLM first stage: its place in the stage
// scratch (`GLM_PHASE_VISION`), the budget it takes from the KV cache, and the refusals of a model
// whose tower is not accounted for. No GPU.

use crate::accel::SpecAccelPolicy;
use crate::config::EngineConfig;
use crate::fixtures::{
    GLM_TOWER_BYTES, glm_config, glm_config_with_tower, glm_vision_capacity, pp_config, v100,
};
use crate::glm_budget::glm_stage_budget;
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, IndexerOwned, glm_stage_scratch_bytes,
};
use crate::glm_scratch_layout::HOLE_BUFFERS;
use crate::glm_tp::GlmTpDims;
use crate::glm_weights::GlmWeightLayout;
use crate::pp_stages::StageShare;
use crate::scratch_layout::{
    ScratchLayout, ScratchLife, ScratchSlot, ScratchSteps, scratch_aligned,
};
use crate::scratch_layout_tests::{MIB, TOKENS, assert_sound, overlap};
use crate::vision_buffers::VisionWorkspaceDims;
use crate::vision_buffers_tests::{GLM_DEQUANT, glm_dims};
use crate::vision_workspace::GLM_PHASE_VISION;

const OWNED: IndexerOwned = IndexerOwned {
    seqs: 4,
    blocks_per_seq: 1025,
};

fn first_stage() -> GlmStageLayers {
    GlmStageLayers {
        is_first: true,
        has_kda: true,
        has_mla: true,
        has_dense: true,
        has_moe: true,
        is_last: false,
    }
}

fn scratch(cfg_with_tower: bool, tokens: usize) -> GlmStageScratchBytes {
    let cfg = if cfg_with_tower {
        glm_config_with_tower().unwrap()
    } else {
        glm_config().unwrap()
    };
    glm_stage_scratch_bytes(
        &GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap()),
        &first_stage(),
        tokens,
        64 * MIB,
        OWNED,
    )
}

/// Bytes the arena of `bytes` spans (what is not persistent).
fn arena_of(bytes: &GlmStageScratchBytes) -> usize {
    let layout = bytes.layout().layout;
    layout.total() - layout.persistent_bytes()
}

/// The tower's buffers are placed soundly with the layers' (no two buffers alive in one step
/// overlap), the rows of the step and their positions are persistent, and every other buffer, the
/// encode's output included, is in the vision phase.
#[test]
fn the_tower_workspace_is_placed_soundly_in_the_first_stage_scratch() {
    for tokens in TOKENS {
        let bytes = scratch(true, tokens);
        assert!(bytes.vision.total() > 0);
        let layout = bytes.layout();
        assert_sound(&layout.layout, &format!("{tokens} tokens"));
        for placement in layout.layout.placements() {
            if !placement.name.starts_with("vision.") || placement.slot.bytes == 0 {
                continue;
            }
            let persistent = matches!(placement.name, "vision.step_embeds" | "vision.positions");
            assert_eq!(
                placement.life == ScratchLife::Persistent,
                persistent,
                "{}",
                placement.name
            );
            if !persistent {
                assert_eq!(
                    placement.life,
                    ScratchLife::Phase(GLM_PHASE_VISION),
                    "{}",
                    placement.name
                );
            }
        }
        // The rows that wait for the scatter never overlap a buffer of the layers.
        for kept in [
            layout.slots.vision.step_embeds,
            layout.slots.vision.vision_positions,
        ] {
            for other in layout.layout.placements() {
                if other.life != ScratchLife::Persistent {
                    assert!(
                        !overlap(
                            (kept.offset, kept.end()),
                            (other.slot.offset, other.slot.end())
                        ) || other.slot.bytes == 0,
                        "{} overlaps a persistent vision buffer",
                        other.name
                    );
                }
            }
        }
    }
}

/// Every launch of the tower finds the buffers it reads and writes alive together: a buffer that is
/// dead in a launch that uses it could get the memory of another buffer of that launch.
#[test]
fn the_buffers_of_a_tower_launch_are_alive_together() {
    const LAUNCHES: [(&str, &[&str]); 6] = [
        (
            "patchify",
            &["rgb_u8", "patches_fp16", "rope_cos", "rope_sin"],
        ),
        (
            "patch embedding",
            &["patches_fp16", "hidden", "block_workspace"],
        ),
        (
            "attention half",
            &[
                "hidden",
                "normed",
                "qkv",
                "q",
                "k",
                "v",
                "attn_out",
                "rope_cos",
                "rope_sin",
                "block_workspace",
            ],
        ),
        (
            "MLP half",
            &[
                "hidden",
                "normed",
                "q",
                "mlp_mid",
                "mlp_aux",
                "mlp_gate_up",
                "block_workspace",
            ],
        ),
        ("post norm and merge", &["hidden", "k", "merged"]),
        (
            "projector",
            &[
                "merged",
                "proj_mid",
                "merger_scratch",
                "projector_workspace",
                "mlp_mid",
                "mlp_aux",
                "mlp_gate_up",
                "vision_embeds",
            ],
        ),
    ];
    let layout = scratch(true, 1024).layout().layout;
    for (launch, buffers) in LAUNCHES {
        let steps: Vec<ScratchSteps> = buffers
            .iter()
            .map(|buffer| {
                let name = format!("vision.{buffer}");
                layout
                    .placements()
                    .iter()
                    .find(|placement| placement.name == name)
                    .unwrap_or_else(|| panic!("{name} is not placed"))
                    .steps
            })
            .collect();
        let alive_together = (0..ScratchSteps::MAX_STEPS).any(|step| {
            steps
                .iter()
                .all(|alive| alive.overlaps(ScratchSteps::at(step)))
        });
        assert!(alive_together, "{launch}: its buffers share no step");
    }
}

/// The tower moves no buffer of the layers: their persistent buffers keep their offsets, and the
/// buffers of their phases keep theirs from the start of the arena, which the tower's two persistent
/// buffers push back. The hole buffers are not compared: their slot is what the arena leaves idle,
/// which a tower larger than the layers widens.
#[test]
fn the_tower_moves_no_buffer_of_the_layers() {
    let of_the_layers = |layout: &ScratchLayout| {
        let mut buffers: Vec<_> = layout
            .placements()
            .iter()
            .filter(|placement| !placement.name.starts_with("vision."))
            .filter(|placement| !HOLE_BUFFERS.contains(&placement.name))
            .map(|placement| {
                let base = match placement.life {
                    ScratchLife::Persistent => 0,
                    _ => layout.persistent_bytes(),
                };
                (
                    placement.name,
                    placement.slot.offset - base,
                    placement.slot.bytes,
                )
            })
            .collect();
        buffers.sort_unstable();
        buffers
    };
    for tokens in TOKENS {
        let with = of_the_layers(&scratch(true, tokens).layout().layout);
        let without = of_the_layers(&scratch(false, tokens).layout().layout);
        assert!(without.iter().any(|&(_, _, bytes)| bytes > 0));
        assert_eq!(with, without, "{tokens} tokens");
    }
}

/// The tower costs its persistent rows plus the larger of its intermediates and the layers' arena,
/// not the sum: the intermediates are dead when the first layer starts.
#[test]
fn the_tower_intermediates_share_the_arena_with_the_layers() {
    for tokens in TOKENS {
        let with = scratch(true, tokens);
        let without = scratch(false, tokens);
        let tower_only = GlmStageScratchBytes {
            vision: with.vision,
            ..GlmStageScratchBytes::default()
        };
        let layers_arena = arena_of(&without);
        let tower_arena = arena_of(&tower_only);
        assert!(tower_arena > 0 && layers_arena > 0);
        let layout_with = with.layout().layout;
        let persistent_with = layout_with.persistent_bytes();
        let persistent_without = without.layout().layout.persistent_bytes();
        // Only the two buffers of the rows are persistent additions (aligned each).
        assert_eq!(
            persistent_with - persistent_without,
            scratch_aligned(with.vision.step_embeds)
                + scratch_aligned(with.vision.vision_positions)
        );
        assert_eq!(
            arena_of(&with),
            layers_arena.max(tower_arena),
            "{tokens} tokens: the arena is the larger group, not the sum"
        );
        eprintln!(
            "{tokens} tokens: layers arena {} MiB, tower arena {} MiB, tower rows {} MiB",
            layers_arena / MIB,
            tower_arena / MIB,
            with.vision.persistent_bytes() / MIB
        );
        assert!(
            with.total() < without.total() + with.vision.total(),
            "{tokens} tokens: sharing saves memory"
        );
    }
}

/// Within the tower, buffers that are not alive in one kernel launch share memory: the pixels and
/// patches of the first launches sit where the attention buffers of the blocks are.
#[test]
fn the_tower_pixels_share_memory_with_the_attention_buffers() {
    let layout = scratch(true, 1024).layout();
    let vision = layout.slots.vision;
    assert!(vision.rgb_u8.bytes > 0 && vision.q.bytes > 0);
    // Whatever is first-fit, the first launches' buffers sit on buffers of later launches.
    let later = [
        vision.q,
        vision.k,
        vision.v,
        vision.attn_out,
        vision.mlp_mid,
        vision.mlp_aux,
        vision.mlp_gate_up,
        vision.merged,
        vision.vision_embeds,
    ];
    for early in [vision.rgb_u8, vision.patches_fp16] {
        assert!(
            later
                .iter()
                .any(|b| overlap((early.offset, early.end()), (b.offset, b.end())))
        );
    }
    // The residual stream lives through the blocks and the merge, the output projection (`q`)
    // through both halves of a block, and `k` takes the post norm's output for the merge: nothing
    // that is alive with one of them sits on it.
    let apart = |a: ScratchSlot, others: &[ScratchSlot]| {
        others
            .iter()
            .all(|b| !overlap((a.offset, a.end()), (b.offset, b.end())))
    };
    assert!(apart(
        vision.hidden,
        &[
            vision.q,
            vision.k,
            vision.attn_out,
            vision.mlp_mid,
            vision.merged
        ]
    ));
    assert!(apart(
        vision.q,
        &[
            vision.k,
            vision.v,
            vision.attn_out,
            vision.normed,
            vision.mlp_mid,
            vision.mlp_gate_up
        ]
    ));
    assert!(apart(
        vision.k,
        &[vision.v, vision.attn_out, vision.qkv, vision.merged]
    ));
    // The merge writes where a buffer of the blocks was: `q` is dead by then.
    assert!(!apart(
        vision.merged,
        &[vision.q, vision.v, vision.attn_out, vision.qkv]
    ));
}

/// The attention buffers of a block are dead when its MLP starts, so the MLP buffers take their
/// place, and the arena of the tower is the largest launch of the encode rather than the sum of the
/// attention half and the MLP half: for the checkpoint's largest image it is what is alive in the
/// largest launch (the attention half: the residual stream, q, k, v and the attention's output of
/// the whole batch), to the byte.
#[test]
fn the_mlp_buffers_take_the_place_of_the_attention_buffers() {
    let layout = scratch(true, 2048).layout();
    let vision = layout.slots.vision;
    let attention = [vision.k, vision.v, vision.attn_out, vision.qkv];
    for mlp in [vision.mlp_mid, vision.mlp_aux, vision.mlp_gate_up] {
        assert!(
            attention
                .iter()
                .any(|b| overlap((mlp.offset, mlp.end()), (b.offset, b.end()))),
            "an MLP buffer shares no memory with the attention buffers"
        );
    }
    let tower_only = GlmStageScratchBytes {
        vision: scratch(true, 2048).vision,
        ..GlmStageScratchBytes::default()
    };
    let tower_layout = tower_only.layout().layout;
    let alive_in = |step: u8| -> usize {
        tower_layout
            .placements()
            .iter()
            .filter(|p| matches!(p.life, ScratchLife::Phase(_)))
            .filter(|p| p.steps.overlaps(ScratchSteps::at(step)))
            .map(|p| scratch_aligned(p.slot.bytes))
            .sum()
    };
    let launches: Vec<usize> = (0..ScratchSteps::MAX_STEPS).map(alive_in).collect();
    let largest_launch = launches.iter().copied().max().unwrap();
    let tower_arena = arena_of(&tower_only);
    eprintln!("tower arena {tower_arena} B, launches {:?}", &launches[..6]);
    assert_eq!(tower_arena, largest_launch);
    // The attention half is the largest launch, and it is five buffers of the batch plus the
    // chunks, the RoPE tables and the blocks' dequantization workspace (about 360 MiB); the image
    // boundaries and grids are the rest.
    assert_eq!(largest_launch, launches[2]);
    let batch = 32000 * 1024 * 2;
    let chunks = (4096 * 1024 * 2) + (4096 * 3072 * 2) + (4096 * 1024 * 2);
    let rope = 2 * 32000 * 32 * 4;
    assert!(tower_arena >= 5 * batch + chunks + rope);
    assert!(tower_arena < 5 * batch + chunks + rope + MIB);
}

/// `config.json` and `processor_config.json` of the checkpoint give the shape the buffers are sized
/// by, the largest linears of the two parts and the largest batch: one image of 8000 merged tokens.
#[test]
fn the_capacity_follows_the_real_checkpoint_configs() {
    let capacity = glm_vision_capacity().unwrap();
    // The GLM blocks normalize q and k, and the planner's views are never split among ranks.
    let tower = VisionWorkspaceDims {
        qk_norm: true,
        split_slack_rows: 0,
        ..glm_dims()
    };
    assert_eq!(capacity.dims, tower);
    assert_eq!(capacity.dequant, GLM_DEQUANT);
    assert_eq!(capacity.max_batch_merged_tokens(), 8000);
    // A step's buffers: the batch of the largest image (or of 500 smallest), and the rows of the
    // step's own tokens.
    let bytes = capacity.buffer_bytes(1024);
    assert_eq!(bytes, tower.buffer_bytes(32000, 500, 1024, GLM_DEQUANT));
    assert_eq!(bytes.step_embeds, 1024 * 4096 * 2);
}

fn first_stage_budget(cfg: &crate::ModelConfig) -> crate::capacity::VramBudget {
    let config = EngineConfig {
        max_concurrency: 4,
        max_context: 262144,
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    };
    glm_stage_budget(
        &config,
        cfg,
        &GlmWeightLayout::new(cfg, 1).unwrap(),
        (SpecAccelPolicy::None, 0),
        None,
        1,
        4096,
        0,
        StageShare {
            first_layer: 0,
            num_layers: 6,
            is_first: true,
            is_last: false,
        },
        32768 * MIB as u64,
        32495 * MIB as u64,
    )
}

/// The first stage's budget holds the packed tower as weights and its workspace as activations, so
/// it has fewer KV blocks than the same stage of a model without a tower.
#[test]
fn plan_glm_stage0_with_vision_reserves_tower_bytes() {
    let without = first_stage_budget(&glm_config().unwrap());
    let with = first_stage_budget(&glm_config_with_tower().unwrap());
    assert_eq!(
        with.estimated_weights_bytes - without.estimated_weights_bytes,
        GLM_TOWER_BYTES
    );
    let workspace_delta = with.activation_workspace_bytes - without.activation_workspace_bytes;
    let rows = glm_vision_capacity()
        .unwrap()
        .buffer_bytes(4096)
        .persistent_bytes();
    assert!(
        workspace_delta >= rows as u64,
        "the workspace takes at least the persistent rows ({workspace_delta} B)"
    );
    assert!(with.num_kv_blocks < without.num_kv_blocks);
    let kv_taken = without.kv_cache_bytes - with.kv_cache_bytes;
    assert!(
        kv_taken >= GLM_TOWER_BYTES + workspace_delta - with.kv_block_bytes,
        "the KV cache gives back what the tower takes"
    );
    eprintln!(
        "first stage, steps of 4096 tokens: {} KV blocks without the tower, {} with it; the KV \
         cache gives back {} MiB (tower weights {} MiB, workspace {} MiB)",
        without.num_kv_blocks,
        with.num_kv_blocks,
        kv_taken / MIB as u64,
        GLM_TOWER_BYTES / MIB as u64,
        workspace_delta / MIB as u64
    );
    // Another stage does not hold the tower.
    let config = EngineConfig {
        max_concurrency: 4,
        max_context: 262144,
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    };
    let middle = |cfg: &crate::ModelConfig| {
        glm_stage_budget(
            &config,
            cfg,
            &GlmWeightLayout::new(cfg, 1).unwrap(),
            (SpecAccelPolicy::None, 0),
            None,
            1,
            4096,
            0,
            StageShare {
                first_layer: 12,
                num_layers: 6,
                is_first: false,
                is_last: false,
            },
            32768 * MIB as u64,
            32495 * MIB as u64,
        )
    };
    assert_eq!(
        middle(&glm_config().unwrap()).num_kv_blocks,
        middle(&glm_config_with_tower().unwrap()).num_kv_blocks
    );
}

/// A pack with a tower but no workspace shape (or the reverse) is refused by name rather than
/// planned without the tower.
#[test]
fn a_tower_without_its_workspace_shape_is_refused_by_name() {
    let mut no_workspace = glm_config_with_tower().unwrap();
    no_workspace.vision_workspace = None;
    let err = GlmWeightLayout::new(&no_workspace, 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("vision_workspace"), "{err}");

    let mut no_tower = glm_config_with_tower().unwrap();
    no_tower.vision_tower_bytes = 0;
    let err = GlmWeightLayout::new(&no_tower, 1).unwrap_err().to_string();
    assert!(err.contains("vision_tower_bytes"), "{err}");
}

/// A pack without a tower is a text-only model: whatever `config.json` declares, it is planned
/// with no tower bytes and no tower workspace.
#[test]
fn a_text_only_pack_is_planned_without_the_tower() {
    let mut json = crate::fixtures::glm_config_json();
    json["vision_config"] = crate::fixtures::glm_vision_config_json();
    let declared = crate::ModelConfig::from_json_value(&json).unwrap();
    assert_eq!(declared.vision_tower_bytes, 0);
    assert!(declared.vision_workspace.is_none());
    let plain = first_stage_budget(&glm_config().unwrap());
    let budget = first_stage_budget(&declared);
    assert_eq!(
        budget.estimated_weights_bytes,
        plain.estimated_weights_bytes
    );
    assert_eq!(
        budget.activation_workspace_bytes,
        plain.activation_workspace_bytes
    );
    assert_eq!(budget.num_kv_blocks, plain.num_kv_blocks);
}
