// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The stage scratch held against what the kernels of every block read and write, and against the
// shapes of the buffers; no GPU needed.
//
// The lists below are written from the forward passes, launch by launch, and share nothing with the
// step tables of the layout (`glm_scratch_steps.rs`) or its size functions: a lifetime that is too
// short, a buffer that is too small or an offset the layout gets wrong shows up here rather than
// only on a card.

use std::collections::{BTreeMap, BTreeSet};

use crate::fixtures::glm_config;
use crate::glm_scratch::{
    GLM_PHASE_DENSE, GLM_PHASE_KDA, GLM_PHASE_MLA, GLM_PHASE_MOE, GlmScratchDims, GlmStageLayers,
    GlmStageScratchBytes, IndexerOwned, glm_stage_scratch_bytes,
};
use crate::glm_tp::GlmTpDims;
use crate::scratch_layout::{ScratchLife, ScratchPhase, ScratchPlacement};
use crate::scratch_layout_tests::{MIB, SCORES_BYTES, overlap, stage_kinds};
use crate::vision_buffers::VisionBuffers;

/// One kernel launch: the buffers it reads and writes, and the workspaces it is handed (their
/// content does not outlive the launch).
struct Launch {
    reads: &'static [&'static str],
    writes: &'static [&'static str],
    workspaces: &'static [&'static str],
}

const fn launch(
    reads: &'static [&'static str],
    writes: &'static [&'static str],
    workspaces: &'static [&'static str],
) -> Launch {
    Launch {
        reads,
        writes,
        workspaces,
    }
}

/// The KDA block. `block_in` and `block_out` are persistent and left out.
const KDA: &[Launch] = &[
    // q|k|v projection (FP8)
    launch(&[], &["kda.qkv"], &["kda.workspace"]),
    // b|f_a|g_a projection (FP16: no workspace)
    launch(&[], &["kda.bfg"], &[]),
    // the two gate branches sliced out of it
    launch(&["kda.bfg"], &["kda.f_a"], &[]),
    launch(&["kda.bfg"], &["kda.g_a"], &[]),
    // f_b (FP16)
    launch(&["kda.f_a"], &["kda.g_raw"], &[]),
    // short convolution
    launch(&["kda.qkv"], &["kda.qkv_conv"], &[]),
    // delta rule, chunked and/or recurrent
    launch(
        &["kda.qkv_conv", "kda.g_raw", "kda.bfg"],
        &["kda.recurrent"],
        &["kda.chunk"],
    ),
    // g_b (FP16)
    launch(&["kda.g_a"], &["kda.gate"], &[]),
    // gated RMSNorm
    launch(&["kda.recurrent", "kda.gate"], &["kda.normed"], &[]),
    // output projection (FP8) into block_out
    launch(&["kda.normed"], &[], &["kda.workspace"]),
];

/// The sparse-MLA block with its indexer.
const MLA: &[Launch] = &[
    launch(&[], &["mla.q_a"], &["mla.workspace"]),
    launch(&["mla.q_a"], &["mla.q_a_normed"], &[]),
    launch(&[], &["mla.kv_c"], &["mla.workspace"]),
    // RMSNorm of kv_c in place
    launch(&["mla.kv_c"], &["mla.kv_c"], &[]),
    launch(&["mla.q_a_normed"], &["mla.q"], &["mla.workspace"]),
    // per-head query up-projection
    launch(&["mla.q"], &["mla.q_latent"], &[]),
    // the indexer's select: several kernels, one step
    launch(
        &["mla.q_a_normed"],
        &[
            "idx.q",
            "idx.q_rotated",
            "idx.k",
            "idx.k_normed",
            "idx.gate",
            "idx.weights",
            "idx.pooled",
            "idx.scores",
            "idx.owned_lb",
            "idx.owned_counts",
            "idx.pool_topk",
            "idx.topk",
        ],
        &[],
    ),
    // the INT8 latent rows written to the cache
    launch(&["mla.kv_c"], &[], &[]),
    launch(
        &["mla.q_latent", "idx.topk"],
        &["mla.o_latent"],
        &["mla.attn_workspace"],
    ),
    // per-head output up-projection
    launch(&["mla.o_latent"], &["mla.o_heads"], &[]),
    launch(&["mla.o_heads"], &[], &["mla.workspace"]),
];

/// The dense MLP and the mHC expand that reads its output.
const DENSE: &[Launch] = &[
    launch(&[], &["dense.gate_up"], &["dense.workspace"]),
    launch(&["dense.gate_up"], &["dense.mid"], &[]),
    launch(&["dense.mid"], &["dense.out"], &["dense.workspace"]),
    launch(&["dense.out"], &[], &[]),
];

/// The MoE block: router, shared expert, routed experts.
const MOE: &[Launch] = &[
    launch(&[], &["moe.router_logits"], &[]),
    launch(
        &["moe.router_logits"],
        &["moe.expert_ids", "moe.expert_weights"],
        &[],
    ),
    launch(&[], &["shared.gate_up"], &["moe.workspace"]),
    launch(&["shared.gate_up"], &["shared.mid"], &[]),
    launch(&["shared.mid"], &["shared.out"], &["moe.workspace"]),
    launch(
        &["moe.expert_ids", "moe.expert_weights", "shared.out"],
        &[],
        &["moe.workspace"],
    ),
];

const BLOCKS: [(ScratchPhase, &[Launch]); 4] = [
    (GLM_PHASE_KDA, KDA),
    (GLM_PHASE_MLA, MLA),
    (GLM_PHASE_DENSE, DENSE),
    (GLM_PHASE_MOE, MOE),
];

/// The launches in which a buffer of the block must keep its bytes, one bit per launch: for data
/// every launch from the first that touches it to the last, for a workspace only the launches that
/// are handed it.
fn lives(block: &[Launch]) -> BTreeMap<&'static str, u64> {
    let mut data: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut lives: BTreeMap<&'static str, u64> = BTreeMap::new();
    for (step, launch) in block.iter().enumerate() {
        for &name in launch.reads.iter().chain(launch.writes) {
            data.entry(name).or_insert((step, step)).1 = step;
        }
        for &name in launch.workspaces {
            *lives.entry(name).or_default() |= 1 << step;
        }
    }
    for (name, (first, last)) in data {
        lives.insert(
            name,
            (first..=last).fold(0, |mask, step| mask | (1 << step)),
        );
    }
    lives
}

const TOKENS: [usize; 6] = [8, 511, 1000, 2048, 4096, 8192];

fn dims(width: usize) -> GlmScratchDims {
    let cfg = glm_config().unwrap();
    GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, width).unwrap())
}

fn bytes_of(width: usize, layers: &GlmStageLayers, tokens: usize) -> GlmStageScratchBytes {
    glm_stage_scratch_bytes(
        &dims(width),
        layers,
        tokens,
        SCORES_BYTES,
        IndexerOwned {
            seqs: 4,
            blocks_per_seq: 1025,
        },
    )
}

/// No two buffers that the kernels keep alive in one launch share a byte, a persistent buffer
/// shares none with anything, and every buffer of a block is in the block's phase.
#[test]
fn no_launch_finds_a_live_buffer_under_another() {
    for width in [1, 2] {
        for (kind, layers) in stage_kinds() {
            for tokens in TOKENS {
                let what = format!("{kind}, TP{width}, {tokens} tokens");
                let layout = bytes_of(width, &layers, tokens).layout().layout;
                let placed: Vec<&ScratchPlacement> = layout
                    .placements()
                    .iter()
                    .filter(|p| p.slot.bytes > 0)
                    .collect();
                let block_of: BTreeMap<&str, (ScratchPhase, u64)> = BLOCKS
                    .iter()
                    .flat_map(|&(phase, block)| {
                        lives(block)
                            .into_iter()
                            .map(move |(name, life)| (name, (phase, life)))
                    })
                    .collect();
                for (i, a) in placed.iter().enumerate() {
                    assert!(
                        a.slot.offset + a.slot.bytes <= layout.total(),
                        "{what}: {}",
                        a.name
                    );
                    for b in &placed[i + 1..] {
                        if !overlap((a.slot.offset, a.slot.end()), (b.slot.offset, b.slot.end())) {
                            continue;
                        }
                        let apart = match (a.life, b.life) {
                            (ScratchLife::Phase(x), ScratchLife::Phase(y)) if x != y => true,
                            (ScratchLife::Phase(_), ScratchLife::Phase(_)) => {
                                match (block_of.get(a.name), block_of.get(b.name)) {
                                    (Some(&(_, x)), Some(&(_, y))) => x & y == 0,
                                    // A phase with no list has one launch: nothing may share.
                                    _ => false,
                                }
                            }
                            _ => false,
                        };
                        assert!(apart, "{what}: {} and {} share memory", a.name, b.name);
                    }
                }
            }
        }
    }
}

/// The step table of every block buffer is what the launches say: a shorter one corrupts data, a
/// longer one gives memory away. Every phase buffer of a block is in the lists and the other way
/// round.
#[test]
fn the_step_tables_are_the_launches_of_the_blocks() {
    let layers = GlmStageLayers {
        is_first: true,
        has_kda: true,
        has_mla: true,
        has_dense: true,
        has_moe: true,
        is_last: true,
    };
    let layout = bytes_of(1, &layers, 1000).layout().layout;
    for (phase, block) in BLOCKS {
        let expected = lives(block);
        let in_phase: BTreeSet<&str> = layout
            .placements()
            .iter()
            .filter(|p| p.life == ScratchLife::Phase(phase))
            .map(|p| p.name)
            .collect();
        assert_eq!(
            in_phase,
            expected.keys().copied().collect(),
            "phase {}",
            phase.0
        );
        for p in layout.placements() {
            if p.life == ScratchLife::Phase(phase) {
                assert_eq!(
                    p.steps.mask(),
                    expected[p.name],
                    "{}: table {:#b}, launches {:#b}",
                    p.name,
                    p.steps.mask(),
                    expected[p.name]
                );
            }
        }
    }
}

/// Bytes of every buffer of a stage with all block kinds, from the shapes of `config.json` as one
/// card of `width` holds them. The hole buffers (`kda.chunk`, `head.workspace`) are left out: their
/// slot is the hole, their least size is checked below.
fn shapes(width: usize, t: usize) -> BTreeMap<&'static str, usize> {
    let heads = 64 / width;
    let inner = heads * 128;
    let dense = 12_288 / width;
    let shared = 2048 / width;
    let hidden = 4096;
    let mut bytes = BTreeMap::from([
        ("streams", t * 4 * hidden * 4),
        ("hc.mixes", t * 24 * 4),
        ("hc.pre", t * 4 * 4),
        ("hc.post", t * 4 * 4),
        ("hc.comb", t * 4 * 4 * 4),
        ("block_in", t * hidden * 2),
        ("block_out", t * hidden * 2),
        ("embedded", t * hidden * 2),
        ("kda.qkv", t * 3 * inner * 2),
        ("kda.qkv_conv", t * 3 * inner * 2),
        ("kda.bfg", t * (heads + 2 * 128) * 2),
        ("kda.f_a", t * 128 * 2),
        ("kda.g_a", t * 128 * 2),
        ("kda.g_raw", t * inner * 2),
        ("kda.gate", t * inner * 2),
        ("kda.recurrent", t * inner * 4),
        ("kda.normed", t * inner * 2),
        ("kda.workspace", 3 * inner * hidden * 2),
        ("mla.q_a", t * 1536 * 2),
        ("mla.q_a_normed", t * 1536 * 2),
        ("mla.kv_c", t * 512 * 2),
        ("mla.q", t * heads * 256 * 2),
        ("mla.q_latent", t * heads * 512 * 2),
        ("mla.o_latent", t * heads * 512 * 2),
        ("mla.o_heads", t * heads * 256 * 2),
        ("mla.attn_workspace", 4096 * (512 * 4 + 2 * 4) + 512),
        ("mla.workspace", heads * 256 * hidden * 2),
        ("idx.q", t * 32 * 128 * 2),
        ("idx.q_rotated", t * 32 * 128 * 2),
        ("idx.k", t * 128 * 2),
        ("idx.k_normed", t * 128 * 2),
        ("idx.gate", t * 128 * 2),
        ("idx.weights", t * 32 * 4),
        ("idx.pooled", t * 128 * 2),
        ("idx.scores", SCORES_BYTES),
        ("idx.owned_lb", 4 * 1025 * 4),
        ("idx.owned_counts", 4 * 4),
        ("idx.pool_topk", t * (2048 / 4) * 4),
        ("idx.topk", t * (2048 + 4 - 1) * 4),
        ("dense.gate_up", t * 2 * dense * 2),
        ("dense.mid", t * dense * 2),
        ("dense.out", t * hidden * 2),
        ("dense.workspace", 2 * dense * hidden * 2),
        ("moe.router_logits", t * 288 * 4),
        ("moe.expert_ids", t * 8 * 4),
        ("moe.expert_weights", t * 8 * 4),
        ("shared.gate_up", t * 2 * shared * 2),
        ("shared.mid", t * shared * 2),
        ("shared.out", t * hidden * 2),
    ]);
    // The experts' kernel owns its layout; its need is above the shared expert's GEMMs here.
    let experts = onecat_ops::moe::moe_nvfp4_grouped_workspace_bytes(
        i32::try_from(t).unwrap(),
        288,
        8,
        4096,
        i32::try_from(shared).unwrap(),
    );
    bytes.insert("moe.workspace", experts.max(2 * shared * hidden * 2));
    bytes
}

#[test]
fn every_buffer_has_the_size_of_its_shape() {
    let layers = GlmStageLayers {
        is_first: true,
        has_kda: true,
        has_mla: true,
        has_dense: true,
        has_moe: true,
        is_last: true,
    };
    for width in [1, 2] {
        for tokens in TOKENS {
            let what = format!("TP{width}, {tokens} tokens");
            let bytes = bytes_of(width, &layers, tokens);
            let layout = bytes.layout().layout;
            let mut placed: BTreeMap<&str, usize> = layout
                .placements()
                .iter()
                .map(|p| (p.name, p.slot.bytes))
                .collect();
            assert_eq!(placed.len(), layout.placements().len(), "{what}: names");
            assert!(
                placed.remove("kda.chunk").unwrap() >= bytes.kda.chunk,
                "{what}"
            );
            assert!(
                placed.remove("head.workspace").unwrap() >= bytes.head_workspace,
                "{what}"
            );
            // Without a drafter its buffers take no byte.
            for name in ["ctx_cat", "ctx_hidden", "k", "v", "workspace"] {
                let slot = placed.remove(format!("draft.{name}").as_str());
                assert_eq!(slot, Some(0), "{what}: draft.{name}");
            }
            // Nor does a stage without the vision tower spend any on its buffers.
            let before = placed.len();
            placed.retain(|name, bytes| {
                let tower = name.starts_with("vision.");
                assert!(!tower || *bytes == 0, "{what}: {name}");
                !tower
            });
            let towers = before - placed.len();
            assert_eq!(towers, VisionBuffers::<usize>::NAMES.len(), "{what}");
            assert_eq!(placed, shapes(width, tokens), "{what}");
            // One chunk of 8 columns of the head's weight in FP16.
            assert_eq!(bytes.head_workspace, 8 * 4096 * 2, "{what}");
            assert!(layout.total() < 64 * 1024 * MIB, "{what}");
        }
    }
}

/// Every offset the layout hands out is on a 256-byte boundary, the VRAM pool's granularity, also
/// behind buffers whose sizes are not.
#[test]
fn every_buffer_starts_on_a_256_byte_boundary() {
    for width in [1, 2] {
        for (kind, layers) in stage_kinds() {
            for tokens in TOKENS {
                for p in bytes_of(width, &layers, tokens)
                    .layout()
                    .layout
                    .placements()
                {
                    assert_eq!(
                        p.slot.offset % 256,
                        0,
                        "{kind}, TP{width}, {tokens} tokens: {}",
                        p.name
                    );
                }
            }
        }
    }
}
