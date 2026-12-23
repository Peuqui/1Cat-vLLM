// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The two partitions of the scratch of a splitting GLM stage (`glm_split_scratch.rs`), without a
//! GPU. The life of every buffer in a split step is written down here on its own (`buffers`), and
//! no two buffers that can be live at the same time may share a byte.

use crate::accel::SpecAccelPolicy;
use crate::capacity::VramBudget;
use crate::config::EngineConfig;
use crate::fixtures::{glm_config, glm_config_with_tower, pp_config, v100};
use crate::glm_budget::{self, INDEXER_SCORES_BUDGET_BYTES, glm_indexer_owned, glm_step_tokens};
use crate::glm_scratch::{
    GLM_HC_STREAMS, GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, GlmStageScratchSlots,
    HcScratchSlots, IndexerScratchSlots, KdaScratchSlots, MlaScratchSlots, MlpScratchSlots,
    MoeScratchSlots, glm_stage_scratch_bytes,
};
use crate::glm_split_scratch::{GlmScratchBytes, GlmSplitScratchLayout, glm_split_rows};
use crate::glm_tp::GlmTpDims;
use crate::glm_weights::GlmWeightLayout;
use crate::model_config::ModelConfig;
use crate::pp_stages::StageShare;
use crate::prefill_halves::{
    PARTNER_BUILD_BYTES, PARTNER_SESSION_BYTES, partner_capacity, split_head_rows,
    split_stage_bytes,
};
use crate::scratch_layout::ScratchSlot;
use crate::spec_drafter::SpecBudget;
use crate::stage_layout::{StageLayout, VALID_TP_WIDTHS};
use crate::vision_buffers::VisionBuffers;

/// Step sizes: the smallest the overlap switch takes, odd ones, and the prefill chunks in use.
const STEPS: [usize; 8] = [128, 192, 512, 1023, 1024, 2048, 4096, 8192];

/// How a buffer lives in a split step, in which the halves alternate in the compute and only the
/// tail of a block (all-reduce, mHC expand) runs beside the compute or the tail of the other half.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Life {
    /// Written and read by the compute of a half alone.
    Compute,
    /// Read or written by the tail of a half's block.
    Tail,
    /// The streams of the whole step: each half reads and writes its own rows.
    Streams,
    /// Not touched by a half.
    Unused,
}

/// Every buffer of a half with its life. The structs are taken apart without `..`, so a buffer the
/// scratch gains must be given a life here.
fn buffers(slots: &GlmStageScratchSlots) -> Vec<(&'static str, Life, ScratchSlot)> {
    use Life::{Compute, Streams, Tail, Unused};
    let GlmStageScratchSlots {
        hc:
            HcScratchSlots {
                mixes,
                pre,
                post,
                comb,
            },
        block_in,
        block_out,
        streams,
        embedded,
        vision,
        kda:
            KdaScratchSlots {
                qkv,
                qkv_conv,
                bfg,
                f_a,
                g_a,
                g_raw,
                gate,
                recurrent,
                normed,
                chunk,
                workspace: kda_workspace,
            },
        mla:
            MlaScratchSlots {
                q_a,
                q_a_normed,
                kv_c,
                q,
                q_latent,
                o_latent,
                o_heads,
                attn_workspace,
                indexer:
                    IndexerScratchSlots {
                        q: idx_q,
                        q_rotated,
                        k,
                        k_normed,
                        gate: idx_gate,
                        weights,
                        pooled,
                        scores,
                        owned_lb,
                        owned_counts,
                        pool_topk,
                        topk,
                    },
                workspace: mla_workspace,
            },
        dense: MlpScratchSlots { gate_up, mid, out },
        dense_workspace,
        moe:
            MoeScratchSlots {
                router_logits,
                expert_ids,
                expert_weights,
                shared:
                    MlpScratchSlots {
                        gate_up: shared_gate_up,
                        mid: shared_mid,
                        out: shared_out,
                    },
                workspace: moe_workspace,
            },
        head_workspace,
    } = *slots;
    let mut all = vec![
        ("hc.mixes", Compute, mixes),
        ("hc.pre", Compute, pre),
        // Written by the collapse, read by the expand behind the all-reduce.
        ("hc.post", Tail, post),
        ("hc.comb", Tail, comb),
        // Read by the attention or the feed-forward, never after it.
        ("block_in", Compute, block_in),
        // Summed over the stage in place and read by the expand.
        ("block_out", Tail, block_out),
        ("streams", Streams, streams),
        ("embedded", Unused, embedded),
        ("kda.qkv", Compute, qkv),
        ("kda.qkv_conv", Compute, qkv_conv),
        ("kda.bfg", Compute, bfg),
        ("kda.f_a", Compute, f_a),
        ("kda.g_a", Compute, g_a),
        ("kda.g_raw", Compute, g_raw),
        ("kda.gate", Compute, gate),
        ("kda.recurrent", Compute, recurrent),
        ("kda.normed", Compute, normed),
        ("kda.chunk", Compute, chunk),
        ("kda.workspace", Compute, kda_workspace),
        ("mla.q_a", Compute, q_a),
        ("mla.q_a_normed", Compute, q_a_normed),
        ("mla.kv_c", Compute, kv_c),
        ("mla.q", Compute, q),
        ("mla.q_latent", Compute, q_latent),
        ("mla.o_latent", Compute, o_latent),
        ("mla.o_heads", Compute, o_heads),
        ("mla.attn_workspace", Compute, attn_workspace),
        ("idx.q", Compute, idx_q),
        ("idx.q_rotated", Compute, q_rotated),
        ("idx.k", Compute, k),
        ("idx.k_normed", Compute, k_normed),
        ("idx.gate", Compute, idx_gate),
        ("idx.weights", Compute, weights),
        ("idx.pooled", Compute, pooled),
        ("idx.scores", Compute, scores),
        ("idx.owned_lb", Compute, owned_lb),
        ("idx.owned_counts", Compute, owned_counts),
        // Gathered over the stage inside the indexer, before the compute of the block ends.
        ("idx.pool_topk", Compute, pool_topk),
        ("idx.topk", Compute, topk),
        ("mla.workspace", Compute, mla_workspace),
        ("dense.gate_up", Compute, gate_up),
        ("dense.mid", Compute, mid),
        // Summed over the stage and read by the expand: the block output of a dense layer.
        ("dense.out", Tail, out),
        ("dense.workspace", Compute, dense_workspace),
        ("moe.router_logits", Compute, router_logits),
        ("moe.expert_ids", Compute, expert_ids),
        ("moe.expert_weights", Compute, expert_weights),
        ("shared.gate_up", Compute, shared_gate_up),
        ("shared.mid", Compute, shared_mid),
        // Added into `block_out` before the all-reduce.
        ("shared.out", Compute, shared_out),
        ("moe.workspace", Compute, moe_workspace),
        ("head.workspace", Unused, head_workspace),
    ];
    let mut tower = Vec::new();
    vision
        .try_map(|slot| {
            tower.push(*slot);
            Ok::<(), std::convert::Infallible>(())
        })
        .map(|_: VisionBuffers<()>| ())
        .unwrap_or_else(|never| match never {});
    all.extend(tower.into_iter().map(|slot| ("vision", Unused, slot)));
    all
}

fn meet(a: ScratchSlot, b: ScratchSlot) -> bool {
    a.bytes > 0 && b.bytes > 0 && a.offset < b.end() && b.offset < a.end()
}

/// No two buffers of a split step that can be live at once share a byte.
fn check_lives(what: &str, split: &GlmSplitScratchLayout) {
    let [a, b] = &split.halves;
    let halves = [buffers(a), buffers(b)];
    // Between the halves: the compute of one never runs beside the compute of the other, anything
    // else can.
    for &(name_a, life_a, slot_a) in &halves[0] {
        for &(name_b, life_b, slot_b) in &halves[1] {
            let both_compute = life_a == Life::Compute && life_b == Life::Compute;
            let both_streams = life_a == Life::Streams && life_b == Life::Streams;
            assert!(
                both_compute || both_streams || !meet(slot_a, slot_b),
                "{what}: {name_a} of half A shares memory with {name_b} of half B"
            );
        }
    }
    // Within a half a tail buffer is live from the compute on, so it shares with nothing.
    for half in &halves {
        for (index, &(name, life, slot)) in half.iter().enumerate() {
            for &(other_name, other_life, other) in &half[index + 1..] {
                let apart = life != Life::Compute || other_life != Life::Compute;
                assert!(
                    !apart || !meet(slot, other),
                    "{what}: {name} shares memory with {other_name}"
                );
            }
            assert!(
                life != Life::Unused || slot.bytes == 0,
                "{what}: {name} is allocated for a half, which never touches it"
            );
            assert!(
                slot.end() <= split.layout.total() || slot.bytes == 0,
                "{what}: {name}"
            );
        }
    }
    // Compute buffers of one half: the step tables of their phase decide.
    let placements = split.layout.placements();
    for (index, p) in placements.iter().enumerate() {
        for q in &placements[index + 1..] {
            assert!(
                !p.conflicts_with(q) || !meet(p.slot, q.slot),
                "{what}: {} shares memory with {}",
                p.name,
                q.name
            );
        }
    }
    // Every placed buffer is one a half names.
    for placement in placements.iter().filter(|p| p.slot.bytes > 0) {
        assert!(
            halves
                .iter()
                .flatten()
                .any(|&(_, _, slot)| slot == placement.slot),
            "{what}: {} belongs to no half",
            placement.name
        );
    }
}

/// Buffers of the compute exist once, those of a tail once per half.
fn check_halves_share(what: &str, split: &GlmSplitScratchLayout) {
    let [a, b] = &split.halves;
    for ((name, life, slot_a), (_, _, slot_b)) in buffers(a).into_iter().zip(buffers(b)) {
        match life {
            Life::Compute | Life::Streams => {
                assert_eq!(slot_a, slot_b, "{what}: {name} exists twice");
            }
            Life::Tail if slot_a.bytes > 0 => {
                assert_ne!(slot_a.offset, slot_b.offset, "{what}: {name}");
                assert_eq!(slot_a.bytes, slot_b.bytes, "{what}: {name}");
            }
            Life::Tail | Life::Unused => {}
        }
    }
}

/// Every stage the planner can ask a split of: every TP width the model divides, every combination
/// of layer kinds, with and without the vision tower, at every step size.
fn for_every_split_stage(
    mut check: impl FnMut(&str, &GlmStageLayers, usize, usize, usize, &GlmScratchBytes),
) -> usize {
    let text = glm_config().unwrap();
    let tower = glm_config_with_tower().unwrap();
    let mut stages = 0;
    for cfg in [&text, &tower] {
        for width in VALID_TP_WIDTHS {
            let Ok(tp) = GlmTpDims::new(cfg, width) else {
                continue;
            };
            let dims = GlmScratchDims::from_model_config(cfg, &tp);
            for flags in 0u8..64 {
                let held = |bit: u8| flags & (1 << bit) != 0;
                let layers = GlmStageLayers {
                    is_first: held(0),
                    has_kda: held(1),
                    has_mla: held(2),
                    has_dense: held(3),
                    has_moe: held(4),
                    is_last: held(5),
                };
                for step in STEPS {
                    let bytes = scratch_bytes(&dims, &layers, width, step);
                    if bytes.half.is_some() {
                        stages += 1;
                        let what = format!("width {width}, step {step}, {layers:?}");
                        check(&what, &layers, width, step, cfg.hidden_size, &bytes);
                    }
                }
            }
        }
    }
    stages
}

fn scratch_bytes(
    dims: &GlmScratchDims,
    layers: &GlmStageLayers,
    width: usize,
    step: usize,
) -> GlmScratchBytes {
    let owned = glm_indexer_owned(1, 1 << 20, 16);
    let scores = INDEXER_SCORES_BUDGET_BYTES as usize;
    let split_rows = glm_split_rows(true, width, step);
    GlmScratchBytes::of_stage(layers, step, split_rows, |layers, rows| {
        glm_stage_scratch_bytes(dims, layers, rows, scores, owned)
    })
}

/// The embedding, the vision tower and the head run outside the halves.
#[test]
fn a_half_holds_neither_the_embedding_nor_the_tower_nor_the_head() {
    let checked = for_every_split_stage(|what, _, _, _, _, bytes| {
        let half = bytes.half.unwrap();
        assert_eq!(half.embedded, 0, "{what}");
        assert_eq!(half.head_workspace, 0, "{what}");
        assert_eq!(half.vision, Default::default(), "{what}");
    });
    assert!(checked > 0);
}

#[test]
fn only_a_stage_of_several_cards_with_the_overlap_on_splits() {
    for width in VALID_TP_WIDTHS {
        assert_eq!(glm_split_rows(false, width, 1024), None);
        let rows = glm_split_rows(true, width, 1024);
        assert_eq!(rows, (width > 1).then_some(576), "width {width}");
    }
    let layers = GlmStageLayers {
        is_first: true,
        has_kda: true,
        has_mla: false,
        has_dense: true,
        has_moe: true,
        is_last: true,
    };
    let half = layers.of_half();
    assert!(!half.is_first && !half.is_last);
    assert_eq!(
        (half.has_kda, half.has_mla, half.has_dense, half.has_moe),
        (true, false, true, true)
    );
}

#[test]
fn no_two_buffers_that_live_at_once_share_a_byte_in_a_split_step() {
    let stages = for_every_split_stage(|what, _, _, _, _, bytes| {
        let split = bytes.split_layout().expect("a splitting stage");
        check_lives(what, &split);
        check_halves_share(what, &split);
    });
    // Three widths of two or more cards, 64 layer sets, 8 steps, with and without the tower.
    assert_eq!(stages, 2 * 3 * 64 * STEPS.len());
}

#[test]
fn each_half_holds_its_rows_and_the_streams_those_of_the_step() {
    for_every_split_stage(|what, layers, _, step, hidden, bytes| {
        let split = bytes.split_layout().expect("a splitting stage");
        let one_pass = bytes.one_pass.layout().slots;
        let rows = partner_capacity(step);
        for half in &split.halves {
            assert_eq!(half.streams, one_pass.streams, "{what}");
            assert_eq!(half.streams.bytes, step * GLM_HC_STREAMS * hidden * 4);
            assert_eq!(half.block_in.bytes, rows * hidden * 2, "{what}");
            assert_eq!(half.block_out.bytes, rows * hidden * 2, "{what}");
            assert_eq!(half.hc.post.bytes, rows * GLM_HC_STREAMS * 4, "{what}");
            assert_eq!(
                half.hc.comb.bytes,
                rows * GLM_HC_STREAMS * GLM_HC_STREAMS * 4
            );
            let dense_out = if layers.has_dense {
                rows * hidden * 2
            } else {
                0
            };
            assert_eq!(half.dense.out.bytes, dense_out, "{what}");
        }
    });
}

#[test]
fn the_allocation_is_the_larger_partition() {
    let (mut grows, mut fits) = (0, 0);
    for_every_split_stage(|what, _, _, _, _, bytes| {
        let one_pass = bytes.one_pass.total();
        let split = bytes
            .split_layout()
            .expect("a splitting stage")
            .layout
            .total();
        assert_eq!(bytes.total(), one_pass.max(split), "{what}");
        if split > one_pass {
            grows += 1;
        } else {
            fits += 1;
        }
        let whole = GlmScratchBytes {
            one_pass: bytes.one_pass,
            half: None,
        };
        assert_eq!(whole.total(), one_pass, "{what}");
        assert_eq!(whole.split_layout(), None);
    });
    // Both cases occur, so the larger of the two is a rule the test exercises.
    assert!(grows > 0 && fits > 0, "{grows} grow, {fits} fit");
}

/// The halves `plan_split` cuts (`split_head_rows` and the rest) fit the planned capacity.
#[test]
fn the_halves_of_every_step_fit_the_planned_rows() {
    for step in STEPS {
        let rows = glm_split_rows(true, 2, step).unwrap();
        for n in 1..=step {
            let head = split_head_rows(n);
            assert!(head <= rows && n - head <= rows, "{n} of {step}");
        }
    }
    // Equal halves of the chunks in use, and the longest second half a shorter step leaves.
    assert_eq!(
        (split_head_rows(1024), 1024 - split_head_rows(1024)),
        (512, 512)
    );
    assert_eq!(
        (split_head_rows(2048), 2048 - split_head_rows(2048)),
        (1024, 1024)
    );
    assert_eq!(1023 - split_head_rows(1023), 575);
}

const MIB: u64 = 1024 * 1024;
/// The prefill chunks in use.
const PREFILL_CHUNKS: [usize; 2] = [1024, 2048];
/// The TP widths that split: every width of two or more cards.
const SPLIT_WIDTHS: [usize; 3] = [2, 4, 8];

fn stage_config(width: usize) -> EngineConfig {
    EngineConfig {
        max_concurrency: 1,
        max_context: 262_144,
        mtp_steps: 0,
        stage_layout: StageLayout::uniform(width, 2).unwrap(),
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    }
}

fn budget(
    cfg: &ModelConfig,
    width: usize,
    share: StageShare,
    chunk: usize,
    overlap: bool,
) -> VramBudget {
    glm_budget::glm_stage_budget(
        &stage_config(width),
        cfg,
        &GlmWeightLayout::new(cfg, width).unwrap(),
        SpecBudget::new(SpecAccelPolicy::None, 0),
        1,
        chunk,
        overlap,
        0,
        share,
        49152 * MIB,
        49152 * MIB,
    )
}

/// The first stage (KDA with the dense MLP), a middle one (KDA and sparse MLA, routed), a single
/// MLA layer and the last stage (with the head).
const SHARES: [StageShare; 4] = [
    StageShare {
        first_layer: 0,
        num_layers: 3,
        is_first: true,
        is_last: false,
    },
    StageShare {
        first_layer: 3,
        num_layers: 8,
        is_first: false,
        is_last: false,
    },
    StageShare {
        first_layer: 3,
        num_layers: 1,
        is_first: false,
        is_last: false,
    },
    StageShare {
        first_layer: 11,
        num_layers: 34,
        is_first: false,
        is_last: true,
    },
];

#[test]
fn the_budget_of_a_stage_of_one_card_does_not_change_with_the_overlap() {
    let cfg = glm_config().unwrap();
    for share in SHARES {
        for chunk in PREFILL_CHUNKS {
            let plain = budget(&cfg, 1, share, chunk, false);
            let split = budget(&cfg, 1, share, chunk, true);
            assert_eq!(
                plain.activation_workspace_bytes,
                split.activation_workspace_bytes
            );
            assert_eq!(plain.num_kv_blocks, split.num_kv_blocks);
        }
    }
}

/// The budget of a splitting stage adds what the runner allocates beyond a stage that does not
/// split (the growth of the scratch), the stages of both communicators and the second session.
#[test]
fn the_budget_of_a_splitting_stage_adds_its_scratch_stages_and_session() {
    let mut cases = 0;
    for cfg in [glm_config().unwrap(), glm_config_with_tower().unwrap()] {
        for width in SPLIT_WIDTHS {
            for (share, chunk) in SHARES
                .into_iter()
                .flat_map(|share| PREFILL_CHUNKS.map(|chunk| (share, chunk)))
            {
                let tp = GlmTpDims::new(&cfg, width).unwrap();
                let layers = GlmStageLayers::from_model_config(
                    &cfg,
                    share.first_layer,
                    share.num_layers,
                    share.is_first,
                )
                .unwrap();
                let step = glm_step_tokens(chunk, 1, 0);
                let dims = GlmScratchDims::from_model_config(&cfg, &tp);
                let context = stage_config(width).max_context;
                let owned = glm_indexer_owned(1, context, 16);
                let scores = INDEXER_SCORES_BUDGET_BYTES as usize;
                let of = |layers: &GlmStageLayers, rows| -> GlmStageScratchBytes {
                    glm_stage_scratch_bytes(&dims, layers, rows, scores, owned)
                };
                let scratch = GlmScratchBytes {
                    one_pass: of(&layers, step),
                    half: Some(of(&layers.of_half(), partner_capacity(step))),
                };
                let added = scratch.total() - scratch.one_pass.total()
                    + split_stage_bytes(width, step, cfg.hidden_size)
                    + PARTNER_SESSION_BYTES
                    + PARTNER_BUILD_BYTES;
                let plain = budget(&cfg, width, share, chunk, false);
                let split = budget(&cfg, width, share, chunk, true);
                assert_eq!(
                    split.activation_workspace_bytes - plain.activation_workspace_bytes,
                    added as u64,
                    "width {width}, chunk {chunk}, {share:?}"
                );
                cases += 1;
            }
        }
    }
    assert_eq!(
        cases,
        2 * SPLIT_WIDTHS.len() * SHARES.len() * PREFILL_CHUNKS.len()
    );
}
