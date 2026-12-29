// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the order the phase buffers of a GLM-5.3 stage's scratch are placed in
// (`glm_scratch_layout.rs`), without a GPU.
//
// Three numbers per stage, all in bytes of the arena the phases share:
//   bound          the most bytes one phase keeps alive in one step; no packing is smaller
//   largest first  what first-fit packs when every buffer is placed in the order of its size
//   packed         what `packing_order` packs
// The rule is `bound <= packed <= largest first` for every stage; `--nocapture` prints the table.

use std::collections::BTreeMap;

use onecat_ops::ssm as ops_ssm;

use crate::GLM_KDA_CHUNK_MIN_WINDOW;
use crate::fixtures::glm_config;
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, IndexerOwned, KDA_CHUNK_BUFFER,
    KdaScratchBytes, glm_stage_scratch_bytes,
};
use crate::glm_scratch_layout::{
    ORDER_SEARCH_BUFFERS, PhaseRequest, live_bytes, packing_order, phase_requests,
};
use crate::glm_tp::GlmTpDims;
use crate::scratch_layout::{PersistentScratch, SCRATCH_ALIGN, ScratchPhase, ScratchSteps};
use crate::scratch_layout_tests::{MIB, SCORES_BYTES};

/// Step sizes of a stage: the prefill chunks a plan can take, from decode-only to twice the default.
const TOKENS: [usize; 7] = [8, 256, 512, 1024, 2048, 4096, 8192];
/// Step size -> window of the chunked KDA prefill in chunks -> stage shapes that run with it.
const EXPECTED_WINDOWS: [(usize, &[(i32, usize)]); 6] = [
    (256, &[(22, 16), (23, 16)]),
    (512, &[(20, 16), (22, 16)]),
    (1024, &[(17, 16), (20, 16)]),
    (2048, &[(11, 32)]),
    (4096, &[(7, 16), (12, 16)]),
    (8192, &[(15, 16), (24, 16)]),
];

/// The buffers of a fixed size, which the order search places; the hole buffers come after them.
fn requests_of(bytes: &GlmStageScratchBytes) -> Vec<PhaseRequest> {
    phase_requests(bytes, [Default::default(); 2]).sized
}

fn largest_first(requests: &[PhaseRequest]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..requests.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(requests[i].bytes));
    order
}

/// Bytes of the arena when first-fit places `requests` in `order`.
fn first_fit(requests: &[PhaseRequest], order: &[usize]) -> usize {
    let mut phased = PersistentScratch::new().into_phases();
    for request in order.iter().map(|&i| &requests[i]) {
        phased.place_during(request.phase, request.name, request.bytes, request.steps);
    }
    phased.finish().arena_bytes()
}

/// The lower bound of the arena: the fullest step of the fullest phase.
fn bound(requests: &[PhaseRequest]) -> usize {
    requests
        .iter()
        .map(|request| live_bytes(requests, request.phase))
        .max()
        .unwrap_or(0)
}

/// Every combination of what a stage can hold, at every step size: the layers, the tokens of a
/// step and the buffers.
fn stages() -> Vec<(GlmStageLayers, usize, GlmStageScratchBytes)> {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap());
    let mut stages = Vec::new();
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
        for tokens in TOKENS {
            let bytes = glm_stage_scratch_bytes(
                &dims,
                &layers,
                tokens,
                SCORES_BYTES,
                IndexerOwned {
                    seqs: 4,
                    blocks_per_seq: 65_537,
                },
            );
            stages.push((layers, tokens, bytes));
        }
    }
    stages
}

/// No stage gets a larger arena than largest first gave it, none a smaller one than its fullest
/// step needs, and the layout the runner cuts its buffers from is the packed one.
#[test]
fn no_stage_packs_worse_than_largest_first_or_below_its_fullest_step() {
    let (mut smaller, mut at_bound, mut total) = (0, 0, 0);
    for (layers, tokens, bytes) in stages() {
        let what = format!("{layers:?}, {tokens} tokens");
        let requests = requests_of(&bytes);
        let before = first_fit(&requests, &largest_first(&requests));
        let packed = first_fit(&requests, &packing_order(&requests));
        let fullest = bound(&requests);
        assert!(packed <= before, "{what}: {packed} > {before}");
        assert!(fullest <= packed, "{what}: {packed} < {fullest}");
        // A hole buffer larger than everything else grows the arena to its least size.
        let least_head = bytes.head_workspace.next_multiple_of(SCRATCH_ALIGN);
        assert_eq!(
            bytes.layout().layout.arena_bytes(),
            packed.max(least_head),
            "{what}"
        );
        total += 1;
        smaller += usize::from(packed < before);
        at_bound += usize::from(packed == fullest);
        if packed < before || packed > fullest {
            eprintln!(
                "{what}: largest first {:.2} MiB, packed {:.2} MiB, bound {:.2} MiB",
                before as f64 / MIB as f64,
                packed as f64 / MIB as f64,
                fullest as f64 / MIB as f64
            );
        }
    }
    eprintln!("{total} stages: {smaller} smaller than largest first, {at_bound} at the bound");
    // With today's buffers: the 16 stages that hold MLA layers and no dense MLP at 2048 tokens shrink
    // (320.00 MiB to 280.06, with KDA layers to 289.75), and 252 stages need exactly what their
    // fullest step keeps alive. A change of a buffer size, a lifetime table or the search moves the
    // counts and has to state them here.
    assert_eq!((total, smaller, at_bound), (64 * TOKENS.len(), 16, 252));
}

/// The workspace of the chunked KDA prefill (`kda.chunk`) is placed after every other buffer, into
/// the largest hole the scratch has while the delta rule runs. So it costs no stage shape a byte
/// and moves no other buffer, and the window a stage runs with is what its hole holds. A step of
/// T tokens has at most T / 64 full chunks, whatever its sequences; `EXPECTED_WINDOWS` names the
/// window of every step size, at least `GLM_KDA_CHUNK_MIN_WINDOW` chunks or all the step has.
#[test]
fn the_chunk_workspace_of_the_kda_block_takes_a_hole_and_costs_no_stage_a_byte() {
    let cfg = glm_config().unwrap();
    let heads = i32::try_from(
        GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap()).kda_heads,
    )
    .unwrap();
    let mut with_kda = 0;
    // Step size -> window in chunks -> stage shapes.
    let mut windows: BTreeMap<usize, BTreeMap<i32, usize>> = BTreeMap::new();
    for (layers, tokens, bytes) in stages() {
        let what = format!("{layers:?}, {tokens} tokens");
        let without = GlmStageScratchBytes {
            kda: KdaScratchBytes {
                chunk: 0,
                ..bytes.kda
            },
            ..bytes
        };
        let (with, reference) = (bytes.layout(), without.layout());
        assert_eq!(with.layout.total(), reference.layout.total(), "{what}");
        for placement in reference.layout.placements() {
            if placement.name == KDA_CHUNK_BUFFER {
                continue;
            }
            let same = with
                .layout
                .placements()
                .iter()
                .find(|other| other.name == placement.name);
            assert_eq!(same, Some(placement), "{what}: {}", placement.name);
        }
        let slot = with.slots.kda.chunk;
        if bytes.kda.chunk == 0 {
            assert_eq!(slot.bytes, 0, "{what}");
            continue;
        }
        with_kda += 1;
        // The hole holds no buffer that is alive during the delta rule.
        let chunk = with
            .layout
            .placements()
            .iter()
            .find(|placement| placement.name == KDA_CHUNK_BUFFER)
            .unwrap();
        for other in with.layout.placements() {
            if other.name != KDA_CHUNK_BUFFER && other.slot.bytes > 0 && chunk.conflicts_with(other)
            {
                assert!(
                    other.slot.end() <= slot.offset || slot.end() <= other.slot.offset,
                    "{what}: {} overlaps the chunk workspace",
                    other.name
                );
            }
        }
        assert!(slot.end() <= with.layout.total(), "{what}");
        // Chunks of the longest step the chunk kernel can take: the least size is never sized
        // beyond them.
        let tokens_i32 = i32::try_from(tokens).unwrap();
        let full = ops_ssm::kda_chunk_count(&[0, tokens_i32], 1)
            .unwrap()
            .chunks;
        assert!(full > 0, "{what}");
        let window = ops_ssm::kda_chunk_window_chunks(slot.bytes, heads);
        assert!(
            window >= GLM_KDA_CHUNK_MIN_WINDOW.min(full),
            "{what}: {window}"
        );
        *windows
            .entry(tokens)
            .or_default()
            .entry(window)
            .or_default() += 1;
    }
    // Half of the stage shapes hold KDA layers; a step size of 8 tokens is too short for the chunk
    // kernel and takes no workspace.
    assert_eq!(with_kda, 32 * (TOKENS.len() - 1));
    for (tokens, by_window) in &windows {
        eprintln!("{tokens} tokens: window in chunks -> stage shapes {by_window:?}");
    }
    let windows: Vec<(usize, Vec<(i32, usize)>)> = windows
        .into_iter()
        .map(|(tokens, by_window)| (tokens, by_window.into_iter().collect()))
        .collect();
    // With today's buffers. A change of a buffer size, a lifetime table or the search moves the
    // holes and has to state the windows here.
    assert_eq!(windows, EXPECTED_WINDOWS.map(|(t, w)| (t, w.to_vec())));
}

/// The buffers of a block whose delta rule takes a workspace of its own (sizes in MiB, steps as
/// in `glm_scratch_steps.rs`): largest first puts the two largest at the start of the arena and
/// leaves the rest no hole; the search finds the order that needs no more than the fullest step.
fn delta_rule_block() -> Vec<PhaseRequest> {
    let phase = ScratchPhase(0);
    let at = ScratchSteps::at;
    let span = ScratchSteps::span;
    [
        ("inputs", 192, span(0, 5)),
        ("convolved", 192, span(5, 6)),
        ("mix", 3, span(1, 6)),
        ("low_rank_a", 1, span(2, 4)),
        ("low_rank_b", 1, span(3, 7)),
        ("gate_raw", 64, span(4, 6)),
        ("gate", 64, span(7, 8)),
        ("state_out", 128, span(6, 8)),
        ("normed", 64, span(8, 9)),
        ("delta_workspace", 260, at(6)),
        (
            "gemm_workspace",
            256,
            at(0).or(at(1)).or(at(4)).or(at(7)).or(at(9)),
        ),
    ]
    .into_iter()
    .map(|(name, mib, steps)| PhaseRequest {
        phase,
        name,
        bytes: mib * MIB,
        steps,
    })
    .collect()
}

#[test]
fn the_search_reaches_the_fullest_step_where_largest_first_does_not() {
    let requests = delta_rule_block();
    // Step 6: delta_workspace, convolved, state_out, gate_raw, mix and low_rank_b.
    assert_eq!(bound(&requests), (260 + 192 + 128 + 64 + 3 + 1) * MIB);
    assert_eq!(
        first_fit(&requests, &largest_first(&requests)),
        (260 + 192 + 192 + 64) * MIB
    );
    assert_eq!(
        first_fit(&requests, &packing_order(&requests)),
        bound(&requests)
    );
}

/// The order is a function of the requests alone: the same on every call, and only the
/// `ORDER_SEARCH_BUFFERS` largest buffers of the searched phase leave their largest-first place.
#[test]
fn the_search_moves_only_the_largest_buffers_and_repeats_itself() {
    let requests = delta_rule_block();
    let order = packing_order(&requests);
    assert_eq!(order, packing_order(&requests));
    let reference = largest_first(&requests);
    assert_ne!(order, reference);
    assert_eq!(
        order[ORDER_SEARCH_BUFFERS..],
        reference[ORDER_SEARCH_BUFFERS..]
    );
    let mut head = order[..ORDER_SEARCH_BUFFERS].to_vec();
    head.sort_unstable();
    let mut reference_head = reference[..ORDER_SEARCH_BUFFERS].to_vec();
    reference_head.sort_unstable();
    assert_eq!(head, reference_head);
}

/// Five buffers (sizes in MiB) that reach their fullest step only when the largest one is not
/// placed first: the search has to move the largest buffer too, and leaves the fifth where it is.
#[test]
fn the_search_moves_the_largest_buffer_where_only_that_helps() {
    let at = ScratchSteps::at;
    let requests: Vec<PhaseRequest> = [
        ("a", 3, at(2).or(at(3))),
        ("b", 8, at(3)),
        ("c", 7, at(0).or(at(1))),
        ("d", 6, at(0).or(at(2))),
        ("e", 4, at(1).or(at(3))),
    ]
    .into_iter()
    .map(|(name, mib, steps)| PhaseRequest {
        phase: ScratchPhase(0),
        name,
        bytes: mib * MIB,
        steps,
    })
    .collect();
    // Step 3 keeps a, b and e alive.
    assert_eq!(bound(&requests), (3 + 8 + 4) * MIB);
    let reference = largest_first(&requests);
    assert_eq!(first_fit(&requests, &reference), 16 * MIB);
    let order = packing_order(&requests);
    assert_eq!(first_fit(&requests, &order), bound(&requests));
    assert_ne!(order[0], reference[0]);
    assert_eq!(
        order[ORDER_SEARCH_BUFFERS..],
        reference[ORDER_SEARCH_BUFFERS..]
    );
}

/// Only the phase that sets the size of the arena is searched: a smaller phase keeps its
/// largest-first order even where a better one exists, because the arena would not shrink.
#[test]
fn a_phase_below_the_largest_one_keeps_its_order() {
    let mut requests = delta_rule_block();
    requests.push(PhaseRequest {
        phase: ScratchPhase(1),
        name: "other_phase",
        bytes: 800 * MIB,
        steps: ScratchSteps::ALL,
    });
    assert_eq!(packing_order(&requests), largest_first(&requests));
    assert_eq!(first_fit(&requests, &packing_order(&requests)), 800 * MIB);
}

/// A workspace query that saturated reaches the stage total as such: the packer adds up the live
/// buffers of each phase on the way.
#[test]
fn a_saturated_workspace_saturates_the_stage_total() {
    let (_, _, mut bytes) = stages().pop().expect("the stage that holds everything");
    bytes.moe.workspace = usize::MAX;
    assert_eq!(bytes.layout().layout.total(), usize::MAX);
}
