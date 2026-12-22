// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Tests of the order the phase buffers of a GLM-5.3 stage's scratch are placed in
// (`glm_scratch_layout.rs`), without a GPU.
//
// Three numbers per stage, all in bytes of the arena the phases share:
//   bound          the most bytes one phase keeps alive in one step; no packing is smaller
//   largest first  what first-fit packs when every buffer is placed in the order of its size
//   packed         what `packing_order` packs
// The rule is `bound <= packed <= largest first` for every stage; `--nocapture` prints the table.

use crate::fixtures::glm_config;
use crate::glm_budget::INDEXER_SCORES_BUDGET_BYTES;
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, IndexerOwned, glm_stage_scratch_bytes,
};
use crate::glm_scratch_layout::{
    ORDER_SEARCH_BUFFERS, PhaseRequest, live_bytes, packing_order, place_phases,
};
use crate::scratch_layout::{PersistentScratch, ScratchPhase, ScratchSlot, ScratchSteps};

const MIB: usize = 1024 * 1024;
/// Step sizes of a stage: the prefill chunks a plan can take, from decode-only to twice the default.
const TOKENS: [usize; 7] = [8, 256, 512, 1024, 2048, 4096, 8192];

fn requests_of(bytes: &GlmStageScratchBytes) -> Vec<PhaseRequest> {
    let mut requests = Vec::new();
    place_phases(bytes, &mut |phase, name, bytes, steps| {
        requests.push(PhaseRequest {
            phase,
            name,
            bytes,
            steps,
        });
        ScratchSlot::default()
    });
    requests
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

/// Every combination of what a stage can hold, at every step size.
fn stages() -> Vec<(String, GlmStageScratchBytes)> {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg);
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
                INDEXER_SCORES_BUDGET_BYTES as usize,
                IndexerOwned {
                    seqs: 4,
                    blocks_per_seq: 65_537,
                },
            );
            stages.push((format!("{layers:?}, {tokens} tokens"), bytes));
        }
    }
    stages
}

/// No stage gets a larger arena than largest first gave it, none a smaller one than its fullest
/// step needs, and the layout the runner cuts its buffers from is the packed one.
#[test]
fn no_stage_packs_worse_than_largest_first_or_below_its_fullest_step() {
    let (mut smaller, mut at_bound, mut total) = (0, 0, 0);
    for (what, bytes) in stages() {
        let requests = requests_of(&bytes);
        let before = first_fit(&requests, &largest_first(&requests));
        let packed = first_fit(&requests, &packing_order(&requests));
        let fullest = bound(&requests);
        assert!(packed <= before, "{what}: {packed} > {before}");
        assert!(fullest <= packed, "{what}: {packed} < {fullest}");
        assert_eq!(bytes.layout().layout.arena_bytes(), packed, "{what}");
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
    // With today's buffers: the 32 stages that hold MLA layers at 4096 tokens shrink (640.00 to
    // 560.05 MiB), and 232 stages need exactly what their fullest step keeps alive. A change of a
    // buffer size, a lifetime table or the search moves the counts and has to state them here.
    assert_eq!((total, smaller, at_bound), (64 * TOKENS.len(), 32, 232));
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
