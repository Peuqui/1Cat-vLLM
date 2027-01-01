// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Placement of the phase buffers of a GLM-5.3 stage's scratch: which buffer lives
// in which phase (`place_phases`), in which order first-fit packs them tightest (`packing_order`) and
// where that puts them (`place_packed`).

use std::collections::HashMap;

use crate::drafter_scratch::{DRAFT_WORKSPACE_BUFFER, DrafterScratchSlots, GLM_PHASE_DRAFT};
use crate::glm_scratch::{
    GLM_PHASE_DENSE, GLM_PHASE_EMBED, GLM_PHASE_HEAD, GLM_PHASE_KDA, GLM_PHASE_MLA, GLM_PHASE_MOE,
    GlmStageScratchBytes, KDA_CHUNK_BUFFER, KdaScratchSlots, MlaScratchSlots, MlpScratchSlots,
    MoeScratchSlots,
};
use crate::glm_scratch_steps::DENSE;
use crate::scratch_layout::{
    PersistentScratch, PhasedScratch, ScratchPhase, ScratchSlot, ScratchSteps, scratch_aligned,
};
use crate::vision_workspace::{GLM_PHASE_VISION, VisionBufferSlots};

/// A buffer of a phase, as a `place` method asks for it.
pub(crate) struct PhaseRequest {
    pub(crate) phase: ScratchPhase,
    pub(crate) name: &'static str,
    pub(crate) bytes: usize,
    pub(crate) steps: ScratchSteps,
}

/// Where the buffers of the phases sit (the persistent ones are placed first,
/// see `GlmStageScratchBytes::layout`).
pub(crate) struct PhaseSlots {
    pub(crate) kda: KdaScratchSlots,
    pub(crate) mla: MlaScratchSlots,
    pub(crate) dense: MlpScratchSlots,
    pub(crate) dense_workspace: ScratchSlot,
    pub(crate) moe: MoeScratchSlots,
    pub(crate) head_workspace: ScratchSlot,
    pub(crate) drafter: DrafterScratchSlots,
    pub(crate) embedded: ScratchSlot,
    pub(crate) vision: VisionBufferSlots,
}

/// Places the buffers of the phases (the vision tower's encode buffers get the two persistent slots
/// `GlmStageScratchBytes::layout` placed for them): the one list of which buffer lives in which
/// phase, run once to record the requests and once to hand each block its slot.
pub(crate) fn place_phases(
    bytes: &GlmStageScratchBytes,
    vision_persistent: [ScratchSlot; 2],
    place: &mut dyn FnMut(ScratchPhase, &'static str, usize, ScratchSteps) -> ScratchSlot,
) -> PhaseSlots {
    let kda = bytes
        .kda
        .place(&mut |name, size, steps| place(GLM_PHASE_KDA, name, size, steps));
    let mla = bytes
        .mla
        .place(&mut |name, size, steps| place(GLM_PHASE_MLA, name, size, steps));
    let dense = bytes.dense.place(
        ["dense.gate_up", "dense.mid", "dense.out"],
        &DENSE,
        &mut |name, size, steps| place(GLM_PHASE_DENSE, name, size, steps),
    );
    let dense_workspace = place(
        GLM_PHASE_DENSE,
        "dense.workspace",
        bytes.dense_workspace,
        DENSE.workspace,
    );
    let moe = bytes
        .moe
        .place(&mut |name, size, steps| place(GLM_PHASE_MOE, name, size, steps));
    let head_workspace = place(
        GLM_PHASE_HEAD,
        "head.workspace",
        bytes.head_workspace,
        ScratchSteps::ALL,
    );
    let drafter = bytes
        .drafter
        .place(&mut |name, size, steps| place(GLM_PHASE_DRAFT, name, size, steps));
    let embedded = place(
        GLM_PHASE_EMBED,
        "embedded",
        bytes.embedded,
        ScratchSteps::ALL,
    );
    let vision = bytes.vision.place_transient(
        &mut |name, size, steps| place(GLM_PHASE_VISION, name, size, steps),
        vision_persistent,
    );
    PhaseSlots {
        kda,
        mla,
        dense,
        dense_workspace,
        moe,
        head_workspace,
        drafter,
        embedded,
        vision,
    }
}

/// The buffers that take the largest hole of the arena instead of a place of their own size
/// (`PhasedScratch::place_in_hole`), by name: a kernel workspace whose size only trades memory for
/// launches. `bytes` of such a request is the least it needs.
pub(crate) const HOLE_BUFFERS: [&str; 3] =
    [KDA_CHUNK_BUFFER, "head.workspace", DRAFT_WORKSPACE_BUFFER];

/// The phase buffers of a stage as requests: those of a fixed size, which `packing_order` orders,
/// and the hole buffers, which are placed after them and so move none of them.
pub(crate) struct PhaseRequests {
    pub(crate) sized: Vec<PhaseRequest>,
    /// The vision tower's buffers, outside the order search (see `place_packed`).
    pub(crate) declared: Vec<PhaseRequest>,
    pub(crate) holes: Vec<PhaseRequest>,
}

pub(crate) fn phase_requests(
    bytes: &GlmStageScratchBytes,
    vision_persistent: [ScratchSlot; 2],
) -> PhaseRequests {
    let mut requests = PhaseRequests {
        sized: Vec::new(),
        declared: Vec::new(),
        holes: Vec::new(),
    };
    place_phases(
        bytes,
        vision_persistent,
        &mut |phase, name, bytes, steps| {
            let request = PhaseRequest {
                phase,
                name,
                bytes,
                steps,
            };
            if HOLE_BUFFERS.contains(&name) {
                requests.holes.push(request);
            } else if phase == GLM_PHASE_VISION {
                requests.declared.push(request);
            } else {
                requests.sized.push(request);
            }
            ScratchSlot::default()
        },
    );
    requests
}

/// How many of a phase's largest buffers the order search permutes (`packing_order`): 4 are 24
/// trial packings at most, of a few dozen buffers each. The planner sizes a stage many thousand
/// times per plan, so the search has to stay this small; 5 and 6 buffers pack no stage of
/// `glm_scratch_layout_tests.rs` tighter than 4 do.
pub(crate) const ORDER_SEARCH_BUFFERS: usize = 4;

/// The most bytes of `phase` alive in one step: no packing of the phase is smaller.
pub(crate) fn live_bytes(requests: &[PhaseRequest], phase: ScratchPhase) -> usize {
    (0..ScratchSteps::MAX_STEPS)
        .map(|step| {
            requests
                .iter()
                .filter(|r| r.phase == phase && r.steps.overlaps(ScratchSteps::at(step)))
                .map(|r| scratch_aligned(r.bytes))
                .fold(0, usize::saturating_add)
        })
        .max()
        .unwrap_or(0)
}

/// Bytes first-fit packs the buffers of `phase` into when they are placed in the order `order`
/// (indices into `requests`). Phases never conflict, so a phase packs the same alone as in the stage.
fn packed_bytes(requests: &[PhaseRequest], order: &[usize], phase: ScratchPhase) -> usize {
    let mut trial = PersistentScratch::new().into_phases();
    for request in order.iter().map(|&i| &requests[i]) {
        if request.phase == phase {
            trial.place_during(request.phase, request.name, request.bytes, request.steps);
        }
    }
    trial.finish().arena_bytes()
}

/// The next permutation of `items` in lexicographic order; false after the last one.
fn next_permutation(items: &mut [usize]) -> bool {
    let Some(pivot) = (1..items.len()).rev().find(|&i| items[i - 1] < items[i]) else {
        return false;
    };
    let successor = (pivot..items.len())
        .rev()
        .find(|&i| items[i] > items[pivot - 1])
        .unwrap_or(pivot);
    items.swap(pivot - 1, successor);
    items[pivot..].reverse();
    true
}

/// The order `phase` packs tightest in, searched over the permutations of its
/// `ORDER_SEARCH_BUFFERS` largest buffers (the others keep following largest first). `order` is the
/// order of all requests; only the positions of the phase's buffers are rewritten. The search
/// starts at the given order, takes a permutation only when it is strictly smaller and stops at the
/// lower bound `live_bytes`, so it never returns a worse packing and is the same on every run.
fn search_phase_order(
    requests: &[PhaseRequest],
    order: &mut [usize],
    phase: ScratchPhase,
) -> usize {
    let positions: Vec<usize> = (0..order.len())
        .filter(|&at| requests[order[at]].phase == phase)
        .take(ORDER_SEARCH_BUFFERS)
        .collect();
    let head: Vec<usize> = positions.iter().map(|&at| order[at]).collect();
    let bound = live_bytes(requests, phase);
    let mut best = (packed_bytes(requests, order, phase), head.clone());
    let mut permutation: Vec<usize> = (0..head.len()).collect();
    while best.0 > bound && next_permutation(&mut permutation) {
        for (&at, &pick) in positions.iter().zip(&permutation) {
            order[at] = head[pick];
        }
        let bytes = packed_bytes(requests, order, phase);
        if bytes < best.0 {
            best = (bytes, positions.iter().map(|&at| order[at]).collect());
        }
    }
    for (&at, &request) in positions.iter().zip(&best.1) {
        order[at] = request;
    }
    best.0
}

/// The order the requests are placed in: largest first, which first-fit packs tight in most phases,
/// and for the phase that sets the size of the arena the best order `search_phase_order` finds
/// (first-fit is not optimal: with the buffers of the MLA block at 2048 tokens, largest first puts
/// the GEMM workspace at the start of the arena, which leaves the per-head output no hole, and
/// packs 320 MiB where placing that output first packs 280 MiB). The search runs only while the
/// largest phase is above its lower bound, each phase at most once: a smaller phase cannot shrink
/// the arena.
pub(crate) fn packing_order(requests: &[PhaseRequest]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..requests.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(requests[i].bytes));
    let mut phases: Vec<ScratchPhase> = Vec::new();
    for request in requests {
        if !phases.contains(&request.phase) {
            phases.push(request.phase);
        }
    }
    let mut sizes: Vec<usize> = phases
        .iter()
        .map(|&phase| packed_bytes(requests, &order, phase))
        .collect();
    let mut searched = vec![false; phases.len()];
    while let Some(largest) = (0..phases.len()).max_by_key(|&p| (sizes[p], std::cmp::Reverse(p))) {
        if searched[largest] || sizes[largest] == live_bytes(requests, phases[largest]) {
            break;
        }
        sizes[largest] = search_phase_order(requests, &mut order, phases[largest]);
        searched[largest] = true;
    }
    order
}

/// Places the sized `requests` in `packing_order` (the order the blocks declare their buffers in
/// packed the KDA phase of the first stage into 836 MiB where its steps keep 553 MiB alive at
/// once), then every hole buffer into the largest hole that leaves. Returns the slot of each buffer
/// by name.
///
/// The vision tower's buffers keep the order the tower declares them in, after the layers': it
/// orders them by its launches (`VisionBufferBytes::place_transient`), which packs its phase into
/// the largest launch where largest first leaves a hole. The phases share no step, so the order
/// between them changes no offset.
pub(crate) fn place_packed(
    phased: &mut PhasedScratch,
    requests: PhaseRequests,
    share: bool,
) -> HashMap<&'static str, ScratchSlot> {
    let PhaseRequests {
        sized,
        declared,
        holes,
    } = requests;
    let order = packing_order(&sized);
    let mut slots = HashMap::with_capacity(sized.len() + declared.len() + holes.len());
    let placed = order.into_iter().map(|i| (&sized[i], false));
    let placed = placed.chain(declared.iter().map(|request| (request, false)));
    for (request, hole) in placed.chain(holes.iter().map(|request| (request, true))) {
        let slot = if !share {
            // One phase for all and alive in every step of it: nothing meets another buffer.
            phased.place_during(
                GLM_PHASE_KDA,
                request.name,
                request.bytes,
                ScratchSteps::ALL,
            )
        } else if hole {
            phased.place_in_hole(request.phase, request.name, request.bytes, request.steps)
        } else {
            phased.place_during(request.phase, request.name, request.bytes, request.steps)
        };
        let previous = slots.insert(request.name, slot);
        assert!(
            previous.is_none(),
            "scratch buffer '{}' declared twice",
            request.name
        );
    }
    slots
}
