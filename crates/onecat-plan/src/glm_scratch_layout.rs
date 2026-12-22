// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Placement of the phase buffers of a GLM-5.3 stage's scratch: which buffer lives
// in which phase (`place_phases`) and where first-fit puts them (`place_largest_first`).

use std::collections::HashMap;

use crate::glm_scratch::{
    GLM_PHASE_DENSE, GLM_PHASE_EMBED, GLM_PHASE_HEAD, GLM_PHASE_KDA, GLM_PHASE_MLA, GLM_PHASE_MOE,
    GlmStageScratchBytes, KdaScratchSlots, MlaScratchSlots, MlpScratchSlots, MoeScratchSlots,
};
use crate::glm_scratch_steps::DENSE;
use crate::scratch_layout::{PhasedScratch, ScratchPhase, ScratchSlot, ScratchSteps};
use crate::vision_workspace::{GLM_PHASE_VISION, VisionBufferSlots};

/// A buffer of a phase, as a `place` method asks for it.
pub(crate) struct PhaseRequest {
    pub(crate) phase: ScratchPhase,
    pub(crate) name: &'static str,
    pub(crate) bytes: usize,
    pub(crate) steps: ScratchSteps,
}

/// Where the buffers of the phases sit (the persistent ones are placed first, see `layout_of`).
pub(crate) struct PhaseSlots {
    pub(crate) kda: KdaScratchSlots,
    pub(crate) mla: MlaScratchSlots,
    pub(crate) dense: MlpScratchSlots,
    pub(crate) dense_workspace: ScratchSlot,
    pub(crate) moe: MoeScratchSlots,
    pub(crate) head_workspace: ScratchSlot,
    pub(crate) embedded: ScratchSlot,
    pub(crate) vision: VisionBufferSlots,
}

/// Places the buffers of the phases (the vision tower's encode buffers get the two persistent slots
/// `layout_of` placed for them): the one list of which buffer lives in which phase, run once to
/// record the requests and once to hand each block its slot.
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
        embedded,
        vision,
    }
}

/// Places `requests` largest first, the order first-fit packs tightest in (the order the blocks
/// declare their buffers in packed the KDA phase of the first stage into 836 MiB where its steps keep
/// 553 MiB alive at once). Without `share` every buffer gets memory of its own
/// (`GlmStageScratchBytes::layout_disjoint`). Returns the slot of each buffer by name.
///
/// The vision tower's buffers keep the order the tower declares them in, after the layers': it
/// orders them by its launches (`VisionBufferBytes::place_transient`), which packs its phase into
/// the largest launch where largest first leaves a hole. The phases share no step, so the order
/// between them changes no offset.
pub(crate) fn place_largest_first(
    phased: &mut PhasedScratch,
    mut requests: Vec<PhaseRequest>,
    share: bool,
) -> HashMap<&'static str, ScratchSlot> {
    requests.sort_by_key(|request| {
        let declared_order = request.phase == GLM_PHASE_VISION;
        let bytes = if declared_order { 0 } else { request.bytes };
        (declared_order, std::cmp::Reverse(bytes))
    });
    let mut slots = HashMap::with_capacity(requests.len());
    for request in requests {
        let slot = if share {
            phased.place_during(request.phase, request.name, request.bytes, request.steps)
        } else {
            phased.place(GLM_PHASE_KDA, request.name, request.bytes)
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
