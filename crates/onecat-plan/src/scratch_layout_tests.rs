// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Tests of the scratch layout (`scratch_layout.rs`) and of the GLM-5.3 stage
// scratch placed with it (`glm_scratch.rs`), without a GPU.

use crate::fixtures::glm_config;
use crate::glm_scratch::{GlmScratchDims, GlmStageLayers, IndexerOwned, glm_stage_scratch_bytes};
use crate::glm_tp::GlmTpDims;
use crate::scratch_layout::{
    PersistentScratch, SCRATCH_ALIGN, ScratchLayout, ScratchLife, ScratchPhase, scratch_aligned,
};

pub(crate) const MIB: usize = 1024 * 1024;
pub(crate) const TOKENS: [usize; 3] = [512, 1024, 4096];

pub(crate) fn stage_kinds() -> Vec<(&'static str, GlmStageLayers)> {
    let kinds = |is_first, has_kda, has_mla, has_dense, has_moe| GlmStageLayers {
        is_first,
        has_kda,
        has_mla,
        has_dense,
        has_moe,
        is_last: false,
    };
    let last = GlmStageLayers {
        is_last: true,
        ..kinds(false, true, true, false, true)
    };
    vec![
        ("first, KDA + dense", kinds(true, true, false, true, false)),
        ("KDA + MoE", kinds(false, true, false, false, true)),
        ("MLA + MoE", kinds(false, false, true, false, true)),
        ("KDA + MLA + MoE", kinds(false, true, true, false, true)),
        ("all kinds, first", kinds(true, true, true, true, true)),
        ("last, KDA + MLA + MoE", last),
    ]
}

pub(crate) fn overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Two buffers may share memory only when they are in different phases or in one phase and never
/// alive in the same step.
pub(crate) fn assert_sound(layout: &ScratchLayout, what: &str) {
    let placements = layout.placements();
    for (i, a) in placements.iter().enumerate() {
        assert_eq!(
            a.slot.offset % SCRATCH_ALIGN,
            0,
            "{what}: {} aligned",
            a.name
        );
        assert!(a.slot.end() <= layout.total(), "{what}: {} inside", a.name);
        for b in &placements[i + 1..] {
            let shared = a.slot.bytes > 0
                && b.slot.bytes > 0
                && overlap((a.slot.offset, a.slot.end()), (b.slot.offset, b.slot.end()));
            assert!(
                !shared || !a.conflicts_with(b),
                "{what}: {} overlaps {} and both are alive in one step",
                a.name,
                b.name
            );
        }
    }
}

/// Every buffer of every stage kind at every step size is placed soundly, and the size is the
/// persistent buffers plus the arena the phase groups reach into.
#[test]
fn glm_stage_scratch_shares_memory_only_between_buffers_never_alive_together() {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap());
    for (name, layers) in stage_kinds() {
        for tokens in TOKENS {
            let what = format!("{name}, {tokens} tokens");
            let bytes = glm_stage_scratch_bytes(
                &dims,
                &layers,
                tokens,
                64 * MIB,
                IndexerOwned {
                    seqs: 4,
                    blocks_per_seq: 1025,
                },
            );
            let layout = bytes.layout().layout;
            assert_sound(&layout, &what);

            let persistent: usize = layout
                .placements()
                .iter()
                .filter(|p| p.life == ScratchLife::Persistent)
                .map(|p| scratch_aligned(p.slot.bytes))
                .sum();
            let arena_end = layout
                .placements()
                .iter()
                .filter(|p| p.life != ScratchLife::Persistent)
                .map(|p| p.slot.offset + scratch_aligned(p.slot.bytes))
                .max()
                .unwrap_or(layout.persistent_bytes());
            assert_eq!(layout.persistent_bytes(), persistent, "{what}");
            assert_eq!(layout.total(), arena_end, "{what}");
            assert_eq!(bytes.total(), layout.total(), "{what}");
        }
    }
}

/// The old total was the sum of every buffer; the layout is smaller as soon as a stage holds two
/// kinds of attention or FFN, which is what gives the KV cache its memory back.
#[test]
fn glm_stage_scratch_is_smaller_than_the_sum_of_its_buffers() {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap());
    for (name, layers) in stage_kinds() {
        let two_phases = [
            layers.has_kda,
            layers.has_mla,
            layers.has_dense,
            layers.has_moe,
        ]
        .into_iter()
        .filter(|held| *held)
        .count()
            >= 2;
        for tokens in TOKENS {
            let bytes = glm_stage_scratch_bytes(
                &dims,
                &layers,
                tokens,
                64 * MIB,
                IndexerOwned {
                    seqs: 4,
                    blocks_per_seq: 1025,
                },
            );
            let layout = bytes.layout().layout;
            let old_sum: usize = layout
                .placements()
                .iter()
                .map(|p| scratch_aligned(p.slot.bytes))
                .sum();
            eprintln!(
                "{name}, {tokens} tokens: sum of buffers {} MiB, layout {} MiB",
                old_sum / MIB,
                layout.total() / MIB
            );
            if two_phases {
                assert!(layout.total() < old_sum, "{name}, {tokens} tokens");
            } else {
                assert_eq!(layout.total(), old_sum, "{name}, {tokens} tokens");
            }
        }
    }
}

/// The GEMM workspace of the KDA block belongs to the KDA phase: it overlaps buffers of the MLA and
/// the MoE phase (it is a largest buffer, so it sits at the start of the arena that every phase
/// shares) and no persistent buffer.
#[test]
fn kda_workspace_shares_memory_with_the_other_phases() {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap());
    let layers = stage_kinds().remove(3).1;
    let layout = glm_stage_scratch_bytes(
        &dims,
        &layers,
        1024,
        64 * MIB,
        IndexerOwned {
            seqs: 4,
            blocks_per_seq: 1025,
        },
    )
    .layout();
    let chunk = layout.slots.kda.workspace;
    assert!(chunk.bytes > 0);
    let sharing = |prefix: &str| {
        layout.layout.placements().iter().any(|p| {
            p.name.starts_with(prefix)
                && p.slot.bytes > 0
                && overlap((chunk.offset, chunk.end()), (p.slot.offset, p.slot.end()))
        })
    };
    assert!(sharing("mla."));
    assert!(sharing("moe."));
    for persistent in layout
        .layout
        .placements()
        .iter()
        .filter(|p| p.life == ScratchLife::Persistent)
    {
        assert!(!overlap(
            (chunk.offset, chunk.end()),
            (persistent.slot.offset, persistent.slot.end())
        ));
    }
}

#[test]
fn layout_of_persistent_and_phase_buffers_has_the_documented_size() {
    let mut persistent = PersistentScratch::new();
    let keep = persistent.place("keep", 10);
    let mut phased = persistent.into_phases();
    let a1 = phased.place(ScratchPhase(0), "a1", 1000);
    let a2 = phased.place(ScratchPhase(0), "a2", 1);
    let b1 = phased.place(ScratchPhase(1), "b1", 1500);
    let layout = phased.finish();
    assert_eq!(keep.offset, 0);
    assert_eq!(layout.persistent_bytes(), SCRATCH_ALIGN);
    // Both groups start at the arena start; a group's buffers follow one another.
    assert_eq!(a1.offset, SCRATCH_ALIGN);
    assert_eq!(b1.offset, SCRATCH_ALIGN);
    assert_eq!(a2.offset, SCRATCH_ALIGN + 1024);
    // Group a: 1024 + 256 = 1280; group b: 1536.
    assert_eq!(layout.arena_bytes(), 1536);
    assert_eq!(layout.total(), SCRATCH_ALIGN + 1536);
}
