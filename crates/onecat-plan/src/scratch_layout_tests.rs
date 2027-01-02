// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the scratch layout (`scratch_layout.rs`) and of the GLM-5.3 stage
// scratch placed with it (`glm_scratch.rs`), without a GPU.

use onecat_ops::ssm as ops_ssm;

use crate::GLM_KDA_CHUNK_MIN_WINDOW;
use crate::fixtures::glm_config;
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, IndexerOwned, glm_stage_scratch_bytes, kda_scratch_bytes,
};
use crate::glm_tp::GlmTpDims;
use crate::scratch_layout::{
    PersistentScratch, SCRATCH_ALIGN, ScratchLayout, ScratchLife, ScratchPhase, ScratchSteps,
    scratch_aligned,
};

pub(crate) const MIB: usize = 1024 * 1024;
/// A pool-score buffer of the indexer as large as a stage budget would reserve.
pub(crate) const SCORES_BYTES: usize = 64 * MIB;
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

/// The layout is smaller than the sum of every buffer as soon as a stage holds two kinds of
/// attention or FFN, which is what gives the KV cache its memory back.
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

/// The workspace of the chunked KDA prefill is sized by the kernel's own formula. A stage runs with
/// the window its slot holds (the least size, or the hole it got), and that slot holds every step
/// the chunk kernel takes with that window: the kernel sizes its workspace by the tokens of the
/// step alone, whatever the sequences. The least size is that of the minimum window, so it stops
/// growing where a step is longer than that window.
#[test]
fn kda_chunk_workspace_holds_every_chunked_step() {
    const HEADS: usize = 64;
    let heads = HEADS as i32;
    // A measured number, not a free choice: below it the chunked prefill of a step of many
    // sequences was slower than the recurrent kernel (`GLM_KDA_CHUNK_MIN_WINDOW`).
    assert_eq!(GLM_KDA_CHUNK_MIN_WINDOW, 7);
    // The shortest sequence the chunk kernel takes, by the library's own count.
    let chunks_of = |tokens: usize| {
        ops_ssm::kda_chunk_count(&[0, tokens as i32], 1)
            .unwrap()
            .chunks
    };
    let shortest = (1..=1024).find(|&tokens| chunks_of(tokens) > 0).unwrap();
    assert_eq!(shortest % ops_ssm::KDA_CHUNK_TOKENS as usize, 0);
    for max_tokens in [shortest, shortest + 72, 1024, 4096] {
        let least = kda_scratch_bytes(max_tokens, HEADS, 128, 4096).chunk;
        assert!(least > 0, "{max_tokens}");
        // Full chunks of the longest sequence of a step.
        let full = chunks_of(max_tokens);
        for slot in [least, least + least / 2, 3 * least] {
            let window = ops_ssm::kda_chunk_window_chunks(slot, heads);
            assert!(
                window >= GLM_KDA_CHUNK_MIN_WINDOW.min(full),
                "{max_tokens}: a slot of {slot} bytes holds a window of {window} chunks"
            );
            for tokens in [shortest, max_tokens / 2, max_tokens - 1, max_tokens] {
                let tokens = tokens as i32;
                let needed = ops_ssm::kda_chunk_workspace_bytes(tokens, heads, window);
                assert!(
                    needed <= slot,
                    "{tokens} tokens in windows of {window} chunks need {needed} of {slot} bytes"
                );
                // Below the shortest sequence the kernel takes it has nothing to do and needs no
                // workspace.
                assert_eq!(needed > 0, tokens as usize >= shortest, "{tokens}");
            }
        }
    }
    for too_short in [0, 8, 64, shortest - 1] {
        assert_eq!(kda_scratch_bytes(too_short, HEADS, 128, 4096).chunk, 0);
    }
    let min_window_tokens = (GLM_KDA_CHUNK_MIN_WINDOW * ops_ssm::KDA_CHUNK_TOKENS) as usize;
    assert_eq!(
        kda_scratch_bytes(8192, HEADS, 128, 4096).chunk,
        kda_scratch_bytes(min_window_tokens, HEADS, 128, 4096).chunk
    );
    assert!(
        kda_scratch_bytes(min_window_tokens - 1, HEADS, 128, 4096).chunk
            < kda_scratch_bytes(min_window_tokens, HEADS, 128, 4096).chunk
    );
    assert_eq!(
        kda_scratch_bytes(8192, HEADS, 128, 4096).chunk,
        ops_ssm::kda_chunk_workspace_bytes(8192, heads, GLM_KDA_CHUNK_MIN_WINDOW)
    );
}

/// A hole buffer takes the largest hole its steps leave, whole, and grows the arena only where no
/// hole holds its least size.
#[test]
fn a_hole_buffer_takes_the_largest_hole_and_grows_the_arena_only_without_one() {
    let phase = ScratchPhase(0);
    let at = ScratchSteps::at;
    let build = || {
        let mut persistent = PersistentScratch::new();
        persistent.place("keep", 3 * SCRATCH_ALIGN);
        let mut phased = persistent.into_phases();
        // Step 1 keeps [4, 6) and [10, 12) of the 16 units of the arena, step 0 all of it.
        phased.place_during(phase, "whole", 16 * SCRATCH_ALIGN, at(0));
        phased.place_during(phase, "head", 4 * SCRATCH_ALIGN, at(2));
        phased.place_during(phase, "low", 2 * SCRATCH_ALIGN, at(1).or(at(2)));
        phased.place_during(phase, "gap", 4 * SCRATCH_ALIGN, at(2));
        phased.place_during(phase, "high", 2 * SCRATCH_ALIGN, at(1).or(at(2)));
        phased
    };
    let start = 3 * SCRATCH_ALIGN;
    // Holes of step 1: [0, 4), [6, 10) and [12, 16). The first of the largest is taken, whole.
    let mut phased = build();
    let hole = phased.place_in_hole(phase, "hole", SCRATCH_ALIGN + 1, at(1));
    assert_eq!((hole.offset, hole.bytes), (start, 4 * SCRATCH_ALIGN));
    // A second one works around the first and takes the next.
    let second = phased.place_in_hole(phase, "second", 1, at(1));
    assert_eq!(
        (second.offset, second.bytes),
        (start + 6 * SCRATCH_ALIGN, 4 * SCRATCH_ALIGN)
    );
    let layout = phased.finish();
    assert_eq!(layout.arena_bytes(), 16 * SCRATCH_ALIGN);
    assert_sound(&layout, "holes");
    // A phase of its own is free everywhere: the hole is the arena.
    let mut phased = build();
    let other = phased.place_in_hole(ScratchPhase(1), "other", 1, at(1));
    assert_eq!((other.offset, other.bytes), (start, 16 * SCRATCH_ALIGN));
    // No hole of step 1 holds 5 units: the buffer is placed like any other and the arena grows.
    let mut phased = build();
    let grown = phased.place_in_hole(phase, "large", 5 * SCRATCH_ALIGN, at(1));
    assert_eq!(
        (grown.offset, grown.bytes),
        (start + 12 * SCRATCH_ALIGN, 5 * SCRATCH_ALIGN)
    );
    assert_eq!(phased.finish().arena_bytes(), 17 * SCRATCH_ALIGN);
    // A buffer that needs nothing gets nothing.
    let mut phased = build();
    assert_eq!(phased.place_in_hole(phase, "none", 0, at(1)).bytes, 0);
    assert_eq!(phased.finish().arena_bytes(), 16 * SCRATCH_ALIGN);
}

#[test]
fn layout_of_persistent_and_phase_buffers_has_the_documented_size() {
    let mut persistent = PersistentScratch::new();
    let keep = persistent.place("keep", 10);
    let mut phased = persistent.into_phases();
    let a1 = phased.place_during(ScratchPhase(0), "a1", 1000, ScratchSteps::ALL);
    let a2 = phased.place_during(ScratchPhase(0), "a2", 1, ScratchSteps::ALL);
    let b1 = phased.place_during(ScratchPhase(1), "b1", 1500, ScratchSteps::ALL);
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

/// A hole starts and ends on an aligned boundary even when the buffers around it have odd sizes.
#[test]
fn a_hole_between_buffers_of_odd_sizes_starts_aligned() {
    let phase = ScratchPhase(0);
    let at = ScratchSteps::at;
    let mut phased = PersistentScratch::new().into_phases();
    phased.place_during(phase, "whole", 8 * SCRATCH_ALIGN, at(0));
    phased.place_during(phase, "odd", 10, at(1));
    let hole = phased.place_in_hole(phase, "hole", 1, at(1));
    assert_eq!(
        (hole.offset, hole.bytes),
        (SCRATCH_ALIGN, 7 * SCRATCH_ALIGN)
    );
}

/// A persistent buffer shares memory with nothing, whatever the steps of the other one.
#[test]
fn a_persistent_buffer_conflicts_with_every_buffer() {
    let mut persistent = PersistentScratch::new();
    persistent.place("keep", 1);
    let mut phased = persistent.into_phases();
    phased.place_during(ScratchPhase(0), "a", 1, ScratchSteps::at(0));
    let layout = phased.finish();
    let [keep, a] = layout.placements() else {
        panic!("two placements");
    };
    assert!(keep.conflicts_with(a));
    assert!(a.conflicts_with(keep));
}

/// A size past every device saturates the total, so that the allocation fails; a sum that wrapped
/// around would size a small buffer. Here the hole search adds up the ends of the buffers.
#[test]
fn a_saturated_size_saturates_the_total_around_a_hole() {
    let phase = ScratchPhase(0);
    let at = ScratchSteps::at;
    let mut phased = PersistentScratch::new().into_phases();
    phased.place_during(phase, "small", 1, at(0));
    phased.place_during(phase, "huge", usize::MAX, at(0));
    phased.place_in_hole(phase, "hole", 1, at(0));
    assert_eq!(phased.finish().total(), usize::MAX);
}

/// The same without a hole buffer: the end of the arena adds up the ends of the buffers.
#[test]
fn a_saturated_size_saturates_the_total_at_the_end_of_the_arena() {
    let phase = ScratchPhase(0);
    let at = ScratchSteps::at;
    let mut phased = PersistentScratch::new().into_phases();
    phased.place_during(phase, "small", 1, at(0));
    phased.place_during(phase, "huge", usize::MAX, at(0));
    assert_eq!(phased.finish().total(), usize::MAX);
}
