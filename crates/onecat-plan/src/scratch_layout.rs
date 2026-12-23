// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Layout of the activation scratch of one stage: buffers that are never alive at
// the same time share the same memory.
//
// Model-independent: a model declares each scratch buffer with its size and when it is alive, and
// gets back its offset in ONE allocation. The planner sizes the stage from `ScratchLayout::total`
// and the runner allocates exactly that and cuts its views at the same offsets, so there is one
// calculation and no second one to drift from it.
//
//   [ persistent buffers, one after another | arena: every phase group starts at the same offset ]
//
// A buffer is either persistent (alive for the whole step, or carrying a value from one phase into
// the next) or belongs to one phase. The groups of different phases overlap. Inside a phase a
// buffer is alive during some of the phase's steps (the kernels it runs as, in launch order): two
// buffers of one phase get distinct memory only if their steps meet, so one that is dead after the
// third kernel hands its memory to one that is first written by the fourth. The size is
// `persistent + max(phase groups)`. A phase group is packed first-fit in declaration order: each
// buffer takes the lowest offset where it meets no buffer it shares a step with, so a model
// declares its largest buffers first.
//
// The overlap is only sound while the phases run strictly one after another on ONE stream: a
// kernel of phase B that starts before the last kernel of phase A has finished would overwrite
// its operands. A model that runs two phases concurrently (a second stream, an event, a prefill
// graph that overlaps with the next layer) must give the buffers of those phases different
// phases here or make them persistent; it must never rely on this layout for them.

/// Alignment of every buffer: the VRAM pool's granularity, more than any kernel asks for (16 B).
pub const SCRATCH_ALIGN: usize = 256;

/// A group of buffers that is alive at the same time, and not at the same time as another group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchPhase(pub u8);

/// The steps of a phase a buffer is alive in: a bit per step, the kernel launches of the phase in
/// order. A buffer is alive from the step that writes it to the last that reads it; one that is
/// only used by some kernels in between (a GEMM workspace) names just those.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchSteps(u64);

impl ScratchSteps {
    /// Every step: a buffer of the whole phase, and the steps of a persistent one.
    pub const ALL: Self = Self(u64::MAX);
    pub const MAX_STEPS: u8 = 64;

    /// Only `step`.
    pub const fn at(step: u8) -> Self {
        assert!(step < Self::MAX_STEPS);
        Self(1 << step)
    }

    /// `first..=last`.
    pub const fn span(first: u8, last: u8) -> Self {
        assert!(first <= last && last < Self::MAX_STEPS);
        Self((u64::MAX >> (63 - (last - first))) << first)
    }

    /// The steps of both.
    pub const fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn mask(self) -> u64 {
        self.0
    }

    pub const fn overlaps(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

/// When a scratch buffer is alive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScratchLife {
    Persistent,
    Phase(ScratchPhase),
}

/// Where a buffer sits in the stage allocation, in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScratchSlot {
    pub offset: usize,
    pub bytes: usize,
}

impl ScratchSlot {
    pub fn end(&self) -> usize {
        self.offset.saturating_add(self.bytes)
    }
}

/// One declared buffer with its place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchPlacement {
    pub name: &'static str,
    pub life: ScratchLife,
    /// The steps of its phase it is alive in (`ALL` for a persistent buffer).
    pub steps: ScratchSteps,
    pub slot: ScratchSlot,
}

impl ScratchPlacement {
    /// The steps as a bit mask, for listings.
    pub fn steps_mask(&self) -> u64 {
        self.steps.mask()
    }

    /// Whether the two may not share memory: persistent, or of one phase and alive in a common step.
    pub fn conflicts_with(&self, other: &Self) -> bool {
        match (self.life, other.life) {
            (ScratchLife::Phase(a), ScratchLife::Phase(b)) => {
                a == b && self.steps.overlaps(other.steps)
            }
            _ => true,
        }
    }
}

/// The size of `bytes` in the layout: rounded up to the alignment.
pub fn scratch_aligned(bytes: usize) -> usize {
    bytes.div_ceil(SCRATCH_ALIGN).saturating_mul(SCRATCH_ALIGN)
}

/// First step: the persistent buffers. All of them must be declared before the first phase buffer,
/// because the arena starts behind them (`into_phases`), so every offset is final when it is given.
#[derive(Debug, Default)]
pub struct PersistentScratch {
    cursor: usize,
    placements: Vec<ScratchPlacement>,
}

impl PersistentScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn place(&mut self, name: &'static str, bytes: usize) -> ScratchSlot {
        let slot = ScratchSlot {
            offset: self.cursor,
            bytes,
        };
        self.cursor = self.cursor.saturating_add(scratch_aligned(bytes));
        self.placements.push(ScratchPlacement {
            name,
            life: ScratchLife::Persistent,
            steps: ScratchSteps::ALL,
            slot,
        });
        slot
    }

    /// Closes the persistent part; the arena for the phase buffers starts here.
    pub fn into_phases(self) -> PhasedScratch {
        PhasedScratch {
            arena_start: self.cursor,
            placements: self.placements,
        }
    }
}

/// Second step: the phase buffers, each placed at the lowest offset of the arena where no buffer
/// of its phase that is alive in one of its steps already sits.
#[derive(Debug)]
pub struct PhasedScratch {
    arena_start: usize,
    placements: Vec<ScratchPlacement>,
}

impl PhasedScratch {
    /// A buffer alive in every step of `phase`.
    pub fn place(&mut self, phase: ScratchPhase, name: &'static str, bytes: usize) -> ScratchSlot {
        self.place_during(phase, name, bytes, ScratchSteps::ALL)
    }

    /// A buffer alive in `steps` of `phase` only.
    pub fn place_during(
        &mut self,
        phase: ScratchPhase,
        name: &'static str,
        bytes: usize,
        steps: ScratchSteps,
    ) -> ScratchSlot {
        let mut placement = ScratchPlacement {
            name,
            life: ScratchLife::Phase(phase),
            steps,
            slot: ScratchSlot::default(),
        };
        let mut taken: Vec<ScratchSlot> = self
            .placements
            .iter()
            .filter(|other| other.slot.bytes > 0 && placement.conflicts_with(other))
            .map(|other| other.slot)
            .collect();
        taken.sort_by_key(|slot| slot.offset);
        let size = scratch_aligned(bytes);
        let mut offset = self.arena_start;
        for slot in taken {
            if offset.saturating_add(size) <= slot.offset {
                break;
            }
            offset = offset.max(slot.offset.saturating_add(scratch_aligned(slot.bytes)));
        }
        placement.slot = ScratchSlot { offset, bytes };
        self.placements.push(placement);
        placement.slot
    }

    /// A buffer alive in `steps` of `phase` whose use grows with its size (a kernel workspace that
    /// trades memory for launches): it takes the largest hole the arena has for those steps, whole,
    /// and so costs the stage nothing. Only where no hole holds `least_bytes` it is placed like
    /// any other buffer of that size, which may grow the arena. Declare it after the buffers of a
    /// fixed size: it moves none of them, and a buffer placed later works around it like around
    /// any other.
    pub fn place_in_hole(
        &mut self,
        phase: ScratchPhase,
        name: &'static str,
        least_bytes: usize,
        steps: ScratchSteps,
    ) -> ScratchSlot {
        let mut placement = ScratchPlacement {
            name,
            life: ScratchLife::Phase(phase),
            steps,
            slot: ScratchSlot::default(),
        };
        let mut taken: Vec<ScratchSlot> = self
            .placements
            .iter()
            .filter(|other| other.slot.bytes > 0 && placement.conflicts_with(other))
            .map(|other| other.slot)
            .collect();
        taken.sort_by_key(|slot| slot.offset);
        // The holes between the buffers in conflict, and the one up to the end of the arena.
        let mut hole = ScratchSlot::default();
        let mut offset = self.arena_start;
        for end in taken
            .iter()
            .map(|slot| (slot.offset, slot.offset + scratch_aligned(slot.bytes)))
            .chain([(self.arena_end(), self.arena_end())])
        {
            if end.0.saturating_sub(offset) > hole.bytes {
                hole = ScratchSlot {
                    offset,
                    bytes: end.0 - offset,
                };
            }
            offset = offset.max(end.1);
        }
        if least_bytes == 0 || hole.bytes < scratch_aligned(least_bytes) {
            return self.place_during(phase, name, least_bytes, steps);
        }
        placement.slot = hole;
        self.placements.push(placement);
        hole
    }

    /// Where the arena ends as it stands: behind the last buffer of any phase.
    fn arena_end(&self) -> usize {
        self.placements
            .iter()
            .filter(|placement| matches!(placement.life, ScratchLife::Phase(_)))
            .map(|placement| placement.slot.offset + scratch_aligned(placement.slot.bytes))
            .max()
            .unwrap_or(self.arena_start)
    }

    pub fn finish(self) -> ScratchLayout {
        ScratchLayout {
            persistent_bytes: self.arena_start,
            arena_bytes: self.arena_end() - self.arena_start,
            placements: self.placements,
        }
    }
}

/// The finished layout of a stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchLayout {
    persistent_bytes: usize,
    arena_bytes: usize,
    placements: Vec<ScratchPlacement>,
}

impl ScratchLayout {
    /// Bytes of the one allocation: the persistent buffers plus the largest phase group.
    pub fn total(&self) -> usize {
        self.persistent_bytes.saturating_add(self.arena_bytes)
    }

    pub fn persistent_bytes(&self) -> usize {
        self.persistent_bytes
    }

    pub fn arena_bytes(&self) -> usize {
        self.arena_bytes
    }

    pub fn placements(&self) -> &[ScratchPlacement] {
        &self.placements
    }
}
