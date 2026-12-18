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
// the next) or belongs to one phase: the buffers of one phase get distinct memory, the groups of
// different phases overlap. The size is `persistent + max(phase groups)`.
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
    pub slot: ScratchSlot,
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
            slot,
        });
        slot
    }

    /// Closes the persistent part; the arena for the phase buffers starts here.
    pub fn into_phases(self) -> PhasedScratch {
        PhasedScratch {
            arena_start: self.cursor,
            cursors: Vec::new(),
            placements: self.placements,
        }
    }
}

/// Second step: the phase buffers, each group laid out from the start of the arena.
#[derive(Debug)]
pub struct PhasedScratch {
    arena_start: usize,
    /// End of the buffers declared so far, relative to the arena start, per phase.
    cursors: Vec<(ScratchPhase, usize)>,
    placements: Vec<ScratchPlacement>,
}

impl PhasedScratch {
    pub fn place(&mut self, phase: ScratchPhase, name: &'static str, bytes: usize) -> ScratchSlot {
        let index = match self.cursors.iter().position(|(known, _)| *known == phase) {
            Some(index) => index,
            None => {
                self.cursors.push((phase, 0));
                self.cursors.len() - 1
            }
        };
        let cursor = &mut self.cursors[index].1;
        let slot = ScratchSlot {
            offset: self.arena_start.saturating_add(*cursor),
            bytes,
        };
        *cursor = cursor.saturating_add(scratch_aligned(bytes));
        self.placements.push(ScratchPlacement {
            name,
            life: ScratchLife::Phase(phase),
            slot,
        });
        slot
    }

    pub fn finish(self) -> ScratchLayout {
        let arena_bytes = self
            .cursors
            .iter()
            .map(|(_, cursor)| *cursor)
            .max()
            .unwrap_or(0);
        ScratchLayout {
            persistent_bytes: self.arena_start,
            arena_bytes,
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
