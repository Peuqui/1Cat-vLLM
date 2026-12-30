// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Page layout of the sliding-window KV of a block drafter. The drafter attends to
// the last `window` positions only, so each sequence slot owns a ring of pages and a logical block
// maps to `slot * pages + block % pages`; positions stay absolute for RoPE, masking and split-K.
// The planner counts the pages of the ring.

use crate::qwen4_budget::dflash2_ring_pages;

/// Pages of one sequence slot's ring and how logical positions land on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftRingLayout {
    pub window: usize,
    pub page: usize,
    pub pages: usize,
    pub slots: usize,
}

impl DraftRingLayout {
    /// `window` positions per sequence, `page` tokens per page, `slots` sequence slots and `k`
    /// positions a round writes beyond the committed ones. `None` when a parameter is out of range.
    pub fn new(window: i32, page: usize, slots: usize, k: usize) -> Option<Self> {
        // One unaligned window plus all uncommitted positions, including the rejected suffix.
        Self::with_pages(window, page, slots, k, |window| {
            (window + k + page - 1).div_ceil(page)
        })
    }

    /// `new` for a runner that also saves a state inside a prompt pass and so keeps the pages of
    /// `dflash2_ring_pages`.
    pub fn holding_saved_state(window: i32, page: usize, slots: usize, k: usize) -> Option<Self> {
        Self::with_pages(window, page, slots, k, |window| {
            dflash2_ring_pages(window, k, page)
        })
    }

    fn with_pages(
        window: i32,
        page: usize,
        slots: usize,
        k: usize,
        pages_of: impl FnOnce(usize) -> usize,
    ) -> Option<Self> {
        if window <= 0 || page == 0 || slots == 0 || k >= page {
            return None;
        }
        let pages = pages_of(window as usize);
        let blocks = pages.checked_mul(slots)?.checked_add(1)?;
        if blocks.checked_mul(page)? > i32::MAX as usize {
            return None;
        }
        Some(Self {
            window: window as usize,
            page,
            pages,
            slots,
        })
    }

    /// Tokens the ring keeps beyond one window.
    pub fn spare(self) -> usize {
        self.pages * self.page - self.window
    }

    /// Physical pages of the cache: every slot's ring and one dummy page for idle rows.
    pub fn blocks(self) -> usize {
        self.pages * self.slots + 1
    }

    /// Physical page of logical block `logical` of `slot`.
    pub fn block(self, slot: usize, logical: usize) -> i32 {
        (slot * self.pages + logical % self.pages) as i32
    }

    /// Physical token row of position `p` of `slot`.
    pub fn token(self, slot: usize, p: usize) -> i32 {
        self.block(slot, p / self.page) * self.page as i32 + (p % self.page) as i32
    }

    /// The page idle rows point at.
    pub fn dummy(self) -> i32 {
        (self.blocks() - 1) as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slot's ring holds one unaligned window and every uncommitted position; a parameter out of
    /// range is refused.
    #[test]
    fn the_ring_has_the_pages_of_a_window_and_a_round_per_slot_and_a_dummy_page() {
        let ring = DraftRingLayout::new(2048, 16, 4, 7).unwrap();
        assert_eq!((ring.pages, ring.blocks()), (130, 521));
        assert!(DraftRingLayout::new(0, 16, 8, 7).is_none());
        assert!(DraftRingLayout::new(2048, 4, 8, 7).is_none());
    }

    /// The token rows of a slot are those of its own pages, a logical page wraps inside them and
    /// idle rows point behind every slot.
    #[test]
    fn a_position_lands_in_the_page_of_its_slot_and_wraps_there() {
        let ring = DraftRingLayout::new(2048, 16, 4, 7).unwrap();
        assert_eq!(
            (ring.block(0, 0), ring.block(1, 0), ring.block(3, 131)),
            (0, 130, 391)
        );
        assert_eq!(ring.token(1, 2080 + 5), 130 * 16 + 5);
        assert_eq!(ring.dummy(), 520);
        assert_eq!(ring.spare(), 32);
    }

    /// A state saved inside a prompt pass needs two pages besides the window.
    #[test]
    fn a_ring_that_holds_a_saved_state_keeps_two_pages_besides_the_window() {
        // With one uncommitted position a round ends on a page border and needs no page of its own.
        let ring = DraftRingLayout::holding_saved_state(2048, 64, 1, 1).unwrap();
        assert_eq!((ring.pages, ring.spare()), (34, 128));
        assert_eq!(DraftRingLayout::new(2048, 64, 1, 1).unwrap().pages, 33);
        assert!(DraftRingLayout::holding_saved_state(2048, 4, 1, 7).is_none());
    }
}
