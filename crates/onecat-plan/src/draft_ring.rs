// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Page layout of the sliding-window KV of a block drafter. The drafter attends to
// the last `window` positions only, so each sequence slot owns a ring of pages and a logical block
// maps to `slot * pages + block % pages`; positions stay absolute for RoPE, masking and split-K.
// The planner counts the pages of the ring.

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
        if window <= 0 || page == 0 || slots == 0 || k >= page {
            return None;
        }
        // One unaligned window plus all uncommitted positions, including the rejected suffix.
        let pages = (window as usize + k + page - 1).div_ceil(page);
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

    /// Physical pages of the cache: every slot's ring and one dummy page for idle rows.
    pub fn blocks(self) -> usize {
        self.pages * self.slots + 1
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
}
