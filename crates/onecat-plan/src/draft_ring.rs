// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Page layout of the sliding-window KV of a block drafter. The drafter attends to
// the last `window` positions only, so each sequence slot owns a ring of pages and a logical block
// maps to `slot * pages + block % pages`; positions stay absolute for RoPE, masking and split-K.
// The one arithmetic the planner (bytes) and the runners (addresses) share.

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

    #[test]
    fn wraps_and_rejects_without_overwriting_visible_tokens() {
        let l = DraftRingLayout::new(2048, 16, 4, 7).unwrap();
        assert_eq!(l.blocks(), 521);
        let mut cache = vec![usize::MAX; l.blocks() * 16];
        for slot in [3, 0, 2, 1] {
            for p in 0..2048 {
                cache[l.token(slot, p) as usize] = p;
            }
        }
        for p in 2048..6400 {
            for slot in [1, 3, 0, 2] {
                for j in 0..=7 {
                    cache[l.token(slot, p + j) as usize] = if j == 0 { p } else { usize::MAX };
                }
                for q in [p - 2047, p - 2046, p - 1, p] {
                    assert_eq!(cache[l.token(slot, q) as usize], q);
                }
            }
        }
        assert!(
            cache[l.dummy() as usize * 16..]
                .iter()
                .all(|&x| x == usize::MAX)
        );
    }

    #[test]
    fn absolute_page_table_covers_all_alignments() {
        assert!(DraftRingLayout::new(0, 16, 8, 7).is_none());
        assert!(DraftRingLayout::new(2048, 4, 8, 7).is_none());
        for k in 1..=7 {
            let l = DraftRingLayout::new(2048, 16, 8, k).unwrap();
            for p in [0usize, 2047, 2048, 4096, 819200, 1024000] {
                for b in p..p + 16 {
                    let lo = b.saturating_sub(2047) / 16;
                    let hi = (b + k) / 16;
                    assert!(hi - lo < l.pages);
                    for q in [b.saturating_sub(2047), b, b + k] {
                        assert_eq!(l.token(7, q), l.block(7, q / 16) * 16 + (q % 16) as i32);
                        assert!(l.token(7, q) < l.dummy() * 16);
                    }
                }
            }
        }
    }
}
