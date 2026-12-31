// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The bookkeeping of the drafter's ring across prefix hits, on a simulated ring whose rows name the
// sequence and the position they were written for.

use super::*;

const WINDOW: usize = 64;
const PAGE: usize = 16;
/// Tokens of a verify step; a draft round writes as many rows from its anchor on.
const VERIFY: usize = 7;

type Row = Option<(u32, usize)>;

/// Ring slots as the runner drives them: rows by `DraftRingLayout`, one span per slot.
struct Ring {
    layout: DraftRingLayout,
    cache: Vec<Row>,
    rows: Vec<RowSpan>,
}

impl Ring {
    fn new(slots: usize) -> Self {
        let layout = DraftRingLayout::new(WINDOW as i32, PAGE, slots, VERIFY).expect("a ring");
        Self {
            layout,
            cache: vec![None; layout.blocks() * PAGE],
            rows: vec![RowSpan::default(); slots],
        }
    }

    /// Commits `[first, end)` of `sequence`: a chunk writes its last window only.
    fn commit(&mut self, slot: usize, sequence: u32, first: usize, end: usize) {
        for pos in first.max(end.saturating_sub(WINDOW))..end {
            self.cache[self.layout.token(slot, pos) as usize] = Some((sequence, pos));
        }
        self.rows[slot].commit(first, end);
    }

    /// The context rows the first query of a round from `anchor` attends to, with the position the
    /// kernel index stands for. The round leaves its own rows behind.
    fn round(&mut self, slot: usize, anchor: usize) -> Vec<(usize, Row)> {
        self.rows[slot].settle(anchor);
        let hidden = self.rows[slot].hidden_pages(self.layout, anchor);
        let end = (anchor + VERIFY).div_ceil(PAGE);
        let table: Vec<i32> = (hidden..end).map(|b| self.layout.block(slot, b)).collect();
        // What the attention does: indices count from the first page of the table.
        let base = anchor - hidden * PAGE;
        let seen = (base.saturating_sub(WINDOW - 1)..base)
            .map(|i| {
                let row = table[i / PAGE] as usize * PAGE + i % PAGE;
                (i + hidden * PAGE, self.cache[row])
            })
            .collect();
        for pos in anchor..anchor + VERIFY {
            self.cache[self.layout.token(slot, pos) as usize] = Some((u32::MAX, pos));
        }
        seen
    }

    fn slot_rows(&self, slot: usize) -> std::ops::Range<usize> {
        let rows = self.layout.pages * PAGE;
        slot * rows..(slot + 1) * rows
    }

    fn save(&self, slot: usize) -> (Vec<Row>, RowSpan) {
        (self.cache[self.slot_rows(slot)].to_vec(), self.rows[slot])
    }

    fn restore(&mut self, slot: usize, saved: &(Vec<Row>, RowSpan)) {
        let range = self.slot_rows(slot);
        self.cache[range].copy_from_slice(&saved.0);
        self.rows[slot] = saved.1;
    }

    /// Everything a sequence does after its cached prefix: the rest of the prompt, then rounds that
    /// keep `accepted` tokens each. Returns what every round saw.
    fn run(
        &mut self,
        slot: usize,
        sequence: u32,
        from: usize,
        end: usize,
    ) -> Vec<Vec<(usize, Row)>> {
        self.commit(slot, sequence, from, end);
        let mut anchor = end;
        let mut seen = vec![self.round(slot, anchor)];
        for accepted in [7, 1, 3, 5, 2, 7, 7, 4, 1, 6, 7, 7, 7] {
            self.commit(slot, sequence, anchor, anchor + VERIFY);
            anchor += accepted;
            seen.push(self.round(slot, anchor));
        }
        seen
    }
}

/// A row the sequence `owner` wrote for that very position.
fn own(owner: u32) -> impl Fn(&(usize, Row)) -> bool {
    move |&(pos, row)| row == Some((owner, pos))
}

#[test]
fn a_round_after_a_hit_sees_what_it_sees_without_one() {
    for prefix in [16, 48, 64, 80, 400] {
        for rest in [1, 5, 16, 63, 64, 200] {
            let mut cold = Ring::new(2);
            cold.commit(0, 1, 0, prefix);
            let saved = cold.save(0);
            let want = cold.run(0, 1, prefix, prefix + rest);

            // The slot of the hit held another, longer sequence.
            let mut warm = Ring::new(2);
            warm.run(1, 2, 0, 1000);
            warm.rows[1] = RowSpan::default();
            warm.restore(1, &saved);
            let got = warm.run(1, 1, prefix, prefix + rest);
            assert_eq!(got, want, "prefix {prefix}, rest {rest}");
            for (round, seen) in want.iter().enumerate() {
                assert!(seen.iter().all(own(1)), "round {round} of prefix {prefix}");
            }
            assert_eq!(want[0].len(), (prefix + rest).min(WINDOW - 1));
        }
    }
}

#[test]
fn a_hit_without_a_window_shows_the_rows_of_its_own_sequence_only() {
    for prefix in [16, 64, 400] {
        for rest in [1, 5, 16, 63, 64, 200] {
            let mut ring = Ring::new(1);
            ring.run(0, 2, 0, 1000);
            ring.rows[0] = RowSpan::default();
            let rounds = ring.run(0, 1, prefix, prefix + rest);
            for seen in &rounds {
                assert!(
                    seen.iter().all(own(1)),
                    "prefix {prefix}, rest {rest}: {seen:?}"
                );
            }
            // Everything the sequence wrote is there, up to the window.
            assert_eq!(rounds[0].len(), rest.min(WINDOW - 1));
        }
    }
}

#[test]
fn a_gap_ends_the_span_and_a_rejected_tail_does_not() {
    let mut rows = RowSpan::default();
    rows.commit(0, 40);
    rows.settle(35);
    rows.commit(35, 42);
    assert_eq!(rows, RowSpan { from: 0, end: 42 });
    // A step without a context commit ran in between.
    rows.commit(50, 57);
    assert_eq!(rows, RowSpan { from: 50, end: 57 });
    // A round whose last token was never committed keeps nothing.
    rows.settle(60);
    assert_eq!(rows, RowSpan { from: 60, end: 60 });
}

#[test]
fn the_header_brings_the_span_back() {
    let rows = RowSpan {
        from: 4096,
        end: 800_000,
    };
    assert_eq!(RowSpan::from_header(&rows.to_header()).unwrap(), rows);
}
