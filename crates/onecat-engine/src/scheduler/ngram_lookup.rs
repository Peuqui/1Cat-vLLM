// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! CPU suffix proposals for single-node DFlash-2 and MTP. Each live sequence owns
//! its chains, so a recycled state slot cannot inherit another request's tokens.

const WINDOW: usize = 65_536;
const BUCKETS: usize = 16_384;
const ANCHORS: [usize; 2] = [6, 4];
const HOPS: usize = 16;
const LONG_MATCH: usize = 16;
const COOLDOWN: u8 = 3;

// A bucket hit is only a hint. Always compare the actual anchor before using it.
fn bucket(tokens: &[i32]) -> usize {
    let h = tokens.iter().fold(0x811c9dc5u32, |h, &token| {
        (h ^ token as u32).wrapping_mul(0x01000193)
    });
    (h ^ (h >> 16)) as usize & (BUCKETS - 1)
}

/// Absolute exclusive ends, zero for no predecessor. The current suffix is
/// inserted only when a following token is committed. No speculative KV rows
/// enter the index. Heads + ring use 640 KiB of host memory per indexed sequence.
pub(super) struct SuffixIndex {
    heads: Vec<[u32; 2]>,
    prev: Vec<[u32; 2]>,
    indexed: usize,
    misses: u8,
    cooldown: u8,
}

impl Default for SuffixIndex {
    fn default() -> Self {
        Self {
            heads: vec![[0; 2]; BUCKETS],
            prev: vec![[0; 2]; WINDOW],
            indexed: 0,
            misses: 0,
            cooldown: 0,
        }
    }
}

impl SuffixIndex {
    // Seed once from the visible prompt (including a cached prefix). Later calls
    // insert only the new, committed tokens, even during neural fallback.
    pub(super) fn advance(&mut self, tokens: &[i32]) {
        let len = tokens.len();
        if len > u32::MAX as usize {
            return;
        }
        let start = len.saturating_sub(WINDOW);
        for end in self.indexed.max(start + 4)..len {
            for (chain, n) in ANCHORS.into_iter().enumerate() {
                if end >= start + n {
                    let head = &mut self.heads[bucket(&tokens[end - n..end])][chain];
                    self.prev[end % WINDOW][chain] = std::mem::replace(head, end as u32);
                }
            }
        }
        self.indexed = len;
    }

    // Compare the entire proposed continuation, including cyclic copies when
    // the source overlaps the suffix. A common short phrase alone is insufficient.
    fn source(&self, tokens: &[i32], k: usize) -> Option<usize> {
        let len = tokens.len();
        if k == 0 || self.cooldown != 0 || self.indexed != len {
            return None;
        }
        let start = len.saturating_sub(WINDOW);
        for (chain, n) in ANCHORS.into_iter().enumerate() {
            if len <= n {
                continue;
            }
            let suffix = &tokens[len - n..];
            let mut end = self.heads[bucket(suffix)][chain] as usize;
            let mut hits = 0;
            let mut source = 0;
            let mut long = false;
            for _ in 0..HOPS {
                if end < start + n {
                    break;
                }
                if &tokens[end - n..end] == suffix {
                    if hits == 0 {
                        source = end;
                    } else if (0..k).any(|j| {
                        tokens[end + j % (len - end)] != tokens[source + j % (len - source)]
                    }) {
                        // Do not weaken an ambiguous six-token match to four.
                        return None;
                    }
                    hits += 1;
                    long |= end >= start + LONG_MATCH
                        && tokens[end - LONG_MATCH..end] == tokens[len - LONG_MATCH..];
                }
                end = self.prev[end % WINDOW][chain] as usize;
            }
            // A single earlier match needs a long exact context. Shorter ones
            // need two (six-token) or three (four-token) agreeing observations.
            if long || hits >= if n == 6 { 2 } else { 3 } {
                return Some(source);
            }
        }
        None
    }

    pub(super) fn append(
        &self,
        tokens: &[i32],
        k: usize,
        prompt_len: usize,
        eos: &[i32],
        drafts: &mut Vec<i32>,
    ) -> bool {
        let Some(end) = self.source(tokens, k) else {
            return false;
        };
        // Copying past a turn boundary can propose the next speaker's template
        // or the beginning of the answer instead of continuing the current turn.
        let proposal = tokens[end..].iter().copied().cycle().take(k);
        if (end < prompt_len && k > prompt_len - end)
            || proposal.clone().any(|token| eos.contains(&token))
        {
            return false;
        }
        drafts.extend(proposal);
        true
    }

    pub(super) fn observe(&mut self, used: bool, accepted: usize, proposed: usize) {
        if !used {
            self.cooldown = self.cooldown.saturating_sub(1);
            return;
        }
        tracing::debug!(target: "onecat_ngram", accepted, proposed, "suffix override");
        if accepted > 0 {
            self.misses = 0;
        } else {
            self.misses += 1;
            if self.misses >= 2 {
                self.cooldown = COOLDOWN;
                self.misses = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft(tokens: &[i32], k: usize) -> Vec<i32> {
        let mut index = SuffixIndex::default();
        index.advance(tokens);
        let mut out = Vec::new();
        index.append(tokens, k, 0, &[], &mut out);
        out
    }

    #[test]
    fn short_or_ambiguous_suffixes_fall_back() {
        assert!(draft(&[1, 2, 3, 4, 1, 2, 3], 2).is_empty());
        assert!(draft(&[1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6], 2).is_empty());
        let history = [
            1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 9, 1, 2, 3, 4, 5, 6,
        ];
        assert_eq!(draft(&history, 1), [7]);
        assert!(draft(&history, 2).is_empty());
        assert!(draft(&history, 0).is_empty());
    }

    #[test]
    fn four_token_anchor_requires_consensus_and_checks_the_whole_draft() {
        let mut history = [
            21, 1, 2, 3, 4, 8, 9, 22, 1, 2, 3, 4, 8, 9, 23, 1, 2, 3, 4, 8, 9, 24, 1, 2, 3, 4,
        ];
        assert_eq!(draft(&history, 2), [8, 9]);
        history[6] = 10;
        assert!(draft(&history, 2).is_empty());
    }

    #[test]
    fn prompt_copy_and_chunked_cyclic_overlap() {
        let anchor: Vec<_> = (1..=16).collect();
        let mut history = anchor.clone();
        history.extend([41, 42, 43]);
        history.extend(&anchor);
        assert_eq!(draft(&history, 3), [41, 42, 43]);
        let mut index = SuffixIndex::default();
        let repeated = [1, 2, 3].repeat(10);
        for end in [2, 11, 19, 30] {
            index.advance(&repeated[..end]);
        }
        let mut out = Vec::new();
        assert!(index.append(&repeated, 7, 0, &[], &mut out));
        assert_eq!(out, [1, 2, 3, 1, 2, 3, 1]);
    }

    #[test]
    fn proposals_do_not_copy_turn_boundaries() {
        let anchor: Vec<_> = (1..=16).collect();
        let mut history = anchor.clone();
        history.extend([41, 42, 43]);
        history.extend(&anchor);
        let mut index = SuffixIndex::default();
        index.advance(&history);
        let mut out = Vec::new();
        assert!(!index.append(&history, 3, 18, &[], &mut out));
        assert!(!index.append(&history, 3, 19, &[42], &mut out));
        assert!(out.is_empty());
        assert!(index.append(&history, 3, 19, &[50], &mut out));
        assert_eq!(out, [41, 42, 43]);
    }

    #[test]
    fn stale_positions_expire_at_window_boundary() {
        let anchor: Vec<_> = (1..=16).collect();
        let mut history = anchor.clone();
        history.push(99);
        history.resize(WINDOW - anchor.len(), 0);
        history.extend(&anchor);
        assert_eq!(draft(&history, 1), [99]);
        let mut index = SuffixIndex::default();
        index.advance(&history);
        history.resize(WINDOW * 2 + 4, 0);
        history.extend(&anchor);
        index.advance(&history);
        assert_eq!(index.source(&history, 1), None);
        assert_eq!(index.prev.len(), WINDOW);
    }

    #[test]
    fn cooldown_is_per_sequence_and_counts_only_dispatched_overrides() {
        let history = [9; 24];
        let mut index = SuffixIndex::default();
        index.advance(&history);
        index.observe(true, 0, 4);
        index.observe(false, 0, 4);
        assert!(index.source(&history, 4).is_some());
        index.observe(true, 2, 4);
        index.observe(true, 0, 4);
        assert!(index.source(&history, 4).is_some());
        index.observe(true, 0, 4);
        for _ in 0..COOLDOWN {
            assert!(index.source(&history, 4).is_none());
            assert_eq!(draft(&history, 4), [9; 4]);
            index.observe(false, 4, 4);
        }
        assert!(index.source(&history, 4).is_some());
    }
}
