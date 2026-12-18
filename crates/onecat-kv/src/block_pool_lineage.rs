// SPDX-License-Identifier: Apache-2.0
// Radix-tree marks and queries used by the hybrid-model state-checkpoint cache.

use super::PagedKvPool;

impl PagedKvPool {
    /// Marks the resident block `block_hash` as carrying a recurrent-state checkpoint of a hybrid
    /// model: blocks behind the last such block of a chain are evicted first (see
    /// [`RadixCache::set_state_anchor`]).
    pub fn mark_state_anchor(&mut self, block_hash: u64) -> bool {
        self.radix.set_state_anchor(block_hash)
    }

    /// Removes the state anchor of `block_hash` once its checkpoint is gone.
    pub fn clear_state_anchor(&mut self, block_hash: u64) -> bool {
        self.radix.clear_state_anchor(block_hash)
    }

    /// `true` if several cached conversations continue from the resident block `block_hash`.
    pub fn is_shared_prefix(&self, block_hash: u64) -> bool {
        self.radix.is_shared_prefix(block_hash)
    }

    /// `true` if `descendant` lies strictly deeper on the cached chain through `ancestor`.
    pub fn is_proper_prefix_ancestor(&self, ancestor: u64, descendant: u64) -> bool {
        self.radix.is_proper_prefix_ancestor(ancestor, descendant)
    }

    /// `true` if the committed prefix of sequence `seq_id` contains the resident block `block_hash`.
    pub fn sequence_extends_block(&self, seq_id: u64, block_hash: u64) -> bool {
        self.seqs
            .get(&seq_id)
            .and_then(|seq| seq.radix_leaf)
            .is_some_and(|leaf| self.radix.path_contains_block(leaf, block_hash))
    }
}
