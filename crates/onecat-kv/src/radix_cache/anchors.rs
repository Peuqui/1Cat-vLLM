// SPDX-License-Identifier: Apache-2.0
// State anchors: block hashes at which a hybrid model holds a recurrent-state checkpoint.

use super::{NodeId, RadixCache, RadixNode};

impl RadixCache {
    /// Marks the resident block `block_hash` as carrying a recurrent-state checkpoint.
    ///
    /// A hybrid model (GLM KDA, Qwen GDN, ...) resumes a cached prefix only at such a block, so the
    /// blocks behind the last anchor of a chain are worthless and [`Self::evict_blocks`] takes them
    /// before any anchored block. Returns `false` when the hash is not resident.
    pub fn set_state_anchor(&mut self, block_hash: u64) -> bool {
        let Some(&nid) = self.hash_to_node.get(&block_hash) else {
            return false;
        };
        let Some(position) = self
            .node(nid)
            .and_then(|n| n.keys.iter().position(|&k| k == block_hash))
        else {
            return false;
        };
        self.anchors.insert(block_hash);
        self.update_anchor_len(nid, |node| node.last_anchor_len.max(position + 1));
        true
    }

    /// Removes the state anchor of `block_hash` (its checkpoint was evicted or replaced).
    pub fn clear_state_anchor(&mut self, block_hash: u64) -> bool {
        if !self.anchors.remove(&block_hash) {
            return false;
        }
        if let Some(&nid) = self.hash_to_node.get(&block_hash) {
            self.rescan_last_anchor(nid);
        }
        true
    }

    #[cfg(test)]
    pub(super) fn is_state_anchor(&self, block_hash: u64) -> bool {
        self.anchors.contains(&block_hash)
    }

    /// Number of blocks of `keys` up to and including the last anchor (`0` = none).
    pub(super) fn last_anchor_in(&self, keys: &[u64]) -> usize {
        if self.anchors.is_empty() {
            return 0;
        }
        keys.iter()
            .rposition(|k| self.anchors.contains(k))
            .map_or(0, |i| i + 1)
    }

    /// Recomputes `last_anchor_len` of `nid` from its keys and re-files it in the leaf indexes.
    pub(super) fn rescan_last_anchor(&mut self, nid: NodeId) {
        let Some(len) = self.node(nid).map(|n| self.last_anchor_in(&n.keys)) else {
            return;
        };
        self.update_anchor_len(nid, |_| len);
    }

    fn update_anchor_len(&mut self, nid: NodeId, new_len: impl FnOnce(&RadixNode) -> usize) {
        let Some(len) = self.node(nid).map(new_len) else {
            return;
        };
        if let Some(node) = self.node_mut(nid) {
            node.last_anchor_len = len;
        }
        self.reindex_leaf(nid);
    }

    /// Adds an evictable leaf to the LRU index and, when it has blocks behind its last anchor,
    /// to the index of leaves that are evicted first.
    pub(super) fn add_evictable_leaf(&mut self, tick: u64, nid: NodeId) {
        self.evictable_leaves.insert((tick, nid));
        if self
            .node(nid)
            .is_some_and(|n| n.keys.len() > n.last_anchor_len)
        {
            self.evictable_wasteful.insert((tick, nid));
        }
    }

    pub(super) fn remove_evictable_leaf(&mut self, tick: u64, nid: NodeId) {
        self.evictable_leaves.remove(&(tick, nid));
        self.evictable_wasteful.remove(&(tick, nid));
    }

    /// Re-files `nid` after its anchor length changed (no-op unless it is an evictable leaf).
    pub(super) fn reindex_leaf(&mut self, nid: NodeId) {
        let Some((eligible, tick)) = self
            .node(nid)
            .map(|n| (n.lock_ref == 0 && n.children.is_empty(), n.last_access_tick))
        else {
            return;
        };
        if eligible {
            self.remove_evictable_leaf(tick, nid);
            self.add_evictable_leaf(tick, nid);
        }
    }
}
