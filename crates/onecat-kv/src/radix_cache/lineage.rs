// SPDX-License-Identifier: Apache-2.0
// Lineage queries: which cached prefixes are shared and which prefix extends which.

use super::{NodeId, ROOT_ID, RadixCache};

impl RadixCache {
    /// `true` if at least two cached continuations leave the resident block `block_hash`: it is a
    /// shared prefix (system prompt) and not the private history of one conversation.
    pub fn is_shared_prefix(&self, block_hash: u64) -> bool {
        self.hash_to_node
            .get(&block_hash)
            .is_some_and(|&nid| self.subtree_branches(nid))
    }

    /// `true` if `descendant` lies strictly deeper on the chain through `ancestor`.
    pub fn is_proper_prefix_ancestor(&self, ancestor: u64, descendant: u64) -> bool {
        let (Some(&a_node), Some(&d_node)) = (
            self.hash_to_node.get(&ancestor),
            self.hash_to_node.get(&descendant),
        ) else {
            return false;
        };
        if a_node == d_node {
            // Same compressed edge: the chain order is the key order.
            return self.node(a_node).is_some_and(|n| {
                n.keys
                    .iter()
                    .find(|&&k| k == ancestor || k == descendant)
                    .is_some_and(|&first| first == ancestor && ancestor != descendant)
            });
        }
        let mut cur = self.node(d_node).and_then(|n| n.parent);
        while let Some(id) = cur {
            if id == a_node {
                return true;
            }
            if id == ROOT_ID {
                break;
            }
            cur = self.node(id).and_then(|n| n.parent);
        }
        false
    }

    /// `true` if the chain from the root to `leaf` contains the resident block `block_hash`.
    pub fn path_contains_block(&self, leaf: NodeId, block_hash: u64) -> bool {
        let Some(&target) = self.hash_to_node.get(&block_hash) else {
            return false;
        };
        let mut cur = Some(leaf);
        while let Some(id) = cur.filter(|&id| id != ROOT_ID) {
            if id == target {
                return true;
            }
            cur = self.node(id).and_then(|n| n.parent);
        }
        false
    }

    /// `true` if some node at or below `nid` has two children (two diverging continuations).
    fn subtree_branches(&self, nid: NodeId) -> bool {
        let mut stack = vec![nid];
        while let Some(id) = stack.pop() {
            let Some(node) = self.node(id) else {
                continue;
            };
            if node.children.len() >= 2 {
                return true;
            }
            stack.extend(node.children.values().copied());
        }
        false
    }
}
