// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Isolated temporary KV and recurrent state allocation for `/v1/embeddings`.

use anyhow::{Result, bail};

use super::{ContinuousScheduler, TempEmbedAlloc};

impl ContinuousScheduler {
    /// Returns whether enough free KV blocks and recurrent state slots exist right now to
    /// execute an isolated temporary embedding forward pass of `token_len` tokens.
    #[inline]
    pub fn can_alloc_temp_embed(&self, token_len: usize) -> bool {
        if token_len == 0 {
            return true;
        }
        let bs = self.kv_pool.block_size().max(1);
        !self.free_gdn_slots.is_empty() && token_len.div_ceil(bs) <= self.kv_pool.free_blocks()
    }

    /// Allocates isolated temporary KV blocks (bypassing RadixCache) and a temporary recurrent
    /// state slot for one `/v1/embeddings` forward sequence. Caller MUST invoke
    /// [`Self::free_temp_embed_seq`] immediately after extraction completes (even on error).
    pub fn alloc_temp_embed_seq(&mut self, token_len: usize) -> Result<TempEmbedAlloc> {
        if token_len == 0 {
            bail!("alloc_temp_embed_seq requires token_len > 0");
        }
        let temp_id = self.next_temp_embed_id;
        self.next_temp_embed_id = self.next_temp_embed_id.wrapping_add(1);
        let Some(gdn_slot) = self.free_gdn_slots.pop_front() else {
            bail!("no free recurrent state slots available for embedding request");
        };
        if let Err(e) = self.kv_pool.register_sequence(temp_id, &[], false) {
            self.free_gdn_slots.push_back(gdn_slot);
            return Err(e);
        }
        let slots = match self.kv_pool.append_slots(temp_id, token_len) {
            Ok(s) => s,
            Err(e) => {
                self.kv_pool.free_sequence(temp_id);
                self.free_gdn_slots.push_back(gdn_slot);
                return Err(e);
            }
        };
        self.sync_hybrid_evictions_to(false);
        let evict_ops = self.take_hicache_evict_ops();
        let bt = self.kv_pool.block_table(temp_id).unwrap_or(&[]).to_vec();
        Ok((temp_id, gdn_slot, slots, bt, evict_ops))
    }

    /// Releases temporary KV blocks and recurrent state slot allocated by
    /// [`Self::alloc_temp_embed_seq`].
    pub fn free_temp_embed_seq(&mut self, temp_id: u64, gdn_slot: i32) {
        self.kv_pool.free_sequence(temp_id);
        if gdn_slot >= 0 {
            self.release_gdn_slot(gdn_slot);
        }
    }
}
