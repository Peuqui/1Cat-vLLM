// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the planner counts against what the card really gives up, read from the driver: the pages of
// the KV buffers of a stage. The byte formulas of the buffers themselves are checked without the
// driver (`budget_tp_tests`, `scratch_budget_tests`). Needs a card nothing else uses
// (`GLM5_TEST_GPU`); no checkpoint.

use anyhow::Result;
use onecat_ops::device_free_vram;
use onecat_ops::mem as ops_mem;
use onecat_plan::fixtures::glm_config;
use onecat_plan::{
    GlmTpDims, glm_kv_page_bytes, indexer_ring_tokens, mla_kv_bytes_per_block, mla_slot_bytes,
};

use super::test_support::session;
use super::{Glm5LayerSpec, Glm5MlaCache};

const BLOCK_SIZE: i32 = 16;
/// The KV buffers of a stage's MLA layers take their own bytes and at most the pages the plan keeps
/// back for them, whatever the block count.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn the_kv_of_a_stage_stays_within_its_bytes_and_the_planned_pages() -> Result<()> {
    const LAYERS: usize = 5;
    const SLOTS: i32 = 4;
    const DRAFTS: usize = 6;
    let cfg = glm_config()?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, 2)?);
    let sess = session()?;
    let stream = sess.compute_stream();
    let rings = SLOTS as u64 * mla_slot_bytes(&cfg, DRAFTS);
    for blocks in [2_003, 7_919, 15_013] {
        let before = device_free_vram(sess.device_id())?;
        let caches = (0..LAYERS)
            .map(|_| {
                Glm5MlaCache::new(
                    &sess,
                    &spec.mla,
                    BLOCK_SIZE,
                    blocks,
                    SLOTS,
                    indexer_ring_tokens(&cfg, DRAFTS) as i32,
                    stream,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        ops_mem::stream_sync(stream)?;
        let taken = before.saturating_sub(device_free_vram(sess.device_id())?);
        let counted = LAYERS as u64
            * (blocks as u64 * mla_kv_bytes_per_block(&cfg, BLOCK_SIZE as usize) + rings);
        let pages = glm_kv_page_bytes(LAYERS as u64);
        eprintln!(
            "{blocks} blocks: the card gave {taken} B for {counted} B, {pages} B kept for pages"
        );
        assert!(
            taken >= counted - pages,
            "{blocks} blocks: nothing measured"
        );
        assert!(taken <= counted + pages, "{blocks} blocks: {taken} B");
        drop(caches);
    }
    Ok(())
}
