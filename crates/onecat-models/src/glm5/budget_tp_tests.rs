// SPDX-License-Identifier: Apache-2.0
// The planner (`onecat-plan`, `glm_budget.rs`) sizes the GLM stages from formulas; this module
// allocates the real caches of one rank of a stage of one and of two cards and compares their bytes
// with those formulas, so a change on either side that is not made on the other turns the test
// red. `onecat-models` depends on
// `onecat-plan`, which is why the comparison lives here and not in the planner. The model config is
// the planner fixture of the real checkpoint; the tests need a card (`GLM5_TEST_GPU`, default 0).

use anyhow::Result;
use onecat_plan::fixtures::glm_config;
use onecat_plan::{
    GlmTpDims, ModelConfig, glm_state_slots, indexer_ring_tokens, kda_replay_slot_bytes,
    kda_slot_bytes, mla_kv_bytes_per_block, mla_slot_bytes,
};

use super::test_support::session;
use super::{Glm5KdaReplay, Glm5LayerSpec, Glm5MlaCache};
use crate::blocks::HybridGdnPool;

const BLOCK_SIZE: i32 = 16;
const NUM_BLOCKS: i32 = 3;
const NUM_SLOTS: i32 = 5;

/// Bytes per KV block and per indexer slot of one MLA layer as `Glm5MlaCache` allocates them, with
/// the ring of `mtp_steps` speculative tokens (one formula for planner and runner). Every rank of
/// a stage keeps the whole latent cache and indexer, so the bytes are the same at every width.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn mla_budget_formulas_match_the_allocation() -> Result<()> {
    let cfg = glm_config()?;
    let sess = session()?;
    let stream = sess.compute_stream();
    for width in WIDTHS {
        let (spec, _) = rank_spec(&cfg, width)?;
        for mtp_steps in [0, 5] {
            let cache = Glm5MlaCache::new(
                &sess,
                &spec.mla,
                BLOCK_SIZE,
                NUM_BLOCKS,
                NUM_SLOTS,
                indexer_ring_tokens(&cfg, mtp_steps) as i32,
                stream,
            )?;
            let per_block = (cache.latent.len()
                + cache.latent_scales.len()
                + cache.indexer.pools.len()
                + cache.indexer.pool_scales.len())
                / NUM_BLOCKS as usize;
            let per_slot =
                (cache.indexer.ring_k.len() + cache.indexer.ring_gate.len()) / NUM_SLOTS as usize;
            assert_eq!(
                per_block as u64,
                mla_kv_bytes_per_block(&cfg, BLOCK_SIZE as usize),
                "KV bytes per block at width {width}"
            );
            assert_eq!(
                per_slot as u64,
                mla_slot_bytes(&cfg, mtp_steps),
                "indexer ring bytes per slot with {mtp_steps} speculative tokens at width {width}"
            );
        }
    }
    Ok(())
}

/// The widths of a stage the attention budgets are checked for: one card and the two cards of a TP2 stage,
/// where each rank holds half of the heads and the planner prices one rank.
const WIDTHS: [usize; 2] = [1, 2];

/// The layer spec of one rank of a stage of `width` cards and the KDA heads that rank holds.
fn rank_spec(cfg: &ModelConfig, width: usize) -> Result<(Glm5LayerSpec, usize)> {
    let tp = GlmTpDims::new(cfg, width)?;
    Ok((Glm5LayerSpec::from_model_config(cfg, &tp), tp.kda_heads))
}

/// Bytes per sequence slot of one KDA layer as the `HybridGdnPool` of the runner allocates them.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn kda_budget_formula_matches_the_allocation() -> Result<()> {
    let cfg = glm_config()?;
    let sess = session()?;
    for width in WIDTHS {
        let (spec, heads) = rank_spec(&cfg, width)?;
        let pool =
            HybridGdnPool::alloc(&sess, &spec.kda.pool_config(1, 4, 0), sess.compute_stream())?;
        let layer = &pool.layers[0];
        assert_eq!(
            ((layer.conv_state.len() + layer.ssm_state.len()) / pool.phys_total_slots) as u64,
            kda_slot_bytes(&cfg, heads),
            "width {width}"
        );
    }
    Ok(())
}

/// The snapshot slots of the prefix cache are more slots of the KDA state; the
/// planner counts them per KDA layer at `kda_slot_bytes` each.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn kda_snapshot_slots_match_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let sess = session()?;
    let (max_batch, prefix) = (4, 6);
    for width in WIDTHS {
        let (spec, heads) = rank_spec(&cfg, width)?;
        let pool = HybridGdnPool::alloc(
            &sess,
            &spec.kda.pool_config(3, max_batch, prefix),
            sess.compute_stream(),
        )?;
        assert_eq!(pool.prefix_slots, prefix);
        assert_eq!(
            pool.phys_total_slots as u64,
            glm_state_slots(max_batch) + prefix as u64
        );
        for layer in &pool.layers {
            assert_eq!(
                (layer.conv_state.len() + layer.ssm_state.len()) as u64,
                (glm_state_slots(max_batch) + prefix as u64) * kda_slot_bytes(&cfg, heads),
                "width {width}"
            );
        }
        // No snapshot slots without prefix cache.
        let plain = HybridGdnPool::alloc(
            &sess,
            &spec.kda.pool_config(3, max_batch, 0),
            sess.compute_stream(),
        )?;
        assert_eq!(plain.prefix_slots, 0);
        assert_eq!(plain.phys_total_slots as u64, glm_state_slots(max_batch));
    }
    Ok(())
}

/// Bytes per sequence slot of the verify recordings of one KDA layer as `Glm5KdaReplay` allocates
/// them for `1 + mtp_steps` verify tokens.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn kda_replay_formula_matches_the_allocation() -> Result<()> {
    let cfg = glm_config()?;
    let sess = session()?;
    for width in WIDTHS {
        let (spec, heads) = rank_spec(&cfg, width)?;
        for mtp_steps in [1, 6] {
            let replay = Glm5KdaReplay::new(
                &sess,
                &spec.kda,
                3,
                NUM_SLOTS as usize,
                1 + mtp_steps as i32,
                4,
                sess.compute_stream(),
            )?;
            assert_eq!(
                (replay.allocated_bytes() / (3 * NUM_SLOTS as usize)) as u64,
                kda_replay_slot_bytes(&cfg, heads, mtp_steps),
                "width {width}, {mtp_steps} speculative tokens"
            );
        }
    }
    Ok(())
}
