// SPDX-License-Identifier: Apache-2.0
// The planner (`onecat-plan`, `glm_budget.rs`) sizes the GLM stages from formulas; this module
// allocates the real caches and compares their bytes with those formulas, so a change on either
// side that is not made on the other turns the test red. `onecat-models` depends on
// `onecat-plan`, which is why the comparison lives here and not in the planner. Environment as in
// `stage_tests.rs`; skipped when `GLM_CHECKPOINT_DIR` is unset.

use anyhow::Result;
use onecat_plan::{
    ModelConfig, glm_state_slots, indexer_ring_tokens, kda_replay_slot_bytes, kda_slot_bytes,
    mla_kv_bytes_per_block, mla_slot_bytes,
};

use super::stage_tests::{checkpoint, session};
use super::{Glm5KdaReplay, Glm5LayerSpec, Glm5MlaCache};
use crate::blocks::HybridGdnPool;

const BLOCK_SIZE: i32 = 16;
const NUM_BLOCKS: i32 = 3;
const NUM_SLOTS: i32 = 5;

/// Bytes per KV block and per indexer slot of one MLA layer as `Glm5MlaCache` allocates them, with
/// the ring of `mtp_steps` speculative tokens (one formula for planner and runner).
#[test]
fn mla_budget_formulas_match_the_allocation() -> Result<()> {
    let Some(checkpoint) = checkpoint() else {
        return Ok(());
    };
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    let sess = session()?;
    let stream = sess.compute_stream();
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
            "KV bytes per block"
        );
        assert_eq!(
            per_slot as u64,
            mla_slot_bytes(&cfg, mtp_steps),
            "indexer ring bytes per slot with {mtp_steps} speculative tokens"
        );
    }
    Ok(())
}

/// Bytes per sequence slot of one KDA layer as the `HybridGdnPool` of the runner allocates them.
#[test]
fn kda_budget_formula_matches_the_allocation() -> Result<()> {
    let Some(checkpoint) = checkpoint() else {
        return Ok(());
    };
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    let sess = session()?;
    let pool = HybridGdnPool::alloc(&sess, &spec.kda.pool_config(1, 4, 0), sess.compute_stream())?;
    let layer = &pool.layers[0];
    assert_eq!(
        ((layer.conv_state.len() + layer.ssm_state.len()) / pool.phys_total_slots) as u64,
        kda_slot_bytes(&cfg)
    );
    Ok(())
}

/// The snapshot slots of the prefix cache are more slots of the KDA state; the
/// planner counts them per KDA layer at `kda_slot_bytes` each.
#[test]
fn kda_snapshot_slots_match_the_planner() -> Result<()> {
    let Some(checkpoint) = checkpoint() else {
        return Ok(());
    };
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    let sess = session()?;
    let (max_batch, prefix) = (4, 6);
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
            (glm_state_slots(max_batch) + prefix as u64) * kda_slot_bytes(&cfg)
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
    Ok(())
}

/// Bytes per sequence slot of the verify recordings of one KDA layer as `Glm5KdaReplay` allocates
/// them for `1 + mtp_steps` verify tokens.
#[test]
fn kda_replay_formula_matches_the_allocation() -> Result<()> {
    let Some(checkpoint) = checkpoint() else {
        return Ok(());
    };
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    let sess = session()?;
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
            kda_replay_slot_bytes(&cfg, mtp_steps),
            "{mtp_steps} speculative tokens"
        );
    }
    Ok(())
}
