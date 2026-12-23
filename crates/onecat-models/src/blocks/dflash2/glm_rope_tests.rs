// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — The GLM-5.3-Flash drafter without a cos/sin table of every position
// (`rope.rs`): the engine that computes the rows of a step's positions fills the same context KV and
// runs the same rounds, byte for byte, as the one that keeps the table, and the rows it computed
// are those rows of the table.
//
// Needs the packed drafter, the target checkpoint and a card, as `glm_tests.rs` says; the tests
// are `#[ignore]`d and fail when the environment is unset.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DevicePtr, Session};

use super::glm_fp16_tests::{bytes_of, context_kv, glm_host, run_round};
use super::glm_tests::{
    CASES, STEP_TOKENS, env_paths, fill_context, load_pack, open_session, setup_rig, synthetic_taps,
};
use super::{DFlash2HostConfig, DFlash2Rope, SharedDFlash2Engine};
use crate::glm5::test_support::download;

fn host(k1: usize, rope_rows_per_step: bool) -> DFlash2HostConfig {
    DFlash2HostConfig {
        rope_rows_per_step,
        ..glm_host(k1)
    }
}

/// The rows of the `count` positions from `first` in the table of `engine`.
fn table_rows(
    sess: &Session,
    engine: &SharedDFlash2Engine,
    first: usize,
    count: usize,
) -> Result<Vec<u8>> {
    let DFlash2Rope::Table(table) = &engine.shared.rope else {
        panic!("the engine keeps no table");
    };
    let row_bytes = engine.shared.head_dim as usize * 4;
    download::<u8>(
        sess,
        DevicePtr::from_buf_offset(table, first * row_bytes),
        count * row_bytes,
    )
}

/// The first `count` rows of a step's buffer of the engine without a table.
fn step_rows(
    sess: &Session,
    engine: &SharedDFlash2Engine,
    rows: &Option<DeviceBuffer>,
    count: usize,
) -> Result<Vec<u8>> {
    let rows = rows
        .as_ref()
        .expect("an engine without a table has the buffer");
    bytes_of(sess, rows, count * engine.shared.head_dim as usize * 4)
}

/// The engine without the table holds the rows of a context step and of a round in place of the
/// rows of every position; the context KV and every buffer of every layer of the rounds of `CASES`
/// are those of the engine with the table, and the rows it computed last are the table's rows of
/// those positions.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn the_engine_without_the_position_table_runs_the_same_rounds_byte_for_byte() -> Result<()> {
    let (pack, checkpoint) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let rig = setup_rig(&sess, &arena, &meta, &checkpoint)?;
    for case in &CASES {
        let taps: Vec<Vec<u16>> = (0..meta.target_layer_ids.len())
            .map(|slot| synthetic_taps(case.ctx_len, slot, case.sigma))
            .collect();
        let mut table =
            SharedDFlash2Engine::init(&sess, &arena, &meta, host(case.k1, false), stream)?;
        let mut per_step =
            SharedDFlash2Engine::init(&sess, &arena, &meta, host(case.k1, true), stream)?;
        assert!(table.d_ctx_rope_rows.is_none() && table.d_draft_rope_rows.is_none());
        let row_bytes = meta.head_dim as usize * 4;
        // A step of 1024 positions and the round's rows in place of 4096 positions, and the row
        // numbers of the step.
        assert_eq!(table.shared.rope.device_bytes(), 4096 * row_bytes);
        assert_eq!(per_step.shared.rope.device_bytes(), STEP_TOKENS * 4);
        let buffer_bytes = |rows: &Option<DeviceBuffer>| rows.as_ref().map(DeviceBuffer::len);
        assert_eq!(
            buffer_bytes(&per_step.d_ctx_rope_rows),
            Some(STEP_TOKENS * row_bytes)
        );
        assert_eq!(
            buffer_bytes(&per_step.d_draft_rope_rows),
            Some(case.k1 * row_bytes)
        );

        fill_context(&rig, &table, &taps, case.ctx_len)?;
        fill_context(&rig, &per_step, &taps, case.ctx_len)?;
        assert!(
            context_kv(&sess, &table)? == context_kv(&sess, &per_step)?,
            "{}: context KV differs",
            case.name
        );
        // The last step of the context left its rows in the buffer.
        let last_start = (case.ctx_len - 1) / STEP_TOKENS * STEP_TOKENS;
        let last_rows = case.ctx_len - last_start;
        assert!(
            step_rows(&sess, &per_step, &per_step.d_ctx_rope_rows, last_rows)?
                == table_rows(&sess, &table, last_start, last_rows)?,
            "{}: the rows of the last context step are not the table's",
            case.name
        );

        let (with_table, without) = (
            run_round(&rig, &mut table, case)?,
            run_round(&rig, &mut per_step, case)?,
        );
        assert_eq!(with_table.len(), meta.num_layers + 1);
        for (step, (a, b)) in with_table.iter().zip(&without).enumerate() {
            for (buffer, (a, b)) in a.iter().zip(b).enumerate() {
                assert!(
                    a == b,
                    "{}: buffer {buffer} differs after step {step}",
                    case.name
                );
            }
        }
        // The rounds did something: the layers change the residual.
        assert!(with_table[0][0] != with_table[meta.num_layers][0]);
        // The round's rows follow the context.
        assert!(
            step_rows(&sess, &per_step, &per_step.d_draft_rope_rows, case.k1)?
                == table_rows(&sess, &table, case.ctx_len, case.k1)?,
            "{}: the rows of the round are not the table's",
            case.name
        );
    }
    Ok(())
}

/// A step the engine without a table cannot compute the rows of fails by what is missing: no
/// buffer for the rows, a buffer too short for the step, and a buffer for more rows than are
/// numbered.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn a_step_the_rows_have_no_room_for_is_refused() -> Result<()> {
    let (pack, _) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let engine = SharedDFlash2Engine::init(&sess, &arena, &meta, host(8, true), stream)?;
    let rope = &engine.shared.rope;
    let positions = DevicePtr::from_buf(&engine.d_df_meta_slab);
    let error = |result: Result<()>| result.unwrap_err().to_string();

    let no_rows = "the drafter keeps no cos/sin table and the step brought no buffer for its rows";
    assert_eq!(error(rope.step(positions, None).map(drop)), no_rows);
    assert_eq!(error(rope.fill_step(positions, 8, None, stream)), no_rows);
    // The round's buffer holds 8 rows of 512 B.
    assert_eq!(
        error(rope.fill_step(positions, 9, engine.d_draft_rope_rows.as_ref(), stream)),
        "a step of 9 positions does not fit the buffer for its cos/sin rows (4096 B)"
    );
    assert_eq!(
        error(rope.alloc_step_rows(&sess, STEP_TOKENS + 1).map(drop)),
        "a step of 1025 positions is longer than the 1024 the drafter's cos/sin rows are numbered \
         for"
    );
    // The engine with the table needs no buffer and computes nothing.
    let table = SharedDFlash2Engine::init(&sess, &arena, &meta, host(8, false), stream)?;
    assert!(
        table
            .shared
            .rope
            .alloc_step_rows(&sess, STEP_TOKENS + 1)?
            .is_none()
    );
    table.shared.rope.fill_step(positions, 9, None, stream)?;
    Ok(())
}
