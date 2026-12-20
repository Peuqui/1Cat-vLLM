// SPDX-License-Identifier: Apache-2.0
// The largest logits behind chosen places of a generated sequence, read from ONE prefill of the
// prompt plus the tokens before the place (the way a serve reads them back with a prompt of token
// ids), to set against `teacher_forced_logits` (the same sequence through verify rounds) and
// against a serve's top log-probabilities at the same place.
//
// Environment: as `glm_spec_tests.rs`, plus `PLACES_SOURCE` (a texts file of `acceptance_over_mixed_prompts`),
// `PLACES_OUT` and `PLACES` = `<form> | <label> @ <place>;...`; with `PLACES_NO_WINDOWS` the verify windows are left out, `PLACES_CHUNKS=<n>,..` adds prefills in chunks.

use std::io::Write;

use anyhow::{Context, Result};
use onecat_plan::test_env;

use super::glm_profile_tests::{PROMPTS, chat_turn, encode};
use super::glm_spec_rig::{DRAFTS, Rig, rig_paths};

const TOP: usize = 8;
/// Verify window of the alignment variants: the seven rows of a full block.
const WINDOW: usize = DRAFTS + 1;

#[test]
#[ignore = "needs PLACES_SOURCE, PLACES_OUT, PLACES, PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn prefill_logits_at_places() -> Result<()> {
    let source = test_env::require_path("PLACES_SOURCE")?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(test_env::require_path(
        "PLACES_OUT",
    )?)?);
    let places = std::env::var("PLACES").context("PLACES")?;
    let paths = rig_paths()?;
    let mut rig = Rig::load(&paths, DRAFTS, true)?;
    rig.capture_verify_graphs()?;
    let records = super::glm_profile_tests::read_texts_tokens(&source)?;
    for entry in places.split(';') {
        let (name, place) = entry.rsplit_once('@').context("an entry without @")?;
        let place: usize = place.trim().parse()?;
        let (form, label) = name
            .trim()
            .split_once(" | ")
            .context("a name without ' | '")?;
        let (_, _, tokens) = records
            .iter()
            .find(|(f, l, _)| f == form && l == label)
            .with_context(|| format!("no record {name}"))?;
        let text = PROMPTS
            .iter()
            .find(|(candidate, _)| *candidate == label)
            .with_context(|| format!("no prompt named {label}"))?
            .1;
        let rendered = if form == "plain text" {
            text.to_string()
        } else {
            chat_turn(text)
        };
        let mut sequence = encode(&paths, &rendered)?;
        sequence.extend_from_slice(&tokens[..place]);
        let (first, _) = rig.prefill(&sequence, false)?;
        let line = |top: &[(i32, f32)]| {
            let best = top[0].1;
            let entries: Vec<String> = top
                .iter()
                .map(|(id, value)| format!("{id}:{:.4}", value - best))
                .collect();
            entries.join(" ")
        };
        writeln!(
            out,
            "{form} | {label} @ {place}: one prefill of {} tokens, token {first}, accepted token {}: {}",
            sequence.len(),
            tokens[place],
            line(&rig.top_logits(1, TOP)?[0])
        )?;
        // The same sequence prefilled in chunks: state and KV handed on across the chunk borders.
        let chunk_sizes = std::env::var("PLACES_CHUNKS").unwrap_or_default();
        for chunk in chunk_sizes.split(',').filter(|c| !c.is_empty()) {
            let chunk: usize = chunk.parse()?;
            let token = rig.prefill_chunked(&sequence, chunk)?;
            writeln!(
                out,
                "  prefill in chunks of {chunk}: token {token}: {}",
                line(&rig.top_logits(1, TOP)?[0])
            )?;
        }
        // The same place from verify windows that start at other tokens: row `row` of the window
        // that begins at `start` predicts the token `start + row + 1`.
        let prompt_len = sequence.len() - place;
        let windows = std::env::var_os("PLACES_NO_WINDOWS").is_none();
        for row in (0..WINDOW).take_while(|_| windows) {
            let Some(start) = (place - 1).checked_sub(row) else {
                break;
            };
            let mut head = encode(&paths, &rendered)?;
            head.extend_from_slice(&tokens[..start]);
            rig.prefill(&head, false)?;
            rig.verify_round(
                &tokens[start..start + WINDOW],
                prompt_len + start,
                false,
                Some(WINDOW),
            )?;
            writeln!(
                out,
                "  verify window from token {start}, row {row}: {}",
                line(&rig.top_logits(WINDOW, TOP)?[row])
            )?;
        }
    }
    Ok(())
}
