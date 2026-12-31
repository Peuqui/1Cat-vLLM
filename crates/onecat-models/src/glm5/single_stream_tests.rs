// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Guard of the stage scratch arena: `onecat-plan/src/scratch_layout.rs` lets buffers of different
// phases (KDA, MLA, dense MLP, MoE) share memory, which is only sound while the layers run strictly
// one after another on ONE stream. This test turns red when a second stream or an event appears
// in the GLM-5.3 model code. Whoever adds one must first give the buffers of the phases that now
// overlap in time different phases, or make them persistent, in `GlmStageScratchBytes::layout`
// (`onecat-plan/src/glm_scratch.rs`); the same goes for a prefill CUDA graph that overlaps two
// layers. Only then extend or relax this list. The scratch arena is scanned with the model code
// (`SHARED_WITH_THE_STAGE`).

use std::fs;
use std::path::Path;

use anyhow::Result;

/// Left out of the scan on purpose: the drafter of the last stage. It works in its own phase of the
/// stage scratch on the stream of the layers, behind the LM head (`GLM_PHASE_DRAFT`); its events and
/// the copy stream only move its draft ids, a buffer of the drafter's own, to the host.
const DRAFTS_AFTER_THE_LAYERS: &str = "runner_draft.rs";

/// Files that only name the `Event` type, in the signature of a trait method they implement (the
/// engine hands the event in; the file never creates or records one): the drafter's methods of
/// `StageSpeculator`, and the host tier of the KDA snapshots in `ModelRunner`, whose copies touch
/// only the state pool, which is persistent. Every other token stays forbidden there.
const NAMES_THE_EVENT_TYPE: [&str; 2] = ["runner_spec.rs", "runner_model.rs"];

/// What creates, orders or synchronises a stream other than the compute stream the layers run on.
const FORBIDDEN: [&str; 10] = [
    "Event",
    "wait_event",
    "event_record",
    "copy_stream",
    "comm_stream",
    "Stream::new",
    ".record(",
    "stream_wait",
    "stream_b()",
    "SplitSync",
];

/// Code outside `src/glm5` that hands out a GLM stage's scratch: the arena the phases share.
const SHARED_WITH_THE_STAGE: [&str; 1] = ["blocks/scratch_arena.rs"];

/// The forbidden tokens in the code lines of `source` (comment lines are skipped), with line
/// numbers; `event_type_is_named` lets the bare type name pass.
fn forbidden_in(source: &str, event_type_is_named: bool) -> Vec<(usize, &'static str)> {
    let mut hits = Vec::new();
    for (number, line) in source.lines().enumerate() {
        if line.trim_start().starts_with("//") {
            continue;
        }
        for token in FORBIDDEN {
            if event_type_is_named && token == "Event" {
                continue;
            }
            if line.contains(token) {
                hits.push((number + 1, token));
            }
        }
    }
    hits
}

#[test]
fn the_guard_finds_what_it_forbids() {
    let source = "let a = 1;\n// an Event in a comment\nlet e = Event::new(sess, false)?;\n";
    assert_eq!(forbidden_in(source, false), [(3, "Event")]);
    assert!(forbidden_in(source, true).is_empty());
    assert_eq!(
        forbidden_in("event.record(stream)?;\n", true),
        [(1, ".record(")]
    );
}

#[test]
fn glm5_model_code_runs_every_layer_on_one_stream() -> Result<()> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let dir = src.join("glm5");
    let mut files = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let path = entry?.path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        if name.ends_with(".rs") && !name.ends_with("_tests.rs") && name != DRAFTS_AFTER_THE_LAYERS
        {
            files.push(path);
        }
    }
    assert!(
        files.len() > 10,
        "scanned only {} files of {dir:?}",
        files.len()
    );
    files.extend(SHARED_WITH_THE_STAGE.map(|name| src.join(name)));
    let mut hits = Vec::new();
    for path in &files {
        let name = path.strip_prefix(&src)?.display();
        let event_type_is_named = NAMES_THE_EVENT_TYPE
            .iter()
            .any(|file| path.ends_with(Path::new("glm5").join(file)));
        for (number, token) in forbidden_in(&fs::read_to_string(path)?, event_type_is_named) {
            hits.push(format!("{name}:{number}: `{token}`"));
        }
    }
    assert!(
        hits.is_empty(),
        "second stream or event in the GLM-5.3 model code, but the stage scratch arena shares \
         memory between layer phases and needs one stream (see the header of this test): {hits:#?}"
    );
    Ok(())
}
