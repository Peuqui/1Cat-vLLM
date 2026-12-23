// SPDX-License-Identifier: Apache-2.0
// Guard of the stage scratch arena: `onecat-plan/src/scratch_layout.rs` lets buffers of different
// phases (KDA, MLA, dense MLP, MoE) share memory, which is only sound while the layers run strictly
// one after another on ONE stream. This test turns red when a second stream or an event appears
// in the GLM-5.3 model code. Whoever adds one must first give the buffers of the phases that now
// overlap in time different phases, or make them persistent, in `GlmStageScratchBytes::layout`
// (`onecat-plan/src/glm_scratch.rs`); the same goes for a prefill CUDA graph that overlaps two
// layers. Only then extend or relax this list. The tap capture and the scratch arena are scanned
// with the model code (`SHARED_WITH_THE_STAGE`).

use std::fs;
use std::path::Path;

use anyhow::Result;

/// Code under `src/glm5` that is left out of the scan on purpose: the drafter of the last stage
/// (`runner_draft.rs`) runs after the layers and the head, on its own event and the copy stream, and
/// touches no stage scratch (its buffers are its own and the tap buffers, which are persistent).
const AFTER_THE_LAYERS: [&str; 1] = ["runner_draft.rs"];

/// The one file of the model code that runs a second stream beside the layer's kernels, with the
/// reason it is sound: the all-reduce of one row chunk of the MoE output runs beside the experts
/// of the next chunk and touches only `block_out`, which is persistent and shares no byte with any
/// phase (`block_out_is_persistent_and_shares_no_byte` in `onecat-plan`). Nothing else may follow
/// it: a stream or an event anywhere else still turns this test red.
const OVERLAPS_PERSISTENT_ONLY: [&str; 1] = ["reduce_overlap.rs"];

/// The one file that runs the blocks of a stage on a second stream: the halves of a split prefill
/// step. It is sound because the halves run in a scratch partition of their own, in which every
/// buffer the tail of a block touches exists twice (`onecat-plan/src/glm_split_scratch.rs`), and
/// because `SplitSync::run_blocks` never lets them compute at the same time.
const RUNS_THE_HALVES: [&str; 1] = ["prefill_split.rs"];

/// Files that only name the `Event` type, in the signature of a `StageSpeculator` method they
/// implement (the engine hands the event in; the file never creates or records one). Every other
/// token stays forbidden there.
const NAMES_THE_EVENT_TYPE: [&str; 1] = ["runner_spec.rs"];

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

/// Code outside `src/glm5` that runs on the layer stream of a GLM stage or hands out its scratch:
/// the tap capture takes its input from the streams right after a layer, on the stage stream, and
/// the scratch arena is what the phases share. The shared DFlash2 engine (`blocks/dflash2`) is
/// left out on purpose: its round runs on its own events and copy stream after the layers and
/// touches no stage scratch, and a GLM stage never runs its hidden-state capture.
const SHARED_WITH_THE_STAGE: [&str; 2] = ["blocks/aux_taps.rs", "blocks/scratch_arena.rs"];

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
        if name.ends_with(".rs")
            && !name.ends_with("_tests.rs")
            && !AFTER_THE_LAYERS.contains(&name)
            && !OVERLAPS_PERSISTENT_ONLY.contains(&name)
            && !RUNS_THE_HALVES.contains(&name)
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
        let names_event_type = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| NAMES_THE_EVENT_TYPE.contains(&name));
        for (number, token) in forbidden_in(&fs::read_to_string(path)?, names_event_type) {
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
