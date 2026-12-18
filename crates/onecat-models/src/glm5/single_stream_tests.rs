// SPDX-License-Identifier: Apache-2.0
// Guard of the stage scratch arena: `onecat-plan/src/scratch_layout.rs` lets buffers of different
// phases (KDA, MLA, dense MLP, MoE) share memory, which is only sound while the layers run strictly
// one after another on ONE stream. This test turns red when a second stream or an event appears
// in the GLM-5.3 model code. Whoever adds one must first give the buffers of the phases that now
// overlap in time different phases, or make them persistent, in `GlmStageScratchBytes::layout`
// (`onecat-plan/src/glm_scratch.rs`); the same goes for a prefill CUDA graph that overlaps two
// layers. Only then extend or relax this list.

use std::fs;
use std::path::Path;

use anyhow::Result;

/// What creates, orders or synchronises a stream other than the compute stream the layers run on.
const FORBIDDEN: [&str; 8] = [
    "Event",
    "wait_event",
    "event_record",
    "copy_stream",
    "comm_stream",
    "Stream::new",
    ".record(",
    "stream_wait",
];

#[test]
fn glm5_model_code_runs_every_layer_on_one_stream() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/glm5");
    let mut hits = Vec::new();
    let mut scanned = 0;
    for entry in fs::read_dir(&dir)? {
        let path = entry?.path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        if !name.ends_with(".rs") || name.ends_with("_tests.rs") {
            continue;
        }
        scanned += 1;
        for (number, line) in fs::read_to_string(&path)?.lines().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") {
                continue;
            }
            for token in FORBIDDEN {
                if code.contains(token) {
                    hits.push(format!("{name}:{}: `{token}`", number + 1));
                }
            }
        }
    }
    assert!(scanned > 10, "scanned only {scanned} files of {dir:?}");
    assert!(
        hits.is_empty(),
        "second stream or event in the GLM-5.3 model code, but the stage scratch arena shares \
         memory between layer phases and needs one stream (see the header of this test): {hits:#?}"
    );
    Ok(())
}
