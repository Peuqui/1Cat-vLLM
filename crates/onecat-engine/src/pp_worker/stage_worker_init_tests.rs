// SPDX-License-Identifier: Apache-2.0
// Guards where the planned-VRAM precondition of a pipeline stage sits. The check needs a card, so
// the placement is verified on the source: a call in the non-pipeline engine path never runs.

const STAGE_INIT: &str = include_str!("stage_worker_init.rs");
const RANK_INIT: &str = include_str!("../engine/rank_worker_init.rs");

#[test]
fn stage_path_checks_the_card_before_loading_weights() {
    let body = STAGE_INIT
        .split("#[cfg(test)]")
        .next()
        .expect("source has a body");
    let check = body
        .find("check_card_free(")
        .expect("the pipeline stage path must check its card is free");
    let load = body
        .find("WeightArena::load_rank(")
        .expect("the stage path loads the arena");
    assert!(check < load, "the card check must precede the weight load");
}

#[test]
fn non_pipeline_engine_path_has_no_pipeline_card_check() {
    // `rank_worker_init` only runs for pp_size == 1 (the PP branch of `OnecatEngine::start`
    // returns before any rank worker is spawned), so a pipeline check there is dead code.
    assert!(!RANK_INIT.contains("check_card_free"));
}
