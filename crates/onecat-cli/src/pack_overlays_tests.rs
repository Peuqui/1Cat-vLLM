// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for the overlays the auto-pack gets.

use super::PackOverlayArgs;

/// The auto-pack shares the embedding exactly when the plan reads it from the host: not when
/// a tied LM head keeps it in VRAM.
#[test]
fn the_auto_pack_gets_embed_on_host_as_the_plan_resolves_it() {
    let deepseek = onecat_plan::fixtures::deepseek_config().unwrap();
    let requested = PackOverlayArgs {
        embed_on_host: true,
        ..PackOverlayArgs::default()
    };
    let for_pack = |model: &onecat_plan::ModelConfig, pp: usize| {
        requested.clone().for_pack(model, pp).unwrap().embed_on_host
    };
    assert!(for_pack(&deepseek, 4));
    let tied = onecat_plan::ModelConfig {
        tie_word_embeddings: true,
        ..deepseek.clone()
    };
    assert!(!for_pack(&tied, 1));
    assert!(for_pack(&tied, 4));
    assert!(
        !PackOverlayArgs::default()
            .for_pack(&deepseek, 4)
            .unwrap()
            .embed_on_host
    );
}
