// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The cuts on tensors of the real GLM-5.3-Flash checkpoint: each layer type is read tensor by
// tensor (no pack of a whole stage) and cut for one card and for two, and the slices of the two
// put back together must be the tensor of one card. `#[ignore]`d; run them with
// `GLM_CHECKPOINT_DIR` set and `--include-ignored`.

use std::collections::HashMap;
use std::time::Instant;

use onecat_plan::{GlmTpDims, ModelConfig, TpSplit, test_env};

use super::cut_tests::{assemble, expert_raster, parts_of, rows_cols};
use super::*;
use crate::glm_tp_cut::{CutEntry, RankBytes};
use crate::onecw_writer::OnecwFile;
use crate::pack_qwen4::pack_qwen4_moe::PreparedMoePayload;
use crate::scale_planes::decode_scale_planes;

fn checkpoint() -> std::path::PathBuf {
    test_env::require_path("GLM_CHECKPOINT_DIR").unwrap()
}

/// All non-expert tensors of `layer` for a stage of `width` cards, both passes.
fn layer_entries(
    store: &RawSafetensorsStore,
    cfg: &ModelConfig,
    width: usize,
    layer: usize,
) -> (Vec<CutEntry>, LayerPlan) {
    let plan = LayerPlan::new(cfg, &GlmTpDims::new(cfg, width).unwrap(), layer).unwrap();
    let mut entries = Vec::new();
    for phase in [Phase::Whole, Phase::Sliced] {
        entries.extend(prepare_glm5_layer_entries(store, cfg, &plan, layer, phase).unwrap());
    }
    (entries, plan)
}

fn check_layer(layer: usize) {
    let model = checkpoint();
    let cfg = ModelConfig::from_model_dir(&model).unwrap();
    let store = RawSafetensorsStore::open(&model).unwrap();
    let (one, _) = layer_entries(&store, &cfg, 1, layer);
    let (two, plan) = layer_entries(&store, &cfg, 2, layer);
    let by_name: HashMap<&str, &CutEntry> = two.iter().map(|e| (e.name.as_str(), e)).collect();
    assert_eq!(one.len(), two.len());
    for whole in &one {
        let RankBytes::Whole(full) = &whole.bytes else {
            panic!("{}: a stage of one card cuts nothing", whole.name);
        };
        let cut = by_name[whole.name.as_str()];
        let split = plan.split_of(&whole.name).unwrap();
        let (rows, cols) = rows_cols(&whole.shape);
        let element = full.len() / (rows * cols);
        let slices: Vec<Vec<u8>> = (0..2).map(|r| cut.bytes.of(r).unwrap().to_vec()).collect();
        assert_eq!(
            &assemble(&slices, (rows, cols), element, split, parts_of(&whole.name)),
            full,
            "layer {layer} {}",
            whole.name
        );
    }
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn a_kda_layer_with_a_dense_mlp_assembles_from_two_cards() {
    check_layer(0);
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn a_kda_layer_with_experts_assembles_from_two_cards() {
    check_layer(5);
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn a_sparse_mla_layer_assembles_from_two_cards() {
    check_layer(3);
}

/// The final norm and the LM head of the checkpoint (0.65 GB from one shard file) cut for one card
/// and for two: the slices of the two are the tensors of one card, and a rank holds half the head.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint (reads the 0.65 GB head)"]
fn the_real_lm_head_assembles_from_two_cards() {
    let model = checkpoint();
    let cfg = ModelConfig::from_model_dir(&model).unwrap();
    let store = RawSafetensorsStore::open(&model).unwrap();
    let head_entries = |width: usize| {
        let plan = LayerPlan::head(&cfg, &GlmTpDims::new(&cfg, width).unwrap()).unwrap();
        let mut entries = Vec::new();
        for phase in [Phase::Whole, Phase::Sliced] {
            entries.extend(prepare_glm5_head_entries(&store, &plan, phase).unwrap());
        }
        (entries, plan)
    };
    let (one, _) = head_entries(1);
    let (two, plan) = head_entries(2);
    let by_name: HashMap<&str, &CutEntry> = two.iter().map(|e| (e.name.as_str(), e)).collect();
    let mut names: Vec<&str> = one.iter().map(|e| e.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        ["lm_head.weight", "lm_head.weight_scale_inv", "norm.weight"]
    );
    for whole in &one {
        let RankBytes::Whole(full) = &whole.bytes else {
            panic!("{}: a stage of one card cuts nothing", whole.name);
        };
        let cut = by_name[whole.name.as_str()];
        let split = plan.split_of(&whole.name).unwrap();
        let (rows, cols) = rows_cols(&whole.shape);
        let element = full.len() / (rows * cols);
        let slices: Vec<Vec<u8>> = (0..2).map(|r| cut.bytes.of(r).unwrap().to_vec()).collect();
        assert_eq!(
            &assemble(&slices, (rows, cols), element, split, 1),
            full,
            "{}",
            whole.name
        );
        let expected_rank_bytes = if split == TpSplit::Rows {
            full.len() / 2
        } else {
            full.len()
        };
        assert_eq!(cut.bytes.nbytes(), expected_rank_bytes, "{}", whole.name);
    }
}

/// Experts 0..4 of layer 5 cut for two cards. The first four experts are enough: every expert
/// goes through the same code, and a whole layer is 2 GiB of reads from the checkpoint disk.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn real_experts_and_their_scale_planes_assemble_from_two_cards() {
    const EXPERTS: usize = 4;
    let model = checkpoint();
    let cfg = ModelConfig::from_model_dir(&model).unwrap();
    let store = RawSafetensorsStore::open(&model).unwrap();
    let payload = |tp: usize| {
        prepare_moe_or_dense_mlp(
            &store,
            &format!("{GLM5_TEXT_PREFIX}.layers.5.mlp"),
            "layers.5.mlp",
            EXPERTS,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            tp,
            packer_threads(),
            GLM_EXPERT_SCALES,
        )
        .unwrap()
    };
    // Per matrix and rank the codes and the scale planes of all chunks, one after the other.
    let gather = |payload: &PreparedMoePayload, w13: bool, scales: bool, rank: usize| {
        let PreparedMoePayload::Nvfp4 { chunks, .. } = payload else {
            panic!("GLM experts are NVFP4");
        };
        chunks
            .iter()
            .flat_map(|c| match (w13, scales) {
                (true, false) => &c.w13_c[rank],
                (true, true) => &c.w13_s[rank],
                (false, false) => &c.w2_c[rank],
                (false, true) => &c.w2_s[rank],
            })
            .copied()
            .collect::<Vec<u8>>()
    };
    let (one, two) = (payload(1), payload(2));
    let (hidden, inter) = (cfg.hidden_size, cfg.moe_intermediate_size);
    for (w13, name) in [(true, ".w13."), (false, ".w2.")] {
        // Codes: `[E][rows][cols / 2]` bytes.
        let (rows, cols) = if w13 {
            (2 * inter, hidden / 2)
        } else {
            (hidden, inter / 2)
        };
        let split = if w13 { TpSplit::Rows } else { TpSplit::Cols };
        let full = gather(&one, w13, false, 0);
        let slices: Vec<Vec<u8>> = (0..2).map(|r| gather(&two, w13, false, r)).collect();
        let parts = if w13 { 2 * EXPERTS } else { 1 };
        assert_eq!(
            assemble(&slices, (EXPERTS * rows, cols), 1, split, parts),
            full,
            "codes {name}"
        );
        // Scale planes: compare what they decode to.
        let (rows_one, groups_one) = expert_raster(name, hidden, inter);
        let (rows_local, groups_local) = expert_raster(name, hidden, inter / 2);
        let reference =
            decode_scale_planes(&gather(&one, w13, true, 0), EXPERTS, rows_one, groups_one)
                .unwrap();
        let decoded: Vec<Vec<u8>> = (0..2)
            .map(|r| {
                decode_scale_planes(
                    &gather(&two, w13, true, r),
                    EXPERTS,
                    rows_local,
                    groups_local,
                )
                .unwrap()
            })
            .collect();
        assert_eq!(
            assemble(&decoded, (EXPERTS * rows_one, groups_one), 1, split, parts),
            reference,
            "decoded scales {name}"
        );
    }
}

/// Packs one real layer as a stage of two cards and reports the time and the bytes, the numbers
/// the pack time and disk extrapolation of a whole model rests on. Not a whole pack: layer 43 is
/// the last sparse-MLA layer, layer 44 the last layer (with the final norm and the LM head).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR and writes about 6 GiB under the temp dir"]
fn one_layer_stages_of_two_cards_are_packed_and_timed() {
    let model = checkpoint();
    for stage in [1usize, 2] {
        let out =
            std::env::temp_dir().join(format!("glm5-real-cut-{}-{stage}", std::process::id()));
        let opts = Glm5PackOptions {
            tp: 2,
            pp_size: 3,
            pp_stage: stage,
            layer_split: Some("43,1,1".to_string()),
            checksum: true,
        };
        // About 6 GiB: removed also when an assertion below fails.
        let _packed = RemovedAtEnd(out.clone());
        let started = Instant::now();
        let summary = pack_glm5_stage(&model, &out, &opts).unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let rank_files: Vec<u64> = (0..2)
            .map(|r| {
                std::fs::metadata(out.join(format!("rank{r}.1cw")))
                    .unwrap()
                    .len()
            })
            .collect();
        println!(
            "STAGE {stage}: {seconds:.1} s, disk {} bytes, rank files {rank_files:?}",
            summary.total_disk_bytes
        );
        for rank in 0..2 {
            OnecwFile::open(&out.join(format!("rank{rank}.1cw"))).unwrap();
        }
    }
}

/// Removes the directory when dropped.
struct RemovedAtEnd(std::path::PathBuf);

impl Drop for RemovedAtEnd {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
