// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The cross-check of the packer against the plan's tensor list.

use onecat_plan::{GlmTpDims, ModelConfig};

use super::*;
use crate::glm_tp_cut::RankBytes;
use crate::tiny_glm_checkpoint_tests::TinyGlm;

fn plan(tag: &str, width: usize, layer: usize) -> (LayerPlan, TinyGlm) {
    let model = TinyGlm::write(&format!("plan-{tag}"));
    let cfg = ModelConfig::from_model_dir(model.dir()).unwrap();
    let plan = LayerPlan::new(&cfg, &GlmTpDims::new(&cfg, width).unwrap(), layer).unwrap();
    (plan, model)
}

/// Entries holding exactly what `phase` should have written, from the list itself.
fn listed(plan: &LayerPlan, phase: Phase) -> Vec<CutEntry> {
    let experts = plan.experts_prefix();
    plan.tensors
        .values()
        .filter(|t| !t.name.starts_with(&experts) && plan.in_phase(t.split, phase))
        .map(|t| CutEntry {
            name: t.name.clone(),
            dtype: "uint8",
            layout: "row_major",
            shape: vec![t.nbytes as i64],
            bytes: RankBytes::Whole(vec![0; t.nbytes as usize]),
        })
        .collect()
}

#[test]
fn a_stage_of_two_writes_its_whole_tensors_first_and_cuts_after() {
    let (plan, _model) = plan("phases", 2, 0);
    let whole = listed(&plan, Phase::Whole);
    let sliced = listed(&plan, Phase::Sliced);
    assert!(
        whole
            .iter()
            .any(|e| e.name.ends_with("input_layernorm.weight"))
    );
    assert!(
        sliced
            .iter()
            .any(|e| e.name.ends_with("in_proj_qkv.weight"))
    );
    plan.check_prepared(&whole, Phase::Whole).unwrap();
    plan.check_prepared(&sliced, Phase::Sliced).unwrap();
    // The file holds them in that order: every whole tensor of the layer before every cut one.
    let (_, model) = self::plan("order", 2, 0);
    let out = model.dir().join("pack");
    let opts = crate::pack_glm5::Glm5PackOptions {
        tp: 2,
        ..crate::pack_glm5::Glm5PackOptions::default()
    };
    crate::pack_glm5::pack_glm5_stage(model.dir(), &out, &opts).unwrap();
    let file = crate::onecw_writer::OnecwFile::open(&out.join("rank1.1cw")).unwrap();
    let offset = |entry: &CutEntry| file.tensor(&entry.name).unwrap().offset;
    assert!(
        whole.iter().map(offset).max() < sliced.iter().map(offset).min(),
        "a cut tensor of layer 0 is written before a whole one"
    );
    // A stage of one card holds everything whole: nothing is left for the second pass.
    let (single, _model) = self::plan("single", 1, 0);
    assert!(listed(&single, Phase::Sliced).is_empty());
}

#[test]
fn a_missing_extra_or_resized_tensor_is_an_error() {
    let (plan, _model) = plan("mismatch", 2, 3);
    let mut entries = listed(&plan, Phase::Sliced);
    plan.check_prepared(&entries, Phase::Sliced).unwrap();

    let dropped = entries.pop().unwrap();
    assert!(
        plan.check_prepared(&entries, Phase::Sliced).is_err(),
        "missing"
    );

    entries.push(CutEntry {
        bytes: RankBytes::Whole(vec![0; dropped.bytes.nbytes() + 1]),
        ..dropped
    });
    assert!(
        plan.check_prepared(&entries, Phase::Sliced).is_err(),
        "resized"
    );

    let mut extra = listed(&plan, Phase::Sliced);
    extra.push(CutEntry {
        name: "layers.3.self_attn.not_in_the_list".to_string(),
        dtype: "uint8",
        layout: "row_major",
        shape: vec![1],
        bytes: RankBytes::Whole(vec![0]),
    });
    assert!(plan.check_prepared(&extra, Phase::Sliced).is_err(), "extra");
}

/// The routed experts are checked by their bytes per rank: the experts of layer 1 prepared for one
/// card pass the list of a one-card stage and fail the list of a stage of two, and the other way
/// round.
#[test]
fn experts_prepared_for_another_width_are_an_error() {
    let (single, model) = plan("experts-1", 1, 1);
    let (wide, _wide_model) = plan("experts-2", 2, 1);
    let cfg = ModelConfig::from_model_dir(model.dir()).unwrap();
    let store = crate::st_reader::RawSafetensorsStore::open(model.dir()).unwrap();
    let payload = |tp: usize| {
        crate::pack_qwen4::pack_qwen4_moe::prepare_moe_or_dense_mlp(
            &store,
            &format!("{}.layers.1.mlp", crate::pack_glm5::GLM5_TEXT_PREFIX),
            "layers.1.mlp",
            cfg.num_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            tp,
            1,
            onecat_plan::GLM_EXPERT_SCALES,
        )
        .unwrap()
    };
    let (whole, halves) = (payload(1), payload(2));
    single.check_experts(&whole).unwrap();
    wide.check_experts(&halves).unwrap();
    let err = wide.check_experts(&whole).unwrap_err().to_string();
    assert!(err.contains("layers.1.mlp.experts."), "{err}");
    assert!(single.check_experts(&halves).is_err());
}

#[test]
fn a_tensor_the_list_does_not_name_has_no_split() {
    let (plan, _model) = plan("unknown", 2, 0);
    let err = plan
        .split_of("layers.0.self_attn.mystery.weight")
        .unwrap_err();
    assert!(err.to_string().contains("mystery"), "{err}");
}
