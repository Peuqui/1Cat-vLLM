// SPDX-License-Identifier: Apache-2.0
// The GLM-5.3-Flash drafter through the one packer entry (`onecat pack --dflash2-dir`): the
// result is the pack `pack_glm5_drafter` writes, and a call with a drafter makes that pack only.

use std::fs;
use std::path::Path;

use serde_json::json;

use super::m8_tests::{HIDDEN, write_drafter};
use super::tests::{TmpGuard, bf16, decode_i32, write_st};
use crate::auto_pack::{HfPackOptions, pack_hf_safetensors_with_options};
use crate::dflash2_int8::{M8_META_TENSOR, M8Meta};
use crate::onecw_writer::OnecwFile;
use crate::pack_glm5_drafter::pack_glm5_drafter;

const VOCAB: usize = 16;
const EMBEDDING: &str = "model.language_model.embed_tokens.weight";

/// A GLM-5.3-Flash checkpoint of two layers that holds only what the drafter pack reads: the
/// config and the embedding table.
fn write_glm_model(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let cfg = json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "hidden_size": HIDDEN,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "deepseek_sparse_attention"],
        "mlp_layer_types": ["dense", "sparse"],
        "n_routed_experts": 4,
        "moe_intermediate_size": 8,
        "num_attention_heads": 2,
        "qk_nope_head_dim": 16,
        "v_head_dim": 16,
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let table: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|i| (i % 97) as f32 / 50.0 - 1.0)
        .collect();
    write_st(
        &dir.join("model.safetensors"),
        &[(EMBEDDING, "BF16", vec![VOCAB, HIDDEN], bf16(&table))],
    );
}

fn opts(drafter: &Path) -> HfPackOptions {
    HfPackOptions {
        tp_size: 1,
        dflash2_dir: Some(drafter.to_path_buf()),
        ..HfPackOptions::default()
    }
}

#[test]
fn the_pack_entry_with_a_glm_drafter_writes_the_pack_of_pack_glm5_drafter() {
    let tmp = TmpGuard::new("glm_cli");
    let (model, drafter) = (tmp.0.join("model"), tmp.0.join("drafter"));
    write_glm_model(&model);
    write_drafter(&drafter);
    let by_function = tmp.0.join("by_function");
    pack_glm5_drafter(&drafter, &model, &by_function, 1).unwrap();
    let by_entry = tmp.0.join("by_entry");
    let summary = pack_hf_safetensors_with_options(&model, &by_entry, &opts(&drafter)).unwrap();

    assert!(summary.has_dflash2);
    let (want, got) = (
        fs::read(by_function.join("rank0.1cw")).unwrap(),
        fs::read(by_entry.join("rank0.1cw")).unwrap(),
    );
    assert!(got == want, "the entry's pack differs from the function's");
    assert_eq!(summary.total_disk_bytes, got.len() as u64);
    // The pack is the drafter's alone: no stage tensor next to it.
    let pack = OnecwFile::open(&by_entry.join("rank0.1cw")).unwrap();
    assert!(pack.tensor(onecat_plan::GLM5_DRAFTER_EMBEDDING).is_some());
    assert!(pack.tensor("embed_tokens.weight").is_none());
    assert!(!by_entry.join("stage_info.json").exists());
}

#[test]
fn draft_sequences_set_the_rows_the_glm_drafter_pack_serves() {
    let tmp = TmpGuard::new("glm_cli_rows");
    let (model, drafter) = (tmp.0.join("model"), tmp.0.join("drafter"));
    write_glm_model(&model);
    write_drafter(&drafter);
    let rows_of = |sequences: Option<usize>| {
        let out = tmp.0.join(format!("out_{sequences:?}"));
        let options = HfPackOptions {
            draft_sequences: sequences,
            ..opts(&drafter)
        };
        pack_hf_safetensors_with_options(&model, &out, &options).unwrap();
        let pack = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
        let meta = decode_i32(&pack.read_tensor_bytes(M8_META_TENSOR).unwrap().unwrap());
        M8Meta::decode(&meta).unwrap().max_draft_rows
    };
    // The drafter's block is 8 rows; one sequence is the default.
    assert_eq!(rows_of(None), 8);
    assert_eq!(rows_of(Some(1)), 8);
    assert_eq!(rows_of(Some(3)), 24);
}

#[test]
fn a_glm_drafter_call_is_refused_when_it_names_a_stage_or_the_family_is_not_glm() {
    let tmp = TmpGuard::new("glm_cli_refusals");
    let (model, drafter) = (tmp.0.join("model"), tmp.0.join("drafter"));
    write_glm_model(&model);
    write_drafter(&drafter);
    let out = tmp.0.join("out");
    for staged in [
        HfPackOptions {
            pp_size: 5,
            pp_stage: 4,
            ..opts(&drafter)
        },
        HfPackOptions {
            layer_split: Some("1,1".to_string()),
            ..opts(&drafter)
        },
    ] {
        let err = pack_hf_safetensors_with_options(&model, &out, &staged)
            .unwrap_err()
            .to_string();
        assert!(err.contains("a pack of its own"), "{err}");
    }
    let err = pack_hf_safetensors_with_options(
        &model,
        &out,
        &HfPackOptions {
            tp_size: 4,
            ..opts(&drafter)
        },
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("--tp 1"), "{err}");

    // Another family has no sequence count to set.
    let other = tmp.0.join("other");
    fs::create_dir_all(&other).unwrap();
    fs::write(
        other.join("config.json"),
        json!({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}).to_string(),
    )
    .unwrap();
    let err = pack_hf_safetensors_with_options(
        &other,
        &out,
        &HfPackOptions {
            draft_sequences: Some(2),
            ..HfPackOptions::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("GLM-5.3-Flash drafter only"), "{err}");
}

/// The cache entry of the last stage of a GLM run holds the drafter where the plan looks for it,
/// and it is the pack `pack_glm5_drafter` writes. The stage is one layer of a 45-stage split, to
/// keep the real-data run small.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM_DFLASH2_PACK_DIR (the drafter pack to compare with) and GLM_PACK_CACHE_DIR (a folder on a disk with 170 GB free, the cache wants room for the whole model; the run writes about 8 GB and leaves them there)"]
fn the_cache_entry_of_the_last_stage_holds_the_drafter_pack() {
    use onecat_plan::{ModelFamily, locate_draft_dir, test_env};

    let model = test_env::require_path("GLM_CHECKPOINT_DIR").unwrap();
    let drafter = test_env::require_path("GLM_DFLASH2_DRAFTER_DIR").unwrap();
    let want = test_env::require_path("GLM_DFLASH2_PACK_DIR").unwrap();
    let cache = test_env::require_path("GLM_PACK_CACHE_DIR").unwrap();
    let options = HfPackOptions {
        tp_size: 1,
        pp_size: 45,
        pp_stage: 44,
        ..opts(&drafter)
    };
    let entry = crate::auto_pack::resolve_or_prepare_pack_dir_with_options(
        &model,
        None,
        Some(&cache),
        &options,
    )
    .unwrap();
    let found = locate_draft_dir(ModelFamily::Glm5Next, &entry).expect("the plan finds no drafter");
    assert!(
        fs::read(found.join("rank0.1cw")).unwrap() == fs::read(want.join("rank0.1cw")).unwrap(),
        "the entry's drafter pack differs from the drafter pack to compare with"
    );
    assert!(
        entry.join("rank0.1cw").is_file(),
        "the entry holds no stage pack"
    );
}
