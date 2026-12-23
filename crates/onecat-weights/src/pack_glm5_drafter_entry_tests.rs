// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The GLM-5.3-Flash drafter through the packer entry of every family (`onecat pack
// --dflash2-dir`) and through the auto-pack of a run, on the small checkpoint.

use std::fs;
use std::path::{Path, PathBuf};

use onecat_plan::{ModelFamily, locate_draft_dir};
use serde_json::{Value, json};

use super::pack_glm5_drafter;
use crate::auto_pack::{
    HfPackOptions, pack_hf_safetensors_with_options, resolve_or_prepare_pack_dir_with_options,
};
use crate::onecw_writer::OnecwFile;
use crate::tiny_glm_checkpoint_tests::{HIDDEN, TinyGlm};

const LAYERS: usize = 2;
const INTER: usize = 512;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const TAPS: usize = 5;

/// Element `index` of the tensor `tag`: distinct for neighbouring elements and tensors, and
/// exactly representable in BF16 and FP16, so a slice put in the wrong place is seen.
fn value(tag: usize, index: usize) -> f32 {
    let mixed = (index as u64 + 1)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(tag as u64 * 40_503);
    (mixed % 2001) as f32 / 1000.0 - 1.0
}

fn bf16_of(tag: usize, count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|i| ((value(tag, i).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let header = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    fs::write(path, file).unwrap();
}

/// A drafter checkpoint of the real one's structure (every tensor the packer reads, a selector,
/// KV heads that divide by two) at the hidden width of `TinyGlm`.
fn write_tiny_drafter(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let config = json!({
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": LAYERS, "hidden_size": HIDDEN, "intermediate_size": INTER,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
        "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 8, "sliding_window": 2048,
        "is_causal": false, "rope_parameters": {"rope_theta": 10_000_000.0},
        "dflash_config": {"target_layer_ids": [5, 14, 24, 33, 42], "mask_token_id": 255}
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>| {
        let count = shape.iter().product();
        let bytes = bf16_of(tensors.len() + 1, count);
        tensors.push((name, shape, bytes));
    };
    add("model.fc.weight".into(), vec![HIDDEN, TAPS * HIDDEN]);
    add("model.hidden_norm.weight".into(), vec![HIDDEN]);
    add("model.norm.weight".into(), vec![HIDDEN]);
    add(
        "model.candidate_selector.hidden_projection.weight".into(),
        vec![16, HIDDEN],
    );
    for codebook in ["predecessor_codebook", "successor_codebook"] {
        add(format!("model.candidate_selector.{codebook}"), vec![64, 16]);
    }
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    for layer in 0..LAYERS {
        let at = |rel: &str| format!("model.layers.{layer}.{rel}");
        for norm in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            add(at(norm), vec![HIDDEN]);
        }
        for norm in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
            add(at(norm), vec![HEAD_DIM]);
        }
        for conv in ["attention_conv", "mlp_conv"] {
            add(at(&format!("{conv}.base_kernel")), vec![2, 2, HIDDEN]);
            add(
                at(&format!("{conv}.kernel_projection.weight")),
                vec![16, HIDDEN],
            );
        }
        add(at("self_attn.q_proj.weight"), vec![q, HIDDEN]);
        add(at("self_attn.k_proj.weight"), vec![kv, HIDDEN]);
        add(at("self_attn.v_proj.weight"), vec![kv, HIDDEN]);
        add(at("self_attn.o_proj.weight"), vec![HIDDEN, q]);
        add(at("mlp.gate_proj.weight"), vec![INTER, HIDDEN]);
        add(at("mlp.up_proj.weight"), vec![INTER, HIDDEN]);
        add(at("mlp.down_proj.weight"), vec![HIDDEN, INTER]);
    }
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("glm5-drafter-cut-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The small checkpoint, its drafter and a folder for what a test packs.
struct Sources {
    target: TinyGlm,
    root: PathBuf,
}

impl Sources {
    fn write(tag: &str) -> Self {
        let root = scratch(tag);
        write_tiny_drafter(&root.join("drafter"));
        Self {
            target: TinyGlm::write(tag),
            root,
        }
    }

    fn options(&self, pp_size: usize, pp_stage: usize) -> HfPackOptions {
        HfPackOptions {
            tp_size: 1,
            pp_size,
            pp_stage,
            dflash2_dir: Some(self.root.join("drafter")),
            ..HfPackOptions::default()
        }
    }

    fn auto_pack(&self, options: &HfPackOptions) -> PathBuf {
        let cache = self.root.join("cache");
        resolve_or_prepare_pack_dir_with_options(self.target.dir(), None, Some(&cache), options)
            .unwrap()
    }
}

impl Drop for Sources {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn rank_file(dir: &Path) -> Vec<u8> {
    fs::read(dir.join("rank0.1cw")).unwrap()
}

#[test]
fn a_call_with_a_drafter_makes_the_drafter_pack_and_no_stage() {
    let sources = Sources::write("entry-same");
    let direct = sources.root.join("direct");
    let entry = sources.root.join("entry");
    let drafter = sources.root.join("drafter");
    pack_glm5_drafter(&drafter, sources.target.dir(), &direct).unwrap();
    let summary =
        pack_hf_safetensors_with_options(sources.target.dir(), &entry, &sources.options(1, 0))
            .unwrap();

    let file = rank_file(&entry);
    assert!(file == rank_file(&direct));
    assert!(summary.has_dflash2);
    assert_eq!((summary.tp_size, summary.pp_size), (1, 1));
    assert_eq!(summary.total_disk_bytes, file.len() as u64);
    let pack = OnecwFile::open(&entry.join("rank0.1cw")).unwrap();
    assert_eq!(summary.arena_bytes, pack.manifest().arena_bytes);
    assert!(pack.tensor("embed_tokens.weight").is_none());
}

#[test]
fn a_drafter_call_that_names_a_stage_is_refused_before_a_file_is_made() {
    let sources = Sources::write("entry-stage");
    let out = sources.root.join("out");
    let split = HfPackOptions {
        layer_split: Some("4".to_string()),
        ..sources.options(1, 0)
    };
    let stage_only = sources.options(1, 1);
    for options in [sources.options(2, 0), stage_only, split] {
        let err = pack_hf_safetensors_with_options(sources.target.dir(), &out, &options)
            .unwrap_err()
            .to_string();
        assert!(err.contains("a pack of its own"), "{err}");
    }
    assert!(!out.exists());
}

#[test]
fn the_auto_pack_puts_the_drafter_into_the_entry_of_the_last_stage() {
    let sources = Sources::write("entry-auto");
    let first = sources.auto_pack(&sources.options(2, 0));
    let last = sources.auto_pack(&sources.options(2, 1));

    assert!(!first.join("dflash2").exists());
    let sidecar = last.join("dflash2");
    // The plan finds it there.
    assert!(locate_draft_dir(ModelFamily::Glm5Next, &first).is_none());
    assert_eq!(
        locate_draft_dir(ModelFamily::Glm5Next, &last),
        Some(sidecar.clone())
    );
    let direct = sources.root.join("direct");
    let drafter = sources.root.join("drafter");
    pack_glm5_drafter(&drafter, sources.target.dir(), &direct).unwrap();
    assert!(rank_file(&sidecar) == rank_file(&direct));

    // The stages are the ones a run without a drafter packs, in entries of their own.
    for (entry, stage) in [(&first, 0), (&last, 1)] {
        let plain = sources.auto_pack(&HfPackOptions {
            dflash2_dir: None,
            ..sources.options(2, stage)
        });
        assert_ne!(&plain, entry);
        assert!(rank_file(&plain) == rank_file(entry));
        assert!(!plain.join("dflash2").exists());
    }
}

#[test]
fn a_model_on_one_stage_gets_its_drafter_and_a_second_run_reuses_both() {
    let sources = Sources::write("entry-one");
    let options = sources.options(1, 0);
    let entry = sources.auto_pack(&options);
    let sidecar = entry.join("dflash2").join("rank0.1cw");
    assert!(entry.join("rank0.1cw").is_file());
    let written = fs::metadata(&sidecar).unwrap().modified().unwrap();
    assert_eq!(sources.auto_pack(&options), entry);
    assert_eq!(fs::metadata(&sidecar).unwrap().modified().unwrap(), written);
}

#[test]
fn an_embedding_value_outside_fp16_is_refused() {
    let sources = Sources::write("entry-inf");
    let key = "model.language_model.embed_tokens.weight";
    // 65536 is finite in BF16 (0x4780) and above the largest FP16 value, 65504.
    let mut table = vec![0u8; 4 * HIDDEN * 2];
    table[..2].copy_from_slice(&0x4780u16.to_le_bytes());
    write_safetensors(
        &sources.target.dir().join("model.safetensors"),
        &[(key.to_string(), vec![4, HIDDEN], table)],
    );
    let drafter = sources.root.join("drafter");
    let err = pack_glm5_drafter(&drafter, sources.target.dir(), &sources.root.join("out"))
        .expect_err("an infinite embedding was packed")
        .to_string();
    assert!(err.contains(key), "{err}");
}
