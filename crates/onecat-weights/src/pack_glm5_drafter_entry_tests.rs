// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The GLM-5.3-Flash drafter through the packer entry of every family (`onecat pack
// --dflash2-dir`) and through the auto-pack of a run, on the small checkpoint.

use std::fs;
use std::path::{Path, PathBuf};

use onecat_plan::{GLM5_DRAFTER_EMBEDDING, GLM5_DRAFTER_SIDECAR};

use super::cut_tests::{TinyDrafter, scratch, write_drafter, write_tiny_drafter};
use super::pack_glm5_drafter;
use crate::auto_pack::{
    HfPackOptions, entry_weight_bytes, pack_hf_safetensors_with_options,
    resolve_or_prepare_pack_dir_with_options,
};
use crate::cache::{PackCache, PackCacheKey, pack_tag};
use crate::format::ONECW_VERSION;
use crate::onecw_writer::OnecwFile;
use crate::tiny_glm_checkpoint_tests::{HIDDEN, TinyGlm};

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

    fn options(&self, tp_size: usize, pp_size: usize, pp_stage: usize) -> HfPackOptions {
        HfPackOptions {
            tp_size,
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

fn rank_files(dir: &Path, width: usize) -> Vec<Vec<u8>> {
    (0..width)
        .map(|rank| fs::read(dir.join(format!("rank{rank}.1cw"))).unwrap())
        .collect()
}

#[test]
fn a_call_with_a_drafter_makes_the_drafter_pack_and_no_stage() {
    let sources = Sources::write("entry-same");
    for width in [1, 2] {
        let direct = sources.root.join(format!("direct{width}"));
        let entry = sources.root.join(format!("entry{width}"));
        let drafter = sources.root.join("drafter");
        pack_glm5_drafter(&drafter, sources.target.dir(), &direct, width).unwrap();
        let summary = pack_hf_safetensors_with_options(
            sources.target.dir(),
            &entry,
            &sources.options(width, 1, 0),
        )
        .unwrap();

        let files = rank_files(&entry, width);
        assert!(files == rank_files(&direct, width), "width {width}");
        assert!(summary.has_dflash2);
        assert_eq!((summary.tp_size, summary.pp_size), (width, 1));
        let bytes: usize = files.iter().map(Vec::len).sum();
        assert_eq!(summary.total_disk_bytes, bytes as u64);
        let pack = OnecwFile::open(&entry.join("rank0.1cw")).unwrap();
        assert_eq!(summary.arena_bytes, pack.manifest().arena_bytes);
        assert!(pack.tensor("embed_tokens.weight").is_none());
    }
}

#[test]
fn a_drafter_call_that_names_a_stage_is_refused_before_a_file_is_made() {
    let sources = Sources::write("entry-stage");
    let out = sources.root.join("out");
    let split = HfPackOptions {
        layer_split: Some("4".to_string()),
        ..sources.options(1, 1, 0)
    };
    let stage_only = sources.options(1, 1, 1);
    for options in [sources.options(1, 2, 0), stage_only, split] {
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
    let first = sources.auto_pack(&sources.options(1, 2, 0));
    let last = sources.auto_pack(&sources.options(2, 2, 1));

    assert!(!first.join(GLM5_DRAFTER_SIDECAR).exists());
    let sidecar = last.join(GLM5_DRAFTER_SIDECAR);
    assert!(
        sidecar.join("rank0.1cw").is_file(),
        "no drafter in the entry"
    );
    // Cut for the cards of the last stage, by the same packer.
    let direct = sources.root.join("direct");
    let drafter = sources.root.join("drafter");
    pack_glm5_drafter(&drafter, sources.target.dir(), &direct, 2).unwrap();
    assert!(rank_files(&sidecar, 2) == rank_files(&direct, 2));

    // The stage itself is the one a run without a drafter packs.
    let plain = sources.auto_pack(&HfPackOptions {
        dflash2_dir: None,
        ..sources.options(2, 2, 1)
    });
    assert!(rank_files(&plain, 2) == rank_files(&last, 2));
    assert!(!plain.join("dflash2").exists());
}

#[test]
fn a_model_on_one_stage_gets_its_drafter_and_a_second_run_reuses_both() {
    let sources = Sources::write("entry-one");
    let options = sources.options(1, 1, 0);
    let entry = sources.auto_pack(&options);
    let sidecar = entry.join("dflash2").join("rank0.1cw");
    assert!(entry.join("rank0.1cw").is_file());
    // The drafter's copy of the embedding is the table the first stage holds, bit for bit.
    let table = |file: &Path, name: &str| {
        let pack = OnecwFile::open(file).unwrap();
        pack.read_tensor_bytes(name).unwrap().unwrap()
    };
    assert!(
        table(&sidecar, GLM5_DRAFTER_EMBEDDING)
            == table(&entry.join("rank0.1cw"), "embed_tokens.weight")
    );
    let written = fs::metadata(&sidecar).unwrap().modified().unwrap();
    assert_eq!(sources.auto_pack(&options), entry);
    assert_eq!(fs::metadata(&sidecar).unwrap().modified().unwrap(), written);
}

#[test]
fn the_drafter_changes_the_cache_entry_of_the_last_stage_only() {
    let sources = Sources::write("entry-key");
    let with = |stage| sources.options(1, 2, stage);
    let without = |stage| HfPackOptions {
        dflash2_dir: None,
        ..with(stage)
    };
    assert_eq!(sources.auto_pack(&with(0)), sources.auto_pack(&without(0)));
    assert_ne!(sources.auto_pack(&with(1)), sources.auto_pack(&without(1)));
}

/// A GLM entry has a name of its own, which carries the version of what the GLM packers write.
#[test]
fn a_glm_cache_entry_is_not_named_like_a_generic_safetensors_entry() {
    let sources = Sources::write("entry-tag");
    let entry = sources.auto_pack(&sources.options(1, 1, 0));
    let generic = PackCacheKey {
        model_path: fs::canonicalize(sources.target.dir()).unwrap(),
        tp_size: 1,
        pp_size: 1,
        pp_stage: 0,
        quant_tag: pack_tag("auto_v2_st", &sources.options(1, 1, 0)).unwrap(),
        format_version: ONECW_VERSION,
    };
    let name = entry.file_name().unwrap().to_str().unwrap();
    assert_ne!(name, generic.fingerprint_hex().unwrap());
}

/// An entry packed before the packer wrote the vision tower and its record in `stage_info.json`
/// (tag `auto_glm5_v1`) is not taken for this one: a load with vision would refuse it.
#[test]
fn a_glm_cache_entry_of_before_the_vision_tower_is_packed_again() {
    let sources = Sources::write("entry-v1");
    let entry = sources.auto_pack(&sources.options(1, 1, 0));
    let before = PackCacheKey {
        model_path: fs::canonicalize(sources.target.dir()).unwrap(),
        tp_size: 1,
        pp_size: 1,
        pp_stage: 0,
        quant_tag: pack_tag("auto_glm5_v1", &sources.options(1, 1, 0)).unwrap(),
        format_version: ONECW_VERSION,
    };
    let name = entry.file_name().unwrap().to_str().unwrap();
    assert_ne!(name, before.fingerprint_hex().unwrap());
}

/// The space asked for an entry is what its stage's rank files hold, plus the drafter's on the
/// last stage: not the whole checkpoint for every stage.
#[test]
fn the_space_of_an_entry_is_that_of_its_own_stage() {
    let sources = Sources::write("entry-space");
    let arena = |dir: &Path| -> u64 {
        (0..2)
            .map(|rank| {
                let file = OnecwFile::open(&dir.join(format!("rank{rank}.1cw"))).unwrap();
                file.manifest().arena_bytes
            })
            .sum()
    };
    for stage in 0..2 {
        let options = sources.options(2, 2, stage);
        let entry = sources.auto_pack(&options);
        let drafter = if stage == 1 {
            arena(&entry.join(GLM5_DRAFTER_SIDECAR))
        } else {
            0
        };
        let asked = entry_weight_bytes(sources.target.dir(), &options).unwrap();
        assert_eq!(asked, arena(&entry) + drafter, "stage {stage}");
    }
}

/// The call of the other families writes model and drafter into one folder. This one writes the
/// drafter alone, so a folder that holds a stage is refused and stays as it was.
#[test]
fn a_drafter_pack_into_the_folder_of_a_stage_pack_is_refused() {
    let sources = Sources::write("entry-over");
    let out = sources.root.join("stage");
    let stage_options = HfPackOptions {
        dflash2_dir: None,
        ..sources.options(1, 1, 0)
    };
    pack_hf_safetensors_with_options(sources.target.dir(), &out, &stage_options).unwrap();
    let files = || ["rank0.1cw", "stage_info.json"].map(|name| fs::read(out.join(name)).unwrap());
    let before = files();
    let error =
        pack_hf_safetensors_with_options(sources.target.dir(), &out, &sources.options(1, 1, 0))
            .unwrap_err()
            .to_string();
    assert!(error.contains("holds a stage pack"), "{error}");
    assert!(files() == before);
    assert!(!out.join(".packing").exists());
}

/// An embedding value that is not finite in FP16 is refused by the stage that holds the table
/// and by the drafter pack that copies it, and neither leaves a rank file.
#[test]
fn an_embedding_outside_fp16_is_refused_by_the_stage_and_the_drafter() {
    let sources = Sources::write("entry-inf");
    sources.target.poison_embedding();
    let stage = sources.root.join("stage");
    let stage_options = HfPackOptions {
        dflash2_dir: None,
        ..sources.options(1, 1, 0)
    };
    let drafter_pack = sources.root.join("drafter-pack");
    let errors = [
        pack_hf_safetensors_with_options(sources.target.dir(), &stage, &stage_options),
        pack_glm5_drafter(
            &sources.root.join("drafter"),
            sources.target.dir(),
            &drafter_pack,
            1,
        ),
    ];
    for result in errors {
        let error = format!("{:#}", result.unwrap_err());
        assert!(
            error.contains("not finite or exceeds the FP16 range"),
            "{error}"
        );
    }
    assert!(!stage.join("rank0.1cw").exists() && !drafter_pack.join("rank0.1cw").exists());
}

/// A drafter that does not fit the model is refused before the stage beside it is packed: the
/// stage of a real checkpoint takes long, and its entry would be thrown away. The auto-pack learns
/// this from the space check, which it asks before it packs anything.
#[test]
fn a_drafter_that_does_not_fit_the_model_is_refused_before_a_file_is_made() {
    let sources = Sources::write("entry-misfit");
    let config = sources.root.join("drafter").join("config.json");
    let narrow = fs::read_to_string(&config).unwrap().replace(
        &format!("\"hidden_size\":{HIDDEN}"),
        &format!("\"hidden_size\":{}", HIDDEN / 2),
    );
    fs::write(&config, narrow).unwrap();
    let cache = sources.root.join("cache");
    let out = sources.root.join("out");
    let options = sources.options(1, 1, 0);
    let errors = [
        entry_weight_bytes(sources.target.dir(), &options).map(drop),
        resolve_or_prepare_pack_dir_with_options(
            sources.target.dir(),
            None,
            Some(&cache),
            &options,
        )
        .map(drop),
        pack_hf_safetensors_with_options(sources.target.dir(), &out, &options).map(drop),
    ];
    for result in errors {
        let error = format!("{:#}", result.unwrap_err());
        assert!(error.contains("the drafter's hidden size"), "{error}");
    }
    assert!(PackCache::new(&cache).entries().unwrap().is_empty());
    assert!(!out.exists());
}

/// Clearing the cache reports the drafter pack in the entry's subfolder with the rest it frees.
#[test]
fn clearing_the_cache_counts_the_drafter_pack_of_an_entry() {
    let sources = Sources::write("entry-clear");
    let entry = sources.auto_pack(&sources.options(1, 1, 0));
    let size = |dir: &Path| -> u64 {
        fs::read_dir(dir)
            .unwrap()
            .map(|file| file.unwrap().metadata().unwrap())
            .filter(fs::Metadata::is_file)
            .map(|meta| meta.len())
            .sum()
    };
    let held = size(&entry) + size(&entry.join(GLM5_DRAFTER_SIDECAR));
    let (removed, freed, busy) = PackCache::new(sources.root.join("cache")).clear().unwrap();
    assert_eq!((removed, freed, busy), (1, held, 0));
}

/// The drafter pack copies the table as the first stage does: its shape is checked against the
/// config before.
#[test]
fn a_drafter_pack_refuses_an_embedding_of_another_shape_than_the_config_states() {
    let sources = Sources::write("entry-vocab");
    sources.target.set_config("vocab_size", 512);
    let out = sources.root.join("drafter-pack");
    let drafter = sources.root.join("drafter");
    let error = pack_glm5_drafter(&drafter, sources.target.dir(), &out, 1)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("embed_tokens.weight' has the shape"),
        "{error}"
    );
    assert!(!out.join("rank0.1cw").exists());
}

/// Each of these would show only after the stage beside the drafter had been packed: the space
/// check, which the auto-pack asks before it packs anything, refuses it.
#[test]
fn a_drafter_of_another_model_is_refused_from_the_headers_alone() {
    let sources = Sources::write("entry-headers");
    let drafter = sources.root.join("drafter");
    let refusal = |options: &HfPackOptions| {
        let error = entry_weight_bytes(sources.target.dir(), options).unwrap_err();
        format!("{error:#}")
    };
    let options = sources.options(1, 2, 1);
    let config = fs::read_to_string(drafter.join("config.json")).unwrap();
    for (from, to, message) in [
        (
            "\"target_layer_ids\":[0,1,2,3,3]",
            "\"target_layer_ids\":[0,1,2,3,4]",
            "the drafter reads the layers",
        ),
        (
            "\"mask_token_id\":255",
            "\"mask_token_id\":256",
            "the drafter's mask token 256",
        ),
    ] {
        assert!(config.contains(from), "{config}");
        fs::write(drafter.join("config.json"), config.replace(from, to)).unwrap();
        let error = refusal(&options);
        assert!(error.contains(message), "{error}");
    }
    let rows = TinyDrafter {
        codebook_rows: 64,
        ..TinyDrafter::default()
    };
    write_drafter(&drafter, &rows);
    assert!(refusal(&options).contains("a codebook of the drafter has 64 rows"));
    let missing = "model.layers.1.self_attn.v_proj.weight";
    let without = TinyDrafter {
        without: Some(missing),
        ..TinyDrafter::default()
    };
    write_drafter(&drafter, &without);
    assert!(refusal(&options).contains(missing));
    // The last of two stages holds no embedding table: only the drafter's copy reads it.
    write_tiny_drafter(&drafter);
    sources.target.set_config("vocab_size", 512);
    assert!(refusal(&options).contains("embed_tokens.weight' has the shape"));
}
