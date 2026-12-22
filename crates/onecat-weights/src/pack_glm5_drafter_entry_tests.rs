// SPDX-License-Identifier: Apache-2.0
// The GLM-5.3-Flash drafter through the packer entry of every family (`onecat pack
// --dflash2-dir`) and through the auto-pack of a run, on the small checkpoint.

use std::fs;
use std::path::{Path, PathBuf};

use onecat_plan::{ModelFamily, locate_draft_dir};

use super::cut_tests::{scratch, write_tiny_drafter};
use super::pack_glm5_drafter;
use crate::auto_pack::{
    HfPackOptions, pack_hf_safetensors_with_options, resolve_or_prepare_pack_dir_with_options,
};
use crate::onecw_writer::OnecwFile;
use crate::tiny_glm_checkpoint_tests::TinyGlm;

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

    assert!(locate_draft_dir(ModelFamily::Glm5Next, &first).is_none());
    let sidecar = locate_draft_dir(ModelFamily::Glm5Next, &last).expect("no drafter in the entry");
    assert_eq!(sidecar, last.join("dflash2"));
    // Cut for the cards of the last stage, by the same packer.
    let direct = sources.root.join("direct");
    let drafter = sources.root.join("drafter");
    pack_glm5_drafter(&drafter, sources.target.dir(), &direct, 2).unwrap();
    assert!(rank_files(&sidecar, 2) == rank_files(&direct, 2));

    // The stages are the ones a run without a drafter packs, in entries of their own.
    for (entry, width, stage) in [(&first, 1, 0), (&last, 2, 1)] {
        let plain = sources.auto_pack(&HfPackOptions {
            dflash2_dir: None,
            ..sources.options(width, 2, stage)
        });
        assert_ne!(&plain, entry);
        assert!(rank_files(&plain, width) == rank_files(entry, width));
        assert!(!plain.join("dflash2").exists());
    }
}

#[test]
fn a_model_on_one_stage_gets_its_drafter_and_a_second_run_reuses_both() {
    let sources = Sources::write("entry-one");
    let options = sources.options(1, 1, 0);
    let entry = sources.auto_pack(&options);
    let sidecar = entry.join("dflash2").join("rank0.1cw");
    assert!(entry.join("rank0.1cw").is_file());
    let written = fs::metadata(&sidecar).unwrap().modified().unwrap();
    assert_eq!(sources.auto_pack(&options), entry);
    assert_eq!(fs::metadata(&sidecar).unwrap().modified().unwrap(), written);
}
