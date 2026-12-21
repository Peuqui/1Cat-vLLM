// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Tests of the shared tensor files and of the rule that only a load that reads a
// shared tensor from the host maps it.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::loader_shared::split_host_names;

/// A temporary directory with an empty `pack` directory in it, removed on drop.
pub(super) struct TempRoot(pub(super) PathBuf);
impl TempRoot {
    pub(super) fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_shared_tensor_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(p.join("pack")).unwrap();
        Self(p)
    }
    pub(super) fn pack(&self) -> PathBuf {
        self.0.join("pack")
    }
}
impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const EMBED: &str = "embed_tokens.weight";

#[test]
fn two_packs_writing_one_table_write_one_file_named_by_its_hash() {
    let root = TempRoot::new("one_file");
    let other = root.0.join("other");
    fs::create_dir_all(&other).unwrap();
    let bytes = [5u8; 64];
    let a = write_shared_tensor(&root.pack(), EMBED, "fp16", vec![4, 8], &bytes, false).unwrap();
    let b = write_shared_tensor(&other, EMBED, "fp16", vec![4, 8], &bytes, true).unwrap();
    assert_eq!(a.file, format!("../shared-{:016x}.fp16", fnv1a_64(&bytes)));
    assert_eq!((a.file.clone(), a.nbytes), (b.file.clone(), 64));
    // The hash is recorded only for a pack made with checksums.
    assert_eq!((a.fnv64, b.fnv64), (0, fnv1a_64(&bytes)));
    assert_eq!(fs::read(a.path_in(&root.pack())).unwrap(), bytes);
    let other_table = write_shared_tensor(&other, EMBED, "fp16", vec![64], &[6u8; 64], false);
    assert_ne!(other_table.unwrap().file, a.file);
    let names: Vec<_> = fs::read_dir(&root.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with(SHARED_FILE_PREFIX) || is_partial_shared_file(n))
        .collect();
    assert_eq!(names.len(), 2, "{names:?}");
    assert!(write_shared_tensor(&root.pack(), EMBED, "fp16", vec![0], &[], false).is_err());
}

#[test]
fn a_pack_lists_its_shared_tensors_in_its_stage_info() {
    let root = TempRoot::new("list");
    let pack = root.pack();
    assert!(read_shared_tensors(&pack).unwrap().is_empty(), "no record");
    fs::write(pack.join(STAGE_INFO_FILE), br#"{"pp_stage": 0}"#).unwrap();
    assert!(read_shared_tensors(&pack).unwrap().is_empty(), "no list");
    let shared = write_shared_tensor(&pack, EMBED, "fp16", vec![2, 2], &[1u8; 8], true).unwrap();
    write_shared_only_stage_info(&pack, std::slice::from_ref(&shared)).unwrap();
    assert_eq!(read_shared_tensors(&pack).unwrap(), vec![shared.clone()]);

    let empty = SharedTensorRef {
        nbytes: 0,
        ..shared
    };
    write_shared_only_stage_info(&pack, &[empty]).unwrap();
    assert!(read_shared_tensors(&pack).is_err(), "an empty tensor");
    fs::write(
        pack.join(STAGE_INFO_FILE),
        br#"{"shared_tensors": [{"name": 1}]}"#,
    )
    .unwrap();
    assert!(read_shared_tensors(&pack).is_err(), "a malformed list");
}

#[test]
fn only_a_load_that_reads_the_tensor_from_the_host_takes_the_shared_file() {
    let root = TempRoot::new("rule");
    let pack = root.pack();
    let shared = write_shared_tensor(&pack, EMBED, "fp16", vec![2, 2], &[1u8; 8], false).unwrap();
    write_shared_only_stage_info(&pack, std::slice::from_ref(&shared)).unwrap();

    // A load that would keep the tensor in VRAM is refused, naming the file and the tensor.
    let err = format!("{:#}", split_host_names(&pack, &[]).unwrap_err());
    assert!(err.contains(EMBED) && err.contains(&shared.file), "{err}");
    let other = ["other.weight".to_string()];
    assert!(split_host_names(&pack, &other).is_err());

    // A load that reads it from the host maps it; only its other host tensors come from the pack.
    let host = [EMBED.to_string(), "other.weight".to_string()];
    let (refs, in_pack) = split_host_names(&pack, &host).unwrap();
    assert_eq!(refs, vec![shared]);
    assert_eq!(in_pack, vec!["other.weight".to_string()]);

    // A pack without shared files keeps every host tensor in its own files.
    fs::remove_file(pack.join(STAGE_INFO_FILE)).unwrap();
    let (refs, in_pack) = split_host_names(&pack, &host).unwrap();
    assert!(refs.is_empty());
    assert_eq!(in_pack, host.to_vec());
}

#[test]
fn a_pack_names_only_shared_files_next_to_it() {
    let root = TempRoot::new("paths");
    let pack = root.pack();
    let shared = write_shared_tensor(&pack, EMBED, "fp16", vec![2, 2], &[1u8; 8], false).unwrap();
    for file in [
        "../../shared-00ff.fp16",
        "/tmp/shared-00ff.fp16",
        "shared-00ff.fp16",
        "../shared-00ff/../../x",
        "../model.safetensors",
    ] {
        let elsewhere = SharedTensorRef {
            file: file.to_string(),
            ..shared.clone()
        };
        write_shared_only_stage_info(&pack, &[elsewhere]).unwrap();
        let err = format!("{:#}", read_shared_tensors(&pack).unwrap_err());
        assert!(err.contains(file), "{err}");
    }
}

#[test]
fn partial_files_are_recognised_by_their_name_and_never_shared_by_two_writers() {
    let root = TempRoot::new("partial");
    let (a, _) = create_partial_file(&root.0, "shared-00ff.fp16").unwrap();
    let (b, _) = create_partial_file(&root.0, "shared-00ff.fp16").unwrap();
    assert_ne!(a, b);
    for path in [&a, &b] {
        let name = path.file_name().unwrap().to_string_lossy();
        assert!(is_partial_shared_file(&name), "{name}");
    }
    assert!(!is_partial_shared_file("shared-00ff.fp16"));
    assert!(!is_partial_shared_file(".lock-00ff"));
}

/// Set for the child processes of [`processes_writing_the_same_tables_leave_whole_files`]: the
/// directory whose `pack` they write into.
const RACE_CHILD_DIR: &str = "ONECAT_SHARED_TENSOR_RACE_DIR";
const RACE_TABLES: u8 = 40;
const RACE_TABLE_BYTES: usize = 256 * 1024;

fn write_race_tables(pack: &std::path::Path) {
    for table in 0..RACE_TABLES {
        let bytes = vec![table; RACE_TABLE_BYTES];
        write_shared_tensor(pack, EMBED, "fp16", vec![-1], &bytes, false).unwrap();
    }
}

/// The writer the race test starts in a process of its own.
#[test]
#[ignore = "a child process of processes_writing_the_same_tables_leave_whole_files"]
fn race_writer_child() {
    if let Some(dir) = std::env::var_os(RACE_CHILD_DIR) {
        write_race_tables(&PathBuf::from(dir).join("pack"));
    }
}

#[test]
fn processes_writing_the_same_tables_leave_whole_files() {
    let root = TempRoot::new("race");
    let exe = std::env::current_exe().unwrap();
    let children: Vec<_> = (0..2)
        .map(|_| {
            std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "shared_tensor::tests::race_writer_child",
                    "--ignored",
                    "--quiet",
                ])
                .env(RACE_CHILD_DIR, &root.0)
                .spawn()
                .unwrap()
        })
        .collect();
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| write_race_tables(&root.pack()));
        }
    });
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    let mut files = 0;
    for entry in fs::read_dir(&root.0).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(!is_partial_shared_file(&name), "{name} left behind");
        if let Some(hash) = name
            .strip_prefix(SHARED_FILE_PREFIX)
            .and_then(|n| n.strip_suffix(".fp16"))
        {
            let bytes = fs::read(root.0.join(&name)).unwrap();
            assert_eq!(bytes.len(), RACE_TABLE_BYTES, "{name}");
            assert_eq!(format!("{:016x}", fnv1a_64(&bytes)), hash, "{name}");
            files += 1;
        }
    }
    assert_eq!(files, usize::from(RACE_TABLES));
}
