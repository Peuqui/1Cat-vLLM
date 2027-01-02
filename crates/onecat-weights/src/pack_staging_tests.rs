// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("pack-staging-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(dir: &Path, name: &str) {
    fs::write(dir.join(name), name).unwrap();
}

fn refusal(out_dir: &Path) -> String {
    PackStaging::new(out_dir)
        .err()
        .expect("refused")
        .to_string()
}

#[test]
fn a_leftover_staging_folder_is_refused_by_its_full_path_and_kept() {
    let out = TempDir::new("leftover");
    let left = out.0.join(STAGING_DIR);
    fs::create_dir(&left).unwrap();
    write(&left, "rank3.1cw");
    // The folder to pack into, named from the working directory.
    let cwd = std::env::current_dir().unwrap();
    let mut relative: PathBuf = cwd.components().skip(1).map(|_| "..").collect();
    relative.push(out.0.strip_prefix("/").unwrap());
    let error = refusal(&relative);
    let full = cwd.join(&relative).join(STAGING_DIR);
    assert!(
        error.contains(&format!("'{}' already exists", full.display())),
        "{error}"
    );
    assert!(error.contains("delete it"), "{error}");
    assert!(left.join("rank3.1cw").is_file());
}

#[test]
fn a_second_pack_is_refused_and_leaves_the_folder_of_the_first() {
    let out = TempDir::new("busy");
    let first = PackStaging::new(&out.0).unwrap();
    write(first.path(), "rank0.1cw");
    let error = refusal(&out.0);
    assert!(error.contains(STAGING_DIR), "{error}");
    assert!(first.path().join("rank0.1cw").is_file());
    drop(first);
    PackStaging::new(&out.0).unwrap();
}

#[test]
fn a_published_pack_leaves_nothing_but_its_files() {
    let out = TempDir::new("clean");
    let staging = PackStaging::new(&out.0).unwrap();
    write(staging.path(), "rank0.1cw");
    staging.publish().unwrap();
    let names: Vec<_> = fs::read_dir(&out.0)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, ["rank0.1cw"]);
}

/// A folder of that name cannot be replaced by the file, so publishing stops at
/// `stage_info.json`: every other file has arrived by then.
#[test]
fn stage_info_is_published_after_every_other_file() {
    let out = TempDir::new("order");
    fs::create_dir(out.0.join(STAGE_INFO_FILE)).unwrap();
    let staging = PackStaging::new(&out.0).unwrap();
    let ranks: Vec<String> = (0..8).map(|rank| format!("rank{rank}.1cw")).collect();
    for name in ranks.iter().map(String::as_str).chain([STAGE_INFO_FILE]) {
        write(staging.path(), name);
    }
    let error = staging.publish().unwrap_err().to_string();
    assert!(error.contains(STAGE_INFO_FILE), "{error}");
    for name in &ranks {
        assert!(out.0.join(name).is_file(), "{name}");
    }
}
