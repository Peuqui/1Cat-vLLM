// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What a new staging folder of the pack cache removes, and how a replaced entry's backup is named.

use super::tests::TempRoot;
use super::*;
use crate::format::ONECW_VERSION;

fn key_of(model: &Path, tag: &str) -> PackCacheKey {
    PackCacheKey {
        model_path: model.to_path_buf(),
        tp_size: 1,
        pp_size: 1,
        pp_stage: 0,
        quant_tag: tag.into(),
        format_version: ONECW_VERSION,
    }
}

#[test]
fn a_new_staging_folder_removes_what_earlier_runs_of_its_key_left_and_nothing_else() {
    let tmp = TempRoot::new("leftovers");
    fs::write(tmp.0.join("config.json"), b"{}").unwrap();
    let cache = PackCache::new(tmp.0.join("packs"));
    let (own, other) = (key_of(&tmp.0, "own"), key_of(&tmp.0, "other"));
    let lock = cache.acquire_lock(&own).unwrap();
    let folder = |kind: &str, key: &PackCacheKey| {
        let name = format!(".{kind}-{}-1-0", key.fingerprint_hex().unwrap());
        let dir = cache.root().join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("rank0.1cw"), b"half").unwrap();
        dir
    };
    let left = [folder("tmp", &own), folder("old", &own)];
    let kept = [folder("tmp", &other), folder("old", &other)];
    let entry = cache.entry_dir(&own).unwrap();
    fs::create_dir(&entry).unwrap();
    let staging = cache.begin_write(&lock).unwrap();
    assert!(left.iter().all(|dir| !dir.exists()));
    assert!(kept.iter().all(|dir| dir.join("rank0.1cw").is_file()));
    assert!(entry.is_dir() && staging.path().is_dir());
}

/// The folder a replaced entry is moved to carries the key, so that the next pack of the key
/// finds it. A file in the entry's place cannot be removed as a folder, so it stays.
#[test]
fn the_backup_of_a_replaced_entry_is_named_after_its_key() {
    let tmp = TempRoot::new("backup");
    fs::write(tmp.0.join("config.json"), b"{}").unwrap();
    let cache = PackCache::new(tmp.0.join("packs"));
    let key = key_of(&tmp.0, "own");
    let lock = cache.acquire_lock(&key).unwrap();
    fs::write(cache.entry_dir(&key).unwrap(), b"unusable").unwrap();
    cache.begin_write(&lock).unwrap().commit().unwrap();
    let start = format!(".old-{}-", key.fingerprint_hex().unwrap());
    let names: Vec<String> = fs::read_dir(cache.root())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    assert!(
        names.iter().any(|name| name.starts_with(&start)),
        "{names:?}"
    );
}
