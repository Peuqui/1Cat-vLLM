// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use crate::format::{ONECW_DATA_ALIGN, ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION};

/// Cache name of stage 2 of a five-stage pipeline of single cards over a model directory
/// holding only `config.json` = `{}`. A change means that packs already in a cache are no
/// longer found and are packed again.
const PP5_STAGE2_WIDTH1_NAME: &str = "0d9e4b66ceed016d0a4ebcd9fc1fdcb8";

pub(super) struct TempRoot(pub(super) PathBuf);
impl TempRoot {
    pub(super) fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("onecat_cache_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_dummy_1cw(path: &Path, rank: u32, tp_size: u32, pp_size: u32) {
    let hdr = OnecwHeader {
        magic: ONECW_MAGIC,
        version: ONECW_VERSION,
        header_bytes: ONECW_HEADER_BYTES,
        manifest_offset: 80,
        manifest_bytes: 2,
        data_offset: ONECW_DATA_ALIGN,
        data_bytes: 16,
        manifest_fnv64: 0,
        rank,
        world_size: tp_size * pp_size,
        tp_size,
        pp_size,
        flags: 0,
        reserved: 0,
    };
    let mut buf = vec![0u8; (ONECW_DATA_ALIGN + 16) as usize];
    buf[0..80].copy_from_slice(&hdr.to_bytes());
    buf[80..82].copy_from_slice(b"{}");
    fs::write(path, buf).unwrap();
}

#[test]
fn pack_preflight_identifies_the_offending_shard_before_tp_startup() {
    let tmp = TempRoot::new("preflight");
    let dir = &tmp.0;
    let path = dir.join("rank1.1cw");
    write_dummy_1cw(&dir.join("rank0.1cw"), 0, 2, 1);
    let check = || WeightArena::validate_pack(dir, 2, 1, 0);
    assert!(check().unwrap_err().to_string().contains("rank1.1cw"));
    write_dummy_1cw(&path, 0, 2, 1);
    assert!(check().unwrap_err().to_string().contains("expected rank 1"));
    write_dummy_1cw(&path, 1, 2, 1);
    check().unwrap();
    assert!(WeightArena::validate_pack(dir, 2, 4, 1).is_err());
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(ONECW_DATA_ALIGN)
        .unwrap();
    assert!(check().unwrap_err().to_string().contains("truncated"));
}

#[test]
fn gguf_shard_one_cache_key_tracks_ple_shard() {
    let tmp = TempRoot::new("gguf_ple");
    let real = tmp.0.join("real");
    fs::create_dir(&real).unwrap();
    let target = real.join("test-00001-of-00002.gguf");
    fs::write(&target, b"model").unwrap();
    fs::write(real.join("test-00002-of-00002.gguf"), b"wrong ple").unwrap();
    let model = tmp.0.join("test-00001-of-00002.gguf");
    std::os::unix::fs::symlink(&target, &model).unwrap();
    let table = tmp.0.join("test-00002-of-00002.gguf");
    fs::write(&table, b"ple").unwrap();
    let key = PackCacheKey {
        model_path: model.clone(),
        tp_size: 1,
        pp_size: 1,
        pp_stage: 0,
        quant_tag: "auto_v23_gguf".into(),
        format_version: ONECW_VERSION,
    };
    let old = key.fingerprint().unwrap();
    assert_eq!(source_weight_bytes(&model), 8);
    fs::write(&table, b"new ple").unwrap();
    assert_ne!(old, key.fingerprint().unwrap());

    let cache_dir = tmp.0.join("packs");
    let pack = cache_dir.join(key.fingerprint_hex().unwrap());
    fs::create_dir_all(&pack).unwrap();
    write_dummy_1cw(&pack.join("rank0.1cw"), 0, 1, 1);
    fs::write(pack.join("config.json"), "{}").unwrap();
    fs::write(
        pack.join("pack_meta.json"),
        serde_json::json!({
            "source_format": "gguf",
            "gguf_tokenizer_schema": crate::gguf_pack::GGUF_TOKENIZER_SCHEMA_VERSION,
            "has_ple": false
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        crate::auto_pack::resolve_or_prepare_pack_dir(&model, None, Some(&cache_dir), 1, 1, 0)
            .unwrap(),
        pack
    );

    fs::remove_file(table).unwrap();
    assert!(key.fingerprint().is_err());
}

#[test]
fn overlays_and_packing_options_participate_in_cache_identity() {
    let tmp = TempRoot::new("overlay");
    let mut opts = HfPackOptions::default();
    let tag = |o: &HfPackOptions| pack_tag("hf", o).unwrap();
    assert_eq!(tag(&opts), "hf");
    opts.shard_embed_tokens = true;
    assert_ne!(tag(&opts), "hf");
    opts.shard_embed_tokens = false;
    assert_eq!(tag(&opts), "hf");
    opts.dflash2_dir = Some(tmp.0.clone());
    let shard = tmp.0.join("model.safetensors");
    fs::write(&shard, b"v1").unwrap();
    let original = tag(&opts);
    fs::write(&shard, b"new weights").unwrap();
    let updated = tag(&opts);
    assert_ne!(original, updated);
    assert_eq!(updated, tag(&opts));
    opts.dspark_dir = opts.dflash2_dir.take();
    assert_ne!(updated, tag(&opts));
    let dspark = tag(&opts);
    opts.layer_split = Some("10,12".into());
    assert_ne!(dspark, tag(&opts));
    fs::remove_file(&shard).unwrap();
    opts.embed_from = Some(shard);
    assert!(pack_tag("hf", &opts).is_err());
}

#[test]
fn clear_preserves_user_data_staging_and_busy_entries() {
    let tmp = TempRoot::new("clear");
    let cache = PackCache::new(&tmp.0);
    let model = tmp.0.join("model");
    fs::create_dir(&model).unwrap();
    write_dummy_1cw(&model.join("rank0.1cw"), 0, 1, 1);
    let fake = tmp.0.join("a".repeat(32));
    fs::create_dir(&fake).unwrap();
    fs::write(fake.join("rank0.1cw"), b"user data").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&model, tmp.0.join("b".repeat(32))).unwrap();
    let key = PackCacheKey {
        model_path: model.clone(),
        tp_size: 1,
        pp_size: 1,
        pp_stage: 0,
        quant_tag: "test".into(),
        format_version: ONECW_VERSION,
    };
    let lock = cache.acquire_lock(&key).unwrap();
    let stage = cache.begin_write(&lock).unwrap();
    write_dummy_1cw(&stage.rank_path(0), 0, 1, 1);
    let published = stage.commit().unwrap();
    let staging = cache.begin_write(&lock).unwrap();
    let staging_path = staging.path().to_path_buf();
    // As a killed process leaves it.
    std::mem::forget(staging);
    assert_eq!(cache.entries().unwrap(), vec![published.clone()]);
    assert_eq!(cache.clear().unwrap(), (0, 0, 1));
    drop(lock);
    assert_eq!(cache.clear().unwrap().0, 1);
    assert!(!published.exists());
    assert!(staging_path.exists() && fake.exists() && model.exists());
}

#[test]
fn pack_cache_roundtrip_atomic_commit_and_invalidation() {
    let tmp = TempRoot::new("rt");
    let model_dir = tmp.0.join("model");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), br#"{"hidden_size":4096}"#).unwrap();
    fs::write(model_dir.join("model.safetensors"), b"dummy-shard-bytes").unwrap();

    let cache = PackCache::new(tmp.0.join("packs"));
    let key = PackCacheKey {
        model_path: model_dir.clone(),
        tp_size: 2,
        pp_size: 1,
        pp_stage: 0,
        quant_tag: "fp16".into(),
        format_version: ONECW_VERSION,
    };
    assert!(cache.lookup(&key).unwrap().is_none());

    let lock = cache.acquire_lock(&key).unwrap();
    let aborted = {
        let s = cache.begin_write(&lock).unwrap();
        write_dummy_1cw(&s.rank_path(0), 0, 2, 1);
        s.path().to_path_buf()
    };
    assert!(!aborted.exists() && cache.lookup(&key).unwrap().is_none());

    let s = cache.begin_write(&lock).unwrap();
    write_dummy_1cw(&s.rank_path(0), 0, 2, 1);
    write_dummy_1cw(&s.rank_path(1), 1, 2, 1);
    let published = s.commit().unwrap();
    assert_eq!(cache.lookup(&key).unwrap(), Some(published.clone()));

    let mut key_q = key.clone();
    key_q.quant_tag = "nvfp4".into();
    assert_ne!(key.fingerprint().unwrap(), key_q.fingerprint().unwrap());
    assert!(cache.lookup(&key_q).unwrap().is_none());

    fs::write(published.join("rank1.1cw"), b"BADMAGIC").unwrap();
    assert!(cache.lookup(&key).unwrap().is_none());

    let s2 = cache.begin_write(&lock).unwrap();
    write_dummy_1cw(&s2.rank_path(0), 0, 2, 1);
    write_dummy_1cw(&s2.rank_path(1), 1, 2, 1);
    s2.commit().unwrap();
    assert!(cache.lookup(&key).unwrap().is_some());

    let fp0 = key.fingerprint().unwrap();
    fs::write(model_dir.join("config.json"), br#"{"hidden_size":5120}"#).unwrap();
    assert_ne!(key.fingerprint().unwrap(), fp0);
    assert!(cache.lookup(&key).unwrap().is_none());

    assert_eq!(
        PackCache::resolve_root(Some(Path::new("/tmp/custom")), Some(Path::new("/home/u"))),
        PathBuf::from("/tmp/custom")
    );
    assert_eq!(
        PackCache::resolve_root(None, Some(Path::new("/home/u"))),
        PathBuf::from("/home/u/.cache/1cat/packs")
    );

    assert!(
        cache
            .check_disk_space(source_weight_bytes(&model_dir))
            .is_ok()
    );
}

/// The identity of a stage's pack: the width of the stage, the pipeline and the stage, and
/// nothing of the runtime flags.
fn stage_key(model: &Path, width: u32, pp_size: u32, pp_stage: u32) -> PackCacheKey {
    PackCacheKey {
        model_path: model.to_path_buf(),
        tp_size: width,
        pp_size,
        pp_stage,
        quant_tag: pack_tag("auto_v2_st", &HfPackOptions::default()).unwrap(),
        format_version: ONECW_VERSION,
    }
}

#[test]
fn every_stage_count_stage_and_width_has_its_own_pack_and_a_standard_pack_keeps_its_name() {
    let tmp = TempRoot::new("identity");
    fs::write(tmp.0.join("config.json"), b"{}").unwrap();
    assert_eq!(
        pack_tag("auto_v2_st", &HfPackOptions::default()).unwrap(),
        "auto_v2_st"
    );
    let mut seen = std::collections::HashMap::new();
    for pp_size in 1..=8u32 {
        for pp_stage in 0..pp_size {
            for width in [1u32, 2, 4] {
                let hex = stage_key(&tmp.0, width, pp_size, pp_stage)
                    .fingerprint_hex()
                    .unwrap();
                let clash = seen.insert(hex, (pp_size, pp_stage, width));
                assert_eq!(clash, None, "pp {pp_size} stage {pp_stage} width {width}");
            }
        }
    }
    assert_eq!(seen.len(), 36 * 3);
    // The name of the pack of a stage of one card is pinned.
    assert_eq!(
        stage_key(&tmp.0, 1, 5, 2).fingerprint_hex().unwrap(),
        PP5_STAGE2_WIDTH1_NAME
    );
}
