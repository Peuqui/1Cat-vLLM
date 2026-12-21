// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Tests of how the pack cache keeps and clears the shared tensor files.

use super::tests::{TempRoot, write_dummy_1cw};
use super::*;

#[test]
fn clear_removes_the_shared_files_no_pack_lists_any_more() {
    let tmp = TempRoot::new("shared");
    let cache = PackCache::new(&tmp.0);
    let pack = tmp.0.join("c".repeat(32));
    fs::create_dir(&pack).unwrap();
    write_dummy_1cw(&pack.join("rank0.1cw"), 0, 1, 1);
    let listed = crate::shared_tensor::write_shared_tensor(
        &pack,
        "embed_tokens.weight",
        "fp16",
        vec![2, 2],
        &[1u8; 8],
        false,
    )
    .unwrap();
    crate::shared_tensor::write_shared_only_stage_info(&pack, std::slice::from_ref(&listed))
        .unwrap();
    // Next to the pack directory, so it stays addressable once the pack is gone.
    let shared = tmp.0.join(listed.file.trim_start_matches("../"));
    assert!(shared.exists());
    // The sidecar packed for embed-on-host runs lists it as well.
    let sidecar = tmp.0.join(onecat_plan::DSPARK_SHARED_EMBED_SIDECAR_DIR);
    fs::create_dir(&sidecar).unwrap();
    fs::write(sidecar.join("rank0.1cw"), [0u8; 5]).unwrap();
    crate::shared_tensor::write_shared_only_stage_info(&sidecar, std::slice::from_ref(&listed))
        .unwrap();
    let sidecar_bytes = file_bytes_in(&sidecar).unwrap();
    // While an auto-pack that shares an embedding runs, no shared file and no shared sidecar
    // goes; the pack itself is cleared.
    let writer = cache.lock_shared_files().unwrap();
    cache.clear().unwrap();
    assert!(!pack.exists(), "the pack itself is cleared");
    assert!(
        shared.exists() && sidecar.exists(),
        "kept while a pack is written"
    );
    // Once it is done they go, with the partial file a writer that died left behind. The
    // staging directory of a dead writer protects nothing, and a torn record in one does not
    // stop the clear.
    drop(writer);
    let dead_staging = |seq: u32| {
        let dir = tmp
            .0
            .join(format!("{STAGING_DIR_PREFIX}{}-4242-{seq}", "d".repeat(32)));
        fs::create_dir(&dir).unwrap();
        dir
    };
    crate::shared_tensor::write_shared_only_stage_info(
        &dead_staging(0),
        std::slice::from_ref(&listed),
    )
    .unwrap();
    let torn = dead_staging(1).join(crate::shared_tensor::STAGE_INFO_FILE);
    fs::write(torn, b"{\"shared_tensors\": [").unwrap();
    let partial = tmp
        .0
        .join(format!(".{}.4242-0.partial", shared_name(&shared)));
    fs::write(&partial, [7u8; 3]).unwrap();
    assert_eq!(cache.clear().unwrap(), (0, 11 + sidecar_bytes, 0));
    assert!(!shared.exists() && !partial.exists() && !sidecar.exists());
}

#[test]
fn the_exclusive_shared_files_lock_is_held_while_its_guard_lives() {
    let tmp = TempRoot::new("guard");
    let cache = PackCache::new(&tmp.0);
    let guard = cache.try_lock_shared_files_exclusive().unwrap().unwrap();
    let writer = cache.lock_file(SHARED_FILES_LOCK).unwrap();
    assert!(matches!(
        writer.try_lock_shared(),
        Err(fs::TryLockError::WouldBlock)
    ));
    drop(guard);
    writer.try_lock_shared().unwrap();
    // And a writer holding it keeps the clear out.
    assert!(cache.try_lock_shared_files_exclusive().unwrap().is_none());
}

fn shared_name(path: &Path) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}
