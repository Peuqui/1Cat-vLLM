// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Real-data test of the GLM-5.3-Flash drafter pack: `#[ignore]`d, it needs the checkpoint, the
// drafter and an output folder (the pack is 3.6 GB).

use onecat_plan::{GLM5_DRAFTER_EMBEDDING, test_env};

use super::*;
use crate::onecw_writer::OnecwFile;

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM_DFLASH2_EMBED_PACK_OUT: the checkpoint, the drafter and an output folder"]
fn drafter_pack_carries_the_target_embedding_bit_identically() {
    let model = test_env::require_path("GLM_CHECKPOINT_DIR").unwrap();
    let drafter = test_env::require_path("GLM_DFLASH2_DRAFTER_DIR").unwrap();
    let out = test_env::require_path("GLM_DFLASH2_EMBED_PACK_OUT").unwrap();
    pack_glm5_drafter(&drafter, &model, &out, 1).unwrap();
    let pack = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    let meta = pack.tensor(GLM5_DRAFTER_EMBEDDING).unwrap();
    assert_eq!(
        (meta.dtype.as_str(), meta.shape.clone()),
        ("fp16", vec![154_880, 4096])
    );
    let store = RawSafetensorsStore::open(&model).unwrap();
    let source = store
        .meta("model.language_model.embed_tokens.weight")
        .unwrap();
    let want = crate::stream_writer::bytes_to_fp16_raw(
        source.dtype,
        &store
            .read_tensor("model.language_model.embed_tokens.weight")
            .unwrap(),
    )
    .unwrap();
    let got = pack
        .read_tensor_bytes(GLM5_DRAFTER_EMBEDDING)
        .unwrap()
        .unwrap();
    assert!(
        got == want,
        "the embedding copy differs from the checkpoint's"
    );
    assert!(pack.tensor("dflash2.fc.weight").is_some());
}
