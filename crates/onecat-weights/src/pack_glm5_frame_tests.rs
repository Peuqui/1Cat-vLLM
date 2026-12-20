// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — The frame of a GLM-5.3 stage pack: one writer per rank of the stage, the stage
// width and the stage in every rank's header, and the same bytes as before for a stage of one card.

use std::fs;
use std::path::PathBuf;

use super::*;
use crate::format::OnecwHeader;
use crate::loader::WeightArena;
use crate::pack_dsv41_layers::emit_rep_bytes;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("glm5-frame-{}-{tag}", std::process::id()));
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

const ARCH: &str = "Glm5NextForCausalLM";

fn frame(width: usize, pp_size: usize, pp_stage: usize) -> StageFrame {
    StageFrame {
        width,
        pp_size,
        pp_stage,
        first_layer: 10,
        end_layer: 24,
    }
}

/// Writes one replicated tensor into every writer and finishes them, like a packer does.
fn finish_with_a_tensor(mut writers: Vec<StreamingOnecwWriter>) {
    let bytes: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    emit_rep_bytes(
        &mut writers,
        "layers.10.input_layernorm.weight",
        &bytes,
        "fp16",
        "row_major",
        vec![2048],
        false,
    )
    .unwrap();
    for w in &mut writers {
        w.finish_replicated_phase().unwrap();
    }
    crate::pack_dsv41_layers::finalize_and_verify(writers, false).unwrap();
}

#[test]
fn every_rank_of_a_stage_carries_its_rank_the_stage_width_and_the_stage() {
    let dir = TempDir::new("headers");
    finish_with_a_tensor(open_rank_writers(&dir.0, ARCH, &frame(2, 3, 1)).unwrap());
    for rank in 0..2usize {
        let path = WeightArena::rank_file_path(&dir.0, rank);
        let (_, h) = OnecwHeader::open(&path).unwrap();
        assert_eq!(
            (h.rank, h.world_size, h.tp_size, h.pp_size, h.reserved),
            (rank as u32, 2, 2, 3, 1),
            "rank {rank}"
        );
    }
    assert!(!WeightArena::rank_file_path(&dir.0, 2).exists());
    // The loader's check takes the width of the stage.
    WeightArena::validate_pack(&dir.0, 2, 3, 1).unwrap();
    assert!(WeightArena::validate_pack(&dir.0, 1, 3, 1).is_err());
    assert!(WeightArena::validate_pack(&dir.0, 2, 3, 0).is_err());
}

#[test]
fn a_stage_of_one_card_is_byte_for_byte_what_the_packer_wrote_before() {
    let new = TempDir::new("one-new");
    let old = TempDir::new("one-old");
    finish_with_a_tensor(open_rank_writers(&new.0, ARCH, &frame(1, 5, 2)).unwrap());
    // The writer exactly as `pack_glm5_stage` created it before the stage had a width.
    finish_with_a_tensor(vec![
        StreamingOnecwWriter::create(
            old.0.join("rank0.1cw"),
            0,
            1,
            1,
            5,
            2,
            Some(10),
            Some(24),
            ARCH,
            false,
        )
        .unwrap(),
    ]);
    assert_eq!(
        fs::read(new.0.join("rank0.1cw")).unwrap(),
        fs::read(old.0.join("rank0.1cw")).unwrap()
    );
}

#[test]
fn the_packer_refuses_a_wide_stage_until_it_writes_the_cuts_and_creates_nothing() {
    let dir = TempDir::new("wide");
    let out = dir.0.join("pack");
    let opts = Glm5PackOptions {
        tp: 2,
        pp_size: 3,
        pp_stage: 1,
        ..Glm5PackOptions::default()
    };
    let err = pack_glm5_stage(&dir.0, &out, &opts)
        .unwrap_err()
        .to_string();
    assert!(err.contains("width 2") && err.contains("TpSplit"), "{err}");
    assert!(!out.exists());
    let err = pack_glm5_stage(&dir.0, &out, &Glm5PackOptions { tp: 3, ..opts })
        .unwrap_err()
        .to_string();
    assert!(err.contains("width 3"), "{err}");
}
