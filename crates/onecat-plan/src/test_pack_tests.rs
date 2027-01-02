// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A `.1cw` header and manifest without weights, as the planner's pack probe reads them.

use std::fs;
use std::path::Path;

use serde_json::json;

/// A directory of its own for one test's pack.
pub(crate) struct PackDir(pub(crate) std::path::PathBuf);

impl PackDir {
    pub(crate) fn new(
        shape: (usize, usize, usize),
        arena_bytes: u64,
        tensors: &[(&str, &str, &str)],
    ) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("onecat_pp_pack_{}_{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        write_fake_onecw(&dir, shape, arena_bytes, tensors);
        Self(dir)
    }
}

impl Drop for PackDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes `pack_dir/rank0.1cw` for one rank of stage `pp_stage` of `pp_size` with TP width
/// `tp_size`, claiming an arena of `arena_bytes` and holding the named tensors
/// `(name, dtype, layout)`.
pub(crate) fn write_fake_onecw(
    pack_dir: &Path,
    (tp_size, pp_size, pp_stage): (usize, usize, usize),
    arena_bytes: u64,
    tensors: &[(&str, &str, &str)],
) {
    fs::create_dir_all(pack_dir).unwrap();
    let tensor_json: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, layout)| {
            json!({
                "name": name,
                "offset": 0,
                "nbytes": 256,
                "dtype": dtype,
                "layout": layout,
                "shape": [1]
            })
        })
        .collect();
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw_v1",
        "rank": 0,
        "world_size": tp_size,
        "tp_size": tp_size,
        "pp_size": pp_size,
        "pp_stage": pp_stage,
        "arena_bytes": arena_bytes,
        "data_bytes": 0,
        "tensors": tensor_json
    }))
    .unwrap();
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
    hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
    let mut buf = Vec::with_capacity(data_off as usize);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    fs::write(pack_dir.join("rank0.1cw"), buf).unwrap();
}
