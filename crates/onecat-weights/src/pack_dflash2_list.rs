// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The tensor list of a DFlash2 sidecar before it is packed, from the packer's own two phases.

use std::path::Path;

use anyhow::Result;
use onecat_plan::{PackManifest, PackTensor};

use super::{DFlash2Reader, OnecwTensorSink, validate_writers};

/// What the rank files of a sidecar of `p` for `tp` cards will list, from the tensor headers: both
/// phases run as in a pack, on zeros of each tensor's FP16 size, so that the cuts and the
/// replicated tensors count as they are written. A missing tensor or a shape the width does not
/// divide is refused as in a pack.
pub(crate) fn planned_dflash2_ranks(p: &Path, tp: usize) -> Result<Vec<PackManifest>> {
    let mut r = DFlash2Reader::open(p)?;
    r.headers_only = true;
    let mut ranks: Vec<RankList> = (0..tp)
        .map(|_| {
            RankList(PackManifest {
                tp_size: tp,
                pp_size: 1,
                source: p.to_path_buf(),
                ..PackManifest::default()
            })
        })
        .collect();
    validate_writers(&ranks, tp)?;
    r.emit_replicated(&mut ranks)?;
    r.emit_sharded(&mut ranks, tp)?;
    Ok(ranks.into_iter().map(|rank| rank.0).collect())
}

/// Lists what the writer of one rank file would be given.
struct RankList(PackManifest);

impl OnecwTensorSink for RankList {
    fn omits_replicated_bytes(&self) -> bool {
        false
    }

    fn add_row_major(
        &mut self,
        name: &str,
        data: Option<&[u8]>,
        dtype: &str,
        shape: Vec<i64>,
        nbytes: u64,
        _replicated: bool,
    ) -> Result<()> {
        // The geometry comes from the checkpoint's config, not from a tensor that is read as zeros.
        if let Some(data) = data
            && PackManifest::is_geometry_tensor(name)
        {
            self.0.set_meta(data);
        }
        self.0.push(PackTensor {
            name: name.to_string(),
            offset: 0,
            nbytes,
            dtype: dtype.to_string(),
            layout: "row_major".to_string(),
            shape,
        });
        Ok(())
    }
}
