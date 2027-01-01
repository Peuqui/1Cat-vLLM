// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shapes the loader infers from tensor dimensions when `config.json` does not name them.

use anyhow::{Result, bail};

pub(crate) fn infer_patch_embed_dims(shape: &[i64]) -> Result<(usize, usize, usize, usize)> {
    match shape {
        [out_c, in_c, t, ph, pw] if *in_c == 3 && ph == pw && *ph > 0 && *t > 0 => {
            let (h, p, tp) = (*out_c as usize, *ph as usize, *t as usize);
            Ok((h, p, tp, 3 * tp * p * p))
        }
        [out_c, in_c, ph, pw] if *in_c == 3 && ph == pw && *ph > 0 => {
            let (h, p) = (*out_c as usize, *ph as usize);
            Ok((h, p, 1, 3 * p * p))
        }
        [out_c, patch_dim] if *out_c > 0 && *patch_dim > 0 => {
            let h = *out_c as usize;
            let pd = *patch_dim as usize;
            if pd.is_multiple_of(6)
                && let Some(p) = isqrt_exact(pd / 6)
            {
                return Ok((h, p, 2, pd));
            }
            if pd.is_multiple_of(3)
                && let Some(p) = isqrt_exact(pd / 3)
            {
                return Ok((h, p, 1, pd));
            }
            bail!("cannot infer (patch_size, temporal_patch_size) from patch_dim={pd}")
        }
        other => bail!("unsupported vision patch_embed.proj.weight shape {other:?}"),
    }
}

pub(crate) fn infer_vision_heads(hidden_size: usize) -> Result<(usize, usize)> {
    for &hd in &[72usize, 80, 64, 128] {
        if hidden_size.is_multiple_of(hd) {
            return Ok((hidden_size / hd, hd));
        }
    }
    bail!("cannot infer vision num_heads/head_dim for hidden_size={hidden_size}")
}

pub(crate) fn isqrt_exact(n: usize) -> Option<usize> {
    let s = (n as f64).sqrt().round() as usize;
    if s.checked_mul(s) == Some(n) {
        Some(s)
    } else {
        None
    }
}
