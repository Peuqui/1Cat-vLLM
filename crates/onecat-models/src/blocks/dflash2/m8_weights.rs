// SPDX-License-Identifier: Apache-2.0
// The INT8 (QPN8) copies of the DFlash2 projections as the pack carries them
// (`onecat_weights::dflash2_int8`): views into the weight arena, checked against the shapes the
// model's dimensions give.

use anyhow::{Result, bail, ensure};
use onecat_ops::OnecatDtype;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatStream};
use onecat_weights::WeightArena;
use onecat_weights::dflash2_int8::{M8_META_TENSOR, M8Meta, m8_names, m8_packable, m8_scale_bytes};

use crate::LinearWeight;

/// An INT8 copy of an `n` x `k` projection: per-row codes in the kernel's tile layout and one FP16
/// scale per row and 128 values of K, both inside the weight arena.
#[derive(Clone, Copy)]
pub struct M8Weight {
    pub codes: DevicePtr,
    pub scales_f16: DevicePtr,
    pub n: i32,
    pub k: i32,
}

/// How to make the pack the loader asks for, named in every message that refuses one: the CLI
/// packs every model's drafter unbounded; the GLM-5.3-Flash drafter has its own packer, which
/// takes the number of sequences the run drafts for.
const REPACK_HINT: &str = "pack the drafter again: `onecat pack --model <model dir> --dflash2-dir <drafter dir> --out <pack dir> ...` (every model but GLM-5.3-Flash), or `pack_glm5_drafter(drafter_dir, model_dir, out_dir, max_sequences)` (GLM-5.3-Flash)";

/// Reads `dflash2.m8.meta`. A pack without it predates the INT8 copies and must be packed again.
pub(crate) fn read_m8_meta(arena: &WeightArena, stream: OnecatStream) -> Result<M8Meta> {
    let Some((_, ptr)) = arena.get_opt(M8_META_TENSOR) else {
        bail!(
            "the DFlash2 pack has no '{M8_META_TENSOR}': it predates the INT8 copies in the pack; {REPACK_HINT}"
        );
    };
    let values = ops_mem::read_device_vec::<i32>(DevicePtr::from_raw(ptr), 2, stream)?;
    M8Meta::decode(&values)
}

/// The draft rows of this run (`rows_per_sequence` per sequence) must not exceed what the pack was
/// made for: above it the pack may have left out FP16 tensors the run needs.
pub(crate) fn check_pack_rows(
    meta: &M8Meta,
    draft_rows: usize,
    rows_per_sequence: usize,
) -> Result<()> {
    ensure!(
        draft_rows <= meta.max_draft_rows,
        "this run drafts up to {draft_rows} rows per round but the DFlash2 pack serves at most {}; {REPACK_HINT}, for {} sequences ({draft_rows} rows) or run with fewer",
        meta.max_draft_rows,
        draft_rows.div_ceil(rows_per_sequence)
    );
    Ok(())
}

/// The INT8 copy `prefix` of the pack. `expected` is the `(n, k)` the model's dimensions give: the
/// copy is then required when that shape has one (`None` there means a pack from an older packer)
/// and must have exactly that shape.
pub(crate) fn resolve_m8(
    arena: &WeightArena,
    prefix: &str,
    expected: Option<(usize, usize)>,
) -> Result<Option<M8Weight>> {
    let (codes_name, scales_name) = m8_names(prefix);
    let Some((codes, codes_ptr)) = arena.get_opt(&codes_name) else {
        if let Some((n, k)) = expected
            && m8_packable(n, k)
        {
            bail!("the DFlash2 pack has no INT8 copy '{prefix}' ({n} x {k}); {REPACK_HINT}");
        }
        return Ok(None);
    };
    let (scales, scales_ptr) = arena.get(&scales_name)?;
    ensure!(
        codes.dtype == OnecatDtype::ONECAT_DTYPE_UINT8 && codes.shape.len() == 2,
        "'{codes_name}' is not a 2-D uint8 tensor"
    );
    let (n, k) = (codes.shape[0] as usize, codes.shape[1] as usize);
    ensure!(
        m8_packable(n, k),
        "'{codes_name}' has the shape {n} x {k}, which has no INT8 copy"
    );
    ensure!(
        scales.dtype == OnecatDtype::ONECAT_DTYPE_FP16
            && scales.nbytes as usize == m8_scale_bytes(n, k),
        "'{scales_name}' does not hold the scales of {n} x {k}"
    );
    if let Some(want) = expected {
        ensure!(
            want == (n, k),
            "'{prefix}' is {n} x {k}, the model needs {} x {}",
            want.0,
            want.1
        );
    }
    Ok(Some(M8Weight {
        codes: DevicePtr::from_raw(codes_ptr),
        scales_f16: DevicePtr::from_raw(scales_ptr),
        n: n as i32,
        k: k as i32,
    }))
}

/// The FP16 projection `prefix` where the pack keeps it. A pack leaves it out only for a
/// projection that has an INT8 copy (`m8`); with neither there is nothing to run.
pub(crate) fn resolve_projection(
    arena: &WeightArena,
    prefix: &str,
    m8: Option<&M8Weight>,
) -> Result<Option<LinearWeight>> {
    match LinearWeight::resolve_opt(arena, prefix) {
        Some(weight) => Ok(Some(weight)),
        None if m8.is_some() => Ok(None),
        None => bail!("the DFlash2 pack holds neither FP16 nor INT8 weights for '{prefix}'"),
    }
}

/// Rows of each part of a concatenated INT8 copy (`q|k|v`, `k|v`), in units of `head_dim`.
pub(crate) fn split_rows<const N: usize>(
    m8: Option<&M8Weight>,
    heads: [i32; N],
    head_dim: i32,
) -> Result<[i32; N]> {
    let Some(weight) = m8 else {
        return Ok([0; N]);
    };
    let rows = heads.map(|h| h * head_dim);
    ensure!(
        rows.iter().sum::<i32>() == weight.n,
        "INT8 copy of {} rows does not split into {rows:?}",
        weight.n
    );
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_above_the_rows_of_the_pack_is_refused_with_both_numbers() {
        let pack = M8Meta {
            max_draft_rows: 8,
            o_scaled: true,
        };
        assert!(check_pack_rows(&pack, 8, 8).is_ok());
        let err = check_pack_rows(&pack, 16, 8).unwrap_err().to_string();
        assert!(err.contains("16 rows per round"), "{err}");
        assert!(err.contains("at most 8"), "{err}");
        // The way out: the command, and the number of sequences to pack for.
        assert!(err.contains("onecat pack --model"), "{err}");
        assert!(
            err.contains("pack_glm5_drafter(drafter_dir, model_dir, out_dir, max_sequences)"),
            "{err}"
        );
        assert!(err.contains("for 2 sequences (16 rows)"), "{err}");
    }
}
