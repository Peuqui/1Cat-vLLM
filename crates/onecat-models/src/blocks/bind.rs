// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Binding of the tensors of a `WeightArena` a block reads by name, checked against what its
// kernels expect.

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatDtype};
use onecat_weights::{LinearWeight, LoadedTensor, WeightArena};

pub(crate) const FP16: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP16;
pub(crate) const FP32: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP32;

/// Binds tensor `name` of `arena` when it has `dtype` and `shape`. The kernels read it through a
/// raw pointer and trust both, so a pack that stores it otherwise is refused here.
pub(crate) fn bind_tensor(
    arena: &WeightArena,
    name: &str,
    dtype: OnecatDtype,
    shape: &[i64],
) -> Result<DevicePtr> {
    let (meta, ptr) = arena.get(name)?;
    check_tensor(meta, dtype, shape)?;
    Ok(DevicePtr::from_raw(ptr))
}

/// Binds the linear `name` of `arena` when it maps `k` inputs to `n` outputs.
pub(crate) fn bind_linear(arena: &WeightArena, name: &str, n: i32, k: i32) -> Result<LinearWeight> {
    let weight = LinearWeight::resolve(arena, name)?;
    if (weight.out_features(), weight.in_features()) != (n, k) {
        bail!(
            "'{name}' is [{}, {}], expected [{n}, {k}]",
            weight.out_features(),
            weight.in_features()
        );
    }
    Ok(weight)
}

/// Binds the linear `name` (`[n, k]`) when the pack stores it as FP16, for a step whose GEMM runs
/// while the workspace holds other buffers: a quantised weight would write into them.
pub(crate) fn bind_fp16_linear(
    arena: &WeightArena,
    name: &str,
    n: i32,
    k: i32,
) -> Result<LinearWeight> {
    let weight = bind_tensor(
        arena,
        &format!("{name}.weight"),
        FP16,
        &[i64::from(n), i64::from(k)],
    )?;
    Ok(LinearWeight::Fp16 { weight, n, k })
}

/// Fails unless the pack stores `meta` as `dtype` of `shape`.
fn check_tensor(meta: &LoadedTensor, dtype: OnecatDtype, shape: &[i64]) -> Result<()> {
    if meta.dtype != dtype || meta.shape != shape {
        bail!(
            "'{}' is {:?} of shape {:?}, expected {dtype:?} of shape {shape:?}",
            meta.name,
            meta.dtype,
            meta.shape
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use onecat_ops::OnecatQuantLayout;

    use super::*;

    fn stored(dtype: OnecatDtype, shape: &[i64]) -> LoadedTensor {
        LoadedTensor {
            name: "layers.0.hc_attn_base".to_string(),
            offset: 0,
            nbytes: 0,
            dtype,
            ggml_type: None,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            shape: shape.to_vec(),
            replicated: true,
            global_scale: 1.0,
            quant_group_size: 0,
        }
    }

    /// The kernels read a bound tensor through a raw pointer: a pack that stores it in another
    /// dtype (FP16 where FP32 is read: half the bytes) or shape is refused, each on its own.
    #[test]
    fn a_tensor_of_another_dtype_or_shape_is_not_bound() {
        check_tensor(&stored(FP32, &[24]), FP32, &[24]).unwrap();
        let wrong_dtype = check_tensor(&stored(FP16, &[24]), FP32, &[24]).unwrap_err();
        assert!(
            wrong_dtype.to_string().contains("hc_attn_base"),
            "{wrong_dtype}"
        );
        assert!(check_tensor(&stored(FP32, &[12, 2]), FP32, &[24]).is_err());
        assert!(check_tensor(&stored(FP32, &[]), FP32, &[24]).is_err());
    }
}
