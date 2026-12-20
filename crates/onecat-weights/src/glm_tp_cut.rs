// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Cuts one prepared GLM-5.3 tensor into the slices of the ranks of a stage.
//
// The rule of a cut is the `onecat_plan::TpSplit` the tensor list states for the tensor; this file
// only moves bytes by it. A tensor is seen as `[rows, cols]` (a vector is `[len, 1]`, a tensor of
// more dimensions folds all but its last into the rows), and the number of bytes per element
// follows from the byte count, so no second table of element types exists here.

use anyhow::{Context, Result, bail, ensure};
use onecat_plan::{TpSplit, split_extent};

use crate::pack_dsv41_layers::PreparedRepEntry;
use crate::pack_qwen4_aux::{row_slice_bytes, split_cols_tp};

/// The bytes of one tensor on the ranks of a stage.
pub(crate) enum RankBytes {
    /// Every rank holds these bytes (a replicated tensor, or any tensor of a one-card stage).
    Whole(Vec<u8>),
    /// Rank `r` holds element `r`; all slices are equally long.
    PerRank(Vec<Vec<u8>>),
}

impl RankBytes {
    /// The bytes rank `rank` holds.
    pub(crate) fn of(&self, rank: usize) -> Result<&[u8]> {
        match self {
            Self::Whole(bytes) => Ok(bytes),
            Self::PerRank(slices) => slices
                .get(rank)
                .map(Vec::as_slice)
                .with_context(|| format!("no slice for rank {rank} of {}", slices.len())),
        }
    }

    /// Bytes one rank holds.
    pub(crate) fn nbytes(&self) -> usize {
        match self {
            Self::Whole(bytes) => bytes.len(),
            Self::PerRank(slices) => slices.first().map_or(0, Vec::len),
        }
    }
}

/// A tensor as the ranks hold it: the shape is one rank's.
pub(crate) struct CutEntry {
    pub(crate) name: String,
    pub(crate) dtype: &'static str,
    pub(crate) layout: &'static str,
    pub(crate) shape: Vec<i64>,
    pub(crate) bytes: RankBytes,
}

/// `[rows, cols]` of a tensor of `shape`.
fn view(name: &str, shape: &[i64]) -> Result<(usize, usize)> {
    let dims = shape
        .iter()
        .map(|&d| usize::try_from(d).with_context(|| format!("'{name}': negative dimension {d}")))
        .collect::<Result<Vec<_>>>()?;
    match dims.split_last() {
        None => bail!("'{name}' is a scalar and has no rows to cut"),
        Some((_, [])) => Ok((dims.iter().product(), 1)),
        Some((&cols, leading)) => Ok((leading.iter().product(), cols)),
    }
}

/// Bytes per element of `bytes` holding `rows * cols` elements.
fn element_bytes(name: &str, bytes: &[u8], rows: usize, cols: usize) -> Result<usize> {
    let elements = rows * cols;
    ensure!(
        elements > 0 && bytes.len().is_multiple_of(elements),
        "'{name}': {} bytes are no whole number of {elements} elements",
        bytes.len()
    );
    Ok(bytes.len() / elements)
}

/// The slices of `[rows, cols]` elements of `element` bytes, one per rank. The divided rows come
/// first, then the `replicated_rows` every rank holds whole.
fn cut_rows(
    bytes: &[u8],
    (rows, cols): (usize, usize),
    element: usize,
    replicated_rows: usize,
    local_rows: usize,
    width: usize,
) -> Result<Vec<Vec<u8>>> {
    let divided = local_rows - replicated_rows;
    let shape = [rows, cols];
    (0..width)
        .map(|rank| {
            let mut slice =
                row_slice_bytes(bytes, &shape, element, rank * divided, divided)?.to_vec();
            slice.extend_from_slice(row_slice_bytes(
                bytes,
                &shape,
                element,
                rows - replicated_rows,
                replicated_rows,
            )?);
            Ok(slice)
        })
        .collect()
}

/// `entry` cut by `split` for a stage of `width` cards. A tensor the split leaves whole stays one
/// copy of bytes.
pub(crate) fn cut_entry(entry: PreparedRepEntry, split: TpSplit, width: usize) -> Result<CutEntry> {
    let PreparedRepEntry {
        name,
        bytes,
        dtype,
        layout,
        shape,
    } = entry;
    if split.holds_whole(width) {
        return Ok(CutEntry {
            name,
            dtype,
            layout,
            shape,
            bytes: RankBytes::Whole(bytes),
        });
    }
    let (rows, cols) = view(&name, &shape)?;
    let element = element_bytes(&name, &bytes, rows, cols)?;
    let (local_rows, local_cols) = split
        .local_shape(rows, cols, width)
        .with_context(|| format!("'{name}' {shape:?}"))?;
    let mut local_shape = shape.clone();
    let slices = match split {
        TpSplit::Cols => {
            let Some(last) = local_shape.last_mut() else {
                bail!("'{name}' has no columns to cut");
            };
            *last = local_cols as i64;
            split_cols_tp(&bytes, rows, cols, element, width)?
        }
        TpSplit::Rows | TpSplit::RowsThenReplicated { .. } => {
            let replicated_rows = match split {
                TpSplit::RowsThenReplicated { replicated_rows } => replicated_rows,
                _ => 0,
            };
            // A tensor of up to two dimensions has the rows of the view as its first dimension. One
            // of more keeps its trailing dimensions, so its leading dimension (the heads of
            // `kv_b_proj_uk`) is the one that divides.
            let leading = match shape.as_slice() {
                [] | [_] | [_, _] => local_rows,
                [first, ..] => split_extent(
                    usize::try_from(*first)
                        .with_context(|| format!("'{name}': negative leading dimension"))?,
                    width,
                    "leading dimension",
                )
                .with_context(|| format!("'{name}' {shape:?}"))?,
            };
            let Some(first) = local_shape.first_mut() else {
                bail!("'{name}' has no rows to cut");
            };
            *first = leading as i64;
            cut_rows(
                &bytes,
                (rows, cols),
                element,
                replicated_rows,
                local_rows,
                width,
            )?
        }
        TpSplit::Replicated => bail!("'{name}': a replicated tensor is not cut"),
    };
    Ok(CutEntry {
        name,
        dtype,
        layout,
        shape: local_shape,
        bytes: RankBytes::PerRank(slices),
    })
}

/// `parts` stacked under `name` along the first dimension, rank by rank: every rank's slice is
/// its slices of the parts in order. The parts share dtype, layout, trailing dimensions and the
/// way they are held (all whole, or all cut).
pub(crate) fn stack_cut_rows(parts: Vec<CutEntry>, name: String) -> Result<CutEntry> {
    let mut parts = parts.into_iter();
    let Some(first) = parts.next() else {
        bail!("'{name}': nothing to stack");
    };
    let mut stacked = CutEntry { name, ..first };
    for part in parts {
        let compatible = matches!(
            (&stacked.bytes, &part.bytes),
            (RankBytes::Whole(_), RankBytes::Whole(_))
                | (RankBytes::PerRank(_), RankBytes::PerRank(_))
        );
        ensure!(
            compatible
                && part.dtype == stacked.dtype
                && part.layout == stacked.layout
                && part.shape.get(1..) == stacked.shape.get(1..),
            "'{}': cannot stack '{}' ({:?}) onto {:?}",
            stacked.name,
            part.name,
            part.shape,
            stacked.shape
        );
        let (Some(rows), Some(extra)) = (stacked.shape.first_mut(), part.shape.first()) else {
            bail!("'{}': a scalar cannot be stacked", stacked.name);
        };
        *rows += extra;
        match (&mut stacked.bytes, part.bytes) {
            (RankBytes::Whole(all), RankBytes::Whole(more)) => all.extend(more),
            (RankBytes::PerRank(all), RankBytes::PerRank(more)) => {
                ensure!(
                    all.len() == more.len(),
                    "'{}': rank counts differ",
                    stacked.name
                );
                for (slice, extra) in all.iter_mut().zip(more) {
                    slice.extend(extra);
                }
            }
            _ => bail!("'{}': parts are held differently", stacked.name),
        }
    }
    Ok(stacked)
}

/// Stacks entries along dim 0 (`[part0 | part1 | …]`) under `name`. All parts must share dtype,
/// layout and every dimension but the first.
pub(crate) fn stack_prepared_rows(
    parts: Vec<PreparedRepEntry>,
    name: String,
) -> Result<PreparedRepEntry> {
    let mut parts = parts.into_iter();
    let Some(first) = parts.next() else {
        bail!("'{name}': nothing to stack");
    };
    let mut merged = PreparedRepEntry { name, ..first };
    for part in parts {
        ensure!(
            part.shape.get(1..) == merged.shape.get(1..)
                && part.dtype == merged.dtype
                && part.layout == merged.layout,
            "'{}': cannot stack '{}' ({:?}) onto {:?}",
            merged.name,
            part.name,
            part.shape,
            merged.shape
        );
        let (Some(rows), Some(extra)) = (merged.shape.first_mut(), part.shape.first()) else {
            bail!("'{}': a scalar cannot be stacked", merged.name);
        };
        *rows += extra;
        merged.bytes.extend_from_slice(&part.bytes);
    }
    Ok(merged)
}

/// `parts` stacked into the tensor `name` that `split` cuts. A stacked tensor is cut part by part
/// (every rank holds its slice of each part, in order), except `RowsThenReplicated`, whose
/// replicated rows are the tail of the stacked tensor: that one is stacked first and cut whole.
pub(crate) fn cut_stacked(
    parts: Vec<PreparedRepEntry>,
    name: String,
    split: TpSplit,
    width: usize,
) -> Result<CutEntry> {
    match split {
        TpSplit::RowsThenReplicated { .. } => {
            cut_entry(stack_prepared_rows(parts, name)?, split, width)
        }
        _ => stack_cut_rows(
            parts
                .into_iter()
                .map(|part| cut_entry(part, split, width))
                .collect::<Result<_>>()?,
            name,
        ),
    }
}

/// A scale tensor must follow the cut of its weight: one rank's weight rows and columns are the
/// scale grid's slice times the block. Checked for the weight `[n, k]` with scales `[sn, sk]`.
pub(crate) fn check_scale_follows_weight(
    name: &str,
    weight: (usize, usize),
    scales: (usize, usize),
    split: TpSplit,
    width: usize,
) -> Result<()> {
    ensure!(
        scales.0 > 0 && scales.1 > 0,
        "'{name}': a {} x {} scale grid holds no scale for the {} x {} weight",
        scales.0,
        scales.1,
        weight.0,
        weight.1
    );
    let (block_n, block_k) = (weight.0 / scales.0, weight.1 / scales.1);
    let cut = |(rows, cols): (usize, usize)| {
        split
            .local_shape(rows, cols, width)
            .with_context(|| format!("'{name}': a {rows} x {cols} grid"))
    };
    let (local_weight, local_scales) = (cut(weight)?, cut(scales)?);
    ensure!(
        local_weight == (local_scales.0 * block_n, local_scales.1 * block_k),
        "'{name}': a rank's {local_weight:?} weight is no whole number of {block_n} x {block_k} scale blocks \
         ({local_scales:?} scales per rank)"
    );
    Ok(())
}

#[cfg(test)]
#[path = "glm_tp_cut_tests.rs"]
mod tests;
