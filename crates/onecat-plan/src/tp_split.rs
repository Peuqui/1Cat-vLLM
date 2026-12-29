// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// How the cards of one tensor-parallel stage divide a packed tensor.
//
// The rule is the same for every model family: a stage of `width` cards either gives every rank
// the whole tensor or divides one axis of it into `width` equal slices. A family's tensor list
// states a `TpSplit` for every tensor it names; the planner sizes the bytes of one rank from it, and
// whatever cuts the slices takes the same value, so the two cannot disagree about a cut.

use anyhow::{Result, bail};

/// Which axis of a `[rows, cols]` tensor the cards of a stage divide (a vector is `[len, 1]`).
///
/// A tensor stacked from parts (a `q | k | v` projection, a `gate | up` projection) is cut part by
/// part: every rank holds its slice of each part, in the order of the parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpSplit {
    /// Every rank holds the whole tensor.
    Replicated,
    /// The rows are divided into `width` equal slices (output features, heads, the intermediate
    /// width of a gate and up projection).
    Rows,
    /// The columns are divided into `width` equal slices (the input features of an output
    /// projection or a down projection).
    Cols,
    /// Rows divided as in `Rows`, followed by `replicated_rows` rows every rank holds whole (a
    /// projection that stacks per-head rows on rows all heads share).
    RowsThenReplicated { replicated_rows: usize },
}

impl TpSplit {
    /// Whether every rank of a stage of `width` cards holds the whole tensor: a stage of one card
    /// holds everything whole, whatever the split says, and `Replicated` is whole at any width.
    pub fn holds_whole(self, width: usize) -> bool {
        width == 1 || self == Self::Replicated
    }

    /// Rows and columns one rank of a stage of `width` cards holds of a `[rows, cols]` tensor.
    /// Fails when the divided axis does not divide into `width` equal slices.
    pub fn local_shape(self, rows: usize, cols: usize, width: usize) -> Result<(usize, usize)> {
        match self {
            Self::Replicated => Ok((rows, cols)),
            Self::Rows => Ok((split_extent(rows, width, "rows")?, cols)),
            Self::Cols => Ok((rows, split_extent(cols, width, "columns")?)),
            Self::RowsThenReplicated { replicated_rows } => {
                let Some(divided) = rows.checked_sub(replicated_rows) else {
                    bail!("{rows} rows hold fewer than the {replicated_rows} replicated rows");
                };
                Ok((
                    split_extent(divided, width, "rows")? + replicated_rows,
                    cols,
                ))
            }
        }
    }
}

/// `total / width`, failing unless `width` divides `total`; `what` names the divided quantity.
pub fn split_extent(total: usize, width: usize, what: &str) -> Result<usize> {
    if width == 0 || !total.is_multiple_of(width) {
        bail!("{what} {total} do not divide into {width} equal slices");
    }
    Ok(total / width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_split_divides_its_own_axis() {
        assert_eq!(TpSplit::Replicated.local_shape(8, 6, 2).unwrap(), (8, 6));
        assert_eq!(TpSplit::Rows.local_shape(8, 6, 2).unwrap(), (4, 6));
        assert_eq!(TpSplit::Cols.local_shape(8, 6, 2).unwrap(), (8, 3));
        let mixed = TpSplit::RowsThenReplicated { replicated_rows: 4 };
        assert_eq!(mixed.local_shape(12, 6, 2).unwrap(), (8, 6));
        assert_eq!(mixed.local_shape(12, 6, 4).unwrap(), (6, 6));
    }

    #[test]
    fn a_tensor_is_whole_on_a_single_card_and_when_replicated() {
        let mixed = TpSplit::RowsThenReplicated { replicated_rows: 4 };
        for split in [TpSplit::Rows, TpSplit::Cols, mixed] {
            assert!(split.holds_whole(1));
            assert!(!split.holds_whole(2));
        }
        assert!(TpSplit::Replicated.holds_whole(1));
        assert!(TpSplit::Replicated.holds_whole(4));
    }

    #[test]
    fn a_stage_of_one_card_holds_every_tensor_whole() {
        for split in [
            TpSplit::Replicated,
            TpSplit::Rows,
            TpSplit::Cols,
            TpSplit::RowsThenReplicated { replicated_rows: 4 },
        ] {
            assert_eq!(split.local_shape(12, 7, 1).unwrap(), (12, 7), "{split:?}");
        }
    }

    #[test]
    fn an_axis_that_does_not_divide_is_an_error_that_names_it() {
        let rows = TpSplit::Rows.local_shape(7, 6, 2).unwrap_err().to_string();
        assert_eq!(rows, "rows 7 do not divide into 2 equal slices");
        let cols = TpSplit::Cols.local_shape(8, 5, 2).unwrap_err().to_string();
        assert_eq!(cols, "columns 5 do not divide into 2 equal slices");
        let mixed = TpSplit::RowsThenReplicated { replicated_rows: 4 };
        // Only the rows before the replicated ones are divided: 11 - 4 = 7.
        let odd = mixed.local_shape(11, 6, 2).unwrap_err().to_string();
        assert_eq!(odd, "rows 7 do not divide into 2 equal slices");
        let short = mixed.local_shape(3, 6, 2).unwrap_err().to_string();
        assert_eq!(short, "3 rows hold fewer than the 4 replicated rows");
    }

    #[test]
    fn a_width_of_zero_divides_nothing() {
        assert!(split_extent(8, 0, "rows").is_err());
        assert_eq!(split_extent(0, 2, "rows").unwrap(), 0);
        assert_eq!(split_extent(8, 8, "rows").unwrap(), 1);
    }
}
