// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Where the cos/sin rows of the drafter's positions come from: a table of every position up to
// the context, written once, or (`DFlash2HostConfig::rope_rows_per_step`) the rows of a step's
// positions, computed when the step runs. A table costs `context * head_dim * 4` bytes, which a
// long context cannot spare; the rows of a step are the same bits
// (`onecat_ops::attention::rope_fill_fp64_rows`), and the kernels that read them take the row
// numbers in place of the positions.

use anyhow::{Result, bail, ensure};
use onecat_ops::attention::{self as ops_attn, RopeFp64Table};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

/// The cos/sin rows of the drafter's positions.
pub enum DFlash2Rope {
    /// The rows of every position up to the context.
    Table(DeviceBuffer),
    /// No table: the rows of a step are computed into a buffer of the step's owner
    /// (`alloc_step_rows`).
    PerStep(RopeRowSource),
}

/// What the rows of a step are computed from.
pub struct RopeRowSource {
    /// `0..max_rows` as i32: the positions a kernel reads the rows of a step with.
    row_numbers: DeviceBuffer,
    max_rows: usize,
    /// The table the rows are rows of.
    table: RopeFp64Table,
}

/// A step of an engine without a table that was handed no buffer for its rows.
const NO_STEP_ROWS: &str =
    "the drafter keeps no cos/sin table and the step brought no buffer for its rows";

/// What the kernels of one step read: the cos/sin rows and the positions into them.
#[derive(Debug, Clone, Copy)]
pub struct StepRope {
    pub cos_sin_cache: DevicePtr,
    pub positions: DevicePtr,
}

impl DFlash2Rope {
    /// The rows for positions below `max_position`: the table, or with `per_step` the source of the
    /// rows of steps of up to `max_step_rows` positions.
    pub(super) fn init(
        sess: &Session,
        per_step: bool,
        max_position: usize,
        max_step_rows: usize,
        rotary_dim: i32,
        theta: f64,
        stream: OnecatStream,
    ) -> Result<Self> {
        // The drafter's positions are not YaRN-scaled.
        let table = RopeFp64Table {
            max_position: i32::try_from(max_position)?,
            rotary_dim,
            rope_theta: theta,
            yarn_factor: 1.0,
            yarn_original_max_position: 0,
        };
        if !per_step {
            let rows = sess.alloc_buffer(max_position * usize::try_from(rotary_dim)? * 4)?;
            ops_attn::rope_init_fp64_cache_ex(
                DeviceMutPtr::from_buf(&rows),
                table.max_position,
                table.rotary_dim,
                table.rope_theta,
                table.yarn_factor,
                table.yarn_original_max_position,
                stream,
            )?;
            return Ok(Self::Table(rows));
        }
        let numbers: Vec<i32> = (0..i32::try_from(max_step_rows)?).collect();
        let row_numbers = sess.alloc_buffer(max_step_rows * 4)?;
        row_numbers.copy_from_host_slice(&numbers, stream)?;
        // The copy reads `numbers`: it has to be through before they go.
        ops_mem::stream_sync(stream)?;
        Ok(Self::PerStep(RopeRowSource {
            row_numbers,
            max_rows: max_step_rows,
            table,
        }))
    }

    /// Bytes this holds on the card: the table, or the row numbers.
    pub fn device_bytes(&self) -> usize {
        match self {
            Self::Table(table) => table.len(),
            Self::PerStep(source) => source.row_numbers.len(),
        }
    }

    /// A buffer for the rows of steps of up to `rows` positions; `None` where the table holds the
    /// rows of every position.
    pub fn alloc_step_rows(&self, sess: &Session, rows: usize) -> Result<Option<DeviceBuffer>> {
        let Self::PerStep(source) = self else {
            return Ok(None);
        };
        ensure!(
            rows <= source.max_rows,
            "a step of {rows} positions is longer than the {} the drafter's cos/sin rows are \
             numbered for",
            source.max_rows
        );
        Ok(Some(sess.alloc_buffer(rows * source.row_bytes()?)?))
    }

    /// What the kernels of a step over the positions at `positions` read: the table and the
    /// positions, or the step's rows (`rows`, from `alloc_step_rows`, computed by `fill_step`)
    /// and their numbers.
    pub(super) fn step(
        &self,
        positions: DevicePtr,
        rows: Option<&DeviceBuffer>,
    ) -> Result<StepRope> {
        match (self, rows) {
            (Self::Table(table), _) => Ok(StepRope {
                cos_sin_cache: DevicePtr::from_buf(table),
                positions,
            }),
            (Self::PerStep(source), Some(rows)) => Ok(StepRope {
                cos_sin_cache: DevicePtr::from_buf(rows),
                positions: DevicePtr::from_buf(&source.row_numbers),
            }),
            (Self::PerStep(_), None) => bail!(NO_STEP_ROWS),
        }
    }

    /// Computes the rows of the `num` positions at `positions` into `rows` on `stream`, ahead of
    /// the kernels of the step that follow on it. Nothing to compute where the table holds them.
    pub(super) fn fill_step(
        &self,
        positions: DevicePtr,
        num: i32,
        rows: Option<&DeviceBuffer>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Self::PerStep(source) = self else {
            return Ok(());
        };
        let Some(rows) = rows else {
            bail!(NO_STEP_ROWS)
        };
        let count = usize::try_from(num)?;
        // A buffer of `alloc_step_rows` holds no more rows than are numbered.
        ensure!(
            count * source.row_bytes()? <= rows.len(),
            "a step of {count} positions does not fit the buffer for its cos/sin rows ({} B)",
            rows.len()
        );
        ops_attn::rope_fill_fp64_rows(
            DeviceMutPtr::from_buf(rows),
            positions,
            num,
            &source.table,
            stream,
        )
    }
}

impl RopeRowSource {
    /// Bytes of the cos/sin row of one position.
    fn row_bytes(&self) -> Result<usize> {
        Ok(usize::try_from(self.table.rotary_dim)? * 4)
    }
}
