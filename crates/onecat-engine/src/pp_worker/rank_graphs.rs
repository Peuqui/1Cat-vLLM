// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::stage_worker::StageRankInit;

/// The CUDA graphs a stage can run: those every one of its ranks has captured. The master picks the
/// graph of a step from what the stage reports, and every rank must have it. The ranks capture in
/// lockstep, so their lists agree today; the stage reports what all of them hold rather than rank 0's.
pub(super) struct RankGraphs {
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
}

impl RankGraphs {
    pub(super) fn common(reports: &[StageRankInit]) -> Self {
        Self {
            captured_buckets: common_to_all(reports, |r| &r.captured_buckets),
            captured_verify_buckets: common_to_all(reports, |r| &r.captured_verify_buckets),
            captured_verify_shapes: common_to_all(reports, |r| &r.captured_verify_shapes),
        }
    }
}

/// The entries of rank 0's list that every other rank's list holds too, in rank 0's order.
fn common_to_all<T: PartialEq + Clone>(
    reports: &[StageRankInit],
    list: impl Fn(&StageRankInit) -> &Vec<T>,
) -> Vec<T> {
    let mut common = reports.first().map(&list).cloned().unwrap_or_default();
    for report in reports.iter().skip(1) {
        common.retain(|entry| list(report).contains(entry));
    }
    common
}
