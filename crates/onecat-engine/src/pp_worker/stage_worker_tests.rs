// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What a stage checks for its own width, whatever its neighbours' widths are: the packs it loads and
// the graphs its ranks can run.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_plan::{EngineConfig, StageLayout};
use onecat_weights::{
    LoadTimings, ONECW_DATA_ALIGN, ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION, OnecwHeader,
};

use super::rank_graphs::RankGraphs;
use super::stage_worker::StageRankInit;
use super::stage_worker_init::validate_stage_packs;

fn rank_init(rank: usize, buckets: &[usize], shapes: &[(usize, usize)]) -> StageRankInit {
    StageRankInit {
        rank,
        timings: LoadTimings::default(),
        graph_s: 0.0,
        captured_buckets: buckets.to_vec(),
        captured_verify_buckets: buckets.to_vec(),
        captured_verify_shapes: shapes.to_vec(),
        has_draft: false,
        spec_profile: None,
        has_vision_tower: false,
        usable_kv_blocks: 0,
        usable_gdn_slots: 0,
        num_prefix_slots: 0,
        l2_state_slots: 0,
        graph_max_kv_len: 0,
        recv_ring_info: None,
        pd_kv_view: None,
    }
}

#[test]
fn a_stage_runs_only_the_graphs_every_rank_has_captured() {
    let reports = [
        rank_init(0, &[1, 2, 4, 8], &[(1, 4), (2, 4)]),
        rank_init(1, &[1, 2, 8], &[(2, 4)]),
    ];
    let graphs = RankGraphs::common(&reports);
    assert_eq!(graphs.captured_buckets, vec![1, 2, 8]);
    assert_eq!(graphs.captured_verify_buckets, vec![1, 2, 8]);
    assert_eq!(graphs.captured_verify_shapes, vec![(2, 4)]);
    // A rank beyond the second counts as well.
    let three = [
        rank_init(0, &[1, 2, 4, 8], &[(2, 4)]),
        rank_init(1, &[1, 2, 4, 8], &[(2, 4)]),
        rank_init(2, &[2, 4], &[]),
    ];
    let graphs = RankGraphs::common(&three);
    assert_eq!(graphs.captured_buckets, vec![2, 4]);
    assert!(graphs.captured_verify_shapes.is_empty());
    // One rank is the plain case: the stage's graphs are that rank's.
    let single = RankGraphs::common(&reports[..1]);
    assert_eq!(single.captured_buckets, vec![1, 2, 4, 8]);
}

/// A fresh, empty directory for one pack; removed when the guard goes.
struct PackDir(PathBuf);

impl PackDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat-stage-pack-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    /// `rank{rank}.1cw` of a pack cut for `stage` of a pipeline of `pp` stages whose stage is `tp`
    /// cards wide: only the header is real.
    fn with_rank(self, rank: u32, tp: u32, pp: u32, stage: u32) -> Self {
        let header = OnecwHeader {
            magic: ONECW_MAGIC,
            version: ONECW_VERSION,
            header_bytes: ONECW_HEADER_BYTES,
            manifest_offset: 80,
            manifest_bytes: 2,
            data_offset: ONECW_DATA_ALIGN,
            data_bytes: 16,
            manifest_fnv64: 0,
            rank,
            world_size: tp,
            tp_size: tp,
            pp_size: pp,
            flags: 0,
            reserved: stage,
        };
        let mut file = vec![0u8; (ONECW_DATA_ALIGN + 16) as usize];
        file[..80].copy_from_slice(&header.to_bytes());
        file[80..82].copy_from_slice(b"{}");
        fs::write(self.0.join(format!("rank{rank}.1cw")), file).unwrap();
        self
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for PackDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn check(widths: &str, pp_stage: usize, pack: &PackDir) -> anyhow::Result<()> {
    let config = EngineConfig {
        stage_layout: StageLayout::parse(widths)?.at_stage(pp_stage)?,
        pack_dir: pack.path().to_path_buf(),
        ..EngineConfig::default()
    };
    validate_stage_packs(&config, config.tp_size()).map(|_| ())
}

#[test]
fn a_two_rank_stage_and_a_one_rank_stage_each_check_their_own_pack() {
    let narrow = PackDir::new().with_rank(0, 1, 3, 0);
    let wide = PackDir::new().with_rank(0, 2, 3, 1).with_rank(1, 2, 3, 1);
    check("1,2,2", 0, &narrow).unwrap();
    check("1,2,2", 1, &wide).unwrap();
}

#[test]
fn a_pack_cut_for_another_width_or_stage_is_refused_naming_the_stage() {
    let narrow = PackDir::new().with_rank(0, 1, 3, 0);
    let wide = PackDir::new().with_rank(0, 2, 3, 1).with_rank(1, 2, 3, 1);
    // The two-card pack at the one-card stage: its header says two cards.
    let err = format!("{:#}", check("1,2,2", 0, &wide).unwrap_err());
    assert!(err.contains("pipeline stage 0 (TP1)"), "{err}");
    // The one-card pack at a two-card stage: its header says one card.
    let err = format!("{:#}", check("1,2,2", 1, &narrow).unwrap_err());
    assert!(
        err.contains("pipeline stage 1 (TP2)") && err.contains("expected rank 0 of 2, TP=2"),
        "{err}"
    );
    // A two-card stage missing the file of its second rank.
    let lone = PackDir::new().with_rank(0, 2, 3, 1);
    let err = format!("{:#}", check("1,2,2", 1, &lone).unwrap_err());
    assert!(
        err.contains("pipeline stage 1 (TP2)") && err.contains("rank1.1cw"),
        "{err}"
    );
    // The pack of stage 1 at stage 2, which is just as wide.
    let err = format!("{:#}", check("1,2,2", 2, &wide).unwrap_err());
    assert!(err.contains("pipeline stage 2 (TP2)"), "{err}");
}
