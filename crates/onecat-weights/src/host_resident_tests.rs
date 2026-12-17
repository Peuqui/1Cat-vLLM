// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — CPU tests of the host-resident tensor layout (cut spans, shifted offsets, payload
// segments). The GPU tests of the loader itself are in `host_resident_gpu_tests.rs`.

use super::*;
use crate::format::{OnecwManifest, OnecwTensorMeta};

fn meta(name: &str, offset: u64, nbytes: u64, layout: &str) -> OnecwTensorMeta {
    OnecwTensorMeta {
        name: name.to_string(),
        offset,
        nbytes,
        dtype: "fp16".to_string(),
        layout: layout.to_string(),
        shape: vec![1, (nbytes / 2) as i64],
        replicated: false,
        fnv64: 0,
        global_scale: 1.0,
    }
}

/// `a` (300 B -> 512 B span), `embed` (1000 B -> 1024 B span), `b` (256 B), `c` (10 B).
fn manifest() -> OnecwManifest {
    OnecwManifest {
        format: "1cw".to_string(),
        model_arch: "test".to_string(),
        rank: 0,
        world_size: 1,
        tp_size: 1,
        pp_size: 1,
        arena_bytes: 2048,
        replicated_bytes: 1536,
        file_data_offset_in_arena: 0,
        data_bytes: 2048,
        tensors: vec![
            meta("a", 0, 300, "row_major"),
            meta("embed", 512, 1000, "row_major"),
            meta("b", 1536, 256, "row_major"),
            meta("c", 1792, 10, "row_major"),
        ],
    }
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

#[test]
fn the_cut_shrinks_the_arena_and_moves_later_tensors_down_keeping_alignment() {
    let mut m = manifest();
    let layout = HostResidentLayout::resolve(&m, &names(&["embed"])).unwrap();
    layout.apply(&mut m);

    assert_eq!(m.arena_bytes, 2048 - 1024);
    assert_eq!(m.replicated_bytes, 1536 - 1024);
    let offsets: Vec<(&str, u64)> = m
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.offset))
        .collect();
    assert_eq!(offsets, vec![("a", 0), ("b", 512), ("c", 768)]);
    assert!(m.tensors.iter().all(|t| t.offset % 256 == 0));
}

#[test]
fn segments_cover_the_payload_exactly_and_route_the_cut_to_the_host() {
    let layout = HostResidentLayout::resolve(&manifest(), &names(&["embed"])).unwrap();
    let segments = layout.segments(0, 2048);
    assert_eq!(
        segments,
        vec![
            Segment::Arena {
                file_rel: 0,
                len: 512,
                arena_offset: 0
            },
            Segment::Host {
                file_rel: 512,
                len: 1000,
                host_index: 0
            },
            Segment::Arena {
                file_rel: 1536,
                len: 512,
                arena_offset: 512
            },
        ]
    );
    // The arena segments fill the shrunken arena without a gap.
    let arena_total: usize = segments
        .iter()
        .map(|s| match s {
            Segment::Arena { len, .. } => *len,
            Segment::Host { .. } => 0,
        })
        .sum();
    assert_eq!(arena_total as u64, 2048 - 1024);
}

#[test]
fn a_cut_at_the_very_start_or_end_leaves_no_empty_segment() {
    let mut first = manifest();
    first.tensors = vec![
        meta("embed", 0, 512, "row_major"),
        meta("b", 512, 256, "row_major"),
    ];
    first.arena_bytes = 768;
    let layout = HostResidentLayout::resolve(&first, &names(&["embed"])).unwrap();
    assert_eq!(
        layout.segments(0, 768),
        vec![
            Segment::Host {
                file_rel: 0,
                len: 512,
                host_index: 0
            },
            Segment::Arena {
                file_rel: 512,
                len: 256,
                arena_offset: 0
            },
        ]
    );
    let last = HostResidentLayout::resolve(&manifest(), &names(&["c"])).unwrap();
    let segments = last.segments(0, 1802);
    assert!(matches!(
        segments.last(),
        Some(Segment::Host { len: 10, .. })
    ));
}

#[test]
fn a_ranks_file_that_omits_the_replicated_prefix_starts_the_payload_mid_arena() {
    let mut m = manifest();
    m.file_data_offset_in_arena = 512;
    m.data_bytes = 1536;
    let layout = HostResidentLayout::resolve(&m, &names(&["embed"])).unwrap();
    layout.apply(&mut m);
    assert_eq!(m.file_data_offset_in_arena, 512);
    assert_eq!(
        layout.segments(512, 1536),
        vec![
            Segment::Host {
                file_rel: 0,
                len: 1000,
                host_index: 0
            },
            Segment::Arena {
                file_rel: 1024,
                len: 512,
                arena_offset: 512
            },
        ]
    );
}

#[test]
fn resolve_refuses_what_cannot_stay_in_host_ram() {
    let m = manifest();
    let missing = HostResidentLayout::resolve(&m, &names(&["nope"])).unwrap_err();
    assert!(missing.to_string().contains("not in the .1cw pack"));

    let mut quant = manifest();
    quant.tensors[1].layout = "nvfp4_raw".to_string();
    let err = HostResidentLayout::resolve(&quant, &names(&["embed"])).unwrap_err();
    assert!(err.to_string().contains("only raw row-major"), "{err}");

    // Omitted from this rank's file (replicated prefix of a rank > 0).
    let mut omitted = manifest();
    omitted.file_data_offset_in_arena = 1536;
    let err = HostResidentLayout::resolve(&omitted, &names(&["embed"])).unwrap_err();
    assert!(
        err.to_string().contains("not stored in this rank's file"),
        "{err}"
    );

    let twice = HostResidentLayout::resolve(&m, &names(&["embed", "embed"])).unwrap_err();
    assert!(twice.to_string().contains("listed twice"));

    assert!(
        HostResidentLayout::resolve(&m, &[])
            .unwrap()
            .spans()
            .is_empty()
    );
}
