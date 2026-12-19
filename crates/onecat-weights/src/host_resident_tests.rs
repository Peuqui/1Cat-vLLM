// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — CPU tests of the host-resident tensor layout (cut spans, shifted offsets, payload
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

/// The same manifest without a replicated prefix: every tensor is this rank's own shard.
fn sharded_manifest() -> OnecwManifest {
    OnecwManifest {
        replicated_bytes: 0,
        ..manifest()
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
    let layout = HostResidentLayout::resolve(&sharded_manifest(), &names(&["embed"])).unwrap();
    assert!(!layout.spans()[0].shared);
    let segments = layout.segments(0, 2048).unwrap();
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

/// A tensor of the replicated prefix is the same on every rank: its stretch of the file is skipped
/// and the ranks of a process read it once from rank 0's file into one shared buffer.
#[test]
fn a_shared_host_tensor_leaves_a_gap_in_the_payload_and_no_host_segment() {
    let layout = HostResidentLayout::resolve(&manifest(), &names(&["embed"])).unwrap();
    assert!(layout.spans()[0].shared);
    assert_eq!(
        layout.segments(0, 2048).unwrap(),
        vec![
            Segment::Arena {
                file_rel: 0,
                len: 512,
                arena_offset: 0
            },
            Segment::Arena {
                file_rel: 1536,
                len: 512,
                arena_offset: 512
            },
        ]
    );
    // `c` lies behind the prefix: a rank's own shard, never shared.
    let own = HostResidentLayout::resolve(&manifest(), &names(&["c"])).unwrap();
    assert!(!own.spans()[0].shared);
    // A tensor that ends past the prefix is not shared either.
    let mut straddling = manifest();
    straddling.replicated_bytes = 1024;
    let layout = HostResidentLayout::resolve(&straddling, &names(&["embed"])).unwrap();
    assert!(!layout.spans()[0].shared);
}

#[test]
fn a_host_tensor_past_the_payload_is_refused_with_its_name() {
    let layout = HostResidentLayout::resolve(&sharded_manifest(), &names(&["c"])).unwrap();
    let err = layout.segments(0, 1800).unwrap_err().to_string();
    assert!(err.contains("'c'"), "{err}");
    assert!(err.contains("past the 1800 bytes"), "{err}");
}

#[test]
fn a_cut_at_the_very_start_or_end_leaves_no_empty_segment() {
    let mut first = manifest();
    first.tensors = vec![
        meta("embed", 0, 512, "row_major"),
        meta("b", 512, 256, "row_major"),
    ];
    first.arena_bytes = 768;
    first.replicated_bytes = 0;
    let layout = HostResidentLayout::resolve(&first, &names(&["embed"])).unwrap();
    assert_eq!(
        layout.segments(0, 768).unwrap(),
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
    let segments = last.segments(0, 1802).unwrap();
    assert!(matches!(
        segments.last(),
        Some(Segment::Host { len: 10, .. })
    ));
}

#[test]
fn a_ranks_file_that_omits_part_of_the_replicated_prefix_starts_the_payload_mid_arena() {
    let mut m = manifest();
    m.file_data_offset_in_arena = 512;
    m.data_bytes = 1536;
    let layout = HostResidentLayout::resolve(&m, &names(&["embed"])).unwrap();
    layout.apply(&mut m);
    assert_eq!(m.file_data_offset_in_arena, 512);
    assert_eq!(
        layout.segments(512, 1536).unwrap(),
        vec![Segment::Arena {
            file_rel: 1024,
            len: 512,
            arena_offset: 512
        },]
    );
}

#[test]
fn a_vision_tensor_cannot_stay_in_host_ram_while_vision_is_switched_off() {
    // ONECAT_VISION=0 drops every vision tensor from the load; one that stays in host RAM would be
    // kept (and its model tower would load), so the loader refuses to be asked for it.
    let mut m = manifest();
    m.tensors[1].name = "visual.proj".to_string();
    let listed = names(&["visual.proj"]);

    let err = HostResidentLayout::resolve_with_vision(&m, &listed, false).unwrap_err();
    assert!(err.to_string().contains("is a vision tensor"), "{err}");

    // With vision on it is an ordinary tensor, and a non-vision tensor is fine either way.
    assert!(HostResidentLayout::resolve_with_vision(&m, &listed, true).is_ok());
    let embed = names(&["embed"]);
    assert!(HostResidentLayout::resolve_with_vision(&manifest(), &embed, false).is_ok());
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

    // A tensor that straddles the end of the prefix this rank's file omits cannot be sourced.
    let mut straddle = manifest();
    straddle.file_data_offset_in_arena = 1024;
    let err = HostResidentLayout::resolve(&straddle, &names(&["embed"])).unwrap_err();
    assert!(err.to_string().contains("straddles"), "{err}");

    let twice = HostResidentLayout::resolve(&m, &names(&["embed", "embed"])).unwrap_err();
    assert!(twice.to_string().contains("listed twice"));

    assert!(
        HostResidentLayout::resolve(&m, &[])
            .unwrap()
            .spans()
            .is_empty()
    );
}

#[test]
fn a_tensor_in_the_prefix_a_rank_omits_is_cut_and_has_no_stretch_in_its_file() {
    let mut m = manifest();
    // Rank > 0 of a deduplicated pack: its file starts at the end of the replicated prefix, which
    // holds `a` and `embed`.
    m.file_data_offset_in_arena = 1536;
    m.data_bytes = 512;
    let layout = HostResidentLayout::resolve(&m, &names(&["embed"])).unwrap();
    assert!(!layout.spans()[0].in_file);
    assert!(layout.spans()[0].shared);
    layout.apply(&mut m);
    // The arena shrinks like on rank 0, and the payload starts at the shifted offset.
    assert_eq!(m.arena_bytes, 2048 - 1024);
    assert_eq!(m.file_data_offset_in_arena, 512);
    assert_eq!(
        layout.segments(1536, 512).unwrap(),
        vec![Segment::Arena {
            file_rel: 0,
            len: 512,
            arena_offset: 512
        }]
    );
}

struct TempPack(std::path::PathBuf);

impl TempPack {
    fn new() -> Self {
        let dir =
            std::env::temp_dir().join(format!("onecat_host_resident_cpu_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A two-rank pack whose replicated embedding only rank 0's file stores: rank 1's host copy comes
/// from rank 0's file and equals the bytes that were packed.
#[test]
fn rank_one_reads_the_replicated_embedding_from_rank_zeros_file() {
    use crate::loader::WeightArena;
    use crate::onecw_writer::{OnecwFile, OnecwWriter};

    let pack = TempPack::new();
    let embed: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
    let mut writers: Vec<OnecwWriter> = (0..2)
        .map(|rank| {
            let path = WeightArena::rank_file_path(&pack.0, rank);
            OnecwWriter::create(&path, rank as u32, 2, 2, 1, "test", true, false).unwrap()
        })
        .collect();
    for (rank, w) in writers.iter_mut().enumerate() {
        let data = (rank == 0).then_some(embed.as_slice());
        w.add_tensor(
            "embed_tokens.weight",
            data,
            "fp16",
            "row_major",
            vec![1, 500],
            1000,
            true,
            1.0,
            rank == 0,
        )
        .unwrap();
        w.finish_replicated_phase().unwrap();
        let shard = vec![rank as u8 + 1; 256];
        w.add_tensor(
            "layers.0.w",
            Some(&shard),
            "fp16",
            "row_major",
            vec![1, 128],
            256,
            false,
            1.0,
            true,
        )
        .unwrap();
    }
    for w in writers {
        w.finish().unwrap();
    }

    let (_, _, manifest1) =
        OnecwFile::read_metadata(&WeightArena::rank_file_path(&pack.0, 1)).unwrap();
    let layout = HostResidentLayout::resolve(&manifest1, &names(&["embed_tokens.weight"])).unwrap();
    assert!(
        !layout.spans()[0].in_file,
        "rank 1 omits the replicated prefix"
    );

    // With and without dropping the page cache afterwards (the low-RAM policy) the bytes are the same.
    for drop_cache in [false, true] {
        let mut dst = vec![0u8; embed.len()];
        crate::loader_stream::read_tensor_from_rank0(
            &pack.0,
            &layout.spans()[0],
            dst.as_mut_ptr(),
            2,
            drop_cache,
        )
        .unwrap();
        assert_eq!(dst, embed);
    }

    // A byte of the embedding changed on disk is refused by the hash rank 0's file records.
    let path = WeightArena::rank_file_path(&pack.0, 0);
    let (_, header, manifest0) = OnecwFile::read_metadata(&path).unwrap();
    let meta = manifest0
        .tensors
        .iter()
        .find(|t| t.name == "embed_tokens.weight")
        .unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[(header.data_offset + meta.offset) as usize + 17] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    let mut dst = vec![0u8; embed.len()];
    let message = crate::loader_stream::read_tensor_from_rank0(
        &pack.0,
        &layout.spans()[0],
        dst.as_mut_ptr(),
        2,
        false,
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("'embed_tokens.weight'"), "{message}");
    assert!(message.contains("FNV-1a mismatch"), "{message}");
}
