// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The reads of one load: host-resident stretches and vision runs left out.
//
// Every expected value is derived by hand from the rule, not read off `reads()`: a payload byte
// that is not skipped lands at `arena_offset` of its stretch plus its place in the stretch, minus
// the bytes of skipped runs before it, minus `base_drop`. The positions of a skipped run are
// positions in the payload that goes to the arena (the `Arena` stretches laid end to end).

use super::*;
use crate::format::OnecwTensorMeta;

const CHUNK: usize = 400;
const BIG_CHUNK: usize = 4096;

fn arena(file_rel: usize, len: usize, arena_offset: usize) -> Segment {
    Segment::Arena {
        file_rel,
        len,
        arena_offset,
    }
}

fn host(file_rel: usize, len: usize) -> Segment {
    Segment::Host {
        file_rel,
        len,
        host_index: 0,
    }
}

fn skipped(runs: &[(u64, u64)], base_drop: usize) -> SkippedRuns {
    SkippedRuns {
        runs: runs.to_vec(),
        base_drop,
    }
}

#[test]
fn without_skipped_runs_the_arena_stretches_are_only_cut_into_chunks() {
    let segments = [arena(0, 1000, 4096), host(1000, 64), arena(1064, 100, 5096)];
    let got = reads(&segments, &SkippedRuns::default(), CHUNK);
    assert_eq!(
        got,
        vec![
            arena(0, 400, 4096),
            arena(400, 400, 4496),
            arena(800, 200, 4896),
            host(1000, 64),
            arena(1064, 100, 5096),
        ]
    );
}

#[test]
fn a_read_never_runs_over_the_end_of_a_stretch_into_the_host_gap() {
    // The chunk is larger than the first stretch: its 300 bytes are one read, the host stretch is
    // passed through, and the second stretch (payload 300..600) is read on its own at 300.
    let segments = [arena(0, 300, 0), host(300, 64), arena(364, 300, 300)];
    let got = reads(&segments, &SkippedRuns::default(), BIG_CHUNK);
    assert_eq!(
        got,
        vec![arena(0, 300, 0), host(300, 64), arena(364, 300, 300)]
    );
}

#[test]
fn a_skipped_run_inside_a_stretch_is_not_read_and_the_arena_offsets_close_over_it() {
    // Payload 0..1000 at arena 4096, skip 300..500 (200 bytes). Bytes 0..300 stay at 4096; the
    // bytes from 500 move down by 200: 500 -> 4096 + 500 - 200 = 4396, in chunks of 400, 400 and
    // the 100 left: 900 -> 4796.
    let segments = [arena(0, 1000, 4096)];
    let got = reads(&segments, &skipped(&[(300, 500)], 0), CHUNK);
    assert_eq!(
        got,
        vec![
            arena(0, 300, 4096),
            arena(500, 400, 4396),
            arena(900, 100, 4796),
        ]
    );
}

#[test]
fn a_skipped_run_at_the_start_of_the_payload_moves_everything_after_it_to_the_arena_start() {
    // Skip 0..300: the first byte that is read is payload 300, and it lands at the arena start,
    // 4096 + 300 - 300. Chunks of 400 and 300: 700 -> 4096 + 700 - 300 = 4496.
    let segments = [arena(0, 1000, 4096)];
    let got = reads(&segments, &skipped(&[(0, 300)], 0), CHUNK);
    assert_eq!(got, vec![arena(300, 400, 4096), arena(700, 300, 4496)]);
}

#[test]
fn several_skipped_runs_add_up_their_shifts() {
    // Skips 100..200 and 500..700 (100 and 200 bytes), one chunk each:
    //   0..100    -> 0
    //   200..500  -> 200 - 100 = 100
    //   700..1000 -> 700 - 100 - 200 = 400
    let segments = [arena(0, 1000, 0)];
    let got = reads(&segments, &skipped(&[(100, 200), (500, 700)], 0), BIG_CHUNK);
    assert_eq!(
        got,
        vec![arena(0, 100, 0), arena(200, 300, 100), arena(700, 300, 400)]
    );
}

#[test]
fn the_arena_offsets_move_down_by_the_runs_dropped_below_the_payload() {
    // Two stretches that no run touches: only `base_drop` (128) moves them.
    let segments = [arena(0, 256, 1024), arena(300, 100, 1280)];
    let got = reads(&segments, &skipped(&[], 128), BIG_CHUNK);
    assert_eq!(got, vec![arena(0, 256, 896), arena(300, 100, 1152)]);
}

#[test]
fn base_drop_and_a_skipped_run_both_move_what_comes_after() {
    // Payload 0..1000 at arena 1024, base_drop 128, skip 400..600 (200 bytes):
    //   0..400    -> 1024 - 128 = 896
    //   600..1000 -> 1024 + 600 - 128 - 200 = 1296
    let segments = [arena(0, 1000, 1024)];
    let got = reads(&segments, &skipped(&[(400, 600)], 128), BIG_CHUNK);
    assert_eq!(got, vec![arena(0, 400, 896), arena(600, 400, 1296)]);
}

#[test]
fn a_skipped_run_over_the_end_of_one_stretch_and_the_start_of_the_next_carries_over() {
    // The host stretch leaves no hole in the payload that goes to the arena: its positions run 0..1000.
    // (A skipped run never lies over a host tensor in a real load, since a host tensor is no vision
    // tensor; here the read position is what is tested.) Skip 300..500: the second stretch starts
    // at payload position 400, so its first 100 bytes are skipped; position 500 is its byte 100,
    // file 464 + 100 = 564, landing at 1400 + 100 - 200 = 1300.
    let segments = [arena(0, 400, 1000), host(400, 64), arena(464, 600, 1400)];
    let got = reads(&segments, &skipped(&[(300, 500)], 0), BIG_CHUNK);
    assert_eq!(
        got,
        vec![arena(0, 300, 1000), host(400, 64), arena(564, 500, 1300)]
    );
}

#[test]
fn a_skipped_run_over_a_whole_stretch_leaves_the_stretch_out() {
    // Three stretches of 200 payload bytes, skip 200..400: exactly the middle one. The first stays
    // at 0; the third (payload 400..600, file 400) moves down by the 200 skipped bytes to 200.
    let segments = [arena(0, 200, 0), arena(200, 200, 200), arena(400, 200, 400)];
    let got = reads(&segments, &skipped(&[(200, 400)], 0), BIG_CHUNK);
    assert_eq!(got, vec![arena(0, 200, 0), arena(400, 200, 200)]);
}

#[test]
fn a_skipped_run_over_a_whole_stretch_and_into_the_next_reads_only_what_is_left_of_it() {
    // Same stretches, skip 200..500: the middle stretch and the first 100 bytes of the third.
    // Payload position 500 is byte 100 of the third stretch (file 400 + 100), and lands at
    // 400 + 100 - 300 = 200 (300 bytes skipped before it); 100 bytes are left of the stretch.
    let segments = [arena(0, 200, 0), arena(200, 200, 200), arena(400, 200, 400)];
    let got = reads(&segments, &skipped(&[(200, 500)], 0), BIG_CHUNK);
    assert_eq!(got, vec![arena(0, 200, 0), arena(500, 100, 200)]);
}

#[test]
fn a_shared_host_tensor_leaves_a_gap_in_the_file_and_a_skip_still_lands_right() {
    // A shared host tensor has no segment: file 400..464 is not read at all (it is read from rank 0's
    // file), and the arena offsets do not jump over it. Skip 300..500 of the payload (400 + 600
    // bytes): the second stretch's byte 100 is payload position 500, file 464 + 100 = 564, and it
    // lands at 1400 + 100 - 200 = 1300, right behind the 300 bytes before the skip (1000 + 300).
    let segments = [arena(0, 400, 1000), arena(464, 600, 1400)];
    let got = reads(&segments, &skipped(&[(300, 500)], 0), BIG_CHUNK);
    assert_eq!(got, vec![arena(0, 300, 1000), arena(564, 500, 1300)]);
}

#[test]
fn the_arena_payload_counts_only_the_arena_stretches() {
    let segments = [arena(0, 400, 0), host(400, 64), arena(464, 600, 400)];
    assert_eq!(arena_payload_bytes(&segments), 1000);
}

fn meta(name: &str, offset: u64, nbytes: u64, replicated: bool) -> OnecwTensorMeta {
    OnecwTensorMeta {
        name: name.to_string(),
        offset,
        nbytes,
        dtype: "fp16".to_string(),
        layout: "row_major".to_string(),
        shape: vec![1, (nbytes / 2) as i64],
        replicated,
        fnv64: 0,
        global_scale: 1.0,
    }
}

fn manifest(
    rank: u32,
    arena_bytes: u64,
    replicated_bytes: u64,
    base: u64,
    tensors: Vec<OnecwTensorMeta>,
) -> OnecwManifest {
    OnecwManifest {
        format: "1cw".to_string(),
        model_arch: "test".to_string(),
        rank,
        world_size: 2,
        tp_size: 2,
        pp_size: 1,
        arena_bytes,
        replicated_bytes,
        file_data_offset_in_arena: base,
        data_bytes: arena_bytes - base,
        tensors,
    }
}

/// What `WeightArena::load` does with one rank's manifest in a load without vision: the host cut,
/// the segments, the vision drop on the manifest of the VRAM arena, the reads. Returns the manifest
/// after both cuts and the reads.
fn cut_and_read(m: OnecwManifest, host_resident: &[&str]) -> (OnecwManifest, Vec<Segment>) {
    cut_and_read_for(m, host_resident, false)
}

/// `cut_and_read` for a load with (`load_vision`) or without vision.
fn cut_and_read_for(
    mut m: OnecwManifest,
    host_resident: &[&str],
    load_vision: bool,
) -> (OnecwManifest, Vec<Segment>) {
    let names: Vec<String> = host_resident.iter().map(|s| s.to_string()).collect();
    let layout = HostResidentLayout::resolve(&m, &names, load_vision).unwrap();
    let segments = layout
        .segments(m.file_data_offset_in_arena, m.data_bytes as usize)
        .unwrap();
    layout.apply(&mut m);
    let skipped = SkippedRuns::drop_vision(&mut m, &segments, 0, load_vision);
    let got = reads(&segments, &skipped, BIG_CHUNK);
    (m, got)
}

/// Where the payload byte at `file_rel` lands in the arena, if it is read into it.
fn arena_destination(got: &[Segment], file_rel: u64) -> Option<u64> {
    got.iter().find_map(|read| match *read {
        Segment::Arena {
            file_rel: start,
            len,
            arena_offset,
        } if (start as u64..(start + len) as u64).contains(&file_rel) => {
            Some(arena_offset as u64 + file_rel - start as u64)
        }
        _ => None,
    })
}

/// Every kept tensor's first and last byte land where the cut manifest says the tensor is, and no
/// byte of a left-out tensor is read into the arena.
/// `kept`: (name, file position in the payload, nbytes); `left_out`: (file position, nbytes).
fn check_destinations(
    after: &OnecwManifest,
    got: &[Segment],
    kept: &[(&str, u64, u64)],
    left_out: &[(u64, u64)],
) {
    for &(name, file_rel, nbytes) in kept {
        let offset = after
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset;
        assert_eq!(
            arena_destination(got, file_rel),
            Some(offset),
            "{name} first byte"
        );
        assert_eq!(
            arena_destination(got, file_rel + nbytes - 1),
            Some(offset + nbytes - 1),
            "{name} last byte"
        );
    }
    for &(file_rel, nbytes) in left_out {
        assert_eq!(
            arena_destination(got, file_rel),
            None,
            "{file_rel} first byte"
        );
        assert_eq!(
            arena_destination(got, file_rel + nbytes - 1),
            None,
            "{file_rel} last byte"
        );
    }
}

#[test]
fn host_cut_then_vision_drop_then_reads_put_every_tensor_where_the_manifest_says() {
    // Rank 0 of a pack without an omitted prefix; everything is this rank's own shard.
    //   layer.0           0..512      kept
    //   embed           512..1512     host-resident (span 1024: 512..1536)
    //   visual.a       1536..1836     vision (span 512: 1536..2048)
    //   layer.1        2048..2304     kept
    //   vision_encoder.x 2304..2560   vision
    //   layer.2        2560..3072     kept
    // Host cut: embed goes (-1024): payload 3072 -> 2048; visual.a 512, layer.1 1024,
    // vision_encoder.x 1280, layer.2 1536. Segments: arena(0,512,0), host(512,1000), arena(1536,1536,512).
    // Vision drop on the cut manifest (data 2048): runs 512..1024 and 1280..1536, skips at the same
    // payload positions; layer.1 moves down 512 to 512, layer.2 768 to 768, the arena is 1280 bytes.
    // Reads: payload 0..512 -> 0; 1024..1280 (file 2048) -> 512; 1536..2048 (file 2560) -> 768.
    let m = manifest(
        0,
        3072,
        0,
        0,
        vec![
            meta("layer.0", 0, 512, false),
            meta("embed", 512, 1000, false),
            meta("visual.a", 1536, 300, false),
            meta("layer.1", 2048, 256, false),
            meta("vision_encoder.x", 2304, 256, false),
            meta("layer.2", 2560, 512, false),
        ],
    );
    let (after, got) = cut_and_read(m, &["embed"]);

    assert_eq!(
        got,
        vec![
            arena(0, 512, 0),
            host(512, 1000),
            arena(2048, 256, 512),
            arena(2560, 512, 768),
        ]
    );
    assert_eq!(after.arena_bytes, 1280);
    let offsets: Vec<(&str, u64)> = after
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.offset))
        .collect();
    assert_eq!(
        offsets,
        vec![("layer.0", 0), ("layer.1", 512), ("layer.2", 768)]
    );
    check_destinations(
        &after,
        &got,
        &[
            ("layer.0", 0, 512),
            ("layer.1", 2048, 256),
            ("layer.2", 2560, 512),
        ],
        &[(512, 1000), (1536, 300), (2304, 256)],
    );
}

#[test]
fn a_rank_that_omits_the_replicated_prefix_moves_by_base_drop_and_by_the_skipped_run() {
    // Rank 1: the replicated prefix 0..1536 (embed, visual.a) is not in its file, the payload is the
    // 1280 bytes from 1536.
    //   embed            0..1000      shared host tensor (span 1024), read from rank 0's file
    //   visual.a      1024..1536      vision, replicated
    //   layer.0       1536..2048      kept
    //   vision_encoder.x 2048..2304   vision
    //   layer.1       2304..2816      kept
    // Host cut (-1024): visual.a 0, layer.0 512, vision_encoder.x 1024, layer.1 1280; arena 1792,
    // replicated prefix 512, file base 512; one segment arena(0,1280,512), no host segment.
    // Vision drop (data 1280): visual.a (0..512) lies in the prefix, vision_encoder.x (1024..1280)
    // after it: layer.0 moves to 0, layer.1 to 512, the arena shrinks to 1024, the prefix and the
    // base to 0, so base_drop is 512, and only the second run is skipped, at payload 512..768.
    // Reads: payload 0..512 (file 1536) -> 512 + 0 - 512 = 0; payload 768..1280 -> 512 + 768 - 512 - 256 = 512.
    let m = manifest(
        1,
        2816,
        1536,
        1536,
        vec![
            meta("embed", 0, 1000, true),
            meta("visual.a", 1024, 512, true),
            meta("layer.0", 1536, 512, false),
            meta("vision_encoder.x", 2048, 256, false),
            meta("layer.1", 2304, 512, false),
        ],
    );
    let (after, got) = cut_and_read(m, &["embed"]);

    assert_eq!(got, vec![arena(0, 512, 0), arena(768, 512, 512)]);
    assert_eq!(after.arena_bytes, 1024);
    assert_eq!(after.file_data_offset_in_arena, 0);
    let offsets: Vec<(&str, u64)> = after
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.offset))
        .collect();
    assert_eq!(offsets, vec![("layer.0", 0), ("layer.1", 512)]);
    check_destinations(
        &after,
        &got,
        &[("layer.0", 0, 512), ("layer.1", 768, 512)],
        &[(512, 256)],
    );
}

/// The six tensors of a payload with their hashes, `embed` cut out into host memory and vision off.
fn hashed_load() -> (
    Vec<u8>,
    OnecwManifest,
    OnecwManifest,
    HostResidentLayout,
    Vec<Segment>,
    SkippedRuns,
) {
    let image: Vec<u8> = (0..3072).map(|i| (i * 7 % 251) as u8).collect();
    let mut tensors = vec![
        meta("layer.0", 0, 512, false),
        meta("embed", 512, 1000, false),
        meta("visual.a", 1536, 300, false),
        meta("layer.1", 2048, 256, false),
        meta("vision_encoder.x", 2304, 256, false),
        meta("layer.2", 2560, 512, false),
    ];
    for t in &mut tensors {
        t.fnv64 = fnv1a_64(&image[t.offset as usize..(t.offset + t.nbytes) as usize]);
    }
    let file = manifest(0, 3072, 0, 0, tensors);
    let mut after = file.clone();
    let names = vec!["embed".to_string()];
    let layout = HostResidentLayout::resolve(&after, &names, false).unwrap();
    let segments = layout.segments(0, 3072).unwrap();
    layout.apply(&mut after);
    let skipped = SkippedRuns::drop_vision(&mut after, &segments, 0, false);
    (image, file, after, layout, segments, skipped)
}

/// The hash checks over `planned`, fed in order from `image`.
fn verify(
    image: &[u8],
    file: &OnecwManifest,
    after: &OnecwManifest,
    layout: &HostResidentLayout,
    planned: &[Segment],
) -> Result<()> {
    let mut checks = payload_checks(file, after, layout, 3072, Path::new("rank0.1cw"))?;
    for read in planned {
        let (Segment::Arena { file_rel, len, .. } | Segment::Host { file_rel, len, .. }) = *read;
        checks.feed(file_rel as u64, &image[file_rel..file_rel + len])?;
    }
    checks.finish()
}

/// The arena stretches and the host stretch verify, the dropped vision tensors are not waited
/// for, and a changed byte of the host tensor is refused by name.
#[test]
fn the_payload_checks_follow_the_host_cut_and_the_vision_drop() {
    let (mut image, file, after, layout, segments, skipped) = hashed_load();
    let planned = reads(&segments, &skipped, BIG_CHUNK);
    verify(&image, &file, &after, &layout, &planned).unwrap();
    image[700] ^= 1;
    let error = verify(&image, &file, &after, &layout, &planned).unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("tensor 'embed'"), "{message}");
}

/// What has to be read is what the arena keeps, not what the read list happens to hold: a kept
/// tensor missing from the reads fails the load with its name.
#[test]
fn a_kept_tensor_missing_from_the_reads_is_refused_by_name() {
    let (image, file, after, layout, segments, skipped) = hashed_load();
    let planned = reads(&segments, &skipped, 256);
    for (name, start, end) in [("layer.1", 2048, 2304), ("layer.2", 2560, 3072)] {
        let without: Vec<Segment> = planned
            .iter()
            .filter(|read| {
                let (Segment::Arena { file_rel, len, .. } | Segment::Host { file_rel, len, .. }) =
                    **read;
                file_rel + len <= start || file_rel >= end
            })
            .copied()
            .collect();
        assert!(without.len() < planned.len(), "{name}");
        let error = verify(&image, &file, &after, &layout, &without).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains(&format!("tensor '{name}'")), "{message}");
    }
}

/// What a load puts on the card is what the plan counts. The GLM planner sizes the text tensors
/// (`glm_arena_bytes` of what `GlmWeightLayout` lists) and, for a load that takes the vision tower
/// of the stage 0 pack, the tower (`vision_tower_of_tensors` of the pack's tensors). A load
/// without vision reads exactly the text bytes into an arena of exactly that size; a load with
/// vision holds the tower on top, by the planner's count.
#[test]
fn a_glm_load_reads_exactly_the_bytes_the_plan_counts() {
    use onecat_plan::{
        GlmPackedTensor, ONECW_TENSOR_ALIGN, TpSplit, glm_arena_bytes, vision_tower_of_tensors,
    };

    // One card: the split of a tensor does not enter the bytes this test counts.
    let tensor = |name: &str, nbytes: u64| GlmPackedTensor {
        name: name.to_string(),
        nbytes,
        split: TpSplit::Replicated,
    };
    let planned = [
        tensor("embed_tokens.weight", 1000),
        tensor("layers.0.attn.q_proj.weight", 300),
        tensor("layers.0.mlp.gate_proj.weight", 512),
    ];
    let tower = [
        tensor("visual.patch_embed.proj.weight", 700),
        tensor("visual.blocks.0.attn.qkv.weight", 256),
    ];
    // The pack: the embedding, the tower, the layer.
    let in_pack = [&planned[0], &tower[0], &tower[1], &planned[1], &planned[2]];
    let mut tensors = Vec::new();
    let mut offset = 0;
    for t in in_pack {
        tensors.push(meta(&t.name, offset, t.nbytes, false));
        offset += t.nbytes.next_multiple_of(ONECW_TENSOR_ALIGN);
    }
    let pack = manifest(0, offset, 0, 0, tensors);
    let read_into_arena = |reads: &[Segment]| -> u64 {
        reads
            .iter()
            .map(|read| match *read {
                Segment::Arena { len, .. } => len as u64,
                Segment::Host { .. } => 0,
            })
            .sum()
    };
    let names = |tensors: &[&GlmPackedTensor]| -> Vec<(String, u64)> {
        tensors.iter().map(|t| (t.name.clone(), t.nbytes)).collect()
    };
    let text_counted = glm_arena_bytes(&planned);
    let tower_counted =
        vision_tower_of_tensors(in_pack.iter().map(|t| (t.name.as_str(), t.nbytes))).arena_bytes;
    assert_eq!(tower_counted, 768 + 256);

    let load = |load_vision: bool| {
        let (loaded, reads) = cut_and_read_for(pack.clone(), &[], load_vision);
        let held: Vec<(String, u64)> = loaded
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.nbytes))
            .collect();
        (held, loaded.arena_bytes, read_into_arena(&reads))
    };
    let without = (
        names(&[&planned[0], &planned[1], &planned[2]]),
        text_counted,
        text_counted,
    );
    let with = (
        names(&in_pack),
        text_counted + tower_counted,
        text_counted + tower_counted,
    );
    assert_eq!(load(false), without);
    assert_eq!(load(true), with);
}

/// A directory without a `rank0.1cw` is no pack. The planner counts no tower for it (the
/// configuration of a checkpoint is read before the checkpoint is packed), and no load holds one
/// either: a load starts by reading that file and fails with its name.
#[test]
fn a_directory_without_a_pack_plans_no_tower_and_loads_nothing() {
    use crate::pack_glm5_layers::tests::Checkpoint;
    use onecat_plan::VisionWorkspaceCapacity;

    let dir = Checkpoint::new("no-pack", &[]);
    let planned =
        VisionWorkspaceCapacity::of_glm_pack(&serde_json::json!({}), &dir.0, &dir.0, true).unwrap();
    assert_eq!(planned, (0, None));
    let file = WeightArena::rank_file_path(&dir.0, 0);
    let error = format!(
        "{:#}",
        WeightArena::read_header_and_manifest(&file).unwrap_err()
    );
    assert!(
        error.contains("failed to open .1cw shard") && error.contains("rank0.1cw"),
        "{error}"
    );
}
