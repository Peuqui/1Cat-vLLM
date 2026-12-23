// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for VisionEmbedCache LRU behavior and for the rows a step keeps of its images.

use onecat_vision::EncodeTarget;

use super::rows::{RowCopy, rows_in_step, step_rows};
use super::*;

/// A step whose images are all fresh copies no row when its rows hold the encode batch: the
/// encode wrote them where the scatter reads them. That is every such step of a workspace that
/// owns its buffers. Every other step copies the rows inside it.
#[test]
fn a_step_of_fresh_images_copies_no_row() {
    const ROW_BYTES: usize = 8;
    // Two images of three and four rows; the end of the step cuts the second.
    let items: [&[i32]; 2] = [&[4, 5, 6], &[9, 10, -1, -1]];
    let offsets = [0, 3];
    let fresh = |rows_on_views: Option<usize>| {
        let target =
            EncodeTarget::for_output(7 * ROW_BYTES, rows_on_views.map(|rows| rows * ROW_BYTES));
        step_rows(
            &items,
            EncodedRows::of_fresh_batch(target, DevicePtr::null(), &offsets),
        )
    };
    // Buffers of the workspace's own, and views that hold the seven rows of the batch.
    for rows_on_views in [None, Some(7), Some(64)] {
        let rows = fresh(rows_on_views);
        assert_eq!(rows.copies.len(), 0, "step rows {rows_on_views:?}");
        assert_eq!(rows.positions, [4, 5, 6, 9, 10, -1, -1]);
    }
    // Views one row short of the batch: the encode keeps its own buffer and the five rows inside
    // the step are copied out of it.
    let inside = [
        RowCopy {
            item: 0,
            first: 0,
            rows: 3,
        },
        RowCopy {
            item: 1,
            first: 0,
            rows: 2,
        },
    ];
    let staged = fresh(Some(6));
    assert_eq!(staged.copies, inside);
    assert_eq!(staged.positions, [4, 5, 6, 9, 10]);
    // Rows from a cache, and rows of a batch read back to the host, are copied the same way.
    let host = [0u16; 7];
    for encoded in [
        EncodedRows::Absent,
        EncodedRows::Host {
            rows: &host,
            offsets: &offsets,
        },
    ] {
        assert_eq!(step_rows(&items, encoded), staged);
    }
}

/// A step keeps the rows of an image whose position lies in it: an image a chunk boundary cuts
/// has the rows outside the chunk at position -1.
#[test]
fn a_step_keeps_the_rows_of_an_image_that_lie_inside_it() {
    // The whole image, the tail, the head, the middle.
    assert_eq!(rows_in_step(&[4, 5, 6]), [(0, 3)]);
    assert_eq!(rows_in_step(&[-1, -1, 0, 1]), [(2, 2)]);
    assert_eq!(rows_in_step(&[7, 8, -1]), [(0, 2)]);
    assert_eq!(rows_in_step(&[-1, 3, 4, -1, -1]), [(1, 2)]);
    // Positions need not be one run.
    assert_eq!(rows_in_step(&[-1, 3, -1, 9, 10]), [(1, 1), (3, 2)]);
    // No row inside: nothing is kept.
    assert_eq!(rows_in_step(&[-1, -1]), []);
    assert_eq!(rows_in_step(&[]), []);
}

fn mk(content_hash: u64, grid_thw: [i32; 3]) -> VisionCacheKey {
    VisionCacheKey {
        content_hash,
        grid_thw,
    }
}

#[test]
fn vision_embed_cache_lru_hits_misses_and_eviction() {
    let mut cache = VisionEmbedCache::new(2, 32);
    let (k1, k2, k3) = (
        mk(0x1111, [1, 2, 2]),
        mk(0x2222, [1, 2, 2]),
        mk(0x3333, [2, 2, 2]),
    );
    assert!(cache.get(k1).is_none());
    assert_eq!((cache.cache_hits(), cache.cache_misses()), (0, 1));

    assert!(cache.insert(k1, 2, 4, vec![1u16; 8]));
    assert!(cache.insert(k2, 2, 4, vec![2u16; 8]));
    assert_eq!((cache.len(), cache.used_bytes()), (2, 32));

    // Touch k1 so k2 becomes LRU (even when system prompt changes, k1 hits!).
    assert_eq!(cache.get(k1), Some([1u16; 8].as_slice()));
    assert_eq!((cache.cache_hits(), cache.cache_misses()), (1, 1));

    // Inserting k3 evicts k2 (LRU), preserving k1.
    assert!(cache.insert(k3, 2, 4, vec![3u16; 8]));
    assert_eq!((cache.len(), cache.used_bytes()), (2, 32));
    assert!(cache.peek(k1).is_some() && cache.peek(k2).is_none());
    assert_eq!(cache.peek(k3), Some([3u16; 8].as_slice()));

    // Oversized entry (> max_bytes) is rejected; distinct grid_thw misses.
    assert!(!cache.insert(mk(0x4444, [4, 4, 4]), 4, 8, vec![9u16; 32]));
    assert_eq!(cache.len(), 2);
    assert!(cache.get(mk(0x1111, [1, 4, 4])).is_none());
    assert_eq!(cache.cache_misses(), 2);
}

#[test]
fn vision_embed_cache_byte_budget_evicts_multiple_small_entries() {
    let mut cache = VisionEmbedCache::new(8, 24);
    let (k1, k2, k3) = (mk(1, [1, 1, 2]), mk(2, [1, 1, 2]), mk(3, [1, 2, 2]));
    assert!(cache.insert(k1, 2, 2, vec![10u16; 4]));
    assert!(cache.insert(k2, 2, 2, vec![20u16; 4]));
    assert!(cache.insert(k3, 2, 5, vec![30u16; 10]));
    assert_eq!((cache.len(), cache.used_bytes()), (1, 20));
    assert!(cache.peek(k1).is_none() && cache.peek(k2).is_none() && cache.peek(k3).is_some());
}
