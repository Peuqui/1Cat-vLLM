// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::{HostRowCache, maybe_open_shared_rowcache};
use anyhow::Result;
use std::io::Write;

#[test]
fn rowcache_iouring_bit_exact_and_lru_hits() -> Result<()> {
    let row_bytes = 128usize;
    let num_pages = 256usize;
    let num_rows = (num_pages * 4096) / row_bytes;
    let mut file_bytes = vec![0u8; num_pages * 4096];
    for r in 0..num_rows {
        let base = r * row_bytes;
        for b in 0..row_bytes {
            file_bytes[base + b] = ((r.wrapping_mul(31) ^ b.wrapping_mul(17)) & 0xFF) as u8;
        }
    }

    let path = std::env::temp_dir().join(format!(
        "onecat_host_rowcache_test_{}.bin",
        std::process::id()
    ));
    {
        let mut f = std::fs::File::create(&path)?;
        f.write_all(&file_bytes)?;
        f.sync_all()?;
    }

    let rc = match HostRowCache::open_with_bytes(&path, row_bytes, 64 * 1024) {
        Ok(rc) => rc,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            eprintln!("skipping O_DIRECT/io_uring test on this fs: {e}");
            return Ok(());
        }
    };

    let row_ids: Vec<usize> = (0..700).map(|i| (i * 13 + (i % 5)) % num_rows).collect();
    let row_offs: Vec<usize> = row_ids.iter().map(|&r| r * row_bytes).collect();
    let mut out = vec![0u8; row_ids.len() * row_bytes];

    rc.fetch_rows_into(&row_offs, row_bytes, &mut out)?;
    for (i, &r) in row_ids.iter().enumerate() {
        assert_eq!(
            &out[i * row_bytes..(i + 1) * row_bytes],
            &file_bytes[r * row_bytes..(r + 1) * row_bytes],
            "pass1 mismatch at idx={i} row={r}"
        );
    }
    let (_, misses_p1, _) = rc.stats();
    assert!(misses_p1 > 0);

    let hot_offs = &row_offs[..256];
    let mut out2 = vec![0u8; hot_offs.len() * row_bytes];
    let (hits_before, _, _) = rc.stats();
    rc.fetch_rows_into(hot_offs, row_bytes, &mut out2)?;
    for (i, &r) in row_ids[..256].iter().enumerate() {
        assert_eq!(
            &out2[i * row_bytes..(i + 1) * row_bytes],
            &file_bytes[r * row_bytes..(r + 1) * row_bytes],
            "pass2 mismatch at idx={i} row={r}"
        );
    }
    let (hits_after, _, _) = rc.stats();
    assert!(hits_after > hits_before);

    let _ = std::fs::remove_file(&path);
    Ok(())
}

#[test]
fn rowcache_handles_non_4k_tail_and_validates_row_bytes() -> Result<()> {
    let row_bytes = 128usize;
    // 3 full pages + 7 rows (896 bytes) = non-4KiB-aligned tail
    let num_rows = 3 * 32 + 7;
    let mut file_bytes = vec![0u8; num_rows * row_bytes];
    for r in 0..num_rows {
        for b in 0..row_bytes {
            file_bytes[r * row_bytes + b] = ((r * 19 + b * 7) & 0xFF) as u8;
        }
    }

    let path = std::env::temp_dir().join(format!(
        "onecat_host_rowcache_tail_test_{}.bin",
        std::process::id()
    ));
    {
        let mut f = std::fs::File::create(&path)?;
        f.write_all(&file_bytes)?;
        f.sync_all()?;
    }

    let rc = match HostRowCache::open_with_bytes(&path, row_bytes, 64 * 1024) {
        Ok(rc) => rc,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            eprintln!("skipping O_DIRECT/io_uring tail test on this fs: {e}");
            return Ok(());
        }
    };

    // Fetch last row in the partial tail page
    let tail_offs = vec![(num_rows - 1) * row_bytes, (num_rows - 7) * row_bytes, 0];
    let mut out = vec![0u8; tail_offs.len() * row_bytes];
    rc.fetch_rows_into(&tail_offs, row_bytes, &mut out)?;
    for (i, &off) in tail_offs.iter().enumerate() {
        assert_eq!(
            &out[i * row_bytes..(i + 1) * row_bytes],
            &file_bytes[off..off + row_bytes]
        );
    }

    // Mismatched row_bytes must fail cleanly
    let mut bad = vec![0u8; 64];
    assert!(rc.fetch_rows_into(&[0], 64, &mut bad).is_err());

    // Out-of-bounds, overflowing, or unaligned byte offsets must fail closed
    let oob = num_rows * row_bytes;
    let mut one = vec![0u8; row_bytes];
    for bad_off in [oob, oob + 100 * row_bytes, 1, usize::MAX] {
        let res = rc.fetch_rows_into(&[bad_off], row_bytes, &mut one);
        assert!(res.is_err(), "expected Err for bad_off={bad_off}");
    }
    let disabled = maybe_open_shared_rowcache(&path, row_bytes, 0)?;
    assert!(disabled.is_none());

    let _ = std::fs::remove_file(&path);
    Ok(())
}
