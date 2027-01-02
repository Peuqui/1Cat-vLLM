// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Optional user-space row-level LRU cache + native Linux `io_uring` (`O_DIRECT`)
//! backend for memory-constrained host table offload (`--ple-rowcache-mb`).
//!
//! When enabled, rows are served from a process-shared 8-way set-associative
//! LRU row cache backed by batched `O_DIRECT` `io_uring` reads
//! (`IORING_OP_READ_FIXED` + `IOSQE_FIXED_FILE`), bypassing the Linux Page Cache
//! and avoiding 4 KiB page amplification and major page faults.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "rowcache_uring.rs"]
mod uring;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod imp {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};

    use anyhow::{Context, Result, bail, ensure};

    const PAGE_SIZE: usize = 4096;
    const WAYS: usize = 8;
    const EMPTY_TAG: u32 = u32::MAX;
    const INIT_LRU: u32 =
        (1 << 3) | (2 << 6) | (3 << 9) | (4 << 12) | (5 << 15) | (6 << 18) | (7 << 21);

    // 512 distinct 4 KiB pages = 2 MiB <= 4 MiB registered bounce buffer.
    const MAX_BATCH_ROWS: usize = 512;
    const BOUNCE_PAGES: usize = 1024;
    const BOUNCE_BYTES: usize = BOUNCE_PAGES * PAGE_SIZE;

    use super::uring::{IoRun, RawIoUring};

    struct RowCacheInner {
        fd_direct: i32,
        file_len: usize,
        row_bytes: usize,
        set_mask: usize,
        tags: Vec<u32>,
        lru: Vec<u32>,
        data: *mut u8,
        data_bytes: usize,
        bounce: *mut u8,
        ring: Option<RawIoUring>,
        miss_pos: Vec<usize>,
        miss_rows: Vec<usize>,
        uniq_pages: Vec<usize>,
        runs: Vec<IoRun>,
    }

    unsafe impl Send for RowCacheInner {}

    impl Drop for RowCacheInner {
        fn drop(&mut self) {
            // Drop io_uring first so registered bounce buffer & fixed fd are
            // unregistered before freeing memory and closing fd_direct.
            self.ring.take();
            unsafe {
                libc::munmap(self.data as *mut libc::c_void, self.data_bytes);
                libc::free(self.bounce as *mut libc::c_void);
                libc::close(self.fd_direct);
            }
        }
    }

    #[inline(always)]
    fn set_of(row_id: usize, mask: usize) -> usize {
        let mut x = (row_id as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) as usize) & mask
    }

    #[inline(always)]
    fn lru_promote(order: u32, way: u32) -> u32 {
        for pos in 0..8u32 {
            if ((order >> (pos * 3)) & 7) == way {
                let lower = order & ((1u32 << (pos * 3)) - 1);
                let upper = order & !((1u32 << ((pos + 1) * 3)) - 1);
                return way | (lower << 3) | upper;
            }
        }
        order
    }

    impl RowCacheInner {
        fn new(path: &Path, row_bytes: usize, budget_bytes: usize) -> Result<Self> {
            ensure!(
                row_bytes > 0 && PAGE_SIZE.is_multiple_of(row_bytes),
                "row_bytes {row_bytes} must divide {PAGE_SIZE}"
            );
            let c_path = CString::new(path.as_os_str().as_bytes())
                .context("PLE table path contains interior NUL")?;
            let fd_direct = unsafe { libc::open(c_path.as_ptr(), libc::O_RDONLY | libc::O_DIRECT) };
            if fd_direct < 0 {
                bail!(
                    "open(O_DIRECT) '{}' failed: {}",
                    path.display(),
                    std::io::Error::last_os_error()
                );
            }
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(fd_direct, &mut st) } != 0 || st.st_size < 0 {
                let err = std::io::Error::last_os_error();
                unsafe { libc::close(fd_direct) };
                bail!("fstat '{}' failed: {err}", path.display());
            }
            let file_len = st.st_size as usize;

            let target_rows = (budget_bytes / row_bytes).max(WAYS * 64);
            let num_sets = (target_rows / WAYS).next_power_of_two().max(64);
            let data_bytes = num_sets * WAYS * row_bytes;
            let data = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    data_bytes,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                    -1,
                    0,
                )
            };
            if data == libc::MAP_FAILED {
                unsafe { libc::close(fd_direct) };
                bail!("mmap HostRowCache data ({data_bytes} bytes) failed");
            }

            let mut bounce_void: *mut libc::c_void = ptr::null_mut();
            let rc = unsafe { libc::posix_memalign(&mut bounce_void, PAGE_SIZE, BOUNCE_BYTES) };
            if rc != 0 || bounce_void.is_null() {
                unsafe {
                    libc::munmap(data, data_bytes);
                    libc::close(fd_direct);
                }
                bail!("posix_memalign bounce buffer failed");
            }
            let bounce = bounce_void as *mut u8;
            unsafe { ptr::write_bytes(bounce, 0, BOUNCE_BYTES) };

            let ring = match RawIoUring::new(1024, fd_direct, bounce, BOUNCE_BYTES) {
                Ok(r) => r,
                Err(e) => {
                    unsafe {
                        libc::free(bounce as *mut libc::c_void);
                        libc::munmap(data, data_bytes);
                        libc::close(fd_direct);
                    }
                    return Err(e);
                }
            };

            Ok(Self {
                fd_direct,
                file_len,
                row_bytes,
                set_mask: num_sets - 1,
                tags: vec![EMPTY_TAG; num_sets * WAYS],
                lru: vec![INIT_LRU; num_sets],
                data: data as *mut u8,
                data_bytes,
                bounce,
                ring: Some(ring),
                miss_pos: Vec::with_capacity(MAX_BATCH_ROWS),
                miss_rows: Vec::with_capacity(MAX_BATCH_ROWS),
                uniq_pages: Vec::with_capacity(MAX_BATCH_ROWS),
                runs: Vec::with_capacity(MAX_BATCH_ROWS),
            })
        }

        #[inline(always)]
        fn lookup_copy(&mut self, row_id: usize, dst: &mut [u8]) -> bool {
            let s = set_of(row_id, self.set_mask);
            let base = s * WAYS;
            let key = row_id as u32;
            for w in 0..WAYS {
                if self.tags[base + w] == key {
                    self.lru[s] = lru_promote(self.lru[s], w as u32);
                    unsafe {
                        let src = self.data.add((base + w) * self.row_bytes);
                        ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), self.row_bytes);
                    }
                    return true;
                }
            }
            false
        }

        #[inline(always)]
        fn insert_ptr(&mut self, row_id: usize, src: *const u8) {
            let s = set_of(row_id, self.set_mask);
            let base = s * WAYS;
            let key = row_id as u32;
            for w in 0..WAYS {
                if self.tags[base + w] == key {
                    self.lru[s] = lru_promote(self.lru[s], w as u32);
                    unsafe {
                        ptr::copy_nonoverlapping(
                            src,
                            self.data.add((base + w) * self.row_bytes),
                            self.row_bytes,
                        );
                    }
                    return;
                }
            }
            let victim = ((self.lru[s] >> 21) & 7) as usize;
            self.tags[base + victim] = key;
            self.lru[s] = lru_promote(self.lru[s], victim as u32);
            unsafe {
                ptr::copy_nonoverlapping(
                    src,
                    self.data.add((base + victim) * self.row_bytes),
                    self.row_bytes,
                );
            }
        }

        fn fetch_chunk(
            &mut self,
            row_offs: &[usize],
            out: &mut [u8],
            stat_hits: &AtomicU64,
            stat_misses: &AtomicU64,
            stat_pages: &AtomicU64,
        ) -> Result<()> {
            let row_bytes = self.row_bytes;
            let file_len = self.file_len;
            for &byte_off in row_offs {
                let end = byte_off.checked_add(row_bytes);
                ensure!(
                    byte_off.is_multiple_of(row_bytes) && end.is_some_and(|e| e <= file_len),
                    "HostRowCache byte_off {byte_off} invalid (row={row_bytes}, len={file_len})"
                );
            }
            let rows_per_page = PAGE_SIZE / row_bytes;
            self.miss_pos.clear();
            self.miss_rows.clear();

            let mut hits = 0u64;
            for (i, &byte_off) in row_offs.iter().enumerate() {
                let row_id = byte_off / row_bytes;
                let dst = &mut out[i * row_bytes..(i + 1) * row_bytes];
                if self.lookup_copy(row_id, dst) {
                    hits += 1;
                } else {
                    self.miss_pos.push(i);
                    self.miss_rows.push(row_id);
                }
            }
            stat_hits.fetch_add(hits, Ordering::Relaxed);
            if self.miss_rows.is_empty() {
                return Ok(());
            }
            stat_misses.fetch_add(self.miss_rows.len() as u64, Ordering::Relaxed);

            self.uniq_pages.clear();
            for &r in &self.miss_rows {
                self.uniq_pages.push(r / rows_per_page);
            }
            self.uniq_pages.sort_unstable();
            self.uniq_pages.dedup();
            stat_pages.fetch_add(self.uniq_pages.len() as u64, Ordering::Relaxed);

            self.runs.clear();
            let mut buf_cursor = 0usize;
            let mut i = 0usize;
            let np = self.uniq_pages.len();
            while i < np {
                let p0 = self.uniq_pages[i];
                let mut cnt = 1usize;
                while i + cnt < np && self.uniq_pages[i + cnt] == p0 + cnt && cnt < 16 {
                    cnt += 1;
                }
                let req_bytes = cnt * PAGE_SIZE;
                let file_off = p0 * PAGE_SIZE;
                let expected_bytes = req_bytes.min(self.file_len.saturating_sub(file_off));
                self.runs.push(IoRun {
                    start_page: p0,
                    num_pages: cnt,
                    buf_off: buf_cursor,
                    expected_bytes,
                });
                buf_cursor += cnt * PAGE_SIZE;
                i += cnt;
            }

            let ring = self
                .ring
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("HostRowCache io_uring already dropped"))?;
            ring.submit_and_reap(&self.runs, self.bounce)?;

            for k in 0..self.miss_rows.len() {
                let r = self.miss_rows[k];
                let pos = self.miss_pos[k];
                let pg = r / rows_per_page;
                let off_in_pg = (r % rows_per_page) * row_bytes;
                let idx = self
                    .runs
                    .partition_point(|run| run.start_page <= pg)
                    .saturating_sub(1);
                let run = self.runs[idx];
                let src = unsafe {
                    self.bounce
                        .add(run.buf_off + (pg - run.start_page) * PAGE_SIZE + off_in_pg)
                };
                self.insert_ptr(r, src);
                unsafe {
                    ptr::copy_nonoverlapping(src, out.as_mut_ptr().add(pos * row_bytes), row_bytes);
                }
            }
            Ok(())
        }
    }

    pub struct HostRowCache {
        inner: Mutex<RowCacheInner>,
        hits: AtomicU64,
        misses: AtomicU64,
        io_pages: AtomicU64,
    }

    impl HostRowCache {
        pub fn open_with_bytes(path: &Path, row_bytes: usize, budget_bytes: usize) -> Result<Self> {
            let inner = RowCacheInner::new(path, row_bytes, budget_bytes)?;
            Ok(Self {
                inner: Mutex::new(inner),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                io_pages: AtomicU64::new(0),
            })
        }

        pub fn fetch_rows_into(
            &self,
            row_offs: &[usize],
            row_bytes: usize,
            out: &mut [u8],
        ) -> Result<()> {
            let need = row_offs.len().checked_mul(row_bytes);
            ensure!(
                need.is_some_and(|n| out.len() >= n),
                "HostRowCache output buffer too small"
            );
            let mut off_i = 0;
            while off_i < row_offs.len() {
                let end_i = (off_i + MAX_BATCH_ROWS).min(row_offs.len());
                let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
                ensure!(
                    row_bytes == guard.row_bytes,
                    "HostRowCache row_bytes mismatch: requested {row_bytes}, initialized {}",
                    guard.row_bytes
                );
                guard.fetch_chunk(
                    &row_offs[off_i..end_i],
                    &mut out[off_i * row_bytes..end_i * row_bytes],
                    &self.hits,
                    &self.misses,
                    &self.io_pages,
                )?;
                off_i = end_i;
            }
            Ok(())
        }

        pub fn budget_mib(&self) -> usize {
            let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            guard.data_bytes / (1024 * 1024)
        }

        pub fn stats(&self) -> (u64, u64, u64) {
            (
                self.hits.load(Ordering::Relaxed),
                self.misses.load(Ordering::Relaxed),
                self.io_pages.load(Ordering::Relaxed),
            )
        }
    }

    type SharedRowCacheKey = (PathBuf, usize, usize);
    type SharedRowCacheSlot = Mutex<Option<(SharedRowCacheKey, Arc<HostRowCache>)>>;
    static SHARED_ROWCACHE: OnceLock<SharedRowCacheSlot> = OnceLock::new();

    pub fn maybe_open_shared_rowcache(
        table_path: &Path,
        row_bytes: usize,
        budget_mb: usize,
    ) -> Result<Option<Arc<HostRowCache>>> {
        if budget_mb == 0 {
            return Ok(None);
        }
        let Some(budget_bytes) = budget_mb.max(16).checked_mul(1024 * 1024) else {
            eprintln!(
                "[onecat-ops] --ple-rowcache-mb={budget_mb} overflows byte budget; falling back to mmap"
            );
            return Ok(None);
        };
        let canonical =
            std::fs::canonicalize(table_path).unwrap_or_else(|_| table_path.to_path_buf());
        let cell = SHARED_ROWCACHE.get_or_init(|| Mutex::new(None));
        let mut guard = cell.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(((p, rb, mb), rc)) = guard.as_ref()
            && *p == canonical
            && *rb == row_bytes
            && *mb == budget_mb
        {
            return Ok(Some(Arc::clone(rc)));
        }
        match HostRowCache::open_with_bytes(&canonical, row_bytes, budget_bytes) {
            Ok(rc) => {
                let rc = Arc::new(rc);
                *guard = Some(((canonical, row_bytes, budget_mb), Arc::clone(&rc)));
                Ok(Some(rc))
            }
            Err(err) => {
                eprintln!(
                    "[onecat-ops] --ple-rowcache-mb={budget_mb} init failed for {} ({err}); falling back to mmap",
                    canonical.display()
                );
                Ok(None)
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod imp {
    use std::path::Path;
    use std::sync::Arc;

    use anyhow::{Result, bail};

    pub struct HostRowCache;

    impl HostRowCache {
        pub fn fetch_rows_into(
            &self,
            _row_offs: &[usize],
            _row_bytes: usize,
            _out: &mut [u8],
        ) -> Result<()> {
            bail!("HostRowCache is only available on Linux x86_64")
        }

        pub fn budget_mib(&self) -> usize {
            0
        }

        pub fn stats(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }
    }

    pub fn maybe_open_shared_rowcache(
        _table_path: &Path,
        _row_bytes: usize,
        budget_mb: usize,
    ) -> Result<Option<Arc<HostRowCache>>> {
        if budget_mb > 0 {
            eprintln!(
                "[onecat-ops] --ple-rowcache-mb={budget_mb} is only supported on Linux x86_64; falling back to mmap"
            );
        }
        Ok(None)
    }
}

pub use imp::{HostRowCache, maybe_open_shared_rowcache};

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "rowcache_tests.rs"]
mod tests;
