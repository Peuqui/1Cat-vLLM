// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Minimal raw Linux x86_64 `io_uring` wrapper for `HostRowCache`.

use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering, fence};

use anyhow::{Result, bail};

pub(super) const PAGE_SIZE: usize = 4096;

const SYS_IO_URING_SETUP: libc::c_long = 425;
const SYS_IO_URING_ENTER: libc::c_long = 426;
const SYS_IO_URING_REGISTER: libc::c_long = 427;

const IORING_OFF_SQ_RING: libc::off_t = 0;
const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
const IORING_OFF_SQES: libc::off_t = 0x1000_0000;
const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_REGISTER_FILES: u32 = 2;
const IORING_OP_READ_FIXED: u8 = 4;
const IOSQE_FIXED_FILE: u8 = 1 << 0;

#[repr(C)]
#[derive(Default)]
struct IoSqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoCqringOffsets {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct IoUringParams {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: IoSqringOffsets,
    cq_off: IoCqringOffsets,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringSqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: i32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    pad2: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IoUringCqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

const _: () = assert!(std::mem::size_of::<IoUringSqe>() == 64);
const _: () = assert!(std::mem::size_of::<IoUringCqe>() == 16);
const _: () = assert!(std::mem::size_of::<IoUringParams>() == 120);

pub(super) struct RawIoUring {
    ring_fd: i32,
    sq_ptr: *mut u8,
    cq_ptr: *mut u8,
    sqes: *mut IoUringSqe,
    sq_ring_sz: usize,
    cq_ring_sz: usize,
    sqes_sz: usize,
    sq_tail: *mut u32,
    sq_mask: u32,
    sq_array: *mut u32,
    cq_head: *mut u32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const IoUringCqe,
    local_sq_tail: u32,
}

unsafe impl Send for RawIoUring {}

impl RawIoUring {
    pub(super) fn new(
        entries: u32,
        fd_direct: i32,
        bounce: *mut u8,
        bounce_len: usize,
    ) -> Result<Self> {
        let mut p = IoUringParams::default();
        let ring_fd = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries as libc::c_uint,
                &mut p as *mut IoUringParams,
            )
        } as i32;
        if ring_fd < 0 {
            bail!("io_uring_setup failed: {}", std::io::Error::last_os_error());
        }

        let mut sq_ring_sz = p.sq_off.array as usize + p.sq_entries as usize * 4;
        let mut cq_ring_sz = p.cq_off.cqes as usize + p.cq_entries as usize * 16;
        let single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        if single_mmap {
            sq_ring_sz = sq_ring_sz.max(cq_ring_sz);
            cq_ring_sz = sq_ring_sz;
        }

        let sq_ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                sq_ring_sz,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            )
        };
        if sq_ptr == libc::MAP_FAILED {
            unsafe { libc::close(ring_fd) };
            bail!("mmap sq_ring failed");
        }

        let cq_ptr = if single_mmap {
            sq_ptr
        } else {
            let p_cq = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    cq_ring_sz,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_CQ_RING,
                )
            };
            if p_cq == libc::MAP_FAILED {
                unsafe {
                    libc::munmap(sq_ptr, sq_ring_sz);
                    libc::close(ring_fd);
                }
                bail!("mmap cq_ring failed");
            }
            p_cq
        };

        let sqes_sz = p.sq_entries as usize * std::mem::size_of::<IoUringSqe>();
        let sqes = unsafe {
            libc::mmap(
                ptr::null_mut(),
                sqes_sz,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            )
        };
        if sqes == libc::MAP_FAILED {
            unsafe {
                if cq_ptr != sq_ptr {
                    libc::munmap(cq_ptr, cq_ring_sz);
                }
                libc::munmap(sq_ptr, sq_ring_sz);
                libc::close(ring_fd);
            }
            bail!("mmap sqes failed");
        }

        let sb = sq_ptr as *mut u8;
        let cb = cq_ptr as *mut u8;
        let ring = unsafe {
            let sq_tail = sb.add(p.sq_off.tail as usize) as *mut u32;
            let sq_mask = *(sb.add(p.sq_off.ring_mask as usize) as *const u32);
            let sq_array = sb.add(p.sq_off.array as usize) as *mut u32;
            let cq_head = cb.add(p.cq_off.head as usize) as *mut u32;
            let cq_tail = cb.add(p.cq_off.tail as usize) as *const AtomicU32;
            let cq_mask = *(cb.add(p.cq_off.ring_mask as usize) as *const u32);
            let cqes = cb.add(p.cq_off.cqes as usize) as *const IoUringCqe;
            let local_sq_tail = *sq_tail;
            Self {
                ring_fd,
                sq_ptr: sb,
                cq_ptr: cb,
                sqes: sqes as *mut IoUringSqe,
                sq_ring_sz,
                cq_ring_sz,
                sqes_sz,
                sq_tail,
                sq_mask,
                sq_array,
                cq_head,
                cq_tail,
                cq_mask,
                cqes,
                local_sq_tail,
            }
        };

        let fds = [fd_direct];
        let r1 = unsafe {
            libc::syscall(
                SYS_IO_URING_REGISTER,
                ring.ring_fd,
                IORING_REGISTER_FILES,
                fds.as_ptr(),
                1u32,
            )
        };
        if r1 != 0 {
            bail!(
                "io_uring IORING_REGISTER_FILES failed: {}",
                std::io::Error::last_os_error()
            );
        }

        let iov = [libc::iovec {
            iov_base: bounce as *mut libc::c_void,
            iov_len: bounce_len,
        }];
        let r2 = unsafe {
            libc::syscall(
                SYS_IO_URING_REGISTER,
                ring.ring_fd,
                IORING_REGISTER_BUFFERS,
                iov.as_ptr(),
                1u32,
            )
        };
        if r2 != 0 {
            bail!(
                "io_uring IORING_REGISTER_BUFFERS failed: {}",
                std::io::Error::last_os_error()
            );
        }

        Ok(ring)
    }

    pub(super) fn submit_and_reap(&mut self, runs: &[IoRun], bounce: *mut u8) -> Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
        let n = runs.len() as u32;
        unsafe {
            for run in runs {
                let idx = self.local_sq_tail & self.sq_mask;
                let sqe = &mut *self.sqes.add(idx as usize);
                *sqe = IoUringSqe {
                    opcode: IORING_OP_READ_FIXED,
                    flags: IOSQE_FIXED_FILE,
                    ioprio: 0,
                    fd: 0,
                    off: (run.start_page * PAGE_SIZE) as u64,
                    addr: bounce.add(run.buf_off) as u64,
                    len: (run.num_pages * PAGE_SIZE) as u32,
                    rw_flags: 0,
                    user_data: (run.expected_bytes as u64)
                        | (((run.num_pages * PAGE_SIZE) as u64) << 32),
                    buf_index: 0,
                    personality: 0,
                    splice_fd_in: 0,
                    pad2: [0; 2],
                };
                *self.sq_array.add(idx as usize) = idx;
                self.local_sq_tail = self.local_sq_tail.wrapping_add(1);
            }
            fence(Ordering::Release);
            *self.sq_tail = self.local_sq_tail;

            let mut submitted = 0u32;
            while submitted < n {
                let r = libc::syscall(
                    SYS_IO_URING_ENTER,
                    self.ring_fd,
                    n - submitted,
                    0u32,
                    0u32,
                    ptr::null::<libc::c_void>(),
                    0usize,
                );
                if r < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    bail!("io_uring_enter submit failed: {err}");
                }
                submitted += r as u32;
            }

            let mut got = 0u32;
            let mut first_err: Option<anyhow::Error> = None;
            while got < n {
                let mut h = *self.cq_head;
                let t = (*self.cq_tail).load(Ordering::Acquire);
                if h == t {
                    let r = libc::syscall(
                        SYS_IO_URING_ENTER,
                        self.ring_fd,
                        0u32,
                        n - got,
                        IORING_ENTER_GETEVENTS,
                        ptr::null::<libc::c_void>(),
                        0usize,
                    );
                    if r < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                        bail!("io_uring_enter reap failed: {err}");
                    }
                    continue;
                }
                while h != t && got < n {
                    let cqe = *self.cqes.add((h & self.cq_mask) as usize);
                    let expected = (cqe.user_data & 0xFFFF_FFFF) as i32;
                    let max_len = (cqe.user_data >> 32) as i32;
                    if (cqe.res < expected || cqe.res > max_len) && first_err.is_none() {
                        first_err = Some(anyhow::anyhow!(
                            "io_uring short/failed read: res={} expected={}..={}",
                            cqe.res,
                            expected,
                            max_len
                        ));
                    }
                    h = h.wrapping_add(1);
                    got += 1;
                }
                fence(Ordering::Release);
                *self.cq_head = h;
            }
            if let Some(err) = first_err {
                return Err(err);
            }
        }
        Ok(())
    }
}

impl Drop for RawIoUring {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.sqes as *mut libc::c_void, self.sqes_sz);
            if self.cq_ptr != self.sq_ptr {
                libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_ring_sz);
            }
            libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_ring_sz);
            libc::close(self.ring_fd);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct IoRun {
    pub(super) start_page: usize,
    pub(super) num_pages: usize,
    pub(super) buf_off: usize,
    pub(super) expected_bytes: usize,
}
