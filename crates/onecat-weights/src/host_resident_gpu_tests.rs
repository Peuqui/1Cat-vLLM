// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of host-resident tensors (device 0; pick the card with
// CUDA_VISIBLE_DEVICES):
//
// * mapped_host_buffer_is_read_by_the_gather_kernel: a mapped buffer filled on the host is read
//   correctly through its device address.
// * loader_keeps_the_marked_tensor_in_host_ram_and_the_rest_in_vram: the VRAM arena is smaller by
//   the tensor's span, the other tensors keep their bytes, and the host tensor's gather output
//   equals both the pack bytes and the gather from a normal VRAM load.
// * ranks_of_one_process_share_a_replicated_host_tensor: two loads with one `SharedHostTensors` read
//   the replicated embedding into one buffer; a tensor that is a rank's own shard stays private.
// * concurrent_ranks_fill_a_shared_host_tensor_exactly_once: rank threads that ask for the tensor
//   at the same moment trigger exactly one fill and get the same buffer.
// * a_second_card_reads_a_shared_host_tensor_over_uva: needs two visible cards (for example
//   CUDA_VISIBLE_DEVICES=3,4); a buffer allocated under device 0 is read by device 1 at the same
//   address and the other way round. On a single card run the others with `--skip second_card`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, PinnedBuf, Session, stream_sync};

use crate::format::{ONECW_TENSOR_ALIGN, align_up};
use crate::host_shared::SharedHostTensors;
use crate::loader::{LoadOptions, WeightArena};
use crate::onecw_writer::OnecwWriter;

const VOCAB: usize = 1024;
const HIDDEN: usize = 64;
const EMBED_TOKENS: &str = "embed_tokens.weight";

fn pseudo_bytes(len: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

/// Gathers the rows `0..rows` of the FP16 table at `table` and returns their bytes.
fn gather_rows(sess: &Session, table: DevicePtr, rows: usize) -> Result<Vec<u8>> {
    let stream = sess.compute_stream();
    let ids: Vec<i32> = (0..rows as i32).collect();
    let token_ids = sess.alloc_buffer(ids.len() * 4)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&token_ids), &ids, stream)?;
    let out = sess.alloc_buffer(rows * HIDDEN * 2)?;
    ops_tensor::embedding_lookup_fp16(
        DevicePtr::from_buf(&token_ids),
        table,
        DeviceMutPtr::from_buf(&out),
        rows as i32,
        HIDDEN as i32,
        VOCAB as i32,
        stream,
    )?;
    download(&out, stream)
}

fn download(buf: &DeviceBuffer, stream: onecat_ops::OnecatStream) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; buf.len()];
    ops_mem::memcpy_d2h_slice_async(&mut bytes, DevicePtr::from_buf(buf), stream)?;
    stream_sync(stream)?;
    Ok(bytes)
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn mapped_host_buffer_is_read_by_the_gather_kernel() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let table = pseudo_bytes(VOCAB * HIDDEN * 2, 7);
    let host = PinnedBuf::<u8>::zeroed(table.len())?;
    assert_eq!(host.len(), table.len());
    fill_host(&host, &table);

    let gathered = gather_rows(&sess, host.as_device_ptr(), VOCAB)?;
    assert_eq!(gathered, table);
    Ok(())
}

struct Pack {
    dir: PathBuf,
    embed: Vec<u8>,
    post: Vec<u8>,
}

impl Pack {
    /// `pre` (300 B), `embed_tokens.weight` (VOCAB x HIDDEN FP16), `post` (4096 B).
    /// With `replicated`, all three tensors lie in the replicated prefix (identical on every rank).
    fn write(replicated: bool) -> Result<Self> {
        // The tests run on threads of one process and write and remove their packs on their own.
        static PACKS: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_host_resident_{}_{}",
            std::process::id(),
            PACKS.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        let mut w = OnecwWriter::create(
            WeightArena::rank_file_path(&dir, 0),
            0,
            1,
            1,
            1,
            "test",
            false,
            false,
        )?;
        let embed = pseudo_bytes(VOCAB * HIDDEN * 2, 11);
        let post = pseudo_bytes(4096, 13);
        let tensors: [(&str, &[u8]); 3] = [
            ("pre.weight", &pseudo_bytes(300, 3)),
            (EMBED_TOKENS, &embed),
            ("post.weight", &post),
        ];
        for (name, data) in tensors {
            let shape = vec![1, (data.len() / 2) as i64];
            w.add_tensor(
                name,
                Some(data),
                "fp16",
                "row_major",
                shape,
                data.len() as u64,
                replicated,
                1.0,
                false,
            )?;
        }
        w.finish()?;
        Ok(Self { dir, embed, post })
    }
}

impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn loader_keeps_the_marked_tensor_in_host_ram_and_the_rest_in_vram() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let pack = Pack::write(false)?;
    let embed_name = EMBED_TOKENS;
    let plain = WeightArena::load_rank(&sess, None, &pack.dir, 0, 1, &LoadOptions::default())?;
    let host_opts = LoadOptions {
        host_resident: vec![embed_name.to_string()],
        ..LoadOptions::default()
    };
    let mut host = WeightArena::load_rank(&sess, None, &pack.dir, 0, 1, &host_opts)?;
    assert!(host.is_host_resident(embed_name));
    assert!(!host.is_host_resident("post.weight"));
    assert!(!plain.is_host_resident(embed_name));

    // The VRAM arena is smaller by exactly the tensor's aligned span.
    let span = align_up(pack.embed.len() as u64, ONECW_TENSOR_ALIGN);
    assert_eq!(plain.manifest.arena_bytes - host.manifest.arena_bytes, span);
    assert_eq!(host.arena_bytes() as u64, host.manifest.arena_bytes);

    // The tensor after the cut moved down and still holds its bytes.
    let stream = sess.compute_stream();
    let (post_meta, post_ptr) = host.get("post.weight")?;
    assert_eq!(post_meta.offset, plain.get("post.weight")?.0.offset - span);
    let mut post = vec![0u8; pack.post.len()];
    ops_mem::memcpy_d2h_slice_async(&mut post, DevicePtr::from_raw(post_ptr), stream)?;
    stream_sync(stream)?;
    assert_eq!(post, pack.post);

    // The embedding is read in place from host RAM: same bytes as the pack and as a VRAM load.
    let (_, host_ptr) = host.get(embed_name)?;
    let (_, vram_ptr) = plain.get(embed_name)?;
    let from_host = gather_rows(&sess, DevicePtr::from_raw(host_ptr), VOCAB)?;
    let from_vram = gather_rows(&sess, DevicePtr::from_raw(vram_ptr), VOCAB)?;
    assert_eq!(from_host, pack.embed);
    assert_eq!(from_host, from_vram);

    // A tensor on the card cannot be given up; a host-resident one is gone afterwards.
    assert!(host.release_host_resident("post.weight").is_err());
    assert!(host.get("post.weight").is_ok());
    host.release_host_resident(embed_name)?;
    assert!(!host.is_host_resident(embed_name));
    assert!(host.get(embed_name).is_err());
    assert!(host.release_host_resident(embed_name).is_err());
    Ok(())
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn ranks_of_one_process_share_a_replicated_host_tensor() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let shared_opts = |names: &[&str]| LoadOptions {
        host_resident: names.iter().map(|n| n.to_string()).collect(),
        host_shared: Arc::new(SharedHostTensors::default()),
        ..LoadOptions::default()
    };

    // Replicated embedding: both loads of the process use the one buffer, and it holds the pack.
    let pack = Pack::write(true)?;
    let opts = shared_opts(&[EMBED_TOKENS]);
    let first = WeightArena::load_rank(&sess, None, &pack.dir, 0, 1, &opts)?;
    let second = WeightArena::load_rank(&sess, None, &pack.dir, 0, 1, &opts)?;
    let first_ptr = first.get(EMBED_TOKENS)?.1;
    assert_eq!(first_ptr, second.get(EMBED_TOKENS)?.1);
    // Only the first load read the shared embedding; the second reports the bytes it read itself.
    assert_eq!(
        first.timings.file_bytes_read - second.timings.file_bytes_read,
        pack.embed.len() as u64
    );
    let gathered = gather_rows(&sess, DevicePtr::from_raw(first_ptr), VOCAB)?;
    assert_eq!(gathered, pack.embed);

    // Once every arena is gone, the registry keeps nothing pinned: a reload reads the tensor again.
    drop((first, second));
    let mut read_again = false;
    drop(
        opts.host_shared
            .get_or_fill(EMBED_TOKENS, pack.embed.len(), |_| {
                read_again = true;
                Ok(())
            })?,
    );
    assert!(
        read_again,
        "the registry still holds the buffer of the dropped arenas"
    );
    let third = WeightArena::load_rank(&sess, None, &pack.dir, 0, 1, &opts)?;
    let gathered = gather_rows(
        &sess,
        DevicePtr::from_raw(third.get(EMBED_TOKENS)?.1),
        VOCAB,
    )?;
    assert_eq!(gathered, pack.embed);

    // A tensor that is the rank's own shard is never shared.
    let own = Pack::write(false)?;
    let opts = shared_opts(&[EMBED_TOKENS]);
    let a = WeightArena::load_rank(&sess, None, &own.dir, 0, 1, &opts)?;
    let b = WeightArena::load_rank(&sess, None, &own.dir, 0, 1, &opts)?;
    assert_ne!(a.get(EMBED_TOKENS)?.1, b.get(EMBED_TOKENS)?.1);
    Ok(())
}

/// Copies `bytes` into the start of the mapped buffer.
fn fill_host(buffer: &PinnedBuf<u8>, bytes: &[u8]) {
    // SAFETY: the callers pass a buffer of exactly `bytes.len()` bytes that nothing else reads yet.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            buffer.as_host_mut_ptr().as_mut_ptr() as *mut u8,
            bytes.len(),
        )
    };
}

#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn concurrent_ranks_fill_a_shared_host_tensor_exactly_once() -> Result<()> {
    const RANKS: usize = 4;
    let table = pseudo_bytes(VOCAB * HIDDEN * 2, 21);
    let registry = SharedHostTensors::default();
    let fills = AtomicUsize::new(0);
    let start = Barrier::new(RANKS);

    let buffers = std::thread::scope(|scope| -> Result<Vec<Arc<PinnedBuf<u8>>>> {
        let ranks: Vec<_> = (0..RANKS)
            .map(|_| {
                scope.spawn(|| -> Result<Arc<PinnedBuf<u8>>> {
                    let sess = Session::new(0)?;
                    sess.bind_thread()?;
                    start.wait();
                    registry.get_or_fill(EMBED_TOKENS, table.len(), |buffer| {
                        fills.fetch_add(1, Ordering::SeqCst);
                        // A slow fill: the other ranks reach the registry while it runs.
                        std::thread::sleep(Duration::from_millis(200));
                        fill_host(buffer, &table);
                        Ok(())
                    })
                })
            })
            .collect();
        ranks
            .into_iter()
            .map(|rank| match rank.join() {
                Ok(buffer) => buffer,
                Err(_) => bail!("a rank thread panicked"),
            })
            .collect()
    })?;

    assert_eq!(
        fills.load(Ordering::SeqCst),
        1,
        "the tensor was read more than once"
    );
    let first = buffers[0].as_device_ptr().as_ptr();
    assert!(buffers.iter().all(|b| b.as_device_ptr().as_ptr() == first));
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    assert_eq!(
        gather_rows(&sess, buffers[0].as_device_ptr(), VOCAB)?,
        table
    );
    Ok(())
}

#[test]
#[ignore = "needs two visible cards, for example CUDA_VISIBLE_DEVICES=3,4"]
fn a_second_card_reads_a_shared_host_tensor_over_uva() -> Result<()> {
    let visible = onecat_ops::device_count()?;
    if visible < 2 {
        bail!("this test needs two visible cards, {visible} visible (set CUDA_VISIBLE_DEVICES)");
    }
    let table = pseudo_bytes(VOCAB * HIDDEN * 2, 33);
    let registry = SharedHostTensors::default();
    // The buffer is allocated while `owner` is current and read by a thread of the other device.
    let read_across = |owner: i32, reader: i32, name: &str| -> Result<Vec<u8>> {
        let buffer = std::thread::scope(|scope| {
            scope
                .spawn(|| -> Result<Arc<PinnedBuf<u8>>> {
                    let sess = Session::new(owner)?;
                    sess.bind_thread()?;
                    registry.get_or_fill(name, table.len(), |buffer| {
                        fill_host(buffer, &table);
                        Ok(())
                    })
                })
                .join()
        })
        .map_err(|_| anyhow::anyhow!("the allocating thread panicked"))??;
        std::thread::scope(|scope| {
            scope
                .spawn(|| -> Result<Vec<u8>> {
                    let sess = Session::new(reader)?;
                    sess.bind_thread()?;
                    gather_rows(&sess, buffer.as_device_ptr(), VOCAB)
                })
                .join()
        })
        .map_err(|_| anyhow::anyhow!("the reading thread panicked"))?
    };
    assert_eq!(
        read_across(0, 1, "a")?,
        table,
        "device 1 reading a buffer of device 0"
    );
    assert_eq!(
        read_across(1, 0, "b")?,
        table,
        "device 0 reading a buffer of device 1"
    );
    Ok(())
}
