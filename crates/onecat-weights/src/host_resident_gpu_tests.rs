// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — GPU tests of host-resident tensors (the card `GLM5_TEST_GPU` names, device 0
// when unset; pick the card with CUDA_VISIBLE_DEVICES):
//
// * mapped_host_buffer_is_read_by_the_gather_kernel: a mapped buffer filled on the host is read
//   correctly through its device address.
// * loader_keeps_the_marked_tensor_in_host_ram_and_the_rest_in_vram: the VRAM arena is smaller by
//   the tensor's span, the other tensors keep their bytes, and the host tensor's gather output
//   equals both the pack bytes and the gather from a normal VRAM load.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Session, stream_sync};

use onecat_plan::test_env;

use crate::format::{ONECW_TENSOR_ALIGN, align_up};
use crate::loader::{LoadOptions, WeightArena};
use crate::onecw_writer::OnecwWriter;

const VOCAB: usize = 1024;
const HIDDEN: usize = 64;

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
#[ignore = "needs a GPU: run with --ignored"]
fn mapped_host_buffer_is_read_by_the_gather_kernel() -> Result<()> {
    let sess = Session::new(test_env::gpu_device()?)?;
    sess.bind_thread()?;
    let table = pseudo_bytes(VOCAB * HIDDEN * 2, 7);
    let host = sess.alloc_host_mapped(table.len())?;
    assert_eq!(host.len(), table.len());
    // SAFETY: the buffer is `table.len()` bytes long and nothing reads it yet.
    unsafe { std::ptr::copy_nonoverlapping(table.as_ptr(), host.host_mut_ptr(), table.len()) };

    let gathered = gather_rows(&sess, DevicePtr::from_raw(host.device_ptr()), VOCAB)?;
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
    fn write() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("onecat_host_resident_{}", std::process::id()));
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
            (onecat_plan::EMBED_TOKENS_TENSOR, &embed),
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
                false,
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
#[ignore = "needs a GPU: run with --ignored"]
fn loader_keeps_the_marked_tensor_in_host_ram_and_the_rest_in_vram() -> Result<()> {
    let sess = Session::new(test_env::gpu_device()?)?;
    sess.bind_thread()?;
    let pack = Pack::write()?;
    let embed_name = onecat_plan::EMBED_TOKENS_TENSOR;
    let plain = WeightArena::load_rank(&sess, None, &pack.dir, 0, 1, &LoadOptions::default())?;
    let host_opts = LoadOptions {
        host_resident: vec![embed_name.to_string()],
        ..LoadOptions::default()
    };
    let host = WeightArena::load_rank(&sess, None, &pack.dir, 0, 1, &host_opts)?;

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
    Ok(())
}
