// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — GPU test of the MXFP8 byte-scale linear (device 0; pick the card with
// CUDA_VISIBLE_DEVICES): a pack with E8M0 scale bytes in `fp8_mx32` resolves and multiplies, a pack
// that still holds MXFP8 scales as FP32 (made before the byte format) is refused, block-128
// weights keep their FP32 scales.

use std::path::PathBuf;
use std::ptr;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatQuantLayout, Session, stream_sync};
use onecat_weights::{LoadOptions, OnecwWriter, WeightArena};

use onecat_weights::LinearWeight;

const N: usize = 8;
const K: usize = 64;
/// E4M3 code of 1.0.
const ONE_E4M3: u8 = 0x38;
/// E8M0 exponent byte of 2^0.
const ONE_E8M0: u8 = 127;
const ONE_F16: u16 = 0x3c00;

struct Tensor {
    name: String,
    dtype: &'static str,
    layout: String,
    shape: [usize; 2],
    data: Vec<u8>,
}

struct Pack(PathBuf);

impl Pack {
    fn write() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("onecat_mx32_linear_{}", std::process::id()));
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
        let one_f32 = 1.0f32.to_le_bytes();
        let fp8 = |name: &str, layout: &str, shape: [usize; 2]| Tensor {
            name: format!("{name}.weight"),
            dtype: "fp8_e4m3",
            layout: layout.to_string(),
            shape,
            data: vec![ONE_E4M3; shape[0] * shape[1]],
        };
        let scale = |name: &str, dtype, layout: &str, shape: [usize; 2], one: &[u8]| Tensor {
            name: format!("{name}.weight_scale_inv"),
            dtype,
            layout: layout.to_string(),
            shape,
            data: one.repeat(shape[0] * shape[1]),
        };
        let tensors = [
            fp8("mx", "fp8_mx32", [N, K]),
            scale("mx", "uint8", "fp8_mx32", [N, K / 32], &[ONE_E8M0]),
            fp8("old", "fp8_block32", [N, K]),
            scale("old", "fp32", "fp8_block32", [N, K / 32], &one_f32),
            fp8("b128", "fp8_block32", [128, 128]),
            scale("b128", "fp32", "fp8_block32", [1, 1], &one_f32),
        ];
        for t in tensors {
            w.add_tensor(
                t.name,
                Some(&t.data),
                t.dtype,
                t.layout,
                t.shape.map(|d| d as i64).to_vec(),
                t.data.len() as u64,
                false,
                1.0,
                false,
            )?;
        }
        w.finish()?;
        Ok(Self(dir))
    }
}

impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
#[ignore = "needs a CUDA device (CUDA_VISIBLE_DEVICES picks the card)"]
fn mxfp8_scale_bytes_resolve_and_old_fp32_mxfp8_packs_are_refused() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let pack = Pack::write()?;
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack.0, 0, 1, &load)?;

    let LinearWeight::Fp8 {
        layout,
        block_n,
        block_k,
        ..
    } = LinearWeight::resolve(&arena, "b128")?
    else {
        panic!("block-128 weight is not FP8");
    };
    assert_eq!(layout, OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32);
    assert_eq!((block_n, block_k), (128, 128));

    let err = LinearWeight::resolve(&arena, "old")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("1 x 32 scales must be E8M0 bytes in layout fp8_mx32"),
        "{err}"
    );

    let weight = LinearWeight::resolve(&arena, "mx")?;
    let LinearWeight::Fp8 {
        layout,
        block_n,
        block_k,
        ..
    } = weight
    else {
        panic!("MXFP8 weight is not FP8");
    };
    assert_eq!(layout, OnecatQuantLayout::ONECAT_LAYOUT_FP8_MX32);
    assert_eq!((block_n, block_k), (1, 32));

    // All codes 1.0, all scales 2^0, all inputs 1.0: every output is the sum of K ones.
    let stream = sess.compute_stream();
    let input = sess.alloc_buffer(K * 2)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&input), &[ONE_F16; K], stream)?;
    let output = sess.alloc_buffer(N * 2)?;
    weight.forward(
        &sess,
        DevicePtr::from_buf(&input).as_ptr(),
        DeviceMutPtr::from_buf(&output).as_mut_ptr(),
        1,
        ptr::null_mut(),
        0,
        stream,
    )?;
    let mut out = [0u16; N];
    ops_mem::memcpy_d2h_slice_async(&mut out, DevicePtr::from_buf(&output), stream)?;
    stream_sync(stream)?;
    // FP16 64.0
    assert_eq!(out, [0x5400; N]);
    Ok(())
}
