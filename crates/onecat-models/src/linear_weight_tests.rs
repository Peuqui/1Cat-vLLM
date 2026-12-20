// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — GPU test of the MXFP8 byte-scale linear (the card `GLM5_TEST_GPU` names, device 0
// when unset; pick the card with CUDA_VISIBLE_DEVICES): a pack with E8M0 scale bytes in `fp8_mx32`
// resolves and multiplies, a pack that still holds MXFP8 scales as FP32 (made before the byte
// format) is refused, block-128 weights keep their FP32 scales. The MXFP8 weight carries different
// codes in every element and a different scale per 32-column block, so a kernel that mixes up
// rows, blocks or the scale byte of a block cannot hit the host product by accident.

use std::path::PathBuf;
use std::ptr;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatQuantLayout, stream_sync};
use onecat_weights::{LoadOptions, OnecwWriter, WeightArena};

use crate::LinearWeight;
use crate::glm5::test_support::{e4m3_to_f32, f16_to_f32, session};

const N: usize = 8;
const K: usize = 64;
/// E4M3 code of 1.0.
const ONE_E4M3: u8 = 0x38;
/// E8M0 exponent byte of 2^0.
const ONE_E8M0: u8 = 127;
/// Columns that share one scale byte of an MXFP8 row.
const BLOCK: usize = 32;
/// The kernel accumulates the row in FP32 and rounds once to FP16, whose round-to-nearest error is at
/// most 2^-11 of the value; the error is measured against max(|want|, 1). Measured on the V100 and
/// the RTX 8000: 3.12e-4 worst over the eight rows, i.e. below this bound.
const TOLERANCE: f64 = 1.0 / 2048.0;

/// The E4M3 code of element `(row, col)` of the MXFP8 weight: finite, 0.25 up to 7.5 in magnitude,
/// with the sign flipping along both axes.
fn mx_code(row: usize, col: usize) -> u8 {
    let magnitude = 0x28 + ((row * 5 + col * 3) % 0x20) as u8;
    if (row + col).is_multiple_of(3) {
        magnitude | 0x80
    } else {
        magnitude
    }
}

/// The E8M0 byte of block `block` of row `row`: 2^(i mod 3) for the running block index `i`, so
/// the exponent differs from block to block and from row to row.
fn mx_scale(row: usize, block: usize) -> u8 {
    ONE_E8M0 + ((row * (K / BLOCK) + block) % 3) as u8
}

/// One activation of the test row as FP16 bits: sixteenths from -1.0 to 1.0 in an order no
/// block-wise symmetry survives.
fn input_bits(col: usize) -> u16 {
    let sixteenths = (col * 7 % 33) as f32 - 16.0;
    onecat_weights::f32_to_f16(sixteenths / 16.0)
}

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
            Tensor {
                data: (0..N * K).map(|i| mx_code(i / K, i % K)).collect(),
                ..fp8("mx", "fp8_mx32", [N, K])
            },
            Tensor {
                data: (0..N * K / BLOCK)
                    .map(|i| mx_scale(i / (K / BLOCK), i % (K / BLOCK)))
                    .collect(),
                ..scale("mx", "uint8", "fp8_mx32", [N, K / BLOCK], &[ONE_E8M0])
            },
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
#[ignore = "needs a GPU: run with --ignored"]
fn mxfp8_scale_bytes_resolve_and_old_fp32_mxfp8_packs_are_refused() -> Result<()> {
    let sess = session()?;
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

    let stream = sess.compute_stream();
    let input_host: Vec<u16> = (0..K).map(input_bits).collect();
    let input = sess.alloc_buffer(K * 2)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&input), &input_host, stream)?;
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
    // The product on the host in double precision: code * 2^(scale byte - 127) * input, summed
    // over the row.
    let mut worst = 0.0f64;
    for (row, bits) in out.iter().enumerate() {
        let want: f64 = (0..K)
            .map(|col| {
                let scale = 2f64.powi(i32::from(mx_scale(row, col / BLOCK)) - i32::from(ONE_E8M0));
                f64::from(e4m3_to_f32(mx_code(row, col)))
                    * scale
                    * f64::from(f16_to_f32(input_host[col]))
            })
            .sum();
        let got = f64::from(f16_to_f32(*bits));
        let error = (got - want).abs() / want.abs().max(1.0);
        assert!(
            error <= TOLERANCE,
            "row {row}: got {got}, want {want} (relative error {error:e})"
        );
        worst = worst.max(error);
    }
    eprintln!("mxfp8 linear: worst relative error {worst:e}");
    Ok(())
}
