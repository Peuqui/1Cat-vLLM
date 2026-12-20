// SPDX-License-Identifier: Apache-2.0
// GPU tests of the INT8 copies a DFlash2 pack carries: the packer's CPU quantisation is the
// kernel's, bit for bit, and a GEMM over either copy gives the same output.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmInt8Qpn8Desc, device_free_vram};
use onecat_plan::{KvCodecKind, ModelFamily, test_env};
use onecat_weights::dflash2_int8::{m8_code_bytes, m8_scale_bytes, quantize_m8};
use onecat_weights::f32_to_f16;
use onecat_weights::{LoadOptions, OnecwWriter, WeightArena};

use super::SharedDFlash2Engine;
use super::forward::DFLASH_SM70_WIDE_OUTPUT_SCALE;
use super::glm_tests::{host_config, load_pack};
use super::m8_weights::read_m8_meta;
use super::weights::parse_dflash2_meta_slice;
use crate::glm5::test_support::{Lcg, download, session, upload};

/// Rows of every kind a drafter holds: ordinary, tiny, huge (the scale clamps), zero, and rows of
/// exact ties (scale 1, values `n + 0.5`) that tell round-half-even from round-half-away.
fn weight(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut values = Vec::with_capacity(n * k);
    for row in 0..n {
        let amplitude = match row % 8 {
            0 => 1e-4,
            1 => 0.05,
            2 => 1.0,
            3 => 200.0,
            4 => 30_000.0,
            5 => 0.0,
            // The stored scale (times 128) clamps at the FP16 maximum.
            6 => 65_000.0,
            _ => 3.0,
        };
        for column in 0..k {
            let v = if row % 8 == 7 {
                // amax 127 in each block puts the scale at exactly 1; the rest are ties.
                match column % 128 {
                    0 => 127.0,
                    c => (c % 9) as f32 * if c % 2 == 0 { 1.0 } else { -1.0 } + 0.5,
                }
            } else {
                rng.unit() * 2.0 * amplitude
            };
            values.push(v);
        }
    }
    values
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect()
}

/// (n, k) of the projections of the GLM drafter and of a Qwen4-sized one.
const SHAPES: [(usize, usize); 6] = [
    (6144, 4096),
    (4096, 4096),
    (1024, 4096),
    (24576, 4096),
    (2048, 4096),
    (4096, 2048),
];

#[test]
#[ignore = "needs a GPU (GLM5_TEST_GPU picks the card)"]
fn the_packers_cpu_quantisation_is_the_gpu_kernels_bit_for_bit() -> Result<()> {
    let sess = session()?;
    let stream = sess.compute_stream();
    for (i, &(n, k)) in SHAPES.iter().enumerate() {
        let fp16 = weight(n, k, 7 + i as u64);
        let want = quantize_m8(&fp16, n, k)?;
        let source = upload(&sess, &fp16)?;
        let codes = sess.alloc_buffer(m8_code_bytes(n, k))?;
        let scales = sess.alloc_buffer(m8_scale_bytes(n, k))?;
        ops_linear::int8_qpn8_quant_pack_fp16(
            &[DevicePtr::from_buf(&source)],
            &[n as i32],
            DeviceMutPtr::from_buf(&codes),
            DeviceMutPtr::from_buf(&scales),
            k as i32,
            stream,
        )?;
        let got_codes: Vec<u8> = download(&sess, DevicePtr::from_buf(&codes), want.codes.len())?;
        let got_scales: Vec<u8> = download(&sess, DevicePtr::from_buf(&scales), want.scales.len())?;
        let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
        assert_eq!(
            first(&got_codes, &want.codes),
            None,
            "{n} x {k}: codes differ"
        );
        assert_eq!(
            first(&got_scales, &want.scales),
            None,
            "{n} x {k}: scales differ"
        );
        eprintln!(
            "{n} x {k}: {} code bytes and {} scale bytes equal",
            want.codes.len(),
            want.scales.len()
        );
    }
    Ok(())
}

/// The `o_proj` GEMM of a draft round (`alpha = 1 / 256`, 1 to 8 rows) over the pack's copy and over
/// the runtime-quantised copy gives the same FP16 bytes, for a GLM-sized and a Qwen4-sized weight.
#[test]
#[ignore = "needs a GPU (GLM5_TEST_GPU picks the card)"]
fn the_o_proj_output_is_the_same_over_the_pack_copy_and_the_runtime_copy() -> Result<()> {
    let sess = session()?;
    let stream = sess.compute_stream();
    let alpha = 1.0 / DFLASH_SM70_WIDE_OUTPUT_SCALE;
    for (i, &(n, k)) in [(4096usize, 4096usize), (2048, 4096)].iter().enumerate() {
        let fp16 = weight(n, k, 31 + i as u64);
        let pack = quantize_m8(&fp16, n, k)?;
        let source = upload(&sess, &fp16)?;
        let runtime_codes = sess.alloc_buffer(m8_code_bytes(n, k))?;
        let runtime_scales = sess.alloc_buffer(m8_scale_bytes(n, k))?;
        ops_linear::int8_qpn8_quant_pack_fp16(
            &[DevicePtr::from_buf(&source)],
            &[n as i32],
            DeviceMutPtr::from_buf(&runtime_codes),
            DeviceMutPtr::from_buf(&runtime_scales),
            k as i32,
            stream,
        )?;
        let pack_codes = upload(&sess, &pack.codes)?;
        let pack_scales = upload(&sess, &pack.scales)?;
        let mut rng = Lcg(99);
        for rows in [1usize, 7, 8] {
            let input: Vec<u8> = (0..rows * k)
                .flat_map(|_| f32_to_f16(rng.unit() * 4.0).to_le_bytes())
                .collect();
            let a = upload(&sess, &input)?;
            let mut outputs = Vec::new();
            for (codes, scales) in [
                (&runtime_codes, &runtime_scales),
                (&pack_codes, &pack_scales),
            ] {
                let out = sess.alloc_buffer(rows * n * 2)?;
                let outs = [DeviceMutPtr::from_buf(&out)];
                let ns = [n as i32];
                ops_linear::gemm_int8_qpn8_sm70(
                    &OnecatGemmInt8Qpn8Desc {
                        a: a.as_ptr(),
                        codes: codes.as_ptr(),
                        scales_f16: scales.as_ptr(),
                        outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs),
                        n_list: ns.as_ptr(),
                        num_outs: 1,
                        ba_weight: std::ptr::null(),
                        b_out: std::ptr::null_mut(),
                        a_out: std::ptr::null_mut(),
                        ba_n: 0,
                        m: rows as i32,
                        k: k as i32,
                        alpha,
                    },
                    stream,
                )?;
                outputs.push(download::<u8>(
                    &sess,
                    DevicePtr::from_buf(&out),
                    rows * n * 2,
                )?);
            }
            assert!(
                outputs[0] == outputs[1],
                "{n} x {k}, {rows} rows: o_proj output differs"
            );
        }
    }
    ops_mem::stream_sync(stream)?;
    Ok(())
}

/// The loader takes the pack's INT8 copies and holds the run to the rows the pack was made for.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR (the packed GLM drafter) and a GPU"]
fn the_loader_holds_a_run_to_the_rows_the_pack_was_made_for() -> Result<()> {
    let sess = session()?;
    let pack = test_env::require_path("GLM_DFLASH2_PACK_DIR")?;
    let (arena, meta) = load_pack(&sess, &pack)?;
    let m8 = read_m8_meta(&arena, sess.compute_stream())?;
    // One sequence runs one block: the pack serves the block's rows and no more.
    assert_eq!(m8.max_draft_rows, meta.block_size);
    assert!(m8.o_scaled);
    let floor = ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor();
    let block = meta.block_size;
    let engine = SharedDFlash2Engine::init(
        &sess,
        &arena,
        &meta,
        host_config(block, KvCodecKind::Fp16, floor),
        sess.compute_stream(),
    )?;
    assert!(
        engine.shared.layers.iter().all(|l| l.q_proj.is_none()
            && l.o_proj.is_none()
            && l.gate_up_proj.is_none()
            && l.down_proj.is_none()
            && l.m8_qkv.is_some()
            && l.m8_gate_up.is_some()),
        "the engine reads the pack's INT8 copies and holds no FP16 copy of them"
    );
    drop(engine);
    let mut two_sequences = host_config(block, KvCodecKind::Fp16, floor);
    two_sequences.df_max_batch = 2;
    let err = SharedDFlash2Engine::init(&sess, &arena, &meta, two_sequences, sess.compute_stream())
        .err()
        .expect("a run of two sequences needs more rows than the pack serves");
    let message = format!("{err:#}");
    assert!(
        message.contains(&format!("{} rows per round", 2 * block))
            && message.contains(&format!("`--draft-sequences 2` for {} rows", 2 * block))
            && message.contains("--dflash2-dir <drafter dir>"),
        "{message}"
    );
    Ok(())
}

/// A drafter pack of the old format (no `dflash2.m8.meta`, no INT8 copies): one small tensor in a
/// `.1cw`, which is all the loader has to look at before it refuses the pack.
struct OldPack(PathBuf);

impl OldPack {
    fn write() -> Result<Self> {
        let dir =
            std::env::temp_dir().join(format!("onecat_old_dflash2_pack_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let mut writer = OnecwWriter::create(
            WeightArena::rank_file_path(&dir, 0),
            0,
            1,
            1,
            1,
            "dflash2",
            true,
            false,
        )?;
        let data = vec![0u8; 2 * 16];
        writer.add_tensor(
            "dflash2.fc.weight".to_string(),
            Some(&data),
            "fp16",
            "row_major".to_string(),
            vec![4, 4],
            data.len() as u64,
            true,
            1.0,
            true,
        )?;
        writer.finish()?;
        Ok(Self(dir))
    }
}

impl Drop for OldPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A pack from before the INT8 copies in the pack is refused with the way out.
#[test]
#[ignore = "needs a GPU (GLM5_TEST_GPU picks the card)"]
fn a_pack_without_int8_copies_is_refused() -> Result<()> {
    let sess = session()?;
    let old = OldPack::write()?;
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &old.0, 0, 1, &load)?;
    // The GLM drafter's dimensions: 5 layers, hidden 4096, FFN 12288, 32 query and 8 KV heads of
    // 128, a block of 8, taps after five layers.
    let meta = parse_dflash2_meta_slice(&[
        5, 4096, 12288, 32, 8, 128, 8, 1, 3, 128, 2048, 5, 5, 14, 24, 33, 42, 0, 0, 0,
    ])?;
    let floor = ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor();
    let err = SharedDFlash2Engine::init(
        &sess,
        &arena,
        &meta,
        host_config(meta.block_size, KvCodecKind::Fp16, floor),
        sess.compute_stream(),
    )
    .err()
    .expect("an old pack must not load");
    let message = format!("{err:#}");
    assert!(
        message.contains("predates the INT8 copies")
            && message.contains("onecat pack --model <model dir> --dflash2-dir <drafter dir>"),
        "{message}"
    );
    Ok(())
}

/// What the planner counts for the engine's scratch is what init allocates beyond the pack and the
/// draft KV: the INT8 copies are in the pack, so they are in neither.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR (the packed GLM drafter) and a GPU"]
fn the_planners_scratch_is_what_init_allocates() -> Result<()> {
    let sess = session()?;
    let pack = test_env::require_path("GLM_DFLASH2_PACK_DIR")?;
    let (arena, meta) = load_pack(&sess, &pack)?;
    let floor = ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor();
    let host = host_config(meta.block_size, KvCodecKind::Fp16, floor);
    let (max_batch, step_tokens) = (host.df_max_batch, host.max_step_tokens);
    ops_mem::stream_sync(sess.compute_stream())?;
    let before = device_free_vram(sess.device_id())?;
    let engine = SharedDFlash2Engine::init(&sess, &arena, &meta, host, sess.compute_stream())?;
    ops_mem::stream_sync(sess.compute_stream())?;
    let taken = before - device_free_vram(sess.device_id())?;
    let kv = 2 * meta.num_layers as u64 * engine.shared.df_kv_bytes as u64;
    let scratch = taken - kv;
    let planned = meta.estimate_scratch_vram_bytes(1, max_batch, step_tokens, false) as u64;
    let mib = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    eprintln!(
        "init took {:.1} MiB: KV {:.1} MiB, scratch {:.1} MiB; planned scratch {:.1} MiB",
        mib(taken),
        mib(kv),
        mib(scratch),
        mib(planned)
    );
    // The plan carries a 64 MiB margin and the engine's few small buffers; allocation rounds up.
    assert!(
        scratch <= planned,
        "init took {scratch} B of scratch, the plan counts {planned} B"
    );
    assert!(
        planned - scratch <= 128 << 20,
        "the plan counts {planned} B of scratch, init took {scratch} B"
    );
    Ok(())
}
