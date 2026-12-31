// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the dense MLP of GLM-5.3-Flash (12288 wide, MXFP8) against an independent CPU
// reference. The shared expert, the other user of the block, is covered by the MoE test.
//
// Set `GLM_CHECKPOINT_DIR` and `GLM5_TEST_KDA_PACK_DIR` like the KDA test (its stage 0 pack holds
// the dense layer 0); `GLM5_TEST_GPU` picks the device (default 0). The test is `#[ignore]`d.

use anyhow::Result;
use onecat_ops::DevicePtr;
use onecat_ops::mem as ops_mem;
use onecat_plan::{GlmTpDims, ModelConfig, test_env};
use onecat_weights::{LoadOptions, WeightArena};

use super::test_support::{
    Fp8Linear, Gpu, activations, checkpoint, ensure_pack, f16_to_f32, f16s, load_reference_rank,
    mid_activation, rel_rms, session, upload,
};
use super::{Glm5Exec, Glm5GatedMlp, Glm5MlpScratch, Glm5Workspace};

const LAYER: usize = 0;
const SPLIT: &str = "1,1,43";

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_KDA_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn dense_mlp_matches_the_cpu_reference() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_KDA_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let inter = GlmTpDims::new(&cfg, 1)?.dense_inter as i32;
    let hidden = cfg.hidden_size;
    assert_eq!((hidden, inter, cfg.swiglu_limit), (4096, 12288, 10.0));

    let sess = session()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    let reference_arena = load_reference_rank(&sess, None, &pack_dir, 0, 1)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };
    let prefix = format!("layers.{LAYER}.mlp");
    let gate_up = Fp8Linear::load(&gpu, &format!("{prefix}.gate_up_proj"))?;
    let down = Fp8Linear::load(&gpu, &format!("{prefix}.down_proj"))?;
    let mlp = Glm5GatedMlp::resolve(&arena, &prefix, hidden as i32, inter, cfg.swiglu_limit)?;
    let max_tokens = 130;
    let scratch = Glm5MlpScratch::new(&sess, max_tokens, hidden as i32, inter)?;
    let workspace = Glm5Workspace::new(&sess)?;
    let exec = Glm5Exec {
        sess: &sess,
        workspace: &workspace,
        stream,
    };

    // The last call scales the inputs up so that the SwiGLU clamp takes effect.
    for (tokens, shift) in [(1usize, 0u16), (5, 0), (130, 0), (5, 5)] {
        let host_x: Vec<u16> = activations(tokens, hidden)
            .into_iter()
            .map(|bits| bits + (shift << 10))
            .collect();
        let x = upload(&sess, &host_x)?;
        let x = DevicePtr::from_buf(&x);
        mlp.forward(&exec, &scratch, x, tokens as i32, scratch.out.mut_ptr())?;
        ops_mem::stream_sync(stream)?;
        let got = f16s(&gpu.copy_out(scratch.out.ptr(), tokens * hidden * 2)?);

        let (mut want, mut clamped) = (Vec::new(), 0usize);
        for row in host_x.chunks(hidden) {
            let row: Vec<f32> = row.iter().map(|&b| f16_to_f32(b)).collect();
            let projected = gate_up.apply(&row);
            let (gates, ups) = projected.split_at(inter as usize);
            clamped += gates.iter().filter(|&&g| g > cfg.swiglu_limit).count();
            clamped += ups.iter().filter(|u| u.abs() > cfg.swiglu_limit).count();
            want.extend(down.apply(&mid_activation(&projected, cfg.swiglu_limit)));
        }
        let rel = rel_rms(&got, &want);
        eprintln!("dense mlp, {tokens} tokens, shift {shift}: rel rms {rel:.6}, {clamped} clamped");
        assert!(rel < 2e-2, "dense mlp output {rel}");
        if shift > 0 {
            assert!(clamped > 0, "no value reaches the clamp");
        }
    }

    let too_long = upload(&sess, &activations(max_tokens as usize + 1, hidden))?;
    let err = mlp
        .forward(
            &exec,
            &scratch,
            DevicePtr::from_buf(&too_long),
            max_tokens + 1,
            scratch.out.mut_ptr(),
        )
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(
        err.contains("exceed the MLP scratch"),
        "a step longer than the scratch must be refused: '{err}'"
    );
    Ok(())
}
