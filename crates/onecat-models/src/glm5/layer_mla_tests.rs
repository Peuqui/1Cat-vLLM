// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of a whole GLM-5.3-Flash MLA layer (mHC collapse → sparse MLA → expand → mHC collapse →
// MoE → expand) against an independent CPU reference. Layer 3 of the `3,1,41` stage-1 pack.
//
// Set `GLM_CHECKPOINT_DIR` and `GLM5_TEST_PACK_DIR` like the MLA test; `GLM5_TEST_GPU` picks the
// device (default 0). The test is `#[ignore]`d: it needs the checkpoint. One sequence runs through three
// steps (20 tokens, 1 token, 3 tokens) over shuffled cache blocks, so the latent cache carries rows
// across calls. The context stays below `index_topk`, so the reference attends to all of it.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm::KdaChunkCount;
use onecat_ops::{DeviceMutPtr, DevicePtr};
use onecat_plan::{GlmStageLayers, ModelConfig, glm_indexer_owned, test_env};
use onecat_weights::{LoadOptions, WeightArena};

use super::latent_rows::cached_latent_rows;
use super::layer_tests::{HyperConn, STREAMS, expand};
use super::mla_tests::Reference as MlaReference;
use super::moe_tests::{Nvfp4Experts, Reference as MoeReference, reference_block};
use super::test_support::{
    Gpu, activations, bind_prepacked, checkpoint, ensure_pack, f16_rounded, f16_to_f32, f16s, f32s,
    load_reference_rank, rel_rms, session, upload,
};
use super::{
    Glm5Batch, Glm5HcScratch, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec, Glm5LayerState,
    Glm5MlaCache,
};

const LAYER: usize = 3;
const SPLIT: &str = "3,1,41";
const STEPS: [usize; 3] = [20, 1, 3];
const BLOCK_SIZE: i32 = 16;
const BLOCK_TABLE: [i32; 4] = [3, 1, 2, 0];
const SLOT: i32 = 1;
const RING: i32 = 16;
const MAX_CONTEXT: i32 = 64;
const TOP_K: usize = 8;

fn rms(values: &[f32]) -> f32 {
    (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32).sqrt()
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 1 pack (3,1,41, made on demand)"]
fn mla_layer_with_mhc_and_moe_matches_the_cpu_reference() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 1)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &super::test_support::whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;

    let sess = session()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    // The reference reads the RAW experts; `arena` is rewritten in place by `resolve`.
    let reference_arena = load_reference_rank(&sess, None, &pack_dir, 0, 1)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };

    let layer = bind_prepacked(&sess, &cfg, |prepack, stream| {
        Glm5Layer::resolve(&arena, &cfg, &spec, LAYER, prepack, stream)
    })?;
    let prefix = format!("layers.{LAYER}");
    let attention = MlaReference::load(&gpu, &spec.mla)?;
    let hc_attn = HyperConn::load(&gpu, &format!("{prefix}.hc_attn"))?;
    let hc_ffn = HyperConn::load(&gpu, &format!("{prefix}.hc_ffn"))?;
    let input_norm = f16s(&gpu.whole(&format!("{prefix}.input_layernorm.weight"))?);
    let post_norm = f16s(&gpu.whole(&format!("{prefix}.post_attention_layernorm.weight"))?);
    let moe = MoeReference::load(&gpu, &format!("{prefix}.mlp"))?;
    let experts = Nvfp4Experts::load(
        &gpu,
        &format!("{prefix}.mlp.experts"),
        hidden,
        cfg.moe_intermediate_size,
    )?;

    let max_tokens = *STEPS.iter().max().unwrap_or(&1) as i32;
    let scratch = Glm5LayerScratch::new(
        &sess,
        &spec,
        max_tokens,
        MAX_CONTEXT,
        &GlmStageLayers::from_model_config(&cfg, LAYER, 1, false).unwrap(),
        glm_indexer_owned(1, MAX_CONTEXT as usize, BLOCK_SIZE as usize),
    )?;
    let cache = Glm5MlaCache::new(
        &sess,
        &spec.mla,
        BLOCK_SIZE,
        BLOCK_TABLE.len() as i32,
        SLOT + 1,
        RING,
        stream,
    )?;
    let state = Glm5LayerState::Mla(cache);
    let block_table = upload(&sess, &BLOCK_TABLE)?;
    let slots = upload(&sess, &[SLOT])?;
    let total: usize = STEPS.iter().sum();
    let embeddings = activations(total, hidden);
    let hc_scratch = Glm5HcScratch::new(&sess, max_tokens)?;
    let mut latent_rows: Vec<Vec<f32>> = Vec::new();
    let mut consumed = 0usize;

    for (step, &tokens) in STEPS.iter().enumerate() {
        let host = &embeddings[consumed * hidden..(consumed + tokens) * hidden];
        let embedding = upload(&sess, host)?;
        let streams_buf = sess.alloc_buffer(tokens * STREAMS * hidden * 4)?;
        hc_scratch.init_streams(
            &spec.hc,
            DevicePtr::from_buf(&embedding),
            DeviceMutPtr::from_buf(&streams_buf),
            tokens as i32,
            stream,
        )?;
        let offsets = upload(&sess, &[0, tokens as i32])?;
        let sequences = upload(&sess, &vec![0i32; tokens])?;
        let positions = upload(
            &sess,
            &(consumed as i32..(consumed + tokens) as i32).collect::<Vec<_>>(),
        )?;
        let batch = Glm5Batch {
            block_table: DevicePtr::from_buf(&block_table),
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets),
            token_to_seq: DevicePtr::from_buf(&sequences),
            positions: DevicePtr::from_buf(&positions),
            num_seqs: 1,
            num_tokens: tokens as i32,
            max_blocks_per_seq: BLOCK_TABLE.len() as i32,
            // An MLA layer: no KDA layer reads the count.
            kda_chunks: KdaChunkCount::default(),
            kda_replay: None,
        };
        layer.forward(
            &sess,
            &scratch,
            &state,
            &batch,
            DeviceMutPtr::from_buf(&streams_buf),
            None,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        let gpu_out = f32s(&gpu.copy_out(
            DevicePtr::from_buf(&streams_buf),
            tokens * STREAMS * hidden * 4,
        )?);

        // The cache rows of this step exist before any token attends; each token sees its prefix.
        let mut projection = 0f32;
        let mut streams_in = Vec::with_capacity(tokens);
        let mut mixes_attn = Vec::with_capacity(tokens);
        let first = latent_rows.len();
        // The cache holds the INT8 rows of the device's own `kv_a` projection: a code flips where an
        // FP16 ulp of the projection crosses a rounding boundary, so quantising the reference's
        // independently rounded rows would measure that flip noise, not the layer. The scratch
        // `kv_c` is gone after the layer (the MoE reuses its memory), so the rows are read from the
        // cache; the rows are checked against the unquantised reference row, which bounds the projection and
        // the INT8 error together.
        let Glm5LayerState::Mla(cache) = &state else {
            bail!("layer {LAYER} is not an MLA layer");
        };
        let device_rows = cached_latent_rows(
            &sess,
            cache,
            &BLOCK_TABLE,
            BLOCK_SIZE as usize,
            first..first + tokens,
        )?;
        for (t, row) in host.chunks(hidden).enumerate() {
            let embed: Vec<f32> = row.iter().map(|&b| f16_to_f32(b)).collect();
            let streams = vec![embed; STREAMS];
            let mixes = hc_attn.mixes(&streams, &spec.hc);
            let block_in =
                f16_rounded(hc_attn.collapse(&streams, &mixes, &input_norm, spec.hc.rms_eps));
            projection = projection.max(rel_rms(&device_rows[t], &attention.latent_row(&block_in)));
            latent_rows.push(device_rows[t].clone());
            streams_in.push((streams, block_in));
            mixes_attn.push(mixes);
        }
        let mut after_attention = Vec::with_capacity(tokens);
        let mut block_ins = Vec::with_capacity(tokens);
        let mut mixes_ffn = Vec::with_capacity(tokens);
        for (t, ((streams, block_in), mixes)) in streams_in.iter().zip(&mixes_attn).enumerate() {
            let block_out = f16_rounded(attention.forward(block_in, &latent_rows[..=first + t]));
            after_attention.push(expand(streams, mixes, &block_out));
        }
        for streams in &after_attention {
            let mixes = hc_ffn.mixes(streams, &spec.hc);
            block_ins.push(f16_rounded(hc_ffn.collapse(
                streams,
                &mixes,
                &post_norm,
                spec.hc.rms_eps,
            )));
            mixes_ffn.push(mixes);
        }
        let (routing, moe_out, _) = reference_block(
            &moe,
            &experts,
            &block_ins,
            &spec.moe,
            cfg.moe_intermediate_size,
        )?;
        let mut expected = Vec::with_capacity(tokens * STREAMS * hidden);
        let mut contribution = Vec::new();
        for ((streams, mixes), out) in after_attention.iter().zip(&mixes_ffn).zip(moe_out) {
            let block_out = f16_rounded(out);
            contribution.extend_from_slice(&block_out);
            expected.extend(expand(streams, mixes, &block_out).into_iter().flatten());
        }
        consumed += tokens;

        // The FFN input of the device (`block_in` still holds it after the layer) checks mHC and the
        // attention; the MoE then runs on that same input in the reference.
        let device_in = f16s(&gpu.copy_out(scratch.block_in.ptr(), tokens * hidden * 2)?);
        let input_err = rel_rms(&device_in, &block_ins.concat());
        let ids = gpu.copy_out(scratch.moe.expert_ids.ptr(), tokens * TOP_K * 4)?;
        let ids: Vec<i32> = ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        let other_experts: Vec<usize> = (0..tokens)
            .filter(|&t| {
                let mut want: Vec<i32> = routing[t].iter().map(|&(e, _)| e as i32).collect();
                let mut got = ids[t * TOP_K..(t + 1) * TOP_K].to_vec();
                want.sort_unstable();
                got.sort_unstable();
                want != got
            })
            .collect();
        let err = rms(&gpu_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>());
        eprintln!(
            "step {step} ({tokens} tokens): streams rms {:.4}, MoE block rms {:.4}, FFN input rel err {input_err:.5}, cached latent rows against the reference {projection:.2e}, tokens with other experts {other_experts:?}, error rms {err:.5}",
            rms(&expected),
            rms(&contribution),
        );
        // INT8 with one scale per 64 values rounds each value by at most half a step of max / 127; for
        // a row whose largest value is about three times its rms that is 3 / (127 * sqrt(12)) = 6.8e-3
        // relative rms. Measured on the V100: 5.9e-3 to 6.6e-3 over the three steps.
        assert!(
            projection < 1e-2,
            "step {step}: cached latent rows differ from the reference by {projection}"
        );
        assert!(rms(&contribution) > 1e-3, "MoE block output is degenerate");
        assert!(input_err < 2e-3, "step {step}: FFN input error {input_err}");
        assert!(other_experts.is_empty(), "step {step}: routing differs");
        assert!(
            err < 0.005 * rms(&contribution),
            "step {step}: error rms {err} too large"
        );
    }
    Ok(())
}
