// SPDX-License-Identifier: Apache-2.0
// GPU test of the INT8 latent MLA attention on real GLM-5.3-Flash data (layer 3): latent rows
// `rms_norm(kv_a_proj(x))` and queries `q_latent(x)` from the layer's weights, so the scores have
// the model's own sharpness. A prefill batch (tensor-core kernel, two tokens and more) and the same
// tokens one by one (scalar kernel) are held against the CPU attention over the rows the INT8
// cache holds, and against each other.
//
// Needs `GLM_CHECKPOINT_DIR` and `GLM5_TEST_PACK_DIR` like `mla_tests.rs`; the test is `#[ignore]`d for that reason.

use anyhow::Result;
use onecat_ops::OnecatMlaLatentInt8Desc;
use onecat_ops::mla::attn_mla_latent_int8;
use onecat_weights::f32_to_f16;

use super::mla_attn_int8_tests::{Batch, build_caches_from_rows};
use super::mla_attn_tests::{
    BLOCK_SIZE, LATENT, SOFTMAX_SCALE, Shape, Token, reference, topk_list,
};
use super::mla_tests::{LayerEnv, Reference};
use super::test_support::{Lcg, activations, f16_to_f32, rel_rms};

/// Two sequences longer than `index_topk`, so the full-width lists leave positions out.
const SEQ_LEN: [usize; 2] = [2200, 2100];
/// Queries at the end of each sequence; together one prefill batch of 64 tokens.
const QUERIES_PER_SEQ: usize = 32;
const TOPK: usize = 2051;
/// Largest relative RMS error of a single token against the CPU attention (FP16 rounding of the
/// output is 5e-4).
const TOKEN_LIMIT: f32 = 2e-3;
/// Largest relative RMS difference between the tensor-core and the scalar kernel.
const VS_SCALAR_LIMIT: f32 = 1e-3;

fn tokens(rng: &mut Lcg) -> Vec<Token> {
    SEQ_LEN
        .iter()
        .enumerate()
        .flat_map(|(seq, &len)| (len - QUERIES_PER_SEQ..len).map(move |pos| (seq, pos)))
        .map(|(seq, pos)| Token {
            seq,
            pos,
            topk: topk_list(rng, pos, TOPK),
        })
        .collect()
}

fn copy(t: &Token) -> Token {
    Token {
        seq: t.seq,
        pos: t.pos,
        topk: t.topk.clone(),
    }
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 1 pack (3,1,41, made on demand)"]
fn int8_latent_attention_on_layer3_data_matches_cpu_and_scalar() -> Result<()> {
    let env = LayerEnv::load()?;
    let layer = Reference::load(&env.gpu(), &env.spec)?;
    let (sess, spec) = (&env.sess, env.spec);
    assert_eq!(spec.softmax_scale(), SOFTMAX_SCALE);
    let (hidden, heads) = (spec.hidden_size as usize, spec.num_heads as usize);
    let x = activations(SEQ_LEN.iter().sum(), hidden);
    let x_row = |seq: usize, pos: usize| -> Vec<f32> {
        let row = SEQ_LEN[..seq].iter().sum::<usize>() + pos;
        x[row * hidden..][..hidden]
            .iter()
            .map(|&b| f16_to_f32(b))
            .collect()
    };
    let rows: Vec<Vec<u16>> = (0..SEQ_LEN.len())
        .map(|seq| {
            (0..SEQ_LEN[seq])
                .flat_map(|pos| layer.latent_row(&x_row(seq, pos)))
                .map(f32_to_f16)
                .collect()
        })
        .collect();
    let shape = Shape {
        seq_len: SEQ_LEN.to_vec(),
        max_blocks: SEQ_LEN
            .iter()
            .max()
            .map_or(0, |len| len.div_ceil(BLOCK_SIZE)),
        topk: TOPK,
    };
    let caches = build_caches_from_rows(sess, &shape, &rows)?;

    let batch_tokens = tokens(&mut Lcg(0x9e37_79b9_7f4a_7c15));
    let q_host: Vec<u16> = batch_tokens
        .iter()
        .flat_map(|t| layer.q_latent(&x_row(t.seq, t.pos)))
        .map(f32_to_f16)
        .collect();
    let per_token = heads * LATENT;
    let run = |batch: &Batch| -> Result<Vec<f32>> {
        let desc = OnecatMlaLatentInt8Desc {
            softmax_scale: spec.softmax_scale(),
            ..batch.int8_desc(&shape, &caches)
        };
        attn_mla_latent_int8(sess, &desc, sess.compute_stream())?;
        batch.read_out(sess)
    };

    let all = batch_tokens.iter().map(copy).collect();
    let prefill = run(&Batch::with_query(sess, heads, all, &q_host)?)?;
    let mut scalar = Vec::with_capacity(prefill.len());
    for (i, t) in batch_tokens.iter().enumerate() {
        let q = &q_host[i * per_token..][..per_token];
        scalar.extend(run(&Batch::with_query(sess, heads, vec![copy(t)], q)?)?);
    }
    let q_f32: Vec<f32> = q_host.iter().map(|&b| f16_to_f32(b)).collect();
    let cpu = reference(&q_f32, &caches.int8_rows, &batch_tokens, heads);

    let worst_token = |got: &[f32]| {
        (0..batch_tokens.len()).fold(0f32, |m, i| {
            let span = i * per_token..(i + 1) * per_token;
            m.max(rel_rms(&got[span.clone()], &cpu[span]))
        })
    };
    let (tc_error, scalar_error) = (rel_rms(&prefill, &cpu), rel_rms(&scalar, &cpu));
    let (tc_worst, scalar_worst) = (worst_token(&prefill), worst_token(&scalar));
    let tc_vs_scalar = rel_rms(&prefill, &scalar);
    println!(
        "INT8 latent attention, layer 3 data, {heads} heads, top-k {TOPK}, {} tokens: \
         tensor-core prefill vs CPU {tc_error:.2e} (worst token {:.2e}), scalar per token vs CPU \
         {scalar_error:.2e} (worst token {:.2e}), tensor-core vs scalar {tc_vs_scalar:.2e}",
        batch_tokens.len(),
        tc_worst,
        scalar_worst,
    );
    assert!(tc_error < 2e-3, "tensor-core kernel error {tc_error}");
    assert!(scalar_error < 2e-3, "scalar kernel error {scalar_error}");
    // The limits per token and between the kernels, not only the error over the whole batch.
    assert!(tc_worst < TOKEN_LIMIT, "worst tensor-core token {tc_worst}");
    assert!(
        scalar_worst < TOKEN_LIMIT,
        "worst scalar token {scalar_worst}"
    );
    assert!(
        tc_vs_scalar < VS_SCALAR_LIMIT,
        "tensor-core vs scalar {tc_vs_scalar}"
    );
    Ok(())
}
