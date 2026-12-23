// SPDX-License-Identifier: Apache-2.0
// GPU test of the stage scratch arena (`onecat-plan/src/scratch_layout.rs`): buffers of different
// phases (KDA, MLA, dense MLP, MoE) share memory, so a layer must not read what an earlier layer
// left there. Layers 0..4 of the real checkpoint (three KDA layers with a dense MLP, one MLA layer
// with a MoE) run as one stage over steps of 130, 1, 3 and 128 tokens (the chunked KDA prefill and
// the recurrence step both run), and the whole scratch except the streams is overwritten with
// NaN (0xFF bytes) or with huge finite values (0x7F bytes) before every layer. The streams after
// every step must equal those of the run that left the scratch alone, bit for bit. The blocks
// themselves are checked against CPU references by their own tests (`kda_tests`, `moe_tests`,
// `layer_tests`, `layer_mla_tests`), which run through the same views.
//
// `GLM_CHECKPOINT_DIR`, `GLM5_TEST_PACK_DIR` and `GLM5_TEST_GPU` as in `stage_tests`; the test is
// `#[ignore]`d: it needs the checkpoint.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_plan::ModelConfig;

use super::stage_tests::{StepBuffers, capacity, load_arena, stage_of, token_ids};
use super::test_support::{Gpu, checkpoint, read_streams_f32, session};
use super::{Glm5LayerSpec, Glm5StageScratch};

const STEPS: [usize; 4] = [130, 1, 3, 128];

/// How the stage's scratch is laid out.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// The planner's: buffers of other phases and buffers never alive together share memory.
    Shared,
    /// No two buffers share memory (`GlmStageScratchBytes::layout_disjoint`).
    Disjoint,
}

/// The streams after each step, as raw bits, with the scratch overwritten by `poison` before every
/// layer (`None` leaves it alone).
fn run_steps(poison: Option<i32>, layout: Layout) -> Result<Vec<Vec<u32>>> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &super::stage_tests::whole_stage(&cfg));
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "4,41", 0)?;
    let cap = capacity(*STEPS.iter().max().unwrap_or(&1) as i32);
    let mut stage = stage_of(&sess, &arena, &cfg, &spec, 0..4, &cap, stream)?;
    let layers = stage.stage.scratch_layers();
    if layout == Layout::Disjoint {
        stage.scratch = Glm5StageScratch::for_layers_disjoint(&sess, &spec, &layers, &cap, stream)?;
    }
    assert!(layers.has_kda && layers.has_mla && layers.has_dense && layers.has_moe);
    let gpu = Gpu {
        sess: &sess,
        arena: &arena,
    };

    let ids = token_ids(STEPS.iter().sum(), cfg.vocab_size);
    let mut consumed = 0usize;
    let mut streams_per_step = Vec::new();
    for &tokens in &STEPS {
        let buffers = StepBuffers::new(&sess, &ids[consumed..consumed + tokens], consumed)?;
        let scratch: &Glm5StageScratch = &stage.scratch;
        stage.stage.forward_with(
            &sess,
            scratch,
            &stage.state,
            &buffers.batch(tokens),
            buffers.token_ids(),
            None,
            stream,
            |_| Ok(()),
            |_layer| match poison {
                Some(value) => scratch.poison_except_streams(value, stream),
                None => Ok(()),
            },
        )?;
        ops_mem::stream_sync(stream)?;
        let streams = read_streams_f32(gpu.sess, scratch.streams().ptr(), tokens, hidden)?;
        assert!(streams.iter().all(|v| v.is_finite()), "non-finite streams");
        streams_per_step.push(streams.iter().map(|v| v.to_bits()).collect());
        consumed += tokens;
    }
    Ok(streams_per_step)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn poisoned_scratch_gives_the_same_streams_as_untouched_scratch() -> Result<()> {
    let untouched = run_steps(None, Layout::Shared)?;
    // A run without streams would make the comparison below pass with nothing to compare.
    assert_eq!(untouched.len(), STEPS.len());
    assert!(
        untouched.iter().all(|step| !step.is_empty()),
        "empty streams"
    );
    for (poison, what) in [(0xFF, "NaN"), (0x7F, "huge finite")] {
        let poisoned = run_steps(Some(poison), Layout::Shared)?;
        assert_eq!(poisoned.len(), untouched.len());
        for (step, (a, b)) in untouched.iter().zip(&poisoned).enumerate() {
            let differing = a.iter().zip(b).filter(|(x, y)| x != y).count();
            eprintln!(
                "step {step} ({} tokens), scratch overwritten with {what}: {differing} of {} values differ",
                STEPS[step],
                a.len()
            );
            assert_eq!(differing, 0, "step {step}, {what}");
        }
    }
    Ok(())
}

/// The step lifetimes of `onecat-plan/src/glm_scratch_steps.rs`: buffers of one phase share memory
/// when their kernels do not meet. A table that lets a buffer die too early would have a later
/// kernel overwrite what an earlier buffer still holds, in the shared layout only; the stage in a
/// layout where nothing shares memory is the reference, and the streams must equal it bit for bit.
/// The poison test above cannot see this: it overwrites the scratch between layers, not between the
/// kernels of one block.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn shared_layout_gives_the_same_streams_as_disjoint_layout() -> Result<()> {
    let disjoint = run_steps(None, Layout::Disjoint)?;
    let shared = run_steps(None, Layout::Shared)?;
    assert_eq!(disjoint.len(), STEPS.len());
    assert!(
        disjoint.iter().all(|step| !step.is_empty()),
        "empty streams"
    );
    for (step, (a, b)) in disjoint.iter().zip(&shared).enumerate() {
        let differing = a.iter().zip(b).filter(|(x, y)| x != y).count();
        eprintln!(
            "step {step} ({} tokens), shared against disjoint layout: {differing} of {} values differ",
            STEPS[step],
            a.len()
        );
        assert_eq!(differing, 0, "step {step}");
    }
    Ok(())
}
