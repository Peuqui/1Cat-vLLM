// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Tests of the step lifetimes of the stage scratch (`scratch_layout.rs`,
// `glm_scratch_steps.rs`) and of what they give the first GLM-5.3 stage on the Mini: no GPU needed.

use anyhow::Result;

use crate::config::{EngineConfig, HostMemory};
use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::glm_scratch::{
    GLM_PHASE_KDA, GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, IndexerOwned,
    glm_stage_scratch_bytes,
};
use crate::plan::SM70ExecutionPlan;
use crate::scratch_layout::{
    PersistentScratch, ScratchLife, ScratchPhase, ScratchSteps, scratch_aligned,
};

const MIB: usize = 1024 * 1024;

/// Block count of the first stage that reaches the model's own context of 1 048 576 tokens (block
/// 16, one block more than the context for the null block).
const FULL_CONTEXT_BLOCKS: usize = 65_537;

#[test]
fn steps_are_bits_of_the_launch_order() {
    assert!(ScratchSteps::at(3).overlaps(ScratchSteps::span(2, 5)));
    assert!(!ScratchSteps::at(6).overlaps(ScratchSteps::span(2, 5)));
    assert!(ScratchSteps::span(0, 2).overlaps(ScratchSteps::span(2, 4)));
    assert!(!ScratchSteps::span(0, 1).overlaps(ScratchSteps::span(2, 4)));
    assert!(
        ScratchSteps::at(1)
            .or(ScratchSteps::at(7))
            .overlaps(ScratchSteps::at(7))
    );
    assert!(
        !ScratchSteps::at(1)
            .or(ScratchSteps::at(7))
            .overlaps(ScratchSteps::at(4))
    );
    assert_eq!(ScratchSteps::span(0, 63), ScratchSteps::ALL);
}

/// Buffers of one phase share memory exactly when no step is common: `a` and `c` follow one another,
/// `b` is alive across both.
#[test]
fn buffers_of_one_phase_share_memory_only_in_different_steps() {
    let phase = ScratchPhase(0);
    let mut phased = PersistentScratch::new().into_phases();
    let a = phased.place_during(phase, "a", 1024, ScratchSteps::span(0, 1));
    let b = phased.place_during(phase, "b", 512, ScratchSteps::span(1, 2));
    let c = phased.place_during(phase, "c", 1024, ScratchSteps::span(2, 3));
    let d = phased.place_during(phase, "d", 256, ScratchSteps::at(5));
    let layout = phased.finish();
    // `a` and `c` never meet: same memory; `b` meets both: behind them. `d` meets nobody.
    assert_eq!(a.offset, 0);
    assert_eq!(c.offset, 0);
    assert_eq!(b.offset, 1024);
    assert_eq!(d.offset, 0);
    assert_eq!(layout.total(), 1024 + 512);
}

/// A buffer without steps is alive in all of them: the old behaviour of a phase group.
#[test]
fn a_buffer_without_steps_gets_memory_of_its_own_in_its_phase() {
    let phase = ScratchPhase(0);
    let mut phased = PersistentScratch::new().into_phases();
    let a = phased.place(phase, "a", 1000);
    let b = phased.place_during(phase, "b", 1000, ScratchSteps::at(9));
    assert_ne!(a.offset, b.offset);
}

fn stage0_layers(cfg: &crate::ModelConfig) -> GlmStageLayers {
    GlmStageLayers::from_model_config(cfg, 0, 10, true)
}

fn stage0_bytes(tokens: usize) -> GlmStageScratchBytes {
    let cfg = glm_config().unwrap();
    glm_stage_scratch_bytes(
        &GlmScratchDims::from_model_config(&cfg),
        &stage0_layers(&cfg),
        tokens,
        64 * MIB,
        IndexerOwned {
            seqs: 4,
            blocks_per_seq: 65_537,
        },
    )
}

/// The disjoint layout is the reference of the GPU tests: no two non-empty buffers share a byte,
/// and it holds the same buffers as the shared one.
#[test]
fn the_disjoint_layout_shares_nothing_and_holds_the_same_buffers() {
    let bytes = stage0_bytes(4096);
    let disjoint = bytes.layout_disjoint().layout;
    let shared = bytes.layout().layout;
    let mut all = disjoint.placements().to_vec();
    all.sort_by_key(|p| p.slot.offset);
    for pair in all.windows(2) {
        assert!(
            pair[0].slot.bytes == 0
                || pair[1].slot.bytes == 0
                || pair[0].slot.end() <= pair[1].slot.offset,
            "{} and {} overlap",
            pair[0].name,
            pair[1].name
        );
    }
    let names = |layout: &crate::ScratchLayout| {
        let mut names: Vec<_> = layout
            .placements()
            .iter()
            .map(|p| (p.name, p.slot.bytes))
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&disjoint), names(&shared));
    let sum: usize = disjoint
        .placements()
        .iter()
        .map(|p| scratch_aligned(p.slot.bytes))
        .sum();
    assert_eq!(disjoint.total(), sum);
    assert!(shared.total() < disjoint.total());
}

/// No block keeps a workspace of its own alive for the whole step: every workspace sits in its
/// phase and the stage holds no persistent one.
#[test]
fn workspaces_are_phase_buffers_not_persistent_ones() {
    let layout = stage0_bytes(4096).layout().layout;
    let workspaces: Vec<_> = layout
        .placements()
        .iter()
        .filter(|p| {
            p.name.ends_with("workspace") && p.name != "mla.attn_workspace" && p.slot.bytes > 0
        })
        .collect();
    let names: Vec<_> = workspaces.iter().map(|p| p.name).collect();
    for expected in [
        "kda.workspace",
        "mla.workspace",
        "dense.workspace",
        "moe.workspace",
    ] {
        assert!(names.contains(&expected), "{expected} in {names:?}");
    }
    assert!(!names.contains(&"head.workspace"), "stage 0 has no head");
    for workspace in workspaces {
        assert!(
            matches!(workspace.life, ScratchLife::Phase(_)),
            "{}",
            workspace.name
        );
    }
}

/// The dense MLP of layers 0..3 shares the memory of the other phases: at the full chunk it costs
/// the first stage nothing (a stage that sizes the MoE and the attention anyway).
#[test]
fn the_dense_mlp_costs_nothing_at_the_full_chunk() {
    let cfg = glm_config().unwrap();
    let with_dense = stage0_bytes(4096);
    let without_dense = glm_stage_scratch_bytes(
        &GlmScratchDims::from_model_config(&cfg),
        &GlmStageLayers {
            has_dense: false,
            ..stage0_layers(&cfg)
        },
        4096,
        64 * MIB,
        IndexerOwned {
            seqs: 4,
            blocks_per_seq: 65_537,
        },
    );
    assert!(with_dense.dense_workspace > 0 && without_dense.dense_workspace == 0);
    assert_eq!(with_dense.total(), without_dense.total());
}

/// The last stage's head has a workspace in its own phase, the others have none.
#[test]
fn only_the_last_stage_holds_a_head_workspace() {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg);
    let owned = IndexerOwned {
        seqs: 4,
        blocks_per_seq: 1025,
    };
    let bytes = |first: usize, count: usize| {
        glm_stage_scratch_bytes(
            &dims,
            &GlmStageLayers::from_model_config(&cfg, first, count, first == 0),
            1024,
            64 * MIB,
            owned,
        )
    };
    assert_eq!(bytes(0, 10).head_workspace, 0);
    assert_eq!(bytes(35, 10).head_workspace, crate::GLM_WORKSPACE_BYTES);
    assert!(GlmStageLayers::from_model_config(&cfg, 35, 10, false).is_last);
}

/// Schritt 1 of the B5b order: every buffer of the first stage at 2048 and 4096 tokens, with phase,
/// steps and size; the table is printed (`--nocapture`) and the sum is what the planner reserves.
#[test]
fn the_first_stage_scratch_breakdown_is_what_the_plan_reserves() {
    let mut totals = Vec::new();
    for tokens in [2048usize, 4096] {
        let layout = stage0_bytes(tokens).layout().layout;
        eprintln!(
            "--- first stage, {tokens} tokens: {:.2} MiB ---",
            layout.total() as f64 / MIB as f64
        );
        for p in layout.placements() {
            let life = match p.life {
                ScratchLife::Persistent => "persistent".to_string(),
                ScratchLife::Phase(phase) => {
                    format!("phase {} steps {:#x}", phase.0, p.steps_mask())
                }
            };
            eprintln!(
                "{:>9.3} MiB  @{:>9.3}  {:<22} {life}",
                p.slot.bytes as f64 / MIB as f64,
                p.slot.offset as f64 / MIB as f64,
                p.name
            );
        }
        totals.push(layout.total());
    }
    // 4096 tokens fit into a gigabyte; the old layout needed 1586 MiB (2048 tokens: 958 MiB).
    assert!(totals[1] < 1100 * MIB, "{} MiB", totals[1] / MIB);
    assert!(totals[0] < 800 * MIB, "{} MiB", totals[0] / MIB);
    let _ = GLM_PHASE_KDA;
}

fn mini_plan(prefill_chunk: usize) -> Result<SM70ExecutionPlan> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        mtp_steps: 0,
        max_context: 1_048_576,
        prefill_chunk,
        host_memory: HostMemory {
            embed_on_host: true,
            ..HostMemory::default()
        },
        ..pp_config(&cards)
    };
    SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)
}

/// `onecat plan --model GLM-5.3-Flash --pp 5 --devices 1,3,4,0,2 --prefill-chunk 4096
/// --embed-on-host --mtp-steps 0 --max-concurrency 4 --gpu-memory-util 0.97`: the first stage held
/// 34 484 blocks (550 000 tokens) before the step lifetimes; now the stage reaches the model's whole
/// context.
#[test]
fn the_first_stage_reaches_the_full_context_at_prefill_chunk_4096() -> Result<()> {
    let plan = mini_plan(4096)?;
    let stages = plan.pp_stages.as_ref().expect("pipeline plan");
    eprintln!("{}", stages.summary());
    let blocks: Vec<_> = stages.stages.iter().map(|s| s.num_kv_blocks).collect();
    eprintln!(
        "blocks per stage at 4096: {blocks:?}, plan {}",
        plan.vram.num_kv_blocks
    );
    assert!(
        stages.stages[0].num_kv_blocks.unwrap() >= FULL_CONTEXT_BLOCKS,
        "first stage: {:?}",
        stages.stages[0].num_kv_blocks
    );
    assert!(plan.vram.num_kv_blocks >= FULL_CONTEXT_BLOCKS);
    Ok(())
}

/// The smaller chunk keeps the full context too (66 368 blocks before, the planner now turns what
/// the full context does not need into prefix snapshot slots) and at least the snapshot slots the
/// planner gives by default.
#[test]
fn the_first_stage_at_prefill_chunk_2048_keeps_the_full_context() -> Result<()> {
    let plan = mini_plan(2048)?;
    let stages = plan.pp_stages.as_ref().expect("pipeline plan");
    eprintln!("prefix slots at 2048: {}", stages.prefix_slots);
    assert!(stages.stages[0].num_kv_blocks.unwrap() >= FULL_CONTEXT_BLOCKS);
    assert!(stages.prefix_slots >= crate::DEFAULT_PREFIX_SNAPSHOT_SLOTS);
    Ok(())
}
