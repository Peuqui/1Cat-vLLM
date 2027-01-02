// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The finished GLM-5.3 packs of a pipeline split as the tests read them (`stage<N>/rank<R>.1cw`, any
// number of stages and any width per stage), and the checks that no stage or rank is left out.

use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_plan::GLM_EXPERT_SCALES;

use crate::nvfp4_layout::expert_scale_tag;
use crate::onecw_writer::OnecwFile;
use crate::pack_glm5::{Glm5PackOptions, pack_glm5_stage};
use crate::scale_planes::decode_scale_planes;
use crate::tiny_glm_checkpoint_tests::{EXPERTS, HIDDEN, LAYERS, MOE_INTER, TinyGlm};

/// One stage of a split: the pack of every rank and the layers they hold.
pub(crate) struct FinishedStage {
    pub(crate) ranks: Vec<OnecwFile>,
    pub(crate) layers: Range<usize>,
}

/// The number in `name` between `prefix` and `suffix`.
fn index_of(name: &str, prefix: &str, suffix: &str) -> Option<usize> {
    name.strip_prefix(prefix)?
        .strip_suffix(suffix)?
        .parse()
        .ok()
}

/// The indices of the entries `{prefix}<N>{suffix}` of `dir`, which have to run from 0 without a gap.
fn numbered(dir: &Path, prefix: &str, suffix: &str) -> Result<usize> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| dir.display().to_string())? {
        let name = entry?.file_name();
        found.extend(
            name.to_str()
                .and_then(|name| index_of(name, prefix, suffix)),
        );
    }
    found.sort_unstable();
    ensure!(
        !found.is_empty() && found.iter().copied().eq(0..found.len()),
        "{}: {prefix}<N>{suffix} are {found:?}, expected 0 to the last without a gap",
        dir.display()
    );
    Ok(found.len())
}

/// The stages of the packs in `packs`, which together hold the layers `0..num_layers` once each.
pub(crate) fn finished_stages(packs: &Path, num_layers: usize) -> Result<Vec<FinishedStage>> {
    let mut stages: Vec<FinishedStage> = Vec::new();
    for stage in 0..numbered(packs, "stage", "")? {
        let dir = packs.join(format!("stage{stage}"));
        let info: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("stage_info.json"))?)?;
        let width = numbered(&dir, "rank", ".1cw")?;
        ensure!(
            info["tp_size"].as_u64() == Some(width as u64),
            "{}: {width} rank files for tp_size {}",
            dir.display(),
            info["tp_size"]
        );
        let mut ranks = Vec::new();
        let mut layers = None;
        for rank in 0..width {
            let file = OnecwFile::open(&dir.join(format!("rank{rank}.1cw")))?;
            let held = crate::layer_range::layer_range_of(file.tensor_names().iter().copied())?;
            ensure!(
                layers.get_or_insert(held.clone()) == &held,
                "{}: the ranks hold different layers",
                dir.display()
            );
            ranks.push(file);
        }
        let layers = layers.context("a stage without ranks")?;
        let next = stages.last().map_or(0, |last| last.layers.end);
        ensure!(
            layers.start == next,
            "stage {stage} starts at layer {}, the stages before it end at {next}",
            layers.start
        );
        stages.push(FinishedStage { ranks, layers });
    }
    let held = stages.last().map_or(0, |last| last.layers.end);
    ensure!(
        held == num_layers,
        "the stages hold the layers 0..{held}, the model has {num_layers}"
    );
    Ok(stages)
}

/// The scale raster `[experts][rows][groups]` of the routed-expert matrix `name` of a stage, put
/// together from the planes of its ranks. `shape` is that of the whole matrix. The ranks cut `w13`
/// by rows (gate and up of every expert each in turn) and `w2` by groups.
pub(crate) fn assembled_expert_scales(
    stage: &FinishedStage,
    name: &str,
    (experts, rows, groups): (usize, usize, usize),
) -> Vec<u8> {
    let width = stage.ranks.len();
    let by_rows = name.contains(".w13.");
    let (rank_rows, rank_groups) = if by_rows {
        (rows / width, groups)
    } else {
        (rows, groups / width)
    };
    let slices: Vec<Vec<u8>> = stage
        .ranks
        .iter()
        .map(|file| {
            let meta = file
                .tensor(name)
                .unwrap_or_else(|| panic!("missing '{name}'"));
            let (dtype, tag_shape) =
                expert_scale_tag(GLM_EXPERT_SCALES, experts, rank_rows, rank_groups).unwrap();
            assert_eq!(
                (meta.dtype.as_str(), &meta.shape),
                (dtype, &tag_shape),
                "'{name}' is not stored as {GLM_EXPERT_SCALES:?}"
            );
            let stored = file.read_tensor_bytes(name).unwrap().unwrap();
            decode_scale_planes(&stored, experts, rank_rows, rank_groups).unwrap()
        })
        .collect();
    // The rows of one part of one expert: `w13` stacks gate and up, `w2` is one part.
    let parts = if by_rows { 2 } else { 1 };
    let part_rows = rank_rows / parts;
    let mut out = Vec::with_capacity(experts * rows * groups);
    for expert in 0..experts {
        for part in 0..parts {
            let first = (expert * rank_rows + part * part_rows) * rank_groups;
            if by_rows {
                for slice in &slices {
                    out.extend_from_slice(&slice[first..first + part_rows * rank_groups]);
                }
            } else {
                for row in 0..part_rows {
                    for slice in &slices {
                        let at = first + row * rank_groups;
                        out.extend_from_slice(&slice[at..at + rank_groups]);
                    }
                }
            }
        }
    }
    out
}

/// Removes the directory when the test ends.
struct Packs(std::path::PathBuf);

impl Drop for Packs {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Packs of the tiny checkpoint: one layer on a first stage of one card, the rest on a second stage
/// of two cards, and one layer on its own as a third stage.
fn tiny_packs(tag: &str) -> Packs {
    packs_of(TinyGlm::write(tag), tag)
}

fn packs_of(model: TinyGlm, tag: &str) -> Packs {
    let out = std::env::temp_dir().join(format!("glm5-stages-{}-{tag}", std::process::id()));
    let split = format!("1,{},1", LAYERS - 2);
    for (stage, tp) in [(0, 1), (1, 2), (2, 1)] {
        let opts = Glm5PackOptions {
            tp,
            pp_size: 3,
            pp_stage: stage,
            layer_split: Some(split.clone()),
            ..Glm5PackOptions::default()
        };
        pack_glm5_stage(model.dir(), &out.join(format!("stage{stage}")), &opts).unwrap();
    }
    Packs(out)
}

fn refusal(packs: &Packs) -> String {
    match finished_stages(&packs.0, LAYERS) {
        Ok(stages) => panic!("{} stages were accepted", stages.len()),
        Err(error) => format!("{error:#}"),
    }
}

#[test]
fn finished_stages_reads_the_width_of_every_stage() {
    let packs = tiny_packs("widths");
    let stages = finished_stages(&packs.0, LAYERS).unwrap();
    let seen: Vec<(usize, Range<usize>)> = stages
        .iter()
        .map(|stage| (stage.ranks.len(), stage.layers.clone()))
        .collect();
    assert_eq!(
        seen,
        [(1, 0..1), (2, 1..LAYERS - 1), (1, LAYERS - 1..LAYERS)]
    );
}

#[test]
fn a_missing_stage_or_rank_is_refused() {
    let packs = tiny_packs("middle");
    std::fs::remove_dir_all(packs.0.join("stage1")).unwrap();
    assert!(refusal(&packs).contains("without a gap"));

    let packs = tiny_packs("last");
    std::fs::remove_dir_all(packs.0.join("stage2")).unwrap();
    assert!(refusal(&packs).contains("the model has"));

    let packs = tiny_packs("rank");
    std::fs::remove_file(packs.0.join("stage1/rank1.1cw")).unwrap();
    assert!(refusal(&packs).contains("tp_size 2"));
}

/// The assembled scales of a stage of two cards are those of the same layers on one card.
#[test]
fn the_expert_scales_of_two_ranks_assemble_to_those_of_one_card() {
    let packs = tiny_packs("scales");
    let stages = finished_stages(&packs.0, LAYERS).unwrap();
    let model = TinyGlm::write("scales-one");
    let one = packs.0.join("one-card");
    let opts = Glm5PackOptions {
        pp_size: 3,
        pp_stage: 1,
        layer_split: Some(format!("1,{},1", LAYERS - 2)),
        ..Glm5PackOptions::default()
    };
    pack_glm5_stage(model.dir(), &one, &opts).unwrap();
    let whole = FinishedStage {
        ranks: vec![OnecwFile::open(&one.join("rank0.1cw")).unwrap()],
        layers: 1..LAYERS - 1,
    };
    let layer = LAYERS - 2;
    for (matrix, shape) in [
        ("w13", (EXPERTS, 2 * MOE_INTER, HIDDEN / 16)),
        ("w2", (EXPERTS, HIDDEN, MOE_INTER / 16)),
    ] {
        let name = format!("layers.{layer}.mlp.experts.{matrix}.weight_scale");
        assert_eq!(
            assembled_expert_scales(&stages[1], &name, shape),
            assembled_expert_scales(&whole, &name, shape),
            "{name}"
        );
    }
}
