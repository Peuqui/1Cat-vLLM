// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The per-tensor cuts of a GLM-5.3 stage of 2, 4 and 8 cards, on a small checkpoint
// with every tensor type of the real one (`tiny_glm_checkpoint_tests.rs`): the slices of all ranks put
// back together are the tensor of a stage of one card, byte for byte. The reassembly below places
// every element by its own index arithmetic and shares no code with the packer's cuts.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;

use onecat_plan::{
    GLM_EXPERT_SCALES, GlmPackedTensor, GlmTpDims, ModelConfig, ONECW_TENSOR_ALIGN, TpSplit,
};

use super::*;
use crate::format::fnv1a_64;
use crate::onecw_writer::OnecwFile;
use crate::scale_planes::decode_scale_planes;
use crate::tiny_glm_checkpoint_tests::{EXPERTS, GATE_RANK, HIDDEN, LAYERS, MOE_INTER, TinyGlm};

struct Packed {
    dir: PathBuf,
    files: Vec<OnecwFile>,
}

impl Drop for Packed {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn pack(model: &TinyGlm, width: usize, checksum: bool) -> Packed {
    let dir = std::env::temp_dir().join(format!(
        "glm5-cut-{}-{}-{width}-{checksum}",
        std::process::id(),
        model
            .dir()
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model")
    ));
    let opts = Glm5PackOptions {
        tp: width,
        pp_size: 1,
        pp_stage: 0,
        checksum,
        ..Glm5PackOptions::default()
    };
    pack_glm5_stage(model.dir(), &dir, &opts).unwrap();
    let files = (0..width)
        .map(|rank| OnecwFile::open(&dir.join(format!("rank{rank}.1cw"))).unwrap())
        .collect();
    Packed { dir, files }
}

/// Every tensor the planner lists for the model at `width`, with its split.
fn planned(model: &TinyGlm, width: usize) -> HashMap<String, GlmPackedTensor> {
    let cfg = ModelConfig::from_model_dir(model.dir()).unwrap();
    let dims = GlmTpDims::new(&cfg, width).unwrap();
    let mut tensors = vec![onecat_plan::glm_embedding_tensor(&cfg)];
    tensors.extend(onecat_plan::glm_head_tensors(&cfg, &dims).unwrap());
    for layer in 0..LAYERS {
        tensors.extend(onecat_plan::glm_layer_tensors(&cfg, &dims, layer).unwrap());
    }
    tensors.into_iter().map(|t| (t.name.clone(), t)).collect()
}

/// `[rows, cols]` of a tensor of `shape`: all dimensions but the last fold into the rows.
pub(super) fn rows_cols(shape: &[i64]) -> (usize, usize) {
    match shape.split_last() {
        Some((&cols, leading)) if !leading.is_empty() => {
            (leading.iter().product::<i64>() as usize, cols as usize)
        }
        _ => (shape.iter().product::<i64>() as usize, 1),
    }
}

/// How many stacked parts a tensor of the pack consists of (each cut on its own).
pub(super) fn parts_of(name: &str) -> usize {
    if name.contains("in_proj_qkv") || name.contains("qkv_conv1d") {
        3
    } else if name.contains("gate_up_proj") {
        2
    } else if name.contains(".experts.w13.") {
        // Gate then up of every expert.
        2 * EXPERTS
    } else {
        1
    }
}

/// The tensor of one card rebuilt from the slices of `width` ranks: element `(row, col)` of every
/// slice goes where the split says it came from. Fails if an element is placed twice with
/// different bytes or left empty.
pub(super) fn assemble(
    slices: &[Vec<u8>],
    (rows, cols): (usize, usize),
    element: usize,
    split: TpSplit,
    parts: usize,
) -> Vec<u8> {
    let width = slices.len();
    let mut full: Vec<Option<u8>> = vec![None; rows * cols * element];
    for (rank, slice) in slices.iter().enumerate() {
        let (local_rows, local_cols) = match split {
            TpSplit::Replicated => (rows, cols),
            TpSplit::Rows => (rows / width, cols),
            TpSplit::Cols => (rows, cols / width),
            TpSplit::RowsThenReplicated { replicated_rows } => {
                ((rows - replicated_rows) / width + replicated_rows, cols)
            }
        };
        assert_eq!(
            slice.len(),
            local_rows * local_cols * element,
            "rank {rank}"
        );
        for local_row in 0..local_rows {
            for local_col in 0..local_cols {
                let (row, col) = match split {
                    TpSplit::Replicated => (local_row, local_col),
                    TpSplit::Rows => {
                        let part_rows = rows / parts;
                        let local_part_rows = part_rows / width;
                        let (part, within) =
                            (local_row / local_part_rows, local_row % local_part_rows);
                        (
                            part * part_rows + rank * local_part_rows + within,
                            local_col,
                        )
                    }
                    TpSplit::Cols => (local_row, rank * local_cols + local_col),
                    TpSplit::RowsThenReplicated { replicated_rows } => {
                        let divided = rows - replicated_rows;
                        let local_divided = divided / width;
                        if local_row < local_divided {
                            (rank * local_divided + local_row, local_col)
                        } else {
                            (divided + local_row - local_divided, local_col)
                        }
                    }
                };
                for byte in 0..element {
                    let value = slice[(local_row * local_cols + local_col) * element + byte];
                    let place = &mut full[(row * cols + col) * element + byte];
                    assert!(
                        place.is_none_or(|placed| placed == value),
                        "rank {rank} places a different byte at ({row}, {col})"
                    );
                    *place = Some(value);
                }
            }
        }
    }
    full.into_iter()
        .map(|b| b.expect("every element is held by a rank"))
        .collect()
}

fn read(file: &OnecwFile, name: &str) -> Vec<u8> {
    file.read_tensor_bytes(name)
        .unwrap()
        .unwrap_or_else(|| panic!("'{name}' has no bytes"))
}

fn is_expert_scale_planes(name: &str) -> bool {
    name.contains(".experts.") && name.ends_with(".weight_scale")
}

/// `(rows, groups)` of the scale raster of expert matrix `name` for a hidden size and an
/// intermediate width `inter` (a rank's, when it is the divided one).
pub(super) fn expert_raster(name: &str, hidden: usize, inter: usize) -> (usize, usize) {
    if name.contains(".w13.") {
        (2 * inter, hidden / 16)
    } else {
        (hidden, inter / 16)
    }
}

#[test]
fn the_slices_of_a_wider_stage_assemble_to_the_tensors_of_one_card() {
    let model = TinyGlm::write("assemble");
    let whole = pack(&model, 1, false);
    for width in [2, 4, 8] {
        assert_assembles(&model, &whole, width);
    }
}

fn assert_assembles(model: &TinyGlm, whole: &Packed, width: usize) {
    let cut = pack(model, width, false);
    let splits = planned(model, width);
    let mut names: Vec<&str> = whole.files[0].tensor_names();
    names.sort_unstable();
    for file in &cut.files {
        let mut cut_names = file.tensor_names();
        cut_names.sort_unstable();
        assert_eq!(
            cut_names, names,
            "every rank holds every tensor of the card"
        );
    }
    let mut kinds = BTreeSet::new();
    for name in &names {
        let split = splits
            .get(*name)
            .unwrap_or_else(|| panic!("the plan does not name '{name}'"))
            .split;
        let full = read(&whole.files[0], name);
        let slices: Vec<Vec<u8>> = cut.files.iter().map(|f| read(f, name)).collect();
        let shape = whole.files[0].tensor(name).unwrap().shape.clone();
        let (rows, cols) = rows_cols(&shape);
        let tag = match split {
            TpSplit::Replicated => "replicated",
            TpSplit::Rows => "rows",
            TpSplit::Cols => "cols",
            TpSplit::RowsThenReplicated { .. } => "rows-then-replicated",
        };
        if is_expert_scale_planes(name) {
            // Compare what the planes decode to: the scale rasters of one card and of the ranks.
            let inter = MOE_INTER / width;
            let (rows_one, groups_one) = expert_raster(name, HIDDEN, MOE_INTER);
            let (rows_local, groups_local) = expert_raster(name, HIDDEN, inter);
            let reference = decode_scale_planes(&full, EXPERTS, rows_one, groups_one).unwrap();
            let decoded: Vec<Vec<u8>> = slices
                .iter()
                .map(|planes| {
                    decode_scale_planes(planes, EXPERTS, rows_local, groups_local).unwrap()
                })
                .collect();
            let parts = if name.contains(".w13.") {
                2 * EXPERTS
            } else {
                1
            };
            let raster = (EXPERTS * rows_one, groups_one);
            assert_eq!(
                assemble(&decoded, raster, 1, split, parts),
                reference,
                "{name} at TP{width}: decoded scales differ from the reference decode"
            );
            kinds.insert(format!("{tag}: scale planes"));
            continue;
        }
        let element = full.len() / (rows * cols);
        assert_eq!(
            assemble(&slices, (rows, cols), element, split, parts_of(name)),
            full,
            "{name} ({tag}) at TP{width}"
        );
        kinds.insert(tag.to_string());
    }
    for tag in ["replicated", "rows", "cols", "rows-then-replicated"] {
        assert!(
            kinds.contains(tag),
            "no tensor of kind {tag} was checked: {kinds:?}"
        );
    }
    assert!(kinds.contains("rows: scale planes") && kinds.contains("cols: scale planes"));
}

#[test]
fn every_tensor_type_of_the_model_is_cut_by_the_split_of_the_plan() {
    let model = TinyGlm::write("types");
    let cut = pack(&model, 2, false);
    let splits = planned(&model, 2);
    // One tensor of each type that has its own way of being cut, by its tail of the name.
    let expected: [(&str, TpSplit); 20] = [
        ("self_attn.in_proj_qkv.weight", TpSplit::Rows),
        ("self_attn.in_proj_qkv.weight_scale_inv", TpSplit::Rows),
        ("self_attn.o_proj.weight_scale_inv", TpSplit::Cols),
        (
            "self_attn.in_proj_bfg_a.weight",
            TpSplit::RowsThenReplicated {
                replicated_rows: 2 * GATE_RANK,
            },
        ),
        ("self_attn.qkv_conv1d.weight", TpSplit::Rows),
        ("self_attn.A_log", TpSplit::Rows),
        ("self_attn.dt_bias", TpSplit::Rows),
        ("self_attn.q_b_proj.weight", TpSplit::Rows),
        ("self_attn.q_a_proj.weight", TpSplit::Replicated),
        ("self_attn.kv_b_proj_uk.weight", TpSplit::Rows),
        ("self_attn.kv_b_proj_uv.weight", TpSplit::Rows),
        ("mlp.gate_up_proj.weight", TpSplit::Rows),
        (
            "mlp.shared_experts.down_proj.weight_scale_inv",
            TpSplit::Cols,
        ),
        ("mlp.experts.w13.weight_packed", TpSplit::Rows),
        ("mlp.experts.w2.weight_scale", TpSplit::Cols),
        ("mlp.experts.w13.weight_scale_2", TpSplit::Replicated),
        ("mlp.gate.weight", TpSplit::Replicated),
        // The head divides by vocabulary rows, the final norm stays whole.
        ("lm_head.weight", TpSplit::Rows),
        ("lm_head.weight_scale_inv", TpSplit::Rows),
        ("norm.weight", TpSplit::Replicated),
    ];
    let names = cut.files[0].tensor_names();
    for (tail, split) in expected {
        let hits: Vec<&&str> = names.iter().filter(|n| n.ends_with(tail)).collect();
        assert!(!hits.is_empty(), "no tensor ends with '{tail}'");
        for name in hits {
            assert_eq!(splits[*name].split, split, "{name}");
        }
    }
}

#[test]
fn every_slice_lies_on_whole_scale_blocks_and_every_tensor_on_the_arena_alignment() {
    let model = TinyGlm::write("blocks");
    let cut = pack(&model, 2, false);
    for (rank, file) in cut.files.iter().enumerate() {
        for tensor in &file.manifest().tensors {
            assert_eq!(
                tensor.offset % ONECW_TENSOR_ALIGN,
                0,
                "rank {rank} {}",
                tensor.name
            );
            let Some(prefix) = tensor.name.strip_suffix(".weight") else {
                continue;
            };
            let Some(scale) = file.tensor(&format!("{prefix}.weight_scale_inv")) else {
                continue;
            };
            let (n, k) = (tensor.shape[0], tensor.shape[1]);
            let (scale_n, scale_k) = (scale.shape[0], scale.shape[1]);
            match tensor.layout.as_str() {
                // MXFP8: one scale byte per 32 columns of every row.
                "fp8_mx32" => assert_eq!((n, k), (scale_n, scale_k * 32), "{}", tensor.name),
                // Block-128: one FP32 per 128 x 128 block.
                "fp8_block32" => {
                    assert_eq!((n, k), (scale_n * 128, scale_k * 128), "{}", tensor.name)
                }
                other => panic!("{}: layout {other}", tensor.name),
            }
        }
        // The experts' scale groups: a rank's columns are whole groups of 16, its groups whole
        // fours (the six-bit planes need that).
        let w13 = file
            .tensor("layers.1.mlp.experts.w13.weight_packed")
            .unwrap();
        let w2 = file
            .tensor("layers.1.mlp.experts.w2.weight_packed")
            .unwrap();
        assert_eq!(
            w13.shape,
            [EXPERTS as i64, MOE_INTER as i64, HIDDEN as i64 / 2]
        );
        let local_columns = (w2.shape[2] * 2) as usize;
        assert_eq!(local_columns, MOE_INTER / 2);
        assert_eq!(local_columns % 16, 0);
        assert_eq!((local_columns / 16) % 4, 0);
        let planes = file.tensor("layers.1.mlp.experts.w2.weight_scale").unwrap();
        assert_eq!(
            planes.nbytes as usize,
            EXPERTS
                * GLM_EXPERT_SCALES
                    .bytes_per_expert(HIDDEN, local_columns / 16)
                    .unwrap()
        );
    }
}

/// A pack made with the packer's defaults, as the auto-pack and `onecat pack` make it, records
/// the hash of every tensor, the routed experts included.
#[test]
fn the_default_pack_records_the_hash_of_every_tensor() {
    let model = TinyGlm::write("default-hash");
    let dir = model.dir().join("pack");
    let opts = Glm5PackOptions {
        pp_size: 1,
        ..Glm5PackOptions::default()
    };
    pack_glm5_stage(model.dir(), &dir, &opts).unwrap();
    let file = OnecwFile::open(&dir.join("rank0.1cw")).unwrap();
    let tensors = &file.manifest().tensors;
    assert!(tensors.iter().any(|t| t.name.contains(".experts.")));
    for tensor in tensors {
        let bytes = read(&file, &tensor.name);
        assert_eq!(tensor.fnv64, fnv1a_64(&bytes), "{}", tensor.name);
    }
}

#[test]
fn every_rank_checksums_its_own_slices() {
    let model = TinyGlm::write("checksum");
    let cut = pack(&model, 2, true);
    let splits = planned(&model, 2);
    let mut sliced = 0;
    for (rank, file) in cut.files.iter().enumerate() {
        for tensor in &file.manifest().tensors {
            let bytes = read(file, &tensor.name);
            assert_eq!(
                tensor.fnv64,
                fnv1a_64(&bytes),
                "rank {rank} {}",
                tensor.name
            );
            let other = &cut.files[1 - rank];
            let differs = other.tensor(&tensor.name).unwrap().fnv64 != tensor.fnv64;
            let split = splits[&tensor.name].split;
            // A slice of different bytes has its own checksum on every rank.
            if matches!(split, TpSplit::Rows | TpSplit::Cols) {
                assert!(
                    differs,
                    "rank {rank} {}: both ranks hold the same bytes",
                    tensor.name
                );
                sliced += 1;
            } else if split == TpSplit::Replicated {
                assert!(!differs, "rank {rank} {}", tensor.name);
            }
        }
    }
    assert!(sliced > 0);
}

/// The packer's one check of the width: a width no all-reduce exists for is refused as such, and a
/// width the model does not divide into with the dimension that stops it. Neither makes a file.
#[test]
fn a_width_that_cannot_be_packed_is_refused_naming_why_and_creates_nothing() {
    let model = TinyGlm::write("width8");
    let out = std::env::temp_dir().join(format!("glm5-cut-{}-width8", std::process::id()));
    // A vocabulary that two and four cards divide, and eight do not.
    model.set_config("vocab_size", 252);
    for (tp, why) in [(3, "width 3"), (8, "vocabulary 252")] {
        let opts = Glm5PackOptions {
            tp,
            pp_size: 1,
            pp_stage: 0,
            ..Glm5PackOptions::default()
        };
        let err = pack_glm5_stage(model.dir(), &out, &opts)
            .unwrap_err()
            .to_string();
        assert!(err.contains(why), "width {tp}: {err}");
        assert!(!out.exists(), "width {tp}");
    }
}

/// The one-card stage of the tiny checkpoint, packed without tensor hashes, as a checksum of the
/// whole file. A change means the pack format changed: the cache tag (`GLM5_PACK_CACHE_TAG`) must
/// then change too.
const ONE_CARD_PACK_FNV64: u64 = 11_944_028_587_646_611_189;

#[test]
fn the_one_card_pack_of_the_tiny_checkpoint_keeps_its_bytes() {
    let model = TinyGlm::write("one-card");
    let packed = pack(&model, 1, false);
    let bytes = fs::read(packed.dir.join("rank0.1cw")).unwrap();
    assert_eq!(
        fnv1a_64(&bytes),
        ONE_CARD_PACK_FNV64,
        "{} bytes",
        bytes.len()
    );
}

/// Every stage's pack records the split of the whole pipeline, the one its own layers follow.
#[test]
fn a_stage_pack_records_the_layer_split_of_its_pipeline() {
    let model = TinyGlm::write("split-record");
    for (split, counts) in [(Some("1,3"), [1, 3]), (None, [2, 2])] {
        for pp_stage in 0..2 {
            let out = model.dir().join(format!("pack-{}-{pp_stage}", counts[0]));
            let opts = Glm5PackOptions {
                pp_size: 2,
                pp_stage,
                layer_split: split.map(str::to_string),
                ..Glm5PackOptions::default()
            };
            pack_glm5_stage(model.dir(), &out, &opts).unwrap();
            let info: serde_json::Value =
                serde_json::from_slice(&std::fs::read(out.join(STAGE_INFO_FILE)).unwrap()).unwrap();
            assert_eq!(info[PP_PARTITION_KEY], serde_json::json!(counts));
            let file = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
            let names = file.tensor_names();
            let held = crate::layer_range::layer_range_of(names.iter().copied()).unwrap();
            assert_eq!(held.len(), counts[pp_stage], "stage {pp_stage}");
        }
    }
}
