// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the GLM-5.3-Flash vision tower packer on a small synthetic checkpoint that has the real
// tower's tensor set and formats (MXFP8 attention, W4A16-NVFP4 MLP and merger, BF16 rest).

use serde_json::{Value, json};

use super::*;
use crate::gguf_dequant::f16_to_f32;
use crate::onecw_writer::OnecwFile;
use crate::pack_dsv41_layers::finalize_and_verify;
use crate::pack_glm5_layers::tests::Checkpoint;

const DEPTH: usize = 2;
const HIDDEN: usize = 64;
const INTER: usize = 128;
const HEADS: usize = 2;
const OUT_HIDDEN: usize = 128;
const PROJ_INTER: usize = 256;
const IN_CHANNELS: usize = 3;
const TIME_PATCH: usize = 2;
const PATCH: usize = 2;
const MERGE: usize = 2;
const SCALE_2: f32 = 0.5;

type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);

/// Tensor bytes that differ from place to place, so a mix-up changes the content.
fn pattern(count: usize, seed: usize) -> Vec<u8> {
    (0..count).map(|i| ((i * 7 + seed) % 251) as u8).collect()
}

/// BF16 tensor whose element `i` is the integer `(i + seed) % 17 - 8` (exact in BF16 and FP16).
fn bf16_tensor(name: &str, shape: &[usize], seed: usize) -> Tensor {
    let count: usize = shape.iter().product();
    let bytes = (0..count)
        .flat_map(|i| (((i + seed) % 17) as f32 - 8.0).to_bits().to_le_bytes()[2..].to_vec())
        .collect();
    (name.to_string(), "BF16", shape.to_vec(), bytes)
}

struct Fixture {
    tensors: Vec<Tensor>,
    config: Value,
}

fn module(rel: &str) -> String {
    format!("{VISION_SOURCE_PREFIX}.{rel}")
}

fn push_linear(tensors: &mut Vec<Tensor>, rel: &str, out: usize, inn: usize, format: Format) {
    let name = module(rel);
    let seed = out + inn;
    match format {
        Format::Mxfp8 => {
            tensors.push((
                format!("{name}.weight"),
                "F8_E4M3",
                vec![out, inn],
                pattern(out * inn, seed),
            ));
            tensors.push((
                format!("{name}.weight_scale"),
                "U8",
                vec![out, inn / 32],
                pattern(out * inn / 32, seed + 1),
            ));
        }
        Format::Nvfp4 => {
            tensors.push((
                format!("{name}.weight"),
                "U8",
                vec![out, inn / 2],
                pattern(out * inn / 2, seed),
            ));
            tensors.push((
                format!("{name}.weight_scale"),
                "F8_E4M3",
                vec![out, inn / 16],
                pattern(out * inn / 16, seed + 1),
            ));
            tensors.push((
                format!("{name}.weight_scale_2"),
                "F32",
                vec![],
                SCALE_2.to_le_bytes().to_vec(),
            ));
        }
    }
}

#[derive(Clone, Copy)]
enum Format {
    Mxfp8,
    Nvfp4,
}

fn tower_fixture() -> Fixture {
    let mut tensors = vec![
        bf16_tensor(
            &module("patch_embed.proj.weight"),
            &[HIDDEN, IN_CHANNELS, TIME_PATCH, PATCH, PATCH],
            1,
        ),
        bf16_tensor(&module("patch_embed.proj.bias"), &[HIDDEN], 2),
    ];
    let mut declared = serde_json::Map::new();
    let mut declare = |rel: &str, format: Format| {
        let spec = match format {
            Format::Mxfp8 => json!({"quant_algo": "MXFP8", "group_size": 32}),
            Format::Nvfp4 => json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}),
        };
        declared.insert(module(rel), spec);
    };
    let head_dim = HIDDEN / HEADS;
    for i in 0..DEPTH {
        let b = format!("blocks.{i}");
        let norm = |rel: &str, n: usize, seed: usize| bf16_tensor(&module(rel), &[n], seed);
        tensors.push(norm(&format!("{b}.norm1.weight"), HIDDEN, 3));
        tensors.push(norm(&format!("{b}.norm2.weight"), HIDDEN, 4));
        tensors.push(norm(&format!("{b}.attn.q_norm.weight"), head_dim, 5));
        tensors.push(norm(&format!("{b}.attn.k_norm.weight"), head_dim, 6));
        let linears = [
            ("attn.qkv", 3 * HIDDEN, HIDDEN, Format::Mxfp8),
            ("attn.proj", HIDDEN, HIDDEN, Format::Mxfp8),
            ("mlp.gate_proj", INTER, HIDDEN, Format::Nvfp4),
            ("mlp.up_proj", INTER, HIDDEN, Format::Nvfp4),
            ("mlp.down_proj", HIDDEN, INTER, Format::Nvfp4),
        ];
        for (rel, out, inn, format) in linears {
            let rel = format!("{b}.{rel}");
            push_linear(&mut tensors, &rel, out, inn, format);
            declare(&rel, format);
            tensors.push(bf16_tensor(&module(&format!("{rel}.bias")), &[out], out));
        }
    }
    tensors.push(bf16_tensor(&module("post_layernorm.weight"), &[HIDDEN], 7));
    tensors.push(bf16_tensor(
        &module("downsample.weight"),
        &[OUT_HIDDEN, HIDDEN, MERGE, MERGE],
        8,
    ));
    tensors.push(bf16_tensor(&module("downsample.bias"), &[OUT_HIDDEN], 9));
    tensors.push(bf16_tensor(
        &module("merger.post_projection_norm.weight"),
        &[OUT_HIDDEN],
        10,
    ));
    tensors.push(bf16_tensor(
        &module("merger.post_projection_norm.bias"),
        &[OUT_HIDDEN],
        11,
    ));
    for (rel, out, inn) in [
        ("merger.proj", OUT_HIDDEN, OUT_HIDDEN),
        ("merger.gate_proj", PROJ_INTER, OUT_HIDDEN),
        ("merger.up_proj", PROJ_INTER, OUT_HIDDEN),
        ("merger.down_proj", OUT_HIDDEN, PROJ_INTER),
    ] {
        push_linear(&mut tensors, rel, out, inn, Format::Nvfp4);
        declare(rel, Format::Nvfp4);
    }
    let config = json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "vision_config": {
            "depth": DEPTH, "hidden_size": HIDDEN, "intermediate_size": INTER,
            "num_heads": HEADS, "out_hidden_size": OUT_HIDDEN,
            "projection_intermediate_size": PROJ_INTER, "in_channels": IN_CHANNELS,
            "temporal_patch_size": TIME_PATCH, "patch_size": PATCH, "spatial_merge_size": MERGE,
        },
        "quantization_config": {"quantized_layers": declared},
    });
    Fixture { tensors, config }
}

impl Fixture {
    fn checkpoint(&self, tag: &str) -> Checkpoint {
        let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = self
            .tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        Checkpoint::new(tag, &borrowed)
    }

    fn vision(&self) -> Option<GlmVisionSpec> {
        GlmVisionSpec::parse(&self.config).unwrap()
    }

    fn tensor(&mut self, name: &str) -> &mut Tensor {
        let name = module(name);
        self.tensors
            .iter_mut()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("fixture has no '{name}'"))
    }

    /// Error text of planning stage 0 of this fixture.
    fn plan_error(&self, tag: &str) -> String {
        let dir = self.checkpoint(tag);
        let store = RawSafetensorsStore::open(&dir.0).unwrap();
        plan_vision_for_stage(&store, self.vision().as_ref(), 0)
            .err()
            .unwrap_or_else(|| panic!("{tag}: planning succeeded"))
            .to_string()
    }
}

/// What a plan reads from the checkpoint and what it writes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PlanTotals {
    pub(crate) source_tensors: usize,
    pub(crate) packed_tensors: usize,
    pub(crate) packed_bytes: usize,
    pub(crate) mxfp8_linears: usize,
    pub(crate) nvfp4_linears: usize,
}

pub(crate) fn totals(items: &[VisionItem]) -> PlanTotals {
    let mut totals = PlanTotals {
        source_tensors: 0,
        packed_tensors: 0,
        packed_bytes: 0,
        mxfp8_linears: 0,
        nvfp4_linears: 0,
    };
    for item in items {
        let (source, packed, bytes) = match item {
            VisionItem::Fp16 { shape, .. } => (
                1,
                1,
                shape.iter().map(|&d| d as usize).product::<usize>() * FP16_BYTES,
            ),
            VisionItem::Downsample {
                out,
                channels,
                merge,
                ..
            } => (1, 1, out * merge * merge * channels * FP16_BYTES),
            VisionItem::Linear {
                format: VisionFormat::Mxfp8,
                out,
                inn,
                ..
            } => {
                totals.mxfp8_linears += 1;
                (2, 2, out * inn + out * (inn / MXFP8_BLOCK_K))
            }
            VisionItem::Linear {
                format: VisionFormat::Nvfp4,
                out,
                inn,
                ..
            } => {
                totals.nvfp4_linears += 1;
                (
                    3,
                    2,
                    out * (inn / NVFP4_CODES_PER_BYTE) + out * (inn / NVFP4_GROUP),
                )
            }
        };
        totals.source_tensors += source;
        totals.packed_tensors += packed;
        totals.packed_bytes += bytes;
    }
    totals
}

#[test]
fn stage_zero_plans_every_tensor_once_and_the_other_stages_none() {
    let fixture = tower_fixture();
    let dir = fixture.checkpoint("plan");
    let store = RawSafetensorsStore::open(&dir.0).unwrap();
    let spec = fixture.vision();
    let items = plan_vision_for_stage(&store, spec.as_ref(), 0).unwrap();
    assert_eq!(totals(&items).source_tensors, fixture.tensors.len());
    let nvfp4 = items
        .iter()
        .filter(|i| {
            matches!(
                i,
                VisionItem::Linear {
                    format: VisionFormat::Nvfp4,
                    ..
                }
            )
        })
        .count();
    assert_eq!(nvfp4, 3 * DEPTH + 4);
    for stage in 1..5 {
        assert!(
            plan_vision_for_stage(&store, spec.as_ref(), stage)
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn a_missing_tensor_is_an_error() {
    let mut fixture = tower_fixture();
    fixture
        .tensors
        .retain(|t| !t.0.ends_with("blocks.1.attn.k_norm.weight"));
    let err = fixture.plan_error("missing");
    assert!(err.contains("blocks.1.attn.k_norm.weight"), "{err}");
    assert!(err.contains("missing"), "{err}");
}

#[test]
fn an_unknown_visual_tensor_is_an_error() {
    let mut fixture = tower_fixture();
    fixture.tensors.push(bf16_tensor(
        &module("blocks.0.attn.extra.weight"),
        &[HIDDEN],
        0,
    ));
    let err = fixture.plan_error("unknown");
    assert!(err.contains("unexpected vision tensor"), "{err}");
    assert!(err.contains("blocks.0.attn.extra.weight"), "{err}");
}

#[test]
fn a_block_beyond_the_configured_depth_is_an_error() {
    let mut fixture = tower_fixture();
    fixture
        .tensors
        .push(bf16_tensor(&module("blocks.2.norm1.weight"), &[HIDDEN], 0));
    let err = fixture.plan_error("depth");
    assert!(err.contains("blocks.2.norm1.weight"), "{err}");
}

#[test]
fn a_linear_that_does_not_match_its_declared_format_is_an_error() {
    // Declared MXFP8, stored BF16.
    let mut fixture = tower_fixture();
    *fixture.tensor("blocks.0.attn.qkv.weight") = bf16_tensor(
        &module("blocks.0.attn.qkv.weight"),
        &[3 * HIDDEN, HIDDEN],
        0,
    );
    let err = fixture.plan_error("mx-bf16");
    assert!(err.contains("declared MXFP8"), "{err}");
    assert!(err.contains("blocks.0.attn.qkv.weight"), "{err}");

    // MXFP8 scales of the wrong width.
    let mut fixture = tower_fixture();
    let scale = fixture.tensor("blocks.0.attn.proj.weight_scale");
    scale.2 = vec![HIDDEN, HIDDEN / 16];
    scale.3 = pattern(HIDDEN * HIDDEN / 16, 0);
    let err = fixture.plan_error("mx-scale");
    assert!(err.contains("blocks.0.attn.proj.weight_scale"), "{err}");

    // NVFP4 without its global scale.
    let mut fixture = tower_fixture();
    fixture
        .tensors
        .retain(|t| !t.0.ends_with("blocks.1.mlp.up_proj.weight_scale_2"));
    let err = fixture.plan_error("nv-no-scale2");
    assert!(err.contains("blocks.1.mlp.up_proj.weight_scale_2"), "{err}");

    // NVFP4 codes stored as FP8.
    let mut fixture = tower_fixture();
    fixture.tensor("merger.proj.weight").1 = "F8_E4M3";
    let err = fixture.plan_error("nv-fp8");
    assert!(err.contains("declared NVFP4"), "{err}");

    // A quantized linear the config does not list.
    let mut fixture = tower_fixture();
    fixture
        .config
        .pointer_mut("/quantization_config/quantized_layers")
        .and_then(Value::as_object_mut)
        .unwrap()
        .remove(&module("blocks.0.mlp.down_proj"));
    let err = fixture.plan_error("undeclared");
    assert!(err.contains("blocks.0.mlp.down_proj"), "{err}");
}

#[test]
fn an_unknown_quantization_declaration_is_an_error() {
    let mut fixture = tower_fixture();
    fixture.config["quantization_config"]["quantized_layers"][module("merger.proj")] =
        json!({"quant_algo": "FP8_PB_WO", "weight_block_size": [128, 128]});
    let err = GlmVisionSpec::parse(&fixture.config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("merger.proj"), "{err}");
}

/// A weight beyond FP16's range fails the pack with the tensor's name instead of reaching every
/// picture as Inf, in a plain tensor and in the reordered downsample weight.
#[test]
fn a_value_fp16_cannot_hold_is_an_error() {
    for (index, name) in ["post_layernorm.weight", "downsample.weight"]
        .iter()
        .enumerate()
    {
        let mut fixture = tower_fixture();
        let bytes = &mut fixture.tensor(name).3;
        // BF16 1e30.
        bytes[..2].copy_from_slice(&1e30f32.to_bits().to_le_bytes()[2..]);
        let dir = fixture.checkpoint(&format!("overflow-{index}"));
        let store = RawSafetensorsStore::open(&dir.0).unwrap();
        let spec = fixture.vision();
        let error = plan_vision_for_stage(&store, spec.as_ref(), 0)
            .unwrap()
            .iter()
            .map(|item| prepare_vision_item(&store, item).map(drop))
            .collect::<Result<Vec<_>>>()
            .unwrap_err()
            .to_string();
        assert!(error.contains(name), "{error}");
    }
}

#[test]
fn visual_tensors_without_a_vision_config_are_an_error() {
    let mut fixture = tower_fixture();
    fixture
        .config
        .as_object_mut()
        .unwrap()
        .remove("vision_config");
    let err = fixture.plan_error("no-config");
    assert!(err.contains("no vision_config"), "{err}");
}

#[test]
fn a_text_only_checkpoint_has_no_vision_items() {
    let mut fixture = tower_fixture();
    fixture.tensors.clear();
    fixture
        .config
        .as_object_mut()
        .unwrap()
        .remove("vision_config");
    fixture.tensors.push(bf16_tensor(
        "model.language_model.norm.weight",
        &[HIDDEN],
        0,
    ));
    let dir = fixture.checkpoint("text-only");
    let store = RawSafetensorsStore::open(&dir.0).unwrap();
    assert!(
        plan_vision_for_stage(&store, fixture.vision().as_ref(), 0)
            .unwrap()
            .is_empty()
    );
}

/// Packs the fixture's tower for `stage` into a `.1cw` file; returns the file and the number of
/// tensors written.
fn emit(fixture: &Fixture, stage: usize, tag: &str) -> (OnecwFile, usize, std::path::PathBuf) {
    let dir = fixture.checkpoint(tag);
    let store = RawSafetensorsStore::open(&dir.0).unwrap();
    let out =
        std::env::temp_dir().join(format!("glm5-vision-test-{}-{tag}.1cw", std::process::id()));
    let mut writers = vec![
        StreamingOnecwWriter::create(&out, 0, 1, 1, 5, stage as u32, None, None, "glm5", false)
            .unwrap(),
    ];
    let written = emit_vision_tensors(
        &mut writers,
        &store,
        fixture.vision().as_ref(),
        stage,
        false,
    )
    .unwrap();
    finalize_and_verify(writers, false).unwrap();
    (OnecwFile::open(&out).unwrap(), written, out)
}

fn source_bytes(fixture: &Fixture, name: &str) -> Vec<u8> {
    let name = module(name);
    fixture
        .tensors
        .iter()
        .find(|t| t.0 == name)
        .unwrap()
        .3
        .clone()
}

fn fp16_at(bytes: &[u8], index: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]))
}

#[test]
fn stage_zero_pack_holds_the_tower_in_its_packed_formats() {
    let fixture = tower_fixture();
    let (file, written, out) = emit(&fixture, 0, "emit");
    let nvfp4_linears = 3 * DEPTH + 4;
    assert_eq!(written, fixture.tensors.len() - nvfp4_linears);
    assert_eq!(file.tensor_names().len(), written);
    assert!(file.tensor_names().iter().all(|n| n.starts_with("visual.")));
    assert!(
        !file
            .tensor_names()
            .iter()
            .any(|n| n.contains("weight_scale_2"))
    );
    let read = |name: &str| file.read_tensor_bytes(name).unwrap().unwrap();

    // MXFP8: weight and E8M0 scale bytes verbatim.
    let weight = file.tensor("visual.blocks.0.attn.qkv.weight").unwrap();
    assert_eq!(
        (weight.dtype.as_str(), weight.layout.as_str()),
        ("fp8_e4m3", "fp8_mx32")
    );
    assert_eq!(
        read("visual.blocks.0.attn.qkv.weight"),
        source_bytes(&fixture, "blocks.0.attn.qkv.weight")
    );
    let scale = file
        .tensor("visual.blocks.0.attn.qkv.weight_scale_inv")
        .unwrap();
    assert_eq!(
        (
            scale.dtype.as_str(),
            scale.layout.as_str(),
            scale.shape.clone()
        ),
        ("uint8", "fp8_mx32", vec![3 * HIDDEN as i64, 2])
    );
    assert_eq!(
        read("visual.blocks.0.attn.qkv.weight_scale_inv"),
        source_bytes(&fixture, "blocks.0.attn.qkv.weight_scale")
    );

    // NVFP4: codes and FP8 scales verbatim, `weight_scale_2` in both headers.
    for (packed, scales, source) in [
        (
            "visual.blocks.1.mlp.up_proj.weight_packed",
            "visual.blocks.1.mlp.up_proj.weight_scale",
            "blocks.1.mlp.up_proj",
        ),
        (
            "visual.merger.down_proj.weight_packed",
            "visual.merger.down_proj.weight_scale",
            "merger.down_proj",
        ),
    ] {
        let codes = file.tensor(packed).unwrap();
        assert_eq!(
            (
                codes.dtype.as_str(),
                codes.layout.as_str(),
                codes.global_scale
            ),
            ("nvfp4_e2m1", "nvfp4_raw", SCALE_2)
        );
        assert_eq!(
            read(packed),
            source_bytes(&fixture, &format!("{source}.weight"))
        );
        let block_scales = file.tensor(scales).unwrap();
        assert_eq!(
            (
                block_scales.dtype.as_str(),
                block_scales.layout.as_str(),
                block_scales.global_scale
            ),
            ("fp8_e4m3", "nvfp4_raw", SCALE_2)
        );
        assert_eq!(
            read(scales),
            source_bytes(&fixture, &format!("{source}.weight_scale"))
        );
    }
    assert_eq!(
        file.tensor("visual.merger.down_proj.weight_packed")
            .unwrap()
            .shape,
        [OUT_HIDDEN as i64, (PROJ_INTER / 2) as i64]
    );

    // BF16 rest as FP16; the patch embedding is flat.
    let patch = file.tensor("visual.patch_embed.proj.weight").unwrap();
    assert_eq!(
        (patch.dtype.as_str(), patch.shape.clone()),
        (
            "fp16",
            vec![
                HIDDEN as i64,
                (IN_CHANNELS * TIME_PATCH * PATCH * PATCH) as i64
            ]
        )
    );
    let flat = read("visual.patch_embed.proj.weight");
    let source = source_bytes(&fixture, "patch_embed.proj.weight");
    for index in [0, 5, 100, flat.len() / 2 - 1] {
        let bf16 = f32::from_bits(
            (u16::from_le_bytes([source[index * 2], source[index * 2 + 1]]) as u32) << 16,
        );
        assert_eq!(fp16_at(&flat, index), bf16);
    }
    assert_eq!(
        file.tensor("visual.blocks.0.mlp.gate_proj.bias")
            .unwrap()
            .dtype,
        "fp16"
    );

    // Downsample: `W'[o][sub * C + c] = W[o][c][kh][kw]`.
    let gemm = read("visual.downsample.weight");
    assert_eq!(
        file.tensor("visual.downsample.weight").unwrap().shape,
        [OUT_HIDDEN as i64, (MERGE * MERGE * HIDDEN) as i64]
    );
    let source = source_bytes(&fixture, "downsample.weight");
    for (o, c, kh, kw) in [(0, 0, 0, 0), (3, 7, 1, 0), (127, 63, 1, 1), (50, 1, 0, 1)] {
        let from = ((o * HIDDEN + c) * MERGE + kh) * MERGE + kw;
        let to = o * MERGE * MERGE * HIDDEN + (kh * MERGE + kw) * HIDDEN + c;
        let bf16 = f32::from_bits(
            (u16::from_le_bytes([source[from * 2], source[from * 2 + 1]]) as u32) << 16,
        );
        assert_eq!(fp16_at(&gemm, to), bf16, "o={o} c={c} kh={kh} kw={kw}");
    }
    let _ = std::fs::remove_file(out);
}

/// The packer writes the tower and the planner counts it for a load that takes it: a load with
/// vision holds every tensor of it in an arena of the planner's count
/// (`vision_tower_of_tensors`), a load without vision leaves all of it out. What the packer
/// records of the tower in every stage's `stage_info.json` (`planned_vision_tower`, from the
/// headers alone) is that count of the tensors stage 0 really writes, block count included, and
/// it lists them under the names and sizes they are written with.
#[test]
fn a_glm_load_holds_the_packed_tower_as_the_planner_counts_it() {
    let fixture = tower_fixture();
    let (file, written, out) = emit(&fixture, 0, "loaded");
    let packed = file.manifest();
    let tower = onecat_plan::vision_tower_of_tensors(
        packed.tensors.iter().map(|t| (t.name.as_str(), t.nbytes)),
    );
    let counted = tower.arena_bytes;
    assert!(written > 0 && counted > 0);
    assert_eq!(tower.blocks, DEPTH);
    let checkpoint = fixture.checkpoint("recorded");
    let store = RawSafetensorsStore::open(&checkpoint.0).unwrap();
    assert_eq!(
        planned_vision_tower(&store, fixture.vision().as_ref()).unwrap(),
        tower
    );
    let mut listed: Vec<(String, u64)> =
        plan_vision_for_stage(&store, fixture.vision().as_ref(), 0)
            .unwrap()
            .iter()
            .flat_map(VisionItem::packed_tensors)
            .collect();
    listed.sort();
    let mut held: Vec<(String, u64)> = packed
        .tensors
        .iter()
        .map(|t| (t.name.clone(), t.nbytes))
        .collect();
    held.sort();
    assert_eq!(listed, held);

    let mut loaded = packed.clone();
    let kept = crate::loader_vision::drop_for_load(&mut loaded, packed.data_bytes, 0, true);
    assert_eq!(kept.tensors, 0);
    assert_eq!(loaded.tensors.len(), written);
    assert_eq!(loaded.arena_bytes, counted);

    let mut loaded = packed.clone();
    let dropped = crate::loader_vision::drop_for_load(&mut loaded, packed.data_bytes, 0, false);
    assert_eq!(dropped.tensors, written);
    assert!(loaded.tensors.is_empty());
    assert_eq!(loaded.arena_bytes, 0);
    assert_eq!(dropped.freed, packed.arena_bytes);
    let _ = std::fs::remove_file(out);
}

#[test]
fn later_stage_packs_hold_no_vision_tensor() {
    let fixture = tower_fixture();
    for stage in 1..5 {
        let (file, written, out) = emit(&fixture, stage, &format!("later-{stage}"));
        assert_eq!(written, 0);
        assert!(file.tensor_names().is_empty());
        let _ = std::fs::remove_file(out);
    }
}

/// Deterministic small integers (exact in FP16, so every sum is exact in FP32).
fn integers(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 17) as f32 - 8.0
        })
        .collect()
}

fn fp16_bytes(values: &[f32]) -> Vec<u8> {
    let f32_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    crate::safetensors::f32_to_fp16_vec(&f32_bytes).unwrap()
}

/// The checkpoint's Conv2d (kernel and stride `merge`) over one merge group equals the GEMM with
/// the reordered weight over the group as `spatial_merge` lays it out (`[sub][channel]`).
#[test]
fn downsample_gemm_equals_the_convolution() {
    let (out, channels, merge) = (6, 5, 2);
    let kernel = merge * merge;
    let weight = integers(out * channels * kernel, 1);
    let gemm_weight = downsample_to_gemm_order(&fp16_bytes(&weight), out, channels, merge).unwrap();
    for group in 0..4 {
        // patches[sub][channel]: the features of the patch at (kh, kw) = (sub / merge, sub % merge).
        let patches = integers(kernel * channels, 100 + group);
        let group_row: Vec<f32> = patches.clone();
        for o in 0..out {
            let mut convolution = 0.0f32;
            for c in 0..channels {
                for kh in 0..merge {
                    for kw in 0..merge {
                        convolution += weight[((o * channels + c) * merge + kh) * merge + kw]
                            * patches[(kh * merge + kw) * channels + c];
                    }
                }
            }
            let gemm: f32 = (0..kernel * channels)
                .map(|j| fp16_at(&gemm_weight, o * kernel * channels + j) * group_row[j])
                .sum();
            assert_eq!(gemm, convolution, "group {group} output {o}");
        }
    }
}

#[test]
fn downsample_reorder_rejects_a_wrong_length() {
    let err = downsample_to_gemm_order(&[0u8; 10], 2, 3, 2)
        .unwrap_err()
        .to_string();
    assert!(err.contains("10 bytes"), "{err}");
}

#[path = "pack_glm5_vision_stage_tests.rs"]
mod stage;

/// A `vision_config` of null is a text-only checkpoint, as a missing one.
#[test]
fn a_null_vision_config_is_a_text_checkpoint() {
    let spec = GlmVisionSpec::parse(&json!({"vision_config": null})).unwrap();
    assert!(spec.is_none());
}
