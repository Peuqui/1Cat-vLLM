// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The GLM-5.3-Flash drafter pack of a last stage of two cards: the slices of both ranks put back
// together are the tensors of a stage of one card, byte for byte, and every replicated tensor is
// whole in every rank. The reassembly below places every element by its own index arithmetic and
// shares no code with the packer's cuts. `real_drafter_...` runs it on the real drafter
// (`#[ignore]`d: it needs `GLM_DFLASH2_DRAFTER_DIR` and an output folder).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use onecat_plan::test_env;
use serde_json::{Value, json};

use super::*;
use crate::fp8_block128::Fp8Block128Weight;
use crate::onecw_writer::OnecwFile;
use crate::pack_dflash2::OnecwTensorSink;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::bytes_to_fp16_raw;
use crate::tiny_glm_checkpoint_tests::{HIDDEN, TinyGlm, VOCAB};

const LAYERS: usize = 2;
const INTER: usize = 512;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const TAPS: usize = 5;

/// How a tensor of the drafter is cut for a stage of two cards, told by its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    Rows,
    Cols,
    GateUp,
    Replicated,
}

fn cut_of(name: &str) -> Cut {
    const ROWS: [&str; 5] = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ];
    if name.ends_with("mlp.gate_up_proj.weight") {
        Cut::GateUp
    } else if name.ends_with("self_attn.o_proj.weight") || name.ends_with("mlp.down_proj.weight") {
        Cut::Cols
    } else if ROWS.iter().any(|suffix| name.ends_with(suffix)) {
        Cut::Rows
    } else {
        Cut::Replicated
    }
}

/// Element `index` of the tensor `tag`: distinct for neighbouring elements and tensors, and
/// exactly representable in BF16 and FP16, so a slice put in the wrong place is seen.
fn value(tag: usize, index: usize) -> f32 {
    let mixed = (index as u64 + 1)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(tag as u64 * 40_503);
    (mixed % 2001) as f32 / 1000.0 - 1.0
}

fn bf16_of(tag: usize, count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|i| ((value(tag, i).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// (name, safetensors dtype, shape, bytes)
type Stored = (String, &'static str, Vec<usize>, Vec<u8>);

fn write_safetensors(path: &Path, tensors: &[Stored]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let header = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    fs::write(path, file).unwrap();
}

/// How the small drafter differs from the one that fits `TinyGlm`.
pub(super) struct TinyDrafter {
    /// The projections as `F8_E4M3` with one scale per 128x128 block, as published.
    pub(super) fp8: bool,
    pub(super) codebook_rows: usize,
    /// A tensor left out.
    pub(super) without: Option<&'static str>,
    /// The tensors as FP16 instead of BF16.
    pub(super) fp16: bool,
}

impl Default for TinyDrafter {
    fn default() -> Self {
        Self {
            fp8: false,
            codebook_rows: VOCAB,
            without: None,
            fp16: false,
        }
    }
}

pub(super) fn write_tiny_drafter(dir: &Path) {
    write_drafter(dir, &TinyDrafter::default());
}

/// A drafter checkpoint of the real one's structure (every tensor the packer reads, a selector,
/// KV heads that divide by two) at the hidden width of `TinyGlm`.
pub(super) fn write_drafter(dir: &Path, variant: &TinyDrafter) {
    fs::create_dir_all(dir).unwrap();
    let config = json!({
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": LAYERS, "hidden_size": HIDDEN, "intermediate_size": INTER,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
        "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 8, "sliding_window": 2048,
        "is_causal": false, "rope_parameters": {"rope_theta": 10_000_000.0},
        "dflash_config": {"target_layer_ids": [0, 1, 2, 3, 3], "mask_token_id": 255}
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut tensors: Vec<Stored> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>| {
        let count: usize = shape.iter().product();
        let tag = tensors.len() + 1;
        if variant.fp8 && name.ends_with("_proj.weight") && name.contains(".layers.") {
            // Every code but the two NaNs (0x7F, 0xFF).
            let codes = (0..count).map(|i| ((i * 7 + tag) % 127) as u8).collect();
            let grid: Vec<usize> = shape.iter().map(|d| d.div_ceil(128)).collect();
            let scales = vec![0.01f32; grid.iter().product()];
            let scales = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            tensors.push((format!("{name}_scale_inv"), "F32", grid, scales));
            tensors.push((name, "F8_E4M3", shape, codes));
        } else if variant.fp16 {
            let fp16 = bytes_to_fp16_raw(RawStDtype::Bf16, &bf16_of(tag, count)).unwrap();
            tensors.push((name, "F16", shape, fp16));
        } else {
            tensors.push((name, "BF16", shape, bf16_of(tag, count)));
        }
    };
    add("model.fc.weight".into(), vec![HIDDEN, TAPS * HIDDEN]);
    add("model.hidden_norm.weight".into(), vec![HIDDEN]);
    add("model.norm.weight".into(), vec![HIDDEN]);
    add(
        "model.candidate_selector.hidden_projection.weight".into(),
        vec![16, HIDDEN],
    );
    for codebook in ["predecessor_codebook", "successor_codebook"] {
        add(
            format!("model.candidate_selector.{codebook}"),
            vec![variant.codebook_rows, 16],
        );
    }
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    for layer in 0..LAYERS {
        let at = |rel: &str| format!("model.layers.{layer}.{rel}");
        for norm in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            add(at(norm), vec![HIDDEN]);
        }
        for norm in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
            add(at(norm), vec![HEAD_DIM]);
        }
        for conv in ["attention_conv", "mlp_conv"] {
            add(at(&format!("{conv}.base_kernel")), vec![2, 2, HIDDEN]);
            add(
                at(&format!("{conv}.kernel_projection.weight")),
                vec![16, HIDDEN],
            );
        }
        add(at("self_attn.q_proj.weight"), vec![q, HIDDEN]);
        add(at("self_attn.k_proj.weight"), vec![kv, HIDDEN]);
        add(at("self_attn.v_proj.weight"), vec![kv, HIDDEN]);
        add(at("self_attn.o_proj.weight"), vec![HIDDEN, q]);
        add(at("mlp.gate_proj.weight"), vec![INTER, HIDDEN]);
        add(at("mlp.up_proj.weight"), vec![INTER, HIDDEN]);
        add(at("mlp.down_proj.weight"), vec![HIDDEN, INTER]);
    }
    tensors.retain(|tensor| Some(tensor.0.as_str()) != variant.without);
    write_safetensors(&dir.join("model.safetensors"), &tensors);
}

/// The tensors of one rank file: name -> (shape, bytes).
type Held = HashMap<String, (Vec<usize>, Vec<u8>)>;

fn load(file: &OnecwFile) -> Held {
    file.tensor_names()
        .into_iter()
        .map(|name| {
            let shape = file.tensor(name).unwrap().shape.iter().map(|&d| d as usize);
            let bytes = file.read_tensor_bytes(name).unwrap();
            (name.to_string(), (shape.collect(), bytes.unwrap()))
        })
        .collect()
}

fn load_ranks(dir: &Path, width: usize) -> Vec<Held> {
    (0..width)
        .map(|rank| load(&OnecwFile::open(&dir.join(format!("rank{rank}.1cw"))).unwrap()))
        .collect()
}

/// The tensor of the stage of one card, rebuilt from the two ranks' slices.
fn reassemble(name: &str, cut: Cut, ranks: &[Held]) -> Vec<u8> {
    let slices: Vec<&[u8]> = ranks.iter().map(|r| r[name].1.as_slice()).collect();
    let (rows, cols) = (ranks[0][name].0[0], ranks[0][name].0[1]);
    match cut {
        Cut::Rows => slices.concat(),
        Cut::Cols => {
            let row_bytes = cols * 2;
            let mut whole = Vec::new();
            for row in 0..rows {
                for slice in &slices {
                    whole.extend_from_slice(&slice[row * row_bytes..(row + 1) * row_bytes]);
                }
            }
            whole
        }
        Cut::GateUp => {
            // A rank holds its gate rows, then its up rows; one card holds all gate rows, then
            // all up rows.
            let half = rows / 2 * cols * 2;
            let gates: Vec<&[u8]> = slices.iter().map(|s| &s[..half]).collect();
            let ups: Vec<&[u8]> = slices.iter().map(|s| &s[half..]).collect();
            [gates.concat(), ups.concat()].concat()
        }
        Cut::Replicated => unreachable!("'{name}' is not cut"),
    }
}

/// Every tensor of the stage of one card is in both ranks with the cut its name says: sliced
/// ones put back together equal it, replicated ones are whole in each rank. Returns the number
/// of sliced tensors.
fn assert_slices_make_the_whole(whole: &Held, ranks: &[Held]) -> usize {
    assert_eq!(ranks.len(), 2);
    let mut names: Vec<&String> = whole.keys().collect();
    names.sort_unstable();
    for rank in ranks {
        assert_eq!(
            rank.len(),
            whole.len(),
            "a rank holds other tensors than one card"
        );
    }
    let mut sliced = 0;
    for name in names {
        let cut = cut_of(name);
        let want = &whole[name].1;
        if cut == Cut::Replicated {
            for (r, rank) in ranks.iter().enumerate() {
                assert!(rank[name] == whole[name], "rank {r} '{name}' is not whole");
            }
        } else {
            sliced += 1;
            assert!(
                &reassemble(name, cut, ranks) == want,
                "'{name}' ({cut:?}): the slices of the ranks are not the tensor of one card"
            );
            for rank in ranks {
                assert_eq!(rank[name].1.len() * 2, want.len(), "'{name}'");
            }
        }
    }
    sliced
}

pub(super) fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("glm5-drafter-cut-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn a_drafter_of_two_cards_puts_back_together_as_the_drafter_of_one() {
    let target = TinyGlm::write("drafter-cut");
    let root = scratch("tiny");
    let drafter = root.join("drafter");
    write_tiny_drafter(&drafter);
    let (one, two) = (root.join("tp1"), root.join("tp2"));
    pack_glm5_drafter(&drafter, target.dir(), &one, 1).unwrap();
    pack_glm5_drafter(&drafter, target.dir(), &two, 2).unwrap();

    let whole = load(&OnecwFile::open(&one.join("rank0.1cw")).unwrap());
    let ranks = load_ranks(&two, 2);
    // q, k, v, o, gate_up and down of every layer, and the two codebooks.
    assert_eq!(assert_slices_make_the_whole(&whole, &ranks), 6 * LAYERS + 2);
    // Both ranks are alike, and each holds less than the one card: the sliced tensors halve.
    let arena = |dir: &Path, rank: usize| {
        let file = OnecwFile::open(&dir.join(format!("rank{rank}.1cw"))).unwrap();
        file.manifest().arena_bytes
    };
    assert!(arena(&two, 0) < arena(&one, 0));
    assert_eq!(arena(&two, 0), arena(&two, 1));
    // The embedding copy is one of the replicated tensors: every rank carries it whole.
    for rank in &ranks {
        assert!(
            rank[GLM5_DRAFTER_EMBEDDING] == whole[GLM5_DRAFTER_EMBEDDING],
            "the embedding differs between the widths"
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_width_without_an_all_reduce_kernel_is_refused() {
    let target = TinyGlm::write("drafter-width");
    let root = scratch("width");
    let drafter = root.join("drafter");
    write_tiny_drafter(&drafter);
    let err = pack_glm5_drafter(&drafter, target.dir(), &root.join("out"), 3)
        .unwrap_err()
        .to_string();
    assert!(err.contains("width 3"), "{err}");
    assert!(!root.join("out").exists());
    let _ = fs::remove_dir_all(&root);
}

/// The drafter is published with block-128 FP8 projections: the pack holds them in FP16, each
/// value the code times its block's scale.
#[test]
fn an_fp8_drafter_is_packed_as_fp16_and_cut_for_two_cards() {
    let target = TinyGlm::write("drafter-fp8");
    let root = scratch("fp8");
    let drafter = root.join("drafter");
    let fp8 = TinyDrafter {
        fp8: true,
        ..TinyDrafter::default()
    };
    write_drafter(&drafter, &fp8);
    let (one, two) = (root.join("tp1"), root.join("tp2"));
    pack_glm5_drafter(&drafter, target.dir(), &one, 1).unwrap();
    pack_glm5_drafter(&drafter, target.dir(), &two, 2).unwrap();

    let whole = load(&OnecwFile::open(&one.join("rank0.1cw")).unwrap());
    let sliced = assert_slices_make_the_whole(&whole, &load_ranks(&two, 2));
    assert_eq!(sliced, 6 * LAYERS + 2);
    let store = RawSafetensorsStore::open(&drafter).unwrap();
    let name = "layers.1.self_attn.o_proj.weight";
    let source = Fp8Block128Weight::read(&store, &format!("model.{name}")).unwrap();
    assert!(whole[&format!("dflash2.{name}")].1 == source.dequant_fp16(name).unwrap());
    let _ = fs::remove_dir_all(&root);
}

/// The space asked for a drafter pack is the arena of the rank files it writes, from a source
/// with one byte per value as much as from one with two.
#[test]
fn the_planned_drafter_bytes_are_those_of_the_written_rank_files() {
    let target = TinyGlm::write("drafter-size");
    let root = scratch("size");
    for fp8 in [false, true] {
        let drafter = root.join(format!("drafter-{fp8}"));
        write_drafter(
            &drafter,
            &TinyDrafter {
                fp8,
                ..TinyDrafter::default()
            },
        );
        for width in [1, 2] {
            let out = root.join(format!("pack-{fp8}-{width}"));
            pack_glm5_drafter(&drafter, target.dir(), &out, width).unwrap();
            let mut arena = 0;
            for rank in 0..width {
                let path = out.join(format!("rank{rank}.1cw"));
                let file = OnecwFile::open(&path).unwrap();
                let held = file.manifest().arena_bytes;
                // A rank file is its header with the tensor list, then the arena.
                assert_eq!(
                    fs::metadata(&path).unwrap().len(),
                    file.header().data_offset + held
                );
                arena += held;
            }
            let planned = planned_drafter_bytes(&drafter, target.dir(), width).unwrap();
            assert_eq!(planned, arena, "fp8 {fp8}, width {width}");
        }
    }
    let _ = fs::remove_dir_all(&root);
}

/// Collects what a packer writes to one rank in memory.
struct MemoryRank {
    held: Held,
}

impl OnecwTensorSink for MemoryRank {
    fn omits_replicated_bytes(&self) -> bool {
        false
    }

    fn add_row_major(
        &mut self,
        name: &str,
        data: Option<&[u8]>,
        _dtype: &str,
        shape: Vec<i64>,
        nbytes: u64,
        _replicated: bool,
    ) -> Result<()> {
        let bytes = data.expect("bytes of every rank").to_vec();
        assert_eq!(bytes.len() as u64, nbytes, "{name}");
        let shape = shape.iter().map(|&d| d as usize).collect();
        assert!(self.held.insert(name.to_string(), (shape, bytes)).is_none());
        Ok(())
    }
}

fn pack_in_memory(drafter: &Path, width: usize) -> Vec<Held> {
    let mut ranks: Vec<MemoryRank> = (0..width)
        .map(|_| MemoryRank { held: Held::new() })
        .collect();
    // The two phases of `pack_glm5_drafter` without the embedding, which does not depend on the
    // width and has its own test.
    pack_dflash2_replicated_phase(drafter, &mut ranks, width).unwrap();
    pack_dflash2_sharded_phase(drafter, &mut ranks, width).unwrap();
    ranks.into_iter().map(|rank| rank.held).collect()
}

#[test]
#[ignore = "needs GLM_DFLASH2_DRAFTER_DIR: the real drafter (the two packs take about 5 GB of memory)"]
fn real_drafter_slices_put_back_together_as_the_drafter_of_one() {
    let drafter = test_env::require_path("GLM_DFLASH2_DRAFTER_DIR").unwrap();
    let whole = pack_in_memory(&drafter, 1).remove(0);
    let ranks = pack_in_memory(&drafter, 2);
    let sliced = assert_slices_make_the_whole(&whole, &ranks);
    // The real drafter: 5 layers of q, k, v, o, gate_up and down, and the two codebooks.
    assert_eq!(sliced, 6 * 5 + 2);
}
