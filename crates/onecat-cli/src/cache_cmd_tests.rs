// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests of the pack and cache commands.

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_weights::{OnecwWriter, align_up};
use serde_json::json;

use super::*;

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let p = std::env::temp_dir().join(format!(
            "onecat_cli_pack_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn write_min_gguf(path: &Path, arch: &str, pre: &str) {
    let mut toks = [8u32.to_le_bytes().as_slice(), 2u64.to_le_bytes().as_slice()].concat();
    push_str(&mut toks, "a");
    push_str(&mut toks, "<|im_end|>");
    let merges = [8u32.to_le_bytes().as_slice(), 0u64.to_le_bytes().as_slice()].concat();
    let mut arch_v = Vec::new();
    push_str(&mut arch_v, arch);
    let mut model_v = Vec::new();
    push_str(&mut model_v, "gpt2");
    let mut pre_v = Vec::new();
    push_str(&mut pre_v, pre);
    let mut tpl_v = Vec::new();
    push_str(&mut tpl_v, "{{ messages[0].content }}");
    let kvs: Vec<(&str, u32, Vec<u8>)> = vec![
        ("general.architecture", 8, arch_v),
        ("tokenizer.ggml.model", 8, model_v),
        ("tokenizer.ggml.pre", 8, pre_v),
        ("tokenizer.ggml.tokens", 9, toks),
        ("tokenizer.ggml.merges", 9, merges),
        ("tokenizer.chat_template", 8, tpl_v),
    ];
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, ty, v) in kvs {
        push_str(&mut hdr, k);
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&v);
    }
    hdr.resize(align_up(hdr.len() as u64, 32) as usize, 0);
    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
}

fn write_rank0(pack: &Path, arch: &str) {
    let mut w =
        OnecwWriter::create(pack.join("rank0.1cw"), 0, 1, 1, 1, arch, false, false).unwrap();
    let data = vec![0u8; 4 * 8 * 2];
    w.add_tensor(
        "embed_tokens.weight",
        Some(&data),
        "fp16",
        "row_major",
        vec![4, 8],
        data.len() as u64,
        true,
        1.0,
        false,
    )
    .unwrap();
    w.finish_replicated_phase().unwrap();
    w.finish().unwrap();
}

fn refresh_args(model: PathBuf, out: PathBuf) -> PackCliArgs {
    PackCliArgs {
        model,
        out,
        layout: StageLayout::uniform(1, 1).unwrap(),
        layer_split: None,
        dflash2_dir: None,
        dspark_dir: None,
        embed_from: None,
        mmproj: None,
        qpn2: false,
        int8_qpn8: false,
        dedup_replicated: true,
        shard_embed: false,
        refresh_tokenizer: true,
    }
}

/// `cache ls` shows for an entry what `cache clear` reports as freed: the rank files and the
/// drafter pack in its subfolder.
#[test]
fn the_size_of_an_entry_counts_the_packs_in_its_subfolders() {
    let entry = TempDirGuard::new("stats");
    fs::write(entry.0.join("rank0.1cw"), [0u8; 100]).unwrap();
    fs::create_dir(entry.0.join("dflash2")).unwrap();
    fs::write(entry.0.join("dflash2").join("rank0.1cw"), [0u8; 40]).unwrap();
    assert_eq!(dir_pack_stats(&entry.0).unwrap(), (140, 1));
}

#[test]
fn cli_refresh_tokenizer_rejects_foreign_targets_and_updates_valid_gguf_pack() {
    let tmp = TempDirGuard::new("refresh");
    let gguf = tmp.0.join("qwen2.gguf");
    write_min_gguf(&gguf, "qwen2", "qwen2");

    // 1. Non-GGUF source (safetensors dir) -> rejected.
    let st_src = tmp.0.join("st_src");
    fs::create_dir_all(&st_src).unwrap();
    fs::write(st_src.join("model.safetensors"), b"dummy").unwrap();
    let empty_out = tmp.0.join("empty_out");
    fs::create_dir_all(&empty_out).unwrap();
    assert!(run_pack(refresh_args(st_src, empty_out.clone())).is_err());
    assert_eq!(fs::read_dir(&empty_out).unwrap().count(), 0);

    // 2. Valid GGUF source + empty target dir -> rejected, stays empty.
    assert!(run_pack(refresh_args(gguf.clone(), empty_out.clone())).is_err());
    assert_eq!(fs::read_dir(&empty_out).unwrap().count(), 0);

    // 3. Valid GGUF source + Safetensors .1cw target -> rejected, files untouched.
    let st_pack = tmp.0.join("st_pack");
    fs::create_dir_all(&st_pack).unwrap();
    write_rank0(&st_pack, "Qwen2_5_VLForConditionalGeneration");
    let orig_tok = br#"{"keep":"vlm"}"#;
    fs::write(st_pack.join("tokenizer.json"), orig_tok).unwrap();
    fs::write(
        st_pack.join("config.json"),
        serde_json::to_vec(&json!({"model_type": "qwen2_5_vl", "vocab_size": 4})).unwrap(),
    )
    .unwrap();
    fs::write(
        st_pack.join("pack_meta.json"),
        serde_json::to_vec(&json!({"source_format": "safetensors", "tp_size": 1})).unwrap(),
    )
    .unwrap();
    assert!(run_pack(refresh_args(gguf.clone(), st_pack.clone())).is_err());
    assert_eq!(fs::read(st_pack.join("tokenizer.json")).unwrap(), orig_tok);
    assert!(!st_pack.join("tokenizer_config.json").exists());

    // 4. Valid GGUF source + matching legacy GGUF pack -> refreshes cleanly, preserves weights.
    let gguf_pack = tmp.0.join("gguf_pack");
    fs::create_dir_all(&gguf_pack).unwrap();
    write_rank0(&gguf_pack, "Qwen2ForCausalLM");
    let rank0_before = fs::read(gguf_pack.join("rank0.1cw")).unwrap();
    fs::write(
        gguf_pack.join("config.json"),
        serde_json::to_vec(&json!({
            "gguf_architecture": "qwen2",
            "model_type": "qwen2",
            "vocab_size": 4,
            "hidden_size": 8
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        gguf_pack.join("pack_meta.json"),
        serde_json::to_vec(&json!({
            "source_model": gguf.display().to_string(),
            "source_format": "gguf",
            "model_arch": "Qwen2ForCausalLM",
            "tp_size": 1,
            "pp_size": 1
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(gguf_pack.join("tokenizer.json"), br#"{"legacy":true}"#).unwrap();

    // Incompatible weight-pack option with --refresh-tokenizer must be rejected.
    let mut bad_opts = refresh_args(gguf.clone(), gguf_pack.clone());
    bad_opts.qpn2 = true;
    assert!(run_pack(bad_opts).is_err());
    let tok_after = fs::read(gguf_pack.join("tokenizer.json")).unwrap();
    assert_eq!(tok_after, br#"{"legacy":true}"#);

    run_pack(refresh_args(gguf, gguf_pack.clone())).unwrap();
    assert_eq!(fs::read(gguf_pack.join("rank0.1cw")).unwrap(), rank0_before);
    let refreshed_meta: Value =
        serde_json::from_slice(&fs::read(gguf_pack.join("pack_meta.json")).unwrap()).unwrap();
    assert_eq!(refreshed_meta["gguf_tokenizer_pre"], "qwen2");
    assert_eq!(refreshed_meta["gguf_tokenizer_schema"], 2);
}

fn write_minimal_onecw(path: &Path, tensor_names: &[&str]) {
    let tensors: Vec<_> = tensor_names.iter().map(|n| json!({ "name": n })).collect();
    let manifest = serde_json::to_vec(&json!({ "tensors": tensors })).unwrap();
    let manifest_offset: u64 = 80;
    let manifest_bytes: u64 = manifest.len() as u64;
    let data_offset: u64 = (manifest_offset + manifest_bytes).div_ceil(4096) * 4096;
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[24..32].copy_from_slice(&manifest_bytes.to_le_bytes());
    hdr[32..40].copy_from_slice(&data_offset.to_le_bytes());
    let mut out = Vec::with_capacity(80 + manifest.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&manifest);
    fs::write(path, out).unwrap();
}

#[test]
fn resolve_mtp_steps_handles_legacy_partial_coexisting_and_explicit_k() {
    let dir = TempDirGuard::new("resolve_mtp_steps");

    // 1. Legacy DFlash2 pack (no pack_meta.json, dflash2.config_meta + dflash2.fc.weight).
    let legacy_df = dir.0.join("legacy_df");
    fs::create_dir_all(&legacy_df).unwrap();
    write_minimal_onecw(
        &legacy_df.join("rank0.1cw"),
        &["dflash2.config_meta", "dflash2.fc.weight"],
    );
    assert_eq!(resolve_mtp_steps(None, &legacy_df, 4).unwrap(), 7);
    assert_eq!(resolve_mtp_steps(Some(7), &legacy_df, 4).unwrap(), 7);
    assert_eq!(resolve_mtp_steps(Some(5), &legacy_df, 4).unwrap(), 5);
    assert_eq!(resolve_mtp_steps(Some(0), &legacy_df, 4).unwrap(), 0);
    assert!(resolve_mtp_steps(Some(8), &legacy_df, 4).is_err());

    // 2. Partial pack_meta.json (`has_mtp: true` only) + dflash2.meta + weight_packed.
    let partial_df = dir.0.join("partial_df");
    fs::create_dir_all(&partial_df).unwrap();
    write_minimal_onecw(
        &partial_df.join("rank0.1cw"),
        &["dflash2.meta", "dflash2.fc.weight_packed", "mtp.fc.weight"],
    );
    fs::write(
        partial_df.join("pack_meta.json"),
        serde_json::to_vec(&json!({ "has_mtp": true })).unwrap(),
    )
    .unwrap();
    assert_eq!(resolve_mtp_steps(None, &partial_df, 4).unwrap(), 7);

    // 3. Legacy MTP-only pack (no pack_meta.json, only mtp.fc_embedding.weight).
    let mtp_only = dir.0.join("mtp_only");
    fs::create_dir_all(&mtp_only).unwrap();
    write_minimal_onecw(&mtp_only.join("rank0.1cw"), &["mtp.fc_embedding.weight"]);
    assert_eq!(resolve_mtp_steps(None, &mtp_only, 4).unwrap(), 4);
    assert_eq!(resolve_mtp_steps(Some(5), &mtp_only, 4).unwrap(), 5);
    assert_eq!(resolve_mtp_steps(Some(0), &mtp_only, 4).unwrap(), 0);
}

#[test]
fn rsi0074_format_pack_done_line_reports_mtp_and_dflash2_independently() {
    let make = |has_mtp, has_dflash2| onecat_weights::PackSummary {
        out_dir: PathBuf::from("/tmp/pack"),
        model_arch: "Qwen4ExpForConditionalGeneration".to_string(),
        tp_size: 4,
        pp_size: 1,
        total_disk_bytes: 120_000_000_000,
        arena_bytes: 30_000_000_000,
        replicated_bytes: 1_000_000_000,
        elapsed_s: 12.34,
        has_mtp,
        has_dflash2,
    };
    assert!(format_pack_done_line(&make(true, false)).contains("| mtp=true dflash2=false |"));
    assert!(format_pack_done_line(&make(false, true)).contains("| mtp=false dflash2=true |"));
    assert!(format_pack_done_line(&make(false, false)).contains("| mtp=false dflash2=false |"));
    assert!(format_pack_done_line(&make(true, true)).contains("| mtp=true dflash2=true |"));
}

fn gpu(device_id: i32, sm_major: i32, sm_minor: i32) -> DeviceInfo {
    DeviceInfo {
        device_id,
        sm_major,
        sm_minor,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 << 30,
        free_vram_bytes: Some(31 << 30),
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: format!("gpu{device_id}"),
    }
}

#[test]
fn auto_tp_counts_only_the_cards_the_linked_library_serves() {
    use onecat_plan::ArchBackend;
    // Three sm_70 cards plus two sm_75 cards in one host.
    let mixed = [
        gpu(0, 7, 0),
        gpu(1, 7, 0),
        gpu(2, 7, 0),
        gpu(3, 7, 5),
        gpu(4, 7, 5),
    ];
    assert_eq!(
        auto_tp_for_gpus(&mixed, &ArchBackend::Sm70.backend_info()),
        2
    );
    assert_eq!(
        auto_tp_for_gpus(&mixed, &ArchBackend::Sm75.backend_info()),
        2
    );
    assert_eq!(
        auto_tp_for_gpus(&mixed[..3], &ArchBackend::Sm75.backend_info()),
        1
    );
    assert_eq!(
        auto_tp_for_gpus(&mixed[..4], &ArchBackend::Sm70.backend_info()),
        2
    );
    assert_eq!(
        auto_tp_for_gpus(&mixed[3..], &ArchBackend::Sm70.backend_info()),
        1
    );
}

/// The plan's layer split and the packer's default are computed in two crates. A pack made
/// without `--layer-split` (and the auto-pack cache entry, whose name only ignores the split
/// while none is given) must be the plan's split for every stage count and layer count, not
/// only the tuned one, and where one has no default (no legal cut) the other has none either.
#[test]
fn the_packer_default_split_is_the_one_the_plan_prescribes() {
    let deepseek = onecat_plan::fixtures::deepseek_config().unwrap();
    for num_layers in [40, 43, 61] {
        let model = onecat_plan::ModelConfig {
            num_hidden_layers: num_layers,
            ..deepseek.clone()
        };
        for pp_size in 1..=8 {
            let plan = onecat_plan::pipeline_layer_split(&model, pp_size).unwrap();
            match onecat_weights::resolve_pp_partition(num_layers, pp_size, None) {
                Ok(packer) => {
                    assert_eq!(plan, packer, "{num_layers} layers over {pp_size} stages");
                }
                Err(err) => assert!(num_layers == 40 && pp_size > 4, "{err}"),
            }
        }
    }
}
