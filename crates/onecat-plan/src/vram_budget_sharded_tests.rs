// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// VRAM budget tests of the sharded QSA index; fixtures come from `vram_budget_tests.rs`.

use super::*;
use crate::QsaIndexMode;

#[test]
fn sharded_index_frees_kv_blocks_and_never_shares_host_copies() {
    let hw = v100_ecc_on_32gb(4);
    let model = flash_next_model_cfg();
    let resolve = |tp_size: usize, block_size: usize, dcp: bool, qsa_index: QsaIndexMode| {
        let cfg = EngineConfig {
            tp_size,
            block_size,
            max_concurrency: 8,
            max_context: 32768,
            gpu_memory_util: 0.956,
            host_memory: crate::HostMemory {
                hicache_cpu_gb: 2.0,
                ..crate::HostMemory::default()
            },
            mtp_steps: 0,
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        };
        let scheduler = crate::SchedulerPolicyConfig {
            qsa_index,
            ..Default::default()
        };
        SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, &hw, &model, dcp, scheduler)
    };
    let [full, fp16, int8] = [
        QsaIndexMode::ReplicatedFp16,
        QsaIndexMode::ShardedFp16,
        QsaIndexMode::ShardedInt8,
    ]
    .map(|mode| resolve(4, 16, true, mode).unwrap());
    // 12 QSA layers: 1024 B per layer and block against 256 B and 132 B.
    let layers = model.num_kv_layers() as u64;
    let saved = |p: &SM70ExecutionPlan| full.vram.kv_block_bytes - p.vram.kv_block_bytes;
    assert_eq!(saved(&fp16), layers * (1024 - 256));
    assert_eq!(saved(&int8), layers * (1024 - 132));
    assert!(full.vram.num_kv_blocks < fp16.vram.num_kv_blocks);
    assert!(fp16.vram.num_kv_blocks < int8.vram.num_kv_blocks);
    // Without DCP two ranks hold the same KV, but different index shards.
    let copies = |mode| {
        resolve(4, 16, false, mode)
            .unwrap()
            .host_kv
            .kv_replica_group_size
    };
    assert_eq!(copies(QsaIndexMode::ReplicatedFp16), 2);
    assert_eq!(copies(QsaIndexMode::ShardedFp16), 1);
    assert_eq!(copies(QsaIndexMode::ShardedInt8), 1);

    // Shapes the shards cannot serve are refused with the option's name.
    let refused = |r: anyhow::Result<SM70ExecutionPlan>| r.unwrap_err().to_string();
    let err = refused(resolve(1, 16, true, QsaIndexMode::ShardedFp16));
    assert!(
        err.contains("--qsa-index sharded-fp16 needs TP2 or TP4"),
        "{err}"
    );
    let err = refused(resolve(4, 32, true, QsaIndexMode::ShardedInt8));
    assert!(err.contains("16-token KV blocks"), "{err}");
}

#[test]
fn sharded_index_needs_a_qsa_model() {
    let (hw, model) = (v100_ecc_on_32gb(4), qwen35_27b_nvfp4_cfg());
    let cfg = EngineConfig {
        tp_size: 4,
        ..Default::default()
    };
    let sched = crate::SchedulerPolicyConfig {
        qsa_index: QsaIndexMode::ShardedFp16,
        ..Default::default()
    };
    let err = SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, &hw, &model, true, sched)
        .unwrap_err()
        .to_string();
    assert!(err.contains("QSA indexer"), "{err}");
}
