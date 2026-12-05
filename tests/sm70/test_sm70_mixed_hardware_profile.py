# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM70 auto-profile and admission engage on a mixed Volta/Turing box.

``HardwareSnapshot.is_sm70`` used to be "every visible card is a V100", which
is false on any mixed rig and skipped both entirely. One V100 now switches
them on; what binds every stage to the V100 stack (backend pin, KV storage,
the drafter's pins) still needs every card to be a V100.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.sm70.test_sm70_usability_and_admission import (
    _make_engine_args,
    _make_hw,
)
from vllm.config.cache import CacheConfig
from vllm.sm70_profiles.admission import run_sm70_preflight_admission
from vllm.sm70_profiles.auto_profile import resolve_sm70_auto_profile

pytestmark = pytest.mark.cpu_test

_GIB = 1024**3
SM70 = (7, 0)
SM75 = (7, 5)


def _hardware(capabilities: list[tuple[int, int]]):
    hw = _make_hw(gpu_count=len(capabilities))
    for gpu, capability in zip(hw.gpus, capabilities):
        gpu.compute_capability = capability
    return hw


@pytest.mark.parametrize(
    ("capabilities", "any_sm70", "all_sm70"),
    [
        pytest.param([SM70] * 4, True, True, id="v100"),
        pytest.param([SM75, SM70, SM75, SM70, SM70], True, False, id="mixed"),
        pytest.param([SM75] * 2, False, False, id="turing"),
        pytest.param([], False, False, id="none"),
    ],
)
def test_snapshot_any_and_all(capabilities, any_sm70, all_sm70):
    hw = _hardware(capabilities) if capabilities else _make_hw(gpu_count=0)
    assert hw.any_sm70 is any_sm70
    assert hw.all_sm70 is all_sm70


def _qwen38_27b_args():
    return SimpleNamespace(
        model="Qwen3.8-27B-NVFP4",
        tensor_parallel_size=4,
        pipeline_parallel_size=1,
        attention_backend=None,
        kv_cache_dtype="auto",
        enable_prefix_caching=None,
        mamba_cache_mode=CacheConfig.mamba_cache_mode,
        block_size=None,
        mamba_block_size=None,
        max_num_batched_tokens=None,
        max_num_seqs=None,
        reasoning_parser="",
        gpu_memory_utilization=CacheConfig.gpu_memory_utilization,
        speculative_config={"method": "dflash", "model": "/tmp/dflash"},
        mixed_prefill_step_latency_ms=0,
        split_mtp_phase_pure=None,
    )


def _qwen38_27b_model():
    return SimpleNamespace(
        model="Qwen3.8-27B-NVFP4",
        architectures=["Qwen3_5ForConditionalGeneration"],
        hf_text_config=SimpleNamespace(
            hidden_size=5120,
            num_hidden_layers=64,
            layer_types=["linear_attention"] * 48 + ["full_attention"] * 16,
        ),
    )


def _profile(capabilities):
    args = _qwen38_27b_args()
    report = resolve_sm70_auto_profile(
        args,
        _qwen38_27b_model(),
        usage_context=SimpleNamespace(name="OPENAI_API_SERVER"),
        hardware=_hardware(capabilities),
        argv=[],
    )
    return args, report


def test_auto_profile_on_v100_only_pins_the_v100_stack():
    """Frozen reference of the pre-change decision on a pure V100 box."""
    args, report = _profile([SM70] * 4)
    assert report.enabled
    assert args.attention_backend == "FLASH_ATTN_V100"
    assert args.kv_cache_dtype == "int8_per_token_head"
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.speculative_config["attention_backend"] == "FLASH_ATTN_V100"


def test_auto_profile_on_mixed_box_sets_only_stage_independent_defaults():
    args, report = _profile([SM75, SM70, SM75, SM70, SM70])
    assert report.enabled
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.max_num_seqs == 8
    assert args.attention_backend is None
    assert args.kv_cache_dtype == "auto"
    assert "attention_backend" not in args.speculative_config


def test_auto_profile_skips_a_box_without_a_v100():
    args, report = _profile([SM75] * 2)
    assert not report.enabled
    assert report.skipped_reason == "non_sm70_hardware"
    assert args.enable_prefix_caching is None


@pytest.fixture
def huge_model(tmp_path: Path):
    model_dir = tmp_path / "huge-model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 120 * _GIB}, "weight_map": {}}),
        encoding="utf-8",
    )
    return SimpleNamespace(
        model=str(model_dir),
        architectures=["Qwen3ForCausalLM"],
        max_model_len=32768,
        hf_text_config=SimpleNamespace(layer_types=[], num_hidden_layers=32),
    )


def _admit(capabilities, model_cfg):
    args = _make_engine_args(model=model_cfg.model, tensor_parallel_size=1)
    return run_sm70_preflight_admission(
        args, model_cfg, hardware=_hardware(capabilities), mode="enforce"
    )


def test_admission_checks_a_mixed_box(huge_model):
    with pytest.raises(RuntimeError, match="insufficient_vram"):
        _admit([SM75, SM70, SM70, SM70], huge_model)


def test_admission_skips_a_box_without_a_v100(huge_model):
    assert _admit([SM75] * 4, huge_model).status == "skipped"
