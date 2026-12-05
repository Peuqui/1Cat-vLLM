# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM70 engine defaults follow the devices the engine runs on, not device 0
of the API process (continuation of #412, #514, #542).

Cards are given as ``(major, minor)`` in visibility order. ``MIXED`` is the
five-card rig of a Volta/Turing PP5 deployment: Turing on 0 and 2, Volta on
1, 3 and 4.
"""

import pytest
import torch

from tests.config.sm70_device_fakes import (
    SM70,
    SM75,
    SM80,
    engine_device_args,
    fake_cuda_platform,
    install_cuda_platform,
    placement_config,
)
from vllm import platforms
from vllm.config.speculative import SpeculativeConfig
from vllm.engine.arg_utils import (
    EngineArgs,
    _resolve_sm70_flash_v100_kv_cache_dtype_alias,
)
from vllm.entrypoints.openai import api_server
from vllm.platforms.interface import DeviceCapability
from vllm.platforms.runtime_defaults import (
    all_devices_are,
    any_device_is,
    drafter_stage_capabilities,
    participating_capabilities,
)
from vllm.usage.usage_lib import UsageContext

pytestmark = pytest.mark.cpu_test

MIXED = [SM75, SM70, SM75, SM70, SM70]
MIXED_RTX_LAST = [SM70, SM70, SM70, SM75, SM75]


def _caps(*pairs: tuple[int, int]) -> tuple[DeviceCapability, ...]:
    return tuple(DeviceCapability(major, minor) for major, minor in pairs)


# --- helper -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cards", "pp", "tp", "expected_drafter"),
    [
        pytest.param(MIXED, 5, 1, [SM70], id="pp5-drafter-on-volta"),
        pytest.param(MIXED_RTX_LAST, 5, 1, [SM75], id="pp5-drafter-on-turing"),
        pytest.param(
            [SM70, SM70, SM75, SM75], 2, 2, [SM75, SM75], id="tp2pp2-last-stage"
        ),
        pytest.param([SM75, SM70], 1, 2, [SM75, SM70], id="tp2-single-stage"),
    ],
)
def test_drafter_stage_is_the_tail_of_the_engine_devices(
    monkeypatch, cards, pp, tp, expected_drafter
):
    install_cuda_platform(monkeypatch, cards)
    cfg = placement_config(
        world_size=len(cards),
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
    )
    parallel, device = cfg.parallel_config, cfg.device_config.device
    assert participating_capabilities(parallel, device) == _caps(*cards)
    assert drafter_stage_capabilities(parallel, device) == _caps(*expected_drafter)


def test_predicates_any_and_all():
    mixed = _caps(*MIXED)
    assert any_device_is(mixed, SM70) and not all_devices_are(mixed, SM70)
    assert any_device_is(mixed, SM75) and not all_devices_are(mixed, SM75)
    assert all_devices_are(_caps(SM70, SM70), SM70)
    assert not any_device_is((), SM70)
    assert not all_devices_are((), SM70)
    assert not any_device_is((None,), SM70)


def test_cuda_visible_devices_selects_the_engine_devices(monkeypatch):
    """Ordinals count in the visibility list: the engine sees the two V100 of
    a four-card box (physical 0 = RTX, 1 = V100, 2 = RTX, 3 = V100)."""
    from vllm.platforms import cuda

    physical = {0: (7, 5), 1: (7, 0), 2: (7, 5), 3: (7, 0)}
    fake_nvml = type(
        "FakeNvml",
        (),
        {
            "nvmlInit": staticmethod(lambda: None),
            "nvmlShutdown": staticmethod(lambda: None),
            "nvmlDeviceGetHandleByIndex": staticmethod(lambda index: index),
            "nvmlDeviceGetCudaComputeCapability": staticmethod(
                lambda handle: physical[handle]
            ),
        },
    )
    monkeypatch.setattr(cuda, "pynvml", fake_nvml)
    monkeypatch.setattr(cuda.NvmlCudaPlatform, "_nvml_cap_cache", {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    monkeypatch.setattr(
        cuda.NvmlCudaPlatform, "device_count", classmethod(lambda cls: 2)
    )
    monkeypatch.setattr(platforms, "current_platform", cuda.NvmlCudaPlatform())

    cfg = placement_config(world_size=2)
    capabilities = participating_capabilities(
        cfg.parallel_config, cfg.device_config.device
    )
    assert capabilities == _caps(SM70, SM70)
    assert all_devices_are(capabilities, SM70)


# --- KV dtype alias and int8 default ----------------------------------------


class _AttentionModel:
    is_attention_free = False
    use_mla = False
    runner_type = "generate"
    hf_text_config = type("Text", (), {})()


_ATTENTION_MODEL = _AttentionModel()


def _kv_dtype(devices, requested="auto", resolved="auto", model=_ATTENTION_MODEL):
    return _resolve_sm70_flash_v100_kv_cache_dtype_alias(
        requested, resolved, engine_devices=_caps(*devices), model_config=model
    )


@pytest.fixture
def flash_v100_on(monkeypatch):
    import vllm.envs as envs

    monkeypatch.delenv("VLLM_SM70_FLASH_ATTN_V100", raising=False)
    envs.disable_envs_cache()
    monkeypatch.setattr(
        "vllm.engine.arg_utils.current_platform", fake_cuda_platform([SM70])
    )


@pytest.mark.parametrize(
    ("cards", "alias", "int8_default"),
    [
        pytest.param([SM70, SM70, SM70], "fp8_e4m3", "int8_per_token_head", id="v100"),
        pytest.param(MIXED, "fp8_e4m3", "auto", id="mixed-rtx-first"),
        pytest.param(MIXED_RTX_LAST, "fp8_e4m3", "auto", id="mixed-rtx-last"),
        pytest.param([SM75, SM75], "fp8", "auto", id="turing"),
        pytest.param([SM80], "fp8", "auto", id="ampere"),
    ],
)
def test_kv_dtype_alias_needs_one_v100_and_int8_default_needs_all(
    flash_v100_on, cards, alias, int8_default
):
    assert _kv_dtype(cards, "fp8", "fp8")[0] == alias
    assert _kv_dtype(cards)[0] == int8_default


def test_kv_dtype_alias_without_engine_devices_is_left_alone(flash_v100_on):
    assert _kv_dtype([], "fp8", "fp8")[0] == "fp8"


# --- _maybe_apply_sm70_mtp_defaults ------------------------------------------


class _HybridText:
    mtp_num_hidden_layers = 1
    layer_types = ["linear_attention", "full_attention"]
    model_type = "qwen4_moe"


class _HybridModel:
    hf_text_config = _HybridText()
    is_moe = False


def _apply_defaults(
    monkeypatch,
    cards,
    *,
    pp=1,
    tp=1,
    speculative_config=None,
    memory_gib=None,
    max_num_seqs=None,
    env=None,
    usage=UsageContext.OPENAI_API_SERVER,
):
    for key in (
        "VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS",
        "VLLM_1CAT_ENABLE_QWEN35_MTP_DEFAULTS",
        "VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS",
        "VLLM_1CAT_DISABLE_QWEN35_MTP_DEFAULTS",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    install_cuda_platform(monkeypatch, cards, memory_gib=memory_gib)
    monkeypatch.setattr(
        "vllm.engine.arg_utils.get_model_path", lambda model, revision: model
    )
    args = EngineArgs(model="dummy", max_num_seqs=max_num_seqs)
    args.speculative_config = speculative_config
    args._maybe_apply_sm70_mtp_defaults(
        usage, _HybridModel(), *engine_device_args(pp, tp)
    )
    return args


_AUTO_MTP = {"VLLM_1CAT_ENABLE_SM70_MTP_DEFAULTS": "1"}


def _mtp_config():
    return {"method": "mtp", "num_speculative_tokens": 4}


@pytest.mark.parametrize("cards", [MIXED, MIXED_RTX_LAST])
def test_mixed_engine_gets_the_cache_defaults_wherever_the_drafter_sits(
    monkeypatch, cards
):
    args = _apply_defaults(monkeypatch, cards, pp=5, speculative_config=_mtp_config())
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert args.block_size == 2048 and args.mamba_block_size == 2048
    assert args.speculative_config["draft_sample_method"] == "greedy"
    assert args.compilation_config.fast_moe_cold_start is True
    assert args.max_num_seqs == 8


def test_drafter_pins_follow_the_drafter_stage_not_device_zero(monkeypatch):
    on_volta = _apply_defaults(
        monkeypatch, MIXED, pp=5, speculative_config=_mtp_config()
    )
    assert on_volta.speculative_config["attention_backend"] == "FLASH_ATTN_V100"
    assert on_volta.speculative_config["use_local_argmax_reduction"] is True

    on_turing = _apply_defaults(
        monkeypatch, MIXED_RTX_LAST, pp=5, speculative_config=_mtp_config()
    )
    assert "attention_backend" not in on_turing.speculative_config
    assert "use_local_argmax_reduction" not in on_turing.speculative_config


def test_dflash_pin_follows_the_drafter_stage(monkeypatch):
    dflash = {"method": "dflash", "num_speculative_tokens": 7}
    on_volta = _apply_defaults(
        monkeypatch, MIXED, pp=5, speculative_config=dict(dflash)
    )
    assert on_volta.speculative_config["attention_backend"] == "FLASH_ATTN_V100"
    on_turing = _apply_defaults(
        monkeypatch, MIXED_RTX_LAST, pp=5, speculative_config=dict(dflash)
    )
    assert "attention_backend" not in on_turing.speculative_config
    assert on_turing.speculative_config["draft_sample_method"] == "probabilistic"


def test_auto_mtp_adds_local_argmax_only_for_a_volta_drafter(monkeypatch):
    on_volta = _apply_defaults(monkeypatch, MIXED, pp=5, env=_AUTO_MTP)
    assert on_volta.speculative_config["use_local_argmax_reduction"] is True
    on_turing = _apply_defaults(monkeypatch, MIXED_RTX_LAST, pp=5, env=_AUTO_MTP)
    assert on_turing.speculative_config["method"] == "mtp"
    assert "use_local_argmax_reduction" not in on_turing.speculative_config


def test_v100_only_engine_keeps_the_reference_defaults(monkeypatch):
    """Frozen reference of the pre-change decision on a pure V100 engine; it
    holds for the old code as well (device 0 and the engine were the same)."""
    args = _apply_defaults(
        monkeypatch,
        [SM70] * 4,
        tp=4,
        speculative_config=_mtp_config(),
        memory_gib=[16] * 4,
    )
    assert args.enable_prefix_caching is True
    assert args.mamba_cache_mode == "align"
    assert (args.block_size, args.mamba_block_size) == (2048, 2048)
    assert args.partial_prefix_cache is True
    assert args.prefix_cache_retention_interval == 8192
    assert args.speculative_config == {
        "method": "mtp",
        "num_speculative_tokens": 4,
        "draft_sample_method": "greedy",
        "attention_backend": "FLASH_ATTN_V100",
        "use_local_argmax_reduction": True,
    }
    assert args.compilation_config.fast_moe_cold_start is True
    assert args.max_num_seqs == 8
    assert args.compilation_config.cudagraph_capture_sizes is None or list(
        args.compilation_config.cudagraph_capture_sizes
    ) == sorted(args.compilation_config.cudagraph_capture_sizes)


@pytest.mark.parametrize(
    "cards", [[SM75, SM75], [SM80], [SM80, SM75]], ids=["turing", "ampere", "mixed-pre"]
)
def test_engines_without_a_v100_stay_unchanged(monkeypatch, cards):
    args = _apply_defaults(monkeypatch, cards, speculative_config={"method": "dflash"})
    assert args.speculative_config == {"method": "dflash"}
    assert args.enable_prefix_caching is None
    assert args.max_num_seqs is None
    assert args.block_size is None


def test_max_num_seqs_uses_the_smallest_engine_device(monkeypatch):
    mixed = _apply_defaults(monkeypatch, [SM75, SM70], pp=2, memory_gib=[48, 32])
    assert mixed.max_num_seqs == 8
    large_only = _apply_defaults(monkeypatch, [SM75, SM70], pp=2, memory_gib=[48, 48])
    assert large_only.max_num_seqs is None


def test_unused_visible_device_does_not_decide(monkeypatch):
    """A V100 on index 1 that no rank uses (single worker on the RTX) must not
    switch the SM70 defaults on."""
    args = _apply_defaults(monkeypatch, [SM75, SM70], memory_gib=[48, 32])
    assert args.enable_prefix_caching is None
    assert args.max_num_seqs is None


# --- speculative config ------------------------------------------------------


def _expert_quant_probe(target_parallel):
    probe = SpeculativeConfig.__new__(SpeculativeConfig)
    object.__setattr__(probe, "__dict__", {})
    probe.__dict__.update(
        mtp_expert_quantization="fp8",
        method="mtp",
        rejection_sample_method="standard",
        target_parallel_config=target_parallel,
        draft_model_config=type(
            "Draft",
            (),
            {"hf_config": type("Hf", (), {"architectures": ["Qwen4ExpMTP"]})()},
        )(),
    )
    return probe


@pytest.mark.parametrize(
    ("cards", "drafter_is_volta"),
    [
        pytest.param(MIXED, True, id="rtx-on-device-zero-volta-drafter"),
        pytest.param(MIXED_RTX_LAST, False, id="volta-on-device-zero-rtx-drafter"),
        pytest.param([SM70] * 4, True, id="v100-only"),
        pytest.param([SM75] * 2, False, id="turing-only"),
    ],
)
def test_mtp_expert_quantization_checks_the_drafter_stage(
    monkeypatch, cards, drafter_is_volta
):
    install_cuda_platform(monkeypatch, cards)
    parallel = placement_config(
        world_size=len(cards), pipeline_parallel_size=len(cards)
    ).parallel_config
    probe = _expert_quant_probe(parallel)
    if drafter_is_volta:
        SpeculativeConfig._verify_mtp_expert_quantization(probe)
    else:
        with pytest.raises(ValueError, match="requires CUDA SM70"):
            SpeculativeConfig._verify_mtp_expert_quantization(probe)


# --- frontend ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        pytest.param(MIXED, True, id="mixed"),
        pytest.param([SM75, SM75], False, id="turing"),
        pytest.param([SM80], False, id="ampere"),
        pytest.param([SM70], True, id="v100"),
    ],
)
def test_frontend_defaults_apply_when_the_engine_has_a_v100(
    monkeypatch, cards, expected
):
    import argparse

    import vllm.envs as envs

    monkeypatch.setenv("VLLM_SM70_AUTO_PROFILE", "1")
    envs.disable_envs_cache()
    install_cuda_platform(monkeypatch, cards)
    cfg = placement_config(world_size=len(cards))
    cfg.cache_config = type("Cache", (), {"enable_prefix_caching": True})()
    cfg.model_config = None
    args = argparse.Namespace(
        enable_prompt_tokens_details=False,
        enable_auto_tool_choice=True,
        tool_call_parser="x",
    )
    api_server._apply_sm70_frontend_defaults(args, cfg, None, None)
    assert args.enable_prompt_tokens_details is expected
