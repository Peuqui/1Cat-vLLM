# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU fakes of a CUDA box and the engine placement for SM70 default tests."""

from types import SimpleNamespace

import torch

from vllm.platforms.interface import DeviceCapability
from vllm.platforms.runtime_defaults import (
    drafter_stage_capabilities,
    participating_capabilities,
)

SM70 = (7, 0)
SM75 = (7, 5)
SM80 = (8, 0)
GIB = 1 << 30


def fake_cuda_platform(
    capabilities: list[tuple[int, int]],
    is_cuda: bool = True,
    memory_gib: list[int] | None = None,
):
    """A platform whose device ``i`` is ``capabilities[i]`` (visibility order)."""
    memory = memory_gib or [32] * len(capabilities)
    return SimpleNamespace(
        is_cuda=lambda: is_cuda,
        is_cuda_alike=lambda: is_cuda,
        device_count=lambda: len(capabilities),
        is_device_capability=lambda capability, device_id=0: (
            capabilities[device_id] == capability
        ),
        get_device_capability=lambda device_id=None: DeviceCapability(
            *capabilities[device_id or 0]
        ),
        get_device_total_memory=lambda device_id=0: memory[device_id] * GIB,
    )


def install_cuda_platform(monkeypatch, capabilities, **kwargs):
    """Make the fake the platform of the config process and of ``arg_utils``."""
    from vllm import platforms

    fake = fake_cuda_platform(capabilities, **kwargs)
    monkeypatch.setattr(platforms, "current_platform", fake)
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", fake)
    return fake


def placement_config(world_size=1, **overrides):
    values = dict(
        distributed_executor_backend="mp" if world_size > 1 else "uni",
        data_parallel_backend="mp",
        world_size=world_size,
        local_world_size=world_size,
        nnodes_within_dp=1,
        data_parallel_rank_local=0,
        data_parallel_index=0,
        tensor_parallel_size=1,
        pipeline_parallel_size=world_size,
    )
    values.update(overrides)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**values),
        device_config=SimpleNamespace(device=torch.device("cuda")),
    )


def engine_device_args(pipeline_parallel_size=1, tensor_parallel_size=1):
    """The placement arguments of ``_maybe_apply_sm70_mtp_defaults``."""
    cfg = placement_config(
        world_size=pipeline_parallel_size * tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        tensor_parallel_size=tensor_parallel_size,
    )
    parallel, device_config = cfg.parallel_config, cfg.device_config
    return (
        parallel,
        device_config,
        participating_capabilities(parallel, device_config.device),
        drafter_stage_capabilities(parallel, device_config.device),
    )
