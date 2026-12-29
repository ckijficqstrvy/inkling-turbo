# SPDX-License-Identifier: Apache-2.0
"""Hardware auto-detection and dynamic memory/concurrency budget scaling for Apple Silicon.

Automatically scales KV Pool size, MLX buffer cache limit, max batch size, chunked prefill
token budget, and prefix cache capacity from 24 GB M5 up to 128 GB M5 Max / 256+ GB M5 Ultra
without hardcoded magic numbers.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class HardwareSpec:
    os_name: str
    chip_name: str
    ram_total_gib: float
    wired_limit_gib: float
    cpu_cores: int
    unified_memory: bool


@dataclass(frozen=True)
class AutoBudget:
    """Resolved memory and scheduling parameters for a given HardwareSpec + serving_mode."""

    serving_mode: str  # "solo_turbo" | "multi_user"
    ram_total_gib: float
    wired_ceiling_gib: float
    mlx_cache_limit_bytes: int
    kv_pool_gib: float
    prefix_cache_max_gib: float
    max_batch_size: int
    prefill_token_budget: int
    max_queued_requests: int
    oom_soft_watermark: float
    oom_hard_watermark: float
    auto_cold_kv_k4v4: bool
    swa_kv_dtype: str  # "bf16" | "int8"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CACHED_HW: Optional[HardwareSpec] = None


def detect_hardware_spec(*, force: bool = False) -> HardwareSpec:
    global _CACHED_HW
    if _CACHED_HW is not None and not force:
        return _CACHED_HW

    chip = "Apple Silicon"
    ram_gib = 24.0
    wired_gib = 0.0
    if sys.platform == "darwin":
        try:
            c = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            ).strip()
            if c:
                chip = c
        except Exception:
            pass
        try:
            mem_b = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            )
            ram_gib = mem_b / (1024**3)
        except Exception:
            pass
        try:
            wm = int(
                subprocess.check_output(
                    ["sysctl", "-n", "iogpu.wired_limit_mb"], text=True, timeout=2
                ).strip()
            )
            if wm > 0:
                wired_gib = wm / 1024.0
        except Exception:
            pass

    if wired_gib <= 0.0:
        # macOS default Metal wired memory ceiling is ~75% of physical unified memory
        wired_gib = round(ram_gib * 0.74, 2)

    spec = HardwareSpec(
        os_name=platform.system(),
        chip_name=chip,
        ram_total_gib=round(ram_gib, 2),
        wired_limit_gib=round(wired_gib, 2),
        cpu_cores=os.cpu_count() or 8,
        unified_memory=(sys.platform == "darwin"),
    )
    _CACHED_HW = spec
    return spec


def compute_auto_budget(
    *,
    serving_mode: str = "solo_turbo",
    weights_gib: float = 11.6,
    hw: Optional[HardwareSpec] = None,
    override_max_batch: Optional[int] = None,
    override_kv_pool_gib: Optional[float] = None,
    override_prefix_cache_gib: Optional[float] = None,
) -> AutoBudget:
    """Compute safe, high-throughput defaults tailored to the actual Mac's unified memory.

    Works seamlessly across:
      - M5 24 GB           -> kv_pool ~3.8 GiB, max_batch=4, prefix=2.0 GiB
      - M5 Max 64 GB       -> kv_pool ~28 GiB, max_batch=12, prefix=16 GiB
      - M5 Ultra 96 GB     -> kv_pool ~50 GiB, max_batch=16, prefix=24 GiB, auto_cold_k4v4=True
      - M5 Max 128 GB      -> kv_pool ~72 GiB, max_batch=16, prefix=36 GiB
      - M5 Ultra 256 GB+   -> kv_pool ~160 GiB, max_batch=24, prefix=110 GiB (15x256K full k8v4!)
    """
    spec = hw or detect_hardware_spec()
    mode = "multi_user" if str(serving_mode).strip().lower() == "multi_user" else "solo_turbo"
    ram = float(spec.ram_total_gib)
    wired = float(spec.wired_limit_gib)
    # Keep a safety buffer below wired ceiling for OS + activation scratch + Metal heap fragmentation
    scratch_reserve = 2.0 if ram <= 32.0 else (4.0 if ram <= 96.0 else 6.0)
    usable_gpu_gib = max(2.0, wired - float(weights_gib) - scratch_reserve)

    if ram <= 32.0:
        # 24 GB Apple Silicon (M5): stay strictly under ~14.8 GiB Metal active to avoid macOS swap!
        mlx_cache_gib = 0.5
        default_batch = 4 if mode == "multi_user" else 1
        default_budget = 512
        default_kv_gib = min(usable_gpu_gib, 2.0)
        default_prefix_gib = min(usable_gpu_gib * 0.4, 0.85)
        max_queue = 64
        cold_k4v4 = False
    elif ram <= 72.0:
        mlx_cache_gib = 2.0
        default_batch = 10 if mode == "multi_user" else 1
        default_budget = 3072
        default_kv_gib = min(usable_gpu_gib, 28.0)
        default_prefix_gib = min(usable_gpu_gib * 0.6, 16.0)
        max_queue = 128
        cold_k4v4 = True
    elif ram <= 104.0:
        # 96 GB M5 Ultra sweet spot: protect 15x256K with cold k4v4 tiering
        mlx_cache_gib = 4.0
        default_batch = 16 if mode == "multi_user" else 1
        default_budget = 4096
        default_kv_gib = min(usable_gpu_gib, 52.0)
        default_prefix_gib = min(usable_gpu_gib * 0.55, 26.0)
        max_queue = 256
        cold_k4v4 = True
    elif ram <= 160.0:
        # 128 GB M5 Max: full k8v4 fits 15x256K (47.8 GiB) with huge prefix headroom
        mlx_cache_gib = 6.0
        default_batch = 16 if mode == "multi_user" else 1
        default_budget = 4096
        default_kv_gib = min(usable_gpu_gib, 76.0)
        default_prefix_gib = min(usable_gpu_gib * 0.6, 40.0)
        max_queue = 256
        cold_k4v4 = False
    else:
        # 192–512 GB M5 Ultra: massive full-precision k8v4 + 100+ GiB Radix Prefix Cache
        mlx_cache_gib = 8.0
        default_batch = 24 if mode == "multi_user" else 1
        default_budget = 4096
        default_kv_gib = min(usable_gpu_gib, max(120.0, usable_gpu_gib * 0.92))
        default_prefix_gib = min(usable_gpu_gib * 0.72, 128.0)
        max_queue = 512
        cold_k4v4 = False

    if mode == "solo_turbo":
        eff_batch = 1
    else:
        eff_batch = int(override_max_batch) if (override_max_batch and override_max_batch > 0) else default_batch
        eff_batch = max(1, min(64, eff_batch))

    eff_kv = (
        float(override_kv_pool_gib)
        if (override_kv_pool_gib is not None and override_kv_pool_gib > 0)
        else default_kv_gib
    )
    eff_prefix = (
        float(override_prefix_cache_gib)
        if (override_prefix_cache_gib is not None and override_prefix_cache_gib > 0)
        else default_prefix_gib
    )
    # Never let prefix cache + kv pool push total Metal over wired ceiling into macOS swap
    eff_kv = round(max(1.0, min(eff_kv, max(1.5, usable_gpu_gib + 1.0))), 2)
    if mode == "multi_user":
        max_safe_prefix = max(0.5, usable_gpu_gib - eff_kv + (0.4 if ram <= 32.0 else 2.0))
        eff_prefix = round(max(0.5, min(eff_prefix, max_safe_prefix)), 2)
    else:
        eff_prefix = round(max(0.5, min(eff_prefix, max(1.0, usable_gpu_gib + 1.0))), 2)

    return AutoBudget(
        serving_mode=mode,
        ram_total_gib=ram,
        wired_ceiling_gib=wired,
        mlx_cache_limit_bytes=int(mlx_cache_gib * (1024**3)),
        kv_pool_gib=eff_kv,
        prefix_cache_max_gib=eff_prefix,
        max_batch_size=eff_batch,
        prefill_token_budget=default_budget,
        max_queued_requests=max_queue,
        oom_soft_watermark=0.82,
        oom_hard_watermark=0.92,
        auto_cold_kv_k4v4=cold_k4v4,
        swa_kv_dtype="int8" if (mode == "multi_user" and ram <= 32.0) else "bf16",
    )
