# SPDX-License-Identifier: Apache-2.0
"""Centralized environment (.env) and default configuration management."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .config import RuntimeConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_VAR = "INKLING_ENV_FILE"


def _strip_inline_comment(value: str) -> str:
    """Strip an unquoted inline '# ...' comment while keeping whitespace-free value."""
    for idx, ch in enumerate(value):
        if ch == "#" and (idx == 0 or value[idx - 1].isspace()):
            return value[:idx].strip()
    return value.strip()


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a standard .env file without third-party dependencies."""
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        val = raw_val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        else:
            val = _strip_inline_comment(val)
        parsed[key] = val
    return parsed


def _discover_env_file(env_file: Optional[Path | str] = None) -> Optional[Path]:
    if env_file is not None:
        candidate = Path(env_file).expanduser()
        return candidate if candidate.exists() else None
    env_override = os.environ.get(ENV_FILE_VAR, "").strip()
    if env_override:
        candidate = Path(env_override).expanduser()
        return candidate if candidate.exists() else None
    for candidate in (Path.cwd() / ".env", REPO_ROOT / ".env"):
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _lookup_raw(key: str, dotenv: dict[str, str]) -> Optional[str]:
    if key in os.environ:
        return os.environ[key]
    return dotenv.get(key)


def _get_str(key: str, default: str, dotenv: dict[str, str]) -> str:
    val = _lookup_raw(key, dotenv)
    if val is None or val.strip() == "":
        return default
    return val.strip()


def _get_opt_str(key: str, default: Optional[str], dotenv: dict[str, str]) -> Optional[str]:
    val = _lookup_raw(key, dotenv)
    if val is None:
        return default
    stripped = val.strip()
    if stripped == "" or stripped.lower() in ("none", "null"):
        return None
    return stripped


def _get_int(key: str, default: int, dotenv: dict[str, str]) -> int:
    val = _lookup_raw(key, dotenv)
    if val is None or val.strip() == "":
        return default
    return int(val.strip())


def _get_opt_int(key: str, default: Optional[int], dotenv: dict[str, str]) -> Optional[int]:
    val = _get_opt_str(key, None, dotenv)
    if val is None:
        return default if key not in os.environ and key not in dotenv else None
    return int(val)


def _get_float(key: str, default: float, dotenv: dict[str, str]) -> float:
    val = _lookup_raw(key, dotenv)
    if val is None or val.strip() == "":
        return default
    return float(val.strip())


def _get_opt_float(key: str, default: Optional[float], dotenv: dict[str, str]) -> Optional[float]:
    val = _get_opt_str(key, None, dotenv)
    if val is None:
        return default if key not in os.environ and key not in dotenv else None
    return float(val)


def _get_bool(key: str, default: bool, dotenv: dict[str, str]) -> bool:
    val = _lookup_raw(key, dotenv)
    if val is None or val.strip() == "":
        return default
    norm = val.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {key}: {val!r}")


def _get_path(key: str, default: Path, dotenv: dict[str, str]) -> Path:
    val = _lookup_raw(key, dotenv)
    if val is None or val.strip() == "":
        return default
    return Path(val.strip()).expanduser()


def _get_opt_path(key: str, default: Optional[Path], dotenv: dict[str, str]) -> Optional[Path]:
    val = _get_opt_str(key, None, dotenv)
    if val is None:
        return default if key not in os.environ and key not in dotenv else None
    return Path(val).expanduser()


@dataclass(frozen=True)
class Settings:
    """Resolved paths, model repositories, and runtime defaults.

    Precedence: explicit ``os.environ`` > ``.env`` file > built-in defaults.
    """

    env_file: Optional[Path]
    models_dir: Path
    data_dir: Path
    results_dir: Path
    model_repo: str
    local_model_dir: Path
    dflash2_repo: str
    local_dflash2_dir: Path
    dflash2_path: Path
    chat_template_path: Optional[Path]
    distill_cache_dir: Path
    distill_out_dir: Path
    hf_hub_disable_xet: str

    chunk_size: int
    use_fused_kernels: bool
    dense_bits: Optional[int]
    head_bits: Optional[int]
    draft_mode: str
    draft_bits: int
    draft_head_bits: int
    block_size: int
    adaptive_draft: bool
    min_tau_threshold: float
    adaptive_verify: str
    verify_min_p: float
    verify_conf_power: float
    moe_top_k: int
    moe_core_top_k: Optional[int]
    moe_pass3_top_k: Optional[int]
    moe_top_p: Optional[float]
    moe_min_k: int
    varloop_mode: str
    varloop_cos_thresh: float
    varloop_pass3_k: int
    varloop_max_passes: int
    vision_enabled: bool = False
    vision_max_side: int = 1280
    prefix_cache: bool = True
    prefix_cache_max_gib: float = 2.0
    global_kv_mode: str = "k8v4"
    global_kv_sparse_budget: int = 4096
    swa_kv_dtype: str = "bf16"
    serving_mode: str = "solo_turbo"  # "solo_turbo" | "multi_user"
    max_batch_size: int = 0  # 0 = auto from hardware_profile
    kv_pool_gib: float = 0.0  # 0 = auto from hardware_profile
    coalesce_window_ms: int = 40  # 0..3000 ms
    prefill_token_budget: int = 0  # 0 = auto
    disk_kv_cache: bool = True
    disk_kv_max_gib: float = 24.0
    draft_shortlist_size: int = 65536  # 0 = full 200K, 65536 = 64K lossless hybrid bilingual shortlist
    draft_max_ctx: int = 0  # 0 = unlimited; sparse 4K paged verify keeps DFlash2 fast up to 256K

    @classmethod
    def load(cls, env_file: Optional[Path | str] = None) -> "Settings":
        resolved_env = _discover_env_file(env_file)
        dotenv = _parse_dotenv(resolved_env) if resolved_env is not None else {}

        models_dir = _get_path("INKLING_MODELS_DIR", Path("models"), dotenv)
        data_dir = _get_path("INKLING_DATA_DIR", Path("data"), dotenv)
        results_dir = _get_path("INKLING_RESULTS_DIR", Path("benchmarks/results"), dotenv)

        # Default upstream Apache-2.0 repositories. Once Route 3A mix18 / Draft v4
        # are published to Hugging Face, override via INKLING_MODEL_REPO /
        # INKLING_DFLASH2_REPO in .env or the shell environment for automatic downloads.
        model_repo = _get_str(
            "INKLING_MODEL_REPO",
            "VisualInference/Inkling-2-Mini-MLX-3bit",
            dotenv,
        )
        local_model_dir = _get_path(
            "INKLING_LOCAL_MODEL_DIR",
            models_dir / "VisualInference--Inkling-2-Mini-MLX-3bit",
            dotenv,
        )
        dflash2_repo = _get_str(
            "INKLING_DFLASH2_REPO",
            "incoai/Inkling-2-Mini-DFlash2",
            dotenv,
        )
        local_dflash2_dir = _get_path(
            "INKLING_LOCAL_DFLASH2_DIR",
            models_dir / "incoai--Inkling-2-Mini-DFlash2",
            dotenv,
        )
        dflash2_path = _get_path(
            "INKLING_DFLASH2_PATH",
            local_dflash2_dir / "model.safetensors",
            dotenv,
        )
        chat_template_path = _get_opt_path("INKLING_CHAT_TEMPLATE_PATH", None, dotenv)
        distill_cache_dir = _get_path(
            "INKLING_DISTILL_CACHE_DIR",
            data_dir / "dflash2_distill_cache",
            dotenv,
        )
        distill_out_dir = _get_path(
            "INKLING_DISTILL_OUT_DIR",
            models_dir / "inkling2-dflash2-zhtw",
            dotenv,
        )
        hf_hub_disable_xet = _get_str("HF_HUB_DISABLE_XET", "1", dotenv)

        return cls(
            env_file=resolved_env,
            models_dir=models_dir,
            data_dir=data_dir,
            results_dir=results_dir,
            model_repo=model_repo,
            local_model_dir=local_model_dir,
            dflash2_repo=dflash2_repo,
            local_dflash2_dir=local_dflash2_dir,
            dflash2_path=dflash2_path,
            chat_template_path=chat_template_path,
            distill_cache_dir=distill_cache_dir,
            distill_out_dir=distill_out_dir,
            hf_hub_disable_xet=hf_hub_disable_xet,
            chunk_size=_get_int("INKLING_CHUNK_SIZE", 2048, dotenv),
            use_fused_kernels=_get_bool("INKLING_USE_FUSED_KERNELS", True, dotenv),
            dense_bits=_get_opt_int("INKLING_DENSE_BITS", None, dotenv),
            head_bits=_get_opt_int("INKLING_HEAD_BITS", None, dotenv),
            draft_mode=_get_str("INKLING_DRAFT_MODE", "off", dotenv),
            draft_bits=_get_int("INKLING_DRAFT_BITS", 4, dotenv),
            draft_head_bits=_get_int("INKLING_DRAFT_HEAD_BITS", 0, dotenv),
            block_size=_get_int("INKLING_BLOCK_SIZE", 8, dotenv),
            adaptive_draft=_get_bool("INKLING_ADAPTIVE_DRAFT", False, dotenv),
            min_tau_threshold=_get_float("INKLING_MIN_TAU_THRESHOLD", 2.3, dotenv),
            adaptive_verify=_get_str("INKLING_ADAPTIVE_VERIFY", "roofline", dotenv),
            verify_min_p=_get_float("INKLING_VERIFY_MIN_P", 0.35, dotenv),
            verify_conf_power=_get_float("INKLING_VERIFY_CONF_POWER", 1.0, dotenv),
            moe_top_k=_get_int("INKLING_MOE_TOP_K", 8, dotenv),
            moe_core_top_k=_get_opt_int("INKLING_MOE_CORE_K", None, dotenv),
            moe_pass3_top_k=_get_opt_int("INKLING_MOE_PASS3_K", None, dotenv),
            moe_top_p=_get_opt_float("INKLING_MOE_TOP_P", None, dotenv),
            moe_min_k=_get_int("INKLING_MOE_MIN_K", 2, dotenv),
            varloop_mode=_get_str("INKLING_VARLOOP_MODE", "off", dotenv),
            varloop_cos_thresh=_get_float("INKLING_VARLOOP_THRESH", 0.72, dotenv),
            varloop_pass3_k=_get_int("INKLING_VARLOOP_PASS3_K", 0, dotenv),
            varloop_max_passes=_get_int("INKLING_VARLOOP_MAX_PASSES", 3, dotenv),
            vision_enabled=_get_bool("INKLING_VISION", False, dotenv),
            vision_max_side=_get_int("INKLING_VISION_MAX_SIDE", 1280, dotenv),
            prefix_cache=_get_bool("INKLING_PREFIX_CACHE", True, dotenv),
            prefix_cache_max_gib=_get_float("INKLING_PREFIX_CACHE_MAX_GIB", 2.0, dotenv),
            global_kv_mode=_get_str("INKLING_GLOBAL_KV_MODE", "k8v4", dotenv),
            global_kv_sparse_budget=_get_int("INKLING_GLOBAL_KV_SPARSE_BUDGET", 4096, dotenv),
            swa_kv_dtype=_get_str("INKLING_SWA_KV_DTYPE", "bf16", dotenv),
            serving_mode=_get_str("INKLING_SERVING_MODE", "solo_turbo", dotenv),
            max_batch_size=_get_int("INKLING_MAX_BATCH_SIZE", 0, dotenv),
            kv_pool_gib=_get_float("INKLING_KV_POOL_GIB", 0.0, dotenv),
            coalesce_window_ms=_get_int("INKLING_COALESCE_WINDOW_MS", 40, dotenv),
            prefill_token_budget=_get_int("INKLING_PREFILL_TOKEN_BUDGET", 0, dotenv),
            disk_kv_cache=_get_bool("INKLING_DISK_KV_CACHE", True, dotenv),
            disk_kv_max_gib=_get_float("INKLING_DISK_KV_MAX_GIB", 24.0, dotenv),
            draft_shortlist_size=_get_int("INKLING_DRAFT_SHORTLIST_SIZE", 65536, dotenv),
            draft_max_ctx=_get_int("INKLING_DRAFT_MAX_CTX", 0, dotenv),
        )

    def to_runtime_config(self) -> RuntimeConfig:
        """Build a RuntimeConfig populated from these environment settings."""
        return RuntimeConfig(
            chunk_size=self.chunk_size,
            use_fused_kernels=self.use_fused_kernels,
            dense_bits=self.dense_bits,
            head_bits=self.head_bits,
            moe_top_k=self.moe_top_k,
            moe_core_top_k=self.moe_core_top_k,
            moe_pass3_top_k=self.moe_pass3_top_k,
            moe_top_p=self.moe_top_p,
            moe_min_k=self.moe_min_k,
            varloop_mode=self.varloop_mode,
            varloop_cos_thresh=self.varloop_cos_thresh,
            varloop_pass3_k=self.varloop_pass3_k,
            varloop_max_passes=self.varloop_max_passes,
            global_kv_mode=self.global_kv_mode,
            global_kv_sparse_budget=self.global_kv_sparse_budget,
            swa_kv_dtype=self.swa_kv_dtype,
        )

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of all resolved settings."""
        return {
            "env_file": str(self.env_file) if self.env_file is not None else None,
            "models_dir": str(self.models_dir),
            "data_dir": str(self.data_dir),
            "results_dir": str(self.results_dir),
            "model_repo": self.model_repo,
            "local_model_dir": str(self.local_model_dir),
            "dflash2_repo": self.dflash2_repo,
            "local_dflash2_dir": str(self.local_dflash2_dir),
            "dflash2_path": str(self.dflash2_path),
            "chat_template_path": (
                str(self.chat_template_path) if self.chat_template_path is not None else None
            ),
            "distill_cache_dir": str(self.distill_cache_dir),
            "distill_out_dir": str(self.distill_out_dir),
            "hf_hub_disable_xet": self.hf_hub_disable_xet,
            "chunk_size": self.chunk_size,
            "use_fused_kernels": self.use_fused_kernels,
            "dense_bits": self.dense_bits,
            "head_bits": self.head_bits,
            "draft_mode": self.draft_mode,
            "draft_bits": self.draft_bits,
            "draft_head_bits": self.draft_head_bits,
            "block_size": self.block_size,
            "adaptive_draft": self.adaptive_draft,
            "min_tau_threshold": self.min_tau_threshold,
            "moe_top_k": self.moe_top_k,
            "moe_core_top_k": self.moe_core_top_k,
            "moe_pass3_top_k": self.moe_pass3_top_k,
            "moe_top_p": self.moe_top_p,
            "moe_min_k": self.moe_min_k,
            "varloop_mode": self.varloop_mode,
            "varloop_cos_thresh": self.varloop_cos_thresh,
            "varloop_pass3_k": self.varloop_pass3_k,
            "varloop_max_passes": self.varloop_max_passes,
            "vision_enabled": self.vision_enabled,
            "vision_max_side": self.vision_max_side,
            "prefix_cache": self.prefix_cache,
            "prefix_cache_max_gib": self.prefix_cache_max_gib,
            "serving_mode": self.serving_mode,
            "max_batch_size": self.max_batch_size,
            "kv_pool_gib": self.kv_pool_gib,
            "coalesce_window_ms": self.coalesce_window_ms,
            "prefill_token_budget": self.prefill_token_budget,
            "disk_kv_cache": self.disk_kv_cache,
            "disk_kv_max_gib": self.disk_kv_max_gib,
            "swa_kv_dtype": self.swa_kv_dtype,
            "draft_shortlist_size": self.draft_shortlist_size,
            "draft_max_ctx": self.draft_max_ctx,
        }


_SETTINGS: Optional[Settings] = None


def get_settings() -> Settings:
    """Return cached Settings (lazy-loaded on first call)."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings.load()
    return _SETTINGS


def reload_settings(env_file: Optional[Path | str] = None) -> Settings:
    """Reload cached Settings from os.environ and .env file."""
    global _SETTINGS
    _SETTINGS = Settings.load(env_file=env_file)
    return _SETTINGS
