# SPDX-License-Identifier: Apache-2.0
"""Selective text-only model, tokenizer, and chat-template loader for Inkling-2-Mini."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import SwitchLinear
from tokenizers import Tokenizer

from .backends import ModelBackend, get_backend
from .config import Inkling2Config, RuntimeConfig
from .env import get_settings
from .kernels import kernels_available
from .model import Inkling2LoopForCausalLM
from .vision import Inkling2VisionModel


_SETTINGS = get_settings()
DEFAULT_MODEL_REPO = _SETTINGS.model_repo
LOCAL_MODEL_DIR = _SETTINGS.local_model_dir


@dataclass
class LoadedBundle:
    model: Any
    tokenizer: Tokenizer
    chat_template: str
    config: Any
    model_dir: Path
    load_time_s: float
    weights_gb: float
    vision: Optional[Inkling2VisionModel] = None
    vision_gb: float = 0.0
    backend: Optional[ModelBackend] = None


def resolve_model_dir(model_id_or_path: str | Path) -> Path:
    path = Path(model_id_or_path)
    if path.exists():
        return path
    settings = get_settings()
    target_repo = settings.model_repo or DEFAULT_MODEL_REPO
    for candidate_dir in (settings.local_model_dir, LOCAL_MODEL_DIR):
        if (
            str(model_id_or_path) == target_repo
            and (candidate_dir / "model-00003-of-00003.safetensors").exists()
        ):
            return candidate_dir
    local_dir = snapshot_download(
        str(model_id_or_path),
        ignore_patterns=["mtp.safetensors", "*.bin", "*.pt"],
    )
    return Path(local_dir)


def _apply_quantization_from_config(
    model: Inkling2LoopForCausalLM,
    quant_cfg: dict[str, Any],
    weight_keys: set[str],
) -> None:
    """Quantize only modules whose `.scales` tensor exists in the checkpoint."""
    default_bits = quant_cfg.get("bits", 8)
    default_gs = quant_cfg.get("group_size", 64)
    default_mode = quant_cfg.get("mode", "affine")

    def class_predicate(path: str, module: nn.Module):
        if not isinstance(module, (nn.Linear, nn.Embedding, SwitchLinear)):
            return False
        full_key = f"language_model.{path}"
        if f"{full_key}.scales" not in weight_keys and f"{path}.scales" not in weight_keys:
            return False
        spec = quant_cfg.get(full_key) or quant_cfg.get(path) or {}
        if spec is False:
            return False
        return {
            "bits": spec.get("bits", default_bits),
            "group_size": spec.get("group_size", default_gs),
            "mode": spec.get("mode", default_mode),
        }

    nn.quantize(
        model,
        group_size=default_gs,
        bits=default_bits,
        mode=default_mode,
        class_predicate=class_predicate,
    )


def _load_text_weights(model_dir: Path) -> dict[str, mx.array]:
    """Load safetensors shards, skipping vision_tower and mtp weights."""
    index_path = model_dir / "model.safetensors.index.json"
    weights: dict[str, mx.array] = {}

    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        needed_shards = sorted(
            {
                shard
                for key, shard in weight_map.items()
                if key.startswith("language_model.")
            }
        )
        for shard_name in needed_shards:
            shard_weights = mx.load(str(model_dir / shard_name))
            for k, v in shard_weights.items():
                if k.startswith("language_model."):
                    weights[k] = v
    else:
        for shard_path in sorted(model_dir.glob("model*.safetensors")):
            shard_weights = mx.load(str(shard_path))
            for k, v in shard_weights.items():
                if k.startswith("language_model.") or not k.startswith("vision"):
                    weights[k] = v

    return weights


def _load_vision_weights(model_dir: Path) -> dict[str, mx.array]:
    """Load `vision_tower.*` tensors from safetensors shards when vision mode is enabled."""
    index_path = model_dir / "model.safetensors.index.json"
    weights: dict[str, mx.array] = {}

    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        needed_shards = sorted(
            {
                shard
                for key, shard in weight_map.items()
                if key.startswith("vision_tower.") or key.startswith("model.vision_tower.")
            }
        )
        for shard_name in needed_shards:
            shard_weights = mx.load(str(model_dir / shard_name))
            for k, v in shard_weights.items():
                if k.startswith("vision_tower.") or k.startswith("model.vision_tower."):
                    weights[k] = v
    else:
        for shard_path in sorted(model_dir.glob("model*.safetensors")):
            shard_weights = mx.load(str(shard_path))
            for k, v in shard_weights.items():
                if k.startswith("vision_tower.") or k.startswith("model.vision_tower."):
                    weights[k] = v

    return weights


def _apply_vision_quantization(
    vision: Inkling2VisionModel,
    quant_cfg: dict[str, Any],
    weight_keys: set[str],
) -> None:
    """Quantize only vision modules whose `.scales` tensor exists in the checkpoint."""
    default_bits = quant_cfg.get("bits", 8)
    default_gs = quant_cfg.get("group_size", 64)
    default_mode = quant_cfg.get("mode", "affine")

    def class_predicate(path: str, module: nn.Module):
        if not isinstance(module, nn.Linear):
            return False
        full_key = f"vision_tower.{path}"
        if (
            f"{full_key}.scales" not in weight_keys
            and f"model.{full_key}.scales" not in weight_keys
            and f"{path}.scales" not in weight_keys
        ):
            return False
        spec = quant_cfg.get(full_key) or quant_cfg.get(path) or {}
        if spec is False:
            return False
        return {
            "bits": spec.get("bits", default_bits),
            "group_size": spec.get("group_size", default_gs),
            "mode": spec.get("mode", default_mode),
        }

    nn.quantize(
        vision,
        group_size=default_gs,
        bits=default_bits,
        mode=default_mode,
        class_predicate=class_predicate,
    )


def _requantize_linear(
    module: nn.Module, bits: int, group_size: int = 64, mode: str = "affine"
) -> nn.QuantizedLinear:
    """Dequantize a linear/quantized-linear layer and re-quantize to target bit-width."""
    if isinstance(module, nn.QuantizedLinear):
        if (module.bits, module.group_size, module.mode) == (bits, group_size, mode):
            return module
        w = mx.dequantize(
            module.weight,
            module.scales,
            module.get("biases"),
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
        )
    elif isinstance(module, nn.Linear):
        w = module.weight
    else:
        raise TypeError(f"Unsupported module for re-quantization: {type(module)}")

    ql = nn.QuantizedLinear(
        w.shape[1], w.shape[0], bias=False, group_size=group_size, bits=bits, mode=mode
    )
    ql.weight, ql.scales, *biases = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
    ql.biases = biases[0] if biases else None
    return ql


def load_bundle(
    model_id_or_path: str | Path = DEFAULT_MODEL_REPO,
    runtime: Optional[RuntimeConfig] = None,
    template_override_path: Optional[Path] = None,
    load_vision: bool = False,
) -> LoadedBundle:
    t0 = time.perf_counter()
    runtime = runtime or RuntimeConfig()
    model_dir = resolve_model_dir(model_id_or_path)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    backend = get_backend(raw_cfg.get("model_type"))
    cfg = backend.parse_config(raw_cfg)

    raw_weights = _load_text_weights(model_dir)
    weight_keys = set(raw_weights.keys())

    model = backend.build_model(cfg, runtime=runtime)
    quant_cfg = getattr(cfg, "quantization", None) or getattr(cfg, "quantization_config", None)
    if quant_cfg:
        _apply_quantization_from_config(model, quant_cfg, weight_keys)

    remapped: dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        clean_k = backend.remap_weight_key(k)
        if clean_k is not None:
            remapped[clean_k] = v
    del raw_weights

    model.load_weights(list(remapped.items()), strict=True)
    del remapped

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        mx.eval(model.model.embed_tokens.parameters(), model.lm_head.parameters())
        for layer in model.model.layers:
            mx.eval(layer.parameters())
    mx.eval(model.parameters())

    if backend.name == "inkling2_loop" and runtime.dense_bits is not None and runtime.dense_bits < 16:
        for layer in model.model.layers:
            attn = layer.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "o_proj"):
                setattr(attn, name, _requantize_linear(getattr(attn, name), runtime.dense_bits))
            mx.eval(attn.parameters())
            mx.clear_cache()

    if runtime.head_bits is not None and runtime.head_bits < 16 and getattr(model, "lm_head", None) is not None:
        model.lm_head = _requantize_linear(model.lm_head, runtime.head_bits)
        mx.eval(model.lm_head.parameters())
        mx.clear_cache()

    if runtime.use_fused_kernels and kernels_available() and hasattr(model, "fuse"):
        model.fuse()

    mx.clear_cache()
    model.eval()

    vision_model: Optional[Inkling2VisionModel] = None
    vision_gb = 0.0
    if load_vision and getattr(cfg, "vision_config", None) is not None:
        raw_v = _load_vision_weights(model_dir)
        if raw_v:
            vision_model = Inkling2VisionModel(cfg.vision_config)
            if quant_cfg:
                _apply_vision_quantization(vision_model, quant_cfg, set(raw_v.keys()))
            remapped_v: dict[str, mx.array] = {}
            for k, v in raw_v.items():
                ck = k
                if ck.startswith("model.vision_tower."):
                    ck = ck[len("model.vision_tower.") :]
                elif ck.startswith("vision_tower."):
                    ck = ck[len("vision_tower.") :]
                if ck.startswith("merger.linear_1."):
                    ck = "proj_in." + ck[len("merger.linear_1.") :]
                elif ck.startswith("merger.linear_2."):
                    ck = "proj_out." + ck[len("merger.linear_2.") :]
                remapped_v[ck] = v
            del raw_v
            vision_model.load_weights(list(remapped_v.items()), strict=True)
            del remapped_v
            mx.eval(vision_model.parameters())
            vision_model.eval()
            mx.clear_cache()
            vision_gb = sum(v.nbytes for _, v in tree_flatten(vision_model.parameters())) / (1024**3)

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    template_path = template_override_path or (model_dir / "chat_template.jinja")
    if template_path.exists():
        chat_template = template_path.read_text(encoding="utf-8")
    else:
        tok_cfg_path = model_dir / "tokenizer_config.json"
        tok_cfg = (
            json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            if tok_cfg_path.exists()
            else {}
        )
        chat_template = tok_cfg.get("chat_template", "")
        fallback_path = get_settings().chat_template_path
        if not chat_template and fallback_path is not None and fallback_path.exists():
            chat_template = fallback_path.read_text(encoding="utf-8")

    load_time_s = time.perf_counter() - t0
    weights_gb = sum(v.nbytes for _, v in tree_flatten(model.parameters())) / (1024**3)

    return LoadedBundle(
        model=model,
        tokenizer=tokenizer,
        chat_template=chat_template,
        config=cfg,
        model_dir=model_dir,
        load_time_s=load_time_s,
        weights_gb=weights_gb,
        vision=vision_model,
        vision_gb=vision_gb,
        backend=backend,
    )
