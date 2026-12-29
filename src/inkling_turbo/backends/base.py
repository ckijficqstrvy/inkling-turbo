# SPDX-License-Identifier: Apache-2.0
"""ModelBackend abstraction decoupling Inkling-Turbo's serving stack from Inkling-2-Mini."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from ..config import RuntimeConfig


@dataclass(frozen=True)
class KVGeometry:
    """Architecture-agnostic KV cache geometry for HybridPagedKVPool & budget sizing."""

    num_visits: int
    num_swa: int
    num_global: int
    num_kv_heads: int
    head_dim: int
    sliding_window: int
    has_short_conv: bool = False
    visit_is_sliding: tuple[bool, ...] = ()


class ModelBackend(ABC):
    """Plugin interface allowing Inkling-Turbo to host multiple Apple Silicon MoE/Hybrid architectures."""

    name: str = "base"
    supported_model_types: tuple[str, ...] = ()
    supports_reasoning_effort: bool = False
    supports_dflash2: bool = False

    @abstractmethod
    def parse_config(self, raw_cfg: dict[str, Any]) -> Any:
        """Parse Hugging Face `config.json` dict into a typed model config."""

    @abstractmethod
    def kv_geometry(self, cfg: Any) -> KVGeometry:
        """Describe sliding vs global KV cache geometry for pool allocation."""

    @abstractmethod
    def build_model(self, cfg: Any, runtime: RuntimeConfig) -> Any:
        """Instantiate the MLX `nn.Module` CausalLM model."""

    def remap_weight_key(self, key: str) -> Optional[str]:
        """Map raw safetensors key to module parameter path, or return None to skip."""
        return key

    @abstractmethod
    def make_channel_parser(self) -> Any:
        """Return a stateful streaming parser separating reasoning vs final content."""


class BackendRegistry:
    """Registry mapping Hugging Face `model_type` strings to `ModelBackend` instances."""

    def __init__(self) -> None:
        self._by_type: dict[str, ModelBackend] = {}
        self._by_name: dict[str, ModelBackend] = {}

    def register(self, backend: ModelBackend) -> None:
        self._by_name[backend.name] = backend
        for mt in backend.supported_model_types:
            self._by_type[mt.strip().lower()] = backend

    def resolve(self, model_type: Optional[str]) -> ModelBackend:
        key = str(model_type or "inkling2_loop").strip().lower()
        if key in self._by_type:
            return self._by_type[key]
        raise ValueError(
            f"Unsupported model_type={model_type!r}. Registered model_types: {sorted(self._by_type)}"
        )

    def get_by_name(self, name: str) -> ModelBackend:
        if name not in self._by_name:
            raise KeyError(f"Unknown backend {name!r}. Registered: {sorted(self._by_name)}")
        return self._by_name[name]

    def list_backends(self) -> list[dict[str, Any]]:
        return [
            {
                "name": b.name,
                "model_types": list(b.supported_model_types),
                "supports_reasoning_effort": b.supports_reasoning_effort,
                "supports_dflash2": b.supports_dflash2,
            }
            for b in self._by_name.values()
        ]
