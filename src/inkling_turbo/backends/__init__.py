# SPDX-License-Identifier: Apache-2.0
"""Pluggable model backends for Inkling-Turbo (Inkling-2-Mini, Qwen3/4 MoE, gpt-oss)."""

from __future__ import annotations

from typing import Any, Optional

from .base import BackendRegistry, KVGeometry, ModelBackend
from .gpt_oss import GptOssBackend, GptOssConfig, GptOssForCausalLM, HarmonyChannelParser
from .inkling2 import Inkling2LoopBackend
from .qwen3_moe import Qwen3MoEBackend, Qwen3MoEConfig, Qwen3MoEForCausalLM, ThinkTagChannelParser

DEFAULT_REGISTRY = BackendRegistry()
DEFAULT_REGISTRY.register(Inkling2LoopBackend())
DEFAULT_REGISTRY.register(Qwen3MoEBackend())
DEFAULT_REGISTRY.register(GptOssBackend())


def get_backend(model_type: Optional[str]) -> ModelBackend:
    """Resolve a Hugging Face `model_type` to a registered `ModelBackend`."""
    return DEFAULT_REGISTRY.resolve(model_type)


def list_backends() -> list[dict[str, Any]]:
    """Return metadata for all registered model backends."""
    return DEFAULT_REGISTRY.list_backends()


__all__ = [
    "BackendRegistry",
    "DEFAULT_REGISTRY",
    "GptOssBackend",
    "GptOssConfig",
    "GptOssForCausalLM",
    "HarmonyChannelParser",
    "Inkling2LoopBackend",
    "KVGeometry",
    "ModelBackend",
    "Qwen3MoEBackend",
    "Qwen3MoEConfig",
    "Qwen3MoEForCausalLM",
    "ThinkTagChannelParser",
    "get_backend",
    "list_backends",
]
