# SPDX-License-Identifier: Apache-2.0
"""Native backend wrapping Inkling-2-Mini (`inkling2_loop`)."""

from __future__ import annotations

from typing import Any, Optional

from ..config import Inkling2Config, RuntimeConfig
from ..dialect import InklingChannelParser
from .base import KVGeometry, ModelBackend


class Inkling2LoopBackend(ModelBackend):
    name = "inkling2_loop"
    supported_model_types = ("inkling2_loop", "inkling2_loop_text")
    supports_reasoning_effort = True
    supports_dflash2 = True

    def parse_config(self, raw_cfg: dict[str, Any]) -> Inkling2Config:
        return Inkling2Config.from_dict(raw_cfg)

    def kv_geometry(self, cfg: Inkling2Config) -> KVGeometry:
        tc = cfg.text_config
        flags = tuple(tc.layer_is_sliding(idx) for idx in tc.layer_indices)
        n_swa = sum(1 for f in flags if f)
        return KVGeometry(
            num_visits=len(flags),
            num_swa=n_swa,
            num_global=len(flags) - n_swa,
            num_kv_heads=tc.num_key_value_heads,
            head_dim=tc.head_dim,
            sliding_window=tc.sliding_window_size,
            has_short_conv=True,
            visit_is_sliding=flags,
        )

    def build_model(self, cfg: Inkling2Config, runtime: RuntimeConfig) -> Any:
        from ..model import Inkling2LoopForCausalLM

        return Inkling2LoopForCausalLM(cfg.text_config, runtime=runtime)

    def remap_weight_key(self, key: str) -> Optional[str]:
        if key.startswith("vision_tower.") or key.startswith("model.vision_tower."):
            return None
        if key.startswith("language_model."):
            return key[len("language_model.") :]
        return key

    def make_channel_parser(self) -> InklingChannelParser:
        return InklingChannelParser()
