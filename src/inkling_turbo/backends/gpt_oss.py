# SPDX-License-Identifier: Apache-2.0
"""OpenAI gpt-oss (alternating SWA + Full Attention MoE) backend for Inkling-Turbo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.switch_layers import SwitchLinear

from ..config import RuntimeConfig
from ..kernels import (
    gather_qmm_grouped_b2,
    gather_qmv,
    grouped_b2_supported,
    kernels_available,
    pair_order,
    pair_order_and_chunks,
    verify_gather_supported,
)
from .base import KVGeometry, ModelBackend


@dataclass
class GptOssConfig:
    model_type: str = "gpt_oss"
    hidden_size: int = 2880
    num_hidden_layers: int = 24
    vocab_size: int = 201088
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 64
    intermediate_size: int = 2880
    num_local_experts: int = 32
    experts_per_tok: int = 4
    sliding_window: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 150000.0
    max_position_embeddings: int = 131072
    swiglu_limit: float = 7.0
    layer_types: Optional[list[str]] = None
    eos_token_id: int = 200002
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GptOssConfig":
        raw = dict(data)
        valid = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in valid}
        if "eos_token_id" in filtered and isinstance(filtered["eos_token_id"], list):
            filtered["eos_token_id"] = int(filtered["eos_token_id"][0])
        return cls(**filtered)

    def layer_is_sliding(self, index: int) -> bool:
        if self.layer_types is not None and index < len(self.layer_types):
            return self.layer_types[index] == "sliding_attention"
        return (index % 2) == 0


class HarmonyChannelParser:
    """Streaming parser for OpenAI gpt-oss Harmony format (`analysis` vs `final` channels)."""

    def __init__(self) -> None:
        self._channel = "final"
        self._in_header = False
        self._buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        self._buf += text
        events: list[tuple[str, str]] = []
        while self._buf:
            marker_idx = self._buf.find("<|")
            if marker_idx > 0:
                if not self._in_header:
                    events.append((self._channel, self._buf[:marker_idx]))
                self._buf = self._buf[marker_idx:]
            elif marker_idx < 0:
                if not self._in_header:
                    events.append((self._channel, self._buf))
                self._buf = ""
                break

            end_tag = self._buf.find("|>")
            if end_tag < 0:
                break
            tag = self._buf[: end_tag + 2]
            rest = self._buf[end_tag + 2 :]
            if tag == "<|channel|>":
                msg_idx = rest.find("<|message|>")
                if msg_idx < 0:
                    break
                ch_name = rest[:msg_idx].strip().lower()
                self._channel = "thinking" if ch_name in ("analysis", "commentary") else "final"
                self._in_header = False
                self._buf = rest[msg_idx + len("<|message|>") :]
            elif tag == "<|start|>":
                self._in_header = True
                self._buf = rest
            elif tag == "<|message|>":
                self._in_header = False
                self._buf = rest
            elif tag in ("<|end|>", "<|return|>"):
                self._in_header = False
                self._buf = rest
            else:
                if not self._in_header:
                    events.append((self._channel, tag))
                self._buf = rest
        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf or self._in_header:
            self._buf = ""
            return []
        out = [(self._channel, self._buf)]
        self._buf = ""
        return out


class GptOssAttention(nn.Module):
    def __init__(self, cfg: GptOssConfig, is_sliding: bool) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim**-0.5
        self.is_sliding = is_sliding
        self.sliding_window = cfg.sliding_window if is_sliding else None
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=True)
        self.sinks = mx.zeros((self.n_heads,))
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
        b, l, _ = x.shape
        q = self.q_proj(x).reshape(b, l, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, l, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, l, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        mask = "causal" if l > 1 else None
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=mask, sinks=self.sinks
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, l, -1))


class GptOssMoE(nn.Module):
    """gpt-oss clamped SwiGLU MoE utilizing Inkling-Turbo's affine Metal 4 verify/grouped kernels."""

    def __init__(self, cfg: GptOssConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_local_experts
        self.top_k = cfg.experts_per_tok
        self.limit = float(cfg.swiglu_limit)
        self.router = nn.Linear(cfg.hidden_size, cfg.num_local_experts, bias=True)
        self.gate_proj = SwitchLinear(cfg.hidden_size, cfg.intermediate_size, cfg.num_local_experts, bias=False)
        self.up_proj = SwitchLinear(cfg.hidden_size, cfg.intermediate_size, cfg.num_local_experts, bias=False)
        self.down_proj = SwitchLinear(cfg.intermediate_size, cfg.hidden_size, cfg.num_local_experts, bias=False)

    def _run_switch(self, lin: Any, x: mx.array, flat_idx: mx.array, pairs_per_row: int) -> mx.array:
        pairs = int(flat_idx.shape[0])
        if (
            pairs < 160
            and pairs <= 1024
            and kernels_available()
            and verify_gather_supported(lin, x.dtype)
        ):
            if pairs >= 48 and grouped_b2_supported(lin, x.dtype):
                order, starts, lens = pair_order_and_chunks(flat_idx, max_group=4)
                return gather_qmm_grouped_b2(lin, x, flat_idx, pairs_per_row, order, starts, lens)
            order = pair_order(flat_idx)
            return gather_qmv(lin, x, flat_idx, pairs_per_row, order)
        if pairs_per_row > 1:
            t_cnt = pairs // pairs_per_row
            xe = mx.expand_dims(x.reshape(t_cnt, -1), (-2, -3))
            return lin(xe, flat_idx.reshape(t_cnt, pairs_per_row), sorted_indices=False).reshape(pairs, -1)
        return lin(x[:, None, None, :], flat_idx[:, None], sorted_indices=False).reshape(pairs, -1)

    def __call__(self, x: mx.array) -> mx.array:
        b, l, h = x.shape
        tokens = b * l
        logits = self.router(x).astype(mx.float32)
        idx = mx.argpartition(-logits, kth=self.top_k - 1, axis=-1)[..., : self.top_k].astype(mx.uint32)
        top_logits = mx.take_along_axis(logits, idx, axis=-1)
        wts = mx.softmax(top_logits, axis=-1)

        flat_idx = idx.reshape(-1)
        x_flat = x.reshape(tokens, h)
        g = mx.minimum(self._run_switch(self.gate_proj, x_flat, flat_idx, self.top_k), self.limit)
        u = mx.clip(self._run_switch(self.up_proj, x_flat, flat_idx, self.top_k), -self.limit, self.limit)
        act = g * mx.sigmoid(1.702 * g) * (u + 1.0)
        out = self._run_switch(self.down_proj, act, flat_idx, 1).reshape(b, l, self.top_k, h)
        return mx.sum(out * wts[..., None].astype(out.dtype), axis=-2)


class GptOssDecoderLayer(nn.Module):
    def __init__(self, cfg: GptOssConfig, layer_idx: int) -> None:
        super().__init__()
        self.is_sliding = cfg.layer_is_sliding(layer_idx)
        self.self_attn = GptOssAttention(cfg, is_sliding=self.is_sliding)
        self.mlp = GptOssMoE(cfg)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(self, x: mx.array, cache: Any = None) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), cache=cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class GptOssForCausalLM(nn.Module):
    """Alternating SWA + Full Attention MoE CausalLM for gpt-oss checkpoints."""

    def __init__(self, config: GptOssConfig, runtime: Optional[RuntimeConfig] = None) -> None:
        super().__init__()
        self.config = config
        self.runtime = runtime or RuntimeConfig()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [GptOssDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def fuse(self) -> None:
        pass

    def make_cache(self) -> list[Any]:
        return [
            RotatingKVCache(max_size=self.config.sliding_window) if layer.is_sliding else KVCache()
            for layer in self.layers
        ]

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[list[Any]] = None,
        last_only: bool = True,
        runtime_override: Optional[RuntimeConfig] = None,
    ) -> mx.array:
        h = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            h = layer(h, cache=cache[i] if cache is not None else None)
        h = self.norm(h)
        if last_only:
            h = h[:, -1:]
        return self.lm_head(h).astype(mx.float32)


class GptOssBackend(ModelBackend):
    name = "gpt_oss"
    supported_model_types = ("gpt_oss",)
    supports_reasoning_effort = True
    supports_dflash2 = False

    def parse_config(self, raw_cfg: dict[str, Any]) -> GptOssConfig:
        return GptOssConfig.from_dict(raw_cfg)

    def kv_geometry(self, cfg: GptOssConfig) -> KVGeometry:
        flags = tuple(cfg.layer_is_sliding(i) for i in range(cfg.num_hidden_layers))
        n_swa = sum(1 for f in flags if f)
        return KVGeometry(
            num_visits=len(flags),
            num_swa=n_swa,
            num_global=len(flags) - n_swa,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            sliding_window=cfg.sliding_window,
            has_short_conv=False,
            visit_is_sliding=flags,
        )

    def build_model(self, cfg: GptOssConfig, runtime: RuntimeConfig) -> GptOssForCausalLM:
        return GptOssForCausalLM(cfg, runtime=runtime)

    def remap_weight_key(self, key: str) -> Optional[str]:
        if key.startswith("model."):
            return key[len("model.") :]
        return key

    def make_channel_parser(self) -> HarmonyChannelParser:
        return HarmonyChannelParser()
