# SPDX-License-Identifier: Apache-2.0
"""Qwen3 / Qwen3.5 / Qwen4 fine-grained MoE backend reusing Inkling-Turbo's Metal 4 MoE kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear

from ..config import RuntimeConfig
from ..kernels import (
    gather_qmm_grouped_b2,
    gather_qmv,
    grouped_b2_supported,
    kernels_available,
    pair_order,
    pair_order_and_chunks,
    sort_routes,
    sorted_gather_qmm_nax,
    verify_gather_supported,
)
from ..kernels.attention import nax_available
from .base import KVGeometry, ModelBackend


@dataclass
class Qwen3MoEConfig:
    model_type: str = "qwen3_moe"
    hidden_size: int = 2048
    num_hidden_layers: int = 48
    vocab_size: int = 151936
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 262144
    moe_intermediate_size: int = 768
    intermediate_size: int = 6144
    num_experts: int = 128
    num_experts_per_tok: int = 8
    decoder_sparse_step: int = 1
    norm_topk_prob: bool = True
    tie_word_embeddings: bool = False
    eos_token_id: int = 151645
    quantization: Optional[dict[str, Any]] = None
    quantization_config: Optional[dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Qwen3MoEConfig":
        raw = dict(data.get("text_config", data))
        valid = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in valid}
        if "eos_token_id" in filtered and isinstance(filtered["eos_token_id"], list):
            filtered["eos_token_id"] = int(filtered["eos_token_id"][0])
        if "quantization" in data and "quantization" not in filtered:
            filtered["quantization"] = data["quantization"]
        if "quantization_config" in data and "quantization_config" not in filtered:
            filtered["quantization_config"] = data["quantization_config"]
        return cls(**filtered)


class ThinkTagChannelParser:
    """Streaming parser splitting `<think>...</think>` blocks from final assistant content."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        if not text:
            return []
        self._buf += text
        events: list[tuple[str, str]] = []
        while self._buf:
            if not self._in_think:
                idx = self._buf.find("<think>")
                if idx >= 0:
                    if idx > 0:
                        events.append(("final", self._buf[:idx]))
                    self._buf = self._buf[idx + len("<think>") :]
                    self._in_think = True
                else:
                    keep = min(len(self._buf), len("<think>") - 1)
                    if "<" in self._buf[-keep:]:
                        emit = self._buf[:-keep]
                        self._buf = self._buf[-keep:]
                    else:
                        emit = self._buf
                        self._buf = ""
                    if emit:
                        events.append(("final", emit))
                    break
            else:
                idx = self._buf.find("</think>")
                if idx >= 0:
                    if idx > 0:
                        events.append(("thinking", self._buf[:idx]))
                    self._buf = self._buf[idx + len("</think>") :]
                    self._in_think = False
                else:
                    keep = min(len(self._buf), len("</think>") - 1)
                    if "<" in self._buf[-keep:]:
                        emit = self._buf[:-keep]
                        self._buf = self._buf[-keep:]
                    else:
                        emit = self._buf
                        self._buf = ""
                    if emit:
                        events.append(("thinking", emit))
                    break
        return events

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        kind = "thinking" if self._in_think else "final"
        out = [(kind, self._buf)]
        self._buf = ""
        return out


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: Qwen3MoEConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim**-0.5
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)

    def __call__(self, x: mx.array, cache: Optional[KVCache] = None) -> mx.array:
        b, l, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, l, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, l, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, l, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        mask = "causal" if l > 1 else None
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, l, -1))


class Qwen3SparseMoE(nn.Module):
    """Fine-grained softmax MoE accelerating quantized SwitchLinear via Inkling-Turbo Metal 4 kernels."""

    def __init__(self, cfg: Qwen3MoEConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        self.gate_proj = SwitchLinear(cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, bias=False)
        self.up_proj = SwitchLinear(cfg.hidden_size, cfg.moe_intermediate_size, cfg.num_experts, bias=False)
        self.down_proj = SwitchLinear(cfg.moe_intermediate_size, cfg.hidden_size, cfg.num_experts, bias=False)

    def _run_switch(self, lin: Any, x: mx.array, flat_idx: mx.array, pairs_per_row: int) -> mx.array:
        pairs = int(flat_idx.shape[0])
        if (
            pairs < (160 if nax_available() else 4 * self.num_experts)
            and pairs <= 1024
            and kernels_available()
            and verify_gather_supported(lin, x.dtype)
        ):
            if pairs >= 48 and grouped_b2_supported(lin, x.dtype):
                order, starts, lens = pair_order_and_chunks(flat_idx, max_group=4)
                return gather_qmm_grouped_b2(lin, x, flat_idx, pairs_per_row, order, starts, lens)
            order = pair_order(flat_idx)
            return gather_qmv(lin, x, flat_idx, pairs_per_row, order)
        if (
            pairs >= 160
            and kernels_available()
            and isinstance(lin, QuantizedSwitchLinear)
            and getattr(lin, "mode", "affine") == "affine"
        ):
            idx_2d = flat_idx.reshape(pairs // pairs_per_row, pairs_per_row)
            xe = mx.expand_dims(x[None, :, :], (-2, -3)) if pairs_per_row > 1 else x[:, None, None, :]
            if pairs_per_row > 1:
                x_tok, row_map, idx_s, inv = sort_routes(xe, idx_2d[None, :, :])
                y_s = sorted_gather_qmm_nax(
                    x_tok, lin.weight, lin.scales, lin.biases, idx_s,
                    group_size=lin.group_size, bits=lin.bits, row_map=row_map,
                )
                if y_s is not None:
                    return y_s.reshape(pairs, -1)[inv]
        if pairs_per_row > 1:
            t_cnt = pairs // pairs_per_row
            xe = mx.expand_dims(x.reshape(t_cnt, -1), (-2, -3))
            return lin(xe, flat_idx.reshape(t_cnt, pairs_per_row), sorted_indices=False).reshape(pairs, -1)
        return lin(x[:, None, None, :], flat_idx[:, None], sorted_indices=False).reshape(pairs, -1)

    def __call__(self, x: mx.array, top_k_override: Optional[int] = None) -> mx.array:
        b, l, h = x.shape
        tokens = b * l
        eff_k = int(top_k_override) if top_k_override is not None else self.top_k
        logits = self.gate(x).astype(mx.float32)
        probs = mx.softmax(logits, axis=-1)
        idx = mx.argpartition(-probs, kth=eff_k - 1, axis=-1)[..., :eff_k].astype(mx.uint32)
        wts = mx.take_along_axis(probs, idx, axis=-1)
        if self.norm_topk_prob:
            wts = wts / mx.maximum(mx.sum(wts, axis=-1, keepdims=True), 1e-20)

        flat_idx = idx.reshape(-1)
        x_flat = x.reshape(tokens, h)
        g = self._run_switch(self.gate_proj, x_flat, flat_idx, eff_k)
        u = self._run_switch(self.up_proj, x_flat, flat_idx, eff_k)
        act = nn.silu(g) * u
        out = self._run_switch(self.down_proj, act, flat_idx, 1)
        out = out.reshape(b, l, eff_k, h)
        return mx.sum(out * wts[..., None].astype(out.dtype), axis=-2)


class Qwen3MoEDecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3MoEConfig) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(cfg)
        self.mlp = Qwen3SparseMoE(cfg)
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[KVCache] = None,
        top_k_override: Optional[int] = None,
    ) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), cache=cache)
        x = x + self.mlp(self.post_attention_layernorm(x), top_k_override=top_k_override)
        return x


class Qwen3MoEForCausalLM(nn.Module):
    """MLX Qwen3/Qwen4 MoE CausalLM sharing Inkling-Turbo's runtime & kernel interface."""

    def __init__(self, config: Qwen3MoEConfig, runtime: Optional[RuntimeConfig] = None) -> None:
        super().__init__()
        self.config = config
        self.runtime = runtime or RuntimeConfig()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [Qwen3MoEDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = None if config.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def fuse(self) -> None:
        pass

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in range(len(self.layers))]

    def __call__(
        self,
        input_ids: mx.array,
        cache: Optional[list[KVCache]] = None,
        last_only: bool = True,
        runtime_override: Optional[RuntimeConfig] = None,
    ) -> mx.array:
        eff_rt = runtime_override if runtime_override is not None else self.runtime
        top_k_ov = eff_rt.moe_top_k if eff_rt.moe_top_k != self.config.num_experts_per_tok else None
        h = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            h = layer(h, cache=cache[i] if cache is not None else None, top_k_override=top_k_ov)
        h = self.norm(h)
        if last_only:
            h = h[:, -1:]
        if self.lm_head is not None:
            return self.lm_head(h).astype(mx.float32)
        return self.embed_tokens.as_linear(h).astype(mx.float32)


class Qwen3MoEBackend(ModelBackend):
    name = "qwen3_moe"
    supported_model_types = ("qwen3_moe", "qwen3_5_moe", "qwen4_moe")
    supports_reasoning_effort = True
    supports_dflash2 = False

    def parse_config(self, raw_cfg: dict[str, Any]) -> Qwen3MoEConfig:
        return Qwen3MoEConfig.from_dict(raw_cfg)

    def kv_geometry(self, cfg: Qwen3MoEConfig) -> KVGeometry:
        n = cfg.num_hidden_layers
        return KVGeometry(
            num_visits=n,
            num_swa=0,
            num_global=n,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            sliding_window=0,
            has_short_conv=False,
            visit_is_sliding=(False,) * n,
        )

    def build_model(self, cfg: Qwen3MoEConfig, runtime: RuntimeConfig) -> Qwen3MoEForCausalLM:
        return Qwen3MoEForCausalLM(cfg, runtime=runtime)

    def remap_weight_key(self, key: str) -> Optional[str]:
        if key.startswith("model."):
            return key[len("model.") :]
        return key

    def make_channel_parser(self) -> ThinkTagChannelParser:
        return ThinkTagChannelParser()
