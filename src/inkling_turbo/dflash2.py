# SPDX-License-Identifier: Apache-2.0
"""DFlash 2 parallel block-diffusion draft model for Inkling-2-Mini (MLX / Metal 4)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.rope_utils import initialize_rope

from .env import get_settings
from .kernels import kernels_available
from .kernels.draft import candidate_select_path_fused, vocab_top16_fused


_SETTINGS = get_settings()
DEFAULT_DFLASH2_REPO = _SETTINGS.dflash2_repo
LOCAL_DFLASH2_DIR = _SETTINGS.local_dflash2_dir


@dataclass
class DFlash2Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    block_size: int
    target_layer_ids: tuple[int, ...]
    num_target_layers: int
    mask_token_id: int = 200056
    rope_scaling: Optional[dict[str, Any]] = None
    layer_types: tuple[str, ...] = field(default_factory=tuple)
    sliding_window: Optional[int] = 2048
    final_logit_softcapping: Optional[float] = 30.0
    input_embedding_scale: float = 1.0
    output_multiplier: float = 1.0
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_top_k: int = 16
    selector_softcap_mode: str = "after_correction"
    is_causal: bool = False

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "DFlash2Config":
        dflash = cfg.get("dflash_config", {})
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling")
        n_layers = int(cfg["num_hidden_layers"])
        layer_types = tuple(cfg.get("layer_types") or ("sliding_attention",) * n_layers)
        return cls(
            hidden_size=int(cfg["hidden_size"]),
            num_hidden_layers=n_layers,
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg["head_dim"]),
            intermediate_size=int(cfg["intermediate_size"]),
            vocab_size=int(cfg["vocab_size"]),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(cfg.get("rope_theta", (rope or {}).get("rope_theta", 10000.0))),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 1048576)),
            block_size=int(dflash.get("block_size", 8)),
            target_layer_ids=tuple(int(x) for x in dflash["target_layer_ids"]),
            num_target_layers=int(cfg.get("num_target_layers", 48)),
            mask_token_id=int(dflash.get("mask_token_id", 200056)),
            rope_scaling=rope,
            layer_types=layer_types,
            sliding_window=cfg.get("sliding_window", 2048),
            final_logit_softcapping=dflash.get(
                "final_logit_softcapping", cfg.get("final_logit_softcapping", 30.0)
            ),
            input_embedding_scale=float(dflash.get("input_embedding_scale", 1.0)),
            output_multiplier=float(dflash.get("output_multiplier", 1.0)),
            conv_kernel_size=int(dflash.get("conv_kernel_size", 2)),
            conv_group_size=int(dflash.get("conv_group_size", 16)),
            selector_rank=int(dflash.get("selector_rank", 256)),
            selector_top_k=int(dflash.get("selector_top_k", 16)),
            selector_softcap_mode=str(
                dflash.get("selector_softcap_mode", "after_correction")
            ),
            is_causal=bool(cfg.get("is_causal", False)),
        )


@mx.compile
def _dyn_conv2_compiled(
    hidden: mx.array, dynamic: mx.array, base: mx.array, group_size: int
) -> mx.array:
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic = dynamic.reshape(batch, length, 2, groups, 1).astype(hidden.dtype)
    shifted = mx.concatenate((mx.zeros_like(blocks[:, :1]), blocks[:, :-1]), axis=1)
    k0 = base[0].reshape(1, 1, groups, group_size).astype(hidden.dtype)
    k1 = base[1].reshape(1, 1, groups, group_size).astype(hidden.dtype)
    out = (k0 + dynamic[:, :, 0]) * blocks + (k1 + dynamic[:, :, 1]) * shifted
    return out.reshape(hidden.shape)


@mx.compile
def _compiled_swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return nn.silu(gate) * up


def _grouped_dynamic_convolve(
    hidden: mx.array, dynamic: mx.array, base: mx.array, group_size: int
) -> mx.array:
    if base.shape[0] == 2:
        return _dyn_conv2_compiled(hidden, dynamic, base, group_size)
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
    output = mx.zeros_like(blocks)
    for offset in range(base.shape[0]):
        values = (
            blocks
            if offset == 0
            else mx.concatenate(
                (mx.zeros_like(blocks[:, :offset]), blocks[:, :-offset]), axis=1
            )
        )
        kernel = base[offset].reshape(1, 1, groups, group_size).astype(hidden.dtype)
        output = output + (kernel + dynamic[:, :, offset].astype(hidden.dtype)) * values
    return output.reshape(hidden.shape)


class GroupedDynamicCausalConv(nn.Module):
    """2-tap dynamic depthwise convolution wrapping each DFlash 2 sublayer."""

    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = mx.zeros((2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * groups, bias=False
        )

    def prepare(self, hidden: mx.array) -> tuple[mx.array, mx.array]:
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        out = _grouped_dynamic_convolve(
            hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size
        )
        return out, dynamic[..., 1, :, :]

    def finish(self, hidden: mx.array, dynamic: mx.array) -> mx.array:
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size
        )


def _merge_two_linears(a: nn.Module, b: nn.Module) -> nn.Module:
    """Concatenate two row-parallel Linear or QuantizedLinear projections along axis 0."""
    if isinstance(a, nn.QuantizedLinear) and isinstance(b, nn.QuantizedLinear):
        out = nn.QuantizedLinear(
            a.scales.shape[1] * a.group_size,
            a.scales.shape[0] + b.scales.shape[0],
            bias=False,
            group_size=a.group_size,
            bits=a.bits,
            mode=a.mode,
        )
        out.weight = mx.concatenate([a.weight, b.weight], axis=0)
        out.scales = mx.concatenate([a.scales, b.scales], axis=0)
        if a.get("biases") is not None and b.get("biases") is not None:
            out.biases = mx.concatenate([a.biases, b.biases], axis=0)
        return out
    out_linear = nn.Linear(
        a.weight.shape[1], a.weight.shape[0] + b.weight.shape[0], bias=False
    )
    out_linear.weight = mx.concatenate([a.weight, b.weight], axis=0)
    return out_linear


class DFlashMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.inter = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.fused = False

    def fuse(self) -> None:
        if self.fused:
            return
        self.gate_up_proj = _merge_two_linears(self.gate_proj, self.up_proj)
        delattr(self, "gate_proj")
        delattr(self, "up_proj")
        self.fused = True

    def __call__(self, x: mx.array) -> mx.array:
        if self.fused:
            gu = self.gate_up_proj(x)
            return self.down_proj(
                _compiled_swiglu(gu[..., : self.inter], gu[..., self.inter :])
            )
        return self.down_proj(_compiled_swiglu(self.gate_proj(x), self.up_proj(x)))


class DFlashAttention(nn.Module):
    def __init__(self, config: DFlash2Config, layer_idx: int) -> None:
        super().__init__()
        dim = config.hidden_size
        self.n_heads = n_heads = config.num_attention_heads
        self.n_kv_heads = n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.kv_dim = n_kv_heads * config.head_dim
        self.scale = config.head_dim**-0.5
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.is_causal = config.is_causal
        self.q_proj = nn.Linear(dim, n_heads * config.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * config.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.fused = False

    def fuse(self) -> None:
        if self.fused:
            return
        self.kv_proj = _merge_two_linears(self.k_proj, self.v_proj)
        delattr(self, "k_proj")
        delattr(self, "v_proj")
        self.fused = True

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any = None,
        ctx_offset: int = 0,
    ) -> mx.array:
        b, length, _ = x.shape
        ctx_tokens = x_ctx.shape[1]
        if self.is_sliding and self.sliding_window is not None:
            keep_ctx = self.sliding_window - 1
            if ctx_tokens > keep_ctx:
                skip = ctx_tokens - keep_ctx
                x_ctx = x_ctx[:, skip:]
                ctx_tokens = x_ctx.shape[1]
                if cache is not None:
                    cache.offset += skip

        queries = self.q_norm(
            self.q_proj(x).reshape(b, length, self.n_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)

        if self.fused:
            kv_cat = self.kv_proj(mx.concatenate([x_ctx, x], axis=1))
            k_cat = self.k_norm(
                kv_cat[..., : self.kv_dim].reshape(
                    b, ctx_tokens + length, self.n_kv_heads, self.head_dim
                )
            ).transpose(0, 2, 1, 3)
            v_cat = (
                kv_cat[..., self.kv_dim :]
                .reshape(b, ctx_tokens + length, self.n_kv_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            ctx_keys = k_cat[:, :, :ctx_tokens, :]
            prop_keys = k_cat[:, :, ctx_tokens:, :]
            ctx_values = v_cat[:, :, :ctx_tokens, :]
            prop_values = v_cat[:, :, ctx_tokens:, :]
        else:
            ctx_keys = self.k_norm(
                self.k_proj(x_ctx).reshape(b, ctx_tokens, self.n_kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            ctx_values = self.v_proj(x_ctx).reshape(
                b, ctx_tokens, self.n_kv_heads, self.head_dim
            ).transpose(0, 2, 1, 3)

            prop_keys = self.k_norm(
                self.k_proj(x).reshape(b, length, self.n_kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            prop_values = self.v_proj(x).reshape(
                b, length, self.n_kv_heads, self.head_dim
            ).transpose(0, 2, 1, 3)

        base_offset = cache.offset if cache is not None else ctx_offset
        queries = rope(queries, offset=base_offset + ctx_tokens)
        ctx_keys = rope(ctx_keys, offset=base_offset)
        prop_keys = rope(prop_keys, offset=base_offset + ctx_tokens)

        if cache is not None:
            keys, values = cache.update_and_fetch(ctx_keys, ctx_values)
        else:
            keys, values = ctx_keys, ctx_values
        ctx_len = keys.shape[2]
        keys = mx.concatenate([keys, prop_keys], axis=2)
        values = mx.concatenate([values, prop_values], axis=2)

        if self.is_sliding and self.sliding_window is not None:
            query_pos = ctx_len + mx.arange(length)[:, None]
            key_pos = mx.arange(ctx_len + length)[None]
            context = (key_pos < ctx_len) & (query_pos - key_pos < self.sliding_window)
            block = key_pos >= ctx_len
            if self.is_causal:
                block = block & (key_pos <= query_pos)
            mask = context | block
        elif self.is_causal:
            q_pos = ctx_len + mx.arange(length)[:, None]
            k_pos = mx.arange(ctx_len + length)[None]
            mask = k_pos <= q_pos
        else:
            mask = None

        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, length, -1))


class DFlash2DecoderLayer(nn.Module):
    def __init__(self, config: DFlash2Config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = DFlashAttention(config, layer_idx)
        self.mlp = DFlashMLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attention_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )
        self.mlp_conv = GroupedDynamicCausalConv(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )

    def __call__(
        self,
        x: mx.array,
        x_ctx: mx.array,
        rope: Any,
        cache: Any = None,
        ctx_offset: int = 0,
    ) -> mx.array:
        residual = x
        h, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        x = residual + self.attention_conv.finish(
            self.self_attn(h, x_ctx, rope, cache, ctx_offset=ctx_offset), kernel
        )
        residual = x
        h, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return residual + self.mlp_conv.finish(self.mlp(h), kernel)


class CandidateSelector(nn.Module):
    """Low-rank bilinear transition path selector over top-K unary candidates."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        selector_rank: int,
        top_k: int,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.top_k = top_k
        self.predecessor_codebook = nn.Embedding(vocab_size, selector_rank)
        self.successor_codebook = nn.Embedding(vocab_size, selector_rank)
        self.hidden_projection = nn.Linear(hidden_size, selector_rank, bias=False)

    def select(
        self,
        hidden: mx.array,
        raw_logits: mx.array,
        anchor_ids: mx.array,
        temperature: float,
        post_softcap: Optional[float] = 30.0,
        softcap_mode: str = "after_correction",
        valid_vocab_size: Optional[int] = None,
        return_greedy_probs: bool = False,
        shortlist_ids: Optional[mx.array] = None,
    ) -> tuple[mx.array, mx.array, Optional[mx.array]]:
        if shortlist_ids is not None:
            vocab_lim = min(raw_logits.shape[-1], int(shortlist_ids.shape[0]))
        else:
            vocab_lim = min(
                raw_logits.shape[-1],
                self.vocab_size,
                valid_vocab_size if valid_vocab_size is not None else raw_logits.shape[-1],
            )
        # For T > 0 sampling, widen selector_top_k to 32 for higher lossless acceptance rate;
        # for greedy T == 0, keep ultra-fast fused Metal vocab_top16_fused!
        eff_top_k = max(self.top_k, 32) if temperature > 0.0 else self.top_k

        if (
            raw_logits.shape[0] == 1
            and eff_top_k == 16
            and self.predecessor_codebook.weight.shape[1] == 256
            and vocab_lim >= 512
            and kernels_available()
        ):
            unary, candidates = vocab_top16_fused(raw_logits, vocab_lim)
            if shortlist_ids is not None:
                candidates = shortlist_ids[candidates]
            if softcap_mode == "before_correction" and post_softcap:
                unary = mx.tanh(unary / post_softcap) * post_softcap
            h_proj = self.hidden_projection(hidden).astype(mx.float32)
            path, q_out = candidate_select_path_fused(
                candidates,
                unary,
                h_proj,
                self.predecessor_codebook.weight,
                self.successor_codebook.weight,
                anchor_ids,
                temperature,
                softcap=post_softcap,
                softcap_after=(softcap_mode == "after_correction"),
                return_greedy_probs=return_greedy_probs,
            )
            return path, candidates, q_out

        unary_logits = raw_logits[..., :vocab_lim].astype(mx.float32)
        if softcap_mode == "before_correction" and post_softcap:
            unary_logits = mx.tanh(unary_logits / post_softcap) * post_softcap

        top_k = min(eff_top_k, vocab_lim)
        local_cands = mx.argpartition(unary_logits, -top_k, axis=-1)[..., -top_k:]
        unary = mx.take_along_axis(unary_logits, local_cands, axis=-1)
        candidates = shortlist_ids[local_cands] if shortlist_ids is not None else local_cands
        h_proj = self.hidden_projection(hidden).astype(mx.float32)

        predecessor = anchor_ids
        path: list[mx.array] = []
        q_rows: list[mx.array] = []
        for pos in range(hidden.shape[1]):
            edges = mx.sum(
                self.predecessor_codebook(predecessor)[:, None].astype(mx.float32)
                * h_proj[:, pos, None]
                * self.successor_codebook(candidates[:, pos]).astype(mx.float32),
                axis=-1,
            )
            scores = unary[:, pos] + edges
            if softcap_mode == "after_correction" and post_softcap:
                scores = mx.tanh(scores / post_softcap) * post_softcap
            if temperature > 0.0:
                q = mx.softmax(scores / temperature, axis=-1)
                selected = mx.random.categorical(mx.log(mx.maximum(q, 1e-30)))
                q_rows.append(q)
            else:
                selected = mx.argmax(scores, axis=-1)
                if return_greedy_probs:
                    q_rows.append(mx.softmax(scores, axis=-1))
            predecessor = mx.take_along_axis(
                candidates[:, pos], selected[:, None], axis=-1
            )[:, 0]
            path.append(predecessor)

        return (
            mx.stack(path, axis=1),
            candidates,
            mx.stack(q_rows, axis=1) if q_rows else None,
        )


class DFlash2DraftModel(nn.Module):
    """5-layer DFlash 2 parallel block-diffusion drafter bound to Inkling-2-Mini."""

    def __init__(self, config: DFlash2Config, codebook_vocab: int) -> None:
        super().__init__()
        self.config = config
        concat_dim = len(config.target_layer_ids) * config.hidden_size
        self.fc = nn.Linear(concat_dim, config.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [
            DFlash2DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.candidate_selector = CandidateSelector(
            config.hidden_size,
            codebook_vocab,
            config.selector_rank,
            config.selector_top_k,
        )
        self.rope = initialize_rope(
            dims=config.head_dim,
            base=config.rope_theta,
            traditional=False,
            scaling_config=config.rope_scaling,
            max_position_embeddings=config.max_position_embeddings,
        )
        self.embed_fn: Optional[Callable[[mx.array], mx.array]] = None
        self.lm_head: Optional[nn.Module] = None
        self.head_dtype: mx.Dtype = mx.bfloat16
        self.valid_vocab_size: Optional[int] = codebook_vocab
        self._draft_head_cache: dict[tuple[int, int, int], nn.Module] = {}
        self.shortlist_ids: Optional[mx.array] = None

    def apply_shortlist(
        self,
        tokenizer: Any,
        *,
        target_size: int = 49152,
        lm_head: Optional[nn.Module] = None,
        shortlist_path: Optional[str | Path] = None,
    ) -> int:
        """Enable lossless bilingual shortlist (prefers empirical `.npy` bundled with checkpoint)."""
        if target_size <= 0 or target_size >= self.candidate_selector.vocab_size:
            self.shortlist_ids = None
            return self.candidate_selector.vocab_size
        from .shortlist import build_bilingual_shortlist, slice_lm_head_for_shortlist
        import numpy as np

        ids_np = None
        cand_path = Path(shortlist_path) if shortlist_path is not None else getattr(self, "_bundled_shortlist_path", None)
        if cand_path is not None and Path(cand_path).exists():
            loaded = np.load(str(cand_path)).astype(np.int32)
            if 1024 <= loaded.shape[0] < self.candidate_selector.vocab_size:
                ids_np = loaded
        if ids_np is None:
            ids_np = build_bilingual_shortlist(
                tokenizer, self.candidate_selector.vocab_size, target_size=int(target_size)
            )
        self.shortlist_ids = mx.array(ids_np, dtype=mx.int32)
        mx.eval(self.shortlist_ids)
        if lm_head is not None:
            self.lm_head = slice_lm_head_for_shortlist(lm_head, self.shortlist_ids)
        return int(self.shortlist_ids.shape[0])

    def bind(
        self, target_model: Any, draft_head_bits: Optional[int] = None
    ) -> "DFlash2DraftModel":
        self.embed_fn = target_model.model.embed
        self.head_dtype = target_model.model.embed_norm.weight.dtype
        target_head = target_model.lm_head
        target_bits = getattr(target_head, "bits", None)
        sl_size = int(self.shortlist_ids.shape[0]) if self.shortlist_ids is not None else 0
        eff_bits = int(draft_head_bits) if (draft_head_bits is not None and draft_head_bits > 0) else 0

        cache_key = (id(target_head), eff_bits, sl_size)
        cached = self._draft_head_cache.get(cache_key)
        if cached is not None:
            self.lm_head = cached
        else:
            head_mod = target_head
            if eff_bits > 0 and eff_bits != target_bits:
                from .loader import _requantize_linear

                head_mod = _requantize_linear(target_head, bits=eff_bits, group_size=64)
                mx.eval(head_mod.parameters())
            if self.shortlist_ids is not None:
                from .shortlist import slice_lm_head_for_shortlist

                head_mod = slice_lm_head_for_shortlist(head_mod, self.shortlist_ids)
            if head_mod is not target_head:
                self._draft_head_cache[cache_key] = head_mod
            self.lm_head = head_mod

        unpadded = target_model.config.unpadded_vocab_size or target_model.config.vocab_size
        self.valid_vocab_size = min(self.candidate_selector.vocab_size, int(unpadded))
        return self

    def fuse(self) -> "DFlash2DraftModel":
        for layer in self.layers:
            layer.self_attn.fuse()
            layer.mlp.fuse()
        return self

    def make_cache(self) -> list[Any]:
        caches: list[Any] = []
        for layer_type in self.config.layer_types:
            if layer_type == "sliding_attention":
                if self.config.sliding_window is None:
                    raise ValueError("DFlash2Config sliding_window missing")
                caches.append(
                    RotatingKVCache(max_size=self.config.sliding_window - 1, keep=0)
                )
            else:
                caches.append(KVCache())
        return caches

    def hidden_states(
        self,
        inputs: mx.array,
        target_hidden: mx.array,
        cache: Optional[list[Any]] = None,
        logits_start: int = 1,
        ctx_offset: int = 0,
    ) -> mx.array:
        if self.embed_fn is None:
            raise RuntimeError("DFlash2DraftModel.bind(target_model) must be called first")
        h = self.embed_fn(inputs)
        if self.config.input_embedding_scale != 1.0:
            h = h * self.config.input_embedding_scale
        h_ctx = self.hidden_norm(self.fc(target_hidden.astype(h.dtype)))
        layer_caches = cache if cache is not None else [None] * len(self.layers)
        for layer, c in zip(self.layers, layer_caches):
            h = layer(h, h_ctx, self.rope, c, ctx_offset=ctx_offset)
        if logits_start:
            h = h[:, logits_start:]
        return self.norm(h)

    def propose(
        self,
        inputs: mx.array,
        target_hidden: mx.array,
        cache: list[Any],
        temperature: float,
        logits_start: int = 1,
        return_greedy_probs: bool = False,
    ) -> tuple[mx.array, mx.array, Optional[mx.array]]:
        if self.lm_head is None:
            raise RuntimeError("DFlash2DraftModel.bind(target_model) must be called first")
        hidden = self.hidden_states(inputs, target_hidden, cache, logits_start)
        if isinstance(self.lm_head, nn.QuantizedLinear):
            h_in = hidden.astype(self.head_dtype)
        else:
            h_in = hidden.astype(self.head_dtype).astype(mx.float32)
        raw_logits = self.lm_head(h_in)
        if self.config.output_multiplier != 1.0:
            raw_logits = raw_logits * self.config.output_multiplier
        return self.candidate_selector.select(
            hidden,
            raw_logits,
            inputs[:, 0],
            temperature,
            post_softcap=self.config.final_logit_softcapping,
            softcap_mode=self.config.selector_softcap_mode,
            valid_vocab_size=self.valid_vocab_size,
            return_greedy_probs=return_greedy_probs,
            shortlist_ids=self.shortlist_ids,
        )

    def propose_tree(
        self,
        anchor_token: int,
        target_hidden: mx.array,
        cache: list[Any],
        temperature: float,
        *,
        max_nodes: int = 8,
        branch_conf_thresh: float = 0.72,
        min_alt_prob: float = 0.15,
    ):
        """Propose a compact L<=max_nodes Top-2 branching SpeculativeTree from DFlash 2."""
        from .tree_spec import build_speculative_tree

        bs = max(2, min(int(max_nodes), int(self.config.block_size)))
        mask_id = int(self.config.mask_token_id)
        block = mx.array([[int(anchor_token)] + [mask_id] * (bs - 1)], dtype=mx.int32)
        _, indices, probs = self.propose(
            block,
            target_hidden,
            cache,
            temperature,
            logits_start=1,
            return_greedy_probs=True,
        )
        assert probs is not None
        return build_speculative_tree(
            int(anchor_token),
            indices,
            probs,
            max_nodes=max_nodes,
            branch_conf_thresh=branch_conf_thresh,
            min_alt_prob=min_alt_prob,
        )


def trim_draft_cache(cache: list[Any], num_tokens: int) -> None:
    if num_tokens <= 0:
        return
    for c in cache:
        n = min(getattr(c, "offset", num_tokens), num_tokens)
        if n <= 0:
            continue
        if isinstance(c, RotatingKVCache) and c.keys is not None:
            c.keys = c._temporal_order(c.keys)
            c.values = c._temporal_order(c.values)
            c.keys = c.keys[..., :-n, :]
            c.values = c.values[..., :-n, :]
            c.offset -= n
            c._idx = c.keys.shape[2]
        elif hasattr(c, "trim"):
            c.trim(n)


def resolve_dflash2_dir(draft_id: Optional[str | Path] = None) -> Path:
    settings = get_settings()
    target_repo = settings.dflash2_repo or DEFAULT_DFLASH2_REPO
    resolved_id = target_repo if draft_id is None else draft_id
    path = Path(resolved_id)
    if path.exists():
        return path
    local_dflash2_dir = settings.local_dflash2_dir
    if (
        str(resolved_id) == target_repo
        and (local_dflash2_dir / "model.safetensors").exists()
        and (local_dflash2_dir / "config.json").exists()
    ):
        return local_dflash2_dir
    if str(resolved_id) == target_repo:
        os.environ.setdefault("HF_HUB_DISABLE_XET", settings.hf_hub_disable_xet)
        local_dflash2_dir.mkdir(parents=True, exist_ok=True)
        local_dir = snapshot_download(
            str(resolved_id),
            local_dir=str(local_dflash2_dir),
            allow_patterns=["config.json", "model.safetensors", "*.json"],
        )
        return Path(local_dir)
    return Path(
        snapshot_download(
            str(resolved_id),
            allow_patterns=["config.json", "model.safetensors", "*.json"],
        )
    )


def load_dflash2_draft(
    draft_id: str | Path = DEFAULT_DFLASH2_REPO,
    draft_bits: Optional[int] = 4,
    fuse: bool = True,
) -> tuple[DFlash2DraftModel, float, float]:
    """Load incoai/Inkling-2-Mini-DFlash2, optionally quantizing dense trunk linears."""
    t0 = time.perf_counter()
    path = resolve_dflash2_dir(draft_id)
    raw_cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    config = DFlash2Config.from_dict(raw_cfg)

    weights = {
        k.removeprefix("model."): v
        for f in sorted(path.glob("*.safetensors"))
        for k, v in mx.load(str(f)).items()
    }
    for name in ("predecessor_codebook", "successor_codebook"):
        key = f"candidate_selector.{name}"
        if key in weights and f"{key}.weight" not in weights:
            weights[f"{key}.weight"] = weights.pop(key)

    codebook_vocab = int(weights["candidate_selector.predecessor_codebook.weight"].shape[0])
    draft = DFlash2DraftModel(config, codebook_vocab=codebook_vocab)
    sl_cand = path / "shortlist_empirical.npy"
    if sl_cand.exists():
        draft._bundled_shortlist_path = sl_cand
    draft.eval()
    draft.load_weights(list(weights.items()))

    if draft_bits is not None:
        quant_suffixes = (
            "fc",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )

        def draft_predicate(mod_path: str, mod: nn.Module) -> bool:
            return isinstance(mod, nn.Linear) and mod_path.endswith(quant_suffixes)

        nn.quantize(
            draft,
            group_size=64,
            bits=draft_bits,
            mode="affine",
            class_predicate=draft_predicate,
        )

    if fuse:
        draft.fuse()

    from mlx.utils import tree_flatten

    flat = [v for _, v in tree_flatten(draft.parameters()) if isinstance(v, mx.array)]
    mx.eval(flat)
    size_gib = sum(v.nbytes for v in flat) / (1024**3)
    dt = time.perf_counter() - t0
    return draft, dt, size_gib
