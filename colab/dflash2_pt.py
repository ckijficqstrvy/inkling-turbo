# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch / CUDA mirror of DFlash 2 parallel block-diffusion drafter for Inkling-2-Mini.

Matches ``src/inkling_turbo/dflash2.py`` architecture and ``incoai/Inkling-2-Mini-DFlash2``
checkpoint keys/shapes 1-to-1 so BF16 checkpoints saved from Colab drop directly into MLX.
"""

from __future__ import annotations

import inspect
import json
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

def _sdpa_supports_enable_gqa() -> bool:
    try:
        return "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
    except (ValueError, TypeError):
        parts = torch.__version__.split("+")[0].split(".")
        major = int(parts[0])
        minor = int("".join(ch for ch in parts[1] if ch.isdigit()) or 0)
        return (major, minor) >= (2, 5)


_SDPA_HAS_ENABLE_GQA = _sdpa_supports_enable_gqa()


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


class RMSNormPT(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight.to(x.dtype)


class RotaryEmbeddingPT(nn.Module):
    """Split-half RoPE matching MLX ``initialize_rope(..., traditional=False)``."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        # x: [B, H, L, D]
        length = x.shape[2]
        pos = torch.arange(offset, offset + length, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(x.device))
        emb = torch.cat([freqs, freqs], dim=-1)  # [L, D]
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        xf = x.float()
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return (xf * cos + rot * sin).to(x.dtype)


def _grouped_dynamic_convolve(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.reshape(batch, length, groups, group_size)
    dynamic_b = dynamic.reshape(batch, length, base.shape[0], groups, 1).to(hidden.dtype)
    output = torch.zeros_like(blocks)
    for offset in range(base.shape[0]):
        if offset == 0:
            values = blocks
        else:
            values = torch.cat(
                [torch.zeros_like(blocks[:, :offset]), blocks[:, :-offset]], dim=1
            )
        kernel = base[offset].reshape(1, 1, groups, group_size).to(hidden.dtype)
        output = output + (kernel + dynamic_b[:, :, offset]) * values
    return output.reshape(batch, length, hidden_size)


class GroupedDynamicCausalConvPT(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, group_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * groups, bias=False
        )

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        out = _grouped_dynamic_convolve(
            hidden, dynamic[..., 0, :, :], self.base_kernel[0], self.group_size
        )
        return out, dynamic[..., 1, :, :]

    def finish(self, hidden: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        return _grouped_dynamic_convolve(
            hidden, dynamic, self.base_kernel[1], self.group_size
        )


class DFlashMLPPT(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlashAttentionPT(nn.Module):
    def __init__(self, config: DFlash2Config, layer_idx: int) -> None:
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = config.head_dim**-0.5
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_sliding else None
        self.is_causal = config.is_causal
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = RMSNormPT(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNormPT(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        x_ctx: torch.Tensor,
        rope: RotaryEmbeddingPT,
        ctx_offset: int = 0,
        ctx_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, length, _ = x.shape
        ctx_tokens = x_ctx.shape[1]
        if self.is_sliding and self.sliding_window is not None:
            keep_ctx = self.sliding_window - 1
            if ctx_tokens > keep_ctx:
                skip = ctx_tokens - keep_ctx
                x_ctx = x_ctx[:, skip:]
                if ctx_valid_mask is not None:
                    ctx_valid_mask = ctx_valid_mask[:, skip:]
                ctx_tokens = x_ctx.shape[1]

        queries = (
            self.q_norm(self.q_proj(x).reshape(b, length, self.n_heads, self.head_dim))
            .transpose(1, 2)
        )
        ctx_keys = (
            self.k_norm(
                self.k_proj(x_ctx).reshape(b, ctx_tokens, self.n_kv_heads, self.head_dim)
            )
            .transpose(1, 2)
        )
        ctx_values = self.v_proj(x_ctx).reshape(
            b, ctx_tokens, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        prop_keys = (
            self.k_norm(
                self.k_proj(x).reshape(b, length, self.n_kv_heads, self.head_dim)
            )
            .transpose(1, 2)
        )
        prop_values = self.v_proj(x).reshape(
            b, length, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        queries = rope(queries, offset=ctx_offset + ctx_tokens)
        ctx_keys = rope(ctx_keys, offset=ctx_offset)
        prop_keys = rope(prop_keys, offset=ctx_offset + ctx_tokens)

        keys = torch.cat([ctx_keys, prop_keys], dim=2)
        values = torch.cat([ctx_values, prop_values], dim=2)

        attn_mask: Optional[torch.Tensor] = None
        if (self.is_sliding and self.sliding_window is not None) or self.is_causal or ctx_valid_mask is not None:
            dev = x.device
            query_pos = ctx_tokens + torch.arange(length, device=dev)[:, None]
            key_pos = torch.arange(ctx_tokens + length, device=dev)[None, :]
            if self.is_sliding and self.sliding_window is not None:
                context = (key_pos < ctx_tokens) & (query_pos - key_pos < self.sliding_window)
                block = key_pos >= ctx_tokens
                if self.is_causal:
                    block = block & (key_pos <= query_pos)
                allow = context | block  # [L, ctx + L]
            elif self.is_causal:
                allow = key_pos <= query_pos
            else:
                allow = torch.ones((length, ctx_tokens + length), device=dev, dtype=torch.bool)
            allow = allow.unsqueeze(0).unsqueeze(0)  # [1, 1, L, ctx + L]
            if ctx_valid_mask is not None:
                prop_ok = torch.ones((b, length), device=dev, dtype=torch.bool)
                k_ok = torch.cat([ctx_valid_mask.bool(), prop_ok], dim=1)[:, None, None, :]
                allow = allow & k_ok
            attn_mask = allow

        if _SDPA_HAS_ENABLE_GQA:
            out = F.scaled_dot_product_attention(
                queries, keys, values, attn_mask=attn_mask, scale=self.scale, enable_gqa=True
            )
        else:
            n_rep = self.n_heads // self.n_kv_heads
            out = F.scaled_dot_product_attention(
                queries,
                keys.repeat_interleave(n_rep, dim=1),
                values.repeat_interleave(n_rep, dim=1),
                attn_mask=attn_mask,
                scale=self.scale,
            )
        return self.o_proj(out.transpose(1, 2).reshape(b, length, -1))


class DFlash2DecoderLayerPT(nn.Module):
    def __init__(self, config: DFlash2Config, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = DFlashAttentionPT(config, layer_idx)
        self.mlp = DFlashMLPPT(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_conv = GroupedDynamicCausalConvPT(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )
        self.mlp_conv = GroupedDynamicCausalConvPT(
            config.hidden_size, config.conv_kernel_size, config.conv_group_size
        )

    def forward(
        self,
        x: torch.Tensor,
        x_ctx: torch.Tensor,
        rope: RotaryEmbeddingPT,
        ctx_offset: int = 0,
        ctx_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        h, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        x = residual + self.attention_conv.finish(
            self.self_attn(h, x_ctx, rope, ctx_offset=ctx_offset, ctx_valid_mask=ctx_valid_mask),
            kernel,
        )
        residual = x
        h, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return residual + self.mlp_conv.finish(self.mlp(h), kernel)


class CandidateSelectorPT(nn.Module):
    """Exact tensor-name match to ``incoai/Inkling-2-Mini-DFlash2`` ``candidate_selector.*``."""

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
        self.predecessor_codebook = nn.Parameter(torch.zeros(vocab_size, selector_rank))
        self.successor_codebook = nn.Parameter(torch.zeros(vocab_size, selector_rank))
        self.hidden_projection = nn.Linear(hidden_size, selector_rank, bias=False)

    @torch.no_grad()
    def select(
        self,
        hidden: torch.Tensor,
        raw_logits: torch.Tensor,
        anchor_ids: torch.Tensor,
        temperature: float = 0.0,
        post_softcap: Optional[float] = 30.0,
        softcap_mode: str = "after_correction",
        valid_vocab_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        vocab_lim = min(
            raw_logits.shape[-1],
            self.vocab_size,
            valid_vocab_size if valid_vocab_size is not None else raw_logits.shape[-1],
        )
        unary_logits = raw_logits[..., :vocab_lim].float()
        if softcap_mode == "before_correction" and post_softcap:
            unary_logits = torch.tanh(unary_logits / post_softcap) * post_softcap

        eff_top_k = max(self.top_k, 32) if temperature > 0.0 else self.top_k
        unary, candidates = torch.topk(unary_logits, min(eff_top_k, vocab_lim), dim=-1)
        h_proj = self.hidden_projection(hidden).float()

        predecessor = anchor_ids.long()
        path: list[torch.Tensor] = []
        q_rows: list[torch.Tensor] = []
        for pos in range(hidden.shape[1]):
            p_emb = F.embedding(predecessor, self.predecessor_codebook).float()[:, None, :]
            s_emb = F.embedding(candidates[:, pos].long(), self.successor_codebook).float()
            edges = torch.sum(p_emb * h_proj[:, pos, None, :] * s_emb, dim=-1)
            scores = unary[:, pos] + edges
            if softcap_mode == "after_correction" and post_softcap:
                scores = torch.tanh(scores / post_softcap) * post_softcap
            if temperature > 0.0:
                q = F.softmax(scores / temperature, dim=-1)
                selected = torch.multinomial(q, num_samples=1)[:, 0]
                q_rows.append(q)
            else:
                selected = torch.argmax(scores, dim=-1)
            predecessor = torch.gather(candidates[:, pos], 1, selected[:, None])[:, 0]
            path.append(predecessor)

        return (
            torch.stack(path, dim=1),
            candidates,
            torch.stack(q_rows, dim=1) if q_rows else None,
        )


class QATLinearPT(nn.Module):
    """4-bit affine group-64 STE fake-quantized Linear matching MLX `nn.quantize(bits=4, gs=64)`."""

    def __init__(self, base: nn.Linear, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.base = base
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.qmax = float((1 << self.bits) - 1)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def _fake_quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        out_f, in_f = w.shape
        gs = self.group_size
        if in_f % gs != 0:
            return w
        wf = w.float().reshape(out_f, in_f // gs, gs)
        wmin = wf.amin(dim=-1, keepdim=True)
        wmax = wf.amax(dim=-1, keepdim=True)
        scale = ((wmax - wmin) / self.qmax).clamp(min=1e-7)
        q = torch.round((wf - wmin) / scale).clamp(0.0, self.qmax)
        deq = (q * scale + wmin).reshape(out_f, in_f).to(w.dtype)
        # Straight-Through Estimator: forward uses exact 4-bit quantized weight, backward passes grad cleanly
        return w + (deq - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = self._fake_quant_weight(self.base.weight) if self.training else self._fake_quant_weight(self.base.weight)
        return F.linear(x, wq, self.base.bias)

    def unwrap_linear(self) -> nn.Linear:
        return self.base


class LoRALinearPT(nn.Module):
    """BF16 LoRA adapter over a frozen ``nn.Linear`` that merges losslessly on save."""

    def __init__(self, base: nn.Linear, rank: int = 64, alpha: float = 128.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        out_dims, in_dims = base.weight.shape
        self.scale = alpha / rank
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(
            torch.randn(in_dims, rank, device=dev, dtype=dt) * (1.0 / math.sqrt(rank))
        )
        self.lora_b = nn.Parameter(torch.zeros(rank, out_dims, device=dev, dtype=dt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora = (x.to(self.lora_a.dtype) @ self.lora_a) @ self.lora_b
        return out + (lora * self.scale).to(out.dtype)

    def merged_linear(self) -> nn.Linear:
        has_bias = self.base.bias is not None
        out_dims, in_dims = self.base.weight.shape
        merged = nn.Linear(in_dims, out_dims, bias=has_bias).to(
            device=self.base.weight.device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            delta = (self.lora_a.float() @ self.lora_b.float()).t() * self.scale
            merged.weight.copy_((self.base.weight.float() + delta).to(torch.bfloat16))
            if has_bias:
                merged.bias.copy_(self.base.bias.to(torch.bfloat16))
        return merged


class DFlash2DraftModelPT(nn.Module):
    """Standalone PyTorch implementation matching ``incoai/Inkling-2-Mini-DFlash2``."""

    def __init__(self, config: DFlash2Config, codebook_vocab: Optional[int] = None) -> None:
        super().__init__()
        self.config = config
        c_vocab = int(codebook_vocab or config.vocab_size)
        concat_dim = len(config.target_layer_ids) * config.hidden_size
        self.fc = nn.Linear(concat_dim, config.hidden_size, bias=False)
        self.hidden_norm = RMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList(
            [DFlash2DecoderLayerPT(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNormPT(config.hidden_size, eps=config.rms_norm_eps)
        self.candidate_selector = CandidateSelectorPT(
            config.hidden_size, c_vocab, config.selector_rank, config.selector_top_k
        )
        self.rope = RotaryEmbeddingPT(config.head_dim, base=config.rope_theta)

    def hidden_states(
        self,
        inputs: torch.Tensor,
        target_hidden: torch.Tensor,
        embed_fn,
        *,
        logits_start: int = 1,
        ctx_offset: int = 0,
        ctx_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = embed_fn(inputs)
        if self.config.input_embedding_scale != 1.0:
            h = h * self.config.input_embedding_scale
        h_ctx = self.hidden_norm(self.fc(target_hidden.to(h.dtype)))
        for layer in self.layers:
            h = layer(
                h,
                h_ctx,
                self.rope,
                ctx_offset=ctx_offset,
                ctx_valid_mask=ctx_valid_mask,
            )
        if logits_start:
            h = h[:, logits_start:]
        return self.norm(h)


def resolve_dflash2_pt_dir(draft_id: str | Path = "incoai/Inkling-2-Mini-DFlash2") -> Path:
    path = Path(draft_id)
    if path.exists():
        return path
    return Path(
        snapshot_download(
            str(draft_id),
            allow_patterns=["config.json", "model.safetensors", "*.json"],
        )
    )


def load_dflash2_pt(
    draft_id: str | Path = "incoai/Inkling-2-Mini-DFlash2",
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[DFlash2DraftModelPT, Path]:
    model_dir = resolve_dflash2_pt_dir(draft_id)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = DFlash2Config.from_dict(raw_cfg)
    raw_weights = load_file(str(model_dir / "model.safetensors"), device="cpu")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw_weights.items():
        nk = k[len("model.") :] if k.startswith("model.") else k
        cleaned[nk] = v

    cb_key = "candidate_selector.predecessor_codebook"
    cb_vocab = int(cleaned[cb_key].shape[0]) if cb_key in cleaned else cfg.vocab_size
    model = DFlash2DraftModelPT(cfg, codebook_vocab=cb_vocab)
    missing, unexpected = model.load_state_dict(cleaned, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")
    model = model.to(device=device, dtype=dtype)
    return model, model_dir


def configure_trainable_pt(
    model: DFlash2DraftModelPT,
    *,
    mode: str = "full",
    lora_rank: int = 64,
    lora_alpha: float = 128.0,
    train_convs: bool = True,
    train_codebooks: bool = False,
) -> int:
    """Configure trainable parameters for ``full`` fine-tuning or ``lora``."""
    for p in model.parameters():
        p.requires_grad_(False)

    if mode == "full":
        for p in model.fc.parameters():
            p.requires_grad_(True)
        for layer in model.layers:
            for mod in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.self_attn.o_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
                layer.mlp.down_proj,
            ):
                for p in mod.parameters():
                    p.requires_grad_(True)
            if train_convs:
                for p in layer.attention_conv.parameters():
                    p.requires_grad_(True)
                for p in layer.mlp_conv.parameters():
                    p.requires_grad_(True)
        for p in model.candidate_selector.hidden_projection.parameters():
            p.requires_grad_(True)
        if train_codebooks:
            model.candidate_selector.predecessor_codebook.requires_grad_(True)
            model.candidate_selector.successor_codebook.requires_grad_(True)
    elif mode == "lora":
        model.fc = LoRALinearPT(model.fc, rank=lora_rank, alpha=lora_alpha)
        for layer in model.layers:
            attn = layer.self_attn
            attn.q_proj = LoRALinearPT(attn.q_proj, rank=lora_rank, alpha=lora_alpha)
            attn.k_proj = LoRALinearPT(attn.k_proj, rank=lora_rank, alpha=lora_alpha)
            attn.v_proj = LoRALinearPT(attn.v_proj, rank=lora_rank, alpha=lora_alpha)
            attn.o_proj = LoRALinearPT(attn.o_proj, rank=lora_rank, alpha=lora_alpha)
            mlp = layer.mlp
            mlp.gate_proj = LoRALinearPT(mlp.gate_proj, rank=lora_rank, alpha=lora_alpha)
            mlp.up_proj = LoRALinearPT(mlp.up_proj, rank=lora_rank, alpha=lora_alpha)
            mlp.down_proj = LoRALinearPT(mlp.down_proj, rank=lora_rank, alpha=lora_alpha)
        model.candidate_selector.hidden_projection = LoRALinearPT(
            model.candidate_selector.hidden_projection, rank=lora_rank, alpha=lora_alpha
        )
    else:
        raise ValueError(f"Unsupported train mode {mode!r}; expected 'full' or 'lora'.")

    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def enable_qat_4bit_pt(
    model: DFlash2DraftModelPT,
    *,
    bits: int = 4,
    group_size: int = 64,
) -> int:
    """Wrap trunk Linear layers (matching MLX `load_dflash2_draft(draft_bits=4)`) with 4-bit affine STE QAT."""
    wrapped = 0
    if isinstance(model.fc, nn.Linear):
        model.fc = QATLinearPT(model.fc, bits=bits, group_size=group_size)
        wrapped += 1
    for layer in model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(layer.self_attn, attr)
            if isinstance(mod, nn.Linear):
                setattr(layer.self_attn, attr, QATLinearPT(mod, bits=bits, group_size=group_size))
                wrapped += 1
        for attr in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, attr)
            if isinstance(mod, nn.Linear):
                setattr(layer.mlp, attr, QATLinearPT(mod, bits=bits, group_size=group_size))
                wrapped += 1
    return wrapped


def merge_lora_pt(model: DFlash2DraftModelPT) -> None:
    if isinstance(model.fc, LoRALinearPT):
        model.fc = model.fc.merged_linear()
    elif isinstance(model.fc, QATLinearPT):
        model.fc = model.fc.unwrap_linear()
    for layer in model.layers:
        attn = layer.self_attn
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(attn, attr)
            if isinstance(mod, LoRALinearPT):
                setattr(attn, attr, mod.merged_linear())
            elif isinstance(mod, QATLinearPT):
                setattr(attn, attr, mod.unwrap_linear())
        mlp = layer.mlp
        for attr in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(mlp, attr)
            if isinstance(mod, LoRALinearPT):
                setattr(mlp, attr, mod.merged_linear())
            elif isinstance(mod, QATLinearPT):
                setattr(mlp, attr, mod.unwrap_linear())
    if isinstance(model.candidate_selector.hidden_projection, LoRALinearPT):
        model.candidate_selector.hidden_projection = (
            model.candidate_selector.hidden_projection.merged_linear()
        )
    elif isinstance(model.candidate_selector.hidden_projection, QATLinearPT):
        model.candidate_selector.hidden_projection = (
            model.candidate_selector.hidden_projection.unwrap_linear()
        )


def save_dflash2_pt(
    model: DFlash2DraftModelPT, base_dir: Path, out_dir: Path
) -> dict[str, int]:
    """Merge any LoRA adapters and save clean BF16 safetensors matching ``incoai/Inkling-2-Mini-DFlash2``."""
    import copy

    raw_orig = load_file(str(base_dir / "model.safetensors"), device="cpu")
    orig_keys = set(raw_orig.keys())
    use_prefix = any(k.startswith("model.") for k in orig_keys)

    export_model = copy.deepcopy(model).cpu()
    merge_lora_pt(export_model)
    sd = export_model.state_dict()
    out_tensors = {
        (f"model.{k}" if use_prefix else k): v.detach().to(dtype=torch.bfloat16).contiguous()
        for k, v in sd.items()
    }
    if set(out_tensors.keys()) != orig_keys:
        diff_a = sorted(set(out_tensors.keys()) - orig_keys)
        diff_b = sorted(orig_keys - set(out_tensors.keys()))
        raise RuntimeError(f"Saved key mismatch! extra={diff_a}, missing={diff_b}")

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_dir / "model.safetensors"))
    shutil.copy2(base_dir / "config.json", out_dir / "config.json")
    return {k: v.numel() for k, v in out_tensors.items()}
