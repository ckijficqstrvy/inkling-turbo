# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch / CUDA implementation of Inkling-2-Mini (``inkling2_loop``) Teacher.

Loads official ``thinkingmachines/Inkling-2-Mini`` safetensors directly:
- ``load_frozen_embed_and_head_pt``: loads only ``embed``, ``embed_norm``, and
  ``unembed`` (~1.8 GB VRAM) for low-memory Stage 3 draft training.
- ``Inkling2TeacherPT``: full 48-visit looped text model with NVFP4 & MXFP8
  expert dequantization (resident BF16 on 80-96 GB GPUs, or on-the-fly active
  expert dequantization with ``offload_experts=True`` for 24-40 GB GPUs) to
  capture exact ``[5, 23, 41, 48]`` target hidden states and softcapped logits.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open

_NVFP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_NVFP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_nvfp4_lut(device: torch.device) -> torch.Tensor:
    lut = _NVFP4_LUT_CACHE.get(device)
    if lut is None:
        lut = _NVFP4_LUT.to(device)
        _NVFP4_LUT_CACHE[device] = lut
    return lut


def _sim_affine_quant(w: torch.Tensor, bits: int = 3, group_size: int = 64) -> torch.Tensor:
    """Simulate MLX affine group quantization (`bits=3` MoE or `bits=4` dense) on BF16 weights."""
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        return w
    qmax = float((1 << bits) - 1)
    wf = w.float().reshape(out_f, in_f // group_size, group_size)
    wmin = wf.amin(dim=-1, keepdim=True)
    wmax = wf.amax(dim=-1, keepdim=True)
    scale = ((wmax - wmin) / qmax).clamp(min=1e-7)
    q = torch.round((wf - wmin) / scale).clamp(0.0, qmax)
    return (q * scale + wmin).reshape(out_f, in_f).to(w.dtype)


@dataclass
class Inkling2TeacherConfig:
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    d_rel: int = 16
    rel_extent: int = 1024
    sconv_kernel_size: int = 4
    log_scaling_n_floor: Optional[int] = 8192
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    local_layer_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22)
    n_layers_per_attn_res_block: int = 6
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    intermediate_size: int = 1152
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    route_scale: float = 8.0
    final_logit_softcapping: float = 30.0
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    gate_rank: int = 64

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Inkling2TeacherConfig":
        tc = raw.get("text_config", raw)
        lc = tc.get("loop_config") or {}
        return cls(
            hidden_size=int(tc.get("hidden_size", 2304)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 24)),
            vocab_size=int(tc.get("vocab_size", 201024)),
            unpadded_vocab_size=int(tc.get("unpadded_vocab_size", 200058)),
            num_attention_heads=int(tc.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=int(tc.get("head_dim", 128)),
            swa_num_attention_heads=int(tc.get("swa_num_attention_heads", 24)),
            swa_num_key_value_heads=int(tc.get("swa_num_key_value_heads", 8)),
            swa_head_dim=int(tc.get("swa_head_dim", 128)),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)),
            d_rel=int(tc.get("d_rel", 16)),
            rel_extent=int(tc.get("rel_extent", 1024)),
            sconv_kernel_size=int(tc.get("sconv_kernel_size", 4)),
            log_scaling_n_floor=tc.get("log_scaling_n_floor", 8192),
            log_scaling_alpha=float(tc.get("log_scaling_alpha", 0.1)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tc.get("rel_l2_clip_threshold", 8.0)),
            local_layer_ids=tuple(int(i) for i in tc.get("local_layer_ids", ())),
            n_layers_per_attn_res_block=int(tc.get("n_layers_per_attn_res_block", 6)),
            n_routed_experts=int(tc.get("n_routed_experts", 128)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            intermediate_size=int(tc.get("intermediate_size", 1152)),
            mlp_gate_softcap=float(tc.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tc.get("mlp_up_softcap", 25.0)),
            route_scale=float(tc.get("route_scale", 8.0)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            core_start=int(lc.get("core_start", 6)),
            core_end=int(lc.get("core_end", 18)),
            num_passes=int(lc.get("num_passes", 3)),
            gate_rank=int(lc.get("gate_rank", 64)),
        )

    def is_sliding(self, idx: int) -> bool:
        if self.local_layer_ids:
            return idx in set(self.local_layer_ids)
        return bool((idx + 1) % self.n_layers_per_attn_res_block)

    def visit_schedule(self) -> list[int]:
        return (
            list(range(self.core_start))
            + [i for _ in range(self.num_passes) for i in range(self.core_start, self.core_end)]
            + list(range(self.core_end, self.num_hidden_layers))
        )


def resolve_teacher_dir(repo_or_dir: str | Path = "thinkingmachines/Inkling-2-Mini") -> Path:
    p = Path(repo_or_dir)
    if p.exists():
        return p
    return Path(
        snapshot_download(
            str(repo_or_dir),
            allow_patterns=["config.json", "model.safetensors*", "model-*.safetensors", "*.json", "*.jinja"],
        )
    )


def _open_teacher_tensors(model_dir: Path, want_keys: Optional[set[str]] = None) -> dict[str, torch.Tensor]:
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, shard in wmap.items():
            if not k.startswith("model.llm."):
                continue
            if want_keys is not None and k not in want_keys:
                continue
            by_shard.setdefault(shard, []).append(k)
        out: dict[str, torch.Tensor] = {}
        for shard, keys in sorted(by_shard.items()):
            with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    out[k] = f.get_tensor(k)
        return out

    out = {}
    for sf in sorted(model_dir.glob("model*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("model.llm."):
                    continue
                if want_keys is not None and k not in want_keys:
                    continue
                out[k] = f.get_tensor(k)
    return out


def _rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        return (y * weight.float()).to(x.dtype)
    return y


def _l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.sqrt(torch.sum(xf * xf, dim=-1, keepdim=True))
    factor = torch.clamp(threshold / (norm + 1e-6), max=1.0)
    return (xf * factor).to(x.dtype)


def dequant_nvfp4(
    weight_u8: torch.Tensor,
    scale_fp8: torch.Tensor,
    amax: torch.Tensor,
    denom: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed NVFP4 ``[..., N, K//2]`` -> ``[..., N, K]``."""
    lut = _get_nvfp4_lut(weight_u8.device)
    lo = lut[(weight_u8 & 0x0F).long()]
    hi = lut[((weight_u8 >> 4) & 0x0F).long()]
    unpacked = torch.stack([lo, hi], dim=-1).reshape(*weight_u8.shape[:-1], weight_u8.shape[-1] * 2)
    groups = scale_fp8.shape[-1]
    blk = unpacked.reshape(*unpacked.shape[:-1], groups, 16)
    sc = scale_fp8.float().unsqueeze(-1)
    if blk.ndim == 4:
        outer = (amax.float() / denom.float()).view(-1, 1, 1, 1)
    else:
        outer = (amax.float() / denom.float()).view(1, 1, 1)
    return (blk * sc * outer).reshape(*unpacked.shape).to(out_dtype)


def dequant_mxfp8(
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize MXFP8 ``[..., N, K]`` + E8M0 ``uint8`` group-32 scales."""
    groups = scale_u8.shape[-1]
    blk = weight_fp8.float().reshape(*weight_fp8.shape[:-1], groups, 32)
    # Handle zero E8M0 byte cleanly matching MLX fp8.h / m5_gather_qmm_nax.py
    exp = torch.where(scale_u8 == 0, -126, scale_u8.to(torch.int32) - 127)
    sc = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp).unsqueeze(-1)
    return (blk * sc).reshape(*weight_fp8.shape).to(out_dtype)


def load_frozen_embed_and_head_pt(
    repo_or_dir: str | Path = "thinkingmachines/Inkling-2-Mini",
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, nn.Linear, int, Inkling2TeacherConfig]:
    """Load ONLY ``embed``, ``embed_norm``, and ``unembed`` (~1.8 GB VRAM) for Stage 3 training."""
    model_dir = resolve_teacher_dir(repo_or_dir)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Inkling2TeacherConfig.from_dict(raw_cfg)
    want = {"model.llm.embed.weight", "model.llm.embed_norm.weight", "model.llm.unembed.weight"}
    tensors = _open_teacher_tensors(model_dir, want_keys=want)

    emb_w = tensors["model.llm.embed.weight"].to(device=device, dtype=dtype)
    emb_norm_w = tensors["model.llm.embed_norm.weight"].to(device=device, dtype=dtype)
    unembed_w = tensors["model.llm.unembed.weight"].to(device=device, dtype=dtype)

    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to(device=device, dtype=dtype)
    with torch.no_grad():
        head.weight.copy_(unembed_w)
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def embed_fn(ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(ids.long(), emb_w)
        return _rms_norm(x, emb_norm_w, eps=cfg.rms_norm_eps)

    return embed_fn, head, cfg.unpadded_vocab_size, cfg


class _TeacherExperts(nn.Module):
    def __init__(
        self,
        cfg: Inkling2TeacherConfig,
        d: dict[str, torch.Tensor],
        offload_experts: bool,
        device: torch.device,
        dtype: torch.dtype,
        *,
        cpu_offload: bool = False,
        sim_moe_bits: int = 0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.offload = offload_experts or cpu_offload
        self.cpu_offload = cpu_offload
        self.exec_device = device
        self.sim_moe_bits = int(sim_moe_bits)
        self.is_nvfp4 = "mlp.experts.w13_weight_amax" in d
        store_dev = torch.device("cpu") if cpu_offload else device
        if self.offload:
            for tag in ("w13", "w2"):
                self.register_buffer(f"{tag}_w", d.pop(f"mlp.experts.{tag}_weight").to(store_dev))
                self.register_buffer(f"{tag}_s", d.pop(f"mlp.experts.{tag}_weight_scale").to(store_dev))
                if self.is_nvfp4:
                    self.register_buffer(f"{tag}_amax", d.pop(f"mlp.experts.{tag}_weight_amax").to(store_dev))
                    self.register_buffer(
                        f"{tag}_den",
                        d.pop(f"mlp.experts.{tag}_weight_outer_scale_denominator").to(store_dev),
                    )
        else:
            for tag in ("w13", "w2"):
                w = d.pop(f"mlp.experts.{tag}_weight").to(device)
                s = d.pop(f"mlp.experts.{tag}_weight_scale").to(device)
                if self.is_nvfp4:
                    amax = d.pop(f"mlp.experts.{tag}_weight_amax").to(device)
                    den = d.pop(f"mlp.experts.{tag}_weight_outer_scale_denominator").to(device)
                    dq = dequant_nvfp4(w, s, amax, den, out_dtype=dtype)
                else:
                    dq = dequant_mxfp8(w, s, out_dtype=dtype)
                if self.sim_moe_bits > 0:
                    for ei in range(dq.shape[0]):
                        dq[ei] = _sim_affine_quant(dq[ei], bits=self.sim_moe_bits, group_size=64)
                self.register_buffer(f"{tag}_bf16", dq)

    def _expert_mat(self, tag: str, e_id: int) -> torch.Tensor:
        if not self.offload:
            return getattr(self, f"{tag}_bf16")[e_id]
        w = getattr(self, f"{tag}_w")[e_id].to(self.exec_device, non_blocking=True)
        s = getattr(self, f"{tag}_s")[e_id].to(self.exec_device, non_blocking=True)
        if self.is_nvfp4:
            amax = getattr(self, f"{tag}_amax")[e_id : e_id + 1].to(self.exec_device, non_blocking=True)
            den = getattr(self, f"{tag}_den").to(self.exec_device, non_blocking=True)
            mat = dequant_nvfp4(w, s, amax, den)
        else:
            mat = dequant_mxfp8(w, s)
        if self.sim_moe_bits > 0:
            mat = _sim_affine_quant(mat, bits=self.sim_moe_bits, group_size=64)
        return mat

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        # x: [N, H] (bf16), topk_idx: [N, K], topk_w: [N, K] fp32
        n_tok, h_dim = x.shape
        out = torch.zeros((n_tok, h_dim), device=x.device, dtype=torch.float32)
        flat_idx = topk_idx.reshape(-1)
        flat_w = topk_w.reshape(-1)
        flat_tok = torch.arange(n_tok, device=x.device).unsqueeze(1).expand_as(topk_idx).reshape(-1)

        order = torch.argsort(flat_idx)
        s_exp = flat_idx[order]
        s_tok = flat_tok[order]
        s_w = flat_w[order]

        uniq, counts = torch.unique_consecutive(s_exp, return_counts=True)
        gcap = self.cfg.mlp_gate_softcap
        ucap = self.cfg.mlp_up_softcap
        pos = 0
        for e_id, cnt in zip(uniq.tolist(), counts.tolist()):
            tok_slice = s_tok[pos : pos + cnt]
            w_slice = s_w[pos : pos + cnt].unsqueeze(-1)
            pos += cnt
            x_e = x[tok_slice]
            w13 = self._expert_mat("w13", e_id)
            y13 = x_e @ w13.t()
            # Official Inkling-2 checkpoint keeps w13 interleaved: [g0, u0, g1, u1, ...]
            gate = y13[..., 0::2].float()
            up = y13[..., 1::2].float()
            act = (torch.tanh(gate / gcap) * gcap * torch.sigmoid(gate) * (torch.tanh(up / ucap) * ucap)).to(x.dtype)
            w2 = self._expert_mat("w2", e_id)
            y2 = (act @ w2.t()).float()
            out.index_add_(0, tok_slice, y2 * w_slice)
        return out


class _TeacherLayer(nn.Module):
    def __init__(
        self,
        cfg: Inkling2TeacherConfig,
        layer_idx: int,
        d: dict[str, torch.Tensor],
        attn_q: Optional[torch.Tensor],
        mlp_q: torch.Tensor,
        offload_experts: bool,
        device: torch.device,
        dtype: torch.dtype,
        *,
        cpu_offload_experts: bool = False,
        sim_moe_bits: int = 0,
        sim_dense_bits: int = 0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.is_sliding = cfg.is_sliding(layer_idx)
        self.is_boundary = layer_idx % cfg.n_layers_per_attn_res_block == 0
        self.n_heads = cfg.swa_num_attention_heads if self.is_sliding else cfg.num_attention_heads
        self.n_kv = cfg.swa_num_key_value_heads if self.is_sliding else cfg.num_key_value_heads
        self.head_dim = cfg.swa_head_dim if self.is_sliding else cfg.head_dim
        self.window = cfg.sliding_window_size if self.is_sliding else 0
        self.rel_extent = self.window if self.is_sliding else cfg.rel_extent
        self.scale = self.head_dim**-0.5

        if attn_q is not None:
            self.register_buffer("attn_query", attn_q.reshape(-1, cfg.hidden_size).float().to(device))
        else:
            self.attn_query = None
        self.register_buffer("mlp_query", mlp_q.reshape(1, cfg.hidden_size).float().to(device))

        if self.is_sliding:
            self.register_buffer("attn_norm_w", d.pop("attn_norm.weight").to(device=device, dtype=dtype))
            self.register_buffer("k_conv_w", d.pop("attn.k_sconv.weight").float().to(device))
            self.register_buffer("v_conv_w", d.pop("attn.v_sconv.weight").float().to(device))
        else:
            for n in ("q", "k", "v"):
                self.register_buffer(f"{n}_norm_w", d.pop(f"{n}_input_norm.weight").to(device=device, dtype=dtype))
            self.register_buffer("k_static", d.pop("attn.k_sconv.static_w").float().to(device))
            self.register_buffer("v_static", d.pop("attn.v_sconv.static_w").float().to(device))
            self.register_buffer("k_wproj", d.pop("attn.k_sconv.weight_proj").to(device=device, dtype=dtype))
            self.register_buffer("v_wproj", d.pop("attn.v_sconv.weight_proj").to(device=device, dtype=dtype))

        def _dq_dense(t: torch.Tensor) -> torch.Tensor:
            t_gpu = t.to(device=device, dtype=dtype)
            if sim_dense_bits > 0 and t_gpu.ndim == 2:
                return _sim_affine_quant(t_gpu, bits=sim_dense_bits, group_size=64)
            return t_gpu

        self.register_buffer("wq", _dq_dense(d.pop("attn.wq_du.weight")))
        self.register_buffer("wk", _dq_dense(d.pop("attn.wk_dv.weight")))
        self.register_buffer("wv", _dq_dense(d.pop("attn.wv_dv.weight")))
        self.register_buffer("wr", _dq_dense(d.pop("attn.wr_du.weight")))
        self.register_buffer("wgate", _dq_dense(d.pop("attn.gate_attn.weight")))
        self.register_buffer("wsink", _dq_dense(d.pop("attn.attn_sink_proj.weight")))
        self.register_buffer("wo", _dq_dense(d.pop("attn.wo_ud.weight")))
        self.register_buffer("q_scale", d.pop("attn.q_l2_clip.scale").to(device=device))
        self.register_buffer("r_scale", d.pop("attn.rel_l2_clip.scale").to(device=device))
        self.register_buffer("rel_proj", d.pop("attn.rel_logits_proj.proj").to(device=device, dtype=dtype))

        self.register_buffer("attn_sconv_w", d.pop("attn_sconv.weight").float().to(device))
        self.register_buffer("mlp_sconv_w", d.pop("mlp_sconv.weight").float().to(device))
        self.register_buffer("mlp_norm_w", d.pop("mlp_norm.weight").to(device=device, dtype=dtype))
        self.register_buffer("router_w", d.pop("mlp.gate.weight").float().to(device))
        self.register_buffer("router_bias", d.pop("mlp.gate.bias").float().to(device))
        self.experts = _TeacherExperts(
            cfg,
            d,
            offload_experts,
            device,
            dtype,
            cpu_offload=cpu_offload_experts,
            sim_moe_bits=sim_moe_bits,
        )

        if "controllers.attn.down_weight" in d:
            downs, forgets, gains = [], [], []
            for m in ("attn", "k", "v", "mlp"):
                downs.append(d.pop(f"controllers.{m}.down_weight").to(device=device, dtype=dtype))
                forgets.append(d.pop(f"controllers.{m}.forget_weight").to(device=device, dtype=dtype))
                gains.append(d.pop(f"controllers.{m}.gain_weight").to(device=device, dtype=dtype))
            self.register_buffer("ctrl_down", torch.stack(downs))     # [4, r, 2H]
            self.register_buffer("ctrl_forget", torch.stack(forgets)) # [4, H, r]
            self.register_buffer("ctrl_gain", torch.stack(gains))     # [4, H, r]
        else:
            self.ctrl_down = None

        if d:
            raise ValueError(f"Unmapped layer {layer_idx} keys: {sorted(d.keys())}")

    def _attn_res(self, blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        # blocks / partial are fp32 [B, L, H]
        stacked = torch.stack([*blocks, partial], dim=-2)  # [B, L, S, H]
        val_norm = _rms_norm(stacked, None, self.cfg.rms_norm_eps)
        logits = torch.matmul(val_norm, query.t()) * (self.cfg.hidden_size**-0.5)  # [B, L, S, Q]
        w = torch.softmax(logits, dim=-2)
        return torch.einsum("blsq,blsh->blqh", w, val_norm)  # fp32 [B, L, Q, H]

    def _apply_controllers(self, parts: list[torch.Tensor], msgs: torch.Tensor, start_idx: int) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for i, p in enumerate(parts):
            ci = start_idx + i
            m = msgs[..., ci, :]
            pair = torch.cat(
                [
                    _rms_norm(p, None, self.cfg.rms_norm_eps).to(p.dtype if p.dtype == self.ctrl_down.dtype else self.ctrl_down.dtype),
                    _rms_norm(m, None, self.cfg.rms_norm_eps).to(self.ctrl_down.dtype),
                ],
                dim=-1,
            )
            hidden = F.linear(pair, self.ctrl_down[ci]).float()
            forget = torch.tanh(F.linear(hidden, self.ctrl_forget[ci].float()))
            gain = torch.tanh(F.linear(hidden, self.ctrl_gain[ci].float()))
            out.append((1.0 - forget) * p.float() + gain * m.float())
        return out

    @staticmethod
    def _short_conv(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        # x: [B, L, C], weight: [C, 1, K] or [C, K]
        if weight.ndim == 2:
            weight = weight.unsqueeze(1)
        k = weight.shape[-1]
        xf = x.float().transpose(1, 2)  # [B, C, L]
        y = F.conv1d(F.pad(xf, (k - 1, 0)), weight, groups=xf.shape[1]).transpose(1, 2)
        return ((y + x.float()) / math.sqrt(k + 1)).to(out_dtype)

    @staticmethod
    def _dyn_conv(
        x: torch.Tensor,
        dyn_in: torch.Tensor,
        static_w: torch.Tensor,
        w_proj: torch.Tensor,
        n_kv: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        b, length, ch = x.shape
        k = static_w.shape[0]
        xf = x.float()
        ctx = F.pad(xf, (0, 0, k - 1, 0))
        dyn = F.linear(dyn_in, w_proj).float().reshape(b, length, n_kv, 1, k)
        weights = static_w.t().reshape(n_kv, -1, k)[None, None] + dyn  # [B, L, KV, D, K]
        out = torch.zeros((b, length, n_kv, ch // n_kv), device=x.device, dtype=torch.float32)
        for lag in range(k):
            vals = ctx[:, k - 1 - lag : k - 1 - lag + length].reshape(out.shape)
            out = out + vals * weights[..., lag]
        return ((out.reshape(b, length, ch) + xf) / math.sqrt(2 * k + 1)).to(out_dtype)

    def _attend(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        tau: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, length, _ = q_in.shape
        dt = q_in.dtype
        q = F.linear(q_in, self.wq).reshape(b, length, self.n_heads, self.head_dim)
        k = F.linear(k_in, self.wk)
        v = F.linear(v_in, self.wv)
        r = F.linear(q_in, self.wr).reshape(b, length, self.n_heads, self.cfg.d_rel)
        gate = torch.sigmoid(F.linear(q_in, self.wgate).float())
        sink = F.linear(q_in, self.wsink).float().transpose(1, 2)  # [B, H, L]

        if self.is_sliding:
            k = self._short_conv(k, self.k_conv_w, dt)
            v = self._short_conv(v, self.v_conv_w, torch.float32)
        else:
            k = self._dyn_conv(k, k_in, self.k_static, self.k_wproj, self.n_kv, dt)
            v = self._dyn_conv(v, v_in, self.v_static, self.v_wproj, self.n_kv, torch.float32)

        q = _l2_clip(q, self.q_scale, self.cfg.qk_l2_clip_threshold)
        k = _l2_clip(k.reshape(b, length, self.n_kv, self.head_dim), torch.ones(1, device=q.device), self.cfg.qk_l2_clip_threshold)
        v = _rms_norm(v.reshape(b, length, self.n_kv, self.head_dim), None, self.cfg.rms_norm_eps).to(dt)
        r = _l2_clip(r, self.r_scale, self.cfg.rel_l2_clip_threshold)

        if tau is not None:
            q = (q.float() * tau).to(dt)
            r = (r.float() * tau).to(dt)

        rel_table = F.linear(r, self.rel_proj.t()).float().transpose(1, 2)  # [B, H, L, rel_ext]
        q_hm = q.float().transpose(1, 2)  # [B, H, L, D]
        k_hm = k.float().transpose(1, 2).repeat_interleave(self.n_heads // self.n_kv, dim=1)
        v_hm = v.float().transpose(1, 2).repeat_interleave(self.n_heads // self.n_kv, dim=1)

        scores = torch.matmul(q_hm, k_hm.transpose(-1, -2)) * self.scale  # [B, H, L, L]
        qi = torch.arange(length, device=q.device)[:, None]
        kj = torch.arange(length, device=q.device)[None, :]
        dist = qi - kj
        valid = dist >= 0
        if self.window > 0:
            valid = valid & (dist < self.window)
        in_rel = valid & (dist < self.rel_extent)
        d_clamped = torch.clamp(dist, min=0, max=self.rel_extent - 1)
        rel_bias = torch.gather(
            rel_table,
            dim=-1,
            index=d_clamped.unsqueeze(0).unsqueeze(0).expand(b, self.n_heads, length, length),
        )
        scores = torch.where(in_rel[None, None], scores + rel_bias, scores)
        scores = scores.masked_fill(~valid[None, None], float("-inf"))

        all_scores = torch.cat([scores, sink.unsqueeze(-1)], dim=-1)  # [B, H, L, L+1]
        probs = torch.softmax(all_scores, dim=-1)[..., :length]
        attn_out = torch.matmul(probs, v_hm).transpose(1, 2).reshape(b, length, -1)
        return F.linear((attn_out * gate).to(dt), self.wo)

    def forward(
        self,
        x: torch.Tensor,
        blocks: list[torch.Tensor],
        msgs: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        if self.attn_query is None:
            q_in = k_in = v_in = _rms_norm(x, self.attn_norm_w, self.cfg.rms_norm_eps).to(dtype)
        else:
            mixed = self._attn_res(blocks, x, self.attn_query)  # [B, L, Q, H] fp32
            parts = [mixed[..., min(i, mixed.shape[-2] - 1), :] for i in range(3)]
            if msgs is not None:
                parts = self._apply_controllers(parts, msgs, 0)
            norms = (
                (self.attn_norm_w,) * 3
                if self.is_sliding
                else (self.q_norm_w, self.k_norm_w, self.v_norm_w)
            )
            q_in, k_in, v_in = [_rms_norm(p, nw, self.cfg.rms_norm_eps).to(dtype) for p, nw in zip(parts, norms)]

        attn = self._attend(q_in, k_in, v_in, None if self.is_sliding else tau)
        res_base = 0.0 if self.is_boundary else x.float()
        residual = self._short_conv(attn, self.attn_sconv_w, torch.float32) + res_base
        if self.is_boundary:
            blocks.append(x.float())

        mlp_in = self._attn_res(blocks, residual, self.mlp_query)[..., 0, :]
        if msgs is not None:
            mlp_in = self._apply_controllers([mlp_in], msgs, 3)[0]
        mlp_x = _rms_norm(mlp_in, self.mlp_norm_w, self.cfg.rms_norm_eps).to(dtype)

        b, length, h_dim = mlp_x.shape
        flat = mlp_x.reshape(-1, h_dim)
        scores = torch.sigmoid(F.linear(flat.float(), self.router_w))
        key = scores + self.router_bias
        topk_idx = torch.topk(key, self.cfg.num_experts_per_tok, dim=-1).indices
        sel_scores = torch.gather(scores, -1, topk_idx)
        topk_w = sel_scores / (sel_scores.sum(dim=-1, keepdim=True) + 1e-20) * self.cfg.route_scale
        moe_out = self.experts(flat, topk_idx, topk_w).reshape(b, length, h_dim)

        mlp_conv = self._short_conv(moe_out, self.mlp_sconv_w, torch.float32)
        return (mlp_conv + residual).to(dtype)


class Inkling2TeacherPT(nn.Module):
    """Exact 48-visit pure-PyTorch ``thinkingmachines/Inkling-2-Mini`` text Teacher."""

    def __init__(
        self,
        cfg: Inkling2TeacherConfig,
        tensors: dict[str, torch.Tensor],
        *,
        device: torch.device,
        dtype: torch.dtype,
        offload_experts: bool,
        cpu_offload_experts: bool = False,
        sim_moe_bits: int = 0,
        sim_dense_bits: int = 0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.dtype = dtype
        self.device = device
        p = "model.llm."
        d = {k[len(p) :]: v for k, v in tensors.items() if k.startswith(p)}

        self.register_buffer("embed_w", d.pop("embed.weight").to(device=device, dtype=dtype))
        self.register_buffer("embed_norm_w", d.pop("embed_norm.weight").to(device=device, dtype=dtype))
        self.register_buffer("norm_w", d.pop("norm.weight").to(device=device, dtype=dtype))
        unemb = d.pop("unembed.weight").to(device=device, dtype=dtype)
        if sim_dense_bits > 0:
            unemb = _sim_affine_quant(unemb, bits=sim_dense_bits, group_size=64)
        self.register_buffer("unembed_w", unemb)
        self.register_buffer("final_query", d.pop("attn_res.output_query").reshape(1, cfg.hidden_size).float().to(device))

        q_main = d.pop("middle_cycle_cross_pass_queries")
        q_kv = d.pop("middle_cycle_cross_pass_kv_queries")
        core = range(cfg.core_start, cfg.core_end)
        msg_q = []
        for i, _ in enumerate(core):
            msg_q.append(torch.stack([q_main[2 * i], q_kv[2 * i], q_kv[2 * i + 1], q_main[2 * i + 1]]))
        self.register_buffer("message_queries", torch.stack(msg_q).float().to(device))  # [12, 4, H]

        attn_qs = {i + 1: d.pop(f"attn_res.attn_queries.{i}") for i in range(cfg.num_hidden_layers - 1)}
        mlp_qs = {i: d.pop(f"attn_res.mlp_queries.{i}") for i in range(cfg.num_hidden_layers)}
        per_layer: dict[int, dict[str, torch.Tensor]] = {}
        for k, v in list(d.items()):
            if k.startswith("layers."):
                _, idx_s, rest = k.split(".", 2)
                per_layer.setdefault(int(idx_s), {})[rest] = d.pop(k)

        self.layers = nn.ModuleList(
            [
                _TeacherLayer(
                    cfg,
                    i,
                    per_layer[i],
                    attn_qs.get(i),
                    mlp_qs[i],
                    offload_experts=offload_experts,
                    device=device,
                    dtype=dtype,
                    cpu_offload_experts=cpu_offload_experts,
                    sim_moe_bits=sim_moe_bits,
                    sim_dense_bits=sim_dense_bits,
                )
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.schedule = cfg.visit_schedule()

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path = "thinkingmachines/Inkling-2-Mini",
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        offload_experts: bool = False,
        cpu_offload_experts: bool = False,
        sim_moe_bits: int = 0,
        sim_dense_bits: int = 0,
    ) -> "Inkling2TeacherPT":
        model_dir = resolve_teacher_dir(repo_or_dir)
        raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        cfg = Inkling2TeacherConfig.from_dict(raw_cfg)
        tensors = _open_teacher_tensors(model_dir)
        return cls(
            cfg,
            tensors,
            device=torch.device(device),
            dtype=dtype,
            offload_experts=offload_experts,
            cpu_offload_experts=cpu_offload_experts,
            sim_moe_bits=sim_moe_bits,
            sim_dense_bits=sim_dense_bits,
        )

    @torch.no_grad()
    def extract_features(
        self,
        input_ids: torch.Tensor,
        capture_layer_ids: tuple[int, ...] = (5, 23, 41, 48),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(final_norm_hidden [B, L, H], target_hidden [B, L, 4*H])`` for causal prefix."""
        requested = set(capture_layer_ids)
        captures: dict[int, torch.Tensor] = {}
        x = _rms_norm(F.embedding(input_ids.long(), self.embed_w), self.embed_norm_w, self.cfg.rms_norm_eps)

        tau: Optional[torch.Tensor] = None
        if self.cfg.log_scaling_n_floor:
            pos = torch.arange(1, input_ids.shape[1] + 1, device=x.device, dtype=torch.float32)
            tau = (1.0 + self.cfg.log_scaling_alpha * torch.log(torch.clamp(pos / self.cfg.log_scaling_n_floor, min=1.0))).view(1, -1, 1, 1)

        blocks: list[torch.Tensor] = []
        prelude: Optional[torch.Tensor] = None
        prelude_blocks: list[torch.Tensor] = []
        bank: Optional[torch.Tensor] = None

        for visit, idx in enumerate(self.schedule):
            if idx == self.cfg.core_start:
                if visit == idx:
                    prelude = x
                    prelude_blocks = blocks.copy()
                else:
                    prev_states = [*blocks[len(prelude_blocks) + 1 :], x.float()]
                    bank = _rms_norm(torch.stack(prev_states, dim=-2), None, self.cfg.rms_norm_eps)
                    x = prelude
                    blocks = prelude_blocks.copy()

            msgs: Optional[torch.Tensor] = None
            if self.cfg.core_start <= idx < self.cfg.core_end and bank is not None:
                q = self.message_queries[idx - self.cfg.core_start]  # [4, H]
                scores = torch.matmul(bank, q.t()) * (self.cfg.hidden_size**-0.5)  # [B, L, S, 4]
                w = torch.softmax(scores, dim=-2)
                msgs = torch.einsum("blsq,blsh->blqh", w, bank)

            if visit in requested:
                captures[visit] = x.to(self.dtype)

            x = self.layers[idx](x, blocks, msgs=msgs, tau=tau, dtype=self.dtype)

        stacked = torch.stack([*blocks, x.float()], dim=-2)
        val_norm = _rms_norm(stacked, None, self.cfg.rms_norm_eps)
        w = torch.softmax(torch.matmul(val_norm, self.final_query.t()) * (self.cfg.hidden_size**-0.5), dim=-2)
        mixed = torch.einsum("blsq,blsh->blqh", w, val_norm)[..., 0, :]
        normed = _rms_norm(mixed, self.norm_w, self.cfg.rms_norm_eps).to(self.dtype)
        if len(self.schedule) in requested:
            captures[len(self.schedule)] = normed

        target_hidden = torch.cat([captures[i] for i in capture_layer_ids], dim=-1)
        return normed, target_hidden

    @torch.no_grad()
    def softcapped_top_k(
        self, normed_slice: torch.Tensor, top_k: int = 16
    ) -> tuple[torch.Tensor, torch.Tensor]:
        idx, vals, _ = self.softcapped_top_k_with_lse(normed_slice, top_k=top_k)
        return idx, vals

    @torch.no_grad()
    def softcapped_top_k_with_lse(
        self, normed_slice: torch.Tensor, top_k: int = 64, chunk_len: int = 256
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(top_ids [B, L, K], top_logits [B, L, K], full_vocab_lse [B, L])``."""
        seq_l = normed_slice.shape[1]
        if seq_l <= chunk_len:
            logits = F.linear(normed_slice.to(self.unembed_w.dtype), self.unembed_w)
            logits = logits[..., : self.cfg.unpadded_vocab_size].float()
            cap = self.cfg.final_logit_softcapping
            if cap:
                logits = torch.tanh(logits / cap) * cap
            lse = torch.logsumexp(logits, dim=-1)
            vals, idx = torch.topk(logits, top_k, dim=-1)
            return idx.to(torch.int32), vals.to(torch.float16), lse.to(torch.float32)

        idx_chunks, val_chunks, lse_chunks = [], [], []
        for start in range(0, seq_l, chunk_len):
            ci, cv, cl = self.softcapped_top_k_with_lse(
                normed_slice[:, start : start + chunk_len, :],
                top_k=top_k,
                chunk_len=chunk_len,
            )
            idx_chunks.append(ci)
            val_chunks.append(cv)
            lse_chunks.append(cl)
        return torch.cat(idx_chunks, dim=1), torch.cat(val_chunks, dim=1), torch.cat(lse_chunks, dim=1)
