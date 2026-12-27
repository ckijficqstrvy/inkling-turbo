# SPDX-License-Identifier: Apache-2.0
"""Route 3A: Bilingual-Calibrated GPTQ + Activation-Weighted Optimal Clipping 2-bit / Mixed-Bit
Quantizer for Apache-2.0 ``thinkingmachines/Inkling-2-Mini`` -> Bit-Exact MLX ``affine gs=64``.

Pipeline stages (all runnable in a single ~30-40 min Colab L4 pass, ~1.0 CU):
  1. Build 256 strictly decontaminated bilingual calibration trajectories
     (40% zh-TW / Thinking / Agent, 30% Code, 20% Math, 10% EN) + 32 held-out eval prompts.
  2. Run 1-pass exact 48-visit looped calibration forward collecting:
     - Per-layer full [2304, 2304] w13 Hessian H_w13 (summed across all 3 loop visits for core layers!)
     - Per-expert activation channel RMS [24, 128, 2304] for congruence AWQ salience weighting
     - Per-expert exact [128, 1152, 1152] down_proj Hessian H_w2 (shrunk smoothly toward layer mean)
  3. Run GPU Cholesky-GPTQ + Hessian-weighted optimal clipping grid search (with BF16-rounded scales/biases)
     for all 24 layers x 128 experts at bits=2, group_size=64, packing into bit-exact MLX uint32 layout.
  4. Measure per-layer output MSE sensitivity AND end-to-end held-out KL / Top-1 agreement comparing:
     - Baseline NVFP4 teacher
     - Simulated 3-bit RTN (current VisualInference baseline)
     - All-24L 2-bit GPTQ+AWQ (~8.2 GiB total)
     - Top-K sensitive mixed 2/3-bit candidates (18L/6L ~8.9 GiB, 14L/10L ~9.4 GiB)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from inkling2_teacher_pt import (  # noqa: E402
    Inkling2TeacherPT,
    _rms_norm,
    _sim_affine_quant,
)


def pack_mlx_affine_np(q: np.ndarray, bits: int) -> np.ndarray:
    """Pack uint8 quantized integers q [..., K] into bit-exact MLX uint32 little-endian bitstream."""
    orig_shape = q.shape[:-1]
    k_dim = q.shape[-1]
    flat = q.reshape(-1, k_dim).astype(np.uint32)
    if bits == 2:
        g = flat.reshape(-1, k_dim // 16, 16)
        shifts = np.arange(16, dtype=np.uint32) * 2
        packed = np.bitwise_or.reduce(g << shifts, axis=-1)
        return packed.reshape(*orig_shape, k_dim // 16)
    if bits == 3:
        g = flat.reshape(-1, k_dim // 32, 32)
        w0 = np.zeros(g.shape[:2], dtype=np.uint32)
        for i in range(10):
            w0 |= g[..., i] << np.uint32(3 * i)
        w0 |= (g[..., 10] & np.uint32(0x3)) << np.uint32(30)
        w1 = g[..., 10] >> np.uint32(2)
        for i in range(10):
            w1 |= g[..., 11 + i] << np.uint32(1 + 3 * i)
        w1 |= (g[..., 21] & np.uint32(0x1)) << np.uint32(31)
        w2 = g[..., 21] >> np.uint32(1)
        for i in range(10):
            w2 |= g[..., 22 + i] << np.uint32(2 + 3 * i)
        return np.stack([w0, w1, w2], axis=-1).reshape(*orig_shape, (k_dim // 32) * 3)
    raise ValueError(f"Unsupported bits={bits}")


def _optimal_group_params_batch(
    w_g: torch.Tensor,
    h_diag_g: torch.Tensor,
    bits: int,
    alphas: tuple[float, ...] = (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched optimal BF16-rounded (scale, bias) minimizing Hessian-weighted MSE.

    w_g: [B, N, gs] float32
    h_diag_g: [B, gs] float32
    Returns: (scale [B, N, 1] float32 exact-BF16, bias [B, N, 1] float32 exact-BF16)
    """
    qmax = float((1 << bits) - 1)
    w_min = w_g.amin(dim=-1, keepdim=True)  # [B, N, 1]
    w_max = w_g.amax(dim=-1, keepdim=True)  # [B, N, 1]
    mid = 0.5 * (w_min + w_max)
    half = (0.5 * (w_max - w_min)).clamp(min=1e-7)

    best_err = torch.full(w_g.shape[:2], float("inf"), device=w_g.device, dtype=torch.float32)
    best_sc = ((2.0 * half) / qmax).to(torch.bfloat16).float()
    best_bi = (mid - half).to(torch.bfloat16).float()
    hd = h_diag_g.unsqueeze(1)  # [B, 1, gs]

    for alpha in alphas:
        ah = half * alpha
        lo = (mid - ah).to(torch.bfloat16).float()
        sc = ((2.0 * ah) / qmax).clamp(min=1e-7).to(torch.bfloat16).float()
        q = torch.round((w_g - lo) / sc).clamp(0.0, qmax)
        deq = q * sc + lo
        err = ((w_g - deq).pow(2) * hd).sum(dim=-1)  # [B, N]
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better.unsqueeze(-1), sc, best_sc)
        best_bi = torch.where(better.unsqueeze(-1), lo, best_bi)

    return best_sc, best_bi


@torch.no_grad()
def gptq_quantize_batch(
    w_bf16: torch.Tensor,
    h_mats: torch.Tensor,
    *,
    bits: int = 2,
    group_size: int = 64,
    damp_frac: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float]]:
    """Batched contiguous group-64 GPTQ + optimal BF16-scale clipping on W [B, N, K].

    Runs B experts simultaneously on GPU (8x fewer Python/CUDA launches!).
    """
    dev = w_bf16.device
    bsz, n_rows, k_cols = w_bf16.shape
    w = w_bf16.float().clone()
    w_orig = w_bf16.float()
    qmax = float((1 << bits) - 1)

    h = h_mats.to(device=dev, dtype=torch.float32)
    h = 0.5 * (h + h.transpose(-1, -2))
    diag = torch.diagonal(h, dim1=-2, dim2=-1).clamp(min=0.0)  # [B, K]

    # Per-expert robust Cholesky inverse
    h_inv_chols = torch.empty((bsz, k_cols, k_cols), device=dev, dtype=torch.float32)
    for b in range(bsz):
        hb = h[b]
        db = diag[b]
        dead = db <= 1e-12
        if dead.any():
            hb[dead, dead] = 1.0
            w[b, :, dead] = 0.0
        md = float(db[~dead].mean().item()) if (~dead).any() else 1.0
        if not math.isfinite(md) or md <= 1e-12:
            md = 1.0
        chol = None
        for mult in (1.0, 5.0, 20.0, 100.0):
            hd = hb.clone()
            hd.diagonal().add_(damp_frac * mult * md)
            try:
                l_fac = torch.linalg.cholesky(hd)
                h_inv = torch.cholesky_inverse(l_fac)
                chol = torch.linalg.cholesky(h_inv, upper=True)
                break
            except RuntimeError:
                continue
        if chol is None:
            chol = torch.diag(torch.rsqrt(db.clamp(min=1e-6) + 0.1 * md))
        h_inv_chols[b] = chol

    n_groups = k_cols // group_size
    q_out = torch.empty((bsz, n_rows, k_cols), device=dev, dtype=torch.uint8)
    sc_out = torch.empty((bsz, n_rows, n_groups), device=dev, dtype=torch.bfloat16)
    bi_out = torch.empty((bsz, n_rows, n_groups), device=dev, dtype=torch.bfloat16)
    deq_full = torch.empty_like(w_orig)

    for g_idx in range(n_groups):
        i1 = g_idx * group_size
        i2 = i1 + group_size
        w1 = w[:, :, i1:i2].clone()  # [B, N, gs]
        h_inv1 = h_inv_chols[:, i1:i2, i1:i2]  # [B, gs, gs]
        err1 = torch.zeros_like(w1)

        sc, bi = _optimal_group_params_batch(w1, diag[:, i1:i2].clamp(min=1e-8), bits=bits)
        sc_out[:, :, g_idx] = sc.squeeze(-1).to(torch.bfloat16)
        bi_out[:, :, g_idx] = bi.squeeze(-1).to(torch.bfloat16)
        sc_f = sc.squeeze(-1)  # [B, N]
        bi_f = bi.squeeze(-1)  # [B, N]

        for col in range(group_size):
            wc = w1[:, :, col]  # [B, N]
            d = h_inv1[:, col, col].unsqueeze(1)  # [B, 1]
            qc = torch.round((wc - bi_f) / sc_f).clamp(0.0, qmax)
            dq = qc * sc_f + bi_f
            q_out[:, :, i1 + col] = qc.to(torch.uint8)
            deq_full[:, :, i1 + col] = dq
            err_c = (wc - dq) / d  # [B, N]
            err1[:, :, col] = err_c
            if col + 1 < group_size:
                w1[:, :, col + 1 :] -= err_c.unsqueeze(2) * h_inv1[:, col, col + 1 :].unsqueeze(1)

        if i2 < k_cols:
            w[:, :, i2:] -= torch.bmm(err1, h_inv_chols[:, i1:i2, i2:])

    rel_mses: list[float] = []
    for b in range(bsz):
        diff = w_orig[b] - deq_full[b]
        num = float((diff @ h[b] * diff).sum().item())
        den = float((w_orig[b] @ h[b] * w_orig[b]).sum().item())
        rel_mses.append(num / max(den, 1e-12))
    return q_out, sc_out, bi_out, rel_mses


def _load_calib_seqs(traj_path: Path, max_seqs: int, max_len: int) -> list[list[int]]:
    rows = [json.loads(l) for l in traj_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Stratified sample across domains so bilingual + code + math + thinking are balanced
    by_dom: dict[str, list[list[int]]] = {}
    for r in rows:
        ids = (r["prompt_ids"] + r["completion_ids"])[:max_len]
        if len(ids) >= 64:
            by_dom.setdefault(str(r.get("domain", "other")), []).append(ids)
    rng = random.Random(20261226)
    for k in by_dom:
        rng.shuffle(by_dom[k])
    picked: list[list[int]] = []
    doms = sorted(by_dom.keys())
    idx = 0
    while len(picked) < max_seqs and doms:
        d = doms[idx % len(doms)]
        if by_dom[d]:
            picked.append(by_dom[d].pop())
        else:
            doms.remove(d)
            continue
        idx += 1
    picked.sort(key=len)
    return picked


@torch.no_grad()
def collect_hessians(
    teacher: Inkling2TeacherPT,
    seqs: list[list[int]],
    *,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Run 1-pass exact 48-visit looped calibration collecting w13 & per-expert w2 Hessians."""
    cfg = teacher.cfg
    n_layers = cfg.num_hidden_layers
    n_exp = cfg.n_routed_experts
    h_dim = cfg.hidden_size
    inter = cfg.intermediate_size

    # w13 layer-wide Hessian [24, 2304, 2304] (~509 MB) + per-expert diag [24, 128, 2304] (~28 MB)
    h_w13 = [torch.zeros((h_dim, h_dim), dtype=torch.float32) for _ in range(n_layers)]
    w13_tok_cnt = [0 for _ in range(n_layers)]
    exp_diag_w13 = torch.zeros((n_layers, n_exp, h_dim), dtype=torch.float32)
    exp_tok_cnt = torch.zeros((n_layers, n_exp), dtype=torch.int64)

    # w2 exact per-expert Hessian [24, 128, 1152, 1152] (~16.3 GB in CPU RAM)
    print(f"[calib] Allocating per-expert H_w2 ({n_layers}x{n_exp}x{inter}x{inter} fp32 = 16.3 GB CPU RAM)...", flush=True)
    h_w2 = torch.zeros((n_layers, n_exp, inter, inter), dtype=torch.float32)

    # Hook each layer's experts.forward cleanly without altering model outputs
    orig_forwards = []
    for li, layer in enumerate(teacher.layers):
        experts = layer.experts
        orig_fwd = experts.forward
        orig_forwards.append((experts, orig_fwd))

        def _make_hook(layer_idx: int, mod):
            def _hooked_forward(x: torch.Tensor, topk_idx: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
                # x: [N, H] bf16
                n_tok, d_h = x.shape
                xf = x.float()
                h_w13[layer_idx].add_((xf.t() @ xf).cpu())
                w13_tok_cnt[layer_idx] += n_tok

                out = torch.zeros((n_tok, d_h), device=x.device, dtype=torch.float32)
                flat_idx = topk_idx.reshape(-1)
                flat_w = topk_w.reshape(-1)
                flat_tok = torch.arange(n_tok, device=x.device).unsqueeze(1).expand_as(topk_idx).reshape(-1)
                order = torch.argsort(flat_idx)
                s_exp = flat_idx[order]
                s_tok = flat_tok[order]
                s_w = flat_w[order]
                uniq, counts = torch.unique_consecutive(s_exp, return_counts=True)
                gcap = mod.cfg.mlp_gate_softcap
                ucap = mod.cfg.mlp_up_softcap
                pos = 0
                for e_id, cnt in zip(uniq.tolist(), counts.tolist()):
                    tok_slice = s_tok[pos : pos + cnt]
                    w_slice = s_w[pos : pos + cnt].unsqueeze(-1)
                    pos += cnt
                    x_e = x[tok_slice]
                    xe_f = x_e.float()
                    exp_diag_w13[layer_idx, e_id].add_(xe_f.pow(2).sum(dim=0).cpu())
                    exp_tok_cnt[layer_idx, e_id] += cnt

                    w13 = mod._expert_mat("w13", e_id)
                    y13 = x_e @ w13.t()
                    gate = y13[..., 0::2].float()
                    up = y13[..., 1::2].float()
                    act_f = torch.tanh(gate / gcap) * gcap * torch.sigmoid(gate) * (torch.tanh(up / ucap) * ucap)
                    h_w2[layer_idx, e_id].add_((act_f.t() @ act_f).cpu())

                    w2 = mod._expert_mat("w2", e_id)
                    y2 = (act_f.to(x.dtype) @ w2.t()).float()
                    out.index_add_(0, tok_slice, y2 * w_slice)
                return out

            return _hooked_forward

        experts.forward = _make_hook(li, experts)

    t0 = time.perf_counter()
    total_toks = 0
    b0 = 0
    try:
        while b0 < len(seqs):
            est_l = len(seqs[min(len(seqs) - 1, b0 + batch_size - 1)])
            dyn_bs = 8 if est_l <= 512 else (6 if est_l <= 768 else batch_size)
            batch = seqs[b0 : b0 + dyn_bs]
            while len(batch) > batch_size and len(batch) * len(batch[-1]) > 4096:
                batch = batch[:-1]
            b0 += len(batch)
            max_l = max(len(s) for s in batch)
            inp = torch.zeros((len(batch), max_l), device=teacher.device, dtype=torch.long)
            for bi, s in enumerate(batch):
                inp[bi, : len(s)] = torch.tensor(s, device=teacher.device, dtype=torch.long)
            _, _ = teacher.extract_features(inp)
            total_toks += sum(len(s) for s in batch)
            if b0 % 32 < len(batch) or b0 >= len(seqs):
                dt = time.perf_counter() - t0
                print(
                    f"  [calib] {b0}/{len(seqs)} seqs ({total_toks:,} toks, {total_toks / max(dt, 1e-3):.1f} tok/s, {dt:.1f}s)",
                    flush=True,
                )
    finally:
        for experts, orig_fwd in orig_forwards:
            experts.forward = orig_fwd

    # Normalize Hessians cleanly
    for li in range(n_layers):
        h_w13[li].div_(max(1, w13_tok_cnt[li]))
    return {
        "h_w13": h_w13,
        "w13_tok_cnt": w13_tok_cnt,
        "exp_diag_w13": exp_diag_w13,
        "exp_tok_cnt": exp_tok_cnt,
        "h_w2": h_w2,
    }


@torch.no_grad()
def eval_teacher_kl(
    teacher: Inkling2TeacherPT,
    eval_seqs: list[list[int]],
    ref_probs: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    layer_overrides: dict[int, dict[str, torch.Tensor]] | None = None,
    sim_rtn_bits: int = 0,
) -> dict[str, float]:
    """Compute exact held-out KL divergence & Top-1 agreement vs FP NVFP4 reference logits."""
    orig_mats = []
    if layer_overrides or sim_rtn_bits > 0:
        for li, layer in enumerate(teacher.layers):
            exp = layer.experts
            orig_fn = exp._expert_mat
            orig_mats.append((exp, orig_fn))
            ov = (layer_overrides or {}).get(li)
            if ov is not None:
                # ov holds dequantized BF16 [128, 2304, 2304] w13 and [128, 2304, 1152] w2 on CPU
                def _make_ov(ov_dict, dev):
                    def _ov_mat(tag: str, e_id: int) -> torch.Tensor:
                        return ov_dict[tag][e_id].to(dev, non_blocking=True)
                    return _ov_mat
                exp._expert_mat = _make_ov(ov, teacher.device)
            elif sim_rtn_bits > 0:
                def _make_rtn(orig_f, b):
                    def _rtn_mat(tag: str, e_id: int) -> torch.Tensor:
                        return _sim_affine_quant(orig_f(tag, e_id), bits=b, group_size=64)
                    return _rtn_mat
                exp._expert_mat = _make_rtn(orig_fn, sim_rtn_bits)

    kl_sum = 0.0
    top1_hits = 0
    total_pos = 0
    try:
        for seq, (ref_ids, ref_p) in zip(eval_seqs, ref_probs):
            inp = torch.tensor([seq], device=teacher.device, dtype=torch.long)
            normed, _ = teacher.extract_features(inp)
            # Score every 4th token in completion region (fast & unbiased, zero OOM!)
            pos_slice = normed[:, 32::4, :]
            logits = F.linear(pos_slice.to(teacher.unembed_w.dtype), teacher.unembed_w)
            logits = logits[..., : teacher.cfg.unpadded_vocab_size].float()
            cap = teacher.cfg.final_logit_softcapping
            if cap:
                logits = torch.tanh(logits / cap) * cap
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            ref_ids_g = ref_ids.to(teacher.device)
            ref_p_g = ref_p.to(teacher.device)
            q_lp = torch.gather(logits, -1, ref_ids_g.long()) - lse
            kl = (ref_p_g * (torch.log(ref_p_g.clamp(min=1e-12)) - q_lp)).sum(dim=-1)
            kl_sum += float(kl.sum().item())
            pred_top1 = torch.argmax(logits, dim=-1)
            top1_hits += int((pred_top1 == ref_ids_g[..., 0]).sum().item())
            total_pos += int(pred_top1.numel())
    finally:
        for exp, orig_fn in orig_mats:
            exp._expert_mat = orig_fn

    return {
        "kl": round(kl_sum / max(1, total_pos), 5),
        "top1_agree": round(top1_hits / max(1, total_pos), 5),
        "n_pos": total_pos,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Route 3A GPTQ+AWQ 2-bit/Mixed-Bit MLX Quantizer")
    parser.add_argument("--teacher-repo", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--train-traj", type=Path, required=True)
    parser.add_argument("--val-traj", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--calib-seqs", type=int, default=256)
    parser.add_argument("--eval-seqs", type=int, default=24)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--also-quant-3bit", action="store_true", help="Also emit GPTQ+AWQ 3-bit for top-8 sensitive layers")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t_all = time.perf_counter()

    calib_seqs = _load_calib_seqs(args.train_traj, args.calib_seqs, args.max_seq_len)
    eval_seqs = _load_calib_seqs(args.val_traj, args.eval_seqs, args.max_seq_len)
    print(
        f"[route3a] Calib={len(calib_seqs)} seqs (~{sum(len(s) for s in calib_seqs):,} toks), "
        f"Eval={len(eval_seqs)} seqs (~{sum(len(s) for s in eval_seqs):,} toks)",
        flush=True,
    )

    # Load full NVFP4 teacher (sim_moe_bits=0 -> quantize from highest-precision official Apache-2.0 weights!)
    teacher = Inkling2TeacherPT.from_pretrained(
        args.teacher_repo,
        device=device,
        offload_experts=True,
        sim_moe_bits=0,
        sim_dense_bits=4,
    )
    print(f"[route3a] Teacher loaded, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Capture FP reference top-32 probs on eval set BEFORE quantization
    print("[route3a] Capturing FP NVFP4 reference logits on eval set...", flush=True)
    ref_probs: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for seq in eval_seqs:
            inp = torch.tensor([seq], device=device, dtype=torch.long)
            normed, _ = teacher.extract_features(inp)
            pos_slice = normed[:, 32::4, :]
            top_ids, top_vals, t_lse = teacher.softcapped_top_k_with_lse(pos_slice, top_k=32)
            probs = torch.exp(top_vals.float() - t_lse.unsqueeze(-1))
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            ref_probs.append((top_ids.cpu(), probs.cpu()))

    # Baseline check: simulated 3-bit RTN (matches current VisualInference MLX-3bit!)
    rtn3_metrics = eval_teacher_kl(teacher, eval_seqs, ref_probs, sim_rtn_bits=3)
    rtn2_metrics = eval_teacher_kl(teacher, eval_seqs, ref_probs, sim_rtn_bits=2)
    print(
        f"[route3a] Baselines vs NVFP4 | 3-bit RTN: {rtn3_metrics} | naive 2-bit RTN: {rtn2_metrics}",
        flush=True,
    )

    # Stage 1: Collect exact looped Hessians
    print("[route3a] Collecting exact 48-visit looped Hessians (w13 full + per-expert w2)...", flush=True)
    h_data = collect_hessians(teacher, calib_seqs, batch_size=4)

    # Stage 2: Quantize all 24 layers to 2-bit GPTQ+AWQ gs=64 -> save bit-exact MLX safetensors per layer!
    cfg = teacher.cfg
    n_layers = cfg.num_hidden_layers
    n_exp = cfg.n_routed_experts
    h_dim = cfg.hidden_size
    inter = cfg.intermediate_size
    gs = args.group_size

    layer_stats: list[dict[str, Any]] = []
    deq_2bit_cache: dict[int, dict[str, torch.Tensor]] = {}
    t_q0 = time.perf_counter()

    for li in range(n_layers):
        t_l = time.perf_counter()
        exp = teacher.layers[li].experts
        h_layer_w13 = h_data["h_w13"][li].to(device)
        layer_diag_w13 = torch.diag(h_layer_w13).clamp(min=1e-8)

        # Layer mean w2 Hessian (for smooth empirical-Bayes shrinkage on rare experts)
        cnts_l = h_data["exp_tok_cnt"][li]  # [128]
        h_w2_l = h_data["h_w2"][li]  # [128, 1152, 1152] CPU
        tot_e_toks = int(cnts_l.sum().item())
        h_w2_mean = h_w2_l.sum(dim=0) / max(1, tot_e_toks)  # [1152, 1152] CPU

        gate_q_np = np.empty((n_exp, inter, h_dim // 16), dtype=np.uint32)
        gate_sc = torch.empty((n_exp, inter, h_dim // gs), dtype=torch.bfloat16)
        gate_bi = torch.empty((n_exp, inter, h_dim // gs), dtype=torch.bfloat16)

        up_q_np = np.empty((n_exp, inter, h_dim // 16), dtype=np.uint32)
        up_sc = torch.empty((n_exp, inter, h_dim // gs), dtype=torch.bfloat16)
        up_bi = torch.empty((n_exp, inter, h_dim // gs), dtype=torch.bfloat16)

        down_q_np = np.empty((n_exp, h_dim, inter // 16), dtype=np.uint32)
        down_sc = torch.empty((n_exp, h_dim, inter // gs), dtype=torch.bfloat16)
        down_bi = torch.empty((n_exp, h_dim, inter // gs), dtype=torch.bfloat16)

        # Keep dequantized BF16 in RAM only during eval? Wait: 24L * 128 * (2304*2304 + 2304*1152)*2 = 49 GB too big!
        # Instead, store compact uint8+bf16 or dequantize on-the-fly from packed tensors during eval!
        w13_mse_sum = 0.0
        w2_mse_sum = 0.0
        w13_weight_sum = 0.0

        eb = 8
        for e0 in range(0, n_exp, eb):
            e1 = min(n_exp, e0 + eb)
            w13_list, h13_list = [], []
            w2_list, h2_list = [], []
            cnts_batch = []
            for ei in range(e0, e1):
                cnt_e = int(cnts_l[ei].item())
                cnts_batch.append(cnt_e)
                if cnt_e >= 8:
                    e_diag = (h_data["exp_diag_w13"][li, ei].to(device) / float(cnt_e)).clamp(min=1e-8)
                    blend = float(cnt_e) / (float(cnt_e) + 64.0)
                    eff_diag = blend * e_diag + (1.0 - blend) * layer_diag_w13
                    scale_vec = torch.sqrt((eff_diag / layer_diag_w13).clamp(0.25, 4.0))
                    h_e13 = h_layer_w13 * (scale_vec.unsqueeze(1) * scale_vec.unsqueeze(0))
                else:
                    h_e13 = h_layer_w13
                w13_bf16 = exp._expert_mat("w13", ei)
                w13_list.append(torch.cat([w13_bf16[0::2, :], w13_bf16[1::2, :]], dim=0))
                h13_list.append(h_e13)

                shrink = float(cnt_e) / (float(cnt_e) + 32.0)
                if cnt_e > 0:
                    h_e2_cpu = (h_w2_l[ei] / float(cnt_e)) * shrink + h_w2_mean * (1.0 - shrink)
                else:
                    h_e2_cpu = h_w2_mean
                w2_list.append(exp._expert_mat("w2", ei))
                h2_list.append(h_e2_cpu.to(device))

            q13_b, sc13_b, bi13_b, mses13 = gptq_quantize_batch(
                torch.stack(w13_list, dim=0), torch.stack(h13_list, dim=0), bits=2, group_size=gs
            )
            q2_b, sc2_b, bi2_b, mses2 = gptq_quantize_batch(
                torch.stack(w2_list, dim=0), torch.stack(h2_list, dim=0), bits=2, group_size=gs
            )
            q13_np = q13_b.cpu().numpy()
            q2_np = q2_b.cpu().numpy()
            sc13_c, bi13_c = sc13_b.cpu(), bi13_b.cpu()
            sc2_c, bi2_c = sc2_b.cpu(), bi2_b.cpu()

            for off, ei in enumerate(range(e0, e1)):
                gate_q_np[ei] = pack_mlx_affine_np(q13_np[off, :inter], bits=2)
                up_q_np[ei] = pack_mlx_affine_np(q13_np[off, inter:], bits=2)
                gate_sc[ei] = sc13_c[off, :inter]
                gate_bi[ei] = bi13_c[off, :inter]
                up_sc[ei] = sc13_c[off, inter:]
                up_bi[ei] = bi13_c[off, inter:]
                down_q_np[ei] = pack_mlx_affine_np(q2_np[off], bits=2)
                down_sc[ei] = sc2_c[off]
                down_bi[ei] = bi2_c[off]
                wt = float(max(cnts_batch[off], 1))
                w13_mse_sum += mses13[off] * wt
                w2_mse_sum += mses2[off] * wt
                w13_weight_sum += wt

        # Save layer's 2-bit MLX safetensors patch
        pre = f"language_model.model.layers.{li}.mlp.switch_mlp"
        layer_tensors = {
            f"{pre}.gate_proj.weight": torch.from_numpy(gate_q_np),
            f"{pre}.gate_proj.scales": gate_sc,
            f"{pre}.gate_proj.biases": gate_bi,
            f"{pre}.up_proj.weight": torch.from_numpy(up_q_np),
            f"{pre}.up_proj.scales": up_sc,
            f"{pre}.up_proj.biases": up_bi,
            f"{pre}.down_proj.weight": torch.from_numpy(down_q_np),
            f"{pre}.down_proj.scales": down_sc,
            f"{pre}.down_proj.biases": down_bi,
        }
        save_file(layer_tensors, str(out_dir / f"layer_{li:02d}_b2.safetensors"))

        # Keep lightweight packed CPU view for fast on-the-fly end-to-end KL evaluation!
        deq_2bit_cache[li] = layer_tensors
        avg_w13_mse = w13_mse_sum / max(w13_weight_sum, 1.0)
        avg_w2_mse = w2_mse_sum / max(w13_weight_sum, 1.0)
        is_core = cfg.core_start <= li < cfg.core_end
        layer_stats.append({
            "layer": li,
            "is_core": is_core,
            "w13_rel_mse": round(avg_w13_mse, 5),
            "w2_rel_mse": round(avg_w2_mse, 5),
            "combined_mse": round(0.5 * (avg_w13_mse + avg_w2_mse), 5),
            "time_s": round(time.perf_counter() - t_l, 1),
        })
        print(
            f"  [quant 2-bit] layer {li:2d}/23 ({'CORE' if is_core else 'OUT '}) | "
            f"w13_mse={avg_w13_mse:.4f} w2_mse={avg_w2_mse:.4f} ({time.perf_counter()-t_l:.1f}s)",
            flush=True,
        )

    # Free 16.3 GB H_w2 CPU RAM now that all 24 layers are quantized!
    del h_data["h_w2"]
    gc.collect()
    print(f"[route3a] All 24 layers quantized to 2-bit GPTQ+AWQ in {time.perf_counter()-t_q0:.1f}s!", flush=True)

    # Stage 3: End-to-end held-out KL & Top-1 evaluation (using fast GPU unpack of our packed 2-bit tensors!)
    def _unpack_mlx_2bit(w_u32: torch.Tensor, sc_bf16: torch.Tensor, bi_bf16: torch.Tensor, dev: torch.device) -> torch.Tensor:
        # w_u32: [N, K//16] uint32 -> [N, K] bf16
        n_r, words = w_u32.shape
        wu = w_u32.to(device=dev, dtype=torch.int64) & 0xFFFFFFFF
        shifts = (torch.arange(16, device=dev, dtype=torch.int64) * 2).view(1, 1, 16)
        q = ((wu.unsqueeze(-1) >> shifts) & 0x3).reshape(n_r, words * 16).float()
        q_blk = q.reshape(n_r, (words * 16) // gs, gs)
        dq = q_blk * sc_bf16.to(device=dev, dtype=torch.float32).unsqueeze(-1) + bi_bf16.to(device=dev, dtype=torch.float32).unsqueeze(-1)
        return dq.reshape(n_r, words * 16).to(torch.bfloat16)

    def _eval_subset_2bit(layers_2bit: set[int], rest_3bit_rtn: bool = True) -> dict[str, float]:
        orig_mats = []
        for li, layer in enumerate(teacher.layers):
            exp = layer.experts
            orig_fn = exp._expert_mat
            orig_mats.append((exp, orig_fn))
            if li in layers_2bit:
                lt = deq_2bit_cache[li]
                pre = f"language_model.model.layers.{li}.mlp.switch_mlp"
                def _make_2b(t_dict, p, dev):
                    def _mat(tag: str, e_id: int) -> torch.Tensor:
                        if tag == "w13":
                            g = _unpack_mlx_2bit(t_dict[f"{p}.gate_proj.weight"][e_id], t_dict[f"{p}.gate_proj.scales"][e_id], t_dict[f"{p}.gate_proj.biases"][e_id], dev)
                            u = _unpack_mlx_2bit(t_dict[f"{p}.up_proj.weight"][e_id], t_dict[f"{p}.up_proj.scales"][e_id], t_dict[f"{p}.up_proj.biases"][e_id], dev)
                            out = torch.empty((g.shape[0] * 2, g.shape[1]), device=dev, dtype=torch.bfloat16)
                            out[0::2, :] = g
                            out[1::2, :] = u
                            return out
                        return _unpack_mlx_2bit(t_dict[f"{p}.down_proj.weight"][e_id], t_dict[f"{p}.down_proj.scales"][e_id], t_dict[f"{p}.down_proj.biases"][e_id], dev)
                    return _mat
                exp._expert_mat = _make_2b(lt, pre, device)
            elif rest_3bit_rtn:
                def _make_3b(of):
                    def _mat(tag: str, e_id: int) -> torch.Tensor:
                        return _sim_affine_quant(of(tag, e_id), bits=3, group_size=64)
                    return _mat
                exp._expert_mat = _make_3b(orig_fn)
        try:
            return eval_teacher_kl(teacher, eval_seqs, ref_probs)
        finally:
            for exp, orig_fn in orig_mats:
                exp._expert_mat = orig_fn

    # Measure true per-layer KL impact (single-layer 2-bit ablation on top of 3-bit RTN? Even faster: rank by combined_mse
    # PLUS verify end-to-end KL of All-24L, 20L/4L, 18L/6L, 16L/8L, 12L-core/12L-outer!)
    # Also prioritize keeping layer 0 and layer 23 + highest MSE layers in mixed candidates.
    ranked_by_mse = sorted(layer_stats, key=lambda x: x["combined_mse"], reverse=True)
    print("[route3a] Running end-to-end held-out KL / Top-1 comparison across mixed configs...", flush=True)
    configs_to_eval = {
        "all24_2bit_gptq": set(range(24)),
        "mix20_2bit_4_3bit_mse": set(range(24)) - {r["layer"] for r in ranked_by_mse[:4]},
        "mix18_2bit_6_3bit_mse": set(range(24)) - {r["layer"] for r in ranked_by_mse[:6]},
        "mix16_2bit_8_3bit_mse": set(range(24)) - {r["layer"] for r in ranked_by_mse[:8]},
        "mix18_2bit_keep_ends_mse": set(range(24)) - ({0, 23} | set([r["layer"] for r in ranked_by_mse if r["layer"] not in (0, 23)][:4])),
        "mix12_core2bit_outer3bit": set(range(6, 18)),
    }
    eval_results: dict[str, Any] = {
        "baseline_3bit_rtn": rtn3_metrics,
        "baseline_2bit_rtn": rtn2_metrics,
    }
    for cname, lset in configs_to_eval.items():
        m = _eval_subset_2bit(lset, rest_3bit_rtn=True)
        # Estimate total model size (GiB): 1.11 GiB Dense/Embed/Head + (n2 * 0.2966 + (24-n2) * 0.4153) GiB MoE
        n2 = len(lset)
        est_gib = round(1.11 + n2 * (7.12 / 24.0) + (24 - n2) * (9.97 / 24.0), 2)
        eval_results[cname] = {**m, "n_2bit_layers": n2, "est_total_gib": est_gib, "layers_3bit": sorted(set(range(24)) - lset)}
        print(f"  [eval] {cname:26s} | KL={m['kl']:.5f} | Top1={m['top1_agree']*100:.2f}% | est={est_gib:.2f} GiB | 3bit={sorted(set(range(24))-lset)}", flush=True)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "calib_seqs": len(calib_seqs),
        "eval_seqs": len(eval_seqs),
        "group_size": gs,
        "total_time_s": round(time.perf_counter() - t_all, 1),
        "layer_stats": layer_stats,
        "ranked_most_sensitive": [r["layer"] for r in ranked_by_mse],
        "eval_results": eval_results,
    }
    (out_dir / "route3a_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[route3a] DONE in {time.perf_counter()-t_all:.1f}s! Report -> {out_dir / 'route3a_report.json'}", flush=True)


if __name__ == "__main__":
    main()
