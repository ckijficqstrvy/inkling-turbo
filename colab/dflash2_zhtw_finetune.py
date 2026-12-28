# SPDX-License-Identifier: Apache-2.0
"""Three-stage Google Colab (G4 96GB / A100 / L4) DFlash 2 zh-TW distillation orchestrator.

Stages:
  1. ``--stage generate``: On-policy target rollouts with official ``thinkingmachines/Inkling-2-Mini`` via vLLM.
  2. ``--stage extract`` : Exact 48-visit PyTorch Teacher prefill extracting ``[5, 23, 41, 48]``
                           hidden states and softcapped top-16 logits into resumable safetensors shards.
  3. ``--stage train``   : Full Fine-Tune (default on G4) or LoRA ``r=64`` (great for L4 ablations),
                           tracking ``val_tau_zh``, ``val_tau_zh_t1``, and ``val_tau_rep``, and exporting
                           a drop-in BF16 checkpoint for local ``inkling-turbo``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import jinja2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dflash2_pt import (  # noqa: E402
    DFlash2DraftModelPT,
    configure_trainable_pt,
    enable_qat_4bit_pt,
    load_dflash2_pt,
    save_dflash2_pt,
)
from inkling2_teacher_pt import (  # noqa: E402
    Inkling2TeacherPT,
    load_frozen_embed_and_head_pt,
)

MODEL_ROLE_PREFIX = "<|message_model|><|content_text|>"
MODEL_ROLE_OPEN = "<|message_model|>"
THOUGHT_TAG = "<|content_thinking|>"
_GEN_TAG_RE = __import__("re").compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


def _render_prompt(
    chat_template: str,
    prompt: str,
    *,
    reasoning_effort: str = "none",
    tools: Optional[list[dict[str, Any]]] = None,
) -> str:
    effort = (reasoning_effort or "none").strip().lower()
    env = jinja2.Environment(autoescape=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    tmpl = env.from_string(_GEN_TAG_RE.sub("", chat_template))
    rendered = tmpl.render(
        messages=[{"role": "user", "content": prompt}],
        reasoning_effort=effort,
        tools=tools,
    )
    if effort == "none" and not tools:
        return rendered + MODEL_ROLE_PREFIX
    return rendered + MODEL_ROLE_OPEN


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def stage_generate(args: argparse.Namespace) -> None:
    """Stage 1: Batch on-policy rollout generation via vLLM with chunked Drive-safe resume."""
    from tokenizers import Tokenizer
    from vllm import LLM, SamplingParams

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmpl_path = Path(hf_hub_download(args.teacher_repo, "chat_template.jinja"))
    tok_path = Path(hf_hub_download(args.teacher_repo, "tokenizer.json"))
    chat_template = tmpl_path.read_text(encoding="utf-8")
    tokenizer = Tokenizer.from_file(str(tok_path))

    llm: Optional[LLM] = None
    pairs = [
        ("val", Path(args.val_prompts), work_dir / "trajectories_val.jsonl"),
        ("train", Path(args.train_prompts), work_dir / "trajectories_train.jsonl"),
    ]
    for split_name, src_path, out_path in pairs:
        if not src_path.exists():
            print(f"[generate] Skipping missing {split_name} prompt file: {src_path}")
            continue
        prompts = _load_jsonl(src_path)
        existing = _load_jsonl(out_path)
        done_ids = {int(r["id"]) for r in existing}
        pending = [r for r in prompts if int(r["id"]) not in done_ids]
        print(
            f"[generate] Split={split_name}: {len(existing)} done, {len(pending)} pending -> {out_path}",
            flush=True,
        )
        if not pending:
            continue

        if llm is None:
            print(f"[generate] Booting vLLM teacher {args.teacher_repo}...", flush=True)
            llm_kwargs: dict[str, Any] = {
                "model": args.teacher_repo,
                "dtype": "bfloat16",
                "max_model_len": args.vllm_max_model_len,
                "gpu_memory_utilization": args.vllm_mem_util,
                "trust_remote_code": bool(args.trust_remote_code),
                "limit_mm_per_prompt": {"image": 0},
            }
            if args.teacher_revision:
                llm_kwargs["revision"] = args.teacher_revision
            llm = LLM(**llm_kwargs)

        # Group by (temperature, reasoning_effort) inside chunks for optimal vLLM throughput
        thought_token_id = tokenizer.token_to_id(THOUGHT_TAG)
        chunk_sz = args.gen_chunk_size
        t0 = time.perf_counter()
        think_total = 0
        think_with_tag = 0
        with out_path.open("a", encoding="utf-8") as fout:
            for start in range(0, len(pending), chunk_sz):
                chunk = pending[start : start + chunk_sz]
                by_key: dict[tuple[float, str], list[dict[str, Any]]] = {}
                for rec in chunk:
                    effort = str(rec.get("reasoning_effort") or args.default_reasoning_effort or "none").strip().lower()
                    by_key.setdefault((float(rec.get("temperature", 0.0)), effort), []).append(rec)

                for (temp, effort), group in by_key.items():
                    rendered_list = [
                        _render_prompt(chat_template, r["prompt"], reasoning_effort=effort)
                        for r in group
                    ]
                    gen_max = (
                        max(args.max_gen_tokens, args.max_think_gen_tokens)
                        if effort != "none"
                        else args.max_gen_tokens
                    )
                    sp = SamplingParams(
                        temperature=temp,
                        top_p=0.95 if temp > 0.0 else 1.0,
                        max_tokens=gen_max,
                        stop_token_ids=[200006, 200010, 199999],
                    )
                    outputs = llm.generate(rendered_list, sp, use_tqdm=False)
                    for rec, rtxt, out in zip(group, rendered_list, outputs):
                        p_ids = tokenizer.encode(rtxt).ids
                        c_ids = list(out.outputs[0].token_ids)
                        if len(c_ids) < 12:
                            continue
                        has_thought = bool(thought_token_id is not None and thought_token_id in c_ids)
                        if effort != "none":
                            think_total += 1
                            if has_thought:
                                think_with_tag += 1
                        row = {
                            "id": rec["id"],
                            "domain": rec["domain"],
                            "source": rec.get("source", ""),
                            "temperature": temp,
                            "reasoning_effort": effort,
                            "has_thought": has_thought,
                            "prompt_ids": p_ids,
                            "completion_ids": c_ids,
                        }
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                done_now = min(start + chunk_sz, len(pending))
                think_note = (
                    f" | thought_tag={think_with_tag}/{think_total} ({100.0 * think_with_tag / think_total:.1f}%)"
                    if think_total > 0
                    else ""
                )
                print(
                    f"  [generate/{split_name}] {done_now}/{len(pending)} "
                    f"({time.perf_counter() - t0:.1f}s){think_note}",
                    flush=True,
                )


def _quantize_hidden_int8(h: torch.Tensor, n_layers: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize concatenated `[T, n_layers * H]` target hidden states per-token per-layer to INT8."""
    t_len, flat_dim = h.shape
    h_f = h.float().reshape(t_len, n_layers, flat_dim // n_layers)
    amax = h_f.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp(min=1e-6)
    q = torch.round(h_f / scale).clamp(-127, 127).to(torch.int8).reshape(t_len, flat_dim).contiguous()
    return q, scale.squeeze(-1).to(torch.float16).contiguous()


def _dequantize_hidden_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize `[T, n_layers * H]` INT8 hidden states using `[T, n_layers]` FP16 scales."""
    t_len, flat_dim = q.shape
    n_layers = scale.shape[-1]
    dq = q.reshape(t_len, n_layers, flat_dim // n_layers).float() * scale.float().unsqueeze(-1)
    return dq.reshape(t_len, flat_dim).to(torch.bfloat16)


def _extract_split(
    teacher: Inkling2TeacherPT,
    traj_path: Path,
    shard_dir: Path,
    *,
    is_val: bool,
    max_seq_len: int,
    shard_size: int,
    batch_size: int,
    top_k: int,
    shard_dtype: str = "int8",
) -> int:
    records = _load_jsonl(traj_path)
    usable = []
    for rec in records:
        p_ids = rec["prompt_ids"]
        c_ids = rec["completion_ids"]
        if len(p_ids) >= max_seq_len - 16 or len(c_ids) < 12:
            continue
        full_ids = (p_ids + c_ids)[:max_seq_len]
        if len(full_ids) < len(p_ids) + 10:
            continue
        usable.append(
            {
                "id": int(rec["id"]),
                "domain": rec["domain"],
                "temperature": float(rec.get("temperature", 0.0)),
                "is_think": 1 if str(rec.get("reasoning_effort", "none")).strip().lower() != "none" else 0,
                "p_len": len(p_ids),
                "full_ids": full_ids,
            }
        )

    # Sort by length so right-padded batches have near-zero padding waste while staying 100% causal
    usable.sort(key=lambda r: len(r["full_ids"]))
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(usable) + shard_size - 1) // shard_size
    t0 = time.perf_counter()
    saved_samples = 0

    for s_idx in range(n_shards):
        shard_path = shard_dir / f"shard_{s_idx:04d}.safetensors"
        sub = usable[s_idx * shard_size : (s_idx + 1) * shard_size]
        if shard_path.exists():
            saved_samples += len(sub)
            continue

        tensors: dict[str, torch.Tensor] = {}
        local_idx = 0
        b0 = 0
        while b0 < len(sub):
            # Length-aware dynamic batch sizing on L4: pack more short sequences per expert dequant!
            # Peak activation memory scales ~linearly with B * max_l (safe up to 4 * 1024 = 4096 tokens on 22GB L4).
            est_l = len(sub[min(len(sub) - 1, b0 + batch_size - 1)]["full_ids"])
            if est_l <= 512:
                dyn_bs = max(batch_size, 8)
            elif est_l <= 768:
                dyn_bs = max(batch_size, 6)
            else:
                dyn_bs = batch_size
            batch = sub[b0 : b0 + dyn_bs]
            # Clamp if the longest sequence in this expanded slice would exceed token budget (4096)
            while len(batch) > batch_size and len(batch) * len(batch[-1]["full_ids"]) > 4096:
                batch = batch[:-1]
            b0 += len(batch)
            max_l = max(len(r["full_ids"]) for r in batch)
            inp = torch.zeros((len(batch), max_l), device=teacher.device, dtype=torch.long)
            for bi, r in enumerate(batch):
                ids = r["full_ids"]
                inp[bi, : len(ids)] = torch.tensor(ids, device=teacher.device, dtype=torch.long)

            normed, target_hidden = teacher.extract_features(inp)
            for bi, r in enumerate(batch):
                total_l = len(r["full_ids"])
                p_len = r["p_len"]
                gen_norm = normed[bi : bi + 1, p_len - 1 : total_l - 1, :]
                top_ids, top_vals, t_lse = teacher.softcapped_top_k_with_lse(gen_norm, top_k=top_k)

                key_pre = f"s{local_idx:04d}"
                tensors[f"{key_pre}.token_ids"] = torch.tensor(r["full_ids"], dtype=torch.int32)
                th_slice = target_hidden[bi, :total_l]
                if shard_dtype == "int8":
                    q_h, s_h = _quantize_hidden_int8(th_slice)
                    tensors[f"{key_pre}.target_hidden"] = q_h.cpu()
                    tensors[f"{key_pre}.target_hidden_scale"] = s_h.cpu()
                else:
                    tensors[f"{key_pre}.target_hidden"] = th_slice.cpu().to(torch.bfloat16).contiguous()
                tensors[f"{key_pre}.top_ids"] = top_ids[0].cpu()
                tensors[f"{key_pre}.top_logits"] = top_vals[0].cpu()
                tensors[f"{key_pre}.teacher_lse"] = t_lse[0].cpu()
                is_zh = 1 if str(r["domain"]).startswith("zh_tw") else 0
                tensors[f"{key_pre}.meta"] = torch.tensor(
                    [p_len, 1 if is_val else 0, is_zh, int(round(r["temperature"] * 100)), int(r["is_think"])],
                    dtype=torch.int32,
                )
                local_idx += 1
                saved_samples += 1

        tmp_path = shard_path.with_suffix(".tmp")
        save_file(tensors, str(tmp_path))
        tmp_path.replace(shard_path)
        print(
            f"  [extract/{'val' if is_val else 'train'}] shard {s_idx+1}/{n_shards} "
            f"({saved_samples}/{len(usable)} samples, {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    return saved_samples


def stage_extract(args: argparse.Namespace) -> None:
    """Stage 2: Extract [5, 23, 41, 48] hidden features + softcapped top-64 logits to safetensors shards."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[extract] Loading Inkling2TeacherPT on {device} "
        f"(offload_experts={args.offload_experts}, cpu_offload={args.cpu_offload_experts}, "
        f"sim_moe_bits={args.sim_moe_bits}, sim_dense_bits={args.sim_dense_bits})...",
        flush=True,
    )
    teacher = Inkling2TeacherPT.from_pretrained(
        args.teacher_repo,
        device=device,
        offload_experts=args.offload_experts,
        cpu_offload_experts=args.cpu_offload_experts,
        sim_moe_bits=args.sim_moe_bits,
        sim_dense_bits=args.sim_dense_bits,
    )
    work_dir = Path(args.work_dir)
    shard_root = Path(args.shard_dir)
    val_traj = work_dir / "trajectories_val.jsonl"
    train_traj = work_dir / "trajectories_train.jsonl"

    if val_traj.exists():
        _extract_split(
            teacher,
            val_traj,
            shard_root / "val",
            is_val=True,
            max_seq_len=args.max_seq_len,
            shard_size=args.shard_size,
            batch_size=args.extract_batch_size,
            top_k=args.top_k,
            shard_dtype=args.shard_dtype,
        )
    if train_traj.exists():
        _extract_split(
            teacher,
            train_traj,
            shard_root / "train",
            is_val=False,
            max_seq_len=args.max_seq_len,
            shard_size=args.shard_size,
            batch_size=args.extract_batch_size,
            top_k=args.top_k,
            shard_dtype=args.shard_dtype,
        )


class _ShardSampleStore:
    """Memory-bounded LRU cache over extracted safetensors shards."""

    def __init__(self, split_dir: Path, max_cached_shards: int = 4) -> None:
        self.split_dir = split_dir
        self.max_cached_shards = max_cached_shards
        self._cache: OrderedDict[Path, dict[str, torch.Tensor]] = OrderedDict()
        self.index: list[tuple[Path, str, int, int, bool, float, bool]] = []

        for sf in sorted(split_dir.glob("shard_*.safetensors")):
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                meta_keys = sorted(k for k in f.keys() if k.endswith(".meta"))
                for mk in meta_keys:
                    pre = mk[: -len(".meta")]
                    meta = f.get_tensor(mk).tolist()
                    tok_shape = f.get_slice(f"{pre}.token_ids").get_shape()
                    p_len = int(meta[0])
                    is_zh = bool(meta[2])
                    temp = float(meta[3]) / 100.0 if len(meta) > 3 else 0.0
                    is_think = bool(meta[4]) if len(meta) > 4 else False
                    total_len = int(tok_shape[0])
                    if total_len >= p_len + 10:
                        self.index.append((sf, pre, p_len, total_len, is_zh, temp, is_think))

    def _load_shard(self, path: Path) -> dict[str, torch.Tensor]:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        data: dict[str, torch.Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                data[k] = f.get_tensor(k)
        self._cache[path] = data
        if len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return data

    def get(self, idx: int) -> dict[str, torch.Tensor | int | bool | float]:
        sf, pre, p_len, total_len, is_zh, temp, is_think = self.index[idx]
        d = self._load_shard(sf)
        ids_key = f"{pre}.top_ids" if f"{pre}.top_ids" in d else f"{pre}.top16_ids"
        logits_key = f"{pre}.top_logits" if f"{pre}.top_logits" in d else f"{pre}.top16_logits"
        rec: dict[str, Any] = {
            "token_ids": d[f"{pre}.token_ids"],
            "target_hidden": d[f"{pre}.target_hidden"],
            "top_ids": d[ids_key],
            "top_logits": d[logits_key],
            "p_len": p_len,
            "total_len": total_len,
            "is_zh": is_zh,
            "temperature": temp,
            "is_think": is_think,
        }
        lse_key = f"{pre}.teacher_lse"
        if lse_key in d:
            rec["teacher_lse"] = d[lse_key]
        scale_key = f"{pre}.target_hidden_scale"
        if scale_key in d:
            rec["target_hidden_scale"] = d[scale_key]
        return rec


def _collate_anchor_batch(
    samples: list[tuple[dict[str, Any], int]],
    *,
    mask_id: int,
    block_size: int,
    max_ctx: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    gamma = block_size - 1
    b = len(samples)
    ctxs = []
    ctx_lens = []
    queries = torch.full((b, block_size), mask_id, dtype=torch.long)
    targets = torch.zeros((b, gamma), dtype=torch.long)
    preds = torch.zeros((b, gamma), dtype=torch.long)
    top_k = int(samples[0][0]["top_ids"].shape[-1])
    has_lse = "teacher_lse" in samples[0][0]
    t_ids = torch.zeros((b, gamma, top_k), dtype=torch.long)
    t_logits = torch.zeros((b, gamma, top_k), dtype=torch.float32)
    t_lse = torch.zeros((b, gamma), dtype=torch.float32) if has_lse else None

    for i, (rec, anchor) in enumerate(samples):
        p_len = int(rec["p_len"])
        gen_off = anchor - p_len
        ctx_start = max(0, anchor - max_ctx)
        ch = rec["target_hidden"][ctx_start:anchor]  # [C_i, 4*H]
        th_scale = rec.get("target_hidden_scale")
        if th_scale is not None:
            ch = _dequantize_hidden_int8(ch, th_scale[ctx_start:anchor])
        ctxs.append(ch)
        ctx_lens.append(ch.shape[0])

        toks = rec["token_ids"][anchor : anchor + block_size].long()
        queries[i, 0] = toks[0]
        targets[i] = toks[1:]
        preds[i] = toks[:gamma]
        t_ids[i] = rec["top_ids"][gen_off + 1 : gen_off + block_size].long()
        t_logits[i] = rec["top_logits"][gen_off + 1 : gen_off + block_size].float()
        if t_lse is not None:
            t_lse[i] = rec["teacher_lse"][gen_off + 1 : gen_off + block_size].float()

    max_c = max(ctx_lens)
    hid_dim = ctxs[0].shape[-1]
    ctx_hidden = torch.zeros((b, max_c, hid_dim), dtype=ctxs[0].dtype)
    ctx_mask = torch.zeros((b, max_c), dtype=torch.bool)
    # Left-pad context so final token sits cleanly adjacent to the draft block
    for i, (ch, clen) in enumerate(zip(ctxs, ctx_lens)):
        ctx_hidden[i, max_c - clen :] = ch
        ctx_mask[i, max_c - clen :] = True

    out = {
        "queries": queries.to(device),
        "ctx_hidden": ctx_hidden.to(device),
        "ctx_mask": ctx_mask.to(device),
        "targets": targets.to(device),
        "preds": preds.to(device),
        "t_ids": t_ids.to(device),
        "t_logits": t_logits.to(device),
    }
    if t_lse is not None:
        out["t_lse"] = t_lse.to(device)
    return out


def _build_empirical_shortlist_from_store(
    store: _ShardSampleStore,
    vocab_size: int,
    target_size: int,
    out_path: Path,
) -> Path:
    """Build a true empirical-frequency bilingual shortlist (`shortlist_48k.npy`) from all training shards."""
    from collections import Counter
    import numpy as np

    counts: Counter[int] = Counter()
    for sf in sorted(store.split_dir.glob("shard_*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".token_ids"):
                    arr = f.get_tensor(k).tolist()
                    counts.update(t for t in arr if 0 <= t < vocab_size)
                elif k.endswith(".top_ids"):
                    arr = f.get_tensor(k)[:, :4].reshape(-1).tolist()
                    counts.update(t for t in arr if 0 <= t < vocab_size)

    sel: set[int] = set(range(0, min(512, vocab_size)))
    sel.update(range(max(0, vocab_size - 128), vocab_size))
    for tid, _ in counts.most_common():
        if len(sel) >= target_size:
            break
        sel.add(int(tid))
    # Backfill remaining slots with decoded-BPE bilingual shortlist (zh-TW + EN + Code/JSON)
    # rather than raw IDs 0..N so unseen CJK/code tokens never fall outside the shortlist.
    if len(sel) < target_size:
        try:
            repo_src = Path(__file__).resolve().parents[1] / "src"
            if str(repo_src) not in sys.path:
                sys.path.insert(0, str(repo_src))
            from tokenizers import Tokenizer
            from inkling_turbo.shortlist import build_bilingual_shortlist

            tok_path = Path(hf_hub_download("thinkingmachines/Inkling-2-Mini", "tokenizer.json"))
            tok = Tokenizer.from_file(str(tok_path))
            for tid in build_bilingual_shortlist(tok, vocab_size, target_size=target_size).tolist():
                if len(sel) >= target_size:
                    break
                sel.add(int(tid))
        except Exception:
            pass
    for tid in range(vocab_size):
        if len(sel) >= target_size:
            break
        sel.add(tid)

    arr_np = np.array(sorted(sel)[:target_size], dtype=np.int32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), arr_np)
    total_occ = sum(counts.values())
    sel_set = set(arr_np.tolist())
    hit_occ = sum(c for tid, c in counts.items() if tid in sel_set)
    cov = 100.0 * hit_occ / max(1, total_occ)
    print(f"[shortlist] Saved {len(arr_np)} empirical tokens -> {out_path} (train coverage={cov:.2f}%)", flush=True)
    return out_path


def _batch_loss(
    draft: DFlash2DraftModelPT,
    embed_fn,
    lm_head: torch.nn.Linear,
    batch: dict[str, torch.Tensor],
    *,
    valid_vocab: int,
    pos_weights: torch.Tensor,
    ce_weight: float = 0.0,
    sched_sample_prob: float = 0.0,
    use_student_union: bool = True,
) -> tuple[torch.Tensor, float]:
    h_pred = draft.hidden_states(
        batch["queries"],
        batch["ctx_hidden"],
        embed_fn,
        logits_start=1,
        ctx_valid_mask=batch["ctx_mask"],
    )
    raw_logits = lm_head(h_pred.to(lm_head.weight.dtype))
    if draft.config.output_multiplier != 1.0:
        raw_logits = raw_logits * draft.config.output_multiplier
    unary_logits = raw_logits[..., :valid_vocab].float()  # [B, gamma, V]

    cap = float(draft.config.final_logit_softcapping or 30.0)
    t_ids = batch["t_ids"]
    capped_unary = torch.tanh(unary_logits / cap) * cap
    lse = torch.logsumexp(capped_unary, dim=-1, keepdim=True)
    draft_top_lp = torch.gather(capped_unary, -1, t_ids) - lse

    if "t_lse" in batch:
        # Unbiased full-vocab forward KL with exact remaining tail bucket
        t_lp = batch["t_logits"] - batch["t_lse"].unsqueeze(-1)
        t_probs = torch.exp(t_lp)
        t_tail = torch.clamp(1.0 - t_probs.sum(dim=-1), min=0.0)
        d_p_sum = torch.exp(draft_top_lp).sum(dim=-1)
        d_tail_lp = torch.log(torch.clamp(1.0 - d_p_sum, min=1e-7))
        kl_top = torch.sum(t_probs * (t_lp - draft_top_lp), dim=-1)
        kl_tail = torch.where(
            t_tail > 1e-7,
            t_tail * (torch.log(torch.clamp(t_tail, min=1e-7)) - d_tail_lp),
            torch.zeros_like(t_tail),
        )
        kl_per_pos = kl_top + kl_tail
    else:
        t_probs = F.softmax(batch["t_logits"], dim=-1)
        kl_per_pos = torch.sum(
            t_probs * (torch.log(torch.clamp(t_probs, min=1e-12)) - draft_top_lp), dim=-1
        )
    kl_loss = torch.mean(torch.sum(pos_weights[None, :] * kl_per_pos, dim=-1))

    # CandidateSelector loss: fix Exposure Bias via Student-TopK ∪ Teacher-TopK + Scheduled Sampling!
    sel = draft.candidate_selector
    bsz, gamma = batch["preds"].shape
    sel_k = min(int(sel.top_k), int(t_ids.shape[-1]))
    h_proj = sel.hidden_projection(h_pred).float()  # [B, gamma, rank]

    if use_student_union:
        # Build per-position candidate pool: Teacher top-K + Student's own top-8 (zero-prob for non-teacher extras)
        with torch.no_grad():
            s_top_ids = torch.topk(unary_logits.detach(), k=min(8, valid_vocab), dim=-1).indices  # [B, G, 8]
            t_ids_sel = t_ids[..., :sel_k]  # [B, G, sel_k]
            # Mask out duplicates from s_top_ids that already exist in t_ids_sel
            is_dup = (s_top_ids.unsqueeze(-1) == t_ids_sel.unsqueeze(-2)).any(dim=-1)  # [B, G, 8]
            cand_ids = torch.cat([t_ids_sel, s_top_ids], dim=-1)  # [B, G, sel_k + 8]
            dup_mask = torch.cat(
                [torch.zeros_like(t_ids_sel, dtype=torch.bool), is_dup], dim=-1
            )
            # Teacher probabilities over cand_ids (teacher top-K gets softmax mass; student-only distractors get 0)
            t_probs_base = F.softmax(batch["t_logits"][..., :sel_k], dim=-1)
            t_probs_ext = torch.cat(
                [t_probs_base, torch.zeros((bsz, gamma, s_top_ids.shape[-1]), device=t_probs_base.device)],
                dim=-1,
            )
    else:
        cand_ids = t_ids[..., :sel_k]
        dup_mask = None
        t_probs_ext = F.softmax(batch["t_logits"][..., :sel_k], dim=-1)

    u_cand = torch.gather(unary_logits, -1, cand_ids)
    with torch.set_grad_enabled(sel.predecessor_codebook.requires_grad):
        s_emb = F.embedding(cand_ids, sel.successor_codebook).float()

    if sched_sample_prob > 0.0 and draft.training:
        # Sequential Markov rollout with Scheduled Sampling: cures pos 2..7 exposure bias!
        prev_tok = batch["preds"][:, 0]
        sel_kl_list = []
        for pos in range(gamma):
            with torch.set_grad_enabled(sel.predecessor_codebook.requires_grad):
                p_emb_p = F.embedding(prev_tok, sel.predecessor_codebook).float()[:, None, :]
            edges_p = torch.sum(p_emb_p * h_proj[:, pos, None, :] * s_emb[:, pos], dim=-1)
            scores_p = torch.tanh((u_cand[:, pos] + edges_p) / cap) * cap
            if dup_mask is not None:
                scores_p = scores_p.masked_fill(dup_mask[:, pos], -1e4)
            lp_p = scores_p - torch.logsumexp(scores_p, dim=-1, keepdim=True)
            tp_p = t_probs_ext[:, pos]
            kl_p = torch.sum(
                torch.where(tp_p > 1e-12, tp_p * (torch.log(torch.clamp(tp_p, min=1e-12)) - lp_p), torch.zeros_like(lp_p)),
                dim=-1,
            )
            sel_kl_list.append(kl_p)
            if pos + 1 < gamma:
                with torch.no_grad():
                    stu_pred = torch.gather(cand_ids[:, pos], 1, torch.argmax(scores_p, dim=-1, keepdim=True)).squeeze(1)
                    use_stu = torch.rand((bsz,), device=prev_tok.device) < sched_sample_prob
                    prev_tok = torch.where(use_stu, stu_pred, batch["preds"][:, pos + 1])
        sel_kl_pos = torch.stack(sel_kl_list, dim=1)
    else:
        with torch.set_grad_enabled(sel.predecessor_codebook.requires_grad):
            p_emb = F.embedding(batch["preds"], sel.predecessor_codebook).float()[:, :, None, :]
        edges = torch.sum(p_emb * h_proj[:, :, None, :] * s_emb, dim=-1)
        sel_scores = torch.tanh((u_cand + edges) / cap) * cap
        if dup_mask is not None:
            sel_scores = sel_scores.masked_fill(dup_mask, -1e4)
        sel_lp = sel_scores - torch.logsumexp(sel_scores, dim=-1, keepdim=True)
        sel_kl_pos = torch.sum(
            torch.where(t_probs_ext > 1e-12, t_probs_ext * (torch.log(torch.clamp(t_probs_ext, min=1e-12)) - sel_lp), torch.zeros_like(sel_lp)),
            dim=-1,
        )

    sel_kl = torch.mean(torch.sum(pos_weights[None, :] * sel_kl_pos, dim=-1))

    total = kl_loss + 0.55 * sel_kl
    if ce_weight > 0.0:
        target_lp = torch.gather(capped_unary, -1, batch["targets"].unsqueeze(-1)).squeeze(-1) - lse.squeeze(-1)
        ce_loss = -torch.mean(torch.sum(pos_weights[None, :] * target_lp, dim=-1))
        total = total + ce_weight * ce_loss

    with torch.no_grad():
        p1 = (torch.argmax(unary_logits[:, 0], dim=-1) == t_ids[:, 0, 0]).float().mean().item()
    return total, p1


@torch.no_grad()
def _run_validation(
    draft: DFlash2DraftModelPT,
    embed_fn,
    lm_head: torch.nn.Linear,
    val_store: _ShardSampleStore,
    *,
    valid_vocab: int,
    pos_weights: torch.Tensor,
    max_ctx: int,
    device: torch.device,
) -> dict[str, float]:
    draft.eval()
    bs = draft.config.block_size
    gamma = bs - 1
    mask_id = draft.config.mask_token_id
    cap = float(draft.config.final_logit_softcapping or 30.0)
    rng = random.Random(999)

    v_losses: list[float] = []
    zh_taus: list[float] = []
    zh_t1_taus: list[float] = []
    think_taus: list[float] = []
    think_t1_taus: list[float] = []
    rep_taus: list[float] = []

    val_samples: list[tuple[dict[str, Any], int]] = []
    for idx in range(len(val_store.index)):
        rec = val_store.get(idx)
        lo, hi = int(rec["p_len"]), int(rec["total_len"]) - bs - 1
        if hi <= lo:
            continue
        for _ in range(2):
            val_samples.append((rec, rng.randint(lo, hi)))

    for b0 in range(0, len(val_samples), 16):
        chunk = val_samples[b0 : b0 + 16]
        batch = _collate_anchor_batch(
            chunk, mask_id=mask_id, block_size=bs, max_ctx=max_ctx, device=device
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss, _ = _batch_loss(draft, embed_fn, lm_head, batch, valid_vocab=valid_vocab, pos_weights=pos_weights)
            v_losses.append(float(loss.item()))

            h_p = draft.hidden_states(
                batch["queries"], batch["ctx_hidden"], embed_fn, logits_start=1, ctx_valid_mask=batch["ctx_mask"]
            )
            raw_l = lm_head(h_p.to(lm_head.weight.dtype))
            if draft.config.output_multiplier != 1.0:
                raw_l = raw_l * draft.config.output_multiplier

            pred_greedy, _, _ = draft.candidate_selector.select(
                h_p, raw_l, batch["queries"][:, 0], temperature=0.0, post_softcap=cap,
                softcap_mode=draft.config.selector_softcap_mode, valid_vocab_size=valid_vocab,
            )
        t_top1 = batch["t_ids"][:, :, 0]

        # Exact t=1.0 speculative acceptance length using full-vocab softmax
        unary_logits = raw_l[..., :valid_vocab].float()
        capped_unary = torch.tanh(unary_logits / cap) * cap
        q_full = F.softmax(capped_unary, dim=-1)
        q_top = torch.gather(q_full, -1, batch["t_ids"])
        if "t_lse" in batch:
            p_top = torch.exp(batch["t_logits"] - batch["t_lse"].unsqueeze(-1))
            p_tail = torch.clamp(1.0 - p_top.sum(dim=-1), min=0.0)
            q_tail = torch.clamp(1.0 - q_top.sum(dim=-1), min=0.0)
            alpha = torch.minimum(p_top, q_top).sum(dim=-1) + torch.minimum(p_tail, q_tail) * 0.5
        else:
            p_top = F.softmax(batch["t_logits"], dim=-1)
            alpha = torch.minimum(p_top, q_top).sum(dim=-1)
        exp_t1_tau = (1.0 + torch.cumprod(alpha, dim=-1).sum(dim=-1)).cpu().tolist()

        pg_list = pred_greedy.cpu().tolist()
        t1_list = t_top1.cpu().tolist()
        for (rec, _), pg, t1, et1 in zip(chunk, pg_list, t1_list, exp_t1_tau):
            mg = next((k for k in range(gamma) if pg[k] != t1[k]), gamma)
            if rec.get("is_think"):
                think_taus.append(float(mg + 1))
                think_t1_taus.append(float(et1))
            elif rec["is_zh"]:
                zh_taus.append(float(mg + 1))
                zh_t1_taus.append(float(et1))
            else:
                rep_taus.append(float(mg + 1))

    draft.train()
    zh_g = sum(zh_taus) / max(len(zh_taus), 1)
    zh_t1 = sum(zh_t1_taus) / max(len(zh_t1_taus), 1)
    think_g = sum(think_taus) / max(len(think_taus), 1)
    think_t1 = sum(think_t1_taus) / max(len(think_t1_taus), 1)
    rep_g = sum(rep_taus) / max(len(rep_taus), 1)
    if think_taus:
        score = 0.25 * zh_g + 0.25 * zh_t1 + 0.20 * think_g + 0.20 * think_t1 + 0.10 * rep_g
    else:
        score = 0.40 * zh_g + 0.45 * zh_t1 + 0.15 * rep_g
    return {
        "val_loss": sum(v_losses) / max(len(v_losses), 1),
        "val_tau_zh": zh_g,
        "val_tau_zh_t1": zh_t1,
        "val_tau_think": think_g,
        "val_tau_think_t1": think_t1,
        "val_tau_rep": rep_g,
        "score": score,
    }


def stage_train(args: argparse.Namespace) -> None:
    """Stage 3: Train DFlash 2 (Full Fine-Tune or LoRA) with periodic val_tau checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shard_root = Path(args.shard_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_store = _ShardSampleStore(shard_root / "train", max_cached_shards=args.max_cached_shards)
    val_store = _ShardSampleStore(shard_root / "val", max_cached_shards=max(2, args.max_cached_shards // 2))
    if not train_store.index or not val_store.index:
        raise RuntimeError(f"Empty train/val shards under {shard_root}. Run --stage extract first.")

    think_ids = [i for i, item in enumerate(train_store.index) if item[6]]
    zh_ids = [i for i, item in enumerate(train_store.index) if item[4] and not item[6]]
    rep_ids = [i for i, item in enumerate(train_store.index) if not item[4] and not item[6]]
    non_think_zh = zh_ids or [i for i, item in enumerate(train_store.index) if item[4]]
    non_think_rep = rep_ids or [i for i, item in enumerate(train_store.index) if not item[4]]
    print(
        f"[train] Loaded shards: {len(train_store.index)} train "
        f"(think={len(think_ids)}, zh={len(zh_ids)}, rep={len(rep_ids)}), "
        f"{len(val_store.index)} val",
        flush=True,
    )

    draft_dtype = torch.float32 if args.master_fp32 else torch.bfloat16
    draft, base_dir = load_dflash2_pt(args.draft_repo, device=device, dtype=draft_dtype)
    embed_fn, lm_head, unpadded_vocab, _ = load_frozen_embed_and_head_pt(
        args.teacher_repo, device=device, dtype=torch.bfloat16
    )
    n_trainable = configure_trainable_pt(
        draft,
        mode=args.mode,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_rank * 2.0,
        train_convs=not args.freeze_convs,
        train_codebooks=args.train_codebooks,
    )
    if args.qat_4bit:
        n_qat = enable_qat_4bit_pt(draft, bits=4, group_size=64)
        print(f"[train] Enabled 4-bit affine gs=64 STE QAT on {n_qat} trunk Linear layers", flush=True)
    print(f"[train] Mode={args.mode}, trainable={n_trainable / 1e6:.2f}M params", flush=True)

    valid_vocab = min(draft.candidate_selector.vocab_size, unpadded_vocab)
    if args.build_shortlist > 0:
        _build_empirical_shortlist_from_store(
            train_store, valid_vocab, args.build_shortlist, out_dir / "shortlist_empirical.npy"
        )

    # Optional Stock-Anchor L2 regularization reference & EMA shadow weights (stored on CPU to save VRAM!)
    anchor_ref: Optional[dict[str, torch.Tensor]] = None
    if args.anchor_reg > 0.0:
        anchor_ref = {
            k: p.detach().to(device="cpu", dtype=torch.bfloat16).clone()
            for k, p in draft.named_parameters()
            if p.requires_grad and "codebook" not in k
        }
    ema_state: Optional[dict[str, torch.Tensor]] = None
    if args.ema_decay > 0.0:
        ema_state = {
            k: p.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, p in draft.named_parameters()
            if p.requires_grad
        }
    bs = draft.config.block_size
    gamma = bs - 1
    mask_id = draft.config.mask_token_id
    pos_weights = torch.tensor([math.exp(-args.pos_decay * k) for k in range(gamma)], device=device)
    pos_weights = pos_weights / pos_weights.sum()

    cb_params = [
        draft.candidate_selector.predecessor_codebook,
        draft.candidate_selector.successor_codebook,
    ]
    cb_ids = {id(p) for p in cb_params}
    main_params = [p for p in draft.parameters() if p.requires_grad and id(p) not in cb_ids]
    param_groups = [{"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay}]
    if args.train_codebooks:
        param_groups.append({"params": cb_params, "lr": args.cb_lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    warmup_steps = max(1, int(args.steps * 0.05))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_step = 0
    best_score = -1.0
    ckpt_path = out_dir / "latest_trainer.pt"
    if ckpt_path.exists() and not args.no_resume:
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        except Exception as exc:
            if not args.allow_unsafe_resume:
                raise RuntimeError(
                    f"Safe torch.load(weights_only=True) failed for {ckpt_path}: {exc}. "
                    "Only pass --allow-unsafe-resume if you fully trust this local checkpoint file."
                ) from exc
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        draft.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        best_score = float(ckpt["best_score"])
        print(f"[train] Resumed from {ckpt_path} at step={start_step}, best_score={best_score:.3f}", flush=True)

    if start_step == 0:
        v0 = _run_validation(
            draft, embed_fn, lm_head, val_store, valid_vocab=valid_vocab, pos_weights=pos_weights, max_ctx=args.max_ctx, device=device
        )
        best_score = v0["score"]
        print(
            f"[step    0/{args.steps}] val_loss={v0['val_loss']:.4f} | "
            f"zh_g={v0['val_tau_zh']:.3f} | zh_t1={v0['val_tau_zh_t1']:.3f} | "
            f"think_g={v0['val_tau_think']:.3f} | think_t1={v0['val_tau_think_t1']:.3f} | "
            f"rep={v0['val_tau_rep']:.3f} | score={best_score:.3f}",
            flush=True,
        )
        save_dflash2_pt(draft, base_dir, out_dir / "best")
        sl_src = out_dir / "shortlist_empirical.npy"
        if sl_src.exists():
            import shutil as _shutil
            _shutil.copy2(sl_src, out_dir / "best" / "shortlist_empirical.npy")

    rng = random.Random(2026 + start_step)
    draft.train()
    t0 = time.perf_counter()

    for step in range(start_step + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_p1 = 0.0
        for _ in range(args.grad_accum):
            samples: list[tuple[dict[str, Any], int]] = []
            anchors_per = max(1, int(args.anchors_per_sample))
            n_trajs = max(1, (args.batch_size + anchors_per - 1) // anchors_per)
            for _ in range(n_trajs):
                if think_ids and (not (zh_ids or rep_ids) or rng.random() < args.think_ratio):
                    pool = think_ids
                else:
                    pool = non_think_zh if (non_think_zh and (not non_think_rep or rng.random() < args.zh_ratio)) else non_think_rep
                rec = train_store.get(rng.choice(pool))
                lo, hi = int(rec["p_len"]), int(rec["total_len"]) - bs - 1
                span = max(0, hi - lo)
                if anchors_per == 1 or span < anchors_per:
                    samples.append((rec, rng.randint(lo, max(lo, hi))))
                else:
                    # Dense stratified multi-anchor sampling across the trajectory!
                    seg = span / anchors_per
                    for ak in range(anchors_per):
                        if len(samples) >= args.batch_size:
                            break
                        a_lo = lo + int(ak * seg)
                        a_hi = min(hi, lo + max(int((ak + 1) * seg) - 1, int(ak * seg)))
                        samples.append((rec, rng.randint(a_lo, max(a_lo, a_hi))))
            samples = samples[: args.batch_size]
            batch = _collate_anchor_batch(
                samples, mask_id=mask_id, block_size=bs, max_ctx=args.max_ctx, device=device
            )
            ss_ramp = min(1.0, step / max(1, int(args.steps * 0.35)))
            eff_ss = float(args.sched_sample_prob) * ss_ramp
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, p1 = _batch_loss(
                    draft,
                    embed_fn,
                    lm_head,
                    batch,
                    valid_vocab=valid_vocab,
                    pos_weights=pos_weights,
                    ce_weight=args.ce_weight,
                    sched_sample_prob=eff_ss,
                    use_student_union=not args.no_student_union,
                )
            if anchor_ref is not None and args.anchor_reg > 0.0:
                reg = torch.tensor(0.0, device=device, dtype=torch.float32)
                for k, p in draft.named_parameters():
                    if k in anchor_ref:
                        diff = p.float() - anchor_ref[k].to(device=device, dtype=torch.float32)
                        reg = reg + diff.pow(2).mean()
                loss = loss + float(args.anchor_reg) * reg
            (loss / args.grad_accum).backward()
            step_loss += float(loss.item()) / args.grad_accum
            step_p1 += p1 / args.grad_accum

        torch.nn.utils.clip_grad_norm_(
            [p for p in draft.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()
        scheduler.step()

        if ema_state is not None and step % 4 == 0:
            dec = float(args.ema_decay)
            with torch.no_grad():
                for k, p in draft.named_parameters():
                    if k in ema_state:
                        ema_state[k].mul_(dec).add_(p.detach().to(device="cpu", dtype=torch.float32), alpha=1.0 - dec)

        if step % 25 == 0 or step == 1:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"[step {step:4d}/{args.steps}] loss={step_loss:.4f} | pos1={step_p1:.2f} "
                f"| lr={cur_lr:.2e} | elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            val_m = _run_validation(
                draft, embed_fn, lm_head, val_store, valid_vocab=valid_vocab, pos_weights=pos_weights, max_ctx=args.max_ctx, device=device
            )
            print(
                f"  >> VAL step {step}: loss={val_m['val_loss']:.4f} | "
                f"zh_g={val_m['val_tau_zh']:.3f} | zh_t1={val_m['val_tau_zh_t1']:.3f} | "
                f"think_g={val_m['val_tau_think']:.3f} | think_t1={val_m['val_tau_think_t1']:.3f} | "
                f"rep={val_m['val_tau_rep']:.3f} | score={val_m['score']:.3f}",
                flush=True,
            )
            if val_m["score"] > best_score:
                best_score = val_m["score"]
                save_dflash2_pt(draft, base_dir, out_dir / "best")
                sl_src = out_dir / "shortlist_empirical.npy"
                if sl_src.exists():
                    import shutil as _shutil
                    _shutil.copy2(sl_src, out_dir / "best" / "shortlist_empirical.npy")
                print(f"  ** Saved new BEST checkpoint -> {out_dir / 'best'}", flush=True)

            # Also evaluate EMA weights if enabled and save if EMA beats raw!
            if ema_state is not None and step >= max(args.val_every, 200):
                backup = {
                    k: p.detach().clone()
                    for k, p in draft.named_parameters()
                    if k in ema_state
                }
                with torch.no_grad():
                    for k, p in draft.named_parameters():
                        if k in ema_state:
                            p.copy_(ema_state[k].to(device=p.device, dtype=p.dtype))
                val_ema = _run_validation(
                    draft, embed_fn, lm_head, val_store, valid_vocab=valid_vocab, pos_weights=pos_weights, max_ctx=args.max_ctx, device=device
                )
                print(
                    f"  >> VAL-EMA step {step}: loss={val_ema['val_loss']:.4f} | "
                    f"zh_g={val_ema['val_tau_zh']:.3f} | zh_t1={val_ema['val_tau_zh_t1']:.3f} | "
                    f"think_g={val_ema['val_tau_think']:.3f} | think_t1={val_ema['val_tau_think_t1']:.3f} | "
                    f"rep={val_ema['val_tau_rep']:.3f} | score={val_ema['score']:.3f}",
                    flush=True,
                )
                if val_ema["score"] > best_score:
                    best_score = val_ema["score"]
                    save_dflash2_pt(draft, base_dir, out_dir / "best")
                    sl_src = out_dir / "shortlist_empirical.npy"
                    if sl_src.exists():
                        import shutil as _shutil
                        _shutil.copy2(sl_src, out_dir / "best" / "shortlist_empirical.npy")
                    print(f"  ** Saved new BEST (EMA) checkpoint -> {out_dir / 'best'}", flush=True)
                with torch.no_grad():
                    for k, p in draft.named_parameters():
                        if k in backup:
                            p.copy_(backup[k])
                del backup
            torch.save(
                {
                    "step": step,
                    "best_score": best_score,
                    "model": draft.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "val_metrics": val_m,
                },
                ckpt_path,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab DFlash 2 zh-TW Distillation Pipeline")
    parser.add_argument("--stage", required=True, choices=["generate", "extract", "train", "all"])
    parser.add_argument("--teacher-repo", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--teacher-revision", default="", help="Optional pinned Hugging Face commit SHA for --teacher-repo")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow executing custom remote modeling code from --teacher-repo (enable only for trusted repos)",
    )
    parser.add_argument(
        "--allow-unsafe-resume",
        action="store_true",
        help="Allow pickle fallback (weights_only=False) when resuming trusted local latest_trainer.pt checkpoints",
    )
    parser.add_argument("--draft-repo", default="incoai/Inkling-2-Mini-DFlash2")
    parser.add_argument("--train-prompts", type=Path, default=Path("data/dflash2_zhtw/train_prompts.jsonl"))
    parser.add_argument("--val-prompts", type=Path, default=Path("data/dflash2_zhtw/val_prompts.jsonl"))
    parser.add_argument("--work-dir", type=Path, default=Path("colab_work"))
    parser.add_argument("--shard-dir", type=Path, default=Path("colab_shards"))
    parser.add_argument("--out-dir", type=Path, default=Path("colab_out/inkling2-dflash2-zhtw"))

    # Stage 1 (vLLM rollout)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--vllm-mem-util", type=float, default=0.90)
    parser.add_argument("--gen-chunk-size", type=int, default=500)
    parser.add_argument("--max-gen-tokens", type=int, default=256)
    parser.add_argument(
        "--max-think-gen-tokens",
        type=int,
        default=1024,
        help="Max completion tokens for thinking-mode records (reasoning_effort != 'none')",
    )
    parser.add_argument(
        "--default-reasoning-effort",
        type=str,
        default="none",
        choices=["none", "low", "medium"],
        help="Fallback reasoning_effort if a prompt record omits the field",
    )

    # Stage 2 (feature extraction)
    parser.add_argument("--offload-experts", action="store_true")
    parser.add_argument("--cpu-offload-experts", action="store_true")
    parser.add_argument("--sim-moe-bits", type=int, default=0, help="Simulate MLX affine bits on MoE experts (e.g. 3) for target-matched extraction")
    parser.add_argument("--sim-dense-bits", type=int, default=0, help="Simulate MLX affine bits on dense/head weights (e.g. 4) for target-matched extraction")
    parser.add_argument("--max-seq-len", type=int, default=1280)
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--extract-batch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--shard-dtype", choices=["int8", "bf16"], default="int8")

    # Stage 3 (draft v4 training — fixes all 6 structural defects!)
    parser.add_argument("--mode", choices=["full", "lora"], default="full")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--anchors-per-sample", type=int, default=4, help="Dense stratified multi-anchor count per trajectory")
    parser.add_argument("--qat-4bit", action="store_true", help="Enable 4-bit affine gs=64 STE QAT during training")
    parser.add_argument("--master-fp32", action="store_true", help="Keep FP32 master weights under BF16 autocast to avoid small-LR BF16 underflow")
    parser.add_argument("--sched-sample-prob", type=float, default=0.25, help="Scheduled sampling prob for Markov predecessor rollout")
    parser.add_argument("--no-student-union", action="store_true", help="Disable Student-TopK union Teacher-TopK selector loss")
    parser.add_argument("--ema-decay", type=float, default=0.992, help="EMA shadow weight decay (0 disables EMA)")
    parser.add_argument("--anchor-reg", type=float, default=5e-4, help="Stock-anchor L2 regularization against forgetting")
    parser.add_argument("--build-shortlist", type=int, default=49152, help="Build empirical bilingual shortlist_empirical.npy (0 disables)")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--cb-lr", type=float, default=5e-5)
    parser.add_argument("--ce-weight", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--max-ctx", type=int, default=768)
    parser.add_argument("--zh-ratio", type=float, default=0.75)
    parser.add_argument(
        "--think-ratio",
        type=float,
        default=0.55,
        help="Sampling fraction of thinking-mode trajectories when present in train shards",
    )
    parser.add_argument("--pos-decay", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--max-cached-shards", type=int, default=4)
    parser.add_argument("--freeze-convs", action="store_true")
    parser.add_argument("--train-codebooks", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.stage in ("generate", "all"):
        stage_generate(args)
    if args.stage in ("extract", "all"):
        stage_extract(args)
    if args.stage in ("train", "all"):
        stage_train(args)


if __name__ == "__main__":
    main()
