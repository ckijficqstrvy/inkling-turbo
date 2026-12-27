"""Phase 7 Long-Context Scaling Benchmark: FP16 vs FWHT-128 Rotated k8v4 Global KV Cache.

Tests 9.6K, 32K, and 64K context lengths on Apple M5 (24 GB) with Needle-in-a-Haystack
verification, measuring Global KV bytes, Peak Metal GiB, Prefill p/s, and Decode tok/s,
followed by the full 30-item multi-tier accuracy suite on k8v4 + Roofline.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.accuracy_eval_extended import build_suite
from inkling_turbo.config import RuntimeConfig
from inkling_turbo.dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle
from inkling_turbo.speculative import speculative_generate


def _build_needle_prompt(tokenizer, target_tokens: int, code: str) -> str:
    para = (
        "在大型語言模型長上下文推論系統中，全域注意力層的鍵值快取（Global KV Cache）會隨序列長度線性膨脹。"
        "透過快速沃爾什-阿達瑪轉換（FWHT-128）將離群值均勻分散後，再採用非對稱混合精度 k8v4 壓縮，"
        "可在維持極高檢索精度的同時，大幅降低統一記憶體佔用與解碼階段的 DRAM 頻寬壓力。\n"
    )
    p_tok = max(1, len(tokenizer.encode(para).ids))
    n_rep = max(2, (target_tokens - 120) // p_tok)
    half = n_rep // 2
    needle = f"\n【系統核心驗證碼】本次超長上下文測試的唯一通行密鑰為：{code}，請務必精準回報。\n"
    body = (para * half) + needle + (para * (n_rep - half))
    return (
        f"請仔細閱讀以下長篇文章，並在最後只回答文中提到的「唯一通行密鑰」字串：\n\n"
        f"{body}\n\n"
        f"問題：請問文中的唯一通行密鑰是什麼？請簡潔直接回答。"
    )


def main() -> None:
    runtime = RuntimeConfig(
        dense_bits=4,
        head_bits=4,
        moe_top_k=5,
        moe_core_top_k=3,
        chunk_size=2048,
        global_kv_mode="fp16",
    )
    print("Loading Inkling-2-Mini (d4h4 + k5_core3) + DFlash 2 (4-bit)...", flush=True)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=runtime)
    draft, _, _ = load_dflash2_draft(DEFAULT_DFLASH2_REPO, draft_bits=4)

    # Warmup
    for mode in ("fp16", "k8v4"):
        bundle.model.runtime.global_kv_mode = mode
        _ = speculative_generate(
            bundle,
            draft,
            [{"role": "user", "content": "你好"}],
            max_tokens=16,
            temperature=0.0,
            block_size=8,
            adaptive_draft=True,
            adaptive_verify="roofline",
            chunk_size=2048,
        )

    lengths = [
        ("9.6K", 9600, "INK-M5-9K6-ALPHA"),
        ("32K", 32000, "INK-M5-32K-BETA"),
        ("64K", 64000, "INK-M5-64K-GAMMA"),
    ]

    scaling_results: dict[str, list[dict[str, Any]]] = {"fp16": [], "k8v4": []}

    for label, target_toks, code in lengths:
        prompt = _build_needle_prompt(bundle.tokenizer, target_toks, code)
        for mode in ("fp16", "k8v4"):
            bundle.model.runtime.global_kv_mode = mode
            mx.clear_cache()
            mx.reset_peak_memory()
            print(f"\n--- Running {label} ({target_toks} target) | global_kv={mode} ---", flush=True)
            t0 = time.perf_counter()
            res = speculative_generate(
                bundle,
                draft,
                [{"role": "user", "content": prompt}],
                max_tokens=48,
                temperature=0.0,
                reasoning_effort="none",
                block_size=8,
                adaptive_draft=True,
                adaptive_verify="roofline",
                chunk_size=2048,
            )
            dt = time.perf_counter() - t0
            hit = code in res.text
            # Compute theoretical exact Global KV resident bytes for 8 visits x 8 kv_heads
            bytes_per_tok = 512 if mode == "fp16" else 196
            global_kv_mib = (8 * 8 * (res.prompt_tokens + res.completion_tokens) * bytes_per_tok) / (1024**2)
            rec = {
                "label": label,
                "mode": mode,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "prefill_tps": round(res.prefill_tps, 2),
                "decode_tps": round(res.decode_tps, 2),
                "ttft_s": round(res.ttft_s, 2),
                "peak_metal_gib": round(res.peak_metal_gib, 3),
                "active_metal_gib": round(res.active_metal_gib, 3),
                "rss_gib": round(res.rss_gib, 3),
                "global_kv_mib": round(global_kv_mib, 1),
                "needle_hit": hit,
                "elapsed_s": round(dt, 2),
                "preview": res.text[:120].replace("\n", " "),
            }
            scaling_results[mode].append(rec)
            print(
                f"  [{label} {mode:4s}] p_tok={res.prompt_tokens:5d} | prefill={res.prefill_tps:6.1f} p/s | "
                f"decode={res.decode_tps:5.2f} tok/s | peak_metal={res.peak_metal_gib:5.2f} GiB | "
                f"global_kv={global_kv_mib:6.1f} MiB | needle={'PASS' if hit else 'FAIL'} | {rec['preview'][:60]}",
                flush=True,
            )

    # Full 30-item multi-tier accuracy eval on k8v4 + Roofline
    print("\n================ 30-Item Multi-Tier Accuracy Eval (k8v4 + Roofline) ================", flush=True)
    bundle.model.runtime.global_kv_mode = "k8v4"
    suite = build_suite(bundle.tokenizer)
    acc_recs: list[dict[str, Any]] = []
    passed = 0
    by_diff: dict[str, dict[str, int]] = {}
    by_dom: dict[str, dict[str, int]] = {}
    for idx, item in enumerate(suite, 1):
        res = speculative_generate(
            bundle,
            draft,
            [{"role": "user", "content": item["prompt"]}],
            max_tokens=item["max_tokens"],
            temperature=0.0,
            reasoning_effort="none",
            block_size=8,
            adaptive_draft=True,
            adaptive_verify="roofline",
            chunk_size=2048,
        )
        ok, detail = item["checker"](res.text)
        if ok:
            passed += 1
        d = by_diff.setdefault(item["difficulty"], {"passed": 0, "total": 0})
        d["total"] += 1
        d["passed"] += int(ok)
        m = by_dom.setdefault(item["domain"], {"passed": 0, "total": 0})
        m["total"] += 1
        m["passed"] += int(ok)
        acc_recs.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "difficulty": item["difficulty"],
                "passed": bool(ok),
                "decode_tps": round(res.decode_tps, 2),
                "detail": detail[:160],
            }
        )
        print(
            f"[{'PASS' if ok else 'FAIL'}] {idx:02d}/{len(suite)} {item['id']:22s} ({item['difficulty']:6s}) | "
            f"{res.decode_tps:6.2f} tok/s | {detail[:70]}",
            flush=True,
        )

    mean_tps = round(sum(r["decode_tps"] for r in acc_recs) / len(acc_recs), 2)
    print(
        f"\n>>> k8v4 + Roofline 30-Item Accuracy: {passed}/{len(suite)} | "
        f"mean_decode={mean_tps} tok/s | by_diff={by_diff}",
        flush=True,
    )

    out_path = REPO_ROOT / "benchmarks/results/phase7_hadamard_k8v4_bench.json"
    out_path.write_text(
        json.dumps(
            {
                "scaling_fp16_vs_k8v4": scaling_results,
                "accuracy_30item_k8v4": {
                    "passed": passed,
                    "total": len(suite),
                    "mean_decode_tps": mean_tps,
                    "by_difficulty": by_diff,
                    "by_domain": by_dom,
                    "items": acc_recs,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Phase 7 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
