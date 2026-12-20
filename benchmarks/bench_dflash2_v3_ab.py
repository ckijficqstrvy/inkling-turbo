"""Controlled Apple M5 A/B benchmark: DFlash 2 v2 vs v3 (Thinking-Aware Distillation).

Evaluates both draft models under identical production 256K-ready runtime settings
(d4h4 + moe_top_k=5/core=3 + global_kv=k8v4 + sparse_budget=4096 + Roofline adaptive verify)
across 8 scenarios covering Thinking Mode (low/medium) and Non-Thinking Mode (none),
at both greedy (t=0.0) and realistic chat sampling (t=0.7).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from inkling_turbo.config import RuntimeConfig  # noqa: E402
from inkling_turbo.dflash2 import load_dflash2_draft  # noqa: E402
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle  # noqa: E402
from inkling_turbo.speculative import speculative_generate  # noqa: E402

SCENARIOS: list[dict[str, Any]] = [
    # --- Thinking Mode (4 scenarios) ---
    {
        "id": "think_low_zhtw_tech",
        "group": "thinking",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 384,
        "prompt": "請用繁體中文深入比較滑動視窗注意力（SWA）與分頁稀疏全域注意力在 256K 長上下文推論下的記憶體佔用、頻寬瓶頸與準確率權衡。",
    },
    {
        "id": "think_med_math_zhtw",
        "group": "thinking",
        "reasoning_effort": "medium",
        "temperature": 0.0,
        "max_tokens": 512,
        "prompt": "一個不透明袋子中有 4 顆紅球、3 顆藍球與 2 顆綠球，每次隨機抽出一球且不放回。請問前兩球顏色完全不同、且第三球為紅球的精確機率是多少？請逐步推導並給出最簡分數。",
    },
    {
        "id": "think_low_code_py",
        "group": "thinking",
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 384,
        "prompt": "Write a clean, thread-safe Python `TTLCache` class supporting `get(key)`, `put(key, value, ttl_seconds)`, and LRU eviction with O(1) operations. Include concise docstrings.",
    },
    {
        "id": "think_low_zhtw_samp",
        "group": "thinking",
        "reasoning_effort": "low",
        "temperature": 0.7,
        "max_tokens": 384,
        "prompt": "假設我們要為一家台灣製造業中小企業導入本機端 AI 助理，硬體只有單台 24GB 記憶體的 Apple Silicon 筆電。請規劃三階段落地架構與資安控管重點。",
    },
    # --- Non-Thinking Mode (4 scenarios) ---
    {
        "id": "nothink_zhtw_tech",
        "group": "non_thinking",
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 256,
        "prompt": "請用繁體中文簡潔說明為什麼混合專家（MoE）模型在 Apple Silicon 統一記憶體架構上特別容易受到記憶體頻寬限制，以及草稿投機解碼如何改善吞吐量。",
    },
    {
        "id": "nothink_zhtw_samp",
        "group": "non_thinking",
        "reasoning_effort": "none",
        "temperature": 0.7,
        "max_tokens": 256,
        "prompt": "請用自然流暢的台灣繁體中文，寫一段約 250 字的產品介紹，說明一台能在離線筆電上流暢處理 256K 長文件的本機 AI 引擎對法務與研發團隊的價值。",
    },
    {
        "id": "nothink_code_py",
        "group": "non_thinking",
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 256,
        "prompt": "Write a Python function `k_way_merge(lists: list[list[int]]) -> list[int]` using `heapq` with type annotations and handle empty inputs cleanly. Output Python code only.",
    },
    {
        "id": "nothink_json_zhtw",
        "group": "non_thinking",
        "reasoning_effort": "none",
        "temperature": 0.0,
        "max_tokens": 200,
        "prompt": '請只輸出嚴格 JSON（無 markdown 圍欄），欄位為 company, city, device, qty, unit_price_twd, total_twd：「新竹園區的星曜科技於本季向供應商採購 6 台 M5 開發工作站，單價新台幣 74900 元，總金額 449400 元。」',
    },
]


def _run_interleaved(bundle, v2_path: str, v3_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    print(f"\nLoading both draft models for thermal-balanced interleaved A/B...", flush=True)
    d_v2, t2, _ = load_dflash2_draft(v2_path, draft_bits=4)
    d_v3, t3, _ = load_dflash2_draft(v3_path, draft_bits=4)
    mx.eval(d_v2.parameters(), d_v3.parameters())
    print(f"Loaded v2 ({t2:.2f}s) + v3 ({t3:.2f}s)", flush=True)

    # Warmup both drafts
    for dr in (d_v2, d_v3):
        _ = speculative_generate(
            bundle,
            dr,
            [{"role": "user", "content": "Hello"}],
            max_tokens=16,
            temperature=0.0,
            reasoning_effort="none",
            block_size=8,
            adaptive_draft=True,
            adaptive_verify="roofline",
        )
    mx.clear_cache()

    v2_rows: list[dict[str, Any]] = []
    v3_rows: list[dict[str, Any]] = []
    for idx, sc in enumerate(SCENARIOS):
        order = [("v2", d_v2), ("v3", d_v3)] if idx % 2 == 0 else [("v3", d_v3), ("v2", d_v2)]
        pair_res: dict[str, dict[str, Any]] = {}
        for label, dr in order:
            mx.clear_cache()
            mx.reset_peak_memory()
            if sc["temperature"] > 0.0:
                mx.random.seed(20261220)
            res = speculative_generate(
                bundle,
                dr,
                [{"role": "user", "content": sc["prompt"]}],
                max_tokens=sc["max_tokens"],
                temperature=sc["temperature"],
                top_p=0.95,
                reasoning_effort=sc["reasoning_effort"],
                block_size=8,
                adaptive_draft=True,
                adaptive_verify="roofline",
            )
            sp = res.spec_stats or {}
            row = {
                "id": sc["id"],
                "group": sc["group"],
                "reasoning_effort": sc["reasoning_effort"],
                "temperature": sc["temperature"],
                "output_tokens": int(res.completion_tokens),
                "decode_tok_s": round(float(res.decode_tps), 2),
                "mean_accept_len": round(float(sp.get("mean_accept_len", 0.0)), 3),
                "draft_accept_rate": round(float(sp.get("accept_rate", 0.0)), 3),
                "fallback_1tok": int(sp.get("fallback_1tok_tokens", 0)),
                "dflash_steps": int(sp.get("dflash_steps", 0)),
                "peak_metal_gib": round(float(res.peak_metal_gib), 2),
            }
            pair_res[label] = row
        r2, r3 = pair_res["v2"], pair_res["v3"]
        v2_rows.append(r2)
        v3_rows.append(r3)
        dtps = r3["decode_tok_s"] - r2["decode_tok_s"]
        dtau = r3["mean_accept_len"] - r2["mean_accept_len"]
        print(
            f"  {sc['id']:22s} | v2: {r2['decode_tok_s']:6.2f} tok/s (tau={r2['mean_accept_len']:.2f}, fb1={r2['fallback_1tok']:3d}) "
            f"-> v3: {r3['decode_tok_s']:6.2f} tok/s (tau={r3['mean_accept_len']:.2f}, fb1={r3['fallback_1tok']:3d}) "
            f"| d_tps={dtps:+6.2f} d_tau={dtau:+.2f}",
            flush=True,
        )
    return v2_rows, v3_rows


def _summarize(rows: list[dict[str, Any]], group: str | None = None) -> dict[str, float]:
    sub = [r for r in rows if group is None or r["group"] == group]
    n = max(len(sub), 1)
    return {
        "avg_tok_s": round(sum(r["decode_tok_s"] for r in sub) / n, 2),
        "avg_tau": round(sum(r["mean_accept_len"] for r in sub) / n, 3),
        "total_fallback_1tok": int(sum(r["fallback_1tok"] for r in sub)),
        "total_output_tokens": int(sum(r["output_tokens"] for r in sub)),
    }


def main() -> None:
    mx.set_cache_limit(1 * 1024 * 1024 * 1024)
    runtime = RuntimeConfig(
        dense_bits=4,
        head_bits=4,
        moe_top_k=5,
        moe_core_top_k=3,
        chunk_size=2048,
        global_kv_mode="k8v4",
        global_kv_sparse_budget=4096,
    )
    print("Loading Inkling-2-Mini (production 256K-ready config: d4h4 + k5/core3 + k8v4 + sparse 4K)...", flush=True)
    t0 = time.perf_counter()
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=runtime)
    print(f"Loaded target model in {time.perf_counter()-t0:.2f}s", flush=True)

    v2_rows, v3_rows = _run_interleaved(
        bundle,
        str(REPO_ROOT / "models/inkling2-dflash2-zhtw-v2"),
        str(REPO_ROOT / "models/inkling2-dflash2-zhtw"),
    )

    summary = {
        "thinking": {
            "v2": _summarize(v2_rows, "thinking"),
            "v3": _summarize(v3_rows, "thinking"),
        },
        "non_thinking": {
            "v2": _summarize(v2_rows, "non_thinking"),
            "v3": _summarize(v3_rows, "non_thinking"),
        },
        "overall": {
            "v2": _summarize(v2_rows, None),
            "v3": _summarize(v3_rows, None),
        },
    }
    for k, pair in summary.items():
        v2_s, v3_s = pair["v2"]["avg_tok_s"], pair["v3"]["avg_tok_s"]
        v2_t, v3_t = pair["v2"]["avg_tau"], pair["v3"]["avg_tau"]
        pair["delta_tok_s"] = round(v3_s - v2_s, 2)
        pair["delta_tok_s_pct"] = round((v3_s - v2_s) / max(v2_s, 1e-6) * 100.0, 2)
        pair["delta_tau"] = round(v3_t - v2_t, 3)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runtime": {
            "dense_bits": 4,
            "head_bits": 4,
            "moe_top_k": 5,
            "moe_core_top_k": 3,
            "global_kv_mode": "k8v4",
            "global_kv_sparse_budget": 4096,
            "adaptive_draft": True,
            "adaptive_verify": "roofline",
            "block_size": 8,
            "draft_bits": 4,
        },
        "summary": summary,
        "v2_rows": v2_rows,
        "v3_rows": v3_rows,
    }
    out_path = REPO_ROOT / "benchmarks/results/dflash2_v3_thinking_ab.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ A/B SUMMARY (v2 vs v3) ================", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
