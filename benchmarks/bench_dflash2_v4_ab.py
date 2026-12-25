"""Controlled Apple M5 A/B benchmark: DFlash 2 v3 vs v4 (full vocab) vs v4 + empirical 48K shortlist.

Evaluates draft models under identical production 256K-ready runtime settings
(d4h4 + moe_top_k=5/core=3 + global_kv=k8v4 + sparse_budget=4096 + Roofline adaptive verify)
across the exact 8 scenarios from bench_dflash2_v3_ab.py (Thinking + Non-Thinking, t=0.0 & t=0.7),
and verifies 100% lossless greedy output parity between v3 and v4.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from bench_dflash2_v3_ab import SCENARIOS  # noqa: E402
from inkling_turbo.config import RuntimeConfig  # noqa: E402
from inkling_turbo.dflash2 import load_dflash2_draft  # noqa: E402
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle  # noqa: E402
from inkling_turbo.speculative import speculative_generate  # noqa: E402


def _summarize(rows: list[dict[str, Any]], group: str | None = None) -> dict[str, Any]:
    sub = [r for r in rows if group is None or r["group"] == group]
    n = max(len(sub), 1)
    return {
        "avg_tok_s": round(sum(r["decode_tok_s"] for r in sub) / n, 2),
        "avg_tau": round(sum(r["mean_accept_len"] for r in sub) / n, 3),
        "total_fallback_1tok": int(sum(r["fallback_1tok"] for r in sub)),
        "total_output_tokens": int(sum(r["output_tokens"] for r in sub)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Apple M5 A/B benchmark: v3 vs v4 vs v4+shortlist")
    parser.add_argument("--v3-dir", default=str(REPO_ROOT / "models/inkling2-dflash2-zhtw"))
    parser.add_argument("--v4-dir", default=str(REPO_ROOT / "models/inkling2-dflash2-zhtw-v4"))
    parser.add_argument("--shortlist-size", type=int, default=49152)
    parser.add_argument("--out", default=str(REPO_ROOT / "benchmarks/results/dflash2_v4_ab.json"))
    args = parser.parse_args()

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
    print(f"Loaded target model in {time.perf_counter() - t0:.2f}s", flush=True)

    d_v3, t3, _ = load_dflash2_draft(args.v3_dir, draft_bits=4)
    d_v4_full, t4, _ = load_dflash2_draft(args.v4_dir, draft_bits=4)
    d_v4_sl, t4s, _ = load_dflash2_draft(args.v4_dir, draft_bits=4)
    sl_count = d_v4_sl.apply_shortlist(
        bundle.tokenizer,
        bundle.model.unembed.weight,
        target_size=args.shortlist_size,
        head_bits=4,
    )
    mx.eval(d_v3.parameters(), d_v4_full.parameters(), d_v4_sl.parameters())
    print(f"Loaded v3 ({t3:.2f}s), v4_full ({t4:.2f}s), v4_sl{sl_count} ({t4s:.2f}s)", flush=True)

    candidates = [
        ("v3", d_v3),
        ("v4_full", d_v4_full),
        ("v4_shortlist", d_v4_sl),
    ]
    for _, dr in candidates:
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

    rows_by_label: dict[str, list[dict[str, Any]]] = {k: [] for k, _ in candidates}
    greedy_parity: list[dict[str, Any]] = []

    for idx, sc in enumerate(SCENARIOS):
        rot = idx % len(candidates)
        order = candidates[rot:] + candidates[:rot]
        sc_res: dict[str, dict[str, Any]] = {}
        sc_texts: dict[str, str] = {}
        for label, dr in order:
            mx.clear_cache()
            mx.reset_peak_memory()
            if sc["temperature"] > 0.0:
                mx.random.seed(20261225)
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
            sc_texts[label] = res.text
            sc_res[label] = {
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
        for label, _ in candidates:
            rows_by_label[label].append(sc_res[label])
        if sc["temperature"] == 0.0:
            greedy_parity.append({
                "id": sc["id"],
                "v4_full_exact_match_v3": sc_texts["v4_full"] == sc_texts["v3"],
                "v4_shortlist_exact_match_v3": sc_texts["v4_shortlist"] == sc_texts["v3"],
            })
        r3, r4, r4s = sc_res["v3"], sc_res["v4_full"], sc_res["v4_shortlist"]
        print(
            f"  {sc['id']:22s} | v3: {r3['decode_tok_s']:6.2f} (tau={r3['mean_accept_len']:.2f}) "
            f"| v4: {r4['decode_tok_s']:6.2f} (tau={r4['mean_accept_len']:.2f}, {r4['decode_tok_s']-r3['decode_tok_s']:+.2f}) "
            f"| v4+SL: {r4s['decode_tok_s']:6.2f} (tau={r4s['mean_accept_len']:.2f}, {r4s['decode_tok_s']-r3['decode_tok_s']:+.2f})",
            flush=True,
        )

    summary: dict[str, Any] = {}
    for grp_name, grp_key in [("thinking", "thinking"), ("non_thinking", "non_thinking"), ("overall", None)]:
        summary[grp_name] = {
            label: _summarize(rows_by_label[label], grp_key)
            for label, _ in candidates
        }
        v3_s = summary[grp_name]["v3"]["avg_tok_s"]
        for cand in ("v4_full", "v4_shortlist"):
            cs = summary[grp_name][cand]["avg_tok_s"]
            summary[grp_name][f"{cand}_vs_v3_pct"] = round((cs - v3_s) / max(v3_s, 1e-6) * 100.0, 2)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "shortlist_size": sl_count,
        "greedy_parity": greedy_parity,
        "summary": summary,
        "rows": rows_by_label,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ A/B SUMMARY (v3 vs v4 vs v4+SL) ================", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Greedy parity:", json.dumps(greedy_parity, ensure_ascii=False), flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
