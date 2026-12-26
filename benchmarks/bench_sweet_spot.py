"""Precision sweet-spot concurrency sweep for general staggered users (Route 3A mix18 + k6_core4).

Measures two exact curves on the current Apple Silicon machine (re-runnable on future M5 Max / Ultra):
  1. Exact Active-Slot Curve (B = 1, 2, 3, 4, 5, 6 simultaneously decoding):
     Pins down the exact per-slot speed, aggregate throughput, and MoE knee to +/- 1 slot.
  2. Realistic General-User Staggered Curve (N = 4, 6, 8, 10, 12, 15 users):
     Each user sends 2 turns (100 tokens/reply) with a realistic 12s reading/typing pause
     between turns, uniformly staggered across the 12s window. Pinpoints the exact headcount
     where TTFT stays snappy (< 1-2s) vs where queueing begins.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from bench_concurrency_sweep import (  # noqa: E402
    USER_PROMPTS,
    _boot_and_run,
    _one_request,
    _p,
    _run_burst,
)


async def _run_general_users(
    base_url: str,
    n_users: int,
    *,
    turns: int = 2,
    read_pause_s: float = 12.0,
    max_tokens: int = 100,
) -> dict[str, Any]:
    """General office / knowledge-worker workload: staggered arrival + 12s read/think pause."""
    _ = await _one_request(base_url, "暖機測試", max_tokens=8)

    async def _user(uid: int) -> list[dict[str, Any]]:
        # Uniform staggered arrival over the reading window (steady-state human cadence)
        await asyncio.sleep((uid / max(1, n_users)) * read_pause_s)
        out = []
        for t in range(turns):
            r = await _one_request(
                base_url, USER_PROMPTS[(uid + t) % len(USER_PROMPTS)], max_tokens=max_tokens
            )
            out.append(r)
            if t + 1 < turns:
                await asyncio.sleep(read_pause_s)
        return out

    t0 = time.perf_counter()
    nested = await asyncio.gather(*[_user(i) for i in range(n_users)])
    wall_s = time.perf_counter() - t0
    flat = [r for sub in nested for r in sub]
    ok_res = [r for r in flat if r["ok"]]
    tot_toks = sum(r["completion_tokens"] for r in ok_res)
    return {
        "mode": "general_users",
        "users": n_users,
        "turns": turns,
        "read_pause_s": read_pause_s,
        "max_tokens": max_tokens,
        "ok": len(ok_res),
        "total": len(flat),
        "wall_s": round(wall_s, 2),
        "agg_tps": round(tot_toks / max(wall_s, 1e-6), 2),
        "per_user_tps_mean": round(statistics.mean(r["per_req_tps"] for r in ok_res), 2) if ok_res else 0.0,
        "per_user_tps_p50": _p([r["per_req_tps"] for r in ok_res], 50),
        "per_user_tps_p10": _p([r["per_req_tps"] for r in ok_res], 10),
        "ttft_p50_ms": _p([r["ttft_ms"] for r in ok_res], 50),
        "ttft_p90_ms": _p([r["ttft_ms"] for r in ok_res], 90),
        "ttft_p95_ms": _p([r["ttft_ms"] for r in ok_res], 95),
        "total_p95_ms": _p([r["total_ms"] for r in ok_res], 95),
    }


def main() -> None:
    results: dict[str, Any] = {
        "model": "models/inkling2-mini-mlx-3a-mix18 (8.94 GiB, k6_core4)",
    }

    # Part 1: Exact per-slot curve B = 1, 2, 3, 4, 5, 6 (with max_batch_size=6)
    print("\n=== [1/2] EXACT SLOT CURVE (B = 1..6 simultaneous, k6_core4) ===", flush=True)

    def _slot_curve(url: str, eng):
        rows = []
        for b in (1, 2, 3, 4, 5, 6):
            r = asyncio.run(_run_burst(url, b, max_tokens=80))
            h = eng.status().get("health") or {}
            r["peak_metal_gib"] = h.get("peak_metal_gib")
            rows.append(r)
            print(
                f"  [Slot B={b}] ok={r['ok']}/{r['total']} | agg={r['agg_tps']:5.2f} tok/s | "
                f"per_user p50={r['per_user_tps_p50']:5.2f} (p10={r['per_user_tps_p10']:5.2f}) | "
                f"TTFT p50={r['ttft_p50_ms']:6.1f}ms p95={r['ttft_p95_ms']:6.1f}ms | Peak={r['peak_metal_gib']}G",
                flush=True,
            )
        return rows

    slot_rows, slot_h = _boot_and_run(
        {
            "serving_mode": "multi_user",
            "draft_mode": "off",
            "max_batch_size": 6,
            "kv_pool_gib": 2.8,
            "moe_core_k": 4,
        },
        _slot_curve,
    )
    results["slot_curve_b1_to_b6"] = slot_rows
    results["slot_curve_health"] = slot_h

    # Part 2: Realistic General-User Staggered Curve (N = 4, 6, 8, 10, 12, 15, pause=12s, max_batch=4)
    print("\n=== [2/2] GENERAL-USER STAGGERED SWEET SPOT (N = 4..15, pause=12s, B=4, k6_core4) ===", flush=True)

    def _general_curve(url: str, eng):
        rows = []
        for n in (4, 6, 8, 10, 12, 15):
            r = asyncio.run(_run_general_users(url, n, turns=2, read_pause_s=12.0, max_tokens=100))
            h = eng.status().get("health") or {}
            r["peak_metal_gib"] = h.get("peak_metal_gib")
            rows.append(r)
            print(
                f"  [Users N={n:2d}] ok={r['ok']:2d}/{r['total']:2d} | agg={r['agg_tps']:5.2f} tok/s | "
                f"per_user p50={r['per_user_tps_p50']:5.2f} (p10={r['per_user_tps_p10']:5.2f}) | "
                f"TTFT p50={r['ttft_p50_ms']:7.1f}ms p95={r['ttft_p95_ms']:7.1f}ms | Peak={r['peak_metal_gib']}G",
                flush=True,
            )
        return rows

    gen_rows, gen_h = _boot_and_run(
        {
            "serving_mode": "multi_user",
            "draft_mode": "off",
            "max_batch_size": 4,
            "kv_pool_gib": 2.5,
            "moe_core_k": 4,
        },
        _general_curve,
    )
    results["general_users_b4_k6c4"] = gen_rows
    results["general_users_health"] = gen_h

    out_path = REPO_ROOT / "benchmarks/results/route3a_sweet_spot.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved sweet-spot results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
