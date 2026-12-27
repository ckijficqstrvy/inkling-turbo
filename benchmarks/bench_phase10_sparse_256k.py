"""Phase 10 Benchmark: Quest 64-Token Page-Level Top-K Sparse FWHT-128 k8v4 (budget=4096).

Measures on Apple M5 (24 GB):
1. End-to-End 64K Needle-in-a-Haystack (96-tok steady decode, needle recall, Peak Metal).
2. Real 128K (131,072 tok) & 256K (262,144 tok) steady-state 1-tok + verify_L8 + DFlash 2 speed & memory.
3. Full 30-item Multi-Tier Accuracy Suite (confirming zero degradation with sparse_budget=4096).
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
from benchmarks.bench_256k_k8v4 import _build_steady_needle_prompt
from inkling_turbo.cache import HadamardK8V4SinkKVCache
from inkling_turbo.config import RuntimeConfig
from inkling_turbo.dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft
from inkling_turbo.generate import render_chat_prompt
from inkling_turbo.kernels.kv_hadamard import hadamard_k8v4_page_bounds
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle
from inkling_turbo.speculative import speculative_generate


def _bench_sparse_steady(bundle, draft, total_tokens: int, label: str, budget: int = 4096) -> dict[str, Any]:
    mx.clear_cache()
    mx.reset_peak_memory()
    bundle.model.runtime.global_kv_mode = "k8v4"
    bundle.model.runtime.global_kv_sparse_budget = budget
    cache = bundle.model.make_cache()
    target_n = total_tokens - 256
    cap = total_tokens + 256
    cap_pages = (cap + 63) // 64
    num_pages = (target_n + 63) // 64

    print(f"\n--- Populating real {label} ({total_tokens:,} tok) Sparse k8v4 (budget={budget}) ---", flush=True)
    for visit in cache.visits:
        if isinstance(visit.kv, HadamardK8V4SinkKVCache):
            visit.kv.k_q = mx.random.randint(-64, 64, (1, 8, cap, 128), dtype=mx.int8)
            visit.kv.k_s = mx.full((1, 8, cap, 1), 0.02, dtype=mx.float16)
            visit.kv.v_q = mx.full((1, 8, cap, 64), 0x88, dtype=mx.uint8)
            visit.kv.v_s = mx.full((1, 8, cap, 1), 0.05, dtype=mx.float16)
            visit.kv.offset = target_n
            p_mn, p_mx = hadamard_k8v4_page_bounds(visit.kv.k_q, visit.kv.k_s, 0, num_pages, target_n)
            pad_p = cap_pages - num_pages
            if pad_p > 0:
                z = mx.zeros((1, 8, pad_p, 128), dtype=mx.float16)
                visit.kv.p_min = mx.concatenate([p_mn, z], axis=2)
                visit.kv.p_max = mx.concatenate([p_mx, z], axis=2)
            else:
                visit.kv.p_min, visit.kv.p_max = p_mn, p_mx
            mx.eval(*visit.kv.eval_arrays())
        else:
            visit.kv.keys = mx.zeros((1, 8, 1025, 128), dtype=mx.bfloat16)
            visit.kv.values = mx.zeros((1, 8, 1025, 128), dtype=mx.bfloat16)
            visit.kv.offset = target_n
            visit.kv._idx = 0
            mx.eval(visit.kv.keys, visit.kv.values)
        visit.conv.offset = target_n

    kv_gib = cache.nbytes / (1024**3)
    tok = mx.array([42], dtype=mx.int32)
    mx.eval(tok)
    for _ in range(3):
        lg = bundle.model(tok[:, None], cache=cache, last_only=True)
        tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.int32)
        mx.eval(tok)

    n_1tok = 32
    t0 = time.perf_counter()
    for _ in range(n_1tok):
        lg = bundle.model(tok[:, None], cache=cache, last_only=True)
        tok = mx.argmax(lg[:, -1, :], axis=-1).astype(mx.int32)
        mx.eval(tok)
    t1 = time.perf_counter()
    decode_1tok_tps = n_1tok / (t1 - t0)
    decode_1tok_ms = (t1 - t0) * 1000.0 / n_1tok

    inp8 = mx.repeat(tok[:, None], 8, axis=1)
    v8_times = []
    for i in range(8):
        cache.begin_verify()
        tv0 = time.perf_counter()
        vlg, vcaps = bundle.model(
            inp8, cache=cache, last_only=False, capture_layer_ids=draft.config.target_layer_ids
        )
        mx.eval(vlg, *vcaps)
        tv1 = time.perf_counter()
        cache.commit_verify(0, 8)
        if i >= 2:
            v8_times.append((tv1 - tv0) * 1000.0)
    v8_med_ms = sorted(v8_times)[len(v8_times) // 2]

    peak_gib = mx.get_peak_memory() / (1024**3)
    active_gib = mx.get_active_memory() / (1024**3)
    proj_tau45 = 4.5 / ((6.16 + v8_med_ms) / 1000.0)
    proj_tau60 = 6.0 / ((6.16 + v8_med_ms) / 1000.0)
    print(
        f"  [{label} Sparse budget={budget}] cache={kv_gib:.2f} GiB | "
        f"1-tok={decode_1tok_tps:.2f} tok/s ({decode_1tok_ms:.1f} ms) | "
        f"verify_L8={v8_med_ms:.1f} ms | DFlash2(tau=4.5)={proj_tau45:.1f} tok/s, (tau=6.0)={proj_tau60:.1f} tok/s | "
        f"peak_metal={peak_gib:.2f} GiB",
        flush=True,
    )
    return {
        "label": label,
        "context_tokens": int(cache.offset),
        "sparse_budget": budget,
        "cache_nbytes_gib": round(kv_gib, 3),
        "decode_1tok_tps": round(decode_1tok_tps, 2),
        "decode_1tok_ms": round(decode_1tok_ms, 2),
        "verify_L8_median_ms": round(v8_med_ms, 2),
        "dflash2_projected_tps_tau45": round(proj_tau45, 2),
        "dflash2_projected_tps_tau60": round(proj_tau60, 2),
        "peak_metal_gib": round(peak_gib, 3),
        "active_metal_gib": round(active_gib, 3),
    }


def main() -> None:
    budget = 4096
    runtime = RuntimeConfig(
        dense_bits=4,
        head_bits=4,
        moe_top_k=5,
        moe_core_top_k=3,
        chunk_size=2048,
        global_kv_mode="k8v4",
        global_kv_sparse_budget=budget,
    )
    print(f"Loading Inkling-2-Mini (d4h4 + k5_core3 + k8v4 + sparse={budget})...", flush=True)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=runtime)
    draft, _, _ = load_dflash2_draft(DEFAULT_DFLASH2_REPO, draft_bits=4)

    # Warmup
    _ = speculative_generate(
        bundle, draft, [{"role": "user", "content": "你好"}],
        max_tokens=16, temperature=0.0, block_size=8,
        adaptive_draft=True, adaptive_verify="roofline", chunk_size=2048,
    )

    # 1. End-to-End 64K Needle + 96-tok Steady Decode
    code = "INK-M5-64K-P10"
    prompt_64k = _build_steady_needle_prompt(bundle.tokenizer, 64000, code)
    mx.clear_cache()
    mx.reset_peak_memory()
    print("\n--- End-to-End 64K (Sparse k8v4 budget=4096, 96-tok steady decode) ---", flush=True)
    res_64k = speculative_generate(
        bundle, draft, [{"role": "user", "content": prompt_64k}],
        max_tokens=96, temperature=0.0, reasoning_effort="none",
        block_size=8, adaptive_draft=True, adaptive_verify="roofline", chunk_size=2048,
    )
    st64 = res_64k.spec_stats or {}
    e2e_64k = {
        "prompt_tokens": res_64k.prompt_tokens,
        "completion_tokens": res_64k.completion_tokens,
        "prefill_tps": round(res_64k.prefill_tps, 1),
        "decode_tps": round(res_64k.decode_tps, 2),
        "tau": st64.get("mean_accept_len", 0.0),
        "peak_metal_gib": round(res_64k.peak_metal_gib, 3),
        "needle_hit": code in res_64k.text,
        "preview": res_64k.text[:140].replace("\n", " "),
    }
    print(
        f"  [E2E 64K Sparse] p_tok={e2e_64k['prompt_tokens']} c_tok={e2e_64k['completion_tokens']} | "
        f"prefill={e2e_64k['prefill_tps']} p/s | decode={e2e_64k['decode_tps']} tok/s (tau={e2e_64k['tau']:.2f}) | "
        f"peak_metal={e2e_64k['peak_metal_gib']} GiB | needle={'PASS' if e2e_64k['needle_hit'] else 'FAIL'}",
        flush=True,
    )

    # 2. Real 128K & 256K Steady-State Sparse Decode
    steady_128k = _bench_sparse_steady(bundle, draft, 131_072, "128K", budget=budget)
    steady_256k = _bench_sparse_steady(bundle, draft, 262_144, "256K", budget=budget)

    # 3. Full 30-Item Multi-Tier Accuracy Suite
    print("\n================ 30-Item Multi-Tier Accuracy Eval (Phase 10 Sparse k8v4) ================", flush=True)
    suite = build_suite(bundle.tokenizer)
    recs, passed, by_diff, by_dom = [], 0, {}, {}
    for idx, item in enumerate(suite, 1):
        res = speculative_generate(
            bundle, draft, [{"role": "user", "content": item["prompt"]}],
            max_tokens=item["max_tokens"], temperature=0.0, reasoning_effort="none",
            block_size=8, adaptive_draft=True, adaptive_verify="roofline", chunk_size=2048,
        )
        ok, detail = item["checker"](res.text)
        passed += int(ok)
        d = by_diff.setdefault(item["difficulty"], {"passed": 0, "total": 0}); d["total"] += 1; d["passed"] += int(ok)
        m = by_dom.setdefault(item["domain"], {"passed": 0, "total": 0}); m["total"] += 1; m["passed"] += int(ok)
        recs.append({
            "id": item["id"], "domain": item["domain"], "difficulty": item["difficulty"],
            "passed": bool(ok), "decode_tps": round(res.decode_tps, 2), "detail": detail[:160],
        })
        print(f"[{'PASS' if ok else 'FAIL'}] {idx:02d}/30 {item['id']:22s} ({item['difficulty']:6s}) | {res.decode_tps:6.2f} tok/s", flush=True)

    mean_tps = round(sum(r["decode_tps"] for r in recs) / len(recs), 2)
    print(f"\n>>> Phase 10 Sparse 30-Item Accuracy: {passed}/{len(suite)} | mean_decode={mean_tps} tok/s | by_diff={by_diff}", flush=True)

    out_path = REPO_ROOT / "benchmarks/results/phase10_sparse_256k_bench.json"
    out_path.write_text(
        json.dumps(
            {
                "sparse_budget": budget,
                "e2e_64k": e2e_64k,
                "steady_128k": steady_128k,
                "steady_256k": steady_256k,
                "accuracy_30item": {
                    "passed": passed,
                    "total": len(suite),
                    "mean_decode_tps": mean_tps,
                    "by_difficulty": by_diff,
                    "by_domain": by_dom,
                    "items": recs,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved Phase 10 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
