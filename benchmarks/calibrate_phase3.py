"""Automated Phase 3 Pareto calibration sweep across MoE pruning & VarLoop configs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx  # noqa: E402

from benchmarks.accuracy_eval import run_accuracy_eval  # noqa: E402
from benchmarks.speed_bench import run_speed_benchmark  # noqa: E402
from inkling_turbo.config import RuntimeConfig  # noqa: E402
from inkling_turbo.dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft  # noqa: E402
from inkling_turbo.env import get_settings  # noqa: E402
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle  # noqa: E402


CANDIDATES: list[dict[str, Any]] = [
    {
        "name": "k5",
        "moe_top_k": 5,
        "moe_core_top_k": None,
        "varloop_mode": "off",
        "varloop_cos_thresh": 0.72,
        "varloop_pass3_k": 0,
        "varloop_max_passes": 3,
    },
    {
        "name": "k4",
        "moe_top_k": 4,
        "moe_core_top_k": None,
        "varloop_mode": "off",
        "varloop_cos_thresh": 0.72,
        "varloop_pass3_k": 0,
        "varloop_max_passes": 3,
    },
    {
        "name": "k5_core3",
        "moe_top_k": 5,
        "moe_core_top_k": 3,
        "varloop_mode": "off",
        "varloop_cos_thresh": 0.72,
        "varloop_pass3_k": 0,
        "varloop_max_passes": 3,
    },
    {
        "name": "k4_core3",
        "moe_top_k": 4,
        "moe_core_top_k": 3,
        "varloop_mode": "off",
        "varloop_cos_thresh": 0.72,
        "varloop_pass3_k": 0,
        "varloop_max_passes": 3,
    },
    {
        "name": "k4_core3_moeskip0_p3k2",
        "moe_top_k": 4,
        "moe_core_top_k": 3,
        "varloop_mode": "moe_skip",
        "varloop_cos_thresh": 0.0,
        "varloop_pass3_k": 2,
        "varloop_max_passes": 3,
    },
    {
        "name": "k4_core3_moeskip0_p3k0",
        "moe_top_k": 4,
        "moe_core_top_k": 3,
        "varloop_mode": "moe_skip",
        "varloop_cos_thresh": 0.0,
        "varloop_pass3_k": 0,
        "varloop_max_passes": 3,
    },
    {
        "name": "k5_core3_moeskip70_p3k0",
        "moe_top_k": 5,
        "moe_core_top_k": 3,
        "varloop_mode": "moe_skip",
        "varloop_cos_thresh": 0.70,
        "varloop_pass3_k": 0,
        "varloop_max_passes": 3,
    },
    {
        "name": "k4_passexit2",
        "moe_top_k": 4,
        "moe_core_top_k": None,
        "varloop_mode": "pass_exit",
        "varloop_cos_thresh": 0.72,
        "varloop_pass3_k": 0,
        "varloop_max_passes": 2,
    },
]


def main() -> None:
    runtime = RuntimeConfig(use_fused_kernels=True, dense_bits=4, head_bits=4)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=runtime)
    draft, _, draft_gib = load_dflash2_draft(DEFAULT_DFLASH2_REPO, draft_bits=4)

    rows: list[dict[str, Any]] = []
    for cand in CANDIDATES:
        name = cand["name"]
        print(f"\n=== Calibrating: {name} ===", flush=True)
        for key in (
            "moe_top_k",
            "moe_core_top_k",
            "varloop_mode",
            "varloop_cos_thresh",
            "varloop_pass3_k",
            "varloop_max_passes",
        ):
            setattr(bundle.model.runtime, key, cand[key])

        acc = run_accuracy_eval(
            model_id=DEFAULT_MODEL_REPO,
            out_path=None,
            draft_mode="dflash2",
            block_size=8,
            adaptive_draft=True,
            bundle=bundle,
            draft=draft,
        )
        spd = run_speed_benchmark(
            model_id=DEFAULT_MODEL_REPO,
            out_prefix=None,
            draft_mode="dflash2",
            draft_bits=4,
            block_size=8,
            adaptive_draft=True,
            bundle=bundle,
            draft=draft,
            draft_gib=draft_gib,
            scenario_names={"zh_tw", "code", "math", "json"},
            max_tokens_override=128,
        )
        sc_map = {s["name"]: s for s in spd["scenarios"]}
        mean_tps = round(
            sum(s["decode_tps"] for s in spd["scenarios"]) / max(len(spd["scenarios"]), 1),
            2,
        )
        row = {
            "name": name,
            "config": cand,
            "accuracy_passed": acc["passed"],
            "accuracy_total": acc["total"],
            "failed_items": [it["id"] for it in acc["items"] if not it["passed"]],
            "mean_short_tps": mean_tps,
            "scenarios": {
                k: {
                    "decode_tps": v["decode_tps"],
                    "spec_stats": v.get("spec_stats"),
                }
                for k, v in sc_map.items()
            },
        }
        rows.append(row)
        print(
            f"Summary [{name}]: acc={row['accuracy_passed']}/{row['accuracy_total']} "
            f"| mean_tps={mean_tps:.2f} | zh_tw={sc_map['zh_tw']['decode_tps']:.2f} "
            f"| code={sc_map['code']['decode_tps']:.2f} | math={sc_map['math']['decode_tps']:.2f} "
            f"| json={sc_map['json']['decode_tps']:.2f}",
            flush=True,
        )
        mx.clear_cache()

    out_path = REPO_ROOT / get_settings().results_dir / "phase3_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    passing = [r for r in rows if r["accuracy_passed"] == r["accuracy_total"]]
    best = max(passing, key=lambda r: r["mean_short_tps"]) if passing else None
    payload = {
        "best_10_of_10": best["name"] if best else None,
        "candidates": rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved calibration report to {out_path} (best_10_of_10={payload['best_10_of_10']})")


if __name__ == "__main__":
    main()
