"""Phase 0-3 unified 5-scenario speed benchmark aligned with Strata-inkling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx

from inkling_turbo.config import RuntimeConfig
from inkling_turbo.dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft
from inkling_turbo.env import get_settings
from inkling_turbo.generate import generate
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle
from inkling_turbo.speculative import speculative_generate


def _build_9k6_prompt(tokenizer) -> str:
    paragraph = (
        "在現代分散式系統與大型語言模型推論引擎的設計中，記憶體頻寬往往是決定每 token 解碼延遲的首要瓶頸。"
        "當活躍參數需要從統一記憶體反覆搬運至計算單元時，快取局部性、量化位元數以及算子融合程度都會直接影響實際吞吐量。"
        "此外，混合滑動視窗注意力機制能有效限制長序列推論時的 KV Cache 膨脹幅度，使消費級硬體也能穩定維持數萬 tokens 的上下文視窗。\n"
    )
    para_ids = len(tokenizer.encode(paragraph).ids)
    target_body_tokens = 9450
    repeats = max(1, target_body_tokens // max(para_ids, 1))
    needle = "\n【系統核心記錄】專案代號 INK-M5-90T 的目標延遲門檻為 11.1 毫秒，快取分頁大小固定為 1024。\n"
    body = (paragraph * (repeats // 2)) + needle + (paragraph * (repeats - repeats // 2))
    return (
        f"請仔細閱讀以下長篇文章，並在最後精準回答問題。\n\n{body}\n\n"
        "問題：請問文中提到的專案代號 INK-M5-90T 的目標延遲門檻與快取分頁大小分別是多少？請直接簡潔回答。"
    )


def run_speed_benchmark(
    model_id: str = DEFAULT_MODEL_REPO,
    out_prefix: Optional[Path] = get_settings().results_dir / "phase0_baseline",
    runtime: Optional[RuntimeConfig] = None,
    draft_mode: str = "off",
    draft_model_id: str = DEFAULT_DFLASH2_REPO,
    draft_bits: Optional[int] = 4,
    draft_head_bits: Optional[int] = None,
    block_size: int = 8,
    adaptive_draft: bool = False,
    min_tau_threshold: float = 2.3,
    adaptive_verify: str = "off",
    verify_min_p: float = 0.35,
    verify_conf_power: float = 1.0,
    bundle=None,
    draft=None,
    draft_gib: float = 0.0,
    scenario_names: Optional[set[str]] = None,
    max_tokens_override: Optional[int] = None,
) -> dict[str, Any]:
    runtime = bundle.model.runtime if bundle is not None else (runtime or RuntimeConfig())
    if bundle is None:
        bundle = load_bundle(model_id, runtime=runtime)
    if draft is None and draft_mode == "dflash2":
        draft, _, draft_gib = load_dflash2_draft(draft_model_id, draft_bits=draft_bits)

    def _run_one(msgs, max_tokens: int, temperature: float):
        if draft is not None:
            return speculative_generate(
                bundle,
                draft,
                msgs,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort="none",
                block_size=block_size,
                adaptive_draft=adaptive_draft,
                min_tau_threshold=min_tau_threshold,
                adaptive_verify=adaptive_verify,
                verify_min_p=verify_min_p,
                verify_conf_power=verify_conf_power,
                draft_head_bits=draft_head_bits,
                chunk_size=runtime.chunk_size,
            )
        return generate(
            bundle,
            msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort="none",
            chunk_size=runtime.chunk_size,
        )

    # Warmup passes for both greedy (t=0.0) and stochastic (t=1.0) code paths
    for w_temp in (0.0, 1.0):
        _ = _run_one(
            [{"role": "user", "content": "請用一句話打招呼。"}],
            max_tokens=16,
            temperature=w_temp,
        )

    scenarios = [
        {
            "name": "zh_tw",
            "label": "繁中日常 (t=1.0)",
            "prompt": "請用繁體中文詳細說明 Mixture of Experts（MoE）模型在 Apple Silicon 本機推論的三大優勢與記憶體頻寬瓶頸。",
            "temperature": 1.0,
            "max_tokens": 256,
        },
        {
            "name": "code",
            "label": "寫碼 (t=0.2)",
            "prompt": "Write a clean Python implementation of a thread-safe LRU Cache using OrderedDict, including type hints and brief docstrings.",
            "temperature": 0.2,
            "max_tokens": 256,
        },
        {
            "name": "math",
            "label": "數學 (t=0.0)",
            "prompt": "Solve step by step: A bag has 5 red balls and 3 blue balls. Two balls are drawn without replacement. What is the exact probability that both balls are red? Express your final answer as a simplified fraction.",
            "temperature": 0.0,
            "max_tokens": 256,
        },
        {
            "name": "json",
            "label": "JSON 輸出 (t=0.0)",
            "prompt": 'Extract the fields into strict JSON only (no markdown fences): "台北總公司於2026年12月採購了8台搭載M5晶片與24GB記憶體的MacBook Pro，單價新台幣68900元，負責人為林志明。" Keys: city, year, month, item, quantity, chip, memory_gb, unit_price_twd, owner.',
            "temperature": 0.0,
            "max_tokens": 256,
        },
        {
            "name": "long_9k6",
            "label": "9.6K 長文 (t=0.0)",
            "prompt": _build_9k6_prompt(bundle.tokenizer),
            "temperature": 0.0,
            "max_tokens": 128,
        },
    ]

    results: list[dict[str, Any]] = []
    for sc in scenarios:
        if scenario_names is not None and sc["name"] not in scenario_names:
            continue
        mx.random.seed(42)
        n_toks = max_tokens_override if max_tokens_override is not None else sc["max_tokens"]
        res = _run_one(
            [{"role": "user", "content": sc["prompt"]}],
            max_tokens=n_toks,
            temperature=sc["temperature"],
        )
        entry = {
            "name": sc["name"],
            "label": sc["label"],
            "temperature": sc["temperature"],
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "prefill_tps": round(res.prefill_tps, 2),
            "decode_tps": round(res.decode_tps, 2),
            "ttft_s": round(res.ttft_s, 3),
            "peak_metal_gib": round(res.peak_metal_gib, 3),
            "active_metal_gib": round(res.active_metal_gib, 3),
            "rss_gib": round(res.rss_gib, 3),
            "spec_stats": res.spec_stats,
            "preview": res.text[:160].replace("\n", " "),
        }
        results.append(entry)
        tau_str = (
            f" | tau={res.spec_stats['mean_accept_len']:.2f}"
            if res.spec_stats
            else ""
        )
        print(
            f"[{entry['name']:8s}] p_tok={entry['prompt_tokens']:5d} | "
            f"c_tok={entry['completion_tokens']:3d} | "
            f"prefill={entry['prefill_tps']:6.1f} p/s | "
            f"decode={entry['decode_tps']:5.2f} tok/s{tau_str} | "
            f"peak_metal={entry['peak_metal_gib']:.2f} GiB | "
            f"rss={entry['rss_gib']:.2f} GiB"
        )

    payload = {
        "model_id": model_id,
        "use_fused_kernels": runtime.use_fused_kernels,
        "dense_bits": runtime.dense_bits,
        "head_bits": runtime.head_bits,
        "draft_mode": draft_mode,
        "draft_bits": draft_bits if draft is not None else None,
        "draft_head_bits": draft_head_bits if draft is not None else None,
        "block_size": block_size if draft is not None else None,
        "adaptive_draft": adaptive_draft if draft is not None else False,
        "min_tau_threshold": min_tau_threshold if draft is not None and adaptive_draft else None,
        "moe_top_k": runtime.moe_top_k,
        "moe_core_top_k": runtime.moe_core_top_k,
        "moe_pass3_top_k": runtime.moe_pass3_top_k,
        "moe_top_p": runtime.moe_top_p,
        "moe_min_k": runtime.moe_min_k,
        "varloop_mode": runtime.varloop_mode,
        "varloop_cos_thresh": runtime.varloop_cos_thresh,
        "varloop_pass3_k": runtime.varloop_pass3_k,
        "varloop_max_passes": runtime.varloop_max_passes,
        "draft_gib": round(draft_gib, 3) if draft is not None else 0.0,
        "weights_gib": round(bundle.weights_gb, 3),
        "load_time_s": round(bundle.load_time_s, 3),
        "device_name": mx.device_info().get("device_name"),
        "mlx_version": mx.__version__,
        "scenarios": results,
    }

    if out_prefix is None:
        return payload

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        f"# Speed Benchmark ({model_id})",
        "",
        f"- **Weights (text-only)**: `{payload['weights_gib']:.2f} GiB` | **Cold Load**: `{payload['load_time_s']:.2f} s`",
        f"- **Device**: `{payload['device_name']}` | **MLX**: `{payload['mlx_version']}`",
        "",
        "| 場景 | Prompt Tok | Gen Tok | Prefill (p/s) | Decode (tok/s) | τ | TTFT (s) | Peak Metal (GiB) | RSS (GiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        tau_cell = (
            f"{r['spec_stats']['mean_accept_len']:.2f}" if r.get("spec_stats") else "—"
        )
        lines.append(
            f"| {r['label']} | {r['prompt_tokens']} | {r['completion_tokens']} | "
            f"{r['prefill_tps']:.1f} | **{r['decode_tps']:.2f}** | {tau_cell} | {r['ttft_s']:.2f} | "
            f"{r['peak_metal_gib']:.2f} | {r['rss_gib']:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report to {json_path} and {md_path}")
    return payload


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL_REPO
    run_speed_benchmark(model_id=model)
