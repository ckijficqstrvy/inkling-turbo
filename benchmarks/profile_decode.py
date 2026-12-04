"""Per-visit and component decode latency profiler for Phase 1 bottleneck analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import mlx.core as mx

from inkling_turbo.config import RuntimeConfig
from inkling_turbo.env import get_settings
from inkling_turbo.generate import prefill_prompt, render_chat_prompt, sample_next_token
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle


def profile_decode(
    model_id: str = DEFAULT_MODEL_REPO,
    steps: int = 10,
    out_path: Path = get_settings().results_dir / "phase1_profile.json",
    runtime: Optional[RuntimeConfig] = None,
) -> dict:
    runtime = runtime or get_settings().to_runtime_config()
    bundle = load_bundle(model_id, runtime=runtime)
    prompt = render_chat_prompt(
        bundle.chat_template,
        [{"role": "user", "content": "Explain KV cache in one sentence."}],
        reasoning_effort="none",
    )
    ids = bundle.tokenizer.encode(prompt).ids
    cache = bundle.model.make_cache()
    logits = prefill_prompt(bundle, ids, cache, chunk_size=runtime.chunk_size)
    tok = sample_next_token(logits, temperature=0.0)
    mx.eval(tok)

    for _ in range(3):
        logits = bundle.model(tok[:, None], cache=cache, last_only=True)
        tok = sample_next_token(logits, temperature=0.0)
        mx.eval(tok)

    stats: dict[str, float] = {}
    for _ in range(steps):
        logits = bundle.model(
            tok[:, None], cache=cache, last_only=True, profile_stats=stats
        )
        tok = sample_next_token(logits, temperature=0.0)
        mx.eval(tok)

    per_step_ms = {k: round((v / steps) * 1000.0, 3) for k, v in sorted(stats.items())}
    total_layer_ms = round(sum(per_step_ms.values()), 3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "steps": steps,
        "use_fused_kernels": runtime.use_fused_kernels,
        "dense_bits": runtime.dense_bits,
        "head_bits": runtime.head_bits,
        "weights_gib": round(bundle.weights_gb, 3),
        "total_synchronized_layer_ms_per_tok": total_layer_ms,
        "per_visit_ms": per_step_ms,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Profiled {steps} steps: total synchronized layer time = {total_layer_ms:.2f} ms/tok")
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-fuse", action="store_true")
    p.add_argument("--dense-bits", type=int, default=None)
    p.add_argument("--head-bits", type=int, default=None)
    p.add_argument("--out", type=Path, default=get_settings().results_dir / "phase1_profile.json")
    args = p.parse_args()
    profile_decode(
        out_path=args.out,
        runtime=RuntimeConfig(
            use_fused_kernels=not args.no_fuse,
            dense_bits=args.dense_bits,
            head_bits=args.head_bits,
        ),
    )
