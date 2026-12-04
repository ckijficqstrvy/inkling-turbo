"""CLI entry point for inkling-turbo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx

from .config import RuntimeConfig
from .dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft
from .dflash2_inspect import inspect_safetensors_header
from .generate import generate, stream_generate
from .loader import DEFAULT_MODEL_REPO, load_bundle
from .speculative import stream_speculative_generate


def _ensure_repo_root_on_path() -> None:
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)


def _add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-fuse", action="store_true", help="Disable Phase 1 fused Metal kernels")
    p.add_argument("--dense-bits", type=int, default=None, help="Re-quantize attention projections (e.g. 4 or 6)")
    p.add_argument("--head-bits", type=int, default=None, help="Re-quantize lm_head (e.g. 4 or 6)")
    p.add_argument("--draft", choices=["off", "dflash2"], default="off", help="Speculative draft mode")
    p.add_argument("--draft-model", default=DEFAULT_DFLASH2_REPO, help="DFlash 2 draft repo or local path")
    p.add_argument("--draft-bits", type=int, default=4, help="Quantize DFlash 2 trunk linears (0 for BF16)")
    p.add_argument("--draft-head-bits", type=int, default=0, help="Independent bit-width for draft lm_head (0 = share target head, e.g. 3)")
    p.add_argument("--block-size", type=int, default=8, help="DFlash 2 block size K (default 8)")
    p.add_argument("--adaptive-draft", action="store_true", help="Auto-fallback to 1-tok decode when EWMA tau drops")
    p.add_argument("--min-tau-threshold", type=float, default=2.3, help="Adaptive draft fallback EWMA threshold")
    p.add_argument("--moe-top-k", type=int, default=8, help="MoE experts per token (default 8)")
    p.add_argument("--moe-core-k", type=int, default=None, help="Optional MoE top-k for core Pass 1/2")
    p.add_argument("--moe-pass3-k", type=int, default=None, help="Optional MoE top-k for core Pass 3")
    p.add_argument("--moe-top-p", type=float, default=None, help="Optional zero-sync core MoE top-p DRAM elision threshold")
    p.add_argument("--moe-min-k", type=int, default=2, help="Minimum active experts when --moe-top-p is set")
    p.add_argument("--varloop", choices=["off", "moe_skip", "pass_exit"], default="off", help="Adaptive VarLoop Pass 3 mode")
    p.add_argument("--varloop-thresh", type=float, default=0.72, help="VarLoop Pass1-Pass2 cosine threshold")
    p.add_argument("--varloop-pass3-k", type=int, default=0, help="Pass 3 MoE top-k when moe_skip triggers")
    p.add_argument("--varloop-max-passes", type=int, default=3, help="Max loop passes when varloop=pass_exit")


def main() -> None:
    parser = argparse.ArgumentParser(prog="inkling-turbo")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Print M5 Metal info and dflash2 inspection")
    p_info.add_argument("--dflash2", type=Path, default=None)

    p_chat = sub.add_parser("chat", help="Run single prompt generation")
    p_chat.add_argument("--model", default=DEFAULT_MODEL_REPO)
    p_chat.add_argument("--prompt", required=True)
    p_chat.add_argument("--max-tokens", type=int, default=256)
    p_chat.add_argument("--temp", type=float, default=0.0)
    p_chat.add_argument("--effort", default="none")
    _add_runtime_args(p_chat)

    p_bench = sub.add_parser("bench", help="Run 5-scenario speed benchmark")
    p_bench.add_argument("--model", default=DEFAULT_MODEL_REPO)
    p_bench.add_argument("--out", type=Path, default=Path("benchmarks/results/phase1_baseline"))
    _add_runtime_args(p_bench)

    p_eval = sub.add_parser("eval", help="Run 10-item accuracy regression suite")
    p_eval.add_argument("--model", default=DEFAULT_MODEL_REPO)
    p_eval.add_argument("--out", type=Path, default=Path("benchmarks/results/phase1_accuracy.json"))
    _add_runtime_args(p_eval)

    args = parser.parse_args()

    if args.cmd == "info":
        print("MLX version:", mx.__version__)
        print("Metal available:", mx.metal.is_available())
        print("Device info:", json.dumps(mx.device_info(), indent=2))
        kw = {"path": args.dflash2} if args.dflash2 else {}
        try:
            df = inspect_safetensors_header(**kw)
            print(
                f"DFlash2: {df['path']} | {df['size_mb']:.1f} MB | "
                f"tensors={df['num_tensors']} | metadata={df['metadata']}"
            )
        except FileNotFoundError as exc:
            print("DFlash2 not found:", exc)
        return

    runtime = RuntimeConfig(
        use_fused_kernels=not getattr(args, "no_fuse", False),
        dense_bits=getattr(args, "dense_bits", None),
        head_bits=getattr(args, "head_bits", None),
        moe_top_k=getattr(args, "moe_top_k", 8),
        moe_core_top_k=getattr(args, "moe_core_k", None),
        moe_pass3_top_k=getattr(args, "moe_pass3_k", None),
        moe_top_p=getattr(args, "moe_top_p", None),
        moe_min_k=getattr(args, "moe_min_k", 2),
        varloop_mode=getattr(args, "varloop", "off"),
        varloop_cos_thresh=getattr(args, "varloop_thresh", 0.72),
        varloop_pass3_k=getattr(args, "varloop_pass3_k", 0),
        varloop_max_passes=getattr(args, "varloop_max_passes", 3),
    )

    draft_mode = getattr(args, "draft", "off")
    draft_bits_raw = getattr(args, "draft_bits", 4)
    draft_bits = None if draft_bits_raw == 0 else draft_bits_raw
    draft_head_bits_raw = getattr(args, "draft_head_bits", 0)
    draft_head_bits = None if draft_head_bits_raw == 0 else draft_head_bits_raw
    block_size = getattr(args, "block_size", 8)
    draft_model_id = getattr(args, "draft_model", DEFAULT_DFLASH2_REPO)
    adaptive_draft = getattr(args, "adaptive_draft", False)
    min_tau_threshold = getattr(args, "min_tau_threshold", 2.3)

    if args.cmd == "chat":
        bundle = load_bundle(args.model, runtime=runtime)
        print(
            f"Loaded {bundle.weights_gb:.2f} GiB weights in {bundle.load_time_s:.2f}s",
            flush=True,
        )
        draft = None
        if draft_mode == "dflash2":
            draft, d_load, d_gib = load_dflash2_draft(draft_model_id, draft_bits=draft_bits)
            print(
                f"Loaded DFlash2 draft ({d_gib:.2f} GiB) in {d_load:.2f}s",
                flush=True,
            )
        messages = [{"role": "user", "content": args.prompt}]
        final = None
        gen_iter = (
            stream_speculative_generate(
                bundle,
                draft,
                messages,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                reasoning_effort=args.effort,
                block_size=block_size,
                adaptive_draft=adaptive_draft,
                min_tau_threshold=min_tau_threshold,
                draft_head_bits=draft_head_bits,
            )
            if draft is not None
            else stream_generate(
                bundle,
                messages,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                reasoning_effort=args.effort,
            )
        )
        for _, piece, res in gen_iter:
            if res is not None:
                final = res
            else:
                print(piece, end="", flush=True)
        print()
        if final is not None:
            tau_s = (
                f" | tau={final.spec_stats['mean_accept_len']:.2f}"
                if final.spec_stats
                else ""
            )
            print(
                f"\n[prefill={final.prefill_tps:.1f} p/s ({final.prompt_tokens} tok) | "
                f"decode={final.decode_tps:.1f} tok/s ({final.completion_tokens} tok){tau_s} | "
                f"peak_metal={final.peak_metal_gib:.2f} GiB | rss={final.rss_gib:.2f} GiB]"
            )
    elif args.cmd == "bench":
        _ensure_repo_root_on_path()
        from benchmarks.speed_bench import run_speed_benchmark

        run_speed_benchmark(
            model_id=args.model,
            out_prefix=args.out,
            runtime=runtime,
            draft_mode=draft_mode,
            draft_model_id=draft_model_id,
            draft_bits=draft_bits,
            draft_head_bits=draft_head_bits,
            block_size=block_size,
            adaptive_draft=adaptive_draft,
            min_tau_threshold=min_tau_threshold,
        )
    elif args.cmd == "eval":
        _ensure_repo_root_on_path()
        from benchmarks.accuracy_eval import run_accuracy_eval

        run_accuracy_eval(
            model_id=args.model,
            out_path=args.out,
            runtime=runtime,
            draft_mode=draft_mode,
            draft_model_id=draft_model_id,
            draft_bits=draft_bits,
            draft_head_bits=draft_head_bits,
            block_size=block_size,
            adaptive_draft=adaptive_draft,
            min_tau_threshold=min_tau_threshold,
        )


if __name__ == "__main__":
    main()
