# SPDX-License-Identifier: Apache-2.0
"""CLI entry point for inkling-turbo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .config import RuntimeConfig
from .dflash2_inspect import inspect_safetensors_header
from .env import Settings, get_settings, reload_settings


def _ensure_repo_root_on_path() -> None:
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)


def _add_runtime_args(p: argparse.ArgumentParser, settings: Settings) -> None:
    p.add_argument(
        "--chunk-size",
        type=int,
        default=settings.chunk_size,
        help="Prefill chunk size (env: INKLING_CHUNK_SIZE)",
    )
    p.add_argument(
        "--fuse",
        action=argparse.BooleanOptionalAction,
        default=settings.use_fused_kernels,
        help="Enable/disable Phase 1 fused Metal kernels (env: INKLING_USE_FUSED_KERNELS)",
    )
    p.add_argument(
        "--dense-bits",
        type=int,
        default=settings.dense_bits,
        help="Re-quantize attention projections (e.g. 4 or 6; env: INKLING_DENSE_BITS)",
    )
    p.add_argument(
        "--head-bits",
        type=int,
        default=settings.head_bits,
        help="Re-quantize lm_head (e.g. 4 or 6; env: INKLING_HEAD_BITS)",
    )
    p.add_argument(
        "--draft",
        choices=["off", "dflash2"],
        default=settings.draft_mode,
        help="Speculative draft mode (env: INKLING_DRAFT_MODE)",
    )
    p.add_argument(
        "--draft-model",
        default=settings.dflash2_repo,
        help="DFlash 2 draft repo or local path (env: INKLING_DFLASH2_REPO)",
    )
    p.add_argument(
        "--draft-bits",
        type=int,
        default=settings.draft_bits,
        help="Quantize DFlash 2 trunk linears, 0 for BF16 (env: INKLING_DRAFT_BITS)",
    )
    p.add_argument(
        "--draft-head-bits",
        type=int,
        default=settings.draft_head_bits,
        help="Independent bit-width for draft lm_head, 0 = share target head (env: INKLING_DRAFT_HEAD_BITS)",
    )
    p.add_argument(
        "--block-size",
        type=int,
        default=settings.block_size,
        help="DFlash 2 block size K (env: INKLING_BLOCK_SIZE)",
    )
    p.add_argument(
        "--adaptive-draft",
        action=argparse.BooleanOptionalAction,
        default=settings.adaptive_draft,
        help="Auto-fallback to 1-tok decode when EWMA tau drops (env: INKLING_ADAPTIVE_DRAFT)",
    )
    p.add_argument(
        "--min-tau-threshold",
        type=float,
        default=settings.min_tau_threshold,
        help="Adaptive draft fallback EWMA threshold (env: INKLING_MIN_TAU_THRESHOLD)",
    )
    p.add_argument(
        "--adaptive-verify",
        choices=("off", "min_p", "roofline"),
        default=settings.adaptive_verify,
        help="Per-step confidence-gated verify length truncation (env: INKLING_ADAPTIVE_VERIFY)",
    )
    p.add_argument(
        "--verify-min-p",
        type=float,
        default=settings.verify_min_p,
        help="Min draft probability for adaptive_verify=min_p (env: INKLING_VERIFY_MIN_P)",
    )
    p.add_argument(
        "--verify-conf-power",
        type=float,
        default=settings.verify_conf_power,
        help="Confidence calibration exponent for adaptive_verify=roofline (env: INKLING_VERIFY_CONF_POWER)",
    )
    p.add_argument(
        "--global-kv",
        choices=("fp16", "k8v4"),
        default=settings.global_kv_mode,
        help="Global KV cache precision: fp16 or FWHT-128 rotated k8v4 (env: INKLING_GLOBAL_KV_MODE)",
    )
    p.add_argument(
        "--global-kv-sparse-budget",
        type=int,
        default=settings.global_kv_sparse_budget,
        help="Quest 64-token page-level Top-K sparse budget for k8v4 Global KV (0=off, e.g. 4096)",
    )
    p.add_argument(
        "--moe-top-k",
        type=int,
        default=settings.moe_top_k,
        help="MoE experts per token (env: INKLING_MOE_TOP_K)",
    )
    p.add_argument(
        "--moe-core-k",
        type=int,
        default=settings.moe_core_top_k,
        help="Optional MoE top-k for core Pass 1/2 (env: INKLING_MOE_CORE_K)",
    )
    p.add_argument(
        "--moe-pass3-k",
        type=int,
        default=settings.moe_pass3_top_k,
        help="Optional MoE top-k for core Pass 3 (env: INKLING_MOE_PASS3_K)",
    )
    p.add_argument(
        "--moe-top-p",
        type=float,
        default=settings.moe_top_p,
        help="Optional zero-sync core MoE top-p DRAM elision threshold (env: INKLING_MOE_TOP_P)",
    )
    p.add_argument(
        "--moe-min-k",
        type=int,
        default=settings.moe_min_k,
        help="Minimum active experts when --moe-top-p is set (env: INKLING_MOE_MIN_K)",
    )
    p.add_argument(
        "--varloop",
        choices=["off", "moe_skip", "pass_exit"],
        default=settings.varloop_mode,
        help="Adaptive VarLoop Pass 3 mode (env: INKLING_VARLOOP_MODE)",
    )
    p.add_argument(
        "--varloop-thresh",
        type=float,
        default=settings.varloop_cos_thresh,
        help="VarLoop Pass1-Pass2 cosine threshold (env: INKLING_VARLOOP_THRESH)",
    )
    p.add_argument(
        "--varloop-pass3-k",
        type=int,
        default=settings.varloop_pass3_k,
        help="Pass 3 MoE top-k when moe_skip triggers (env: INKLING_VARLOOP_PASS3_K)",
    )
    p.add_argument(
        "--varloop-max-passes",
        type=int,
        default=settings.varloop_max_passes,
        help="Max loop passes when varloop=pass_exit (env: INKLING_VARLOOP_MAX_PASSES)",
    )
    p.add_argument(
        "--vision",
        action=argparse.BooleanOptionalAction,
        default=settings.vision_enabled,
        help="Enable Inkling2 vision tower for image inputs (env: INKLING_VISION)",
    )
    p.add_argument(
        "--vision-max-side",
        type=int,
        default=settings.vision_max_side,
        help="Max image pixel budget side length sqrt(max_pixels) (env: INKLING_VISION_MAX_SIDE)",
    )
    p.add_argument(
        "--prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=settings.prefix_cache,
        help="Enable/disable multi-checkpoint Prefix KV cache (env: INKLING_PREFIX_CACHE)",
    )
    p.add_argument(
        "--prefix-cache-max-gib",
        type=float,
        default=settings.prefix_cache_max_gib,
        help="Max Prefix KV cache RAM budget in GiB (env: INKLING_PREFIX_CACHE_MAX_GIB)",
    )
    p.add_argument(
        "--swa-kv-dtype",
        choices=("bf16", "int8"),
        default=settings.swa_kv_dtype,
        help="SWA ring KV cache dtype in multi-user pool: bf16 or int8 (env: INKLING_SWA_KV_DTYPE)",
    )
    p.add_argument(
        "--draft-shortlist-size",
        type=int,
        default=settings.draft_shortlist_size,
        help="Lossless bilingual draft vocab shortlist size (0=full 200K, e.g. 49152 for 48K)",
    )
    p.add_argument(
        "--draft-max-ctx",
        type=int,
        default=settings.draft_max_ctx,
        help="Max context length before DFlash 2 auto-steps aside (0=unlimited, default 32768)",
    )


def build_parser(settings: Optional[Settings] = None) -> argparse.ArgumentParser:
    cfg = settings or get_settings()
    parser = argparse.ArgumentParser(prog="inkling-turbo")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Path to .env file overriding default paths and runtime flags",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Print M5 Metal info, resolved env settings, and dflash2 inspection")
    p_info.add_argument("--dflash2", type=Path, default=None)

    p_chat = sub.add_parser("chat", help="Run single prompt generation")
    p_chat.add_argument("--model", default=cfg.model_repo)
    p_chat.add_argument("--prompt", required=True)
    p_chat.add_argument("--image", action="append", default=None, help="Optional image file path(s) for multimodal chat")
    p_chat.add_argument("--max-tokens", type=int, default=256)
    p_chat.add_argument("--temp", type=float, default=0.0)
    p_chat.add_argument("--effort", default="none")
    _add_runtime_args(p_chat, cfg)

    p_bench = sub.add_parser("bench", help="Run 5-scenario speed benchmark")
    p_bench.add_argument("--model", default=cfg.model_repo)
    p_bench.add_argument("--out", type=Path, default=cfg.results_dir / "phase1_baseline")
    _add_runtime_args(p_bench, cfg)

    p_eval = sub.add_parser("eval", help="Run 10-item accuracy regression suite")
    p_eval.add_argument("--model", default=cfg.model_repo)
    p_eval.add_argument("--out", type=Path, default=cfg.results_dir / "phase1_accuracy.json")
    _add_runtime_args(p_eval, cfg)

    p_eng = sub.add_parser("engine", help="Run isolated MLX HTTP engine worker")
    p_eng.add_argument("--host", default="127.0.0.1")
    p_eng.add_argument("--port", type=int, default=8081)
    p_eng.add_argument("--model", default=cfg.model_repo)
    p_eng.add_argument("--max-context", type=int, default=32768)
    p_eng.add_argument(
        "--serving-mode",
        choices=("solo_turbo", "multi_user"),
        default=cfg.serving_mode,
        help="Master switch: solo_turbo (single-user peak speed) or multi_user (continuous batching)",
    )
    p_eng.add_argument("--max-batch-size", type=int, default=cfg.max_batch_size)
    p_eng.add_argument("--kv-pool-gib", type=float, default=cfg.kv_pool_gib)
    p_eng.add_argument("--coalesce-window-ms", type=int, default=cfg.coalesce_window_ms)
    p_eng.add_argument("--prefill-token-budget", type=int, default=cfg.prefill_token_budget)
    p_eng.add_argument(
        "--disk-kv-cache",
        action=argparse.BooleanOptionalAction,
        default=cfg.disk_kv_cache,
    )
    p_eng.add_argument("--disk-kv-max-gib", type=float, default=cfg.disk_kv_max_gib)
    _add_runtime_args(p_eng, cfg)

    p_daemon = sub.add_parser("daemon", help="Run zero-MLX control, observability & Agent gateway daemon")
    p_daemon.add_argument("--control-port", type=int, default=18088)
    p_daemon.add_argument("--auto-start-engine", action="store_true")
    p_daemon.add_argument("--no-gateway", action="store_true")

    p_serve = sub.add_parser("serve", help="Start daemon + Agent gateway + engine (alias for daemon --auto-start-engine)")
    p_serve.add_argument("--control-port", type=int, default=18088)
    p_serve.add_argument("--no-gateway", action="store_true")

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env-file", type=Path, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    settings = reload_settings(pre_args.env_file) if pre_args.env_file else get_settings()

    parser = build_parser(settings)
    args = parser.parse_args(argv)

    if args.cmd == "daemon":
        from .gateway import run_daemon

        run_daemon(
            control_port=args.control_port,
            auto_start_engine=args.auto_start_engine,
            start_gateway=not args.no_gateway,
        )
        return

    if args.cmd == "serve":
        from .gateway import run_daemon

        run_daemon(
            control_port=args.control_port,
            auto_start_engine=True,
            start_gateway=not args.no_gateway,
        )
        return

    import mlx.core as mx

    if args.cmd == "info":
        print("MLX version:", mx.__version__)
        print("Metal available:", mx.metal.is_available())
        print("Device info:", json.dumps(mx.device_info(), indent=2))
        print("Resolved settings:", json.dumps(settings.summary_dict(), indent=2, ensure_ascii=False))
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
        chunk_size=getattr(args, "chunk_size", settings.chunk_size),
        use_fused_kernels=getattr(args, "fuse", settings.use_fused_kernels),
        dense_bits=getattr(args, "dense_bits", settings.dense_bits),
        head_bits=getattr(args, "head_bits", settings.head_bits),
        global_kv_mode=getattr(args, "global_kv", settings.global_kv_mode),
        global_kv_sparse_budget=getattr(
            args, "global_kv_sparse_budget", settings.global_kv_sparse_budget
        ),
        swa_kv_dtype=getattr(args, "swa_kv_dtype", settings.swa_kv_dtype),
        moe_top_k=getattr(args, "moe_top_k", settings.moe_top_k),
        moe_core_top_k=getattr(args, "moe_core_k", settings.moe_core_top_k),
        moe_pass3_top_k=getattr(args, "moe_pass3_k", settings.moe_pass3_top_k),
        moe_top_p=getattr(args, "moe_top_p", settings.moe_top_p),
        moe_min_k=getattr(args, "moe_min_k", settings.moe_min_k),
        varloop_mode=getattr(args, "varloop", settings.varloop_mode),
        varloop_cos_thresh=getattr(args, "varloop_thresh", settings.varloop_cos_thresh),
        varloop_pass3_k=getattr(args, "varloop_pass3_k", settings.varloop_pass3_k),
        varloop_max_passes=getattr(args, "varloop_max_passes", settings.varloop_max_passes),
    )

    draft_mode = getattr(args, "draft", settings.draft_mode)
    draft_bits_raw = getattr(args, "draft_bits", settings.draft_bits)
    draft_bits = None if draft_bits_raw == 0 else draft_bits_raw
    draft_head_bits_raw = getattr(args, "draft_head_bits", settings.draft_head_bits)
    draft_head_bits = None if draft_head_bits_raw == 0 else draft_head_bits_raw
    block_size = getattr(args, "block_size", settings.block_size)
    draft_model_id = getattr(args, "draft_model", settings.dflash2_repo)
    adaptive_draft = getattr(args, "adaptive_draft", settings.adaptive_draft)
    min_tau_threshold = getattr(args, "min_tau_threshold", settings.min_tau_threshold)
    adaptive_verify = getattr(args, "adaptive_verify", settings.adaptive_verify)
    verify_min_p = getattr(args, "verify_min_p", settings.verify_min_p)
    verify_conf_power = getattr(args, "verify_conf_power", settings.verify_conf_power)

    if args.cmd == "engine":
        from .engine_server import run_engine_server

        run_engine_server(
            host=args.host,
            port=args.port,
            model_id=args.model,
            runtime=runtime,
            draft_mode=draft_mode,
            draft_model_id=draft_model_id,
            draft_bits=draft_bits,
            draft_head_bits=draft_head_bits,
            block_size=block_size,
            adaptive_draft=adaptive_draft,
            min_tau_threshold=min_tau_threshold,
            adaptive_verify=adaptive_verify,
            verify_min_p=verify_min_p,
            verify_conf_power=verify_conf_power,
            max_context=args.max_context,
            vision_enabled=bool(getattr(args, "vision", settings.vision_enabled)),
            vision_max_side=int(getattr(args, "vision_max_side", settings.vision_max_side)),
            prefix_cache_enabled=bool(getattr(args, "prefix_cache", settings.prefix_cache)),
            prefix_cache_max_gib=float(
                getattr(args, "prefix_cache_max_gib", settings.prefix_cache_max_gib)
            ),
            serving_mode=str(getattr(args, "serving_mode", settings.serving_mode)),
            max_batch_size=int(getattr(args, "max_batch_size", settings.max_batch_size)),
            kv_pool_gib=float(getattr(args, "kv_pool_gib", settings.kv_pool_gib)),
            coalesce_window_ms=int(getattr(args, "coalesce_window_ms", settings.coalesce_window_ms)),
            prefill_token_budget=int(getattr(args, "prefill_token_budget", settings.prefill_token_budget)),
            disk_kv_cache=bool(getattr(args, "disk_kv_cache", settings.disk_kv_cache)),
            disk_kv_max_gib=float(getattr(args, "disk_kv_max_gib", settings.disk_kv_max_gib)),
            draft_shortlist_size=int(getattr(args, "draft_shortlist_size", settings.draft_shortlist_size)),
            draft_max_ctx=int(getattr(args, "draft_max_ctx", settings.draft_max_ctx)),
        )
        return

    if args.cmd == "chat":
        from .dflash2 import load_dflash2_draft
        from .generate import stream_generate
        from .loader import load_bundle
        from .speculative import stream_speculative_generate

        vision_on = bool(getattr(args, "vision", settings.vision_enabled)) or bool(args.image)
        vision_max_side = int(getattr(args, "vision_max_side", settings.vision_max_side))
        bundle = load_bundle(args.model, runtime=runtime, load_vision=vision_on)
        vis_s = f" (+ {bundle.vision_gb:.2f} GiB vision)" if bundle.vision is not None else ""
        print(
            f"Loaded {bundle.weights_gb:.2f} GiB weights{vis_s} in {bundle.load_time_s:.2f}s",
            flush=True,
        )
        draft = None
        if draft_mode == "dflash2":
            draft, d_load, d_gib = load_dflash2_draft(draft_model_id, draft_bits=draft_bits)
            print(
                f"Loaded DFlash2 draft ({d_gib:.2f} GiB) in {d_load:.2f}s",
                flush=True,
            )
        if args.image:
            parts: list[dict[str, object]] = [
                {"type": "image_url", "image_url": {"url": p}} for p in args.image
            ]
            parts.append({"type": "text", "text": args.prompt})
            messages = [{"role": "user", "content": parts}]
        else:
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
                adaptive_verify=adaptive_verify,
                verify_min_p=verify_min_p,
                verify_conf_power=verify_conf_power,
                draft_head_bits=draft_head_bits,
                vision_max_side=vision_max_side,
                allow_local_image_paths=bool(args.image),
            )
            if draft is not None
            else stream_generate(
                bundle,
                messages,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                reasoning_effort=args.effort,
                vision_max_side=vision_max_side,
                allow_local_image_paths=bool(args.image),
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
            adaptive_verify=adaptive_verify,
            verify_min_p=verify_min_p,
            verify_conf_power=verify_conf_power,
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
            adaptive_verify=adaptive_verify,
            verify_min_p=verify_min_p,
            verify_conf_power=verify_conf_power,
        )


if __name__ == "__main__":
    main()
