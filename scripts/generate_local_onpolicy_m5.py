# SPDX-License-Identifier: Apache-2.0
"""Generate 100% target-matched on-policy trajectories on local Apple M5 using deployed 3-bit MLX.

Runs in parallel with Colab (0.00 Colab Compute Units!) via `multi_user` continuous batching (`B=4`)
to produce pure deployed-model rollouts across zh-TW (none + thinking), Code, Math, and JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokenizers import Tokenizer

from benchmarks.multi_agent_loadtest import _async_http_stream
from inkling_turbo.detokenizer import render_chat_prompt_fast
from inkling_turbo.gateway import (
    EngineManager,
    GatewayManager,
    _BackendConnPool,
    default_server_config,
)
from inkling_turbo.loader import DEFAULT_MODEL_REPO, resolve_model_dir

CONTENT_THINK = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
MSG_MODEL = "<|message_model|>"
END_MSG = "<|end_message|>"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Local M5 deployed-3bit on-policy trajectory generator")
    parser.add_argument("--prompts", type=Path, default=REPO_ROOT / "data/dflash2_zhtw/val_prompts.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=140)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--max-think-tokens", type=int, default=380)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    model_dir = resolve_model_dir(DEFAULT_MODEL_REPO)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    chat_template = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")

    raw = [json.loads(ln) for ln in args.prompts.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(args.seed)
    rng.shuffle(raw)
    selected = raw[: args.limit]
    # Assign balanced reasoning_effort mix: 45% none, 35% low, 20% medium
    for i, rec in enumerate(selected):
        if not rec.get("reasoning_effort"):
            r = i % 20
            rec["reasoning_effort"] = "none" if r < 9 else ("low" if r < 16 else "medium")

    eport, gport = _free_port(), _free_port()
    tmp_dir = Path(tempfile.mkdtemp(prefix="inkling_m5_onpolicy_"))
    cfg: dict[str, Any] = {
        **default_server_config(),
        "engine_port": eport,
        "gateway_port": gport,
        "bind_host": "127.0.0.1",
        "api_key": "",
        "serving_mode": "multi_user",
        "max_batch_size": args.concurrency,
        "kv_pool_gib": 0.0,
        "coalesce_window_ms": 25,
        "prefill_token_budget": 0,
        "swa_kv_dtype": "bf16",
        "global_kv": "k8v4",
        "global_kv_sparse_budget": 4096,
        "max_context": 32768,
        "dense_bits": 4,
        "head_bits": 4,
        "moe_top_k": 5,
        "moe_core_k": 3,
        "prefix_cache": True,
        "prefix_cache_max_gib": 0.85,
        "auto_wake": True,
        "idle_unload_min": 0,
    }
    pool = _BackendConnPool()
    eng = EngineManager(root_dir=REPO_ROOT, logs_dir=tmp_dir, pool=pool, get_config=lambda: dict(cfg), save_config=lambda p: (cfg.update(p), dict(cfg))[1])
    gw = GatewayManager(engine=eng, pool=pool, get_config=lambda: dict(cfg), save_config=lambda p: (cfg.update(p), dict(cfg))[1])

    try:
        r_gw = gw.start()
        assert r_gw.get("ok"), f"gw.start failed: {r_gw}"
        r_eng = eng.start()
        assert r_eng.get("ok"), f"eng.start failed: {r_eng}"
        deadline = time.time() + 120.0
        while time.time() < deadline:
            st = eng.status()
            if st["state"] == "running" and st.get("health", {}).get("loaded"):
                break
            time.sleep(1.0)
        else:
            raise TimeoutError("Local M5 engine failed to boot")

        base_url = f"http://127.0.0.1:{gport}"
        sem = asyncio.Semaphore(args.concurrency)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []

        async def _run_all() -> None:
            async def _one(idx: int, rec: dict[str, Any]) -> None:
                effort = str(rec.get("reasoning_effort") or "none").strip().lower()
                temp = float(rec.get("temperature", 0.7 if str(rec.get("domain", "")).startswith("zh_tw") else 0.0))
                mt = args.max_think_tokens if effort != "none" else args.max_tokens
                prompt_text = str(rec["prompt"])
                msgs = [{"role": "user", "content": prompt_text}]
                async with sem:
                    res = await _async_http_stream(
                        base_url=base_url,
                        path="/v1/chat/completions",
                        payload={
                            "model": "inkling-2-mini",
                            "messages": msgs,
                            "max_tokens": mt,
                            "temperature": temp,
                            "reasoning_effort": effort,
                            "stream": True,
                        },
                        headers={},
                        protocol="openai",
                        timeout_s=180.0,
                    )
                if res.get("status") != 200:
                    return
                txt = str(res.get("text") or "").strip()
                reas = str(res.get("reasoning") or "").strip()
                if not txt and not reas:
                    return
                p_str = render_chat_prompt_fast(
                    chat_template, msgs, reasoning_effort=effort, add_generation_prompt=True
                )
                if effort == "none":
                    c_str = txt + END_MSG
                    has_think = False
                else:
                    if reas:
                        c_str = f"{CONTENT_THINK}{reas}{END_MSG}{MSG_MODEL}{CONTENT_TEXT}{txt}{END_MSG}"
                        has_think = True
                    else:
                        c_str = f"{CONTENT_TEXT}{txt}{END_MSG}"
                        has_think = False
                p_ids = tokenizer.encode(p_str, add_special_tokens=False).ids
                c_ids = tokenizer.encode(c_str, add_special_tokens=False).ids
                if len(c_ids) < 16:
                    return
                results.append({
                    "id": 900000 + idx,
                    "domain": str(rec.get("domain") or "zh_tw"),
                    "source": "m5_deployed_3bit_onpolicy",
                    "temperature": temp,
                    "reasoning_effort": effort,
                    "has_thought": has_think,
                    "prompt_ids": p_ids,
                    "completion_ids": c_ids,
                })
                if len(results) % 20 == 0:
                    toks = sum(len(r["completion_ids"]) for r in results)
                    dt = time.perf_counter() - t0
                    print(f"  [m5_onpolicy] {len(results)}/{len(selected)} done ({toks/max(dt,1e-6):.1f} gen tok/s, {dt:.1f}s)", flush=True)

            await asyncio.gather(*(_one(i, r) for i, r in enumerate(selected)))

        asyncio.run(_run_all())
        with args.out.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tot_c = sum(len(r["completion_ids"]) for r in results)
        print(f"[m5_onpolicy] Saved {len(results)} deployed-3bit rollouts ({tot_c} gen toks) -> {args.out} in {time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        gw.stop()
        eng.stop()
        pool.close_all()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
