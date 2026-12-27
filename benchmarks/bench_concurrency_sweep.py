"""Multi-user concurrency sweet-spot sweep on Apple M5 24 GB (Route 3A mix18).

Zero third-party HTTP dependencies (pure Python 3.10+ stdlib asyncio).
Measures per-user decode tok/s, aggregate tok/s, TTFT p50/p95, total latency, Peak Metal GiB,
Prefill tok/s, and exact Paged KV pool usage across:
  1. Solo Turbo (N=1 with Draft v4 + 64K shortlist) baseline
  2. Multi-User max_batch_size=4 (M5 24GB default):
     - Simultaneous Burst: N = 1, 2, 4, 6, 8, 12, 15 users (shared Radix system prefix)
     - Realistic Staggered Agent Duty-Cycle (2 turns/agent, 2.5s tool pause): N = 4, 8, 12, 15, 20
     - Long-Context Prefill & KV calibration (4K, 8K, 16K prompts)
  3. Multi-User max_batch_size=8:
     - Simultaneous Burst: N = 2, 4, 6, 8, 12, 15 users (evaluates B=4 vs B=8 on M5 24GB)
  4. Multi-User max_batch_size=4 with k6_core4 (speed-max MoE core routing):
     - Simultaneous Burst: N = 1, 4, 8, 15 users (checks multi-user gain of k6_core4 vs k6_core5)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import socket
import statistics
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from inkling_turbo.gateway import (  # noqa: E402
    EngineManager,
    GatewayManager,
    _BackendConnPool,
    default_server_config,
)

SHARED_SYS_PREFIX = (
    "你是企業內部高併發 AI 工程與法務助理，負責閱讀長篇規格書、系統日誌與程式碼並以繁體中文提供精準分析。"
    "請遵循以下規則：1. 一律使用台灣繁體中文與專業技術術語；2. 回答結構清晰、先給結論再列要點；"
    "3. 涉及數值與記憶體容量時必須給出精確計算依據。\n"
    + (
        "背景知識庫摘要：本系統採用 Hybrid Paged KV Pool（SWA 1024 環形快取 + 全域層 FWHT-128 k8v4 + Quest 4K 稀疏注意力），"
        "搭配 Radix Tree Prefix Cache 實現跨多代理零重算前綴共享，並在連續批次排程器中以 Chunked Prefill 防止長請求阻塞短請求。\n"
    )
    * 18
)

USER_PROMPTS = [
    "請用 3 點簡要說明為何 MoE 模型在多人併發下比單人更能吃滿 GPU 計算單元。",
    "請分析 15 位工程師共用一台統一記憶體工作站時，共享系統提示詞快取能節省多少首字延遲。",
    "請寫一個簡短的 Python 非同步限流器（Semaphore）範例，限制同時最多 4 個請求進入推論引擎。",
    "請解釋為什麼在 256K 長上下文環境中，KV Cache 壓縮（k8v4）比單純壓縮模型權重更關鍵。",
    "請比較單人極速投機解碼（Draft v4）與多人連續批次（Continuous Batching）各自的適用場景。",
    "請列出 3 個監控本機推論閘道健康度的核心指標，並說明每個指標過高時代表什麼瓶頸。",
    "請說明 Chunked Prefill 如何避免一個 32K 長文件請求卡死其他正在等首字的短對話請求。",
    "請簡述 Radix Tree Prefix Cache 在多輪對話與多代理共同系統指令下如何節省記憶體與算力。",
]


def _make_long_doc(approx_tokens: int, tag: str) -> str:
    unit = (
        "[系統稽核紀錄 #{i:04d}] 伺服器節點運算指標、統一記憶體水位、網路延遲、前綴快取命中率與分頁池利用率"
        "皆保持在安全邊界內，排程器依公平配額分配連續批次資源，並針對長文件執行分塊預填充與頁面檢索。\n"
    )
    n_units = max(16, int(approx_tokens / 64))
    mid = n_units // 2
    parts = []
    for i in range(n_units):
        if i == mid:
            parts.append(f"[重要核心代碼] 本次長文驗證碼為 {tag}，請於結尾原樣回報。\n")
        parts.append(unit.format(i=i + 1))
    return "".join(parts)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def _one_request(
    base_url: str,
    prompt: str,
    *,
    max_tokens: int = 80,
    sys_prefix: str = SHARED_SYS_PREFIX,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80

    payload = {
        "model": "inkling-2-mini",
        "messages": [
            {"role": "system", "content": sys_prefix},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    raw_req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body

    t0 = time.perf_counter()
    first_t: Optional[float] = None
    chunks = 0
    comp_tokens = 0
    prompt_tokens = 0
    err: Optional[str] = None
    reader: Optional[asyncio.StreamReader] = None
    writer: Optional[asyncio.StreamWriter] = None

    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=15.0)
        writer.write(raw_req)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            err = "empty_status_line"
        else:
            parts = status_line.decode("latin-1").strip().split(" ", 2)
            status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
            resp_headers: dict[str, str] = {}
            while True:
                hl = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                if not hl or hl in (b"\r\n", b"\n"):
                    break
                dec = hl.decode("latin-1").strip()
                if ":" in dec:
                    k, v = dec.split(":", 1)
                    resp_headers[k.strip().lower()] = v.strip()

            if status_code != 200:
                err_raw = await asyncio.wait_for(reader.read(4096), timeout=15.0)
                err = f"HTTP {status_code}: {err_raw.decode('utf-8', errors='replace')[:200]}"
            else:
                is_chunked = "chunked" in resp_headers.get("transfer-encoding", "").lower()

                async def _iter_lines():
                    buf = b""
                    if is_chunked:
                        while True:
                            sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                            if not sz_line:
                                break
                            sz_str = sz_line.strip().split(b";", 1)[0]
                            if not sz_str:
                                continue
                            sz = int(sz_str, 16)
                            if sz == 0:
                                await reader.readline()
                                break
                            chunk = await asyncio.wait_for(reader.readexactly(sz), timeout=timeout_s)
                            await reader.readexactly(2)
                            buf += chunk
                            while b"\n" in buf:
                                ln, buf = buf.split(b"\n", 1)
                                yield ln.decode("utf-8", errors="replace").strip()
                    else:
                        while True:
                            ln = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                            if not ln:
                                break
                            yield ln.decode("utf-8", errors="replace").strip()
                    if buf:
                        yield buf.decode("utf-8", errors="replace").strip()

                async for line in _iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        ev = json.loads(data)
                    except Exception:
                        continue
                    if isinstance(ev.get("error"), dict):
                        err = str(ev["error"].get("message") or ev["error"])
                        break
                    u = ev.get("usage")
                    if isinstance(u, dict):
                        if u.get("completion_tokens"):
                            comp_tokens = int(u["completion_tokens"])
                        if u.get("prompt_tokens"):
                            prompt_tokens = int(u["prompt_tokens"])
                    ch = ev.get("choices") or []
                    if ch:
                        delta = ch[0].get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content"):
                            if first_t is None:
                                first_t = time.perf_counter()
                            chunks += 1
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    finally:
        if writer is not None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    t1 = time.perf_counter()
    toks = comp_tokens if comp_tokens > 0 else chunks
    ttft_ms = ((first_t - t0) if first_t is not None else (t1 - t0)) * 1000.0
    decode_s = max(t1 - (first_t or t0), 1e-6)
    per_req_tps = (max(toks - 1, 1) / decode_s) if err is None and toks > 0 else 0.0
    return {
        "ok": err is None and toks > 0,
        "error": err,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": toks,
        "ttft_ms": ttft_ms,
        "total_ms": (t1 - t0) * 1000.0,
        "per_req_tps": per_req_tps,
    }


def _p(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


async def _run_burst(base_url: str, n_users: int, max_tokens: int = 80) -> dict[str, Any]:
    # Warm shared prefix once (realistic steady-state system prompt already in Radix Cache)
    _ = await _one_request(base_url, "暖機測試", max_tokens=8)
    t0 = time.perf_counter()
    tasks = [
        _one_request(base_url, USER_PROMPTS[i % len(USER_PROMPTS)], max_tokens=max_tokens)
        for i in range(n_users)
    ]
    res = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t0
    ok_res = [r for r in res if r["ok"]]
    tot_toks = sum(r["completion_tokens"] for r in ok_res)
    return {
        "mode": "burst",
        "users": n_users,
        "ok": len(ok_res),
        "total": n_users,
        "wall_s": round(wall_s, 2),
        "agg_tps": round(tot_toks / max(wall_s, 1e-6), 2),
        "per_user_tps_mean": round(statistics.mean(r["per_req_tps"] for r in ok_res), 2) if ok_res else 0.0,
        "per_user_tps_p50": _p([r["per_req_tps"] for r in ok_res], 50),
        "per_user_tps_p10": _p([r["per_req_tps"] for r in ok_res], 10),
        "ttft_p50_ms": _p([r["ttft_ms"] for r in ok_res], 50),
        "ttft_p95_ms": _p([r["ttft_ms"] for r in ok_res], 95),
        "total_p95_ms": _p([r["total_ms"] for r in ok_res], 95),
    }


async def _run_agent_staggered(
    base_url: str,
    n_users: int,
    *,
    turns: int = 2,
    think_pause_s: float = 2.5,
    max_tokens: int = 80,
) -> dict[str, Any]:
    """Realistic Agent workload: staggered arrival + 2.5s tool/read pause between turns (~35% duty cycle)."""
    _ = await _one_request(base_url, "暖機測試", max_tokens=8)

    async def _agent(aid: int) -> list[dict[str, Any]]:
        await asyncio.sleep((aid / max(1, n_users)) * think_pause_s)
        out = []
        for t in range(turns):
            r = await _one_request(
                base_url, USER_PROMPTS[(aid + t) % len(USER_PROMPTS)], max_tokens=max_tokens
            )
            out.append(r)
            if t + 1 < turns:
                await asyncio.sleep(think_pause_s)
        return out

    t0 = time.perf_counter()
    nested = await asyncio.gather(*[_agent(i) for i in range(n_users)])
    wall_s = time.perf_counter() - t0
    flat = [r for sub in nested for r in sub]
    ok_res = [r for r in flat if r["ok"]]
    tot_toks = sum(r["completion_tokens"] for r in ok_res)
    return {
        "mode": "agent_staggered",
        "users": n_users,
        "turns": turns,
        "pause_s": think_pause_s,
        "ok": len(ok_res),
        "total": len(flat),
        "wall_s": round(wall_s, 2),
        "agg_tps": round(tot_toks / max(wall_s, 1e-6), 2),
        "per_user_tps_mean": round(statistics.mean(r["per_req_tps"] for r in ok_res), 2) if ok_res else 0.0,
        "per_user_tps_p50": _p([r["per_req_tps"] for r in ok_res], 50),
        "ttft_p50_ms": _p([r["ttft_ms"] for r in ok_res], 50),
        "ttft_p95_ms": _p([r["ttft_ms"] for r in ok_res], 95),
    }


async def _run_long_context_calibration(base_url: str, eng: EngineManager) -> list[dict[str, Any]]:
    """Measure real uncached Prefill tok/s & paged KV footprint at 4K, 8K, 16K context."""
    rows = []
    for target_toks in (4096, 8192, 16384):
        tag = f"CAL-{target_toks}-{int(time.time()) % 10000}"
        doc = _make_long_doc(target_toks, tag)
        prompt = f"請閱讀以下文件並只回報其中的驗證碼：\n\n{doc}"
        # Unique system prompt per calibration point so Radix prefix cache does not mask prefill cost
        r = await _one_request(
            base_url,
            prompt,
            max_tokens=24,
            sys_prefix=f"你是精密稽核工具（執行代號 {tag}），請精確提取驗證碼。",
            timeout_s=240.0,
        )
        h = eng.status().get("health") or {}
        kv = (h.get("scheduler") or {}).get("kv_pool") or {}
        ptoks = r["prompt_tokens"] or target_toks
        prefill_tps = round(ptoks / max(r["ttft_ms"] / 1000.0, 1e-6), 1) if r["ok"] else 0.0
        row = {
            "target_tokens": target_toks,
            "prompt_tokens": ptoks,
            "ok": r["ok"],
            "error": r["error"],
            "ttft_ms": round(r["ttft_ms"], 1),
            "prefill_tps": prefill_tps,
            "decode_tps": round(r["per_req_tps"], 2),
            "peak_metal_gib": h.get("peak_metal_gib"),
            "active_metal_gib": h.get("active_metal_gib"),
            "kv_pool": kv,
        }
        rows.append(row)
        print(
            f"  [LongCtx {ptoks:5d} tok] ok={row['ok']} | prefill={prefill_tps:6.1f} tok/s | "
            f"TTFT={row['ttft_ms']:7.1f}ms | decode={row['decode_tps']:5.2f} tok/s | Peak={row['peak_metal_gib']}G",
            flush=True,
        )
    return rows


def _boot_and_run(cfg_overrides: dict[str, Any], fn, logs_dir: Optional[Path] = None) -> tuple[Any, dict[str, Any]]:
    eport, gport = _free_port(), _free_port()
    cfg = {
        **default_server_config(),
        "engine_port": eport,
        "gateway_port": gport,
        "bind_host": "127.0.0.1",
        "api_key": "",
        "model": "models/inkling2-mini-mlx-3a-mix18",
        "draft_model": "models/inkling2-dflash2-zhtw",
        "draft_shortlist_size": 65536,
        "max_context": 32768,
        "dense_bits": 4,
        "head_bits": 4,
        "moe_top_k": 6,
        "moe_core_k": 5,
        "prefix_cache": True,
        "prefix_cache_max_gib": 1.2,
        "auto_wake": True,
        "idle_unload_min": 0,
        **cfg_overrides,
    }
    own_tmp = logs_dir is None
    tmp_dir = Path(logs_dir) if logs_dir is not None else Path(tempfile.mkdtemp(prefix="inkling-sweep-"))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pool = _BackendConnPool()
    eng = EngineManager(
        root_dir=REPO_ROOT,
        logs_dir=tmp_dir,
        pool=pool,
        get_config=lambda: dict(cfg),
        save_config=lambda p: (cfg.update(p), dict(cfg))[1],
    )
    gw = GatewayManager(
        engine=eng,
        pool=pool,
        get_config=lambda: dict(cfg),
        save_config=lambda p: (cfg.update(p), dict(cfg))[1],
    )
    try:
        assert gw.start().get("ok")
        assert eng.start().get("ok")
        t0 = time.time()
        while time.time() - t0 < 120:
            st = eng.status()
            if st["state"] == "running" and st.get("health", {}).get("loaded"):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("Engine failed to boot")
        res = fn(f"http://127.0.0.1:{gport}", eng)
        health = eng.status().get("health") or {}
        return res, {
            "weights_gib": health.get("weights_gib"),
            "peak_metal_gib": health.get("peak_metal_gib"),
            "active_metal_gib": health.get("active_metal_gib"),
            "kv_pool": (health.get("scheduler") or {}).get("kv_pool"),
        }
    finally:
        gw.stop()
        eng.stop()
        if own_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-user concurrency sweep on Apple Silicon.")
    parser.add_argument("--logs-dir", type=Path, default=None, help="Optional directory for temporary engine logs.")
    args = parser.parse_args()
    results: dict[str, Any] = {"model": "models/inkling2-mini-mlx-3a-mix18 (8.94 GiB)"}

    # 1. Solo Turbo baseline (N=1 with Draft v4 + 64K)
    print("\n=== [1/4] SOLO TURBO BASELINE (N=1, Draft v4 + 64K, k6_core5) ===", flush=True)
    solo_res, solo_h = _boot_and_run(
        {"serving_mode": "solo_turbo", "draft_mode": "dflash2"},
        lambda url, eng: asyncio.run(_run_burst(url, 1, max_tokens=96)),
        logs_dir=args.logs_dir,
    )
    results["solo_turbo_n1"] = {**solo_res, "peak_metal_gib": solo_h["peak_metal_gib"]}
    print(
        f"  solo_turbo N=1: {solo_res['per_user_tps_mean']} tok/s | "
        f"TTFT={solo_res['ttft_p50_ms']}ms | Peak={solo_h['peak_metal_gib']} GiB",
        flush=True,
    )

    # 2. Multi-User Batch=4 sweep + staggered agents + Long-context prefill/KV calibration
    print("\n=== [2/4] MULTI-USER SWEEP (max_batch_size=4, k6_core5, M5 24GB default) ===", flush=True)

    def _sweep_b4(url: str, eng: EngineManager):
        burst_rows = []
        for n in (1, 2, 4, 6, 8, 12, 15):
            r = asyncio.run(_run_burst(url, n, max_tokens=80))
            h = eng.status().get("health") or {}
            r["peak_metal_gib"] = h.get("peak_metal_gib")
            burst_rows.append(r)
            print(
                f"  [B4 burst N={n:2d}] ok={r['ok']}/{r['total']} | agg={r['agg_tps']:6.2f} tok/s | "
                f"per_user={r['per_user_tps_p50']:5.2f} tok/s (p10={r['per_user_tps_p10']:5.2f}) | "
                f"TTFT p50={r['ttft_p50_ms']:7.1f}ms p95={r['ttft_p95_ms']:7.1f}ms | Peak={r['peak_metal_gib']}G",
                flush=True,
            )
        agent_rows = []
        for n in (4, 8, 12, 15, 20):
            r = asyncio.run(_run_agent_staggered(url, n, turns=2, think_pause_s=2.5, max_tokens=80))
            h = eng.status().get("health") or {}
            r["peak_metal_gib"] = h.get("peak_metal_gib")
            agent_rows.append(r)
            print(
                f"  [B4 agent N={n:2d}] ok={r['ok']}/{r['total']} | agg={r['agg_tps']:6.2f} tok/s | "
                f"per_user={r['per_user_tps_p50']:5.2f} tok/s | "
                f"TTFT p50={r['ttft_p50_ms']:7.1f}ms p95={r['ttft_p95_ms']:7.1f}ms | Peak={r['peak_metal_gib']}G",
                flush=True,
            )
        long_rows = asyncio.run(_run_long_context_calibration(url, eng))
        return {"burst": burst_rows, "agent_staggered": agent_rows, "long_context": long_rows}

    b4_res, b4_h = _boot_and_run(
        {"serving_mode": "multi_user", "draft_mode": "off", "max_batch_size": 4, "kv_pool_gib": 2.5},
        _sweep_b4,
    )
    results["multi_user_b4_core5"] = {**b4_res, "health": b4_h}

    # 3. Multi-User Batch=8 sweep (test scaling up to 8 active slots simultaneously on M5 24GB)
    print("\n=== [3/4] MULTI-USER SWEEP (max_batch_size=8, k6_core5) ===", flush=True)

    def _sweep_b8(url: str, eng: EngineManager):
        burst_rows = []
        for n in (2, 4, 6, 8, 12, 15):
            r = asyncio.run(_run_burst(url, n, max_tokens=80))
            h = eng.status().get("health") or {}
            r["peak_metal_gib"] = h.get("peak_metal_gib")
            burst_rows.append(r)
            print(
                f"  [B8 burst N={n:2d}] ok={r['ok']}/{r['total']} | agg={r['agg_tps']:6.2f} tok/s | "
                f"per_user={r['per_user_tps_p50']:5.2f} tok/s (p10={r['per_user_tps_p10']:5.2f}) | "
                f"TTFT p50={r['ttft_p50_ms']:7.1f}ms p95={r['ttft_p95_ms']:7.1f}ms | Peak={r['peak_metal_gib']}G",
                flush=True,
            )
        return {"burst": burst_rows}

    b8_res, b8_h = _boot_and_run(
        {"serving_mode": "multi_user", "draft_mode": "off", "max_batch_size": 8, "kv_pool_gib": 3.0},
        _sweep_b8,
    )
    results["multi_user_b8_core5"] = {**b8_res, "health": b8_h}

    # 4. Multi-User Batch=4 with k6_core4 (speed-max MoE core routing)
    print("\n=== [4/4] MULTI-USER SWEEP (max_batch_size=4, k6_core4) ===", flush=True)

    def _sweep_b4_c4(url: str, eng: EngineManager):
        burst_rows = []
        for n in (1, 4, 8, 15):
            r = asyncio.run(_run_burst(url, n, max_tokens=80))
            h = eng.status().get("health") or {}
            r["peak_metal_gib"] = h.get("peak_metal_gib")
            burst_rows.append(r)
            print(
                f"  [B4+c4 burst N={n:2d}] ok={r['ok']}/{r['total']} | agg={r['agg_tps']:6.2f} tok/s | "
                f"per_user={r['per_user_tps_p50']:5.2f} tok/s | "
                f"TTFT p50={r['ttft_p50_ms']:7.1f}ms p95={r['ttft_p95_ms']:7.1f}ms | Peak={r['peak_metal_gib']}G",
                flush=True,
            )
        return {"burst": burst_rows}

    b4c4_res, b4c4_h = _boot_and_run(
        {
            "serving_mode": "multi_user",
            "draft_mode": "off",
            "max_batch_size": 4,
            "kv_pool_gib": 2.5,
            "moe_core_k": 4,
        },
        _sweep_b4_c4,
    )
    results["multi_user_b4_core4"] = {**b4c4_res, "health": b4c4_h}

    out_path = REPO_ROOT / "benchmarks/results/route3a_concurrency_sweep.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full concurrency sweep -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
