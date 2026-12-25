#!/usr/bin/env python3
"""Cross-platform (macOS / Windows / Linux) Multi-Agent Concurrent Load & Integrity Harness.

Zero third-party dependencies (pure Python 3.10+ stdlib asyncio) so it runs identically
both locally on Mac and remotely from a Windows load-generator PC over LAN / Tailscale.

Scenarios:
  1. thundering_herd : N agents simultaneously arrive at t=0 sharing a long system+tools prefix.
  2. multi_turn      : N agents execute multi-turn tool-calling loops (mixed OpenAI + Anthropic)
                       with unique per-agent verification markers to detect any KV cross-talk.
  3. mixed_hol       : Anti-Head-of-Line test — 1 heavy long-context agent + (N-1) interactive
                       short-prompt agents firing concurrently.
  4. chaos           : Mid-queue / mid-stream client aborts + burst fairness check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


def _make_shared_system_prompt(approx_tokens: int) -> str:
    """Generate a deterministic realistic Taiwan-TC Agent system + tool-policy prompt."""
    header = (
        "你是企業內部高併發 AI 工程助理，一律使用台灣繁體中文簡潔精準回答。\n"
        "核心安全規範與工具呼叫準則：\n"
        "1. 每次回覆必須完整保留使用者指定的專案標籤（Agent ID / Tag），不得混用其他使用者的標籤。\n"
        "2. 進行數值計算時請務必驗證正確性並直接輸出最終答案。\n"
        "3. 以下為系統共享知識與 API 規範摘要：\n"
    )
    unit = (
        "- 規範條款 #{idx:03d}：在 Apple Silicon 統一記憶體架構下，系統採用 64-token 分頁式 FWHT-128 "
        "k8v4 全域 KV 快取與 1024-token 環形滑動視窗，所有多輪 Agent 工具呼叫必須維持嚴格的租戶隔離、"
        "JSON Schema 合法性以及可重現的稽核追蹤紀錄。\n"
    )
    # Roughly ~68 tokens per unit in bilingual zh-TW + English
    n_units = max(4, int((max(approx_tokens, 256) - 80) / 68))
    return header + "".join(unit.format(idx=i + 1) for i in range(n_units))


def _make_long_document(approx_tokens: int, needle_code: str) -> str:
    """Build a deterministic long document with a unique needle near the middle."""
    unit = (
        "[紀錄段落 {idx:04d}] 系統監控報告指出節點效能、記憶體水位、網路延遲與快取命中率皆維持正常區間，"
        "排程器持續依公平配額分配推論批次資源，並針對長上下文執行分塊預填充與頁面摘要檢索。\n"
    )
    n_units = max(20, int(max(approx_tokens, 1024) / 62))
    mid = n_units // 2
    parts: list[str] = []
    for i in range(n_units):
        if i == mid:
            parts.append(
                f"[關鍵稽核標記] 本文件唯一授權驗證碼為 {needle_code}，重試上限為 42 次。\n"
            )
        parts.append(unit.format(idx=i + 1))
    return "".join(parts)


@dataclass
class RequestMetric:
    scenario: str
    agent_id: str
    turn: int
    protocol: str
    status: int
    ok: bool
    integrity_ok: bool
    aborted_intentionally: bool = False
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    decode_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    decode_tps: float = 0.0
    content_preview: str = ""
    error: str = ""


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return round(s[idx], 2)


async def _async_http_stream(
    *,
    base_url: str,
    path: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    protocol: str,
    abort_after_chunks: int = 0,
    abort_after_ms: float = 0.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Raw asyncio HTTP/1.1 streaming client supporting chunked SSE and abrupt cancellation."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    use_ssl = parsed.scheme == "https"

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {
        "Host": f"{host}:{port}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Content-Length": str(len(body)),
        "Connection": "close",
        **headers,
    }
    raw_req = (
        f"POST {path} HTTP/1.1\r\n"
        + "".join(f"{k}: {v}\r\n" for k, v in req_headers.items())
        + "\r\n"
    ).encode("utf-8") + body

    t0 = time.perf_counter()
    reader: Optional[asyncio.StreamReader] = None
    writer: Optional[asyncio.StreamWriter] = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=use_ssl), timeout=min(15.0, timeout_s)
        )
        writer.write(raw_req)
        await writer.drain()

        if abort_after_ms > 0.0:
            # Intentionally abort mid-queue / early prefill
            await asyncio.sleep(abort_after_ms / 1000.0)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return {
                "status": 0,
                "aborted": True,
                "ttft_ms": 0.0,
                "total_ms": (time.perf_counter() - t0) * 1000.0,
                "text": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "error": "",
            }

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            return {"status": 0, "error": "empty_status_line", "total_ms": (time.perf_counter() - t0) * 1000.0}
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

        is_chunked = "chunked" in resp_headers.get("transfer-encoding", "").lower()

        if status_code != 200:
            err_raw = await asyncio.wait_for(reader.read(8192), timeout=15.0)
            return {
                "status": status_code,
                "error": err_raw.decode("utf-8", errors="replace")[:400],
                "total_ms": (time.perf_counter() - t0) * 1000.0,
            }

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
                    await reader.readexactly(2)  # trailing \r\n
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

        t_first: Optional[float] = None
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        chunk_count = 0
        stream_err = ""

        async for line in _iter_lines():
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            try:
                obj = json.loads(data_s)
            except Exception:
                continue
            if "error" in obj and isinstance(obj["error"], dict):
                stream_err = str(obj["error"].get("message") or obj["error"])
                break

            if protocol == "openai":
                if isinstance(obj.get("usage"), dict):
                    prompt_tokens = int(obj["usage"].get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(obj["usage"].get("completion_tokens") or completion_tokens)
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    ct = delta.get("content")
                    if rc:
                        if t_first is None:
                            t_first = time.perf_counter()
                        reasoning_parts.append(str(rc))
                        chunk_count += 1
                    if ct:
                        if t_first is None:
                            t_first = time.perf_counter()
                        text_parts.append(str(ct))
                        chunk_count += 1
            else:
                # Anthropic SSE
                et = obj.get("type")
                if et == "content_block_delta":
                    delta = obj.get("delta") or {}
                    dt = delta.get("text") or delta.get("thinking")
                    if dt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        if delta.get("type") == "thinking_delta":
                            reasoning_parts.append(str(dt))
                        else:
                            text_parts.append(str(dt))
                        chunk_count += 1
                elif et == "message_delta":
                    usage = obj.get("usage") or {}
                    completion_tokens = int(usage.get("output_tokens") or completion_tokens)
                    prompt_tokens = int(usage.get("input_tokens") or prompt_tokens)
                elif et == "message_start":
                    msg_u = (obj.get("message") or {}).get("usage") or {}
                    prompt_tokens = int(msg_u.get("input_tokens") or prompt_tokens)

            if abort_after_chunks > 0 and chunk_count >= abort_after_chunks:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
                t_end = time.perf_counter()
                return {
                    "status": 200,
                    "aborted": True,
                    "ttft_ms": ((t_first or t_end) - t0) * 1000.0,
                    "total_ms": (t_end - t0) * 1000.0,
                    "decode_ms": max(1.0, (t_end - (t_first or t_end)) * 1000.0),
                    "text": "".join(text_parts),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": max(completion_tokens, chunk_count),
                    "error": "",
                }

        t_end = time.perf_counter()
        if completion_tokens <= 0:
            completion_tokens = max(chunk_count, len("".join(text_parts)) // 2)
        ttft_ms = ((t_first or t_end) - t0) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        decode_ms = max(1.0, (t_end - (t_first or t0)) * 1000.0)
        return {
            "status": status_code if not stream_err else 500,
            "aborted": False,
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "decode_ms": decode_ms,
            "text": "".join(text_parts),
            "reasoning": "".join(reasoning_parts),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "error": stream_err,
        }
    except Exception as exc:
        return {
            "status": 0,
            "aborted": False,
            "error": f"{type(exc).__name__}: {exc}",
            "total_ms": (time.perf_counter() - t0) * 1000.0,
        }
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass


async def _fetch_text(url: str, timeout_s: float = 3.0) -> str:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=(parsed.scheme == "https")),
            timeout=timeout_s,
        )
        req = f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
        writer.write(req)
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(65536), timeout=timeout_s)
        writer.close()
        sep = raw.find(b"\r\n\r\n")
        return raw[sep + 4 :].decode("utf-8", errors="replace") if sep >= 0 else ""
    except Exception:
        return ""


def _parse_prom_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


class MetricsPoller:
    def __init__(self, metrics_url: str) -> None:
        self.metrics_url = metrics_url
        self._stop = asyncio.Event()
        self.samples: list[dict[str, float]] = []
        self._task: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        if self.metrics_url:
            self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while not self._stop.is_set():
            txt = await _fetch_text(self.metrics_url)
            if txt:
                self.samples.append(_parse_prom_metrics(txt))
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass

    async def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._task is not None:
            try:
                await self._task
            except Exception:
                pass
        if not self.samples:
            return {}
        peak_metal_gib = max(s.get("inkling_metal_peak_bytes", 0.0) for s in self.samples) / (1024**3)
        max_active_metal_gib = max(s.get("inkling_metal_active_bytes", 0.0) for s in self.samples) / (1024**3)
        max_active_reqs = int(max(s.get("inkling_gateway_active_requests", 0.0) for s in self.samples))
        max_batch = int(max(s.get("inkling_engine_active_batch", 0.0) for s in self.samples))
        max_queue = int(max(s.get("inkling_engine_queue_depth", 0.0) for s in self.samples))
        first = self.samples[0]
        last = self.samples[-1]
        return {
            "samples": len(self.samples),
            "peak_metal_gib": round(peak_metal_gib, 3),
            "max_active_metal_gib": round(max_active_metal_gib, 3),
            "max_gateway_active_requests": max_active_reqs,
            "max_engine_active_batch": max_batch,
            "max_engine_queue_depth": max_queue,
            "prefix_hits_delta": int(
                last.get("inkling_prefix_cache_hits_total", 0.0)
                - first.get("inkling_prefix_cache_hits_total", 0.0)
            ),
            "prefix_saved_tokens_delta": int(
                last.get("inkling_prefix_cache_saved_tokens_total", 0.0)
                - first.get("inkling_prefix_cache_saved_tokens_total", 0.0)
            ),
        }


def _build_request(
    *,
    protocol: str,
    model: str,
    system_prompt: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    api_key: str,
) -> tuple[str, dict[str, Any], dict[str, str]]:
    if protocol == "anthropic":
        hdrs = {"anthropic-version": "2023-06-01"}
        if api_key:
            hdrs["x-api-key"] = api_key
        body: dict[str, Any] = {
            "model": model,
            "system": system_prompt,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "thinking": {"type": "disabled"},
            "stream": True,
        }
        return "/v1/messages", body, hdrs

    hdrs = {}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    full_msgs = [{"role": "system", "content": system_prompt}] + messages
    body = {
        "model": model,
        "messages": full_msgs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return "/v1/chat/completions", body, hdrs


def _summarize_metrics(name: str, wall_s: float, items: list[RequestMetric]) -> dict[str, Any]:
    completed = [r for r in items if not r.aborted_intentionally]
    ok_items = [r for r in completed if r.ok]
    integrity_ok = sum(1 for r in ok_items if r.integrity_ok)
    ttfts = [r.ttft_ms for r in ok_items]
    totals = [r.total_ms for r in ok_items]
    per_req_tps = [r.decode_tps for r in ok_items if r.decode_tps > 0]
    total_comp_toks = sum(r.completion_tokens for r in ok_items)
    total_prompt_toks = sum(r.prompt_tokens for r in ok_items)
    return {
        "scenario": name,
        "wall_s": round(wall_s, 3),
        "requests_total": len(items),
        "requests_expected_ok": len(completed),
        "requests_succeeded": len(ok_items),
        "integrity_passed": integrity_ok,
        "integrity_rate": round(integrity_ok / max(1, len(ok_items)), 4),
        "total_prompt_tokens": total_prompt_toks,
        "total_completion_tokens": total_comp_toks,
        "aggregate_decode_tps": round(total_comp_toks / max(wall_s, 1e-6), 2),
        "per_req_decode_tps_mean": round(statistics.mean(per_req_tps), 2) if per_req_tps else 0.0,
        "per_req_decode_tps_p50": _pct(per_req_tps, 50),
        "ttft_ms_p50": _pct(ttfts, 50),
        "ttft_ms_p95": _pct(ttfts, 95),
        "ttft_ms_max": round(max(ttfts), 2) if ttfts else 0.0,
        "total_ms_p50": _pct(totals, 50),
        "total_ms_p95": _pct(totals, 95),
        "errors": [f"{r.agent_id}#t{r.turn}:{r.status}:{r.error}" for r in completed if not r.ok][:10],
    }


async def run_thundering_herd(
    *,
    base_url: str,
    model: str,
    api_keys: list[str],
    n_agents: int,
    shared_prefix_tokens: int,
    max_tokens: int,
    protocol_mode: str,
) -> tuple[dict[str, Any], list[RequestMetric]]:
    sys_prompt = _make_shared_system_prompt(shared_prefix_tokens)

    async def _one(idx: int) -> RequestMetric:
        aid = f"AG-{idx+1:02d}"
        code = f"CHK{1000 + idx * 7}"
        proto = "anthropic" if (protocol_mode == "anthropic" or (protocol_mode == "mixed" and idx % 2 == 1)) else "openai"
        key = api_keys[idx % len(api_keys)] if api_keys else ""
        a, b = 13 + idx, 7 + idx
        user_msg = (
            f"你的代理代號是 {aid}，專案標籤是 {code}。"
            f"請先輸出 `{aid}:{code}`，接著計算 {a} * {b} 的結果，再用 2 句繁體中文說明高併發排程的好處。"
        )
        path, payload, hdrs = _build_request(
            protocol=proto,
            model=model,
            system_prompt=sys_prompt,
            messages=[{"role": "user", "content": user_msg}],
            max_tokens=max_tokens,
            temperature=0.0,
            api_key=key,
        )
        res = await _async_http_stream(base_url=base_url, path=path, payload=payload, headers=hdrs, protocol=proto)
        txt = res.get("text") or ""
        ok = res.get("status") == 200 and not res.get("error")
        other_ids = [f"AG-{j+1:02d}" for j in range(n_agents) if j != idx]
        integrity = ok and (code in txt) and (str(a * b) in txt) and not any(oid in txt for oid in other_ids)
        comp = int(res.get("completion_tokens") or 0)
        dec_ms = float(res.get("decode_ms") or 1.0)
        return RequestMetric(
            scenario="thundering_herd",
            agent_id=aid,
            turn=1,
            protocol=proto,
            status=int(res.get("status") or 0),
            ok=ok,
            integrity_ok=integrity,
            ttft_ms=round(float(res.get("ttft_ms") or 0.0), 2),
            total_ms=round(float(res.get("total_ms") or 0.0), 2),
            decode_ms=round(dec_ms, 2),
            prompt_tokens=int(res.get("prompt_tokens") or 0),
            completion_tokens=comp,
            decode_tps=round(comp / max(dec_ms / 1000.0, 1e-6), 2) if ok else 0.0,
            content_preview=txt[:120].replace("\n", " "),
            error=str(res.get("error") or ""),
        )

    t0 = time.perf_counter()
    results = list(await asyncio.gather(*(_one(i) for i in range(n_agents))))
    wall = time.perf_counter() - t0
    return _summarize_metrics("thundering_herd", wall, results), results


async def run_multi_turn_agents(
    *,
    base_url: str,
    model: str,
    api_keys: list[str],
    n_agents: int,
    turns: int,
    shared_prefix_tokens: int,
    max_tokens: int,
    protocol_mode: str,
) -> tuple[dict[str, Any], list[RequestMetric]]:
    sys_prompt = _make_shared_system_prompt(shared_prefix_tokens)

    async def _agent_loop(idx: int) -> list[RequestMetric]:
        aid = f"MT-{idx+1:02d}"
        secret_num = 300 + idx * 19
        proto = "anthropic" if (protocol_mode == "anthropic" or (protocol_mode == "mixed" and idx % 2 == 1)) else "openai"
        key = api_keys[idx % len(api_keys)] if api_keys else ""
        # Stagger slightly to mimic real multi-user agent turns
        await asyncio.sleep(0.08 * idx)
        history: list[dict[str, Any]] = []
        metrics: list[RequestMetric] = []
        other_ids = [f"MT-{j+1:02d}" for j in range(n_agents) if j != idx]

        for turn in range(1, turns + 1):
            if turn == 1:
                prompt = (
                    f"[代理 {aid} / 專案編號 P-{secret_num}] "
                    f"請列出 3 個檢查 Python 非同步伺服器效能瓶頸的步驟，並在第一行寫上 `{aid}`。"
                )
            elif turn == 2:
                fake_tool_out = (
                    f"[模擬工具回傳 — {aid}] 掃描結果：active_slots=8, queue_p95=45ms, "
                    f"budget={secret_num}, error_rate=0.00%.\n"
                    + ("log line: worker healthy, kv page refcount ok.\n" * 18)
                )
                prompt = (
                    f"工具剛回傳以下觀測結果：\n{fake_tool_out}\n"
                    f"請保留代號 `{aid}` 與數值 `{secret_num}`，用 2 句繁體中文評估系統狀態。"
                )
            else:
                prompt = (
                    f"最後一步：請只輸出一段單行摘要，必須包含代號 `{aid}` 與 `budget={secret_num}`，"
                    f"並確認前兩輪結論一致。"
                )
            history.append({"role": "user", "content": prompt})
            path, payload, hdrs = _build_request(
                protocol=proto,
                model=model,
                system_prompt=sys_prompt,
                messages=history,
                max_tokens=max_tokens,
                temperature=0.0,
                api_key=key,
            )
            res = await _async_http_stream(base_url=base_url, path=path, payload=payload, headers=hdrs, protocol=proto)
            txt = res.get("text") or ""
            ok = res.get("status") == 200 and not res.get("error")
            expected_marker = aid if turn == 1 else str(secret_num)
            integrity = ok and (expected_marker in txt) and not any(oid in txt for oid in other_ids)
            comp = int(res.get("completion_tokens") or 0)
            dec_ms = float(res.get("decode_ms") or 1.0)
            metrics.append(
                RequestMetric(
                    scenario="multi_turn",
                    agent_id=aid,
                    turn=turn,
                    protocol=proto,
                    status=int(res.get("status") or 0),
                    ok=ok,
                    integrity_ok=integrity,
                    ttft_ms=round(float(res.get("ttft_ms") or 0.0), 2),
                    total_ms=round(float(res.get("total_ms") or 0.0), 2),
                    decode_ms=round(dec_ms, 2),
                    prompt_tokens=int(res.get("prompt_tokens") or 0),
                    completion_tokens=comp,
                    decode_tps=round(comp / max(dec_ms / 1000.0, 1e-6), 2) if ok else 0.0,
                    content_preview=txt[:120].replace("\n", " "),
                    error=str(res.get("error") or ""),
                )
            )
            if not ok:
                break
            history.append({"role": "assistant", "content": txt})
            if turn < turns:
                # Simulate external tool execution time while GPU serves other agents
                await asyncio.sleep(0.25)
        return metrics

    t0 = time.perf_counter()
    nested = await asyncio.gather(*(_agent_loop(i) for i in range(n_agents)))
    wall = time.perf_counter() - t0
    flat = [m for sub in nested for m in sub]
    return _summarize_metrics("multi_turn", wall, flat), flat


async def run_mixed_hol(
    *,
    base_url: str,
    model: str,
    api_keys: list[str],
    n_short_agents: int,
    long_context_tokens: int,
    max_tokens: int,
) -> tuple[dict[str, Any], list[RequestMetric]]:
    """1 heavy long-context request + N interactive short requests firing while heavy runs."""
    needle = "NEEDLE-HOL-8842"
    long_doc = _make_long_document(long_context_tokens, needle)

    async def _heavy() -> RequestMetric:
        key = api_keys[0] if api_keys else ""
        path, payload, hdrs = _build_request(
            protocol="openai",
            model=model,
            system_prompt="你是長文稽核專家，請用繁體中文精確回答。",
            messages=[
                {
                    "role": "user",
                    "content": f"{long_doc}\n\n請問本文件唯一授權驗證碼與重試上限分別是多少？請簡短回答。",
                }
            ],
            max_tokens=max_tokens,
            temperature=0.0,
            api_key=key,
        )
        res = await _async_http_stream(base_url=base_url, path=path, payload=payload, headers=hdrs, protocol="openai")
        txt = res.get("text") or ""
        ok = res.get("status") == 200 and not res.get("error")
        comp = int(res.get("completion_tokens") or 0)
        dec_ms = float(res.get("decode_ms") or 1.0)
        return RequestMetric(
            scenario="mixed_hol_heavy",
            agent_id="HEAVY-01",
            turn=1,
            protocol="openai",
            status=int(res.get("status") or 0),
            ok=ok,
            integrity_ok=ok and (needle in txt),
            ttft_ms=round(float(res.get("ttft_ms") or 0.0), 2),
            total_ms=round(float(res.get("total_ms") or 0.0), 2),
            decode_ms=round(dec_ms, 2),
            prompt_tokens=int(res.get("prompt_tokens") or 0),
            completion_tokens=comp,
            decode_tps=round(comp / max(dec_ms / 1000.0, 1e-6), 2) if ok else 0.0,
            content_preview=txt[:120].replace("\n", " "),
            error=str(res.get("error") or ""),
        )

    async def _short(idx: int) -> RequestMetric:
        # Fire shortly after heavy starts prefill
        await asyncio.sleep(0.25 + 0.35 * idx)
        aid = f"SHORT-{idx+1:02d}"
        key = api_keys[(idx + 1) % len(api_keys)] if api_keys else ""
        val = 100 + idx * 11
        path, payload, hdrs = _build_request(
            protocol="openai",
            model=model,
            system_prompt="請用簡短台灣繁體中文直接回答。",
            messages=[{"role": "user", "content": f"代號 {aid}：請問 {val} + 5 等於多少？請只寫代號與數字。"}],
            max_tokens=48,
            temperature=0.0,
            api_key=key,
        )
        res = await _async_http_stream(base_url=base_url, path=path, payload=payload, headers=hdrs, protocol="openai")
        txt = res.get("text") or ""
        ok = res.get("status") == 200 and not res.get("error")
        comp = int(res.get("completion_tokens") or 0)
        dec_ms = float(res.get("decode_ms") or 1.0)
        return RequestMetric(
            scenario="mixed_hol_short",
            agent_id=aid,
            turn=1,
            protocol="openai",
            status=int(res.get("status") or 0),
            ok=ok,
            integrity_ok=ok and (str(val + 5) in txt),
            ttft_ms=round(float(res.get("ttft_ms") or 0.0), 2),
            total_ms=round(float(res.get("total_ms") or 0.0), 2),
            decode_ms=round(dec_ms, 2),
            prompt_tokens=int(res.get("prompt_tokens") or 0),
            completion_tokens=comp,
            decode_tps=round(comp / max(dec_ms / 1000.0, 1e-6), 2) if ok else 0.0,
            content_preview=txt[:120].replace("\n", " "),
            error=str(res.get("error") or ""),
        )

    t0 = time.perf_counter()
    results = list(await asyncio.gather(_heavy(), *(_short(i) for i in range(n_short_agents))))
    wall = time.perf_counter() - t0
    summary = _summarize_metrics("mixed_hol", wall, results)
    short_ttfts = [r.ttft_ms for r in results if r.scenario == "mixed_hol_short" and r.ok]
    summary["short_agent_ttft_ms_p50"] = _pct(short_ttfts, 50)
    summary["short_agent_ttft_ms_p95"] = _pct(short_ttfts, 95)
    summary["short_agent_ttft_ms_max"] = round(max(short_ttfts), 2) if short_ttfts else 0.0
    return summary, results


async def run_chaos_disconnect(
    *,
    base_url: str,
    model: str,
    api_keys: list[str],
    n_normal: int,
    max_tokens: int,
) -> tuple[dict[str, Any], list[RequestMetric]]:
    """Mix abrupt client disconnects (mid-queue and mid-stream) with healthy requests."""

    async def _abort_early(idx: int) -> RequestMetric:
        aid = f"ABORT-Q-{idx+1}"
        key = api_keys[idx % len(api_keys)] if api_keys else ""
        path, payload, hdrs = _build_request(
            protocol="openai",
            model=model,
            system_prompt="請詳述 20 個歷史事件。",
            messages=[{"role": "user", "content": _make_long_document(2048, f"ABT-{idx}") + "\n請詳細摘要。"}],
            max_tokens=256,
            temperature=0.0,
            api_key=key,
        )
        res = await _async_http_stream(
            base_url=base_url, path=path, payload=payload, headers=hdrs, protocol="openai", abort_after_ms=120.0
        )
        return RequestMetric(
            scenario="chaos",
            agent_id=aid,
            turn=1,
            protocol="openai",
            status=int(res.get("status") or 0),
            ok=True,
            integrity_ok=True,
            aborted_intentionally=True,
            total_ms=round(float(res.get("total_ms") or 0.0), 2),
        )

    async def _abort_midstream(idx: int) -> RequestMetric:
        aid = f"ABORT-S-{idx+1}"
        key = api_keys[idx % len(api_keys)] if api_keys else ""
        path, payload, hdrs = _build_request(
            protocol="openai",
            model=model,
            system_prompt="請用繁體中文詳細解釋作業系統分頁記憶體。",
            messages=[{"role": "user", "content": "請寫一篇 500 字的完整說明。"}],
            max_tokens=256,
            temperature=0.0,
            api_key=key,
        )
        res = await _async_http_stream(
            base_url=base_url, path=path, payload=payload, headers=hdrs, protocol="openai", abort_after_chunks=6
        )
        return RequestMetric(
            scenario="chaos",
            agent_id=aid,
            turn=1,
            protocol="openai",
            status=int(res.get("status") or 0),
            ok=True,
            integrity_ok=True,
            aborted_intentionally=True,
            ttft_ms=round(float(res.get("ttft_ms") or 0.0), 2),
            total_ms=round(float(res.get("total_ms") or 0.0), 2),
        )

    async def _normal(idx: int) -> RequestMetric:
        await asyncio.sleep(0.15 + 0.1 * idx)
        aid = f"NORM-{idx+1:02d}"
        key = api_keys[(idx + 1) % len(api_keys)] if api_keys else ""
        num = 50 + idx * 3
        path, payload, hdrs = _build_request(
            protocol="openai",
            model=model,
            system_prompt="請用簡短繁體中文直接回答。",
            messages=[{"role": "user", "content": f"代號 {aid}：計算 {num} * 2 = ? 請輸出代號與答案。"}],
            max_tokens=max_tokens,
            temperature=0.0,
            api_key=key,
        )
        res = await _async_http_stream(base_url=base_url, path=path, payload=payload, headers=hdrs, protocol="openai")
        txt = res.get("text") or ""
        ok = res.get("status") == 200 and not res.get("error")
        comp = int(res.get("completion_tokens") or 0)
        dec_ms = float(res.get("decode_ms") or 1.0)
        return RequestMetric(
            scenario="chaos",
            agent_id=aid,
            turn=1,
            protocol="openai",
            status=int(res.get("status") or 0),
            ok=ok,
            integrity_ok=ok and (str(num * 2) in txt),
            ttft_ms=round(float(res.get("ttft_ms") or 0.0), 2),
            total_ms=round(float(res.get("total_ms") or 0.0), 2),
            decode_ms=round(dec_ms, 2),
            prompt_tokens=int(res.get("prompt_tokens") or 0),
            completion_tokens=comp,
            decode_tps=round(comp / max(dec_ms / 1000.0, 1e-6), 2) if ok else 0.0,
            content_preview=txt[:120].replace("\n", " "),
            error=str(res.get("error") or ""),
        )

    t0 = time.perf_counter()
    results = list(
        await asyncio.gather(
            _abort_early(0),
            _abort_midstream(0),
            *(_normal(i) for i in range(n_normal)),
        )
    )
    wall = time.perf_counter() - t0
    return _summarize_metrics("chaos", wall, results), results


async def main_async(args: argparse.Namespace) -> int:
    api_keys = [k.strip() for k in (args.api_keys or "").split(",") if k.strip()]
    if args.api_key and not api_keys:
        api_keys = [args.api_key]

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    if "all" in scenarios:
        scenarios = ["thundering_herd", "multi_turn", "mixed_hol", "chaos"]

    poller = MetricsPoller(args.metrics_url or f"{args.base_url.rstrip('/')}/metrics")
    await poller.start()

    summaries: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    try:
        for sc in scenarios:
            print(f"[loadtest] Running scenario={sc} (agents={args.agents}) ...", flush=True)
            if sc == "thundering_herd":
                s, items = await run_thundering_herd(
                    base_url=args.base_url,
                    model=args.model,
                    api_keys=api_keys,
                    n_agents=args.agents,
                    shared_prefix_tokens=args.shared_prefix_tokens,
                    max_tokens=args.max_tokens,
                    protocol_mode=args.protocol,
                )
            elif sc == "multi_turn":
                s, items = await run_multi_turn_agents(
                    base_url=args.base_url,
                    model=args.model,
                    api_keys=api_keys,
                    n_agents=args.agents,
                    turns=args.turns,
                    shared_prefix_tokens=args.shared_prefix_tokens,
                    max_tokens=args.max_tokens,
                    protocol_mode=args.protocol,
                )
            elif sc == "mixed_hol":
                s, items = await run_mixed_hol(
                    base_url=args.base_url,
                    model=args.model,
                    api_keys=api_keys,
                    n_short_agents=max(2, args.agents - 1),
                    long_context_tokens=args.long_context_tokens,
                    max_tokens=args.max_tokens,
                )
            elif sc == "chaos":
                s, items = await run_chaos_disconnect(
                    base_url=args.base_url,
                    model=args.model,
                    api_keys=api_keys,
                    n_normal=max(2, args.agents - 2),
                    max_tokens=args.max_tokens,
                )
            else:
                raise ValueError(f"Unknown scenario: {sc}")
            summaries.append(s)
            all_details.extend(asdict(x) for x in items)
            print(
                f"  -> ok={s['requests_succeeded']}/{s['requests_expected_ok']} "
                f"integrity={s['integrity_passed']}/{s['requests_succeeded']} "
                f"agg={s['aggregate_decode_tps']} tok/s | per_req_p50={s['per_req_decode_tps_p50']} tok/s | "
                f"ttft_p50={s['ttft_ms_p50']}ms p95={s['ttft_ms_p95']}ms max={s['ttft_ms_max']}ms | "
                f"wall={s['wall_s']}s",
                flush=True,
            )
            if sc == "mixed_hol":
                print(
                    f"     short_agent_ttft: p50={s['short_agent_ttft_ms_p50']}ms "
                    f"p95={s['short_agent_ttft_ms_p95']}ms max={s['short_agent_ttft_ms_max']}ms",
                    flush=True,
                )
    finally:
        telemetry = await poller.stop()

    suite_wall = round(time.perf_counter() - t_suite0, 3)
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_url": args.base_url,
        "agents": args.agents,
        "turns": args.turns,
        "shared_prefix_tokens": args.shared_prefix_tokens,
        "long_context_tokens": args.long_context_tokens,
        "max_tokens": args.max_tokens,
        "protocol": args.protocol,
        "suite_wall_s": suite_wall,
        "telemetry": telemetry,
        "summaries": summaries,
        "details": all_details,
    }
    print(f"\n[telemetry] {json.dumps(telemetry, ensure_ascii=False)}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[saved] {out_path}")

    any_fail = any(
        s["requests_succeeded"] < s["requests_expected_ok"] or s["integrity_passed"] < s["requests_succeeded"]
        for s in summaries
    )
    return 1 if any_fail else 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inkling-Turbo Multi-Agent Concurrent Load & Integrity Suite")
    p.add_argument("--base-url", default="http://127.0.0.1:11435")
    p.add_argument("--metrics-url", default="")
    p.add_argument("--model", default="inkling-2-mini-turbo")
    p.add_argument("--api-key", default="")
    p.add_argument("--api-keys", default="", help="Comma-separated multi-tenant API keys")
    p.add_argument("--protocol", choices=("openai", "anthropic", "mixed"), default="mixed")
    p.add_argument("--scenarios", default="all", help="Comma-separated: thundering_herd,multi_turn,mixed_hol,chaos,all")
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--shared-prefix-tokens", type=int, default=1536)
    p.add_argument("--long-context-tokens", type=int, default=6144)
    p.add_argument("--max-tokens", type=int, default=80)
    p.add_argument("--out", default="")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
