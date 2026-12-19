"""Isolated MLX / Metal 4 inference worker with loopback HTTP control & Prometheus metrics."""

from __future__ import annotations

import json
import resource
import socket
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

import mlx.core as mx

from .config import RuntimeConfig
from .dflash2 import DFlash2DraftModel, load_dflash2_draft
from .dialect import InklingChannelParser, sanitize_messages_for_template
from .generate import (
    GenerationResult,
    count_expanded_prompt_tokens,
    render_chat_prompt,
    stream_generate,
)
from .loader import LoadedBundle, load_bundle
from .prefix_cache import PrefixCacheManager
from .speculative import stream_speculative_generate


def _rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**3) if sys.platform == "darwin" else rss / (1024**2)


CACHE_CLEAR_WAIT_S = 2.0


class EngineWorkerState:
    """Thread-safe MLX runtime holder, single-GPU lock, and observability telemetry."""

    def __init__(
        self,
        *,
        model_id: str,
        runtime: RuntimeConfig,
        draft_mode: str,
        draft_model_id: str,
        draft_bits: Optional[int],
        draft_head_bits: Optional[int],
        block_size: int,
        adaptive_draft: bool,
        min_tau_threshold: float,
        adaptive_verify: str = "roofline",
        verify_min_p: float = 0.35,
        verify_conf_power: float = 1.0,
        max_context: int,
        vision_enabled: bool = False,
        vision_max_side: int = 1280,
        prefix_cache_enabled: bool = True,
        prefix_cache_max_gib: float = 2.0,
    ) -> None:
        self.model_id = model_id
        self.runtime = runtime
        self.draft_mode = draft_mode
        self.draft_model_id = draft_model_id
        self.draft_bits = draft_bits
        self.draft_head_bits = draft_head_bits
        self.block_size = block_size
        self.adaptive_draft = adaptive_draft
        self.min_tau_threshold = min_tau_threshold
        self.adaptive_verify = adaptive_verify
        self.verify_min_p = verify_min_p
        self.verify_conf_power = verify_conf_power
        self.max_context = max_context
        self.vision_enabled = bool(vision_enabled)
        self.vision_max_side = int(vision_max_side)
        self.prefix_cache_enabled = bool(prefix_cache_enabled)
        self.prefix_cache_max_gib = float(prefix_cache_max_gib)
        self.prefix_cache: Optional[PrefixCacheManager] = (
            PrefixCacheManager(max_gib=self.prefix_cache_max_gib)
            if self.prefix_cache_enabled
            else None
        )
        self.started_at = time.time()

        self.gpu_lock = threading.Lock()
        self.stats_lock = threading.Lock()
        self.loaded = False
        self.busy = False
        self.current_phase = "loading"
        self.active_request: Optional[dict[str, Any]] = None

        self.weights_gib = 0.0
        self.draft_gib = 0.0
        self.vision_gib = 0.0
        self.load_time_s = 0.0
        self.draft_load_time_s = 0.0

        self.total_requests = 0
        self.error_count = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.last_decode_tps = 0.0
        self.last_prefill_tps = 0.0
        self.last_ttft_ms = 0.0
        self.sum_decode_tps = 0.0
        self.sum_prefill_tps = 0.0
        self.sum_ttft_ms = 0.0
        self.last_mean_accept_len = 0.0
        self.last_accept_rate = 0.0
        self.sum_accept_len = 0.0
        self.spec_requests = 0
        self.fallback_1tok_tokens = 0
        self.total_spec_tokens = 0

        self.bundle: LoadedBundle = load_bundle(
            model_id, runtime=runtime, load_vision=self.vision_enabled
        )
        self.weights_gib = self.bundle.weights_gb
        self.vision_gib = self.bundle.vision_gb
        self.load_time_s = self.bundle.load_time_s
        self.draft: Optional[DFlash2DraftModel] = None
        if draft_mode == "dflash2":
            self.draft, d_load, d_gib = load_dflash2_draft(draft_model_id, draft_bits=draft_bits)
            self.draft_load_time_s = d_load
            self.draft_gib = d_gib

        self.loaded = True
        self.current_phase = "idle"

    def active_config_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "draft": self.draft_mode,
            "draft_model": self.draft_model_id,
            "max_context": self.max_context,
            "chunk_size": self.runtime.chunk_size,
            "dense_bits": self.runtime.dense_bits,
            "head_bits": self.runtime.head_bits,
            "block_size": self.block_size,
            "draft_bits": self.draft_bits or 0,
            "draft_head_bits": self.draft_head_bits or 0,
            "adaptive_draft": self.adaptive_draft,
            "min_tau_threshold": self.min_tau_threshold,
            "moe_top_k": self.runtime.moe_top_k,
            "moe_core_k": self.runtime.moe_core_top_k,
            "moe_pass3_k": self.runtime.moe_pass3_top_k,
            "fuse": self.runtime.use_fused_kernels,
            "varloop": self.runtime.varloop_mode,
            "vision": self.vision_enabled,
            "vision_max_side": self.vision_max_side,
            "prefix_cache": self.prefix_cache_enabled,
            "prefix_cache_max_gib": self.prefix_cache_max_gib,
        }

    def health_dict(self) -> dict[str, Any]:
        try:
            active_metal = mx.get_active_memory() / (1024**3)
            peak_metal = mx.get_peak_memory() / (1024**3)
            cache_metal = mx.get_cache_memory() / (1024**3)
        except Exception:
            active_metal = peak_metal = cache_metal = 0.0

        with self.stats_lock:
            done_n = max(1, self.total_requests)
            spec_n = max(1, self.spec_requests)
            return {
                "status": "ok",
                "service": "inkling-turbo",
                "loaded": self.loaded,
                "busy": self.busy,
                "current_phase": self.current_phase,
                "active_request": dict(self.active_request) if self.active_request else None,
                "uptime_s": round(max(0.0, time.time() - self.started_at), 1),
                "weights_gib": round(self.weights_gib, 3),
                "draft_gib": round(self.draft_gib, 3),
                "vision_gib": round(self.vision_gib, 3),
                "vision_enabled": bool(self.bundle.vision is not None),
                "images": bool(self.bundle.vision is not None),
                "vision_max_side": self.vision_max_side,
                "prefix_cache": (
                    self.prefix_cache.stats_dict()
                    if self.prefix_cache is not None
                    else {
                        "enabled": False,
                        "entries": 0,
                        "hits": 0,
                        "misses": 0,
                        "exact_hits": 0,
                        "saved_tokens": 0,
                        "stores": 0,
                        "evictions": 0,
                        "memory_bytes": 0,
                        "memory_gib": 0.0,
                        "max_gib": round(self.prefix_cache_max_gib, 2),
                        "min_cache_tokens": 512,
                    }
                ),
                "load_time_s": round(self.load_time_s, 3),
                "active_metal_gib": round(active_metal, 3),
                "peak_metal_gib": round(peak_metal, 3),
                "cache_metal_gib": round(cache_metal, 3),
                "rss_gib": round(_rss_gib(), 3),
                "max_context": self.max_context,
                "config": self.active_config_dict(),
                "stats": {
                    "total_requests": self.total_requests,
                    "error_count": self.error_count,
                    "total_prompt_tokens": self.total_prompt_tokens,
                    "total_completion_tokens": self.total_completion_tokens,
                    "last_decode_tps": round(self.last_decode_tps, 2),
                    "last_prefill_tps": round(self.last_prefill_tps, 2),
                    "last_ttft_ms": round(self.last_ttft_ms, 2),
                    "avg_decode_tps": round(self.sum_decode_tps / done_n, 2) if self.total_requests else 0.0,
                    "avg_prefill_tps": round(self.sum_prefill_tps / done_n, 2) if self.total_requests else 0.0,
                    "avg_ttft_ms": round(self.sum_ttft_ms / done_n, 2) if self.total_requests else 0.0,
                    "last_mean_accept_len": round(self.last_mean_accept_len, 3),
                    "avg_mean_accept_len": round(self.sum_accept_len / spec_n, 3) if self.spec_requests else 0.0,
                    "last_accept_rate": round(self.last_accept_rate, 4),
                    "fallback_1tok_tokens": self.fallback_1tok_tokens,
                    "total_spec_tokens": self.total_spec_tokens,
                },
            }

    def prometheus_text(self) -> str:
        h = self.health_dict()
        s = h["stats"]
        lines = [
            "# HELP inkling_engine_loaded Whether the model weights are loaded (1=yes)",
            "# TYPE inkling_engine_loaded gauge",
            f"inkling_engine_loaded {1 if h['loaded'] else 0}",
            "# HELP inkling_vision_enabled Whether the vision tower is loaded (1=yes)",
            "# TYPE inkling_vision_enabled gauge",
            f"inkling_vision_enabled {1 if h['vision_enabled'] else 0}",
            "# HELP inkling_engine_busy Whether an inference request is running",
            "# TYPE inkling_engine_busy gauge",
            f"inkling_engine_busy {1 if h['busy'] else 0}",
            "# HELP inkling_metal_active_bytes Active Metal GPU memory in bytes",
            "# TYPE inkling_metal_active_bytes gauge",
            f"inkling_metal_active_bytes {int(h['active_metal_gib'] * (1024**3))}",
            "# HELP inkling_metal_peak_bytes Peak Metal GPU memory in bytes",
            "# TYPE inkling_metal_peak_bytes gauge",
            f"inkling_metal_peak_bytes {int(h['peak_metal_gib'] * (1024**3))}",
            "# HELP inkling_requests_total Completed inference requests",
            "# TYPE inkling_requests_total counter",
            f"inkling_requests_total {s['total_requests']}",
            "# HELP inkling_request_errors_total Failed inference requests",
            "# TYPE inkling_request_errors_total counter",
            f"inkling_request_errors_total {s['error_count']}",
            "# HELP inkling_prompt_tokens_total Total prompt tokens processed",
            "# TYPE inkling_prompt_tokens_total counter",
            f"inkling_prompt_tokens_total {s['total_prompt_tokens']}",
            "# HELP inkling_completion_tokens_total Total generated tokens",
            "# TYPE inkling_completion_tokens_total counter",
            f"inkling_completion_tokens_total {s['total_completion_tokens']}",
            "# HELP inkling_last_decode_tps Last request decode tokens per second",
            "# TYPE inkling_last_decode_tps gauge",
            f"inkling_last_decode_tps {s['last_decode_tps']}",
            "# HELP inkling_last_prefill_tps Last request prefill tokens per second",
            "# TYPE inkling_last_prefill_tps gauge",
            f"inkling_last_prefill_tps {s['last_prefill_tps']}",
            "# HELP inkling_dflash2_avg_accept_len Average DFlash 2 block acceptance length",
            "# TYPE inkling_dflash2_avg_accept_len gauge",
            f"inkling_dflash2_avg_accept_len {s['avg_mean_accept_len']}",
            "# HELP inkling_prefix_cache_hits_total Prefix KV cache hits",
            "# TYPE inkling_prefix_cache_hits_total counter",
            f"inkling_prefix_cache_hits_total {h['prefix_cache']['hits']}",
            "# HELP inkling_prefix_cache_saved_tokens_total Total prompt tokens skipped via Prefix KV cache",
            "# TYPE inkling_prefix_cache_saved_tokens_total counter",
            f"inkling_prefix_cache_saved_tokens_total {h['prefix_cache']['saved_tokens']}",
            "# HELP inkling_prefix_cache_bytes Bytes used by Prefix KV cache",
            "# TYPE inkling_prefix_cache_bytes gauge",
            f"inkling_prefix_cache_bytes {h['prefix_cache']['memory_bytes']}",
        ]
        return "\n".join(lines) + "\n"

    def tokenize_count(self, payload: dict[str, Any]) -> int:
        messages = sanitize_messages_for_template(payload.get("messages") or [])
        effort = str(payload.get("reasoning_effort") or "none")
        tools = payload.get("tools") or None
        return count_expanded_prompt_tokens(
            self.bundle,
            messages,
            reasoning_effort=effort,
            tools=tools,
            vision_max_side=self.vision_max_side,
        )


def _trim_stop_sequence(
    pending: str, stops: list[str], *, final: bool = False
) -> tuple[str, bool, str]:
    """Buffer tail against partial stop matches; returns (emit_now, hit_stop, new_pending)."""
    if not stops:
        return pending, False, ""
    earliest = -1
    for s in stops:
        if not s:
            continue
        idx = pending.find(s)
        if idx >= 0 and (earliest < 0 or idx < earliest):
            earliest = idx
    if earliest >= 0:
        return pending[:earliest], True, ""
    if final:
        return pending, False, ""
    max_hold = max(len(s) for s in stops if s) - 1
    if max_hold <= 0 or len(pending) <= max_hold:
        return "", False, pending
    cut = len(pending) - max_hold
    return pending[:cut], False, pending[cut:]


class _EngineHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _EngineHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: EngineWorkerState

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/v1/health"):
            self._send_json(200, self.state.health_dict())
            return
        if path == "/metrics":
            body = self.state.prometheus_text().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/internal/tokenize":
            try:
                payload = self._read_json_body()
                n_tok = self.state.tokenize_count(payload)
                self._send_json(200, {"input_tokens": n_tok})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path == "/internal/generate":
            self._handle_generate()
            return

        if path == "/internal/cache/clear":
            # Answer quickly while a generation holds the GPU instead of letting the client time out.
            if not self.state.gpu_lock.acquire(timeout=CACHE_CLEAR_WAIT_S):
                self._send_json(409, {"ok": False, "error": "引擎正在生成，請等這次回覆結束後再清除快取"})
                return
            try:
                cleared = self.state.prefix_cache.clear() if self.state.prefix_cache is not None else 0
                mx.clear_cache()
            finally:
                self.state.gpu_lock.release()
            self._send_json(200, {"ok": True, "cleared": cleared})
            return

        self._send_json(404, {"error": "not_found"})

    def _handle_generate(self) -> None:
        try:
            req = self._read_json_body()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        stream = bool(req.get("stream", False))
        try:
            messages = sanitize_messages_for_template(req.get("messages") or [])
        except ValueError as exc:
            self._send_json(400, {"error": str(exc), "code": "invalid_image_url"})
            return

        if not messages:
            self._send_json(400, {"error": "messages must be non-empty"})
            return

        reasoning_effort = req.get("reasoning_effort", "none")
        max_tokens = int(req.get("max_tokens") or 1024)
        temperature = float(req.get("temperature") if req.get("temperature") is not None else 0.0)
        top_p = float(req.get("top_p") if req.get("top_p") is not None else 0.95)
        tools = req.get("tools") or None
        raw_stop = req.get("stop")
        if isinstance(raw_stop, str):
            stops = [raw_stop] if raw_stop else []
        elif isinstance(raw_stop, list):
            stops = [str(s) for s in raw_stop if s]
        else:
            stops = []

        is_none = str(reasoning_effort).strip().lower() in ("none", "0", "0.0", "off", "false")
        parser = InklingChannelParser(initial_state="text" if (is_none and not tools) else "header")
        req_id = req.get("request_id") or f"req_{uuid.uuid4().hex[:8]}"
        cancel_ev = threading.Event()
        max_ctx = int(self.state.max_context)

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def _write_ndjson(obj: dict[str, Any]) -> bool:
            line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            chunk = f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n"
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_ev.set()
                return False

        reason_acc: list[str] = []
        text_acc: list[str] = []
        tool_acc: list[dict[str, Any]] = []
        pending_text = ""
        finish_reason = "stop"
        final_res: Optional[GenerationResult] = None

        with self.state.gpu_lock:
            t_req0 = time.perf_counter()
            with self.state.stats_lock:
                self.state.busy = True
                self.state.current_phase = "prefill"
                self.state.active_request = {
                    "id": req_id,
                    "started_at": time.time(),
                    "generated_tokens": 0,
                    "reasoning_effort": str(reasoning_effort),
                }
            try:
                st = self.state

                def _on_progress(done_n: int, total_n: int) -> bool:
                    with self.state.stats_lock:
                        if self.state.active_request is not None:
                            self.state.active_request["prefill_progress"] = f"{done_n}/{total_n}"
                    if stream:
                        return _write_ndjson({"type": "progress", "prefilled": done_n, "total": total_n})
                    return True

                if st.draft is not None:
                    gen_iter = stream_speculative_generate(
                        st.bundle,
                        st.draft,
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        reasoning_effort=reasoning_effort,
                        block_size=st.block_size,
                        chunk_size=st.runtime.chunk_size,
                        stop_on_end_message=(is_none and not tools),
                        adaptive_draft=st.adaptive_draft,
                        min_tau_threshold=st.min_tau_threshold,
                        adaptive_verify=st.adaptive_verify,
                        verify_min_p=st.verify_min_p,
                        verify_conf_power=st.verify_conf_power,
                        draft_head_bits=st.draft_head_bits,
                        tools=tools,
                        skip_special_tokens=False,
                        max_context=max_ctx,
                        cancel_event=cancel_ev,
                        vision_max_side=st.vision_max_side,
                        prefix_cache=st.prefix_cache,
                        on_prefill_progress=_on_progress,
                    )
                else:
                    gen_iter = stream_generate(
                        st.bundle,
                        messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        reasoning_effort=reasoning_effort,
                        chunk_size=st.runtime.chunk_size,
                        stop_on_end_message=(is_none and not tools),
                        tools=tools,
                        skip_special_tokens=False,
                        max_context=max_ctx,
                        cancel_event=cancel_ev,
                        vision_max_side=st.vision_max_side,
                        prefix_cache=st.prefix_cache,
                        on_prefill_progress=_on_progress,
                    )

                gen_toks = 0
                decode_t0: Optional[float] = None
                for tok_id, raw_piece, res in gen_iter:
                    if res is not None:
                        final_res = res
                        break

                    if decode_t0 is None:
                        decode_t0 = time.perf_counter()
                        with self.state.stats_lock:
                            self.state.current_phase = "decode"
                    gen_toks += 1
                    with self.state.stats_lock:
                        if self.state.active_request is not None:
                            self.state.active_request["generated_tokens"] = gen_toks

                    for ev_type, ev_val in parser.feed(raw_piece):
                        if ev_type == "reasoning":
                            if stream and not _write_ndjson({"type": "reasoning", "text": ev_val}):
                                break
                            reason_acc.append(ev_val)
                        elif ev_type == "content":
                            pending_text += ev_val
                            emit_now, hit_stop, pending_text = _trim_stop_sequence(pending_text, stops)
                            if emit_now:
                                if stream and not _write_ndjson({"type": "content", "text": emit_now}):
                                    break
                                text_acc.append(emit_now)
                            if hit_stop:
                                finish_reason = "stop"
                                cancel_ev.set()
                                break
                        elif ev_type == "tool_call":
                            tool_acc.append(ev_val)
                            if stream and not _write_ndjson({"type": "tool_call", "tool_call": ev_val}):
                                break

                    if cancel_ev.is_set():
                        break

                if not cancel_ev.is_set():
                    for ev_type, ev_val in parser.finish():
                        if ev_type == "reasoning":
                            if stream:
                                _write_ndjson({"type": "reasoning", "text": ev_val})
                            reason_acc.append(ev_val)
                        elif ev_type == "content":
                            pending_text += ev_val
                        elif ev_type == "tool_call":
                            tool_acc.append(ev_val)
                            if stream:
                                _write_ndjson({"type": "tool_call", "tool_call": ev_val})
                    if pending_text:
                        tail_out, _, _ = _trim_stop_sequence(pending_text, stops, final=True)
                        if tail_out:
                            if stream:
                                _write_ndjson({"type": "content", "text": tail_out})
                            text_acc.append(tail_out)

                if tool_acc:
                    finish_reason = "tool_calls"
                elif final_res is not None and final_res.completion_tokens >= max_tokens:
                    finish_reason = "length"

                done_payload: dict[str, Any] = {
                    "type": "done",
                    "finish_reason": finish_reason,
                    "reasoning": "".join(reason_acc),
                    "content": "".join(text_acc),
                    "tool_calls": tool_acc,
                    "prompt_tokens": final_res.prompt_tokens if final_res else 0,
                    "cached_prompt_tokens": final_res.cached_prompt_tokens if final_res else 0,
                    "completion_tokens": final_res.completion_tokens if final_res else gen_toks,
                    "prefill_time_s": round(final_res.prefill_time_s, 4) if final_res else 0.0,
                    "decode_time_s": round(final_res.decode_time_s, 4) if final_res else round(max(time.perf_counter() - t_req0, 1e-6), 4),
                    "ttft_ms": round(final_res.ttft_s * 1000.0, 2) if final_res else 0.0,
                    "prefill_tps": round(final_res.prefill_tps, 2) if final_res else 0.0,
                    "decode_tps": round(final_res.decode_tps, 2) if final_res else 0.0,
                    "peak_metal_gib": round(final_res.peak_metal_gib, 3) if final_res else 0.0,
                    "spec_stats": final_res.spec_stats if final_res else None,
                }

                with self.state.stats_lock:
                    self.state.total_requests += 1
                    self.state.total_prompt_tokens += done_payload["prompt_tokens"]
                    self.state.total_completion_tokens += done_payload["completion_tokens"]
                    self.state.last_decode_tps = done_payload["decode_tps"]
                    self.state.last_prefill_tps = done_payload["prefill_tps"]
                    self.state.last_ttft_ms = done_payload["ttft_ms"]
                    self.state.sum_decode_tps += done_payload["decode_tps"]
                    self.state.sum_prefill_tps += done_payload["prefill_tps"]
                    self.state.sum_ttft_ms += done_payload["ttft_ms"]
                    if final_res and final_res.spec_stats:
                        sp = final_res.spec_stats
                        self.state.spec_requests += 1
                        self.state.last_mean_accept_len = float(sp.get("mean_accept_len", 0.0))
                        self.state.last_accept_rate = float(sp.get("accept_rate", 0.0))
                        self.state.sum_accept_len += self.state.last_mean_accept_len
                        self.state.fallback_1tok_tokens += int(sp.get("fallback_1tok_tokens", 0))
                        self.state.total_spec_tokens += done_payload["completion_tokens"]

                if stream:
                    _write_ndjson(done_payload)
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                else:
                    self._send_json(200, done_payload)

            except ValueError as exc:
                with self.state.stats_lock:
                    self.state.error_count += 1
                if stream:
                    _write_ndjson({"type": "error", "error": str(exc)})
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                else:
                    self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                with self.state.stats_lock:
                    self.state.error_count += 1
                if stream:
                    _write_ndjson({"type": "error", "error": str(exc)})
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                else:
                    self._send_json(500, {"error": str(exc)})
            finally:
                with self.state.stats_lock:
                    self.state.busy = False
                    self.state.current_phase = "idle"
                    self.state.active_request = None


def run_engine_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8081,
    model_id: str,
    runtime: RuntimeConfig,
    draft_mode: str = "dflash2",
    draft_model_id: str = "incoai/Inkling-2-Mini-DFlash2",
    draft_bits: Optional[int] = 4,
    draft_head_bits: Optional[int] = 0,
    block_size: int = 8,
    adaptive_draft: bool = True,
    min_tau_threshold: float = 2.3,
    adaptive_verify: str = "roofline",
    verify_min_p: float = 0.35,
    verify_conf_power: float = 1.0,
    max_context: int = 262144,
    vision_enabled: bool = False,
    vision_max_side: int = 1280,
    prefix_cache_enabled: bool = True,
    prefix_cache_max_gib: float = 2.0,
) -> None:
    # Cap MLX Metal buffer pool cache to 1 GiB so 24 GB Macs never hoard 20+ GiB of freed KV slabs into swap
    mx.set_cache_limit(1024 * 1024 * 1024)
    print(
        f"[engine] Loading model={model_id} draft={draft_mode} ctx={max_context} "
        f"chunk={runtime.chunk_size} d{runtime.dense_bits}h{runtime.head_bits} "
        f"vision={'on' if vision_enabled else 'off'}({vision_max_side}) "
        f"prefix_cache={'on' if prefix_cache_enabled else 'off'}({prefix_cache_max_gib:.1f}G) on {host}:{port}",
        flush=True,
    )
    state = EngineWorkerState(
        model_id=model_id,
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
        max_context=max_context,
        vision_enabled=vision_enabled,
        vision_max_side=vision_max_side,
        prefix_cache_enabled=prefix_cache_enabled,
        prefix_cache_max_gib=prefix_cache_max_gib,
    )
    print(
        f"[engine] Ready in {state.load_time_s + state.draft_load_time_s:.2f}s | "
        f"weights={state.weights_gib:.2f} GiB draft={state.draft_gib:.2f} GiB vision={state.vision_gib:.2f} GiB",
        flush=True,
    )

    class Handler(_EngineHandler):
        pass

    Handler.state = state
    httpd = _EngineHTTPServer((host, int(port)), Handler)
    if httpd.socket is not None:
        try:
            httpd.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
