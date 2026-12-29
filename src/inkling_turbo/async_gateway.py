# SPDX-License-Identifier: Apache-2.0
"""High-concurrency asyncio + h11 HTTP/1.1 multi-protocol LLM Gateway.

Replaces the 32-thread ThreadingHTTPServer bottleneck with a single-loop async server
supporting 512+ concurrent SSE streams, instant client-disconnect cancellation
propagation (even while queued or prefilling), multi-tenant API key quotas, and
backpressure (HTTP 429 + Retry-After).
"""

from __future__ import annotations

import asyncio
import datetime
import email.utils
import json
import socket
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable, Optional

import h11

from .dialect import SUPPORTED_REASONING_LEVELS, THINKING_LEVELS, extract_request_thinking
from .effort_router import route_reasoning_effort
from .tenant import MultiTenantGuard, TenantIdentity

MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024
MAX_CONCURRENT_CONNECTIONS = 512
MODEL_PRIMARY = "inkling-2-mini-turbo"


def _header_get(headers: list[tuple[bytes, bytes]], name: str) -> str:
    target = name.lower().encode("latin-1")
    for k, v in headers:
        if k.lower() == target:
            return v.decode("latin-1", errors="replace")
    return ""


def _cors_headers_list(cfg: Optional[dict[str, Any]] = None, req_origin: str = "") -> list[tuple[str, str]]:
    allow_origin = ""
    if cfg is None:
        allow_origin = ""
    else:
        allowed = cfg.get("cors_allowed_origins")
        if isinstance(allowed, list) and allowed:
            if "*" in allowed:
                allow_origin = "*"
            elif req_origin and req_origin in allowed:
                allow_origin = req_origin
        else:
            has_auth = bool(str(cfg.get("api_key") or "").strip()) or bool(cfg.get("api_keys"))
            if has_auth:
                allow_origin = "*"
    if not allow_origin:
        return []
    hdrs = [
        ("Access-Control-Allow-Origin", allow_origin),
        ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
        (
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, x-api-key, anthropic-version, X-Thinking-Level, X-User-Id",
        ),
    ]
    if allow_origin != "*":
        hdrs.append(("Vary", "Origin"))
    return hdrs


class _AsyncBackendStream:
    """Async HTTP/1.1 client for loopback TCP or Unix Domain Socket engine calls."""

    def __init__(self, host: str, port: int, unix_socket: str = "") -> None:
        self.host = host
        self.port = port
        self.unix_socket = unix_socket
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None

    async def open_and_send(
        self,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        headers: Optional[dict[str, str]] = None,
        timeout: float = 15.0,
    ) -> tuple[int, dict[str, str]]:
        if self.unix_socket:
            self.reader, self.writer = await asyncio.wait_for(
                asyncio.open_unix_connection(self.unix_socket), timeout=timeout
            )
        else:
            self.reader, self.writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port), timeout=timeout
            )
            sock = self.writer.get_extra_info("socket")
            if sock is not None:
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

        hdrs = {
            "Host": f"{self.host}:{self.port}",
            "Connection": "close",
            **(headers or {}),
        }
        if body is not None:
            hdrs["Content-Length"] = str(len(body))
        head = (
            f"{method} {path} HTTP/1.1\r\n"
            + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())
            + "\r\n"
        ).encode("utf-8")
        self.writer.write(head)
        if body:
            self.writer.write(body)
        await self.writer.drain()

        status_line = await asyncio.wait_for(self.reader.readline(), timeout=600.0)
        if not status_line:
            raise ConnectionError("Empty response from engine worker")
        parts = status_line.decode("latin-1").strip().split(" ", 2)
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 502

        resp_hdrs: dict[str, str] = {}
        while True:
            hl = await asyncio.wait_for(self.reader.readline(), timeout=30.0)
            if not hl or hl in (b"\r\n", b"\n"):
                break
            dec = hl.decode("latin-1").strip()
            if ":" in dec:
                k, v = dec.split(":", 1)
                resp_hdrs[k.strip().lower()] = v.strip()
        return status, resp_hdrs

    async def read_all(self, resp_hdrs: dict[str, str], timeout: float = 600.0) -> bytes:
        assert self.reader is not None
        if "chunked" in resp_hdrs.get("transfer-encoding", "").lower():
            chunks: list[bytes] = []
            async for ch in self.iter_raw_chunks(resp_hdrs, timeout=timeout):
                chunks.append(ch)
            return b"".join(chunks)
        cl = resp_hdrs.get("content-length")
        if cl and cl.isdigit():
            return await asyncio.wait_for(self.reader.readexactly(int(cl)), timeout=timeout)
        return await asyncio.wait_for(self.reader.read(), timeout=timeout)

    async def iter_raw_chunks(self, resp_hdrs: dict[str, str], timeout: float = 600.0):
        assert self.reader is not None
        if "chunked" in resp_hdrs.get("transfer-encoding", "").lower():
            while True:
                sz_line = await asyncio.wait_for(self.reader.readline(), timeout=timeout)
                if not sz_line:
                    break
                sz_s = sz_line.strip().split(b";", 1)[0]
                if not sz_s:
                    continue
                sz = int(sz_s, 16)
                if sz == 0:
                    await self.reader.readline()
                    break
                data = await asyncio.wait_for(self.reader.readexactly(sz), timeout=timeout)
                await self.reader.readexactly(2)
                yield data
        else:
            while True:
                data = await asyncio.wait_for(self.reader.read(16384), timeout=timeout)
                if not data:
                    break
                yield data

    async def iter_ndjson(self, resp_hdrs: dict[str, str], timeout: float = 600.0):
        buf = b""
        async for chunk in self.iter_raw_chunks(resp_hdrs, timeout=timeout):
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                s = line.strip()
                if s:
                    yield json.loads(s.decode("utf-8"))
        s = buf.strip()
        if s:
            yield json.loads(s.decode("utf-8"))

    def close(self) -> None:
        if self.writer is not None:
            try:
                self.writer.close()
            except Exception:
                pass
            self.writer = None


class AsyncGatewayServer:
    """Thread-hosted asyncio + h11 high-concurrency HTTP server for GatewayManager."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        mgr: Any,
        convert_anthropic_fn: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]]]],
        max_connections: int = MAX_CONCURRENT_CONNECTIONS,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.mgr = mgr
        self._convert_anthropic = convert_anthropic_fn
        self.max_connections = max_connections
        self.tenant_guard: MultiTenantGuard = getattr(mgr, "tenant_guard", None) or MultiTenantGuard()

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._server: Optional[asyncio.AbstractServer] = None
        self._thread: Optional[threading.Thread] = None
        self._ready_ev = threading.Event()
        self._start_err: Optional[Exception] = None
        self._sem: Optional[asyncio.Semaphore] = None
        self._bound_port: int = self.port

    def start(self) -> None:
        self._ready_ev.clear()
        self._start_err = None
        self._thread = threading.Thread(
            target=self._run_loop, name="InklingAsyncGateway", daemon=True
        )
        self._thread.start()
        self._ready_ev.wait(timeout=10.0)
        if self._start_err is not None:
            raise self._start_err

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and self._server is not None

    def stop(self) -> None:
        loop = self._loop
        srv = self._server
        if loop is not None and loop.is_running():
            async def _shutdown() -> None:
                if srv is not None:
                    srv.close()
                    try:
                        await asyncio.wait_for(srv.wait_closed(), timeout=1.5)
                    except Exception:
                        pass
                tasks = [t for t in asyncio.all_tasks(loop) if t is not asyncio.current_task()]
                for t in tasks:
                    t.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            fut = asyncio.run_coroutine_threadsafe(_shutdown(), loop)
            try:
                fut.result(timeout=3.0)
            except Exception:
                pass
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._server = None
        self._thread = None
        self._loop = None

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._sem = asyncio.Semaphore(self.max_connections)

        async def _boot() -> None:
            try:
                srv = await asyncio.start_server(
                    self._handle_client,
                    host=self.host,
                    port=self.port,
                    backlog=512,
                    reuse_address=True,
                )
                self._server = srv
                if srv.sockets:
                    self._bound_port = srv.sockets[0].getsockname()[1]
                    for sock in srv.sockets:
                        try:
                            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
            except Exception as exc:
                self._start_err = exc
            finally:
                self._ready_ev.set()

        loop.run_until_complete(_boot())
        if self._start_err is None:
            try:
                loop.run_forever()
            finally:
                loop.close()
        else:
            loop.close()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        assert self._sem is not None
        if self._sem.locked():
            # Fast 503 overload protection rather than silent drop
            try:
                body = b'{"error":{"message":"Gateway connection limit reached","type":"rate_limit_error"}}'
                resp = (
                    b"HTTP/1.1 503 Service Unavailable\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Retry-After: 2\r\n"
                    b"Connection: close\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                    + body
                )
                writer.write(resp)
                await writer.drain()
            except Exception:
                pass
            finally:
                writer.close()
            return

        async with self._sem:
            sock = writer.get_extra_info("socket")
            if sock is not None:
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            peer = writer.get_extra_info("peername")
            client_ip = str(peer[0]) if isinstance(peer, (tuple, list)) and peer else "127.0.0.1"
            conn = h11.Connection(h11.SERVER)

            try:
                while True:
                    req_ev: Optional[h11.Request] = None
                    body_chunks: list[bytes] = []
                    body_len = 0
                    too_large = False

                    while True:
                        ev = conn.next_event()
                        if ev is h11.NEED_DATA:
                            try:
                                data = await asyncio.wait_for(reader.read(65536), timeout=30.0)
                            except asyncio.TimeoutError:
                                return
                            if not data:
                                return
                            conn.receive_data(data)
                            continue
                        if isinstance(ev, h11.Request):
                            req_ev = ev
                        elif isinstance(ev, h11.Data):
                            body_len += len(ev.data)
                            if body_len > MAX_REQUEST_BODY_BYTES:
                                too_large = True
                            elif not too_large:
                                body_chunks.append(bytes(ev.data))
                        elif isinstance(ev, h11.EndOfMessage):
                            break
                        elif ev is h11.PAUSED or isinstance(ev, h11.ConnectionClosed):
                            return

                    if req_ev is None:
                        return

                    if too_large:
                        await self._send_json(
                            conn,
                            writer,
                            {"error": {"message": f"Payload exceeds {MAX_REQUEST_BODY_BYTES} bytes limit", "type": "invalid_request_error"}},
                            code=413,
                        )
                        return

                    keep_alive = await self._dispatch_request(
                        conn=conn,
                        reader=reader,
                        writer=writer,
                        req_ev=req_ev,
                        raw_body=b"".join(body_chunks),
                        client_ip=client_ip,
                    )
                    if not keep_alive or conn.our_state is not h11.DONE or conn.their_state is not h11.DONE:
                        return
                    conn.start_next_cycle()
            except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError):
                pass
            except h11.RemoteProtocolError as exc:
                try:
                    body = json.dumps({"error": {"message": f"Bad HTTP request: {exc}", "type": "invalid_request_error"}}).encode("utf-8")
                    writer.write(
                        b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nConnection: close\r\n"
                        + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                        + body
                    )
                    await writer.drain()
                except Exception:
                    pass
            finally:
                try:
                    writer.close()
                except Exception:
                    pass

    async def _send_raw(
        self,
        conn: h11.Connection,
        writer: asyncio.StreamWriter,
        body: bytes,
        content_type: str,
        *,
        code: int = 200,
        extra_headers: Optional[list[tuple[str, str]]] = None,
        req_origin: str = "",
    ) -> bool:
        headers = [
            *_cors_headers_list(self.mgr.get_config(), req_origin),
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("Date", email.utils.formatdate(usegmt=True)),
            *(extra_headers or []),
        ]
        writer.write(conn.send(h11.Response(status_code=code, headers=headers)))
        if body:
            writer.write(conn.send(h11.Data(data=body)))
        writer.write(conn.send(h11.EndOfMessage()))
        await writer.drain()
        return True

    async def _send_json(
        self,
        conn: h11.Connection,
        writer: asyncio.StreamWriter,
        obj: Any,
        *,
        code: int = 200,
        extra_headers: Optional[list[tuple[str, str]]] = None,
    ) -> bool:
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return await self._send_raw(
            conn,
            writer,
            body,
            "application/json; charset=utf-8",
            code=code,
            extra_headers=extra_headers,
        )

    async def _send_error(
        self,
        conn: h11.Connection,
        writer: asyncio.StreamWriter,
        code: int,
        message: str,
        err_type: str = "invalid_request_error",
        *,
        retry_after: int = 0,
    ) -> bool:
        extra = [("Retry-After", str(retry_after))] if retry_after > 0 else None
        return await self._send_json(
            conn,
            writer,
            {"error": {"message": message, "type": err_type}},
            code=code,
            extra_headers=extra,
        )

    def _active_model_info(self, eng_st: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        st = eng_st or self.mgr.engine.status()
        cfg = self.mgr.get_config()
        health = st.get("health") if isinstance(st, dict) else None
        if st.get("state") == "running" and isinstance(health, dict) and "vision_enabled" in health:
            vision = bool(health.get("vision_enabled"))
        else:
            vision = bool(cfg.get("vision", False))
        slots = 1
        if isinstance(health, dict) and health.get("max_batch_size"):
            slots = int(health["max_batch_size"])
        elif str(cfg.get("serving_mode") or "solo_turbo") == "multi_user":
            slots = max(1, int(cfg.get("max_batch_size") or 4))
        return {
            "key": MODEL_PRIMARY,
            "aliases": [MODEL_PRIMARY],
            "ctx": int(cfg["max_context"]),
            "state": st["state"],
            "vision": vision,
            "slots": slots,
            "serving_mode": str(cfg.get("serving_mode") or "solo_turbo"),
            "default_effort": cfg["default_reasoning_effort"],
        }

    def _resolve_effort(
        self,
        req: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        *,
        has_tools: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> str | float:
        cfg = self.mgr.get_config()
        exact_hdr = _header_get(headers, "X-Inkling-Exact-Effort") == "1"
        if cfg.get("force_reasoning_effort") and not exact_hdr:
            forced = cfg["default_reasoning_effort"]
            if forced == "auto":
                sticky = self.mgr.sticky_effort.get_for_turn(messages, has_tools=has_tools)
                eff_routed, _ = self.mgr.engine.classify_effort_auto(
                    messages, has_tools=has_tools, sticky_effort=sticky
                )
                return eff_routed
            return forced
        hdr = _header_get(headers, "X-Thinking-Level") or None
        eff, _ = extract_request_thinking(req, header_effort=hdr)
        resolved = eff if eff is not None else cfg["default_reasoning_effort"]
        if resolved == "auto":
            sticky = self.mgr.sticky_effort.get_for_turn(messages, has_tools=has_tools)
            eff_routed, _ = self.mgr.engine.classify_effort_auto(
                messages, has_tools=has_tools, sticky_effort=sticky
            )
            return eff_routed
        if has_tools and str(resolved).strip().lower() in ("none", "0", "0.0", "off"):
            return "low"
        return resolved

    def _openai_model_obj(self, model_id: str, info: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": model_id,
            "object": "model",
            "created": 1763900000,
            "owned_by": "inkling-turbo",
            "context_length": info["ctx"],
            "max_context_length": info["ctx"],
            "reasoning": True,
            "thinking": True,
            "architecture": {
                "input_modalities": ["text", "image"] if info["vision"] else ["text"],
                "output_modalities": ["text"],
            },
            "capabilities": {
                "reasoning": True,
                "thinking": True,
                "tools": True,
                "function_calling": True,
                "structured_outputs": True,
                "vision": info["vision"],
                "supports": {
                    "reasoning_effort": True,
                    "thinking": True,
                    "tool_calls": True,
                    "parallel_tool_calls": True,
                    "structured_outputs": True,
                    "vision": info["vision"],
                },
            },
            "supported_parameters": [
                "reasoning",
                "include_reasoning",
                "reasoning_effort",
                "thinking",
                "thinking_level",
                "enable_thinking",
                "tools",
                "tool_choice",
                "response_format",
                "temperature",
                "top_p",
                "max_tokens",
                "max_completion_tokens",
                "stop",
            ],
            "supported_reasoning_levels": [dict(item) for item in SUPPORTED_REASONING_LEVELS],
            "reasoning_levels": list(THINKING_LEVELS),
            "reasoning_effort_levels": list(THINKING_LEVELS),
            "default_reasoning_effort": info["default_effort"],
        }

    def _ollama_entry(self, name: str) -> dict[str, Any]:
        return {
            "name": name,
            "model": name,
            "modified_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "size": 10_500_000_000,
            "digest": "inkling2-turbo-mlx",
            "details": {
                "parent_model": "",
                "format": "mlx",
                "family": "inkling2",
                "families": ["inkling2"],
                "parameter_size": "26.4B",
                "quantization_level": "d4h4-dflash2",
            },
        }

    async def _check_auth(
        self,
        conn: h11.Connection,
        writer: asyncio.StreamWriter,
        headers: list[tuple[bytes, bytes]],
        client_ip: str,
    ) -> Optional[TenantIdentity]:
        cfg = self.mgr.get_config()
        if self.tenant_guard.auth_required(cfg) and not self.mgr.check_auth_rate_limit(client_ip):
            await self._send_error(
                conn,
                writer,
                429,
                "Too many failed authentication attempts",
                "rate_limit_error",
                retry_after=10,
            )
            return None
        auth = _header_get(headers, "Authorization")
        xkey = _header_get(headers, "x-api-key")
        xuser = _header_get(headers, "X-User-Id")
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else xkey.strip()
        tenant = self.tenant_guard.authenticate(cfg, tok, client_ip=client_ip, explicit_user=xuser)
        if tenant is None:
            self.mgr.record_auth_failure(client_ip)
            await self._send_error(conn, writer, 401, "Invalid or missing API key", "authentication_error")
            return None
        return tenant

    async def _notify_engine_cancel(self, eport: int, req_id: str) -> None:
        backend = _AsyncBackendStream("127.0.0.1", eport)
        try:
            body = json.dumps({"request_id": req_id}).encode("utf-8")
            await backend.open_and_send(
                "POST",
                "/internal/cancel",
                body=body,
                headers={"Content-Type": "application/json"},
                timeout=1.5,
            )
        except Exception:
            pass
        finally:
            backend.close()

    async def _call_engine(
        self,
        payload: dict[str, Any],
        *,
        protocol: str,
        model_name: str,
        client_ip: str,
        tenant: TenantIdentity,
        client_reader: asyncio.StreamReader,
        on_event: Optional[Callable[[dict[str, Any]], Any]] = None,
    ) -> tuple[int, dict[str, Any]]:
        ok, err_msg = await asyncio.to_thread(self.mgr.ensure_engine_ready)
        if not ok:
            return 503, {"error": err_msg}

        req_id = f"req_{uuid.uuid4().hex[:8]}"
        payload = {
            **payload,
            "request_id": req_id,
            "tenant_id": tenant.tenant_id,
            "priority": tenant.priority,
        }
        if tenant.max_context > 0:
            payload["tenant_max_context"] = tenant.max_context
        stream = bool(payload.get("stream", False))
        cfg = self.mgr.get_config()
        eport = int(cfg["engine_port"])
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        with self.mgr._stats_lock:
            self.mgr._active_requests += 1
            self.mgr._total_requests += 1
        self.mgr._last_activity = time.time()

        t0 = time.perf_counter()
        backend = _AsyncBackendStream("127.0.0.1", eport)
        done_obj: dict[str, Any] = {}
        err_text = ""
        http_code = 200
        client_disconnected = asyncio.Event()
        cancel_sent = False

        async def _send_cancel_once() -> None:
            nonlocal cancel_sent
            if not cancel_sent:
                cancel_sent = True
                await self._notify_engine_cancel(eport, req_id)

        async def _watch_disconnect() -> None:
            # Detect client FIN/RST even while queued or prefilling before any write fails.
            # Close backend socket immediately so main task wakes up; finally: guarantees cancel delivery!
            try:
                while not client_disconnected.is_set():
                    data = await client_reader.read(1)
                    if not data:
                        client_disconnected.set()
                        backend.close()
                        return
            except asyncio.CancelledError:
                return
            except Exception:
                client_disconnected.set()
                backend.close()

        watcher = asyncio.create_task(_watch_disconnect())
        try:
            status, resp_hdrs = await backend.open_and_send(
                "POST",
                "/internal/generate",
                body=body_bytes,
                headers={"Content-Type": "application/json"},
                timeout=15.0,
            )
            http_code = status
            if not stream or status != 200:
                raw = await backend.read_all(resp_hdrs)
                parsed = json.loads(raw.decode("utf-8"))
                if status != 200:
                    err_text = str(parsed.get("error") or f"HTTP {status}")
                    return status, parsed
                done_obj = parsed
                return 200, parsed

            async for ev in backend.iter_ndjson(resp_hdrs):
                if client_disconnected.is_set():
                    err_text = "client_disconnected"
                    break
                etype = ev.get("type")
                if etype == "error":
                    err_text = str(ev.get("error") or "engine error")
                    http_code = (
                        400
                        if (
                            "context_length_exceeded" in err_text
                            or "vision_disabled" in err_text
                            or "image" in err_text.lower()
                        )
                        else (429 if "queue" in err_text.lower() or "overloaded" in err_text.lower() else 500)
                    )
                    return http_code, ev
                if etype == "done":
                    done_obj = ev
                if on_event is not None:
                    keep = on_event(ev)
                    if asyncio.iscoroutine(keep):
                        keep = await keep
                    if not keep:
                        client_disconnected.set()
                        break
            return 200, done_obj
        except Exception as exc:
            if client_disconnected.is_set():
                err_text = "client_disconnected"
                return 499, {"error": err_text}
            err_text = str(exc)
            return 502, {"error": err_text}
        finally:
            watcher.cancel()
            try:
                await watcher
            except (asyncio.CancelledError, Exception):
                pass
            backend.close()
            if client_disconnected.is_set():
                # Always deliver /internal/cancel OUTSIDE watcher task so watcher.cancel() can NEVER abort it!
                await _send_cancel_once()
            self.mgr._last_activity = time.time()
            if (
                http_code == 200
                and not err_text
                and not client_disconnected.is_set()
                and isinstance(payload.get("messages"), list)
            ):
                self.mgr.sticky_effort.record_turn(
                    payload["messages"],
                    str(done_obj.get("content") or ""),
                    has_tools=bool(payload.get("tools")),
                    effort=str(payload.get("reasoning_effort") or ""),
                    has_tool_calls=bool(done_obj.get("tool_calls")),
                )
            sp = done_obj.get("spec_stats") or {}
            rec = {
                "id": req_id,
                "timestamp": round(time.time(), 2),
                "protocol": protocol,
                "client_ip": client_ip,
                "tenant_id": tenant.tenant_id,
                "model": model_name,
                "reasoning_effort": str(payload.get("reasoning_effort", "none")),
                "stream": stream,
                "status": http_code,
                "finish_reason": done_obj.get("finish_reason") or ("error" if err_text else "stop"),
                "prompt_tokens": int(done_obj.get("prompt_tokens") or 0),
                "cached_prompt_tokens": int(done_obj.get("cached_prompt_tokens") or 0),
                "completion_tokens": int(done_obj.get("completion_tokens") or 0),
                "ttft_ms": float(done_obj.get("ttft_ms") or 0.0),
                "prefill_tps": float(done_obj.get("prefill_tps") or 0.0),
                "decode_tps": float(done_obj.get("decode_tps") or 0.0),
                "mean_accept_len": float(sp.get("mean_accept_len") or 0.0) if sp else None,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": err_text,
            }
            with self.mgr._stats_lock:
                self.mgr._active_requests = max(0, self.mgr._active_requests - 1)
                self.mgr.recent_requests.appendleft(rec)

    async def _dispatch_request(
        self,
        *,
        conn: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req_ev: h11.Request,
        raw_body: bytes,
        client_ip: str,
    ) -> bool:
        method = req_ev.method.decode("ascii", errors="replace").upper()
        target = req_ev.target.decode("latin-1", errors="replace")
        path = urllib.parse.urlparse(target).path
        headers = list(req_ev.headers)

        if method == "OPTIONS":
            req_origin = _header_get(headers, "Origin").strip()
            hdrs = [*_cors_headers_list(self.mgr.get_config(), req_origin), ("Content-Length", "0")]
            writer.write(conn.send(h11.Response(status_code=204, headers=hdrs)))
            writer.write(conn.send(h11.EndOfMessage()))
            await writer.drain()
            return True

        if method == "GET":
            if path == "/":
                return await self._send_raw(conn, writer, b"Ollama is running", "text/plain; charset=utf-8")
            if path in ("/health", "/v1/health"):
                est = await asyncio.to_thread(self.mgr.engine.status)
                return await self._send_json(
                    conn,
                    writer,
                    {"status": "ok", "engine": est["state"], "gateway": self.mgr.status(include_secret=False)},
                )
            if path == "/metrics":
                g = self.mgr.status(include_secret=False)
                gw_txt = "\n".join(
                    [
                        "# HELP inkling_gateway_up Whether the Agent gateway is up",
                        "# TYPE inkling_gateway_up gauge",
                        "inkling_gateway_up 1",
                        "# HELP inkling_gateway_active_requests Currently executing requests",
                        "# TYPE inkling_gateway_active_requests gauge",
                        f"inkling_gateway_active_requests {g['active_requests']}",
                        "# HELP inkling_gateway_total_requests Total gateway requests",
                        "# TYPE inkling_gateway_total_requests counter",
                        f"inkling_gateway_total_requests {g['total_requests']}",
                        "",
                    ]
                )
                est = await asyncio.to_thread(self.mgr.engine.status)
                eng_txt = ""
                if est["state"] == "running":
                    eng_txt = await asyncio.to_thread(
                        self.mgr.engine.fetch_metrics, int(self.mgr.get_config()["engine_port"])
                    )
                return await self._send_raw(
                    conn, writer, (gw_txt + eng_txt).encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8"
                )

            tenant = await self._check_auth(conn, writer, headers, client_ip)
            if tenant is None:
                return True

            if path in ("/v1/models", "/v1/v1/models"):
                info = await asyncio.to_thread(self._active_model_info)
                ck = (tuple(info["aliases"]), info["ctx"], info["default_effort"], info["vision"])
                cached = self.mgr._resp_cache.get("openai_models")
                if cached and cached[0] == ck:
                    return await self._send_raw(conn, writer, cached[1], "application/json; charset=utf-8")
                body = json.dumps(
                    {"object": "list", "data": [self._openai_model_obj(m, info) for m in info["aliases"]]},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                self.mgr._resp_cache["openai_models"] = (ck, body)
                return await self._send_raw(conn, writer, body, "application/json; charset=utf-8")

            if path.startswith("/v1/models/"):
                mid = urllib.parse.unquote(path[len("/v1/models/") :])
                info = await asyncio.to_thread(self._active_model_info)
                return await self._send_json(conn, writer, self._openai_model_obj(mid, info))

            if path in ("/api/v0/models", "/api/v1/models"):
                info = await asyncio.to_thread(self._active_model_info)
                state = "loaded" if info["state"] == "running" else "not-loaded"
                return await self._send_json(
                    conn,
                    writer,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": info["key"],
                                "object": "model",
                                "type": "llm",
                                "publisher": "thinkingmachines / inkling-turbo",
                                "arch": "inkling2_loop",
                                "compatibility_type": "mlx-metal4",
                                "quantization": "d4h4-dflash2",
                                "state": state,
                                "max_context_length": info["ctx"],
                                "loaded_context_length": info["ctx"] if state == "loaded" else 0,
                                "capabilities": ["tool_use", "reasoning"] + (["vision"] if info["vision"] else []),
                                "reasoning": True,
                                "reasoning_effort_levels": list(THINKING_LEVELS),
                                "default_reasoning_effort": info["default_effort"],
                            }
                        ],
                    },
                )

            if path == "/props":
                info = await asyncio.to_thread(self._active_model_info)
                return await self._send_json(
                    conn,
                    writer,
                    {
                        "default_generation_settings": {
                            "n_ctx": info["ctx"],
                            "params": {"temperature": 1.0, "n_predict": -1},
                        },
                        "total_slots": info["slots"],
                        "serving_mode": info["serving_mode"],
                        "model_alias": info["key"],
                        "chat_template_caps": {
                            "supports_tools": True,
                            "supports_tool_calls": True,
                            "supports_system_role": True,
                            "supports_parallel_tool_calls": True,
                            "supports_preserve_reasoning": True,
                        },
                        "modalities": {"vision": info["vision"]},
                        "is_sleeping": info["state"] != "running",
                        "reasoning_effort_levels": list(THINKING_LEVELS),
                        "default_reasoning_effort": info["default_effort"],
                    },
                )

            if path == "/api/version":
                return await self._send_json(conn, writer, {"version": "0.6.8"})
            if path == "/api/tags":
                return await self._send_json(conn, writer, {"models": [self._ollama_entry("inkling-2-mini:latest")]})
            if path == "/api/ps":
                info = await asyncio.to_thread(self._active_model_info)
                if info["state"] != "running":
                    return await self._send_json(conn, writer, {"models": []})
                entry = self._ollama_entry("inkling-2-mini:latest")
                entry["context_length"] = info["ctx"]
                return await self._send_json(conn, writer, {"models": [entry]})

            return await self._send_error(conn, writer, 404, f"Unknown endpoint: {path}")

        if method != "POST":
            return await self._send_error(conn, writer, 405, f"Unsupported method: {method}")

        tenant = await self._check_auth(conn, writer, headers, client_ip)
        if tenant is None:
            return True

        try:
            body_obj = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            if not isinstance(body_obj, dict):
                return await self._send_error(conn, writer, 400, "JSON body must be an object")
        except Exception as exc:
            return await self._send_error(conn, writer, 400, f"Malformed JSON: {exc}")

        if path == "/api/show":
            info = await asyncio.to_thread(self._active_model_info)
            return await self._send_json(
                conn,
                writer,
                {
                    "modelfile": f"# Inkling-2-Mini Turbo (MLX)\nFROM {info['key']}",
                    "parameters": f"num_ctx {info['ctx']}\ntemperature 1.0",
                    "template": "{{ .Prompt }}",
                    "details": {
                        "parent_model": "",
                        "format": "mlx",
                        "family": "inkling2",
                        "families": ["inkling2"],
                        "parameter_size": "26.4B",
                    },
                    "capabilities": ["completion", "tools", "thinking"] + (["vision"] if info["vision"] else []),
                    "model_info": {"general.architecture": "inkling2_loop", "inkling2.context_length": info["ctx"]},
                },
            )

        if path == "/v1/messages/count_tokens":
            ok, err = await asyncio.to_thread(self.mgr.ensure_engine_ready)
            if not ok:
                return await self._send_error(conn, writer, 503, err)
            msgs, tools = self._convert_anthropic(body_obj)
            payload_b = json.dumps(
                {"messages": msgs, "tools": tools, "reasoning_effort": self._resolve_effort(body_obj, headers, has_tools=bool(tools), messages=msgs)}
            ).encode("utf-8")
            backend = _AsyncBackendStream("127.0.0.1", int(self.mgr.get_config()["engine_port"]))
            try:
                st, rh = await backend.open_and_send(
                    "POST", "/internal/tokenize", body=payload_b, headers={"Content-Type": "application/json"}
                )
                raw = await backend.read_all(rh)
                return await self._send_raw(conn, writer, raw, "application/json; charset=utf-8", code=st)
            except Exception as exc:
                return await self._send_error(conn, writer, 502, str(exc))
            finally:
                backend.close()

        # Generation endpoints: enforce per-tenant quota & concurrency guard
        allowed, quota_msg, retry_s = self.tenant_guard.try_acquire(tenant)
        if not allowed:
            return await self._send_error(
                conn, writer, 429, quota_msg, "rate_limit_error", retry_after=retry_s
            )
        try:
            if path in ("/v1/chat/completions", "/v1/v1/chat/completions"):
                return await self._handle_openai_chat(conn, reader, writer, body_obj, headers, client_ip, tenant)
            if path == "/v1/completions":
                return await self._handle_openai_completions(conn, reader, writer, body_obj, headers, client_ip, tenant)
            if path == "/v1/responses":
                return await self._handle_openai_responses(conn, reader, writer, body_obj, headers, client_ip, tenant)
            if path == "/v1/messages":
                return await self._handle_anthropic_messages(conn, reader, writer, body_obj, headers, client_ip, tenant)
            if path == "/api/chat":
                return await self._handle_ollama_chat(conn, reader, writer, body_obj, headers, client_ip, tenant)
            if path == "/api/generate":
                return await self._handle_ollama_generate(conn, reader, writer, body_obj, headers, client_ip, tenant)
            return await self._send_error(conn, writer, 404, f"Unknown endpoint: {path}")
        finally:
            self.tenant_guard.release(tenant)

    async def _open_stream(
        self,
        conn: h11.Connection,
        writer: asyncio.StreamWriter,
        content_type: str,
        req_origin: str = "",
    ) -> None:
        hdrs = [
            *_cors_headers_list(self.mgr.get_config(), req_origin),
            ("Content-Type", content_type),
            ("Cache-Control", "no-cache"),
            ("Transfer-Encoding", "chunked"),
            ("Connection", "close"),
        ]
        writer.write(conn.send(h11.Response(status_code=200, headers=hdrs)))
        await writer.drain()

    async def _send_stream_bytes(
        self, conn: h11.Connection, writer: asyncio.StreamWriter, data: bytes
    ) -> bool:
        if not data:
            return True
        try:
            writer.write(conn.send(h11.Data(data=data)))
            await writer.drain()
            return True
        except Exception:
            return False

    async def _close_stream(self, conn: h11.Connection, writer: asyncio.StreamWriter) -> None:
        try:
            writer.write(conn.send(h11.EndOfMessage()))
            await writer.drain()
        except Exception:
            pass

    async def _handle_openai_chat(
        self,
        conn: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        client_ip: str,
        tenant: TenantIdentity,
    ) -> bool:
        model_name = str(req.get("model") or MODEL_PRIMARY)
        stream = bool(req.get("stream", False))
        include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
        tools_req = req.get("tools")
        msgs_req = req.get("messages") or []
        effort = self._resolve_effort(req, headers, has_tools=bool(tools_req), messages=msgs_req)
        max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 8192)
        payload = {
            "messages": req.get("messages") or [],
            "max_tokens": max_tokens,
            "temperature": req.get("temperature", 0.7),
            "top_p": req.get("top_p", 0.95),
            "reasoning_effort": effort,
            "tools": tools_req,
            "stop": req.get("stop"),
            "stream": stream,
        }
        cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            code, res = await self._call_engine(
                payload, protocol="openai_chat", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader
            )
            if code != 200:
                return await self._send_error(conn, writer, code if code != 499 else 499, str(res.get("error") or "engine error"))
            msg: dict[str, Any] = {"role": "assistant", "content": res.get("content") or ""}
            if res.get("reasoning"):
                msg["reasoning_content"] = res["reasoning"]
            if res.get("tool_calls"):
                msg["tool_calls"] = res["tool_calls"]
            return await self._send_json(
                conn,
                writer,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": res.get("finish_reason", "stop")}],
                    "usage": {
                        "prompt_tokens": res.get("prompt_tokens", 0),
                        "completion_tokens": res.get("completion_tokens", 0),
                        "total_tokens": res.get("prompt_tokens", 0) + res.get("completion_tokens", 0),
                    },
                    "timings": {
                        "predicted_per_second": res.get("decode_tps", 0.0),
                        "prompt_per_second": res.get("prefill_tps", 0.0),
                        "ttft_ms": res.get("ttft_ms", 0.0),
                    },
                },
            )

        await self._open_stream(conn, writer, "text/event-stream; charset=utf-8")
        tool_idx = 0
        sent_role = False

        async def _sse_obj(obj: dict[str, Any]) -> bool:
            return await self._send_stream_bytes(conn, writer, f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))

        async def _on_ev(ev: dict[str, Any]) -> bool:
            nonlocal tool_idx, sent_role
            et = ev.get("type")
            if et == "progress":
                return await self._send_stream_bytes(conn, writer, b": keepalive\n\n")
            if et == "reasoning":
                delta: dict[str, Any] = {"reasoning_content": ev.get("text", "")}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                return await _sse_obj({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })
            if et == "content":
                delta = {"content": ev.get("text", "")}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                return await _sse_obj({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })
            if et == "tool_call":
                tc = dict(ev["tool_call"])
                tc["index"] = tool_idx
                tool_idx += 1
                delta = {"tool_calls": [tc]}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                return await _sse_obj({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })
            if et == "done":
                u_stats = ev.get("uncertainty_stats")
                usage_obj: dict[str, Any] = {
                    "prompt_tokens": ev.get("prompt_tokens", 0),
                    "completion_tokens": ev.get("completion_tokens", 0),
                    "total_tokens": ev.get("prompt_tokens", 0) + ev.get("completion_tokens", 0),
                }
                if isinstance(u_stats, dict):
                    usage_obj["inkling_k"] = {
                        "base_k": u_stats.get("base_k"),
                        "final_k": u_stats.get("final_k"),
                        "escalations": u_stats.get("escalations", 0),
                    }
                return await _sse_obj({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                    **({"usage": usage_obj} if include_usage else {}),
                })
            return True

        code, res = await self._call_engine(
            payload, protocol="openai_chat", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader, on_event=_on_ev
        )
        if code != 200 and code != 499:
            await _sse_obj({"error": {"message": str(res.get("error") or "engine error"), "type": "server_error"}})
        await self._send_stream_bytes(conn, writer, b"data: [DONE]\n\n")
        await self._close_stream(conn, writer)
        return False

    async def _handle_openai_completions(
        self,
        conn: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        client_ip: str,
        tenant: TenantIdentity,
    ) -> bool:
        raw_p = req.get("prompt") or ""
        prompt = raw_p[0] if isinstance(raw_p, list) and raw_p else str(raw_p)
        mapped = {**req, "messages": [{"role": "user", "content": prompt}]}
        model_name = str(req.get("model") or MODEL_PRIMARY)
        stream = bool(req.get("stream", False))
        payload = {
            "messages": mapped["messages"],
            "max_tokens": int(req.get("max_tokens") or 4096),
            "temperature": req.get("temperature", 0.7),
            "top_p": req.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(mapped, headers, messages=mapped["messages"]),
            "stop": req.get("stop"),
            "stream": stream,
        }
        cid = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        if not stream:
            code, res = await self._call_engine(
                payload, protocol="openai_completions", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader
            )
            if code != 200:
                return await self._send_error(conn, writer, code, str(res.get("error") or "engine error"))
            return await self._send_json(
                conn,
                writer,
                {
                    "id": cid, "object": "text_completion", "created": created, "model": model_name,
                    "choices": [{"text": res.get("content", ""), "index": 0, "finish_reason": res.get("finish_reason", "stop")}],
                    "usage": {
                        "prompt_tokens": res.get("prompt_tokens", 0),
                        "completion_tokens": res.get("completion_tokens", 0),
                        "total_tokens": res.get("prompt_tokens", 0) + res.get("completion_tokens", 0),
                    },
                },
            )

        await self._open_stream(conn, writer, "text/event-stream; charset=utf-8")

        async def _on_ev(ev: dict[str, Any]) -> bool:
            if ev.get("type") == "progress":
                return await self._send_stream_bytes(conn, writer, b": keepalive\n\n")
            if ev.get("type") == "content":
                return await self._send_stream_bytes(
                    conn,
                    writer,
                    f"data: {json.dumps({'id': cid, 'object': 'text_completion', 'created': created, 'model': model_name, 'choices': [{'text': ev.get('text', ''), 'index': 0, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8"),
                )
            if ev.get("type") == "done":
                return await self._send_stream_bytes(
                    conn,
                    writer,
                    f"data: {json.dumps({'id': cid, 'object': 'text_completion', 'created': created, 'model': model_name, 'choices': [{'text': '', 'index': 0, 'finish_reason': ev.get('finish_reason', 'stop')}]}, ensure_ascii=False)}\n\n".encode("utf-8"),
                )
            return True

        code, res = await self._call_engine(
            payload, protocol="openai_completions", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader, on_event=_on_ev
        )
        if code != 200 and code != 499:
            await self._send_stream_bytes(conn, writer, f"data: {json.dumps({'error': {'message': str(res.get('error'))}})}\n\n".encode("utf-8"))
        await self._send_stream_bytes(conn, writer, b"data: [DONE]\n\n")
        await self._close_stream(conn, writer)
        return False

    async def _handle_openai_responses(
        self,
        conn: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        client_ip: str,
        tenant: TenantIdentity,
    ) -> bool:
        msgs: list[dict[str, Any]] = []
        if req.get("instructions"):
            msgs.append({"role": "system", "content": str(req["instructions"])})
        inp = req.get("input")
        if isinstance(inp, str):
            msgs.append({"role": "user", "content": inp})
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, dict):
                    msgs.append({"role": item.get("role") or "user", "content": item.get("content") or ""})
        model_name = str(req.get("model") or MODEL_PRIMARY)
        stream = bool(req.get("stream", False))
        tools_req = req.get("tools")
        payload = {
            "messages": msgs,
            "max_tokens": int(req.get("max_output_tokens") or 8192),
            "temperature": req.get("temperature", 0.7),
            "top_p": req.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(req, headers, has_tools=bool(tools_req), messages=msgs),
            "tools": tools_req,
            "stream": stream,
        }
        rid = f"resp_{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        if not stream:
            code, res = await self._call_engine(
                payload, protocol="openai_responses", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader
            )
            if code != 200:
                return await self._send_error(conn, writer, code, str(res.get("error") or "engine error"))
            text = res.get("content", "")
            return await self._send_json(
                conn,
                writer,
                {
                    "id": rid, "object": "response", "created_at": created, "status": "completed", "model": model_name,
                    "output": [{
                        "id": f"msg_{uuid.uuid4().hex[:12]}",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    }],
                    "output_text": text,
                    "usage": {
                        "input_tokens": res.get("prompt_tokens", 0),
                        "output_tokens": res.get("completion_tokens", 0),
                        "total_tokens": res.get("prompt_tokens", 0) + res.get("completion_tokens", 0),
                    },
                },
            )

        await self._open_stream(conn, writer, "text/event-stream; charset=utf-8")
        await self._send_stream_bytes(
            conn, writer, f"event: response.created\ndata: {json.dumps({'type': 'response.created', 'response': {'id': rid, 'object': 'response', 'status': 'in_progress', 'model': model_name}})}\n\n".encode("utf-8")
        )

        async def _on_ev(ev: dict[str, Any]) -> bool:
            if ev.get("type") == "progress":
                return await self._send_stream_bytes(conn, writer, b": keepalive\n\n")
            if ev.get("type") == "content":
                return await self._send_stream_bytes(
                    conn, writer, f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'delta': ev.get('text', '')}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            if ev.get("type") == "done":
                await self._send_stream_bytes(
                    conn, writer, f"event: response.output_text.done\ndata: {json.dumps({'type': 'response.output_text.done', 'text': ev.get('content', '')}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
                return await self._send_stream_bytes(
                    conn, writer, f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'response': {'id': rid, 'status': 'completed', 'usage': {'input_tokens': ev.get('prompt_tokens', 0), 'output_tokens': ev.get('completion_tokens', 0)}}})}\n\n".encode("utf-8")
                )
            return True

        await self._call_engine(
            payload, protocol="openai_responses", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader, on_event=_on_ev
        )
        await self._close_stream(conn, writer)
        return False

    async def _handle_anthropic_messages(
        self,
        conn: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        client_ip: str,
        tenant: TenantIdentity,
    ) -> bool:
        model_name = str(req.get("model") or MODEL_PRIMARY)
        stream = bool(req.get("stream", False))
        msgs, tools = self._convert_anthropic(req)
        payload = {
            "messages": msgs,
            "max_tokens": int(req.get("max_tokens") or 8192),
            "temperature": req.get("temperature", 0.7),
            "top_p": req.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(req, headers, has_tools=bool(tools), messages=msgs),
            "tools": tools,
            "stop": req.get("stop_sequences"),
            "stream": stream,
        }
        mid = f"msg_{uuid.uuid4().hex[:16]}"
        if not stream:
            code, res = await self._call_engine(
                payload, protocol="anthropic", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader
            )
            if code != 200:
                return await self._send_error(conn, writer, code, str(res.get("error") or "engine error"))
            blocks: list[dict[str, Any]] = []
            if res.get("reasoning"):
                blocks.append({"type": "thinking", "thinking": res["reasoning"]})
            if res.get("content"):
                blocks.append({"type": "text", "text": res["content"]})
            for tc in res.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    inp = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    inp = {}
                blocks.append({"type": "tool_use", "id": tc.get("id"), "name": fn.get("name"), "input": inp})
            if not blocks:
                blocks.append({"type": "text", "text": ""})
            sr = "tool_use" if res.get("tool_calls") else ("max_tokens" if res.get("finish_reason") == "length" else "end_turn")
            return await self._send_json(
                conn,
                writer,
                {
                    "id": mid, "type": "message", "role": "assistant", "model": model_name,
                    "content": blocks, "stop_reason": sr, "stop_sequence": None,
                    "usage": {"input_tokens": res.get("prompt_tokens", 0), "output_tokens": res.get("completion_tokens", 0)},
                },
            )

        await self._open_stream(conn, writer, "text/event-stream; charset=utf-8")

        async def _sse(event: str, data: dict[str, Any]) -> bool:
            return await self._send_stream_bytes(
                conn, writer, f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
            )

        await _sse("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model_name,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }})
        block_idx = -1
        cur_kind = ""

        async def _close_cur() -> bool:
            nonlocal cur_kind
            if cur_kind:
                cur_kind = ""
                return await _sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            return True

        async def _on_ev(ev: dict[str, Any]) -> bool:
            nonlocal block_idx, cur_kind
            et = ev.get("type")
            if et == "progress":
                return await self._send_stream_bytes(conn, writer, b": keepalive\n\n")
            if et == "reasoning":
                if cur_kind != "thinking":
                    if not await _close_cur():
                        return False
                    block_idx += 1
                    cur_kind = "thinking"
                    if not await _sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}}):
                        return False
                return await _sse("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": ev.get("text", "")}})
            if et == "content":
                if cur_kind != "text":
                    if not await _close_cur():
                        return False
                    block_idx += 1
                    cur_kind = "text"
                    if not await _sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}}):
                        return False
                return await _sse("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": ev.get("text", "")}})
            if et == "tool_call":
                if not await _close_cur():
                    return False
                tc = ev["tool_call"]
                fn = tc.get("function") or {}
                block_idx += 1
                if not await _sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "tool_use", "id": tc.get("id"), "name": fn.get("name"), "input": {}}}):
                    return False
                if not await _sse("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "input_json_delta", "partial_json": fn.get("arguments") or "{}"}}):
                    return False
                return await _sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            if et == "done":
                await _close_cur()
                sr = "tool_use" if ev.get("tool_calls") else ("max_tokens" if ev.get("finish_reason") == "length" else "end_turn")
                if not await _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": sr, "stop_sequence": None}, "usage": {"output_tokens": ev.get("completion_tokens", 0), "input_tokens": ev.get("prompt_tokens", 0)}}):
                    return False
                return await _sse("message_stop", {"type": "message_stop"})
            return True

        await self._call_engine(
            payload, protocol="anthropic", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader, on_event=_on_ev
        )
        await self._close_stream(conn, writer)
        return False

    async def _handle_ollama_chat(
        self,
        conn: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        client_ip: str,
        tenant: TenantIdentity,
    ) -> bool:
        model_name = str(req.get("model") or "inkling-2-mini:latest")
        stream = bool(req.get("stream", True))
        opts = req.get("options") if isinstance(req.get("options"), dict) else {}
        tools_req = req.get("tools")
        payload = {
            "messages": req.get("messages") or [],
            "max_tokens": int(opts.get("num_predict") or 8192),
            "temperature": opts.get("temperature", 0.7),
            "top_p": opts.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(req, headers, has_tools=bool(tools_req), messages=req.get("messages") or []),
            "tools": tools_req,
            "stop": opts.get("stop"),
            "stream": stream,
        }
        if not stream:
            code, res = await self._call_engine(
                payload, protocol="ollama_chat", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader
            )
            if code != 200:
                return await self._send_error(conn, writer, code, str(res.get("error") or "engine error"))
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return await self._send_json(
                conn,
                writer,
                {
                    "model": model_name, "created_at": now_iso, "done": True, "done_reason": res.get("finish_reason", "stop"),
                    "message": {
                        "role": "assistant", "content": res.get("content", ""),
                        **({"thinking": res["reasoning"]} if res.get("reasoning") else {}),
                        **({"tool_calls": res["tool_calls"]} if res.get("tool_calls") else {}),
                    },
                    "prompt_eval_count": res.get("prompt_tokens", 0),
                    "eval_count": res.get("completion_tokens", 0),
                    "eval_duration": int(float(res.get("decode_time_s", 0.0)) * 1e9),
                },
            )

        await self._open_stream(conn, writer, "application/x-ndjson; charset=utf-8")

        async def _on_ev(ev: dict[str, Any]) -> bool:
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            et = ev.get("type")
            if et == "content":
                line = json.dumps({"model": model_name, "created_at": now_iso, "message": {"role": "assistant", "content": ev.get("text", "")}, "done": False}, ensure_ascii=False) + "\n"
                return await self._send_stream_bytes(conn, writer, line.encode("utf-8"))
            if et == "reasoning":
                line = json.dumps({"model": model_name, "created_at": now_iso, "message": {"role": "assistant", "content": "", "thinking": ev.get("text", "")}, "done": False}, ensure_ascii=False) + "\n"
                return await self._send_stream_bytes(conn, writer, line.encode("utf-8"))
            if et == "done":
                line = json.dumps({
                    "model": model_name, "created_at": now_iso, "message": {"role": "assistant", "content": ""}, "done": True,
                    "done_reason": ev.get("finish_reason", "stop"),
                    "prompt_eval_count": ev.get("prompt_tokens", 0), "eval_count": ev.get("completion_tokens", 0),
                }, ensure_ascii=False) + "\n"
                return await self._send_stream_bytes(conn, writer, line.encode("utf-8"))
            return True

        await self._call_engine(
            payload, protocol="ollama_chat", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader, on_event=_on_ev
        )
        await self._close_stream(conn, writer)
        return False

    async def _handle_ollama_generate(
        self,
        conn: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        req: dict[str, Any],
        headers: list[tuple[bytes, bytes]],
        client_ip: str,
        tenant: TenantIdentity,
    ) -> bool:
        mapped = {**req, "messages": [{"role": "user", "content": str(req.get("prompt") or "")}]}
        model_name = str(req.get("model") or "inkling-2-mini:latest")
        stream = bool(req.get("stream", True))
        opts = req.get("options") if isinstance(req.get("options"), dict) else {}
        payload = {
            "messages": mapped["messages"],
            "max_tokens": int(opts.get("num_predict") or 8192),
            "temperature": opts.get("temperature", 0.7),
            "top_p": opts.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(mapped, headers, messages=mapped["messages"]),
            "stop": opts.get("stop"),
            "stream": stream,
        }
        if not stream:
            code, res = await self._call_engine(
                payload, protocol="ollama_generate", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader
            )
            if code != 200:
                return await self._send_error(conn, writer, code, str(res.get("error") or "engine error"))
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return await self._send_json(
                conn,
                writer,
                {
                    "model": model_name, "created_at": now_iso, "response": res.get("content", ""), "done": True,
                    "prompt_eval_count": res.get("prompt_tokens", 0), "eval_count": res.get("completion_tokens", 0),
                },
            )

        await self._open_stream(conn, writer, "application/x-ndjson; charset=utf-8")

        async def _on_ev(ev: dict[str, Any]) -> bool:
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if ev.get("type") == "content":
                return await self._send_stream_bytes(conn, writer, (json.dumps({"model": model_name, "created_at": now_iso, "response": ev.get("text", ""), "done": False}, ensure_ascii=False) + "\n").encode("utf-8"))
            if ev.get("type") == "done":
                return await self._send_stream_bytes(conn, writer, (json.dumps({"model": model_name, "created_at": now_iso, "response": "", "done": True, "prompt_eval_count": ev.get("prompt_tokens", 0), "eval_count": ev.get("completion_tokens", 0)}, ensure_ascii=False) + "\n").encode("utf-8"))
            return True

        await self._call_engine(
            payload, protocol="ollama_generate", model_name=model_name, client_ip=client_ip, tenant=tenant, client_reader=reader, on_event=_on_ev
        )
        await self._close_stream(conn, writer)
        return False
