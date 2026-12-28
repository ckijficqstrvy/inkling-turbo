"""Unit and HTTP integration tests for Inkling Turbo dialect, Agent/Magpie gateway, and observability."""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from inkling_turbo.dialect import (
    InklingChannelParser,
    SUPPORTED_REASONING_LEVELS,
    extract_request_thinking,
    normalize_thinking_level,
    sanitize_messages_for_template,
)
from inkling_turbo.gateway import (
    ControlDaemonState,
    _BackendConnPool,
    _ControlHTTPHandler,
    _GatewayHTTPHandler,
)


def test_channel_parser_thinking_and_split_tool_calls() -> None:
    parser = InklingChannelParser(initial_state="header")
    chunks = [
        "<|content_th",
        "inking|>Step 1 reasoning",
        "<|end_mess",
        "age|><|message_model|><|content_text|>Hello!",
        "<|end_message|><|message_model|>search<|content_inv",
        'oke_tool_json|>{"name":"search","args":{"q":"taipei"}}<|end_message|><|content_model_end_sampling|>',
    ]
    events = []
    for ch in chunks:
        events.extend(parser.feed(ch))
    events.extend(parser.finish())

    reasoning = "".join(v for k, v in events if k == "reasoning")
    content = "".join(v for k, v in events if k == "content")
    tools = [v for k, v in events if k == "tool_call"]

    assert reasoning == "Step 1 reasoning"
    assert content == "Hello!"
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "search"
    assert json.loads(tools[0]["function"]["arguments"]) == {"q": "taipei"}


def test_sanitize_messages_ssrf_and_tool_args_canonicalization() -> None:
    msgs = [
        {"role": "developer", "content": "Be concise."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": '{"x": 42}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "42"},
    ]
    clean = sanitize_messages_for_template(msgs)
    assert clean[0]["role"] == "system"
    assert isinstance(clean[1]["tool_calls"][0]["function"]["arguments"], dict)
    assert clean[1]["tool_calls"][0]["function"]["arguments"] == {"x": 42}

    # Verify jinja rendering accepts parsed tool args and tools declaration
    tmpl = Path("models/VisualInference--Inkling-2-Mini-MLX-3bit/chat_template.jinja")
    if tmpl.is_file():
        from inkling_turbo.generate import render_chat_prompt

        rendered = render_chat_prompt(
            tmpl.read_text(encoding="utf-8"),
            clean,
            reasoning_effort="low",
            tools=[{"type": "function", "function": {"name": "calc", "description": "math", "parameters": {}}}],
        )
        assert "Thinking effort level: 0.2" in rendered
        assert "tool_declare" in rendered
        assert rendered.endswith("<|message_model|>")

    # SSRF non-base64 image URLs must be rejected
    bad = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest"}}]}]
    try:
        sanitize_messages_for_template(bad)
        raise AssertionError("Expected SSRF rejection")
    except ValueError as exc:
        assert "base64" in str(exc)


def test_thinking_normalization_across_protocols() -> None:
    assert normalize_thinking_level("disabled") == "none"
    assert normalize_thinking_level(True) == "high"
    assert extract_request_thinking({"extra_body": {"reasoning_effort": "medium"}})[0] == "medium"
    assert extract_request_thinking({"think": False})[0] == "none"
    assert extract_request_thinking({"thinking": {"type": "enabled", "budget_tokens": 3000}})[0] == "medium"
    assert extract_request_thinking({}, header_effort="xhigh")[0] == "xhigh"
    assert len(SUPPORTED_REASONING_LEVELS) == 7


class _MockEngineHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    last_payload: dict[str, Any] = {}

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            return self._send_json(200, {
                "status": "ok", "service": "inkling-turbo", "loaded": True, "busy": False,
                "current_phase": "idle", "active_metal_gib": 10.5, "peak_metal_gib": 11.2,
                "weights_gib": 9.8, "draft_gib": 0.4,
                "stats": {"total_requests": 1, "last_decode_tps": 42.5, "avg_mean_accept_len": 3.4},
            })
        if self.path == "/metrics":
            raw = b"inkling_engine_loaded 1\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self._send_json(404, {})

    def do_POST(self) -> None:
        if self.path == "/internal/cache/clear":
            return self._send_json(200, {"ok": True, "cleared": 2})
        ln = int(self.headers.get("Content-Length") or "0")
        req = json.loads(self.rfile.read(ln).decode("utf-8"))
        _MockEngineHandler.last_payload = req
        if self.path == "/internal/tokenize":
            return self._send_json(200, {"input_tokens": 17})

        msgs = req.get("messages") or []
        if len(msgs) > 10:
            return self._send_json(400, {"error": "context_length_exceeded: prompt too long"})
        for m in msgs:
            c = m.get("content")
            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in ("image", "input_image", "image_url") for p in c):
                return self._send_json(400, {"error": "vision_disabled: 引擎目前未啟用視覺模組"})

        done = {
            "type": "done",
            "finish_reason": "stop",
            "reasoning": "thought trace" if req.get("reasoning_effort") != "none" else "",
            "content": "繁中回覆 OK",
            "tool_calls": [],
            "prompt_tokens": 12,
            "cached_prompt_tokens": 8,
            "completion_tokens": 6,
            "prefill_time_s": 0.02,
            "decode_time_s": 0.12,
            "ttft_ms": 20.0,
            "prefill_tps": 600.0,
            "decode_tps": 50.0,
            "spec_stats": {"mean_accept_len": 3.5, "accept_rate": 0.72},
        }
        if not req.get("stream"):
            return self._send_json(200, done)

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        lines = [{"type": "progress", "prefilled": 8, "total": 12}]
        if done["reasoning"]:
            lines.append({"type": "reasoning", "text": done["reasoning"]})
        lines.append({"type": "content", "text": "繁中"})
        lines.append({"type": "content", "text": "回覆 OK"})
        lines.append(done)
        for obj in lines:
            b = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            self.wfile.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def _http_call(port: int, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    hdrs = dict(headers or {})
    raw = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
        hdrs["Content-Length"] = str(len(raw))
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    txt = resp.read().decode("utf-8")
    conn.close()
    return resp.status, txt


def test_gateway_four_protocols_magpie_auth_and_observability(tmp_path: Path) -> None:
    mock_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockEngineHandler)
    mock_port = mock_srv.server_address[1]
    t_mock = threading.Thread(target=mock_srv.serve_forever, daemon=True)
    t_mock.start()

    ctrl = ControlDaemonState(root_dir=tmp_path, control_port=0)
    ctrl.save_config({
        "engine_port": mock_port,
        "bind_host": "127.0.0.1",
        "gateway_port": 0,
        "max_context": 65536,
        "api_key": "secret-token",
    })
    # Pick ephemeral port cleanly for gateway and control
    gw_sock = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    gw_port = gw_sock.server_address[1]
    gw_sock.server_close()
    ctrl.save_config({"gateway_port": gw_port})

    res = ctrl.gateway.start()
    assert res["ok"] is True

    class CtrlHandler(_ControlHTTPHandler):
        pass

    CtrlHandler.ctrl = ctrl
    ctrl_srv = ThreadingHTTPServer(("127.0.0.1", 0), CtrlHandler)
    ctrl_port = ctrl_srv.server_address[1]
    t_ctrl = threading.Thread(target=ctrl_srv.serve_forever, daemon=True)
    t_ctrl.start()

    try:
        # 1. Auth enforcement
        st, _ = _http_call(gw_port, "GET", "/v1/models")
        assert st == 401

        auth_h = {"Authorization": "Bearer secret-token"}
        # 2. Magpie / OpenAI / LM Studio / Props (vision defaults False)
        st, txt = _http_call(gw_port, "GET", "/v1/models", headers=auth_h)
        assert st == 200
        models = json.loads(txt)["data"]
        assert len(models) == 1
        assert models[0]["id"] == "inkling-2-mini-turbo"
        assert models[0]["context_length"] == 65536
        assert models[0]["capabilities"]["vision"] is False
        assert models[0]["architecture"]["input_modalities"] == ["text"]
        assert len(models[0]["supported_reasoning_levels"]) == 7

        st, txt = _http_call(gw_port, "GET", "/props", headers=auth_h)
        assert st == 200 and json.loads(txt)["default_generation_settings"]["n_ctx"] == 65536
        assert json.loads(txt)["modalities"]["vision"] is False

        # Dynamic vision toggle reflected in model catalogs
        ctrl.save_config({"vision": True})
        st, txt = _http_call(gw_port, "GET", "/v1/models", headers=auth_h)
        assert st == 200
        vmodels = json.loads(txt)["data"]
        assert vmodels[0]["capabilities"]["vision"] is True
        assert vmodels[0]["architecture"]["input_modalities"] == ["text", "image"]
        st, txt = _http_call(gw_port, "GET", "/api/v0/models", headers=auth_h)
        assert st == 200 and "vision" in json.loads(txt)["data"][0]["capabilities"]
        ctrl.save_config({"vision": False})

        # 3. OpenAI non-stream + stream SSE
        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {"model": "inkling-2-mini-turbo", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"},
            headers=auth_h,
        )
        assert st == 200
        j = json.loads(txt)
        assert j["choices"][0]["message"]["content"] == "繁中回覆 OK"
        assert j["choices"][0]["message"]["reasoning_content"] == "thought trace"

        # Tool-calling request with effort=none auto-upgrades to low
        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "inkling-2-mini-turbo",
                "messages": [{"role": "user", "content": "check"}],
                "reasoning_effort": "none",
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            },
            headers=auth_h,
        )
        assert st == 200
        assert ctrl.gateway.recent_requests[0]["reasoning_effort"] == "low"

        # Auto reasoning effort routes simple plain chat to none, math/proof to high, tools floor to low
        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {"model": "inkling-2-mini-turbo", "messages": [{"role": "user", "content": "你好"}], "reasoning_effort": "auto"},
            headers=auth_h,
        )
        assert st == 200
        assert ctrl.gateway.recent_requests[0]["reasoning_effort"] == "none"

        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "inkling-2-mini-turbo",
                "messages": [{"role": "user", "content": "請嚴格證明 12 顆球天平最少稱幾次？"}],
                "reasoning_effort": "auto",
            },
            headers=auth_h,
        )
        assert st == 200
        assert ctrl.gateway.recent_requests[0]["reasoning_effort"] == "high"

        # Multi-turn follow-up on the exact same conversation stays sticky at high (preserves KV cache)
        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "inkling-2-mini-turbo",
                "messages": [
                    {"role": "user", "content": "請嚴格證明 12 顆球天平最少稱幾次？"},
                    {"role": "assistant", "content": "繁中回覆 OK"},
                    {"role": "user", "content": "謝謝"},
                ],
                "reasoning_effort": "auto",
            },
            headers=auth_h,
        )
        assert st == 200
        assert ctrl.gateway.recent_requests[0]["reasoning_effort"] == "high"

        # Brand-new unrelated chat saying "謝謝" must NOT inherit sticky effort
        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "inkling-2-mini-turbo",
                "messages": [{"role": "user", "content": "謝謝"}],
                "reasoning_effort": "auto",
            },
            headers=auth_h,
        )
        assert st == 200
        assert ctrl.gateway.recent_requests[0]["reasoning_effort"] == "none"

        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "inkling-2-mini-turbo",
                "messages": [{"role": "user", "content": "你好"}],
                "reasoning_effort": "auto",
                "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            },
            headers=auth_h,
        )
        assert st == 200
        assert ctrl.gateway.recent_requests[0]["reasoning_effort"] == "low"

        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/chat/completions",
            {"model": "inkling-2-mini-turbo", "messages": [{"role": "user", "content": "hi"}], "stream": True, "stream_options": {"include_usage": True}},
            headers=auth_h,
        )
        assert st == 200 and "data: [DONE]" in txt and '"completion_tokens": 6' in txt
        assert ": keepalive" in txt

        # 3b. OpenAI /v1/completions, /v1/responses, LM Studio /api/v0/models, context overflow 400
        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/completions",
            {"model": "inkling-2-mini-turbo", "prompt": "hi"},
            headers=auth_h,
        )
        assert st == 200 and json.loads(txt)["choices"][0]["text"] == "繁中回覆 OK"

        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/responses",
            {"model": "inkling-2-mini-turbo", "input": "hi"},
            headers=auth_h,
        )
        assert st == 200 and json.loads(txt)["output_text"] == "繁中回覆 OK"

        st, txt = _http_call(gw_port, "GET", "/api/v0/models", headers=auth_h)
        assert st == 200 and json.loads(txt)["data"][0]["max_context_length"] == 65536

        too_many = [{"role": "user", "content": "hi"}] * 12
        st, _ = _http_call(gw_port, "POST", "/v1/chat/completions", {"model": "inkling", "messages": too_many}, headers=auth_h)
        assert st == 400

        img_req = {
            "model": "inkling-2-mini-turbo",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}, {"type": "text", "text": "hi"}]}],
        }
        st, txt = _http_call(gw_port, "POST", "/v1/chat/completions", img_req, headers=auth_h)
        assert st == 400 and "vision_disabled" in txt

        # 4. Anthropic /v1/messages + count_tokens
        st, txt = _http_call(
            gw_port,
            "POST",
            "/v1/messages",
            {"model": "inkling", "system": "sys", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": 1000}},
            headers={"x-api-key": "secret-token"},
        )
        assert st == 200 and json.loads(txt)["stop_reason"] == "end_turn"
        st, txt = _http_call(gw_port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}]}, headers={"x-api-key": "secret-token"})
        assert st == 200 and json.loads(txt)["input_tokens"] == 17

        # 5. Ollama /api/tags, /api/chat
        st, txt = _http_call(gw_port, "GET", "/api/tags", headers=auth_h)
        tags_models = json.loads(txt)["models"]
        assert st == 200 and len(tags_models) == 1 and tags_models[0]["name"] == "inkling-2-mini:latest"
        st, txt = _http_call(gw_port, "POST", "/api/chat", {"model": "inkling-2-mini:latest", "messages": [{"role": "user", "content": "hi"}], "stream": False}, headers=auth_h)
        assert st == 200 and json.loads(txt)["done"] is True

        # 6. Prometheus & Observability Control API (token-protected)
        st, txt = _http_call(gw_port, "GET", "/metrics")
        assert st == 200 and "inkling_gateway_up 1" in txt

        # Control ping is public; status/requests/POST require per-launch Bearer token
        st, txt = _http_call(ctrl_port, "GET", "/api/ping")
        assert st == 200 and json.loads(txt)["ok"] is True
        st, _ = _http_call(ctrl_port, "GET", "/api/status")
        assert st == 401

        ctrl_auth = {"Authorization": f"Bearer {ctrl.control_token}"}
        ctrl_post = {"X-Inkling-GUI": "1", **ctrl_auth}

        ctrl.write_state_file()
        assert (ctrl.state_file.stat().st_mode & 0o077) == 0
        assert json.loads(ctrl.state_file.read_text(encoding="utf-8"))["control_token"] == ctrl.control_token

        st, txt = _http_call(ctrl_port, "GET", "/api/status", headers=ctrl_auth)
        assert st == 200 and json.loads(txt)["config"]["max_context"] == 65536
        st, txt = _http_call(ctrl_port, "GET", "/api/requests", headers=ctrl_auth)
        assert st == 200
        reqs_json = json.loads(txt)["requests"]
        assert len(reqs_json) >= 4
        assert any(r.get("cached_prompt_tokens") == 8 for r in reqs_json)

        st, txt = _http_call(ctrl_port, "POST", "/api/cache/clear", {}, headers=ctrl_post)
        assert st == 200 and json.loads(txt).get("ok") is True

        # Control CSRF & auth defense: missing X-Inkling-GUI -> 403; missing Bearer token -> 401
        st, _ = _http_call(ctrl_port, "POST", "/api/config", {"max_context": 16384}, headers=ctrl_auth)
        assert st == 403
        st, _ = _http_call(ctrl_port, "POST", "/api/config", {"max_context": 16384}, headers={"X-Inkling-GUI": "1"})
        assert st == 401
        st, txt = _http_call(ctrl_port, "POST", "/api/config", {"max_context": 16384}, headers=ctrl_post)
        assert st == 200 and json.loads(txt)["config"]["max_context"] == 16384

        # CORS hardening: authenticated gateway emits CORS; unauthenticated omits ACAO by default
        conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5.0)
        conn.request("OPTIONS", "/v1/models", headers={"Origin": "https://evil.example"})
        r_auth_cors = conn.getresponse()
        r_auth_cors.read()
        assert r_auth_cors.getheader("Access-Control-Allow-Origin") == "*"
        conn.close()

        ctrl.save_config({"api_key": "", "api_keys": [], "cors_allowed_origins": []})
        conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5.0)
        conn.request("OPTIONS", "/v1/models", headers={"Origin": "https://evil.example"})
        r_noauth_cors = conn.getresponse()
        r_noauth_cors.read()
        assert r_noauth_cors.getheader("Access-Control-Allow-Origin") is None
        conn.close()

        # 7. Real chat_template rendering with sanitized Ollama-style images
        clean_ol = sanitize_messages_for_template(
            [{"role": "user", "content": "看圖", "images": ["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="]}]
        )
        tmpl = Path("models/VisualInference--Inkling-2-Mini-MLX-3bit/chat_template.jinja")
        if tmpl.is_file():
            from inkling_turbo.generate import render_chat_prompt

            rendered_img = render_chat_prompt(tmpl.read_text(encoding="utf-8"), clean_ol, reasoning_effort="none")
            assert "<|content_image|><|unused_200054|><|end_message|>" in rendered_img
    finally:
        ctrl.gateway.stop()
        ctrl.pool.close_all()
        ctrl_srv.shutdown()
        ctrl_srv.server_close()
        mock_srv.shutdown()
        mock_srv.server_close()
