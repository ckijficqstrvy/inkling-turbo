# SPDX-License-Identifier: Apache-2.0
"""Lightweight MCP 2.0 (2026-07-28 Stateless Core) + Legacy (2025-11-25) Plugin Client for macOS/POSIX.

Pure Python stdlib, zero external dependencies:
- Streamable HTTP (JSON or SSE `text/event-stream` response decoding)
- POSIX Stdio (local subprocess JSON-RPC with isolated env injection & timeout)
- Secret persistence in `0600` chmod-locked `config/mcp-plugins.json` (never exposed to LLM prompts)
- Preserves tool annotations (`readOnlyHint`, `destructiveHint`, `openWorldHint`) for Safety Boundary
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .security import harden_secret_file_posix, redact_secrets

MCP_SPEC_LATEST = "2025-11-25"
MCP_SPEC_LEGACY = "2025-03-26"
CLIENT_INFO = {"name": "Inkling-Turbo-Agent", "version": "2.0.0"}


def _build_augmented_env(extra_env: dict[str, Any] | None = None) -> dict[str, str]:
    """Ensure macOS GUI-launched daemon can find Homebrew/Node/local CLI binaries (npx, uvx, node, etc.)."""
    env = dict(os.environ)
    existing = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    home = Path.home()
    candidates = [
        "/opt/homebrew/bin",
        "/opt/homebrew/sbin",
        "/usr/local/bin",
        str(home / ".local" / "bin"),
        str(home / ".volta" / "bin"),
        str(home / ".bun" / "bin"),
        str(home / ".cargo" / "bin"),
    ]
    nvm_dir = home / ".nvm" / "versions" / "node"
    try:
        if nvm_dir.is_dir():
            for vdir in sorted(nvm_dir.iterdir(), reverse=True):
                bdir = vdir / "bin"
                if bdir.is_dir():
                    candidates.append(str(bdir))
                    break
    except OSError:
        pass
    merged: list[str] = []
    for p in existing + candidates:
        if not p or p in merged:
            continue
        try:
            if Path(p).is_dir():
                merged.append(p)
        except OSError:
            continue
    env["PATH"] = os.pathsep.join(merged) if merged else env.get("PATH", "/usr/bin:/bin")
    if isinstance(extra_env, dict):
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env

MCP_TEMPLATES: dict[str, dict[str, Any]] = {
    "inkling_builtin": {
        "id": "inkling_builtin",
        "name": "Inkling 內建套件 (紅隊壓測 + 框選截圖 MCP)",
        "enabled": False,
        "transport": "stdio",
        "url": "",
        "api_key": "",
        "api_key_header": "",
        "api_key_prefix": "",
        "api_key_query_param": "",
        "api_key_env": "",
        "command": sys.executable,
        "args": ["-m", "inkling_turbo.agent.builtin_mcp"],
        "env": {},
        "timeout_s": 30,
        "notes": "本機原生 Stdio MCP：提供紅隊 6 向量安全壓測與 macOS 互動框選截圖工具（開啟即連線）",
    },
    "filesystem": {
        "id": "filesystem",
        "name": "Local Filesystem (Stdio MCP)",
        "enabled": False,
        "transport": "stdio",
        "url": "",
        "api_key": "",
        "api_key_header": "",
        "api_key_prefix": "",
        "api_key_query_param": "",
        "api_key_env": "",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
        "env": {},
        "timeout_s": 25,
        "notes": "官方 Stdio 檔案系統 MCP 範例（預設停用，0 Token 消耗）",
    },
    "exa": {
        "id": "exa",
        "name": "Exa Web Search (Streamable HTTP)",
        "enabled": False,
        "transport": "streamable_http",
        "url": "https://mcp.exa.ai/mcp",
        "api_key": "",
        "api_key_header": "x-api-key",
        "api_key_prefix": "",
        "api_key_query_param": "exaApiKey",
        "api_key_env": "",
        "command": "",
        "args": [],
        "env": {},
        "timeout_s": 25,
        "notes": "語意搜尋與技術文件檢索（填入 Exa API Key 即可啟用）",
    },
    "tavily": {
        "id": "tavily",
        "name": "Tavily AI Search (Streamable HTTP)",
        "enabled": False,
        "transport": "streamable_http",
        "url": "https://mcp.tavily.com/mcp/",
        "api_key": "",
        "api_key_header": "Authorization",
        "api_key_prefix": "Bearer ",
        "api_key_query_param": "tavilyApiKey",
        "api_key_env": "",
        "command": "",
        "args": [],
        "env": {},
        "timeout_s": 25,
        "notes": "專為 AI Agent 設計的即時網路搜尋與摘要",
    },
}


def _sanitize_ident(s: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(s or "").strip())
    return out.strip("_")[:40] or "plugin"


def make_mcp_meta(protocol_version: str = MCP_SPEC_LATEST) -> dict[str, Any]:
    return {
        "io.modelcontextprotocol/protocolVersion": protocol_version,
        "io.modelcontextprotocol/clientInfo": dict(CLIENT_INFO),
        "io.modelcontextprotocol/clientCapabilities": {},
    }


def _parse_sse_jsonrpc(raw_text: str) -> dict[str, Any]:
    """Extract the last JSON-RPC message payload from a Streamable HTTP text/event-stream response."""
    last_obj: dict[str, Any] | None = None
    data_buf: list[str] = []
    for line in raw_text.splitlines():
        if line.startswith("data:"):
            data_buf.append(line[5:].lstrip())
        elif not line.strip() and data_buf:
            payload = "\n".join(data_buf).strip()
            data_buf = []
            if payload and payload != "[DONE]":
                try:
                    obj = json.loads(payload)
                    if isinstance(obj, dict):
                        last_obj = obj
                except Exception:
                    pass
    if data_buf:
        payload = "\n".join(data_buf).strip()
        if payload and payload != "[DONE]":
            try:
                obj = json.loads(payload)
                if isinstance(obj, dict):
                    last_obj = obj
            except Exception:
                pass
    return last_obj or {}


class _HttpOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Restricts MCP Streamable HTTP redirects strictly to http/https schemes."""

    def __init__(self, max_redirects: int = 5) -> None:
        super().__init__()
        self.max_redirects = max(0, int(max_redirects))
        self._hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        self._hops += 1
        if self._hops > self.max_redirects:
            raise RuntimeError(f"MCP HTTP 轉址次數超過上限 ({self.max_redirects})")
        resolved = urllib.parse.urljoin(req.full_url, str(newurl or "").strip())
        scheme = urllib.parse.urlparse(resolved).scheme.lower()
        if scheme not in ("http", "https"):
            raise RuntimeError(f"MCP HTTP 拒絕非 http/https 轉址協定：{scheme}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


class MCPServerClient:
    """Single MCP server connection supporting Streamable HTTP and POSIX Stdio JSON-RPC."""

    def __init__(self, cfg: dict[str, Any], cwd: Path | None = None) -> None:
        self.cfg = dict(cfg)
        self.cwd = cwd
        self.id = _sanitize_ident(cfg.get("id") or cfg.get("name") or "mcp")
        self.name = str(cfg.get("name") or self.id)
        self.transport = str(cfg.get("transport") or "streamable_http").strip().lower()
        self.timeout_s = max(3, min(120, int(cfg.get("timeout_s") or 25)))
        self.protocol_version = MCP_SPEC_LATEST
        self.session_id: str | None = None
        self.tools: list[dict[str, Any]] = []
        self.last_error: str = ""
        self.connected: bool = False
        self._proc: subprocess.Popen[str] | None = None
        self._stdio_lock = threading.Lock()
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _rpc_http(self, method: str, params: dict[str, Any] | None = None, *, is_notification: bool = False) -> dict[str, Any]:
        url = str(self.cfg.get("url") or "").strip()
        if not url:
            raise RuntimeError("MCP Streamable HTTP 缺少 URL")
        scheme = urllib.parse.urlparse(url).scheme.lower()
        if scheme not in ("http", "https"):
            raise RuntimeError(f"MCP Streamable HTTP 僅允許 http/https，拒絕協定：{scheme}")
        api_key = str(self.cfg.get("api_key") or "").strip()
        qparam = str(self.cfg.get("api_key_query_param") or "").strip()
        if api_key and qparam:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{urllib.parse.urlencode({qparam: api_key})}"

        body_obj: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not is_notification:
            body_obj["id"] = str(uuid.uuid4())
        if params is not None:
            body_obj["params"] = dict(params)

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "InklingTurboAgent/2.0 (MCP Client; macOS)",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
            headers["MCP-Protocol-Version"] = self.protocol_version
        hdr_name = str(self.cfg.get("api_key_header") or "").strip()
        if api_key and hdr_name:
            prefix = str(self.cfg.get("api_key_prefix") or "")
            headers[hdr_name] = f"{prefix}{api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(body_obj).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = urllib.request.build_opener(_HttpOnlyRedirectHandler(max_redirects=5))
        try:
            with opener.open(req, timeout=self.timeout_s) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self.session_id = sid
                raw = resp.read().decode("utf-8", errors="replace")
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                if is_notification or not raw.strip():
                    return {}
                if "text/event-stream" in ctype or raw.lstrip().startswith("event:") or raw.lstrip().startswith("data:"):
                    return _parse_sse_jsonrpc(raw)
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_detail = ""
            try:
                err_detail = exc.read().decode("utf-8", errors="replace").strip()[:240]
            except Exception:
                pass
            if is_notification and exc.code in (202, 204, 405):
                return {}
            msg = f"HTTP {exc.code} {exc.reason}"
            if err_detail:
                msg = f"{msg} — {err_detail}"
            raise RuntimeError(msg) from exc

    def _ensure_stdio_proc(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        cmd = str(self.cfg.get("command") or "").strip()
        if not cmd:
            raise RuntimeError("MCP Stdio 缺少 command")
        env = _build_augmented_env(self.cfg.get("env") if isinstance(self.cfg.get("env"), dict) else None)
        api_key = str(self.cfg.get("api_key") or "").strip()
        api_key_env = str(self.cfg.get("api_key_env") or "").strip()
        if api_key and api_key_env:
            env[api_key_env] = api_key
        resolved_cmd = shutil.which(cmd, path=env.get("PATH")) or cmd
        args = self.cfg.get("args")
        argv = [resolved_cmd] + ([str(a) for a in args] if isinstance(args, list) else [])
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.cwd) if self.cwd else None,
            env=env,
        )
        return self._proc

    def _rpc_stdio(self, method: str, params: dict[str, Any] | None = None, *, is_notification: bool = False) -> dict[str, Any]:
        with self._stdio_lock:
            proc = self._ensure_stdio_proc()
            assert proc.stdin is not None and proc.stdout is not None
            req_id = None if is_notification else self._next_id()
            body_obj: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if req_id is not None:
                body_obj["id"] = req_id
            if params is not None:
                body_obj["params"] = params
            proc.stdin.write(json.dumps(body_obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            if is_notification:
                return {}
            deadline = time.monotonic() + self.timeout_s
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    err_txt = ""
                    if proc.stderr is not None and proc.poll() is not None:
                        err_txt = proc.stderr.read()[:300]
                    raise RuntimeError(f"MCP Stdio 子行程已結束：{err_txt or 'EOF'}")
                s = line.strip()
                if not s:
                    continue
                try:
                    msg = json.loads(s)
                except Exception:
                    continue
                if isinstance(msg, dict) and msg.get("id") == req_id:
                    return msg
            raise TimeoutError(f"MCP Stdio 回應逾時 ({self.timeout_s}s)")

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, is_notification: bool = False) -> dict[str, Any]:
        if self.transport == "stdio":
            return self._rpc_stdio(method, params, is_notification=is_notification)
        return self._rpc_http(method, params, is_notification=is_notification)

    def connect_and_discover(self) -> tuple[bool, str]:
        """Standard MCP handshake (initialize -> notifications/initialized -> tools/list)."""
        try:
            self.session_id = None
            self.protocol_version = MCP_SPEC_LEGACY
            init_res = self._rpc(
                "initialize",
                {"protocolVersion": MCP_SPEC_LEGACY, "capabilities": {}, "clientInfo": dict(CLIENT_INFO)},
            )
            if isinstance(init_res, dict) and "error" in init_res:
                raise RuntimeError(str(init_res["error"]))
            srv_ver = (init_res.get("result") or {}).get("protocolVersion") if isinstance(init_res, dict) else None
            if isinstance(srv_ver, str) and srv_ver.strip():
                self.protocol_version = srv_ver.strip()
            try:
                self._rpc("notifications/initialized", {}, is_notification=True)
            except Exception:
                # Some stateless Streamable HTTP endpoints omit notifications/initialized
                pass

            res = self._rpc("tools/list", {})
            if isinstance(res, dict) and "error" in res:
                raise RuntimeError(str(res["error"]))
            raw_tools = (res.get("result") or {}).get("tools") if isinstance(res, dict) else []
            self.tools = [t for t in (raw_tools or []) if isinstance(t, dict) and t.get("name")]
            self.connected = True
            self.last_error = ""
            return True, f"已連線並探索 {len(self.tools)} 個工具 ({self.protocol_version})"
        except Exception as exc:
            self.connected = False
            self.last_error = redact_secrets(str(exc))
            self.close()
            return False, self.last_error

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments or {}})
            if isinstance(res, dict) and "error" in res:
                return {"ok": False, "error": redact_secrets(str(res["error"]))}
            result = res.get("result") if isinstance(res, dict) else {}
            return {"ok": True, "result": result}
        except Exception as exc:
            return {"ok": False, "error": redact_secrets(str(exc))}

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


class MCPPluginManager:
    """Manages persistent MCP plugin configs, live clients, and prefixed OpenAI tool schemas."""

    def __init__(self, config_path: Path, cwd: Path | None = None) -> None:
        self.config_path = config_path
        self.cwd = cwd
        self._lock = threading.Lock()
        self._clients: dict[str, MCPServerClient] = {}
        self._tool_map: dict[str, tuple[str, str, dict[str, Any]]] = {}  # full_name -> (server_id, raw_tool_name, annotations)
        self._cfg = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        if self.config_path.is_file():
            try:
                d = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and isinstance(d.get("servers"), list):
                    return d
            except Exception:
                pass
        return {
            "spec_version": MCP_SPEC_LATEST,
            "servers": [json.loads(json.dumps(v)) for v in MCP_TEMPLATES.values()],
        }

    def _save_config(self) -> tuple[bool, str]:
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(json.dumps(self._cfg, ensure_ascii=False, indent=2), encoding="utf-8")
            harden_secret_file_posix(self.config_path)
            return True, "MCP 設定已儲存（權限 0600）"
        except Exception as exc:
            return False, str(exc)

    def _mask_server(self, s: dict[str, Any]) -> dict[str, Any]:
        out = dict(s)
        sid = str(s.get("id") or "")
        out["has_api_key"] = bool(str(s.get("api_key") or "").strip())
        out["api_key"] = ""  # Never return raw secrets to UI/LLM
        client = self._clients.get(sid)
        out["connected"] = bool(client and client.connected)
        out["tool_count"] = len(client.tools) if client else 0
        out["tools"] = [
            {
                "name": t.get("name", ""),
                "full_name": f"mcp__{_sanitize_ident(sid)}__{_sanitize_ident(t.get('name', ''))}",
                "description": str(t.get("description") or "")[:240],
                "annotations": t.get("annotations") if isinstance(t.get("annotations"), dict) else {},
            }
            for t in (client.tools if client else [])
        ]
        out["last_error"] = client.last_error if client else ""
        return out

    def list_servers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._mask_server(s) for s in self._cfg.get("servers", [])]

    def upsert_server(self, server: dict[str, Any]) -> tuple[bool, str]:
        with self._lock:
            sid = _sanitize_ident(server.get("id") or server.get("name") or "")
            if not sid:
                return False, "缺少 MCP server id / name"
            servers = self._cfg.setdefault("servers", [])
            existing = next((s for s in servers if str(s.get("id") or "") == sid), None)
            entry = {
                "id": sid,
                "name": str(server.get("name") or (existing.get("name") if existing else sid)),
                "enabled": bool(server.get("enabled", existing.get("enabled", False) if existing else False)),
                "transport": str(server.get("transport") or (existing.get("transport") if existing else "stdio")).strip().lower(),
                "url": str(server.get("url") if "url" in server else (existing.get("url", "") if existing else "")).strip(),
                "api_key": (
                    ""
                    if server.get("clear_api_key")
                    else str(server.get("api_key") or (existing.get("api_key", "") if existing else "")).strip()
                ),
                "api_key_header": str(server.get("api_key_header") if "api_key_header" in server else (existing.get("api_key_header", "") if existing else "")).strip(),
                "api_key_prefix": str(server.get("api_key_prefix") if "api_key_prefix" in server else (existing.get("api_key_prefix", "") if existing else "")),
                "api_key_query_param": str(server.get("api_key_query_param") if "api_key_query_param" in server else (existing.get("api_key_query_param", "") if existing else "")).strip(),
                "api_key_env": str(server.get("api_key_env") if "api_key_env" in server else (existing.get("api_key_env", "") if existing else "")).strip(),
                "command": str(server.get("command") if "command" in server else (existing.get("command", "") if existing else "")).strip(),
                "args": list(server.get("args") if "args" in server else (existing.get("args", []) if existing else [])),
                "env": dict(server.get("env") if "env" in server else (existing.get("env", {}) if existing else {})),
                "timeout_s": int(server.get("timeout_s") or (existing.get("timeout_s", 12) if existing else 12)),
                "notes": str(server.get("notes") if "notes" in server else (existing.get("notes", "") if existing else "")).strip(),
            }
            if existing is not None:
                existing.update(entry)
            else:
                servers.append(entry)
            return self._save_config()

    def toggle_server(self, server_id: str, enabled: bool) -> tuple[bool, str]:
        needs_key = False
        with self._lock:
            servers = self._cfg.setdefault("servers", [])
            target = next((s for s in servers if str(s.get("id") or "") == server_id), None)
            if target is None:
                return False, f"找不到 MCP 伺服器：{server_id}"
            target["enabled"] = bool(enabled)
            ok, msg = self._save_config()
            if not ok:
                return False, msg
            if not enabled:
                old = self._clients.pop(server_id, None)
                if old:
                    old.close()
                self._rebuild_tool_map_locked()
            else:
                if (
                    target.get("transport") == "streamable_http"
                    and (target.get("api_key_header") or target.get("api_key_query_param"))
                    and not str(target.get("api_key") or "").strip()
                ):
                    needs_key = True
        if enabled:
            if needs_key:
                return True, f"已開啟「{target.get('name', server_id)}」，請先填入 API Key 再點「測試連線」"
            return self.probe_server(server_id)
        return True, f"MCP「{target.get('name', server_id)}」已停用（0 Token 消耗）"

    def delete_server(self, server_id: str) -> tuple[bool, str]:
        with self._lock:
            servers = self._cfg.setdefault("servers", [])
            kept = [s for s in servers if str(s.get("id") or "") != server_id]
            if len(kept) == len(servers):
                return False, f"找不到 MCP 伺服器：{server_id}"
            self._cfg["servers"] = kept
            old = self._clients.pop(server_id, None)
            if old:
                old.close()
            self._rebuild_tool_map_locked()
            return self._save_config()

    def probe_server(self, server_id: str) -> tuple[bool, str]:
        with self._lock:
            target = next((s for s in self._cfg.get("servers", []) if str(s.get("id") or "") == server_id), None)
            if target is None:
                return False, f"找不到 MCP 伺服器：{server_id}"
            old = self._clients.pop(server_id, None)
            if old:
                old.close()
            client = MCPServerClient(target, cwd=self.cwd)
        ok, msg = client.connect_and_discover()
        with self._lock:
            self._clients[server_id] = client
            self._rebuild_tool_map_locked()
        return ok, msg

    def sync_enabled(self) -> None:
        """Connect all enabled servers (that have required credentials) not yet connected."""
        with self._lock:
            to_probe: list[str] = []
            for s in self._cfg.get("servers", []):
                if not s.get("enabled"):
                    continue
                sid = str(s.get("id") or "")
                if not sid:
                    continue
                if sid in self._clients and self._clients[sid].connected:
                    continue
                if (
                    s.get("transport") == "streamable_http"
                    and (s.get("api_key_header") or s.get("api_key_query_param"))
                    and not str(s.get("api_key") or "").strip()
                ):
                    continue
                to_probe.append(sid)
        for sid in to_probe:
            self.probe_server(sid)

    def _rebuild_tool_map_locked(self) -> None:
        tmap: dict[str, tuple[str, str, dict[str, Any]]] = {}
        for sid, client in self._clients.items():
            if not client.connected:
                continue
            for t in client.tools:
                raw_name = str(t.get("name") or "")
                if not raw_name:
                    continue
                full_name = f"mcp__{_sanitize_ident(sid)}__{_sanitize_ident(raw_name)}"
                ann = t.get("annotations") if isinstance(t.get("annotations"), dict) else {}
                tmap[full_name] = (sid, raw_name, ann)
        self._tool_map = tmap

    def get_openai_tools(self) -> list[dict[str, Any]]:
        with self._lock:
            schemas: list[dict[str, Any]] = []
            for sid, client in self._clients.items():
                if not client.connected:
                    continue
                for t in client.tools:
                    raw_name = str(t.get("name") or "")
                    if not raw_name:
                        continue
                    full_name = f"mcp__{_sanitize_ident(sid)}__{_sanitize_ident(raw_name)}"
                    params = t.get("inputSchema")
                    if not isinstance(params, dict):
                        params = {"type": "object", "properties": {}}
                    schemas.append(
                        {
                            "type": "function",
                            "function": {
                                "name": full_name,
                                "description": f"[MCP:{client.name}] {str(t.get('description') or raw_name)[:280]}",
                                "parameters": params,
                            },
                        }
                    )
            return schemas

    def get_tool_annotations(self, full_name: str) -> dict[str, Any]:
        with self._lock:
            hit = self._tool_map.get(full_name)
            return dict(hit[2]) if hit else {}

    def call_prefixed_tool(self, full_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            hit = self._tool_map.get(full_name)
            if not hit:
                return {"ok": False, "error": f"未知的 MCP 工具：{full_name}"}
            sid, raw_name, _ = hit
            client = self._clients.get(sid)
        if not client or not client.connected:
            return {"ok": False, "error": f"MCP 伺服器「{sid}」尚未連線"}
        return client.call_tool(raw_name, arguments)

    def close_all(self) -> None:
        with self._lock:
            for c in self._clients.values():
                c.close()
            self._clients.clear()
            self._tool_map.clear()
