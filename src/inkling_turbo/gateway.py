# SPDX-License-Identifier: Apache-2.0
"""Zero-MLX multi-protocol OpenAI/Anthropic/Ollama-compatible Gateway (including Magpie), Engine Lifecycle & Control Daemon."""

from __future__ import annotations

import collections
import concurrent.futures
import copy
import datetime
import email.utils
import hmac
import http.client
import ipaddress
import json
import os
import platform
import queue
import re
import secrets
import select
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

from .agent import AgentService, harden_secret_file_posix
from .async_gateway import AsyncGatewayServer
from .dialect import (
    SUPPORTED_REASONING_LEVELS,
    THINKING_LEVELS,
    extract_request_thinking,
    normalize_config_effort,
)
from .effort_router import StickyEffortCache, route_reasoning_effort
from .env import REPO_ROOT, Settings, get_settings
from .tenant import MultiTenantGuard

MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024
MAX_CONCURRENT_REQUESTS = 512
AUTH_FAIL_WINDOW_S = 30.0
AUTH_FAIL_MAX = 12
MODEL_PRIMARY = "inkling-2-mini-turbo"
MODEL_ALIASES = (MODEL_PRIMARY,)


def default_server_config(settings: Optional[Settings] = None) -> dict[str, Any]:
    cfg = settings or get_settings()
    return {
        # Engine mount parameters
        "model": cfg.model_repo,
        "draft": cfg.draft_mode,
        "draft_model": cfg.dflash2_repo,
        "max_context": 262144,
        "chunk_size": cfg.chunk_size,
        "dense_bits": cfg.dense_bits,
        "head_bits": cfg.head_bits,
        "block_size": cfg.block_size,
        "draft_bits": cfg.draft_bits,
        "draft_head_bits": cfg.draft_head_bits,
        "adaptive_draft": cfg.adaptive_draft,
        "min_tau_threshold": cfg.min_tau_threshold,
        "adaptive_verify": cfg.adaptive_verify,
        "global_kv": cfg.global_kv_mode,
        "global_kv_sparse_budget": cfg.global_kv_sparse_budget,
        "moe_top_k": cfg.moe_top_k,
        "moe_core_k": cfg.moe_core_top_k,
        "moe_pass3_k": cfg.moe_pass3_top_k,
        "fuse": cfg.use_fused_kernels,
        "varloop": cfg.varloop_mode,
        "vision": cfg.vision_enabled,
        "vision_max_side": cfg.vision_max_side,
        "prefix_cache": cfg.prefix_cache,
        "prefix_cache_max_gib": cfg.prefix_cache_max_gib,
        "serving_mode": cfg.serving_mode,
        "max_batch_size": cfg.max_batch_size,
        "kv_pool_gib": cfg.kv_pool_gib,
        "coalesce_window_ms": cfg.coalesce_window_ms,
        "prefill_token_budget": cfg.prefill_token_budget,
        "disk_kv_cache": cfg.disk_kv_cache,
        "disk_kv_max_gib": cfg.disk_kv_max_gib,
        "swa_kv_dtype": cfg.swa_kv_dtype,
        "draft_shortlist_size": cfg.draft_shortlist_size,
        "draft_max_ctx": cfg.draft_max_ctx,
        "engine_port": 8081,
        "keep_awake": True,
        # External OpenAI / Anthropic / Ollama compatible gateway parameters (including Magpie)
        "gateway_enabled": True,
        "bind_host": "127.0.0.1",
        "gateway_port": 11435,
        "api_key": "",
        "api_keys": [],
        "cors_allowed_origins": [],
        "per_user_max_concurrent": 0,
        "per_user_rpm": 0,
        "auto_wake": True,
        "idle_unload_min": 0,
        "default_reasoning_effort": "auto",
        "force_reasoning_effort": False,
    }


def _normalize_bind_host(raw: Any) -> str:
    h = str(raw or "127.0.0.1").strip()
    if h in ("127.0.0.1", "0.0.0.0"):
        return h
    try:
        ipaddress.IPv4Address(h)
        return h
    except ValueError:
        return "127.0.0.1"


def normalize_server_config(raw: dict[str, Any], settings: Optional[Settings] = None) -> dict[str, Any]:
    merged = default_server_config(settings)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in merged:
                merged[k] = v
    merged["max_context"] = max(2048, min(262144, int(merged["max_context"] or 262144)))
    merged["chunk_size"] = max(256, min(8192, int(merged["chunk_size"] or 2048)))
    merged["dense_bits"] = int(merged["dense_bits"] or 4)
    merged["head_bits"] = int(merged["head_bits"] or 4)
    merged["block_size"] = max(2, min(16, int(merged["block_size"] or 8)))
    merged["draft_bits"] = int(merged["draft_bits"] if merged["draft_bits"] is not None else 4)
    merged["draft_head_bits"] = int(merged["draft_head_bits"] if merged["draft_head_bits"] is not None else 0)
    merged["adaptive_draft"] = bool(merged["adaptive_draft"])
    merged["min_tau_threshold"] = float(merged["min_tau_threshold"] or 2.3)
    merged["adaptive_verify"] = str(merged.get("adaptive_verify") or "roofline")
    if merged["adaptive_verify"] not in ("off", "min_p", "roofline"):
        merged["adaptive_verify"] = "roofline"
    merged["global_kv"] = str(merged.get("global_kv") or "k8v4")
    if merged["global_kv"] not in ("fp16", "k8v4"):
        merged["global_kv"] = "k8v4"
    merged["global_kv_sparse_budget"] = max(
        0, min(65536, int(merged.get("global_kv_sparse_budget") if merged.get("global_kv_sparse_budget") is not None else 4096))
    )
    merged["moe_top_k"] = max(1, min(16, int(merged["moe_top_k"] or 5)))
    merged["moe_core_k"] = int(merged["moe_core_k"]) if merged.get("moe_core_k") not in (None, "", 0) else None
    merged["moe_pass3_k"] = int(merged["moe_pass3_k"]) if merged.get("moe_pass3_k") not in (None, "", 0) else None
    merged["fuse"] = bool(merged["fuse"])
    merged["varloop"] = str(merged.get("varloop") or "off")
    if merged["varloop"] not in ("off", "moe_skip", "pass_exit"):
        merged["varloop"] = "off"
    merged["draft"] = "dflash2" if str(merged.get("draft")) == "dflash2" else "off"
    merged["vision"] = bool(merged.get("vision", False))
    merged["vision_max_side"] = max(448, min(2048, int(merged.get("vision_max_side") or 1280)))
    merged["prefix_cache"] = bool(merged.get("prefix_cache", True))
    merged["prefix_cache_max_gib"] = max(0.5, min(256.0, float(merged.get("prefix_cache_max_gib") or 2.0)))
    mode_raw = str(merged.get("serving_mode") or "solo_turbo").strip().lower()
    merged["serving_mode"] = "multi_user" if mode_raw == "multi_user" else "solo_turbo"
    merged["max_batch_size"] = max(0, min(64, int(merged.get("max_batch_size") or 0)))
    merged["kv_pool_gib"] = max(0.0, min(240.0, float(merged.get("kv_pool_gib") or 0.0)))
    merged["coalesce_window_ms"] = max(0, min(3000, int(merged.get("coalesce_window_ms") if merged.get("coalesce_window_ms") is not None else 40)))
    merged["prefill_token_budget"] = max(0, min(16384, int(merged.get("prefill_token_budget") or 0)))
    merged["disk_kv_cache"] = bool(merged.get("disk_kv_cache", False))
    merged["disk_kv_max_gib"] = max(1.0, min(512.0, float(merged.get("disk_kv_max_gib") or 8.0)))
    swa_dt = str(merged.get("swa_kv_dtype") or "bf16").strip().lower()
    merged["swa_kv_dtype"] = "int8" if swa_dt == "int8" else "bf16"
    merged["draft_shortlist_size"] = max(0, min(200058, int(merged.get("draft_shortlist_size") or 0)))
    merged["draft_max_ctx"] = max(0, min(262144, int(merged.get("draft_max_ctx") if merged.get("draft_max_ctx") is not None else 32768)))
    merged["engine_port"] = int(merged.get("engine_port") or 8081)
    merged["keep_awake"] = bool(merged.get("keep_awake", True))
    merged["gateway_enabled"] = bool(merged.get("gateway_enabled", True))
    merged["bind_host"] = _normalize_bind_host(merged.get("bind_host"))
    merged["gateway_port"] = int(merged.get("gateway_port") or 11435)
    merged["api_key"] = str(merged.get("api_key") or "").strip()
    raw_keys = merged.get("api_keys")
    merged["api_keys"] = raw_keys if isinstance(raw_keys, list) else []
    raw_cors = merged.get("cors_allowed_origins")
    merged["cors_allowed_origins"] = (
        [str(x).strip() for x in raw_cors if str(x).strip()] if isinstance(raw_cors, list) else []
    )
    merged["per_user_max_concurrent"] = max(0, min(64, int(merged.get("per_user_max_concurrent") or 0)))
    merged["per_user_rpm"] = max(0, min(10000, int(merged.get("per_user_rpm") or 0)))
    merged["auto_wake"] = bool(merged.get("auto_wake", True))
    merged["idle_unload_min"] = max(0, int(merged.get("idle_unload_min") or 0))
    merged["default_reasoning_effort"] = normalize_config_effort(merged.get("default_reasoning_effort"))
    merged["force_reasoning_effort"] = bool(merged.get("force_reasoning_effort", False))
    return merged


def load_server_config(config_file: Path, settings: Optional[Settings] = None) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    if config_file.is_file():
        try:
            loaded = json.loads(config_file.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                raw = loaded
        except Exception:
            raw = {}
    return normalize_server_config(raw, settings=settings)


def save_server_config(config_file: Path, cfg: dict[str, Any], settings: Optional[Settings] = None) -> dict[str, Any]:
    clean = normalize_server_config(cfg, settings=settings)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        os.chmod(config_file, 0o600)
    except OSError:
        pass
    return clean


_LAN_CACHE: dict[str, Any] = {"ts": 0.0, "ips": []}


def get_lan_ips() -> list[dict[str, Any]]:
    """Return active non-loopback IPv4 addresses via lightweight ifconfig parsing (15s TTL)."""
    now = time.monotonic()
    if _LAN_CACHE["ips"] and now - _LAN_CACHE["ts"] < 15.0:
        return list(_LAN_CACHE["ips"])
    ips: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        out = subprocess.check_output(["ifconfig"], text=True, timeout=2, errors="ignore")
        iface = ""
        for line in out.splitlines():
            if not line.startswith((" ", "\t")) and ":" in line:
                iface = line.split(":", 1)[0]
                continue
            m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", line)
            if not m:
                continue
            ip = m.group(1)
            if ip.startswith(("127.", "169.254.")) or ip in seen:
                continue
            seen.add(ip)
            addr_obj = ipaddress.IPv4Address(ip)
            is_ts = addr_obj in ipaddress.IPv4Network("100.64.0.0/10")
            ips.append({"ip": ip, "interface": iface, "is_tailscale": is_ts})
    except Exception:
        pass
    _LAN_CACHE["ts"] = now
    _LAN_CACHE["ips"] = ips
    return list(ips)


_HW_STATIC: Optional[dict[str, Any]] = None


def detect_hardware_static() -> dict[str, Any]:
    global _HW_STATIC
    if _HW_STATIC is not None:
        return dict(_HW_STATIC)
    gpu_name = "Apple Silicon GPU"
    ram_total_gb = 24.0
    metal_workset_gib: Optional[float] = None
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2
            ).strip()
            if chip:
                gpu_name = f"{chip} GPU"
        except Exception:
            pass
        try:
            mem_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            )
            ram_total_gb = round(mem_bytes / (1024**3), 1)
        except Exception:
            pass
        try:
            wm = int(
                subprocess.check_output(
                    ["sysctl", "-n", "iogpu.wired_limit_mb"], text=True, timeout=2
                ).strip()
            )
            if wm > 0:
                metal_workset_gib = round(wm / 1024.0, 2)
        except Exception:
            pass
    _HW_STATIC = {
        "os": platform.system(),
        "gpu_name": gpu_name,
        "backend": "mlx-metal4",
        "unified_memory": sys.platform == "darwin",
        "ram_total_gb": ram_total_gb,
        "metal_workset_gib": metal_workset_gib,
    }
    return dict(_HW_STATIC)


_MEM_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def sample_host_metrics(root_dir: Path) -> dict[str, Any]:
    """Sample macOS unified memory (vm_stat), CPU load, and disk space with a 1s TTL."""
    now = time.monotonic()
    if _MEM_CACHE["data"] is not None and (now - _MEM_CACHE["ts"]) < 1.0:
        return dict(_MEM_CACHE["data"])

    hw = detect_hardware_static()
    ram_total_gb = float(hw["ram_total_gb"])
    ram_used_gb = 0.0
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
            ps_m = re.search(r"page size of (\d+) bytes", out)
            page_size = int(ps_m.group(1)) if ps_m else 16384
            counts: dict[str, int] = {}
            for line in out.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    v_clean = v.strip().rstrip(".")
                    if v_clean.isdigit():
                        counts[k.strip()] = int(v_clean)
            used_pages = (
                counts.get("Pages active", 0)
                + counts.get("Pages wired down", 0)
                + counts.get("Pages occupied by compressor", 0)
            )
            ram_used_gb = round((used_pages * page_size) / (1024**3), 2)
        except Exception:
            pass
    ram_pct = round(min(100.0, (ram_used_gb / max(ram_total_gb, 1.0)) * 100.0), 1)
    try:
        load1 = round(os.getloadavg()[0], 2)
    except OSError:
        load1 = 0.0
    try:
        disk_free_gb = round(shutil.disk_usage(str(root_dir)).free / (1024**3), 1)
    except OSError:
        disk_free_gb = 0.0

    res = {
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "ram_pct": ram_pct,
        "load_1m": load1,
        "disk_free_gb": disk_free_gb,
    }
    _MEM_CACHE["ts"] = now
    _MEM_CACHE["data"] = res
    return dict(res)


_MODELS_DISCOVERY_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def discover_local_models(models_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Scan local models/ folder cleanly for base Inkling models and DFlash 2 drafters."""
    now = time.monotonic()
    if _MODELS_DISCOVERY_CACHE["data"] is not None and (now - _MODELS_DISCOVERY_CACHE["ts"]) < 10.0:
        return copy.deepcopy(_MODELS_DISCOVERY_CACHE["data"])

    base_models: list[dict[str, Any]] = []
    draft_models: list[dict[str, Any]] = []
    if models_dir.is_dir():
        for entry in sorted(models_dir.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            cfg_file = entry / "config.json"
            if not cfg_file.is_file():
                continue
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            size_bytes = sum(f.stat().st_size for f in entry.glob("*.safetensors"))
            archs = [str(a).lower() for a in (cfg.get("architectures") or [])]
            is_draft = any("dflash" in a for a in archs) or "dflash" in entry.name.lower() or "dflash_config" in cfg
            rec = {
                "name": entry.name,
                "path": str(entry),
                "size_gb": round(size_bytes / (1024**3), 2),
            }
            if is_draft:
                draft_models.append(rec)
            else:
                base_models.append(rec)

    res = {"base_models": base_models, "draft_models": draft_models}
    _MODELS_DISCOVERY_CACHE["ts"] = now
    _MODELS_DISCOVERY_CACHE["data"] = copy.deepcopy(res)
    return res


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _tail_lines(path: Path, max_lines: int = 200, query: str = "") -> list[str]:
    if not path.is_file():
        return []
    try:
        size = path.stat().st_size
        read_bytes = min(size, 512 * 1024)
        with path.open("rb") as f:
            if size > read_bytes:
                f.seek(size - read_bytes)
            raw = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = raw.splitlines()
    if size > 512 * 1024 and lines:
        lines = lines[1:]
    if query:
        q = query.lower()
        lines = [ln for ln in lines if q in ln.lower()]
    return lines[-max_lines:]


class _BackendConnPool:
    """Thread-safe HTTP/1.1 Keep-Alive connection pool to loopback Engine Worker."""

    def __init__(self, maxsize: int = 16) -> None:
        self._lock = threading.Lock()
        self._pools: dict[int, queue.LifoQueue[tuple[http.client.HTTPConnection, float]]] = {}
        self._maxsize = maxsize

    def _pool_for(self, port: int) -> queue.LifoQueue[tuple[http.client.HTTPConnection, float]]:
        with self._lock:
            q = self._pools.get(port)
            if q is None:
                q = queue.LifoQueue(maxsize=self._maxsize)
                self._pools[port] = q
            return q

    def acquire(self, port: int, timeout: float = 300.0) -> http.client.HTTPConnection:
        q = self._pool_for(port)
        now = time.monotonic()
        while True:
            try:
                conn, released_at = q.get_nowait()
            except queue.Empty:
                break
            sock = conn.sock
            if sock is not None:
                try:
                    if (now - released_at) >= 0.5:
                        rdy, _, _ = select.select([sock], [], [], 0.0)
                        if rdy:
                            conn.close()
                            continue
                    if conn.timeout != timeout:
                        conn.timeout = timeout
                        sock.settimeout(timeout)
                except OSError:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    continue
                return conn
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return conn

    def release(self, port: int, conn: Optional[http.client.HTTPConnection]) -> None:
        if conn is None or conn.sock is None:
            return
        try:
            self._pool_for(port).put_nowait((conn, time.monotonic()))
        except queue.Full:
            self.discard(conn)

    def discard(self, conn: Optional[http.client.HTTPConnection]) -> None:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def request(
        self,
        port: int,
        method: str,
        path: str,
        body: Optional[bytes] = None,
        headers: Optional[dict[str, str]] = None,
        timeout: float = 300.0,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        hdrs = dict(headers or {})
        hdrs.setdefault("Connection", "keep-alive")
        if body is not None:
            hdrs.setdefault("Content-Length", str(len(body)))
        last_err: Optional[Exception] = None
        for attempt in range(2):
            conn = self.acquire(port, timeout=timeout)
            try:
                conn.request(method, path, body=body, headers=hdrs)
                resp = conn.getresponse()
                return conn, resp
            except (http.client.HTTPException, OSError) as exc:
                self.discard(conn)
                last_err = exc
                if attempt == 0:
                    continue
                raise
        raise last_err or RuntimeError("backend connection failed")

    def close_all(self) -> None:
        with self._lock:
            pools = list(self._pools.values())
            self._pools.clear()
        for q in pools:
            while True:
                try:
                    c, _ = q.get_nowait()
                    self.discard(c)
                except queue.Empty:
                    break


class EngineManager:
    """Manages the isolated MLX engine subprocess (clean Metal reclaim on stop)."""

    def __init__(
        self,
        *,
        root_dir: Path,
        logs_dir: Path,
        pool: _BackendConnPool,
        get_config: Callable[[], dict[str, Any]],
        save_config: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self.root_dir = root_dir
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.pid_file = logs_dir / "engine.pid"
        self.log_file = logs_dir / "engine.log"
        self.pool = pool
        self.get_config = get_config
        self.save_config = save_config

        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._caffeinate: Optional[subprocess.Popen[Any]] = None
        self._last_error = ""
        self._status_cache: dict[str, Any] = {"ts": 0.0, "data": None}
        self._restore_pid_handle()

    def _restore_pid_handle(self) -> None:
        if self.pid_file.is_file():
            try:
                pid = int(self.pid_file.read_text(encoding="utf-8").strip())
                os.kill(pid, 0)
            except Exception:
                try:
                    self.pid_file.unlink()
                except OSError:
                    pass

    def _alive_pid(self) -> Optional[int]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc.pid
        self._proc = None
        if self.pid_file.is_file():
            try:
                pid = int(self.pid_file.read_text(encoding="utf-8").strip())
                os.kill(pid, 0)
                return pid
            except Exception:
                try:
                    self.pid_file.unlink()
                except OSError:
                    pass
        return None

    def fetch_health(self, port: int, timeout: float = 0.8) -> Optional[dict[str, Any]]:
        conn: Optional[http.client.HTTPConnection] = None
        reusable = False
        try:
            conn, resp = self.pool.request(port, "GET", "/health", timeout=timeout)
            raw = resp.read()
            reusable = not resp.will_close
            if resp.status == 200:
                return json.loads(raw.decode("utf-8"))
        except Exception:
            reusable = False
        finally:
            if reusable:
                self.pool.release(port, conn)
            else:
                self.pool.discard(conn)
        return None

    def fetch_metrics(self, port: int, timeout: float = 1.0) -> str:
        conn: Optional[http.client.HTTPConnection] = None
        reusable = False
        try:
            conn, resp = self.pool.request(port, "GET", "/metrics", timeout=timeout)
            raw = resp.read()
            reusable = not resp.will_close
            if resp.status == 200:
                return raw.decode("utf-8", errors="replace")
        except Exception:
            reusable = False
        finally:
            if reusable:
                self.pool.release(port, conn)
            else:
                self.pool.discard(conn)
        return ""

    def status(self, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force and self._status_cache["data"] is not None and (now - self._status_cache["ts"]) < 0.35:
            return copy.deepcopy(self._status_cache["data"])

        cfg = self.get_config()
        port = int(cfg["engine_port"])
        pid = self._alive_pid()
        health = self.fetch_health(port, timeout=0.6) if (pid is not None or _port_open(port)) else None

        if health and health.get("service") == "inkling-turbo":
            state_str = "running" if health.get("loaded") else "starting"
            self._last_error = ""
        elif pid is not None:
            state_str = "starting"
        else:
            state_str = "stopped"

        out = {
            "state": state_str,
            "pid": pid,
            "port": port,
            "last_error": self._last_error,
            "health": health,
        }
        self._status_cache["ts"] = now
        self._status_cache["data"] = copy.deepcopy(out)
        return out

    def start(self, override_cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with self._lock:
            if override_cfg:
                self.save_config({**self.get_config(), **override_cfg})
            cfg = self.get_config()
            port = int(cfg["engine_port"])
            cur = self.status(force=True)
            if cur["state"] in ("running", "starting"):
                return {"ok": True, "already_running": True, "engine": cur}
            if _port_open(port):
                err = f"連接埠 {port} 已被其他程序佔用，請更換 engine_port 或先停止該程序。"
                self._last_error = err
                return {"ok": False, "error": err, "engine": self.status(force=True)}

            if self.log_file.is_file() and self.log_file.stat().st_size > 10 * 1024 * 1024:
                self.log_file.write_text("", encoding="utf-8")

            cmd = [
                sys.executable,
                "-m",
                "inkling_turbo.cli",
                "engine",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--model",
                str(cfg["model"]),
                "--max-context",
                str(int(cfg["max_context"])),
                "--chunk-size",
                str(int(cfg["chunk_size"])),
                "--dense-bits",
                str(int(cfg["dense_bits"])),
                "--head-bits",
                str(int(cfg["head_bits"])),
                "--draft",
                str(cfg["draft"]),
                "--draft-model",
                str(cfg["draft_model"]),
                "--draft-bits",
                str(int(cfg["draft_bits"])),
                "--draft-head-bits",
                str(int(cfg["draft_head_bits"])),
                "--block-size",
                str(int(cfg["block_size"])),
                "--adaptive-draft" if cfg["adaptive_draft"] else "--no-adaptive-draft",
                "--min-tau-threshold",
                str(float(cfg["min_tau_threshold"])),
                "--adaptive-verify",
                str(cfg.get("adaptive_verify") or "roofline"),
                "--global-kv",
                str(cfg.get("global_kv") or "k8v4"),
                "--global-kv-sparse-budget",
                str(int(cfg.get("global_kv_sparse_budget") if cfg.get("global_kv_sparse_budget") is not None else 4096)),
                "--moe-top-k",
                str(int(cfg["moe_top_k"])),
                "--fuse" if cfg["fuse"] else "--no-fuse",
                "--varloop",
                str(cfg["varloop"]),
                "--vision" if cfg.get("vision", False) else "--no-vision",
                "--vision-max-side",
                str(int(cfg.get("vision_max_side") or 1280)),
                "--prefix-cache" if cfg.get("prefix_cache", True) else "--no-prefix-cache",
                "--prefix-cache-max-gib",
                str(float(cfg.get("prefix_cache_max_gib") or 2.0)),
                "--serving-mode",
                str(cfg.get("serving_mode") or "solo_turbo"),
                "--max-batch-size",
                str(int(cfg.get("max_batch_size") or 0)),
                "--kv-pool-gib",
                str(float(cfg.get("kv_pool_gib") or 0.0)),
                "--coalesce-window-ms",
                str(int(cfg.get("coalesce_window_ms") if cfg.get("coalesce_window_ms") is not None else 40)),
                "--prefill-token-budget",
                str(int(cfg.get("prefill_token_budget") or 0)),
                "--disk-kv-cache" if cfg.get("disk_kv_cache", False) else "--no-disk-kv-cache",
                "--disk-kv-max-gib",
                str(float(cfg.get("disk_kv_max_gib") or 8.0)),
                "--swa-kv-dtype",
                str(cfg.get("swa_kv_dtype") or "bf16"),
                "--draft-shortlist-size",
                str(int(cfg.get("draft_shortlist_size") or 0)),
                "--draft-max-ctx",
                str(int(cfg.get("draft_max_ctx") if cfg.get("draft_max_ctx") is not None else 32768)),
            ]
            if cfg.get("moe_core_k"):
                cmd.extend(["--moe-core-k", str(int(cfg["moe_core_k"]))])
            if cfg.get("moe_pass3_k"):
                cmd.extend(["--moe-pass3-k", str(int(cfg["moe_pass3_k"]))])

            env = os.environ.copy()
            env["PYTHONPATH"] = str(self.root_dir / "src") + os.pathsep + env.get("PYTHONPATH", "")
            log_fh = self.log_file.open("a", encoding="utf-8")
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.root_dir),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                log_fh.close()

            self._proc = proc
            self.pid_file.write_text(str(proc.pid), encoding="utf-8")
            self._last_error = ""

            if sys.platform == "darwin" and cfg.get("keep_awake", True):
                try:
                    self._caffeinate = subprocess.Popen(
                        ["caffeinate", "-i", "-w", str(proc.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                except OSError:
                    self._caffeinate = None

            self._status_cache["ts"] = 0.0
            return {"ok": True, "engine": self.status(force=True)}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self.pool.close_all()
            pid = self._alive_pid()
            if pid is not None:
                try:
                    os.kill(pid, 15)  # SIGTERM
                except OSError:
                    pass
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        os.kill(pid, 0)
                        time.sleep(0.1)
                    except OSError:
                        break
                try:
                    os.kill(pid, 0)
                    os.kill(pid, 9)  # SIGKILL
                except OSError:
                    pass
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
                self._proc = None
            if self._caffeinate is not None:
                try:
                    self._caffeinate.terminate()
                except Exception:
                    pass
                self._caffeinate = None
            try:
                self.pid_file.unlink()
            except OSError:
                pass
            self._status_cache["ts"] = 0.0
            return {"ok": True, "engine": self.status(force=True)}

    def classify_effort_auto(
        self,
        messages: list[dict[str, Any]] | None,
        *,
        has_tools: bool = False,
        mode: str = "plain",
        sticky_effort: Optional[str] = None,
        failure_count: int = 0,
    ) -> tuple[str, str]:
        """Use 1-Token Model Self-Routing on the running engine, falling back instantly to heuristics."""
        st = self.status(force=False)
        if st.get("state") == "running":
            port = int(st["port"])
            conn: Optional[http.client.HTTPConnection] = None
            reusable = False
            try:
                body = json.dumps(
                    {
                        "messages": messages,
                        "has_tools": bool(has_tools),
                        "mode": str(mode or "plain"),
                        "sticky_effort": sticky_effort,
                        "failure_count": int(failure_count),
                        "timeout_s": 1.1,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                conn, resp = self.pool.request(
                    port,
                    "POST",
                    "/internal/classify_effort",
                    body=body,
                    headers={"Content-Type": "application/json"},
                    timeout=1.25,
                )
                raw = resp.read()
                reusable = not resp.will_close
                if resp.status == 200:
                    data = json.loads(raw.decode("utf-8"))
                    eff = str(data.get("effort") or "").strip().lower()
                    reason = str(data.get("reason") or "模型 1-Token 自評")
                    if eff:
                        return eff, reason
            except Exception:
                pass
            finally:
                if conn is not None:
                    if reusable:
                        self.pool.release(port, conn)
                    else:
                        try:
                            conn.close()
                        except Exception:
                            pass
        return route_reasoning_effort(
            messages,
            has_tools=has_tools,
            mode=mode,
            sticky_effort=sticky_effort,
            failure_count=failure_count,
        )

    def clear_prefix_cache(self) -> dict[str, Any]:
        st = self.status(force=True)
        if st["state"] != "running":
            return {"ok": True, "cleared": 0}
        port = int(st["port"])
        conn: Optional[http.client.HTTPConnection] = None
        reusable = False
        try:
            conn, resp = self.pool.request(
                port, "POST", "/internal/cache/clear", body=b"{}", headers={"Content-Type": "application/json"}, timeout=5.0
            )
            raw = resp.read()
            reusable = not resp.will_close
            if resp.status == 200:
                self._status_cache["ts"] = 0.0
                return json.loads(raw.decode("utf-8"))
            if resp.status == 409:
                return json.loads(raw.decode("utf-8"))
            return {"ok": False, "error": f"HTTP {resp.status}"}
        except Exception as exc:
            reusable = False
            return {"ok": False, "error": str(exc)}
        finally:
            if reusable:
                self.pool.release(port, conn)
            else:
                self.pool.discard(conn)


class _FastThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conn_sem = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=MAX_CONCURRENT_REQUESTS,
            thread_name_prefix="InklingGW",
        )

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(timeout=5.0):
            self.close_request(request)
            return
        try:
            self._executor.submit(self._process_request_guarded, request, client_address)
        except RuntimeError:
            self._conn_sem.release()
            self.close_request(request)

    def _process_request_guarded(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()

    def server_close(self) -> None:
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        super().server_close()


class GatewayManager:
    """Unified OpenAI / Anthropic / Ollama / LM Studio compatible Gateway (including Magpie) with JIT auto-wake."""

    def __init__(
        self,
        *,
        engine: EngineManager,
        pool: _BackendConnPool,
        get_config: Callable[[], dict[str, Any]],
        save_config: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self.engine = engine
        self.pool = pool
        self.get_config = get_config
        self.save_config = save_config

        self._lock = threading.Lock()
        self._wake_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._auth_lock = threading.Lock()
        self._auth_failures: dict[str, list[float]] = {}
        self.tenant_guard = MultiTenantGuard()

        self._async_srv: Optional[AsyncGatewayServer] = None
        self._httpd: Optional[_FastThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._idle_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._started_at = 0.0
        self._last_activity = time.time()
        self._active_requests = 0
        self._total_requests = 0
        self.recent_requests: collections.deque[dict[str, Any]] = collections.deque(maxlen=100)
        self.telemetry_series: collections.deque[dict[str, Any]] = collections.deque(maxlen=60)
        self._resp_cache: dict[str, tuple[tuple[Any, ...], bytes]] = {}
        self.sticky_effort = StickyEffortCache(max_entries=512)

    @property
    def running(self) -> bool:
        if self._async_srv is not None:
            return self._async_srv.is_running
        return self._httpd is not None and self._thread is not None and self._thread.is_alive()

    def check_auth_rate_limit(self, client_ip: str) -> bool:
        if client_ip in ("127.0.0.1", "::1"):
            return True
        now = time.monotonic()
        with self._auth_lock:
            hits = self._auth_failures.get(client_ip)
            if not hits:
                return True
            hits[:] = [t for t in hits if now - t < AUTH_FAIL_WINDOW_S]
            if not hits:
                self._auth_failures.pop(client_ip, None)
                return True
            return len(hits) < AUTH_FAIL_MAX

    def record_auth_failure(self, client_ip: str) -> None:
        if client_ip in ("127.0.0.1", "::1"):
            return
        now = time.monotonic()
        with self._auth_lock:
            hits = self._auth_failures.setdefault(client_ip, [])
            hits[:] = [t for t in hits if now - t < AUTH_FAIL_WINDOW_S]
            hits.append(now)

    def start(self, override_cfg: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with self._lock:
            merged_override = dict(override_cfg or {})
            merged_override["gateway_enabled"] = True
            self.save_config({**self.get_config(), **merged_override})
            if self.running:
                return {"ok": True, "already_running": True, "gateway": self.status()}
            cfg = self.get_config()
            host = _normalize_bind_host(cfg["bind_host"])
            port = int(cfg["gateway_port"])
            if not (1024 <= port <= 65535):
                return {"ok": False, "error": f"無效的閘道連接埠：{port}"}

            try:
                srv = AsyncGatewayServer(
                    host=host,
                    port=port,
                    mgr=self,
                    convert_anthropic_fn=_convert_anthropic_messages,
                    max_connections=MAX_CONCURRENT_REQUESTS,
                )
                srv.start()
            except OSError as exc:
                return {"ok": False, "error": f"無法綁定 {host}:{port}（可能已被佔用）：{exc}"}

            self._async_srv = srv
            self._stop_event.clear()
            self._started_at = time.time()
            self._last_activity = time.time()

            if self._idle_thread is None or not self._idle_thread.is_alive():
                self._idle_thread = threading.Thread(target=self._idle_loop, name="InklingGatewayIdle", daemon=True)
                self._idle_thread.start()

            return {"ok": True, "gateway": self.status()}

    def stop(self, persist_disabled: bool = True) -> dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            if persist_disabled:
                self.save_config({"gateway_enabled": False})
            if self._async_srv is not None:
                try:
                    self._async_srv.stop()
                except Exception:
                    pass
                self._async_srv = None
            if self._httpd is not None:
                try:
                    self._httpd.shutdown()
                    self._httpd.server_close()
                except Exception:
                    pass
                self._httpd = None
            self._thread = None
            self._resp_cache.clear()
            return {"ok": True, "gateway": self.status()}

    def update_config(self, new_cfg: dict[str, Any], restart_if_running: bool = True) -> dict[str, Any]:
        old = self.get_config()
        was_running = self.running
        saved = self.save_config({**old, **new_cfg})
        self._resp_cache.clear()
        port_or_host_changed = old["bind_host"] != saved["bind_host"] or old["gateway_port"] != saved["gateway_port"]
        if (was_running and restart_if_running and port_or_host_changed) or (
            not was_running and saved.get("gateway_enabled", True)
        ):
            self.stop(persist_disabled=False)
            return self.start()
        return {"ok": True, "gateway": self.status()}

    def _idle_loop(self) -> None:
        while not self._stop_event.wait(15.0):
            cfg = self.get_config()
            idle_min = int(cfg.get("idle_unload_min") or 0)
            if idle_min > 0 and self._active_requests == 0:
                est = self.engine.status()
                if est["state"] == "running" and (time.time() - self._last_activity) >= idle_min * 60.0:
                    self.engine.stop()

    def ensure_engine_ready(self, timeout_s: float = 180.0) -> tuple[bool, str]:
        cfg = self.get_config()
        st = self.engine.status(force=True)
        if st["state"] == "running":
            return True, ""
        if not cfg.get("auto_wake", True) and st["state"] == "stopped":
            return False, "引擎未啟動，且已關閉 JIT 自動喚醒（auto_wake=false）。"

        with self._wake_lock:
            st = self.engine.status(force=True)
            if st["state"] == "stopped":
                res = self.engine.start()
                if not res.get("ok"):
                    return False, str(res.get("error") or "引擎啟動失敗")
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                st = self.engine.status(force=True)
                if st["state"] == "running":
                    return True, ""
                if st["state"] == "stopped":
                    return False, st.get("last_error") or "引擎啟動過程中提前結束，請檢查日誌。"
                time.sleep(0.35)
        return False, "等待引擎載入逾時。"

    def record_telemetry_point(self, eng_status: dict[str, Any]) -> None:
        h = eng_status.get("health") or {}
        st = h.get("stats") or {}
        host_m = sample_host_metrics(self.engine.root_dir)
        pt = {
            "ts": round(time.time(), 1),
            "decode_tps": float(st.get("last_decode_tps") or 0.0),
            "active_metal_gib": float(h.get("active_metal_gib") or 0.0),
            "peak_metal_gib": float(h.get("peak_metal_gib") or 0.0),
            "ram_pct": float(host_m["ram_pct"]),
            "active_requests": self._active_requests,
        }
        with self._stats_lock:
            self.telemetry_series.append(pt)

    def status(self, include_secret: bool = True) -> dict[str, Any]:
        cfg = self.get_config()
        host = cfg["bind_host"]
        port = int(cfg["gateway_port"])
        lan_list = get_lan_ips()
        is_lan = host == "0.0.0.0" or (not host.startswith("127."))
        if host == "0.0.0.0":
            lan_urls = [f"http://{item['ip']}:{port}" for item in lan_list]
        elif is_lan:
            lan_urls = [f"http://{host}:{port}"]
        else:
            lan_urls = []
        primary_base = f"http://{host}:{port}" if (is_lan and host != "0.0.0.0") else f"http://127.0.0.1:{port}"
        raw_key = cfg.get("api_key", "")
        with self._stats_lock:
            active_reqs = self._active_requests
            total_reqs = self._total_requests
        return {
            "running": self.running,
            "host": host,
            "port": port,
            "lan_enabled": is_lan,
            "lan_ips": lan_list,
            "api_key_set": bool(raw_key),
            "api_key": raw_key if include_secret else "",
            "auto_wake": bool(cfg["auto_wake"]),
            "idle_unload_min": int(cfg["idle_unload_min"]),
            "default_reasoning_effort": cfg["default_reasoning_effort"],
            "force_reasoning_effort": bool(cfg["force_reasoning_effort"]),
            "reasoning_effort_levels": list(THINKING_LEVELS),
            "uptime_s": round(max(0.0, time.time() - self._started_at), 1) if self.running else 0.0,
            "idle_s": round(max(0.0, time.time() - self._last_activity), 1) if self.running else 0.0,
            "active_requests": active_reqs,
            "total_requests": total_reqs,
            "local_base": primary_base,
            "lan_bases": lan_urls,
            "endpoints": {
                "openai": f"{primary_base}/v1",
                "magpie": f"{primary_base}/v1",
                "ollama": primary_base,
                "anthropic": primary_base,
                "metrics": f"{primary_base}/metrics",
            },
        }


def _convert_anthropic_messages(body: dict[str, Any]) -> tuple[list[dict[str, Any]], Optional[list[dict[str, Any]]]]:
    out_msgs: list[dict[str, Any]] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        out_msgs.append({"role": "system", "content": sys_val})
    elif isinstance(sys_val, list):
        sys_txt = "".join(str(p.get("text") or "") for p in sys_val if isinstance(p, dict) and p.get("type") == "text")
        if sys_txt:
            out_msgs.append({"role": "system", "content": sys_txt})

    for m in body.get("messages") or []:
        role = str(m.get("role") or "user")
        content = m.get("content")
        if isinstance(content, str):
            out_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue

        txt_parts: list[Any] = []
        think_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []

        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text":
                txt_parts.append({"type": "text", "text": str(blk.get("text") or "")})
            elif btype == "thinking":
                think_parts.append(str(blk.get("thinking") or ""))
            elif btype == "image":
                src = blk.get("source") or {}
                if src.get("type") == "base64":
                    mt = src.get("media_type") or "image/png"
                    uri = f"data:{mt};base64,{src.get('data') or ''}"
                    txt_parts.append({"type": "image_url", "image_url": {"url": uri}})
                else:
                    txt_parts.append({"type": "image_url", "image_url": {"url": str(src.get("url") or "")}})
            elif btype == "tool_use":
                tool_calls.append({
                    "id": str(blk.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    "type": "function",
                    "function": {
                        "name": str(blk.get("name") or "tool"),
                        "arguments": blk.get("input") if isinstance(blk.get("input"), dict) else {},
                    },
                })
            elif btype == "tool_result":
                rc = blk.get("content")
                if isinstance(rc, list):
                    rtxt = "".join(str(p.get("text") or "") for p in rc if isinstance(p, dict))
                else:
                    rtxt = str(rc or "")
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": str(blk.get("tool_use_id") or ""),
                    "content": rtxt,
                })

        if tool_results:
            out_msgs.extend(tool_results)
        if txt_parts or think_parts or tool_calls:
            msg_obj: dict[str, Any] = {"role": role}
            if think_parts:
                msg_obj["reasoning_content"] = "\n".join(think_parts)
            if len(txt_parts) == 1 and txt_parts[0].get("type") == "text":
                msg_obj["content"] = txt_parts[0]["text"]
            elif txt_parts:
                msg_obj["content"] = txt_parts
            else:
                msg_obj["content"] = ""
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
            out_msgs.append(msg_obj)

    tools = None
    if isinstance(body.get("tools"), list) and body["tools"]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {},
                },
            }
            for t in body["tools"]
            if isinstance(t, dict) and t.get("name")
        ]
    return out_msgs, tools


class _GatewayHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    mgr: GatewayManager

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _cors_headers(self) -> None:
        cfg = self.mgr.get_config()
        req_origin = str(self.headers.get("Origin") or "").strip()
        allowed = cfg.get("cors_allowed_origins")
        allow_origin = ""
        if isinstance(allowed, list) and allowed:
            if "*" in allowed:
                allow_origin = "*"
            elif req_origin and req_origin in allowed:
                allow_origin = req_origin
        else:
            has_auth = bool(str(cfg.get("api_key") or "").strip()) or bool(cfg.get("api_keys"))
            if has_auth:
                allow_origin = "*"
        if allow_origin:
            self.send_header("Access-Control-Allow-Origin", allow_origin)
            if allow_origin != "*":
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Content-Type, Authorization, x-api-key, anthropic-version, X-Thinking-Level",
            )

    def _send_raw_bytes(self, body: bytes, content_type: str, code: int = 200) -> None:
        self.send_response(code)
        self._cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Date", email.utils.formatdate(usegmt=True))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_raw_bytes(body, "application/json; charset=utf-8", code=code)

    def _send_error_json(self, code: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json({"error": {"message": message, "type": err_type}}, code=code)

    def _check_auth(self) -> bool:
        key = self.mgr.get_config().get("api_key", "")
        if not key:
            return True
        cip = str(self.client_address[0])
        if not self.mgr.check_auth_rate_limit(cip):
            self._send_error_json(429, "Too many failed authentication attempts", "rate_limit_error")
            return False
        auth = str(self.headers.get("Authorization") or "")
        xkey = str(self.headers.get("x-api-key") or "")
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else xkey.strip()
        if tok and hmac.compare_digest(tok.encode("utf-8"), key.encode("utf-8")):
            return True
        self.mgr.record_auth_failure(cip)
        self._send_error_json(401, "Invalid or missing API key", "authentication_error")
        return False

    def _read_json(self) -> Optional[dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length")
            return None
        if length > MAX_REQUEST_BODY_BYTES:
            self._send_error_json(413, f"Payload exceeds {MAX_REQUEST_BODY_BYTES} bytes limit")
            return None
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
            if not isinstance(obj, dict):
                self._send_error_json(400, "JSON body must be an object")
                return None
            return obj
        except Exception as exc:
            self._send_error_json(400, f"Malformed JSON: {exc}")
            return None

    def _active_model_info(self, eng_st: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        st = eng_st or self.mgr.engine.status()
        cfg = self.mgr.get_config()
        aliases = [MODEL_PRIMARY]
        health = st.get("health") if isinstance(st, dict) else None
        if st.get("state") == "running" and isinstance(health, dict) and "vision_enabled" in health:
            vision = bool(health.get("vision_enabled"))
        else:
            vision = bool(cfg.get("vision", False))
        return {
            "key": MODEL_PRIMARY,
            "aliases": aliases,
            "ctx": int(cfg["max_context"]),
            "state": st["state"],
            "vision": vision,
            "default_effort": cfg["default_reasoning_effort"],
        }

    def _resolve_effort(
        self,
        req: dict[str, Any],
        *,
        has_tools: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> str | float:
        cfg = self.mgr.get_config()
        exact_hdr = str(self.headers.get("X-Inkling-Exact-Effort") or "").strip() == "1"
        if cfg.get("force_reasoning_effort") and not exact_hdr:
            forced = cfg["default_reasoning_effort"]
            if forced == "auto":
                sticky = self.mgr.sticky_effort.get_for_turn(messages, has_tools=has_tools)
                eff_routed, _ = self.mgr.engine.classify_effort_auto(
                    messages, has_tools=has_tools, sticky_effort=sticky
                )
                return eff_routed
            return forced
        hdr = self.headers.get("X-Thinking-Level")
        eff, _ = extract_request_thinking(req, header_effort=hdr)
        resolved = eff if eff is not None else cfg["default_reasoning_effort"]
        if resolved == "auto":
            sticky = self.mgr.sticky_effort.get_for_turn(messages, has_tools=has_tools)
            eff_routed, _ = self.mgr.engine.classify_effort_auto(
                messages, has_tools=has_tools, sticky_effort=sticky
            )
            return eff_routed
        # Guard against Inkling-2-Mini effort=none + tools degeneration for external Agent clients
        if has_tools and str(resolved).strip().lower() in ("none", "0", "0.0", "off"):
            return "low"
        return resolved

    def _open_sse(self) -> None:
        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _send_chunk_bytes(self, data: bytes) -> bool:
        if not data:
            return True
        frame = f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n"
        try:
            self.wfile.write(frame)
            self.wfile.flush()
            return True
        except OSError:
            return False

    def _close_chunked(self) -> None:
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            pass

    def _call_engine(
        self,
        payload: dict[str, Any],
        *,
        protocol: str,
        model_name: str,
        on_event: Optional[Callable[[dict[str, Any]], bool]] = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch a generation request to the Engine Worker and log observability trace."""
        ok, err_msg = self.mgr.ensure_engine_ready()
        if not ok:
            return 503, {"error": err_msg}

        req_id = f"req_{uuid.uuid4().hex[:8]}"
        payload = {**payload, "request_id": req_id}
        stream = bool(payload.get("stream", False))
        cfg = self.mgr.get_config()
        eport = int(cfg["engine_port"])
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        with self.mgr._stats_lock:
            self.mgr._active_requests += 1
            self.mgr._total_requests += 1
        self.mgr._last_activity = time.time()

        t0 = time.perf_counter()
        conn: Optional[http.client.HTTPConnection] = None
        reusable = False
        done_obj: dict[str, Any] = {}
        err_text = ""
        http_code = 200
        try:
            conn, resp = self.mgr.pool.request(
                eport,
                "POST",
                "/internal/generate",
                body=body_bytes,
                headers={"Content-Type": "application/json"},
                timeout=600.0,
            )
            http_code = resp.status
            if not stream or resp.status != 200:
                raw = resp.read()
                reusable = not resp.will_close
                parsed = json.loads(raw.decode("utf-8"))
                if resp.status != 200:
                    err_text = str(parsed.get("error") or f"HTTP {resp.status}")
                    return resp.status, parsed
                done_obj = parsed
                return 200, parsed

            # Streaming NDJSON from engine worker
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.strip()
                if not s:
                    continue
                ev = json.loads(s.decode("utf-8"))
                etype = ev.get("type")
                if etype == "error":
                    err_text = str(ev.get("error") or "engine error")
                    http_code = (
                        400
                        if ("context_length_exceeded" in err_text or "vision_disabled" in err_text or "image" in err_text.lower())
                        else 500
                    )
                    return http_code, ev
                if etype == "done":
                    done_obj = ev
                if on_event is not None and not on_event(ev):
                    break
            return 200, done_obj
        except Exception as exc:
            reusable = False
            err_text = str(exc)
            return 502, {"error": err_text}
        finally:
            if reusable and not stream:
                self.mgr.pool.release(eport, conn)
            else:
                self.mgr.pool.discard(conn)

            self.mgr._last_activity = time.time()
            if http_code == 200 and not err_text and isinstance(payload.get("messages"), list):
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
                "client_ip": str(self.client_address[0]),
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

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            return self._send_raw_bytes(b"Ollama is running", "text/plain; charset=utf-8")
        if path in ("/health", "/v1/health"):
            est = self.mgr.engine.status()
            return self._send_json({"status": "ok", "engine": est["state"], "gateway": self.mgr.status(include_secret=False)})
        if path == "/metrics":
            g = self.mgr.status(include_secret=False)
            gw_txt = "\n".join([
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
            ])
            est = self.mgr.engine.status()
            eng_txt = (
                self.mgr.engine.fetch_metrics(int(self.mgr.get_config()["engine_port"]))
                if est["state"] == "running"
                else ""
            )
            return self._send_raw_bytes((gw_txt + eng_txt).encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8")

        if not self._check_auth():
            return

        if path in ("/v1/models", "/v1/v1/models"):
            return self._handle_openai_models()
        if path.startswith("/v1/models/"):
            mid = urllib.parse.unquote(path[len("/v1/models/") :])
            return self._send_json(self._openai_model_obj(mid, self._active_model_info()))
        if path in ("/api/v0/models", "/api/v1/models"):
            return self._handle_lmstudio_models()
        if path == "/props":
            return self._handle_props()
        if path == "/api/version":
            return self._send_json({"version": "0.6.8"})
        if path == "/api/tags":
            return self._handle_ollama_tags()
        if path == "/api/ps":
            return self._handle_ollama_ps()
        self._send_error_json(404, f"Unknown endpoint: {path}")

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        path = urllib.parse.urlparse(self.path).path
        body = self._read_json()
        if body is None:
            return

        if path in ("/v1/chat/completions", "/v1/v1/chat/completions"):
            return self._handle_openai_chat(body)
        if path == "/v1/completions":
            return self._handle_openai_completions(body)
        if path == "/v1/responses":
            return self._handle_openai_responses(body)
        if path == "/v1/messages":
            return self._handle_anthropic_messages(body)
        if path == "/v1/messages/count_tokens":
            return self._handle_anthropic_count_tokens(body)
        if path == "/api/chat":
            return self._handle_ollama_chat(body)
        if path == "/api/generate":
            return self._handle_ollama_generate(body)
        if path == "/api/show":
            return self._handle_ollama_show()
        self._send_error_json(404, f"Unknown endpoint: {path}")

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

    def _handle_openai_models(self) -> None:
        info = self._active_model_info()
        ck = (tuple(info["aliases"]), info["ctx"], info["default_effort"], info["vision"])
        cached = self.mgr._resp_cache.get("openai_models")
        if cached and cached[0] == ck:
            return self._send_raw_bytes(cached[1], "application/json; charset=utf-8")
        body = json.dumps(
            {"object": "list", "data": [self._openai_model_obj(m, info) for m in info["aliases"]]},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self.mgr._resp_cache["openai_models"] = (ck, body)
        self._send_raw_bytes(body, "application/json; charset=utf-8")

    def _handle_lmstudio_models(self) -> None:
        info = self._active_model_info()
        state = "loaded" if info["state"] == "running" else "not-loaded"
        body = {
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
        }
        self._send_json(body)

    def _handle_props(self) -> None:
        info = self._active_model_info()
        self._send_json({
            "default_generation_settings": {
                "n_ctx": info["ctx"],
                "params": {"temperature": 1.0, "n_predict": -1},
            },
            "total_slots": 1,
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
        })

    def _ollama_entry(self, name: str, info: dict[str, Any]) -> dict[str, Any]:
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

    def _handle_ollama_tags(self) -> None:
        info = self._active_model_info()
        self._send_json({
            "models": [
                self._ollama_entry("inkling-2-mini:latest", info),
            ]
        })

    def _handle_ollama_ps(self) -> None:
        info = self._active_model_info()
        if info["state"] != "running":
            return self._send_json({"models": []})
        entry = self._ollama_entry("inkling-2-mini:latest", info)
        entry["context_length"] = info["ctx"]
        self._send_json({"models": [entry]})

    def _handle_ollama_show(self) -> None:
        info = self._active_model_info()
        self._send_json({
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
        })

    def _handle_openai_chat(self, req: dict[str, Any]) -> None:
        model_name = str(req.get("model") or MODEL_PRIMARY)
        stream = bool(req.get("stream", False))
        include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
        tools_req = req.get("tools")
        msgs_req = req.get("messages") or []
        effort = self._resolve_effort(req, has_tools=bool(tools_req), messages=msgs_req)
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
            code, res = self._call_engine(payload, protocol="openai_chat", model_name=model_name)
            if code != 200:
                return self._send_error_json(code, str(res.get("error") or "engine error"))
            msg: dict[str, Any] = {"role": "assistant", "content": res.get("content") or ""}
            if res.get("reasoning"):
                msg["reasoning_content"] = res["reasoning"]
            if res.get("tool_calls"):
                msg["tool_calls"] = res["tool_calls"]
            return self._send_json({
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
            })

        self._open_sse()
        tool_idx = 0
        sent_role = False

        def _send_sse_obj(obj: dict[str, Any]) -> bool:
            return self._send_chunk_bytes(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))

        def _on_ev(ev: dict[str, Any]) -> bool:
            nonlocal tool_idx, sent_role
            et = ev.get("type")
            if et == "progress":
                return self._send_chunk_bytes(b": keepalive\n\n")
            if et == "reasoning":
                delta: dict[str, Any] = {"reasoning_content": ev.get("text", "")}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                return _send_sse_obj({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })
            if et == "content":
                delta = {"content": ev.get("text", "")}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                return _send_sse_obj({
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
                return _send_sse_obj({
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
                ok = _send_sse_obj({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                    **({"usage": usage_obj} if include_usage else {}),
                })
                return ok
            return True

        code, res = self._call_engine(payload, protocol="openai_chat", model_name=model_name, on_event=_on_ev)
        if code != 200:
            _send_sse_obj({"error": {"message": str(res.get("error") or "engine error"), "type": "server_error"}})
        self._send_chunk_bytes(b"data: [DONE]\n\n")
        self._close_chunked()

    def _handle_openai_completions(self, req: dict[str, Any]) -> None:
        raw_p = req.get("prompt") or ""
        prompt = raw_p[0] if isinstance(raw_p, list) and raw_p else str(raw_p)
        mapped = {
            **req,
            "messages": [{"role": "user", "content": prompt}],
        }
        model_name = str(req.get("model") or MODEL_PRIMARY)
        stream = bool(req.get("stream", False))
        payload = {
            "messages": mapped["messages"],
            "max_tokens": int(req.get("max_tokens") or 4096),
            "temperature": req.get("temperature", 0.7),
            "top_p": req.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(mapped, messages=mapped["messages"]),
            "stop": req.get("stop"),
            "stream": stream,
        }
        cid = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        if not stream:
            code, res = self._call_engine(payload, protocol="openai_completions", model_name=model_name)
            if code != 200:
                return self._send_error_json(code, str(res.get("error") or "engine error"))
            return self._send_json({
                "id": cid, "object": "text_completion", "created": created, "model": model_name,
                "choices": [{"text": res.get("content", ""), "index": 0, "finish_reason": res.get("finish_reason", "stop")}],
                "usage": {
                    "prompt_tokens": res.get("prompt_tokens", 0),
                    "completion_tokens": res.get("completion_tokens", 0),
                    "total_tokens": res.get("prompt_tokens", 0) + res.get("completion_tokens", 0),
                },
            })

        self._open_sse()

        def _on_ev(ev: dict[str, Any]) -> bool:
            if ev.get("type") == "progress":
                return self._send_chunk_bytes(b": keepalive\n\n")
            if ev.get("type") == "content":
                return self._send_chunk_bytes(
                    f"data: {json.dumps({'id': cid, 'object': 'text_completion', 'created': created, 'model': model_name, 'choices': [{'text': ev.get('text', ''), 'index': 0, 'finish_reason': None}]}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            if ev.get("type") == "done":
                return self._send_chunk_bytes(
                    f"data: {json.dumps({'id': cid, 'object': 'text_completion', 'created': created, 'model': model_name, 'choices': [{'text': '', 'index': 0, 'finish_reason': ev.get('finish_reason', 'stop')}]}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            return True

        code, res = self._call_engine(payload, protocol="openai_completions", model_name=model_name, on_event=_on_ev)
        if code != 200:
            self._send_chunk_bytes(f"data: {json.dumps({'error': {'message': str(res.get('error'))}})}\n\n".encode("utf-8"))
        self._send_chunk_bytes(b"data: [DONE]\n\n")
        self._close_chunked()

    def _handle_openai_responses(self, req: dict[str, Any]) -> None:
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
            "reasoning_effort": self._resolve_effort(req, has_tools=bool(tools_req), messages=msgs),
            "tools": tools_req,
            "stream": stream,
        }
        rid = f"resp_{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        if not stream:
            code, res = self._call_engine(payload, protocol="openai_responses", model_name=model_name)
            if code != 200:
                return self._send_error_json(code, str(res.get("error") or "engine error"))
            text = res.get("content", "")
            return self._send_json({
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
            })

        self._open_sse()
        self._send_chunk_bytes(f"event: response.created\ndata: {json.dumps({'type': 'response.created', 'response': {'id': rid, 'object': 'response', 'status': 'in_progress', 'model': model_name}})}\n\n".encode("utf-8"))

        def _on_ev(ev: dict[str, Any]) -> bool:
            if ev.get("type") == "progress":
                return self._send_chunk_bytes(b": keepalive\n\n")
            if ev.get("type") == "content":
                return self._send_chunk_bytes(
                    f"event: response.output_text.delta\ndata: {json.dumps({'type': 'response.output_text.delta', 'delta': ev.get('text', '')}, ensure_ascii=False)}\n\n".encode("utf-8")
                )
            if ev.get("type") == "done":
                self._send_chunk_bytes(f"event: response.output_text.done\ndata: {json.dumps({'type': 'response.output_text.done', 'text': ev.get('content', '')}, ensure_ascii=False)}\n\n".encode("utf-8"))
                return self._send_chunk_bytes(f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'response': {'id': rid, 'status': 'completed', 'usage': {'input_tokens': ev.get('prompt_tokens', 0), 'output_tokens': ev.get('completion_tokens', 0)}}})}\n\n".encode("utf-8"))
            return True

        self._call_engine(payload, protocol="openai_responses", model_name=model_name, on_event=_on_ev)
        self._close_chunked()

    def _handle_anthropic_count_tokens(self, req: dict[str, Any]) -> None:
        ok, err = self.mgr.ensure_engine_ready()
        if not ok:
            return self._send_error_json(503, err)
        msgs, tools = _convert_anthropic_messages(req)
        payload = json.dumps({"messages": msgs, "tools": tools, "reasoning_effort": self._resolve_effort(req, has_tools=bool(tools), messages=msgs)}).encode("utf-8")
        port = int(self.mgr.get_config()["engine_port"])
        conn: Optional[http.client.HTTPConnection] = None
        reusable = False
        try:
            conn, resp = self.mgr.pool.request(port, "POST", "/internal/tokenize", body=payload, headers={"Content-Type": "application/json"}, timeout=15.0)
            raw = resp.read()
            reusable = not resp.will_close
            self._send_raw_bytes(raw, "application/json; charset=utf-8", code=resp.status)
        except Exception as exc:
            self._send_error_json(502, str(exc))
        finally:
            if reusable:
                self.mgr.pool.release(port, conn)
            else:
                self.mgr.pool.discard(conn)

    def _handle_anthropic_messages(self, req: dict[str, Any]) -> None:
        model_name = str(req.get("model") or MODEL_PRIMARY)
        stream = bool(req.get("stream", False))
        msgs, tools = _convert_anthropic_messages(req)
        payload = {
            "messages": msgs,
            "max_tokens": int(req.get("max_tokens") or 8192),
            "temperature": req.get("temperature", 0.7),
            "top_p": req.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(req, has_tools=bool(tools), messages=msgs),
            "tools": tools,
            "stop": req.get("stop_sequences"),
            "stream": stream,
        }
        mid = f"msg_{uuid.uuid4().hex[:16]}"
        if not stream:
            code, res = self._call_engine(payload, protocol="anthropic", model_name=model_name)
            if code != 200:
                return self._send_error_json(code, str(res.get("error") or "engine error"))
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
            return self._send_json({
                "id": mid, "type": "message", "role": "assistant", "model": model_name,
                "content": blocks, "stop_reason": sr, "stop_sequence": None,
                "usage": {"input_tokens": res.get("prompt_tokens", 0), "output_tokens": res.get("completion_tokens", 0)},
            })

        self._open_sse()

        def _sse(event: str, data: dict[str, Any]) -> bool:
            return self._send_chunk_bytes(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8"))

        _sse("message_start", {"type": "message_start", "message": {
            "id": mid, "type": "message", "role": "assistant", "model": model_name,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }})

        block_idx = -1
        cur_kind = ""

        def _close_cur() -> bool:
            nonlocal cur_kind
            if cur_kind:
                cur_kind = ""
                return _sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            return True

        def _on_ev(ev: dict[str, Any]) -> bool:
            nonlocal block_idx, cur_kind
            et = ev.get("type")
            if et == "progress":
                return self._send_chunk_bytes(b": keepalive\n\n")
            if et == "reasoning":
                if cur_kind != "thinking":
                    if not _close_cur():
                        return False
                    block_idx += 1
                    cur_kind = "thinking"
                    if not _sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}}):
                        return False
                return _sse("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": ev.get("text", "")}})
            if et == "content":
                if cur_kind != "text":
                    if not _close_cur():
                        return False
                    block_idx += 1
                    cur_kind = "text"
                    if not _sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}}):
                        return False
                return _sse("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": ev.get("text", "")}})
            if et == "tool_call":
                if not _close_cur():
                    return False
                tc = ev["tool_call"]
                fn = tc.get("function") or {}
                block_idx += 1
                if not _sse("content_block_start", {"type": "content_block_start", "index": block_idx, "content_block": {"type": "tool_use", "id": tc.get("id"), "name": fn.get("name"), "input": {}}}):
                    return False
                if not _sse("content_block_delta", {"type": "content_block_delta", "index": block_idx, "delta": {"type": "input_json_delta", "partial_json": fn.get("arguments") or "{}"}}):
                    return False
                return _sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            if et == "done":
                _close_cur()
                sr = "tool_use" if ev.get("tool_calls") else ("max_tokens" if ev.get("finish_reason") == "length" else "end_turn")
                if not _sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": sr, "stop_sequence": None}, "usage": {"output_tokens": ev.get("completion_tokens", 0)}}):
                    return False
                return _sse("message_stop", {"type": "message_stop"})
            return True

        self._call_engine(payload, protocol="anthropic", model_name=model_name, on_event=_on_ev)
        self._close_chunked()

    def _handle_ollama_chat(self, req: dict[str, Any]) -> None:
        model_name = str(req.get("model") or "inkling-2-mini:latest")
        stream = bool(req.get("stream", True))
        opts = req.get("options") if isinstance(req.get("options"), dict) else {}
        tools_req = req.get("tools")
        payload = {
            "messages": req.get("messages") or [],
            "max_tokens": int(opts.get("num_predict") or 8192),
            "temperature": opts.get("temperature", 0.7),
            "top_p": opts.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(req, has_tools=bool(tools_req), messages=req.get("messages") or []),
            "tools": tools_req,
            "stop": opts.get("stop"),
            "stream": stream,
        }
        if not stream:
            code, res = self._call_engine(payload, protocol="ollama_chat", model_name=model_name)
            if code != 200:
                return self._send_error_json(code, str(res.get("error") or "engine error"))
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return self._send_json({
                "model": model_name, "created_at": now_iso, "done": True, "done_reason": res.get("finish_reason", "stop"),
                "message": {
                    "role": "assistant", "content": res.get("content", ""),
                    **({"thinking": res["reasoning"]} if res.get("reasoning") else {}),
                    **({"tool_calls": res["tool_calls"]} if res.get("tool_calls") else {}),
                },
                "prompt_eval_count": res.get("prompt_tokens", 0),
                "eval_count": res.get("completion_tokens", 0),
                "eval_duration": int(float(res.get("decode_time_s", 0.0)) * 1e9),
            })

        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def _on_ev(ev: dict[str, Any]) -> bool:
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            et = ev.get("type")
            if et == "content":
                line = json.dumps({"model": model_name, "created_at": now_iso, "message": {"role": "assistant", "content": ev.get("text", "")}, "done": False}, ensure_ascii=False) + "\n"
                return self._send_chunk_bytes(line.encode("utf-8"))
            if et == "reasoning":
                line = json.dumps({"model": model_name, "created_at": now_iso, "message": {"role": "assistant", "content": "", "thinking": ev.get("text", "")}, "done": False}, ensure_ascii=False) + "\n"
                return self._send_chunk_bytes(line.encode("utf-8"))
            if et == "done":
                line = json.dumps({
                    "model": model_name, "created_at": now_iso, "message": {"role": "assistant", "content": ""}, "done": True,
                    "done_reason": ev.get("finish_reason", "stop"),
                    "prompt_eval_count": ev.get("prompt_tokens", 0), "eval_count": ev.get("completion_tokens", 0),
                }, ensure_ascii=False) + "\n"
                return self._send_chunk_bytes(line.encode("utf-8"))
            return True

        self._call_engine(payload, protocol="ollama_chat", model_name=model_name, on_event=_on_ev)
        self._close_chunked()

    def _handle_ollama_generate(self, req: dict[str, Any]) -> None:
        mapped = {**req, "messages": [{"role": "user", "content": str(req.get("prompt") or "")}]}
        model_name = str(req.get("model") or "inkling-2-mini:latest")
        stream = bool(req.get("stream", True))
        opts = req.get("options") if isinstance(req.get("options"), dict) else {}
        payload = {
            "messages": mapped["messages"],
            "max_tokens": int(opts.get("num_predict") or 8192),
            "temperature": opts.get("temperature", 0.7),
            "top_p": opts.get("top_p", 0.95),
            "reasoning_effort": self._resolve_effort(mapped, messages=mapped["messages"]),
            "stop": opts.get("stop"),
            "stream": stream,
        }
        if not stream:
            code, res = self._call_engine(payload, protocol="ollama_generate", model_name=model_name)
            if code != 200:
                return self._send_error_json(code, str(res.get("error") or "engine error"))
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return self._send_json({
                "model": model_name, "created_at": now_iso, "response": res.get("content", ""), "done": True,
                "prompt_eval_count": res.get("prompt_tokens", 0), "eval_count": res.get("completion_tokens", 0),
            })

        self.send_response(200)
        self._cors_headers()
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def _on_ev(ev: dict[str, Any]) -> bool:
            now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if ev.get("type") == "content":
                return self._send_chunk_bytes((json.dumps({"model": model_name, "created_at": now_iso, "response": ev.get("text", ""), "done": False}, ensure_ascii=False) + "\n").encode("utf-8"))
            if ev.get("type") == "done":
                return self._send_chunk_bytes((json.dumps({"model": model_name, "created_at": now_iso, "response": "", "done": True, "prompt_eval_count": ev.get("prompt_tokens", 0), "eval_count": ev.get("completion_tokens", 0)}, ensure_ascii=False) + "\n").encode("utf-8"))
            return True

        self._call_engine(payload, protocol="ollama_generate", model_name=model_name, on_event=_on_ev)
        self._close_chunked()


class ControlDaemonState:
    """Holds server config, EngineManager, GatewayManager, and Control HTTP Server."""

    def __init__(
        self,
        *,
        root_dir: Optional[Path] = None,
        settings: Optional[Settings] = None,
        control_port: int = 18088,
    ) -> None:
        self.settings = settings or get_settings()
        self.root_dir = Path(root_dir or REPO_ROOT)
        self.logs_dir = self.root_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.config_file = self.root_dir / "server-config.json"
        self.daemon_log = self.logs_dir / "daemon.log"
        self.state_file = self.logs_dir / "daemon.state.json"
        self.control_port = control_port
        self.control_token: str = secrets.token_urlsafe(32)

        self._cfg_lock = threading.Lock()
        self._config = load_server_config(self.config_file, settings=self.settings)
        self.pool = _BackendConnPool(maxsize=16)
        self.engine = EngineManager(
            root_dir=self.root_dir,
            logs_dir=self.logs_dir,
            pool=self.pool,
            get_config=self.get_config,
            save_config=self.save_config,
        )
        self.gateway = GatewayManager(
            engine=self.engine,
            pool=self.pool,
            get_config=self.get_config,
            save_config=self.save_config,
        )
        def _ensure_agent_backend(timeout_s: float = 120.0) -> tuple[bool, str]:
            if not self.gateway.running:
                gres = self.gateway.start()
                if not gres.get("ok"):
                    return False, f"閘道啟動失敗：{gres.get('error')}"
            return self.gateway.ensure_engine_ready(timeout_s=timeout_s)

        self.agent = AgentService(
            root_dir=self.root_dir,
            logs_dir=self.logs_dir,
            get_config=self.get_config,
            ensure_engine_ready=_ensure_agent_backend,
        )
        self._shutdown_cb: Optional[Callable[[bool], None]] = None

    def write_state_file(self) -> None:
        """Persist daemon metadata & random control_token with strict 0600 permissions."""
        payload = json.dumps(
            {
                "pid": os.getpid(),
                "control_port": self.control_port,
                "started_at": time.time(),
                "control_token": self.control_token,
            },
            indent=2,
        ).encode("utf-8")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.state_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        harden_secret_file_posix(self.state_file)

    def get_config(self) -> dict[str, Any]:
        with self._cfg_lock:
            return dict(self._config)

    def save_config(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self._cfg_lock:
            merged = {**self._config, **cfg}
            self._config = save_server_config(self.config_file, merged, settings=self.settings)
            return dict(self._config)

    def full_status(self) -> dict[str, Any]:
        cfg = self.get_config()
        eng = self.engine.status()
        gw = self.gateway.status(include_secret=True)
        self.gateway.record_telemetry_point(eng)
        hw = detect_hardware_static()
        host_m = sample_host_metrics(self.root_dir)
        models_path = self.settings.models_dir
        if not models_path.is_absolute():
            models_path = self.root_dir / models_path
        models = discover_local_models(models_path)
        warnings: list[dict[str, str]] = []
        if eng["state"] == "stopped" and _port_open(int(cfg["engine_port"])):
            warnings.append({"kind": "port", "title": f"引擎連接埠 {cfg['engine_port']} 已被佔用", "detail": "請更改 engine_port 或釋放佔用程序。"})
        if not gw["running"] and _port_open(int(cfg["gateway_port"])):
            warnings.append({"kind": "port", "title": f"閘道連接埠 {cfg['gateway_port']} 已被佔用", "detail": "請更改 gateway_port 或釋放佔用程序。"})
        agent_st = self.agent.status_snapshot()
        return {
            "daemon_pid": os.getpid(),
            "control_port": self.control_port,
            "repo_root": str(self.root_dir),
            "config": cfg,
            "engine": eng,
            "gateway": gw,
            "hardware": {**hw, **host_m},
            "models": models,
            "warnings": warnings,
            "telemetry_series": list(self.gateway.telemetry_series),
            "agent_summary": {
                "busy": agent_st["busy"],
                "pending_approvals_count": len(agent_st["pending_approvals"]),
                "mcp_tool_count": agent_st["mcp_tool_count"],
                "enabled_skills_count": agent_st["enabled_skills_count"],
            },
        }


class _ControlHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    ctrl: ControlDaemonState

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _host_ok(self) -> bool:
        host = str(self.headers.get("Host") or "").split(":", 1)[0].strip().lower()
        return host in ("127.0.0.1", "localhost", "")

    def _auth_ok(self) -> bool:
        expected = getattr(self.ctrl, "control_token", "")
        if not expected:
            return False
        auth = str(self.headers.get("Authorization") or "")
        tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not tok:
            tok = str(self.headers.get("X-Inkling-Control-Token") or "").strip()
        return bool(tok) and hmac.compare_digest(tok.encode("utf-8"), expected.encode("utf-8"))

    def _send_json(self, obj: Any, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else {}

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._send_json({"error": "forbidden_host"}, code=403)
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if path == "/api/ping":
            return self._send_json({"ok": True, "pid": os.getpid()})
        if not self._auth_ok():
            return self._send_json({"error": "unauthorized"}, code=401)
        if path == "/api/status":
            return self._send_json(self.ctrl.full_status())
        if path == "/api/requests":
            with self.ctrl.gateway._stats_lock:
                items = list(self.ctrl.gateway.recent_requests)
            return self._send_json({"requests": items, "total": self.ctrl.gateway._total_requests})
        if path == "/api/logs":
            src = (qs.get("source") or ["all"])[0]
            try:
                raw_lines = int((qs.get("lines") or ["1000"])[0])
            except ValueError:
                raw_lines = 1000
            lines = max(20, min(10000, raw_lines))
            q = (qs.get("q") or [""])[0]
            if src == "engine":
                return self._send_json({"source": src, "path": str(self.ctrl.engine.log_file), "lines": _tail_lines(self.ctrl.engine.log_file, lines, q)})
            if src == "daemon":
                return self._send_json({"source": src, "path": str(self.ctrl.daemon_log), "lines": _tail_lines(self.ctrl.daemon_log, lines, q)})
            if src == "safety":
                return self._send_json({"source": src, "path": str(self.ctrl.agent.audit_log.log_path), "lines": _tail_lines(self.ctrl.agent.audit_log.log_path, lines, q)})
            # "all": combine engine + daemon + safety audit logs
            merged: list[str] = []
            for tag, p in [
                ("ENGINE", self.ctrl.engine.log_file),
                ("DAEMON", self.ctrl.daemon_log),
                ("SAFETY", self.ctrl.agent.audit_log.log_path),
            ]:
                for ln in _tail_lines(p, lines, q):
                    merged.append(f"[{tag}] {ln}")
            return self._send_json({"source": "all", "path": str(self.ctrl.logs_dir), "lines": merged[-lines:]})
        if path == "/api/agent/status":
            return self._send_json(self.ctrl.agent.status_snapshot())
        if path == "/api/agent/sessions":
            return self._send_json({"sessions": self.ctrl.agent.list_sessions()})
        if path == "/api/agent/session":
            sid = (qs.get("id") or ["default"])[0]
            return self._send_json({"session_id": sid, "messages": self.ctrl.agent.load_session_messages(sid)})
        if path == "/api/agent/events":
            rid = (qs.get("run_id") or [""])[0]
            ev_q = self.ctrl.agent.get_event_queue(rid)
            if ev_q is None:
                return self._send_json({"error": "unknown_run_id"}, code=404)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                while True:
                    try:
                        item = ev_q.get(timeout=5.0)
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    if item is None:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                    chunk = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return
        if path == "/api/mcp/servers":
            return self._send_json({"servers": self.ctrl.agent.mcp.list_servers()})
        if path == "/api/skills":
            return self._send_json({"skills": self.ctrl.agent.skills.refresh()})
        if path == "/api/safety/status":
            return self._send_json(self.ctrl.agent.get_safety_status())
        if path == "/api/plugins":
            return self._send_json({"plugins": self.ctrl.agent.plugins.list_plugins()})
        if path == "/api/agent/context_hud":
            sid = (qs.get("session_id") or ["default"])[0]
            em = (qs.get("mcp") or ["1"])[0] != "0"
            es = (qs.get("skills") or ["1"])[0] != "0"
            esh = (qs.get("shell") or ["1"])[0] != "0"
            return self._send_json(
                self.ctrl.agent.context_hud_snapshot(sid, enable_mcp=em, enable_skills=es, enable_shell=esh)
            )
        self._send_json({"error": "not_found"}, code=404)

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._send_json({"error": "forbidden_host"}, code=403)
        if self.headers.get("X-Inkling-GUI") != "1":
            return self._send_json({"error": "missing_gui_header"}, code=403)
        if not self._auth_ok():
            return self._send_json({"error": "unauthorized"}, code=401)
        path = urllib.parse.urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as exc:
            return self._send_json({"ok": False, "error": str(exc)}, code=400)

        if path == "/api/config":
            saved = self.ctrl.save_config({**self.ctrl.get_config(), **body})
            return self._send_json({"ok": True, "config": saved})
        if path == "/api/start":
            return self._send_json(self.ctrl.engine.start(body or None))
        if path == "/api/stop":
            return self._send_json(self.ctrl.engine.stop())
        if path == "/api/restart":
            self.ctrl.engine.stop()
            return self._send_json(self.ctrl.engine.start(body or None))
        if path == "/api/cache/clear":
            return self._send_json(self.ctrl.engine.clear_prefix_cache())
        if path == "/api/gateway/start":
            return self._send_json(self.ctrl.gateway.start(body or None))
        if path == "/api/gateway/stop":
            return self._send_json(self.ctrl.gateway.stop())
        if path == "/api/gateway/config":
            return self._send_json(self.ctrl.gateway.update_config(body))
        if path == "/api/agent/run":
            return self._send_json(
                self.ctrl.agent.start_run(
                    prompt=str(body.get("prompt") or ""),
                    session_id=str(body.get("session_id") or "default"),
                    mode=str(body.get("mode") or "agent"),
                    reasoning_effort=str(body.get("reasoning_effort") or "default"),
                    temperature=float(body.get("temperature") if body.get("temperature") is not None else 0.2),
                    max_steps=int(body.get("max_steps") or 20),
                    attachments=body.get("attachments") if isinstance(body.get("attachments"), list) else None,
                    enable_mcp=bool(body.get("enable_mcp", True)),
                    enable_skills=bool(body.get("enable_skills", True)),
                    enable_shell=bool(body.get("enable_shell", True)),
                )
            )
        if path == "/api/agent/fork":
            idx = body.get("up_to_index")
            return self._send_json(
                self.ctrl.agent.fork_session(
                    str(body.get("session_id") or "default"),
                    up_to_index=int(idx) if idx is not None else None,
                )
            )
        if path == "/api/agent/arena":
            return self._send_json(
                self.ctrl.agent.run_arena_compare(
                    prompt=str(body.get("prompt") or ""),
                    effort_a=str(body.get("effort_a") or "none"),
                    effort_b=str(body.get("effort_b") or "medium"),
                )
            )
        if path == "/api/plugins/toggle":
            ok, msg = self.ctrl.agent.plugins.toggle(str(body.get("id") or ""), bool(body.get("enabled", True)))
            return self._send_json({"ok": ok, "message": msg, "plugins": self.ctrl.agent.plugins.list_plugins()})
        if path == "/api/safety/redteam":
            return self._send_json(self.ctrl.agent.run_redteam())
        if path == "/api/agent/steer":
            return self._send_json(
                self.ctrl.agent.steer_run(
                    str(body.get("message") or ""),
                    interrupt_current=bool(body.get("interrupt_current", True)),
                )
            )
        if path == "/api/agent/queue":
            return self._send_json(
                self.ctrl.agent.enqueue_follow_up(
                    str(body.get("prompt") or ""),
                    attachments=body.get("attachments") if isinstance(body.get("attachments"), list) else None,
                )
            )
        if path == "/api/agent/queue/remove":
            return self._send_json(self.ctrl.agent.remove_follow_up(str(body.get("id") or "")))
        if path == "/api/agent/stop":
            return self._send_json(self.ctrl.agent.stop_run())
        if path == "/api/agent/undo":
            return self._send_json(self.ctrl.agent.undo_last())
        if path == "/api/agent/session/delete":
            return self._send_json(self.ctrl.agent.delete_session(str(body.get("session_id") or "default")))
        if path == "/api/agent/selftest":
            return self._send_json(self.ctrl.agent.run_self_test(include_live_llm=bool(body.get("include_live_llm", False))))
        if path == "/api/mcp/upsert":
            ok, msg = self.ctrl.agent.mcp.upsert_server(body)
            return self._send_json({"ok": ok, "message": msg, "servers": self.ctrl.agent.mcp.list_servers()})
        if path == "/api/mcp/toggle":
            ok, msg = self.ctrl.agent.mcp.toggle_server(str(body.get("id") or ""), bool(body.get("enabled", False)))
            return self._send_json({"ok": ok, "message": msg, "servers": self.ctrl.agent.mcp.list_servers()})
        if path == "/api/mcp/probe":
            ok, msg = self.ctrl.agent.mcp.probe_server(str(body.get("id") or ""))
            return self._send_json({"ok": ok, "message": msg, "servers": self.ctrl.agent.mcp.list_servers()})
        if path == "/api/mcp/delete":
            ok, msg = self.ctrl.agent.mcp.delete_server(str(body.get("id") or ""))
            return self._send_json({"ok": ok, "message": msg, "servers": self.ctrl.agent.mcp.list_servers()})
        if path == "/api/skills/toggle":
            ok, msg = self.ctrl.agent.skills.set_enabled(str(body.get("name") or ""), bool(body.get("enabled", True)))
            return self._send_json({"ok": ok, "message": msg, "skills": self.ctrl.agent.skills.list_skills()})
        if path == "/api/skills/create":
            ok, msg = self.ctrl.agent.skills.create_skill(
                str(body.get("name") or ""),
                str(body.get("description") or ""),
                str(body.get("body") or ""),
            )
            return self._send_json({"ok": ok, "message": msg, "skills": self.ctrl.agent.skills.list_skills()})
        if path == "/api/skills/import":
            ok, msg = self.ctrl.agent.skills.import_skill(str(body.get("source_path") or ""))
            return self._send_json({"ok": ok, "message": msg, "skills": self.ctrl.agent.skills.list_skills()})
        if path == "/api/skills/delete":
            ok, msg = self.ctrl.agent.skills.delete_skill(str(body.get("name") or ""))
            return self._send_json({"ok": ok, "message": msg, "skills": self.ctrl.agent.skills.list_skills()})
        if path == "/api/safety/config":
            return self._send_json(self.ctrl.agent.update_safety_config(body))
        if path == "/api/safety/approve":
            return self._send_json(
                self.ctrl.agent.resolve_approval(
                    str(body.get("approval_id") or ""),
                    bool(body.get("approved", False)),
                )
            )
        if path == "/api/safety/audit/clear":
            self.ctrl.agent.audit_log.clear()
            return self._send_json({"ok": True})
        if path == "/api/safety/harden":
            r1 = harden_secret_file_posix(self.ctrl.config_file)
            r2 = harden_secret_file_posix(self.ctrl.agent.config_dir / "mcp-plugins.json")
            return self._send_json({"ok": True, "server_config": r1[1], "mcp_plugins": r2[1]})
        if path == "/api/shutdown":
            stop_svc = bool(body.get("stop_services", True))
            self._send_json({"ok": True, "stop_services": stop_svc})
            if self.ctrl._shutdown_cb is not None:
                threading.Thread(target=self.ctrl._shutdown_cb, args=(stop_svc,), daemon=True).start()
            return
        self._send_json({"error": "not_found"}, code=404)


def run_daemon(
    *,
    control_port: int = 18088,
    auto_start_engine: bool = False,
    start_gateway: bool = True,
) -> None:
    ctrl = ControlDaemonState(control_port=control_port)
    cfg = ctrl.get_config()
    if start_gateway and cfg.get("gateway_enabled", True):
        res = ctrl.gateway.start()
        if not res.get("ok"):
            ctrl.daemon_log.write_text(f"[daemon] gateway start failed: {res.get('error')}\n", encoding="utf-8")
    if auto_start_engine:
        ctrl.engine.start()
    # Auto-connect enabled MCP servers in background on daemon startup (non-blocking)
    threading.Thread(target=ctrl.agent.mcp.sync_enabled, name="mcp-auto-connect", daemon=True).start()

    class CtrlHandler(_ControlHTTPHandler):
        pass

    CtrlHandler.ctrl = ctrl
    httpd = ThreadingHTTPServer(("127.0.0.1", int(control_port)), CtrlHandler)
    ctrl.write_state_file()

    def _shutdown(stop_services: bool) -> None:
        time.sleep(0.15)
        if stop_services:
            ctrl.gateway.stop(persist_disabled=False)
            ctrl.engine.stop()
        httpd.shutdown()

    ctrl._shutdown_cb = _shutdown
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        ctrl.gateway.stop(persist_disabled=False)
        ctrl.engine.stop()
    finally:
        ctrl.agent.stop_run()
        ctrl.agent.mcp.close_all()
        httpd.server_close()
        ctrl.pool.close_all()
        try:
            ctrl.state_file.unlink()
        except OSError:
            pass
