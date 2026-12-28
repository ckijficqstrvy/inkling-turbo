# SPDX-License-Identifier: Apache-2.0
"""Security DLP, POSIX secret file hardening, SSRF URL guard, and persistent safety audit log."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import stat
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_INKLING_KEY_RE = re.compile(r"\bink-[A-Za-z0-9_-]{16,}\b")
_QWEN_KEY_RE = re.compile(r"\bsk-qwen4-[0-9a-fA-F]{12,}\b")

# Universal Secret / API Key Format DLP Patterns: (category, compiled_regex)
_SECRET_DLP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "PRIVATE_KEY_PEM",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]{0,4000}?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
        ),
    ),
    ("PRIVATE_KEY_HEADER", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("INKLING_GATEWAY_KEY", _INKLING_KEY_RE),
    ("GATEWAY_KEY", _QWEN_KEY_RE),
    ("ANTHROPIC_KEY", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("OPENAI_KEY", re.compile(r"\bsk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("STRIPE_KEY", re.compile(r"\b(?:sk|rk)_(?:live|test)_[0-9A-Za-z]{20,}\b")),
    ("HUGGINGFACE_TOKEN", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("SEARCH_API_KEY", re.compile(r"\btvly-[A-Za-z0-9_-]{16,}\b|\bBSA[A-Za-z0-9_-]{20,}\b")),
    ("JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("BEARER_TOKEN", re.compile(r"(?i)\bAuthorization\s*[:=]\s*Bearer\s+[A-Za-z0-9._~+/=-]{16,}")),
    (
        "GENERIC_SECRET_ASSIGN",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|private[_-]?key|client[_-]?secret|auth[_-]?token|db_password|password|passwd)\b\s*[:=]\s*[\"']?[A-Za-z0-9_./+=-]{16,}[\"']?"
        ),
    ),
]


def _mask_preview(raw: str) -> str:
    s = raw.strip().replace("\r", "").replace("\n", " ")
    if len(s) <= 10:
        return "****"
    return f"{s[:6]}...****...{s[-4:]}"


def detect_secrets(text: str, extra_secrets: list[str] | None = None) -> list[dict[str, str]]:
    """Detect API keys, private keys, JWTs, and secret assignments without returning raw secret values."""
    if not text:
        return []
    hits: list[dict[str, str]] = []
    seen_spans: list[tuple[int, int]] = []

    def _overlaps(a: int, b: int) -> bool:
        return any(not (b <= sa or a >= sb) for sa, sb in seen_spans)

    for cat, rx in _SECRET_DLP_PATTERNS:
        for m in rx.finditer(text):
            if _overlaps(m.start(), m.end()):
                continue
            val = m.group(0)
            if "[REDACTED" in val:
                continue
            seen_spans.append((m.start(), m.end()))
            hits.append({"type": cat, "preview": _mask_preview(val)})
            if len(hits) >= 20:
                return hits

    if extra_secrets:
        for sec in extra_secrets:
            if sec and len(sec) >= 12 and sec in text:
                hits.append({"type": "ACTIVE_GATEWAY_SECRET", "preview": _mask_preview(sec)})
    return hits


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Mask all detected secret patterns in text so credentials never leak to LLM prompts or logs."""
    if not text:
        return text
    out = text
    for cat, rx in _SECRET_DLP_PATTERNS:
        out = rx.sub(f"[REDACTED:{cat}]", out)
    if extra_secrets:
        for sec in extra_secrets:
            if sec and len(sec) >= 12 and sec in out:
                out = out.replace(sec, "[REDACTED:GATEWAY_SECRET]")
    return out


def harden_secret_file_posix(path: Path) -> tuple[bool, str]:
    """Restrict secret file permissions on macOS/POSIX strictly to owner read/write (0600)."""
    if not path.exists():
        return False, "檔案尚未建立"
    try:
        os.chmod(path, 0o600)
        return True, "POSIX 權限已鎖定為 0600（僅限本機擁有者讀寫）"
    except Exception as exc:
        return False, str(exc)


def check_secret_file_posix(path: Path) -> dict[str, Any]:
    """Verify whether a secret file has 0600 (no group/other access)."""
    if not path.exists():
        return {"hardened": False, "mode": "", "detail": "檔案尚未建立"}
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        ok = (mode & 0o077) == 0
        return {
            "hardened": ok,
            "mode": oct(mode),
            "detail": f"權限 {oct(mode)}（僅限擁有者）" if ok else f"權限過寬 ({oct(mode)})，建議鎖定為 0600",
        }
    except Exception as exc:
        return {"hardened": False, "mode": "", "detail": str(exc)}


_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")


def _is_non_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def is_public_http_url(url: str) -> tuple[bool, str]:
    """Verify URL is http(s) and does not resolve to loopback, link-local, or private RFC1918/CGNAT ranges."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except Exception:
        return False, "無效 URL"
    if parsed.scheme not in ("http", "https"):
        return False, f"僅允許 http/https，拒絕協定：{parsed.scheme}"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "缺少主機名稱"
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
        return False, f"禁止存取本機或區域網主機：{host}"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except Exception as exc:
        return False, f"DNS 解析失敗：{exc}"
    if not infos:
        return False, "DNS 解析結果為空"
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if _is_non_public_ip(ip):
            return False, f"SSRF 防護：禁止連線至私有／內網 IP ({ip_str})"
    return True, "ok"


class _SafePublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every HTTP redirect target against SSRF public-IP rules."""

    def __init__(self, max_redirects: int = 5) -> None:
        super().__init__()
        self.max_redirects = max(0, int(max_redirects))
        self._hops = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        self._hops += 1
        if self._hops > self.max_redirects:
            raise ValueError(f"SSRF 防護：超過最大轉址次數上限 ({self.max_redirects})")
        resolved = urllib.parse.urljoin(req.full_url, str(newurl or "").strip())
        ok, reason = is_public_http_url(resolved)
        if not ok:
            raise ValueError(f"SSRF 防護攔截轉址目標：{reason}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def safe_urlopen_public(
    req: urllib.request.Request,
    *,
    timeout: float = 15.0,
    max_redirects: int = 5,
):
    """Open an HTTP(S) request while enforcing public-IP SSRF validation on the initial URL and all redirects."""
    ok, reason = is_public_http_url(req.full_url)
    if not ok:
        raise ValueError(reason)
    opener = urllib.request.build_opener(_SafePublicRedirectHandler(max_redirects=max_redirects))
    return opener.open(req, timeout=timeout)


def resolve_secure_kv_offload_dir() -> Path:
    """Return a private 0700 user-owned directory for disk KV offload (never a shared /tmp path)."""
    import sys

    env_dir = os.environ.get("INKLING_KV_OFFLOAD_DIR", "").strip()
    if env_dir:
        base = Path(os.path.expanduser(env_dir))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "inkling-turbo" / "kv-offload"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = (Path(os.path.expanduser(xdg)) if xdg else Path.home() / ".cache") / "inkling-turbo" / "kv-offload"
    if base.is_symlink():
        raise RuntimeError(f"Refusing symlinked KV offload directory: {base}")
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(base, 0o700)
    st = base.stat()
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise RuntimeError(f"KV offload directory not owned by current user: {base}")
    return base


class SecurityAuditLog:
    """Thread-safe JSONL safety audit log + live counters for the SwiftUI Safety Boundary view."""

    def __init__(self, log_path: Path, max_memory_entries: int = 300) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._max_entries = max_memory_entries
        self._entries: list[dict[str, Any]] = []
        self._counters: dict[str, int] = {
            "total": 0,
            "allowed": 0,
            "approved": 0,
            "denied": 0,
            "blocked": 0,
            "secret_redactions": 0,
        }
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.log_path.is_file():
            return
        try:
            lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            for ln in lines[-self._max_entries :]:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if isinstance(rec, dict):
                    self._entries.append(rec)
                    self._bump_counter(rec)
        except Exception:
            pass

    def _bump_counter(self, rec: dict[str, Any]) -> None:
        self._counters["total"] += 1
        decision = str(rec.get("decision") or "").lower()
        if decision in ("allowed", "approved", "denied", "blocked"):
            self._counters[decision] += 1
        if rec.get("secret_redacted"):
            self._counters["secret_redactions"] += 1

    def record(
        self,
        *,
        tool: str,
        risk: str,
        decision: str,
        summary: str,
        flags: list[dict[str, str]] | None = None,
        secret_redacted: bool = False,
        extra_secrets: list[str] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "ts": time.time(),
            "tool": tool,
            "risk": risk.upper(),
            "decision": decision.lower(),
            "summary": redact_secrets(summary, extra_secrets=extra_secrets)[:400],
            "flags": list(flags or [])[:8],
            "secret_redacted": bool(secret_redacted),
        }
        with self._lock:
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries :]
            self._bump_counter(entry)
            try:
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return entry

    def snapshot(self, limit: int = 100) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": dict(self._counters),
                "entries": list(reversed(self._entries[-max(1, limit) :])),
                "log_path": str(self.log_path),
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            for k in self._counters:
                self._counters[k] = 0
            try:
                self.log_path.write_text("", encoding="utf-8")
            except Exception:
                pass
