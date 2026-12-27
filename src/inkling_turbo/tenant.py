# SPDX-License-Identifier: Apache-2.0
"""Multi-tenant API key authentication, per-user rate/concurrency limits, and Fair Queueing."""

from __future__ import annotations

import collections
import hashlib
import hmac
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class TenantIdentity:
    tenant_id: str
    name: str
    role: str = "user"
    rpm_limit: int = 0  # 0 = unlimited
    max_concurrent: int = 0  # 0 = unlimited
    priority: int = 0
    max_context: int = 0  # 0 = inherit server max_context


class MultiTenantGuard:
    """Backward-compatible single/multi API key authenticator with per-tenant quotas."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_by_tenant: dict[str, int] = {}
        self._rpm_windows: dict[str, collections.deque[float]] = {}

    @staticmethod
    def _normalize_entries(cfg: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        legacy_key = str(cfg.get("api_key") or "").strip()
        raw_keys = cfg.get("api_keys")
        entries: list[dict[str, Any]] = []
        if isinstance(raw_keys, list):
            for idx, item in enumerate(raw_keys):
                if not isinstance(item, dict):
                    continue
                if item.get("enabled", True) is False:
                    continue
                k_plain = str(item.get("key") or "").strip()
                k_hash = str(item.get("key_sha256") or "").strip().lower()
                if not k_plain and not k_hash:
                    continue
                entries.append(
                    {
                        "id": str(item.get("id") or f"user_{idx+1}"),
                        "name": str(item.get("name") or item.get("id") or f"User {idx+1}"),
                        "key": k_plain,
                        "key_sha256": k_hash,
                        "role": str(item.get("role") or "user"),
                        "rpm": max(0, int(item.get("rpm") or 0)),
                        "max_concurrent": max(0, int(item.get("max_concurrent") or 0)),
                        "priority": int(item.get("priority") or 0),
                        "max_context": max(0, int(item.get("max_context") or 0)),
                    }
                )
        return legacy_key, entries

    def auth_required(self, cfg: dict[str, Any]) -> bool:
        legacy_key, entries = self._normalize_entries(cfg)
        return bool(legacy_key or entries)

    def authenticate(
        self,
        cfg: dict[str, Any],
        token: str,
        *,
        client_ip: str = "127.0.0.1",
        explicit_user: str = "",
    ) -> Optional[TenantIdentity]:
        """Return TenantIdentity on success, or None if unauthorized."""
        legacy_key, entries = self._normalize_entries(cfg)
        default_per_user_conc = max(0, int(cfg.get("per_user_max_concurrent") or 0))
        default_per_user_rpm = max(0, int(cfg.get("per_user_rpm") or 0))

        if not legacy_key and not entries:
            tid = explicit_user.strip() or f"ip:{client_ip}"
            return TenantIdentity(
                tenant_id=tid,
                name=tid,
                role="open",
                rpm_limit=default_per_user_rpm,
                max_concurrent=default_per_user_conc,
            )

        tok = (token or "").strip()
        if not tok:
            return None

        tok_b = tok.encode("utf-8")
        tok_hash = hashlib.sha256(tok_b).hexdigest()

        for ent in entries:
            matched = False
            if ent["key"] and hmac.compare_digest(tok_b, ent["key"].encode("utf-8")):
                matched = True
            elif ent["key_sha256"] and hmac.compare_digest(tok_hash, ent["key_sha256"]):
                matched = True
            if matched:
                return TenantIdentity(
                    tenant_id=ent["id"],
                    name=ent["name"],
                    role=ent["role"],
                    rpm_limit=ent["rpm"] or default_per_user_rpm,
                    max_concurrent=ent["max_concurrent"] or default_per_user_conc,
                    priority=ent["priority"],
                    max_context=ent["max_context"],
                )

        if legacy_key and hmac.compare_digest(tok_b, legacy_key.encode("utf-8")):
            tid = explicit_user.strip() or f"default:{client_ip}"
            return TenantIdentity(
                tenant_id=tid,
                name=tid,
                role="admin",
                rpm_limit=default_per_user_rpm,
                max_concurrent=default_per_user_conc,
            )

        return None

    def try_acquire(self, tenant: TenantIdentity) -> tuple[bool, str, int]:
        """Atomically enforce per-tenant RPM and active concurrency quota.

        Returns (allowed, error_message, retry_after_s).
        """
        now = time.monotonic()
        with self._lock:
            if tenant.rpm_limit > 0:
                win = self._rpm_windows.setdefault(tenant.tenant_id, collections.deque())
                while win and (now - win[0]) >= 60.0:
                    win.popleft()
                if len(win) >= tenant.rpm_limit:
                    retry_s = max(1, int(60.0 - (now - win[0])) + 1)
                    return (
                        False,
                        f"Tenant {tenant.tenant_id} exceeded RPM limit ({tenant.rpm_limit}/min)",
                        retry_s,
                    )

            cur = self._active_by_tenant.get(tenant.tenant_id, 0)
            if tenant.max_concurrent > 0 and cur >= tenant.max_concurrent:
                return (
                    False,
                    f"Tenant {tenant.tenant_id} exceeded max concurrent requests ({tenant.max_concurrent})",
                    2,
                )

            if tenant.rpm_limit > 0:
                self._rpm_windows[tenant.tenant_id].append(now)
            self._active_by_tenant[tenant.tenant_id] = cur + 1
            return True, "", 0

    def release(self, tenant: TenantIdentity) -> None:
        with self._lock:
            cur = self._active_by_tenant.get(tenant.tenant_id, 0)
            if cur <= 1:
                self._active_by_tenant.pop(tenant.tenant_id, None)
            else:
                self._active_by_tenant[tenant.tenant_id] = cur - 1

    def active_summary(self) -> dict[str, int]:
        with self._lock:
            return dict(self._active_by_tenant)
