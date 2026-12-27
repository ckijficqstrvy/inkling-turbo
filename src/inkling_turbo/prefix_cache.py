# SPDX-License-Identifier: Apache-2.0
"""Multi-checkpoint Prefix KV + ShortConv + DFlash2 state cache for Inkling-2-Mini."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import mlx.core as mx

from .cache import (
    ConvStateCache,
    HadamardK8V4SinkKVCache,
    Inkling2Cache,
    SinkKVCache,
    SinkRingKVCache,
)

USER_MSG_TOKEN_ID = 200000  # <|message_user|>
IMAGE_TOKEN_ID = 200054  # <|unused_200054|>


def find_system_prefix_boundary(
    prompt_ids: Sequence[int],
    *,
    image_token_id: int = IMAGE_TOKEN_ID,
    min_tokens: int = 512,
) -> Optional[int]:
    """Return index of first `<|message_user|>` before any image token if >= `min_tokens`."""
    limit = len(prompt_ids)
    for idx, tid in enumerate(prompt_ids):
        if tid == image_token_id:
            limit = idx
            break
    for idx in range(limit):
        if prompt_ids[idx] == USER_MSG_TOKEN_ID:
            if idx >= min_tokens:
                return idx
            return None
    return None


def _eval_arrays(arrs: list[mx.array]) -> None:
    if arrs:
        mx.eval(*arrs)


def _slice_global_kv(
    src: Sequence[tuple[mx.array, ...]], length: int
) -> list[tuple[mx.array, ...]]:
    """Zero-copy prefix views, evaluated now.

    MLX streams are thread-local and the engine serves each request on its own thread,
    so a lazy slice left in the cache cannot be evaluated by a later request.
    """
    views = [tuple(arr[..., :length, :] for arr in grp) for grp in src]
    _eval_arrays([a for grp in views for a in grp])
    return views


@dataclass
class PrefixEntry:
    entry_id: str
    kind: str  # "system" | "prompt" | "partial"
    token_ids: tuple[int, ...]
    global_owner_id: str
    global_kv: list[tuple[mx.array, ...]]
    ring_kv: list[tuple[Optional[mx.array], Optional[mx.array], int, int]]
    conv_states: list[tuple[list[Optional[mx.array]], int]]
    hidden_tail: Optional[mx.array]
    last_logits: Optional[mx.array]
    created_at: float
    last_used_at: float
    hit_count: int
    ring_conv_hidden_bytes: int
    global_bytes: int


class PrefixCacheManager:
    """Thread-safe dual-checkpoint prefix cache with zero-copy global KV sharing and CoW restore."""

    def __init__(self, max_gib: float = 2.0, min_cache_tokens: int = 512) -> None:
        self.max_bytes = max(0, int(float(max_gib) * (1024**3)))
        self.min_cache_tokens = max(1, int(min_cache_tokens))
        self._lock = threading.Lock()
        self._entries: dict[str, PrefixEntry] = {}

        self.hits = 0
        self.misses = 0
        self.exact_hits = 0
        self.saved_tokens = 0
        self.evictions = 0
        self.stores = 0

    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes_unlocked()

    def _total_bytes_unlocked(self) -> int:
        seen_owners: set[str] = set()
        total = 0
        for e in self._entries.values():
            total += e.ring_conv_hidden_bytes
            if e.global_owner_id not in seen_owners:
                owner = self._entries.get(e.global_owner_id)
                if owner is not None:
                    total += owner.global_bytes
                    seen_owners.add(e.global_owner_id)
                else:
                    total += e.global_bytes
                    seen_owners.add(e.entry_id)
        return total

    def match(
        self,
        prompt_ids: Sequence[int],
        *,
        image_token_id: int = IMAGE_TOKEN_ID,
        require_hidden: bool = False,
    ) -> Optional[PrefixEntry]:
        """Find longest matching pure-text prefix entry before any `image_token_id`."""
        n_prompt = len(prompt_ids)
        if n_prompt == 0:
            with self._lock:
                self.misses += 1
            return None

        max_match_len = n_prompt
        for idx, tid in enumerate(prompt_ids):
            if tid == image_token_id:
                max_match_len = idx
                break

        with self._lock:
            best: Optional[PrefixEntry] = None
            best_len = 0
            for entry in self._entries.values():
                L = len(entry.token_ids)
                if L <= best_len or L > max_match_len:
                    continue
                if L == n_prompt and entry.last_logits is None:
                    continue
                if require_hidden and entry.hidden_tail is None:
                    continue
                if tuple(prompt_ids[:L]) == entry.token_ids:
                    best = entry
                    best_len = L

            if best is None:
                self.misses += 1
                return None

            best.last_used_at = time.monotonic()
            best.hit_count += 1
            self.hits += 1
            if len(best.token_ids) == n_prompt:
                self.exact_hits += 1
            self.saved_tokens += len(best.token_ids)
            return best

    def restore(
        self,
        entry: PrefixEntry,
        cache: Inkling2Cache,
        *,
        target_len: int,
    ) -> tuple[Optional[mx.array], Optional[mx.array]]:
        """Copy-on-write restore of cached global KV, ring KV, ShortConv states, hidden tail, and logits."""
        g_idx = 0
        r_idx = 0
        eval_list: list[mx.array] = []

        for v_idx, visit in enumerate(cache.visits):
            if isinstance(visit.kv, HadamardK8V4SinkKVCache):
                from .kernels.kv_hadamard import hadamard_k8v4_page_bounds

                kq_s, ks_s, vq_s, vs_s = entry.global_kv[g_idx]
                g_idx += 1
                b, h, L, _ = kq_s.shape
                cap = ((max(target_len, L) + 256) // 256) * 256
                pad = max(0, cap - L)
                if pad > 0:
                    kq_buf = mx.concatenate([kq_s, mx.zeros((b, h, pad, 128), mx.int8)], axis=2)
                    ks_buf = mx.concatenate([ks_s, mx.zeros((b, h, pad, 1), mx.float16)], axis=2)
                    vq_buf = mx.concatenate([vq_s, mx.zeros((b, h, pad, 64), mx.uint8)], axis=2)
                    vs_buf = mx.concatenate([vs_s, mx.zeros((b, h, pad, 1), mx.float16)], axis=2)
                else:
                    kq_buf = mx.array(kq_s)
                    ks_buf = mx.array(ks_s)
                    vq_buf = mx.array(vq_s)
                    vs_buf = mx.array(vs_s)
                visit.kv.k_q = kq_buf
                visit.kv.k_s = ks_buf
                visit.kv.v_q = vq_buf
                visit.kv.v_s = vs_buf
                visit.kv.offset = L
                visit.kv._verify_pre_offset = None
                visit.kv._reserve_len = 0
                eval_list.extend((kq_buf, ks_buf, vq_buf, vs_buf))
                if visit.kv.sparse_budget > 0 and L > visit.kv.sparse_budget:
                    num_p = (L + 63) // 64
                    cap_p = (cap + 63) // 64
                    p_mn, p_mx = hadamard_k8v4_page_bounds(kq_buf, ks_buf, 0, num_p, L)
                    pad_p = max(0, cap_p - num_p)
                    if pad_p > 0:
                        z = mx.zeros((b, h, pad_p, 128), mx.float16)
                        visit.kv.p_min = mx.concatenate([p_mn, z], axis=2)
                        visit.kv.p_max = mx.concatenate([p_mx, z], axis=2)
                    else:
                        visit.kv.p_min = p_mn
                        visit.kv.p_max = p_mx
                    eval_list.extend((visit.kv.p_min, visit.kv.p_max))
                else:
                    visit.kv.p_min = None
                    visit.kv.p_max = None
            elif isinstance(visit.kv, SinkKVCache):
                k_src, v_src = entry.global_kv[g_idx]
                g_idx += 1
                b, h, L, dk = k_src.shape
                dv = v_src.shape[3]
                cap = ((max(target_len, L) + 256) // 256) * 256
                pad = max(1, cap - L)
                k_buf = mx.concatenate(
                    [k_src, mx.zeros((b, h, pad, dk), k_src.dtype)], axis=2
                )
                v_buf = mx.concatenate(
                    [v_src, mx.zeros((b, h, pad, dv), v_src.dtype)], axis=2
                )
                visit.kv.keys = k_buf
                visit.kv.values = v_buf
                visit.kv.offset = L
                visit.kv._verify_pre_offset = None
                visit.kv._reserve_len = 0
                eval_list.extend((k_buf, v_buf))
            elif isinstance(visit.kv, SinkRingKVCache):
                rk, rv, r_off, r_idx_val = entry.ring_kv[r_idx]
                r_idx += 1
                visit.kv.keys = mx.array(rk) if rk is not None else None
                visit.kv.values = mx.array(rv) if rv is not None else None
                visit.kv.offset = r_off
                visit.kv._idx = r_idx_val
                visit.kv._verify_backup = None
                visit.kv._last_overwritten = (None, None, 0)
                visit.kv._pending_verify = None
                if visit.kv.keys is not None:
                    eval_list.append(visit.kv.keys)
                if visit.kv.values is not None:
                    eval_list.append(visit.kv.values)

            c_states, c_off = entry.conv_states[v_idx]
            visit.conv.states = [None if s is None else mx.array(s) for s in c_states]
            visit.conv.offset = c_off
            visit.conv.recording = False
            visit.conv._verify_records.clear()
            visit.conv._verify_pre_offset = None
            eval_list.extend(s for s in visit.conv.states if s is not None)

        hidden_out = mx.array(entry.hidden_tail) if entry.hidden_tail is not None else None
        logits_out = mx.array(entry.last_logits) if entry.last_logits is not None else None
        if hidden_out is not None:
            eval_list.append(hidden_out)
        if logits_out is not None:
            eval_list.append(logits_out)
        _eval_arrays(eval_list)
        return hidden_out, logits_out

    def _evict_entry_unlocked(self, victim_id: str) -> None:
        victim = self._entries.pop(victim_id, None)
        if victim is None:
            return
        self.evictions += 1

        # If remaining entries hold views into victim's global KV, transfer ownership cleanly
        if victim.global_owner_id == victim.entry_id:
            dependents = [
                e for e in self._entries.values() if e.global_owner_id == victim.entry_id
            ]
            if dependents:
                new_owner = max(dependents, key=lambda e: len(e.token_ids))
                L_own = len(new_owner.token_ids)
                mat_global: list[tuple[mx.array, ...]] = []
                eval_list: list[mx.array] = []
                for grp in new_owner.global_kv:
                    mc = tuple(mx.contiguous(a[..., :L_own, :]) for a in grp)
                    mat_global.append(mc)
                    eval_list.extend(mc)
                _eval_arrays(eval_list)
                new_owner.global_kv = mat_global
                new_owner.global_owner_id = new_owner.entry_id
                new_owner.global_bytes = sum(int(a.nbytes) for grp in mat_global for a in grp)

                for sib in dependents:
                    if sib.entry_id == new_owner.entry_id:
                        continue
                    L_sib = len(sib.token_ids)
                    sib.global_kv = _slice_global_kv(mat_global, L_sib)
                    sib.global_owner_id = new_owner.entry_id
                    sib.global_bytes = sum(int(a.nbytes) for grp in sib.global_kv for a in grp)

    def store(
        self,
        token_ids: Sequence[int],
        cache: Inkling2Cache,
        *,
        kind: str = "prompt",
        hidden_tail: Optional[mx.array] = None,
        last_logits: Optional[mx.array] = None,
        image_token_id: int = IMAGE_TOKEN_ID,
    ) -> bool:
        """Snapshot cache state at `token_ids` with zero-copy global KV sharing and cost-aware LRU."""
        L = len(token_ids)
        if self.max_bytes <= 0 or L < self.min_cache_tokens:
            return False
        if image_token_id in token_ids:
            return False

        toks_tuple = tuple(int(t) for t in token_ids)

        global_kv: list[tuple[mx.array, ...]] = []
        ring_kv: list[tuple[Optional[mx.array], Optional[mx.array], int, int]] = []
        conv_states: list[tuple[list[Optional[mx.array]], int]] = []
        to_eval: list[mx.array] = []

        for visit in cache.visits:
            if isinstance(visit.kv, HadamardK8V4SinkKVCache):
                if (
                    visit.kv.k_q is None
                    or visit.kv.k_s is None
                    or visit.kv.v_q is None
                    or visit.kv.v_s is None
                    or visit.kv.offset < L
                ):
                    return False
                grp = (
                    mx.contiguous(visit.kv.k_q[..., :L, :]),
                    mx.contiguous(visit.kv.k_s[..., :L, :]),
                    mx.contiguous(visit.kv.v_q[..., :L, :]),
                    mx.contiguous(visit.kv.v_s[..., :L, :]),
                )
                global_kv.append(grp)
                to_eval.extend(grp)
            elif isinstance(visit.kv, SinkKVCache):
                if visit.kv.keys is None or visit.kv.values is None or visit.kv.offset < L:
                    return False
                kc = mx.contiguous(visit.kv.keys[..., :L, :])
                vc = mx.contiguous(visit.kv.values[..., :L, :])
                global_kv.append((kc, vc))
                to_eval.extend((kc, vc))
            elif isinstance(visit.kv, SinkRingKVCache):
                rk = mx.contiguous(visit.kv.keys) if visit.kv.keys is not None else None
                rv = mx.contiguous(visit.kv.values) if visit.kv.values is not None else None
                ring_kv.append((rk, rv, visit.kv.offset, visit.kv._idx))
                if rk is not None:
                    to_eval.append(rk)
                if rv is not None:
                    to_eval.append(rv)

            c_list = [None if s is None else mx.contiguous(s) for s in visit.conv.states]
            conv_states.append((c_list, visit.conv.offset))
            to_eval.extend(s for s in c_list if s is not None)

        h_copy = mx.contiguous(hidden_tail) if hidden_tail is not None else None
        l_copy = mx.contiguous(last_logits) if last_logits is not None else None
        if h_copy is not None:
            to_eval.append(h_copy)
        if l_copy is not None:
            to_eval.append(l_copy)
        _eval_arrays(to_eval)

        global_bytes = sum(int(a.nbytes) for grp in global_kv for a in grp)
        ring_conv_hidden_bytes = (
            sum(
                (int(rk.nbytes) if rk is not None else 0) + (int(rv.nbytes) if rv is not None else 0)
                for rk, rv, _, _ in ring_kv
            )
            + sum(int(s.nbytes) for c_list, _ in conv_states for s in c_list if s is not None)
            + (int(h_copy.nbytes) if h_copy is not None else 0)
            + (int(l_copy.nbytes) if l_copy is not None else 0)
        )

        if global_bytes + ring_conv_hidden_bytes > self.max_bytes:
            return False

        now = time.monotonic()
        entry_id = uuid.uuid4().hex[:12]

        with self._lock:
            # Update in-place if exact same token sequence already cached
            for existing in list(self._entries.values()):
                if existing.token_ids == toks_tuple:
                    existing.last_used_at = now
                    if kind == "system":
                        existing.kind = "system"
                    if h_copy is not None and existing.hidden_tail is None:
                        existing.hidden_tail = h_copy
                        existing.ring_conv_hidden_bytes += int(h_copy.nbytes)
                    if l_copy is not None and existing.last_logits is None:
                        existing.last_logits = l_copy
                        existing.ring_conv_hidden_bytes += int(l_copy.nbytes)
                    return True

            superseded_ids = [
                eid
                for eid, existing in self._entries.items()
                if (
                    kind == "prompt"
                    and existing.kind in ("prompt", "partial")
                    and len(existing.token_ids) < L
                    and toks_tuple[: len(existing.token_ids)] == existing.token_ids
                )
            ]

            new_entry = PrefixEntry(
                entry_id=entry_id,
                kind=kind,
                token_ids=toks_tuple,
                global_owner_id=entry_id,
                global_kv=global_kv,
                ring_kv=ring_kv,
                conv_states=conv_states,
                hidden_tail=h_copy,
                last_logits=l_copy,
                created_at=now,
                last_used_at=now,
                hit_count=0,
                ring_conv_hidden_bytes=ring_conv_hidden_bytes,
                global_bytes=global_bytes,
            )
            self._entries[entry_id] = new_entry
            self.stores += 1

            # Re-bind strict-prefix entries (e.g. "system") to zero-copy slices BEFORE dropping superseded owners
            for existing in self._entries.values():
                if existing.entry_id == entry_id or existing.entry_id in superseded_ids:
                    continue
                L_ex = len(existing.token_ids)
                if L_ex < L and toks_tuple[:L_ex] == existing.token_ids:
                    existing.global_kv = _slice_global_kv(global_kv, L_ex)
                    existing.global_owner_id = entry_id

            for eid in superseded_ids:
                self._evict_entry_unlocked(eid)

            # Cost-aware eviction protecting system checkpoints and recent long prefixes
            while self._total_bytes_unlocked() > self.max_bytes:
                candidates = [e for e in self._entries.values() if e.entry_id != entry_id]
                if not candidates:
                    self._entries.pop(entry_id, None)
                    return False
                victim = min(
                    candidates,
                    key=lambda e: (
                        1 if e.kind == "system" else 0,
                        e.last_used_at + min(len(e.token_ids) / 100.0, 300.0),
                    ),
                )
                self._evict_entry_unlocked(victim.entry_id)

        return True

    def clear(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
        mx.clear_cache()
        return n

    def stats_dict(self) -> dict[str, Any]:
        with self._lock:
            total_b = self._total_bytes_unlocked()
            return {
                "enabled": True,
                "entries": len(self._entries),
                "hits": self.hits,
                "misses": self.misses,
                "exact_hits": self.exact_hits,
                "saved_tokens": self.saved_tokens,
                "stores": self.stores,
                "evictions": self.evictions,
                "memory_bytes": total_b,
                "memory_gib": round(total_b / (1024**3), 3),
                "max_gib": round(self.max_bytes / (1024**3), 2),
                "min_cache_tokens": self.min_cache_tokens,
            }
