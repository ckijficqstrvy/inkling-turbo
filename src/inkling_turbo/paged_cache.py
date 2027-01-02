# SPDX-License-Identifier: Apache-2.0
"""Unified Hybrid Paged KV Pool, 64-Token Radix Prefix Tree (0-Copy), and SSD KV Offload.

Tailored specifically for Thinking Machines Lab's Inkling-2-Mini (`inkling2_loop`):
  - 8 Global visits: 64-token paged FWHT-128 k8v4 + Quest bounds (`0.797 MiB/page`),
    100% immutable once full -> 0-Copy shared across concurrent users via refcounting.
  - 40 SWA Ring visits (`W=1024`): per-slot ring pool (BF16 or INT8) + exact BoundarySnapshot
    and TerminalSnapshot restoration so SWA never drifts on prefix hits.
  - 48 x 4 ShortConv states: per-slot `[MAX_SLOTS, 3, C]` float32 pools updated in-place.

All writes to pre-allocated Metal pools strictly use in-place Metal 4 kernels from
`kernels/paged_kv.py` — never MLX slice assignment — guaranteeing zero full-pool copies.
"""

from __future__ import annotations

import collections
import hashlib
import logging
import math
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from .config import TextConfig
from .kernels.paged_kv import (
    conv_state_pool_write_slot_inplace,
    paged_k8v4_copy_raw_pages_inplace,
    paged_k8v4_update_bounds,
    ring_extract_ordered,
    ring_write_chunk_inplace,
)

log = logging.getLogger(__name__)

PAGE_SIZE = 64


class KVPoolExhaustedError(RuntimeError):
    """Raised when the HybridPagedKVPool has no free pages or active slots after eviction."""


def chain_hash_blocks(token_ids: list[int], page_size: int = PAGE_SIZE) -> list[bytes]:
    """Return chained 16-byte BLAKE2b hashes for every complete `page_size`-token block."""
    n_blocks = len(token_ids) // page_size
    if n_blocks <= 0:
        return []
    out: list[bytes] = []
    prev = b"\x00" * 16
    pack = struct.Struct(f"<{page_size}I").pack
    for i in range(n_blocks):
        base = i * page_size
        h = hashlib.blake2b(digest_size=16)
        h.update(prev)
        h.update(pack(*(int(t) & 0xFFFFFFFF for t in token_ids[base : base + page_size])))
        prev = h.digest()
        out.append(prev)
    return out


def hash_token_slice(prefix_hash: bytes, token_slice: list[int]) -> bytes:
    """Hash a non-aligned tail slice (`1..63` tokens) chained from `prefix_hash`."""
    h = hashlib.blake2b(digest_size=16)
    h.update(prefix_hash)
    h.update(struct.pack("<I", len(token_slice)))
    if token_slice:
        h.update(struct.pack(f"<{len(token_slice)}I", *(int(t) & 0xFFFFFFFF for t in token_slice)))
    return h.digest()


@dataclass
class BoundarySnapshot:
    """Exact SWA + 48x4 ShortConv state captured at an exact sequence length."""

    seq_len: int
    n_swa: int
    swa_dtype: str  # "bf16" | "int8"
    # Per SWA visit (0..num_swa-1): (k, v) if bf16 else (k_q, k_s, v_q, v_s)
    swa_states: list[tuple[mx.array, ...]]
    # Per visit (0..num_visits-1): 4 conv arrays each (1, 3, C) float32
    conv_states: list[tuple[mx.array, mx.array, mx.array, mx.array]]
    nbytes: int
    last_used: float = field(default_factory=time.monotonic)
    hit_count: int = 0


@dataclass
class TerminalSnapshot:
    """Exact non-64-aligned turn-end checkpoint (for 0-waste multi-turn Agent continuation)."""

    rem_len: int  # 1..63
    tail_hash: bytes
    boundary: BoundarySnapshot
    # Per Global visit (0..num_global-1): (k_q, k_s, v_q, v_s, p_min, p_max) for the 1 partial page
    tail_pages: list[tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]]
    nbytes: int
    last_used: float = field(default_factory=time.monotonic)
    hit_count: int = 0


@dataclass
class RadixNode:
    block_hash: bytes
    parent: Optional["RadixNode"]
    depth_pages: int
    phys_page: int = -1
    refcount: int = 0
    last_used: float = field(default_factory=time.monotonic)
    hit_count: int = 0
    children: dict[bytes, "RadixNode"] = field(default_factory=dict)
    snapshot: Optional[BoundarySnapshot] = None
    terminal_children: dict[bytes, TerminalSnapshot] = field(default_factory=dict)
    disk_key: Optional[str] = None


@dataclass
class PagedSequenceState:
    """Mutable per-request KV allocation state inside HybridPagedKVPool."""

    seq_id: int
    slot_id: int
    seq_len: int = 0
    # Logical page i -> physical Global page id
    block_table: list[int] = field(default_factory=list)
    # Parallel list: RadixNode if page i is shared/committed in RadixPrefixTree, else None (private)
    radix_nodes: list[Optional[RadixNode]] = field(default_factory=list)
    # Prefix cache diagnostics
    cached_tokens: int = 0
    cache_hit_type: str = "miss"  # "miss" | "radix_ram" | "terminal_ram" | "disk"
    # SWA ring cursor state (uniform across all 40 SWA visits!)
    ring_window: int = 1024

    @property
    def ring_write_pos(self) -> int:
        return self.seq_len % self.ring_window

    def ring_meta_after_append(self, added: int = 1) -> tuple[int, int, int, int]:
        """Return (slot_id, n_valid, oldest, full) after appending `added` tokens."""
        new_tot = self.seq_len + added
        n = min(new_tot, self.ring_window)
        full = int(new_tot >= self.ring_window)
        oldest = (new_tot % self.ring_window) if full else 0
        return self.slot_id, n, oldest, full

    def ring_meta_current(self) -> tuple[int, int, int, int]:
        n = min(self.seq_len, self.ring_window)
        full = int(self.seq_len >= self.ring_window)
        oldest = (self.seq_len % self.ring_window) if full else 0
        return self.slot_id, n, oldest, full


# =============================================================================
# Optional Async SSD L2 Prefix Cache Offload (MLX-Thread-Safe via NumPy Queue)
# =============================================================================


def _mx_to_np_raw(arr: mx.array) -> tuple[np.ndarray, str]:
    """Copy MLX array to host NumPy without losing bfloat16 bits."""
    if arr.dtype == mx.bfloat16:
        return np.array(arr.view(mx.uint16), copy=True), "bf16"
    return np.array(arr, copy=True), str(arr.dtype).split(".")[-1]


def _np_raw_to_mx(arr: np.ndarray, dtype_tag: str) -> mx.array:
    if dtype_tag == "bf16":
        return mx.array(arr).view(mx.bfloat16)
    return mx.array(arr)


class DiskKVOffload:
    """Async safetensors SSD L2 cache for evicted Radix prefix + TerminalSnapshot checkpoints.

    Supports:
      - Aligned 64-token BoundarySnapshots (key: `<block_hash_hex>`)
      - Non-64-aligned multi-turn TerminalSnapshots (key: `<anchor_hex>__t<rem>__<tail_hex>`)
      - Zero-race read-through for in-flight saves (instant `A -> B -> A` multi-conversation hits)
    """

    def __init__(self, cache_dir: str | Path, max_gib: float = 24.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(64 * 1024 * 1024, int(float(max_gib) * (1024**3)))
        self._queue: queue.Queue[Optional[tuple[str, dict[str, np.ndarray], dict[str, str]]]] = queue.Queue(
            maxsize=8
        )
        self._lock = threading.Lock()
        self._index: dict[str, tuple[Path, int, float]] = {}
        # In-flight saves not yet flushed to disk (prevents miss on rapid A -> B -> A switch)
        self._pending: dict[str, tuple[dict[str, np.ndarray], dict[str, str]]] = {}
        # anchor_hex -> list[(rem_len, tail_hash_hex, disk_key)]
        self._term_by_anchor: dict[str, list[tuple[int, str, str]]] = {}
        self._total_bytes = 0
        self._scan_existing()
        self._thread = threading.Thread(target=self._writer_loop, name="kv-disk-offload", daemon=True)
        self._thread.start()

    @staticmethod
    def make_terminal_key(anchor_hex: str, rem_len: int, tail_hash_hex: str) -> str:
        return f"{anchor_hex}__t{int(rem_len)}__{tail_hash_hex}"

    @staticmethod
    def _parse_terminal_key(key: str) -> Optional[tuple[str, int, str]]:
        parts = key.split("__")
        if len(parts) != 3 or not parts[1].startswith("t"):
            return None
        try:
            rem = int(parts[1][1:])
        except ValueError:
            return None
        return parts[0], rem, parts[2]

    def _register_terminal_locked(self, key: str) -> None:
        parsed = self._parse_terminal_key(key)
        if parsed is None:
            return
        anchor_hex, rem, tail_hex = parsed
        lst = self._term_by_anchor.setdefault(anchor_hex, [])
        if not any(k == key for _, _, k in lst):
            lst.append((rem, tail_hex, key))

    def _unregister_terminal_locked(self, key: str) -> None:
        parsed = self._parse_terminal_key(key)
        if parsed is None:
            return
        anchor_hex, _, _ = parsed
        lst = self._term_by_anchor.get(anchor_hex)
        if not lst:
            return
        lst[:] = [item for item in lst if item[2] != key]
        if not lst:
            self._term_by_anchor.pop(anchor_hex, None)

    def _scan_existing(self) -> None:
        for p in self.cache_dir.glob("*.safetensors"):
            try:
                st = p.stat()
                key = p.stem
                self._index[key] = (p, st.st_size, st.st_mtime)
                self._register_terminal_locked(key)
                self._total_bytes += st.st_size
            except OSError:
                continue
        self._enforce_cap_locked()

    def _enforce_cap_locked(self) -> None:
        if self._total_bytes <= self.max_bytes:
            return
        ordered = sorted(self._index.items(), key=lambda kv: kv[1][2])
        for key, (path, sz, _) in ordered:
            if self._total_bytes <= self.max_bytes:
                break
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            self._index.pop(key, None)
            self._unregister_terminal_locked(key)
            self._total_bytes = max(0, self._total_bytes - sz)

    def has(self, key: str) -> bool:
        with self._lock:
            return key in self._index or key in self._pending

    def terminal_candidates(self, anchor_hex: str) -> list[tuple[int, str, str]]:
        """Return [(rem_len, tail_hash_hex, disk_key), ...] for an anchor hash."""
        with self._lock:
            return list(self._term_by_anchor.get(anchor_hex, ()))

    def submit_save(
        self,
        key: str,
        tensors: dict[str, np.ndarray],
        metadata: dict[str, str],
    ) -> bool:
        with self._lock:
            if key in self._index or key in self._pending:
                return True
            self._pending[key] = (tensors, metadata)
            self._register_terminal_locked(key)
        try:
            self._queue.put_nowait((key, tensors, metadata))
            return True
        except queue.Full:
            with self._lock:
                self._pending.pop(key, None)
                if key not in self._index:
                    self._unregister_terminal_locked(key)
            return False

    def load(self, key: str) -> Optional[tuple[dict[str, np.ndarray], dict[str, str]]]:
        with self._lock:
            pend = self._pending.get(key)
            if pend is not None:
                return pend
            entry = self._index.get(key)
            if entry is None:
                return None
            path, sz, _ = entry
            self._index[key] = (path, sz, time.time())
        try:
            from safetensors import safe_open

            tensors: dict[str, np.ndarray] = {}
            with safe_open(str(path), framework="numpy") as f:
                meta = dict(f.metadata() or {})
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
            return tensors, meta
        except Exception as exc:
            log.warning("DiskKVOffload load failed for %s: %s", key, exc)
            return None

    def _writer_loop(self) -> None:
        from safetensors.numpy import save_file

        while True:
            item = self._queue.get()
            if item is None:
                break
            key, tensors, metadata = item
            tmp_path = self.cache_dir / f".{key}.tmp.{os.getpid()}"
            final_path = self.cache_dir / f"{key}.safetensors"
            try:
                save_file(tensors, str(tmp_path), metadata=metadata)
                os.replace(tmp_path, final_path)
                sz = final_path.stat().st_size
                with self._lock:
                    self._index[key] = (final_path, sz, time.time())
                    self._register_terminal_locked(key)
                    self._pending.pop(key, None)
                    self._total_bytes += sz
                    self._enforce_cap_locked()
            except Exception as exc:
                log.warning("DiskKVOffload save failed for %s: %s", key, exc)
                with self._lock:
                    self._pending.pop(key, None)
                    if key not in self._index:
                        self._unregister_terminal_locked(key)
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._index),
                "total_mib": round(self._total_bytes / (1024**2), 2),
                "max_gib": round(self.max_bytes / (1024**3), 2),
            }


# =============================================================================
# HybridPagedKVPool + RadixPrefixTree
# =============================================================================


class HybridPagedKVPool:
    """Unified zero-copy Metal KV Pool + 64-token Radix Prefix Tree for Inkling-2-Mini."""

    def __init__(
        self,
        config: TextConfig,
        *,
        max_slots: int = 4,
        kv_pool_gib: float = 3.8,
        prefix_cache_max_gib: float = 2.0,
        swa_kv_dtype: str = "bf16",
        sparse_budget: int = 0,
        num_global_pages: Optional[int] = None,
        disk_offload_dir: Optional[str | Path] = None,
        disk_kv_max_gib: float = 24.0,
        disk_min_offload_tokens: int = 1024,
    ) -> None:
        self.config = config
        self.disk_min_offload_tokens = max(0, int(disk_min_offload_tokens))
        self.max_slots = max(1, int(max_slots))
        self.window = int(config.sliding_window_size)
        self.swa_kv_dtype = "int8" if str(swa_kv_dtype).strip().lower() == "int8" else "bf16"
        self.sparse_budget = int(sparse_budget)
        self.prefix_checkpoint_budget_bytes = max(
            128 * 1024 * 1024, int(float(prefix_cache_max_gib) * (1024**3))
        )

        # Map all 48 visits -> SWA index (0..39) or Global index (0..7)
        self.num_visits = len(config.layer_indices)
        self.visit_is_sliding: list[bool] = [
            config.layer_is_sliding(idx) for idx in config.layer_indices
        ]
        self.visit_to_swa: list[int] = []
        self.visit_to_global: list[int] = []
        swa_cnt = 0
        glob_cnt = 0
        for is_s in self.visit_is_sliding:
            if is_s:
                self.visit_to_swa.append(swa_cnt)
                self.visit_to_global.append(-1)
                swa_cnt += 1
            else:
                self.visit_to_swa.append(-1)
                self.visit_to_global.append(glob_cnt)
                glob_cnt += 1
        self.num_swa = swa_cnt
        self.num_global = glob_cnt

        self.n_kv_swa = int(config.swa_num_key_value_heads)
        self.n_kv_glob = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.hidden_size = int(config.hidden_size)
        self.conv_taps = max(1, int(config.sconv_kernel_size) - 1)

        # Exact bytes per Global page across all Global visits (k8v4 + Quest bounds)
        # k_q: 64*128*1, k_s: 64*2, v_q: 64*64*1, v_s: 64*2, p_min: 128*2, p_max: 128*2
        self.bytes_per_global_page = (
            self.num_global
            * self.n_kv_glob
            * (PAGE_SIZE * 128 + PAGE_SIZE * 2 + PAGE_SIZE * 64 + PAGE_SIZE * 2 + 128 * 2 + 128 * 2)
        )
        # Exact bytes for SWA + Conv pools across max_slots
        if self.swa_kv_dtype == "int8":
            swa_per_slot = self.num_swa * self.n_kv_swa * self.window * (2 * 128 + 2 * 2)
        else:
            swa_per_slot = self.num_swa * self.n_kv_swa * self.window * (2 * 128 * 2)
        kv_ch = self.n_kv_swa * self.head_dim
        conv_per_slot = self.num_visits * self.conv_taps * (2 * kv_ch + 2 * self.hidden_size) * 4
        fixed_pool_bytes = self.max_slots * (swa_per_slot + conv_per_slot)

        if num_global_pages is not None:
            self.num_pages = max(16, int(num_global_pages))
        else:
            target_bytes = int(float(kv_pool_gib) * (1024**3))
            avail_global_bytes = max(32 * self.bytes_per_global_page, target_bytes - fixed_pool_bytes)
            self.num_pages = max(32, avail_global_bytes // max(1, self.bytes_per_global_page))

        self.total_pool_bytes = fixed_pool_bytes + self.num_pages * self.bytes_per_global_page

        # ------------------------------------------------------------------
        # 1. Pre-allocate contiguous Metal buffers ONCE (never mutated via Python slicing!)
        # ------------------------------------------------------------------
        self.global_k_q: list[mx.array] = []
        self.global_k_s: list[mx.array] = []
        self.global_v_q: list[mx.array] = []
        self.global_v_s: list[mx.array] = []
        self.global_p_min: list[mx.array] = []
        self.global_p_max: list[mx.array] = []
        for _ in range(self.num_global):
            self.global_k_q.append(
                mx.contiguous(mx.zeros((self.num_pages, self.n_kv_glob, PAGE_SIZE, self.head_dim), dtype=mx.int8))
            )
            self.global_k_s.append(
                mx.contiguous(mx.zeros((self.num_pages, self.n_kv_glob, PAGE_SIZE), dtype=mx.float16))
            )
            self.global_v_q.append(
                mx.contiguous(mx.zeros((self.num_pages, self.n_kv_glob, PAGE_SIZE, self.head_dim // 2), dtype=mx.uint8))
            )
            self.global_v_s.append(
                mx.contiguous(mx.zeros((self.num_pages, self.n_kv_glob, PAGE_SIZE), dtype=mx.float16))
            )
            self.global_p_min.append(
                mx.contiguous(mx.zeros((self.num_pages, self.n_kv_glob, self.head_dim), dtype=mx.float16))
            )
            self.global_p_max.append(
                mx.contiguous(mx.zeros((self.num_pages, self.n_kv_glob, self.head_dim), dtype=mx.float16))
            )

        self.swa_k: list[mx.array] = []
        self.swa_v: list[mx.array] = []
        self.swa_k_s: Optional[list[mx.array]] = [] if self.swa_kv_dtype == "int8" else None
        self.swa_v_s: Optional[list[mx.array]] = [] if self.swa_kv_dtype == "int8" else None
        for _ in range(self.num_swa):
            if self.swa_kv_dtype == "int8":
                self.swa_k.append(
                    mx.contiguous(mx.zeros((self.max_slots, self.n_kv_swa, self.window, self.head_dim), dtype=mx.int8))
                )
                self.swa_v.append(
                    mx.contiguous(mx.zeros((self.max_slots, self.n_kv_swa, self.window, self.head_dim), dtype=mx.int8))
                )
                assert self.swa_k_s is not None and self.swa_v_s is not None
                self.swa_k_s.append(
                    mx.contiguous(mx.zeros((self.max_slots, self.n_kv_swa, self.window), dtype=mx.float16))
                )
                self.swa_v_s.append(
                    mx.contiguous(mx.zeros((self.max_slots, self.n_kv_swa, self.window), dtype=mx.float16))
                )
            else:
                self.swa_k.append(
                    mx.contiguous(mx.zeros((self.max_slots, self.n_kv_swa, self.window, self.head_dim), dtype=mx.bfloat16))
                )
                self.swa_v.append(
                    mx.contiguous(mx.zeros((self.max_slots, self.n_kv_swa, self.window, self.head_dim), dtype=mx.bfloat16))
                )

        # 48 visits x 4 conv state pools: [0]=k_sconv, [1]=v_sconv, [2]=attn_sconv, [3]=mlp_sconv
        self.conv_pools: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
        for v in range(self.num_visits):
            n_kv = self.n_kv_swa if self.visit_is_sliding[v] else self.n_kv_glob
            c_kv = n_kv * self.head_dim
            self.conv_pools.append(
                (
                    mx.contiguous(mx.zeros((self.max_slots, self.conv_taps, c_kv), dtype=mx.float32)),
                    mx.contiguous(mx.zeros((self.max_slots, self.conv_taps, c_kv), dtype=mx.float32)),
                    mx.contiguous(mx.zeros((self.max_slots, self.conv_taps, self.hidden_size), dtype=mx.float32)),
                    mx.contiguous(mx.zeros((self.max_slots, self.conv_taps, self.hidden_size), dtype=mx.float32)),
                )
            )

        # Materialize all pre-allocated Metal buffers once up front
        init_arrs: list[mx.array] = [
            *self.global_k_q, *self.global_k_s, *self.global_v_q, *self.global_v_s,
            *self.global_p_min, *self.global_p_max,
            *self.swa_k, *self.swa_v,
        ]
        if self.swa_k_s is not None and self.swa_v_s is not None:
            init_arrs.extend(self.swa_k_s)
            init_arrs.extend(self.swa_v_s)
        for tup in self.conv_pools:
            init_arrs.extend(tup)
        mx.eval(*init_arrs)

        # ------------------------------------------------------------------
        # 2. Free lists, RadixPrefixTree, checkpoint LRU, and optional SSD Offload
        # ------------------------------------------------------------------
        self.free_pages: collections.deque[int] = collections.deque(range(self.num_pages))
        self.free_slots: collections.deque[int] = collections.deque(range(self.max_slots))
        self._next_seq_id = 1

        self.radix_root = RadixNode(block_hash=b"", parent=None, depth_pages=0, phys_page=-1)
        self._radix_nodes_count = 0
        self._checkpoint_bytes = 0
        # Track nodes that carry either a BoundarySnapshot or TerminalSnapshot for LRU trimming
        self._snapshot_nodes: list[RadixNode] = []

        self.disk_offload: Optional[DiskKVOffload] = (
            DiskKVOffload(disk_offload_dir, max_gib=disk_kv_max_gib)
            if disk_offload_dir is not None
            else None
        )

        # Telemetry counters
        self.prefix_hits = 0
        self.prefix_misses = 0
        self.prefix_saved_tokens = 0
        self.terminal_hits = 0
        self.disk_hits = 0
        self.evicted_pages = 0
        self.deduped_pages = 0

    # ------------------------------------------------------------------
    # Pool Diagnostics
    # ------------------------------------------------------------------

    @property
    def active_slots(self) -> int:
        return self.max_slots - len(self.free_slots)

    @property
    def used_pages(self) -> int:
        return self.num_pages - len(self.free_pages)

    def pinned_pages(self) -> int:
        """Count pages currently held by active sequences (not evictable)."""
        pinned = self.used_pages - self._radix_nodes_count
        # Add radix nodes with refcount > 0
        stack = list(self.radix_root.children.values())
        while stack:
            n = stack.pop()
            if n.refcount > 0:
                pinned += 1
            stack.extend(n.children.values())
        return max(0, pinned)

    def evictable_pages(self) -> int:
        """Count radix-cached pages that have refcount == 0 and can be reclaimed immediately."""
        return max(0, self.used_pages - self.pinned_pages())

    def utilization(self) -> float:
        """Fraction of Global pages pinned by currently running sequences (0.0..1.0)."""
        if self.num_pages <= 0:
            return 0.0
        return self.pinned_pages() / float(self.num_pages)

    def stats(self) -> dict[str, Any]:
        pinned = self.pinned_pages()
        return {
            "max_slots": self.max_slots,
            "active_slots": self.active_slots,
            "num_pages": self.num_pages,
            "max_tokens_capacity": self.num_pages * PAGE_SIZE,
            "used_pages": self.used_pages,
            "pinned_pages": pinned,
            "radix_cached_pages": self._radix_nodes_count,
            "free_pages": len(self.free_pages),
            "utilization": round(pinned / max(1, self.num_pages), 4),
            "pool_gib": round(self.total_pool_bytes / (1024**3), 3),
            "checkpoint_mib": round(self._checkpoint_bytes / (1024**2), 2),
            "swa_kv_dtype": self.swa_kv_dtype,
            "prefix_hits": self.prefix_hits,
            "prefix_saved_tokens": self.prefix_saved_tokens,
            "terminal_hits": self.terminal_hits,
            "disk_hits": self.disk_hits,
            "prefix_misses": self.prefix_misses,
            "evicted_pages": self.evicted_pages,
            "deduped_pages": self.deduped_pages,
            "disk_offload": self.disk_offload.stats() if self.disk_offload is not None else None,
        }

    # ------------------------------------------------------------------
    # Low-Level Slot & Page Allocators + LRU Radix Eviction
    # ------------------------------------------------------------------

    def can_allocate(self, need_pages: int, need_slot: bool = True) -> bool:
        if need_slot and not self.free_slots:
            return False
        return (len(self.free_pages) + self.evictable_pages()) >= need_pages

    @staticmethod
    def _radix_leaf_retention_score(node: RadixNode) -> float:
        """Benefit-aware retention score (higher = more valuable to keep, lower = evict first).

        Combines recency with reuse frequency, prefill rebuild depth, and checkpoint anchor
        value so hot shared Agent prefixes survive bursts of 1-shot shallow chatter while still
        aging out naturally when truly stale. Equal-depth zero-hit leaves degrade to pure LRU.
        """
        freq_bonus = min(300.0, 45.0 * math.log1p(max(0, node.hit_count)))
        depth_bonus = min(180.0, float(max(0, node.depth_pages)) * 2.5)
        anchor_bonus = 30.0 if (node.snapshot is not None or node.terminal_children) else 0.0
        return node.last_used + freq_bonus + depth_bonus + anchor_bonus

    def _evict_radix_pages(self, needed: int) -> int:
        """Evict lowest-benefit unpinned leaf RadixNodes (refcount == 0) until `needed` pages are freed."""
        freed = 0
        while freed < needed:
            # Find all evictable leaf nodes (refcount == 0 and no children)
            leaves: list[RadixNode] = []
            stack = list(self.radix_root.children.values())
            while stack:
                node = stack.pop()
                if node.children:
                    stack.extend(node.children.values())
                elif node.refcount == 0:
                    leaves.append(node)
            if not leaves:
                break
            # Evict lowest-benefit leaves first (recency + reuse frequency + depth rebuild cost)
            leaves.sort(key=self._radix_leaf_retention_score)
            for leaf in leaves:
                if freed >= needed:
                    break
                if leaf.refcount > 0 or leaf.children:
                    continue
                self._detach_node_snapshots(leaf, offload=True)
                parent = leaf.parent
                if parent is not None:
                    parent.children.pop(leaf.block_hash, None)
                self.free_pages.append(leaf.phys_page)
                self._radix_nodes_count -= 1
                self.evicted_pages += 1
                freed += 1
        return freed

    def allocate_pages(self, count: int) -> list[int]:
        if count <= 0:
            return []
        if len(self.free_pages) < count:
            self._evict_radix_pages(count - len(self.free_pages))
        if len(self.free_pages) < count:
            raise KVPoolExhaustedError(
                f"Need {count} Global KV pages, only {len(self.free_pages)} available after eviction"
            )
        return [self.free_pages.popleft() for _ in range(count)]

    def _zero_slot_conv(self, slot_id: int) -> None:
        deps = []
        for v in range(self.num_visits):
            for cidx in range(4):
                deps.append(conv_state_pool_write_slot_inplace(self.conv_pools[v][cidx], slot_id, None))
        mx.eval(*deps)

    # ------------------------------------------------------------------
    # Exact BoundarySnapshot & TerminalSnapshot Capture / Restore
    # ------------------------------------------------------------------

    def capture_boundary_snapshot(self, slot_id: int, seq_len: int) -> BoundarySnapshot:
        """Extract exact chronological SWA ring + 48x4 Conv states for `slot_id`."""
        n_swa = min(seq_len, self.window)
        full = seq_len >= self.window
        oldest = (seq_len % self.window) if full else 0

        swa_states: list[tuple[mx.array, ...]] = []
        eval_list: list[mx.array] = []
        nbytes = 0

        for s in range(self.num_swa):
            if n_swa <= 0:
                empty = mx.zeros((1, self.n_kv_swa, 0, self.head_dim), dtype=mx.bfloat16)
                swa_states.append((empty, empty))
                continue
            ks_p = self.swa_k_s[s] if self.swa_k_s is not None else None
            vs_p = self.swa_v_s[s] if self.swa_v_s is not None else None
            # Extract chronologically ordered BF16 tensors (exact for BF16; already dequantized for INT8)
            ek, ev = ring_extract_ordered(
                self.swa_k[s],
                self.swa_v[s],
                slot_id,
                n_swa,
                oldest,
                self.window,
                mx.bfloat16,
                k_s_pool=ks_p,
                v_s_pool=vs_p,
            )
            swa_states.append((ek, ev))
            eval_list.extend((ek, ev))
            nbytes += int(ek.nbytes + ev.nbytes)

        conv_states: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
        for v in range(self.num_visits):
            c0 = mx.array(self.conv_pools[v][0][slot_id : slot_id + 1])
            c1 = mx.array(self.conv_pools[v][1][slot_id : slot_id + 1])
            c2 = mx.array(self.conv_pools[v][2][slot_id : slot_id + 1])
            c3 = mx.array(self.conv_pools[v][3][slot_id : slot_id + 1])
            conv_states.append((c0, c1, c2, c3))
            eval_list.extend((c0, c1, c2, c3))
            nbytes += int(c0.nbytes + c1.nbytes + c2.nbytes + c3.nbytes)

        if eval_list:
            mx.eval(*eval_list)

        return BoundarySnapshot(
            seq_len=seq_len,
            n_swa=n_swa,
            swa_dtype=self.swa_kv_dtype,
            swa_states=swa_states,
            conv_states=conv_states,
            nbytes=nbytes,
        )

    def restore_boundary_snapshot(self, slot_id: int, snap: BoundarySnapshot) -> None:
        """Restore `snap` in-place into `slot_id`'s SWA Ring and 48x4 Conv pools."""
        deps: list[mx.array] = []
        # Note: after restoring ordered `n_swa` tokens starting at pos 0, if `seq_len >= window`
        # the ring starts at `(seq_len - n_swa) % window == seq_len % window` so physical slots
        # align identically with `ring_meta_current()` (`oldest = seq_len % window`)!
        start_pos = (snap.seq_len - snap.n_swa) % self.window if snap.n_swa > 0 else 0

        if snap.n_swa > 0:
            for s in range(self.num_swa):
                ek, ev = snap.swa_states[s][0], snap.swa_states[s][1]
                ks_p = self.swa_k_s[s] if self.swa_k_s is not None else None
                vs_p = self.swa_v_s[s] if self.swa_v_s is not None else None
                deps.append(
                    ring_write_chunk_inplace(
                        self.swa_k[s],
                        self.swa_v[s],
                        ek,
                        ev,
                        slot_id,
                        start_pos,
                        self.window,
                        k_s_pool=ks_p,
                        v_s_pool=vs_p,
                    )
                )

        for v in range(self.num_visits):
            c_tup = snap.conv_states[v]
            for cidx in range(4):
                deps.append(conv_state_pool_write_slot_inplace(self.conv_pools[v][cidx], slot_id, c_tup[cidx]))

        if deps:
            mx.eval(*deps)
        snap.last_used = time.monotonic()

    def _capture_tail_page(self, phys_page: int) -> tuple[list[tuple[mx.array, ...]], int]:
        pages: list[tuple[mx.array, ...]] = []
        eval_list: list[mx.array] = []
        nbytes = 0
        for g in range(self.num_global):
            kq = mx.array(self.global_k_q[g][phys_page : phys_page + 1])
            ks = mx.array(self.global_k_s[g][phys_page : phys_page + 1])
            vq = mx.array(self.global_v_q[g][phys_page : phys_page + 1])
            vs = mx.array(self.global_v_s[g][phys_page : phys_page + 1])
            pmn = mx.array(self.global_p_min[g][phys_page : phys_page + 1])
            pmx = mx.array(self.global_p_max[g][phys_page : phys_page + 1])
            pages.append((kq, ks, vq, vs, pmn, pmx))
            eval_list.extend((kq, ks, vq, vs, pmn, pmx))
            nbytes += int(kq.nbytes + ks.nbytes + vq.nbytes + vs.nbytes + pmn.nbytes + pmx.nbytes)
        mx.eval(*eval_list)
        return pages, nbytes

    def _restore_tail_page(self, dst_phys_page: int, tail_pages: list[tuple[mx.array, ...]]) -> None:
        dst_idx = mx.array([dst_phys_page], dtype=mx.int32)
        deps = []
        for g in range(self.num_global):
            kq, ks, vq, vs, pmn, pmx = tail_pages[g]
            deps.append(
                paged_k8v4_copy_raw_pages_inplace(
                    self.global_k_q[g], self.global_k_s[g],
                    self.global_v_q[g], self.global_v_s[g],
                    self.global_p_min[g], self.global_p_max[g],
                    kq, ks, vq, vs, pmn, pmx,
                    dst_idx,
                )
            )
        mx.eval(*deps)

    def _serialize_boundary_to_dict(
        self,
        snap: BoundarySnapshot,
        tensors: dict[str, np.ndarray],
        dtypes_meta: dict[str, str],
    ) -> None:
        """Serialize chronological BF16 SWA (ek, ev) + 48x4 ShortConv into safetensors dict."""
        dtypes_meta["swa_format"] = "bf16_pair"
        for s in range(self.num_swa):
            ek, ev = snap.swa_states[s][0], snap.swa_states[s][1]
            for name, arr in (("k", ek), ("v", ev)):
                np_arr, dt = _mx_to_np_raw(arr)
                kname = f"s{s}_{name}"
                tensors[kname] = np_arr
                dtypes_meta[f"dt_{kname}"] = dt
        for v in range(self.num_visits):
            for cidx in range(4):
                np_arr, dt = _mx_to_np_raw(snap.conv_states[v][cidx])
                kname = f"c{v}_{cidx}"
                tensors[kname] = np_arr
                dtypes_meta[f"dt_{kname}"] = dt

    def _deserialize_boundary_from_dict(
        self,
        tensors: dict[str, np.ndarray],
        meta: dict[str, str],
        seq_len: int,
        n_swa: int,
    ) -> Optional[BoundarySnapshot]:
        """Reconstruct portable BoundarySnapshot from safetensors dict (compatible with bf16 & int8 SWA pools)."""
        swa_states: list[tuple[mx.array, ...]] = []
        for s in range(self.num_swa):
            if f"s{s}_k" not in tensors or f"s{s}_v" not in tensors:
                return None
            ek = _np_raw_to_mx(tensors[f"s{s}_k"], meta.get(f"dt_s{s}_k", "bf16"))
            ev = _np_raw_to_mx(tensors[f"s{s}_v"], meta.get(f"dt_s{s}_v", "bf16"))
            swa_states.append((ek, ev))
        conv_states: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
        for v in range(self.num_visits):
            conv_states.append(
                tuple(
                    _np_raw_to_mx(tensors[f"c{v}_{cidx}"], meta.get(f"dt_c{v}_{cidx}", "float32"))
                    for cidx in range(4)
                )  # type: ignore[arg-type]
            )
        snap_nbytes = sum(int(arr.nbytes) for tup in swa_states for arr in tup) + sum(
            int(c.nbytes) for tup in conv_states for c in tup
        )
        return BoundarySnapshot(
            seq_len=seq_len,
            n_swa=n_swa,
            swa_dtype=self.swa_kv_dtype,
            swa_states=swa_states,
            conv_states=conv_states,
            nbytes=snap_nbytes,
        )

    def _collect_node_path_pages(self, node: RadixNode) -> list[int]:
        path_pages: list[int] = []
        cur: Optional[RadixNode] = node
        while cur is not None and cur.parent is not None:
            path_pages.append(cur.phys_page)
            cur = cur.parent
        path_pages.reverse()
        return path_pages

    def _offload_node_to_disk(self, node: RadixNode) -> None:
        if self.disk_offload is None or node.snapshot is None or node.depth_pages <= 0:
            return
        if node.snapshot.seq_len < self.disk_min_offload_tokens:
            return
        key = node.block_hash.hex()
        if self.disk_offload.has(key):
            node.disk_key = key
            return
        path_pages = self._collect_node_path_pages(node)
        idx_arr = mx.array(path_pages, dtype=mx.int32)

        tensors: dict[str, np.ndarray] = {}
        dtypes_meta: dict[str, str] = {
            "kind": "boundary",
            "seq_len": str(node.snapshot.seq_len),
            "n_swa": str(node.snapshot.n_swa),
            "num_pages": str(len(path_pages)),
            "num_global": str(self.num_global),
            "num_swa": str(self.num_swa),
            "num_visits": str(self.num_visits),
        }
        for g in range(self.num_global):
            for name, pool in (
                ("kq", self.global_k_q[g]),
                ("ks", self.global_k_s[g]),
                ("vq", self.global_v_q[g]),
                ("vs", self.global_v_s[g]),
                ("pmn", self.global_p_min[g]),
                ("pmx", self.global_p_max[g]),
            ):
                np_arr, dt = _mx_to_np_raw(pool[idx_arr])
                kname = f"g{g}_{name}"
                tensors[kname] = np_arr
                dtypes_meta[f"dt_{kname}"] = dt
        self._serialize_boundary_to_dict(node.snapshot, tensors, dtypes_meta)

        if self.disk_offload.submit_save(key, tensors, dtypes_meta):
            node.disk_key = key

    def _offload_terminal_to_disk(self, anchor: RadixNode, ts: TerminalSnapshot) -> None:
        """Spill a non-64-aligned multi-turn TerminalSnapshot (full pages + partial tail + SWA/Conv) to SSD."""
        if self.disk_offload is None:
            return
        seq_len = ts.boundary.seq_len
        if seq_len < self.disk_min_offload_tokens or anchor.depth_pages <= 0:
            return
        anchor_hex = anchor.block_hash.hex()
        key = DiskKVOffload.make_terminal_key(anchor_hex, ts.rem_len, ts.tail_hash.hex())
        if self.disk_offload.has(key):
            return
        path_pages = self._collect_node_path_pages(anchor)
        idx_arr = mx.array(path_pages, dtype=mx.int32)

        tensors: dict[str, np.ndarray] = {}
        dtypes_meta: dict[str, str] = {
            "kind": "terminal",
            "seq_len": str(seq_len),
            "rem_len": str(ts.rem_len),
            "tail_hash": ts.tail_hash.hex(),
            "n_swa": str(ts.boundary.n_swa),
            "num_pages": str(len(path_pages)),
            "num_global": str(self.num_global),
            "num_swa": str(self.num_swa),
            "num_visits": str(self.num_visits),
        }
        for g in range(self.num_global):
            for name, pool in (
                ("kq", self.global_k_q[g]),
                ("ks", self.global_k_s[g]),
                ("vq", self.global_v_q[g]),
                ("vs", self.global_v_s[g]),
                ("pmn", self.global_p_min[g]),
                ("pmx", self.global_p_max[g]),
            ):
                np_arr, dt = _mx_to_np_raw(pool[idx_arr])
                kname = f"g{g}_{name}"
                tensors[kname] = np_arr
                dtypes_meta[f"dt_{kname}"] = dt
            for name, arr in zip(("kq", "ks", "vq", "vs", "pmn", "pmx"), ts.tail_pages[g]):
                np_arr, dt = _mx_to_np_raw(arr)
                kname = f"tg{g}_{name}"
                tensors[kname] = np_arr
                dtypes_meta[f"dt_{kname}"] = dt
        self._serialize_boundary_to_dict(ts.boundary, tensors, dtypes_meta)
        self.disk_offload.submit_save(key, tensors, dtypes_meta)

    def _find_best_disk_match(
        self,
        token_ids: list[int],
        block_hashes: list[bytes],
        max_match_len: int,
        min_beat_len: int,
    ) -> Optional[tuple[int, str, int, str]]:
        """O(depth) in-memory lookup returning (hit_len, kind, depth, disk_key) strictly > min_beat_len."""
        if self.disk_offload is None or not block_hashes:
            return None
        best: Optional[tuple[int, str, int, str]] = None
        best_len = min_beat_len
        for depth in range(len(block_hashes), 0, -1):
            depth_toks = depth * PAGE_SIZE
            # Even with a 63-token terminal tail, cannot beat best_len -> early exit!
            if depth_toks + (PAGE_SIZE - 1) <= best_len:
                break
            anchor_bytes = block_hashes[depth - 1]
            anchor_hex = anchor_bytes.hex()
            # 1. Check non-64-aligned TerminalSnapshots anchored at this block first (deeper!)
            for rem_len, tail_hex, tkey in self.disk_offload.terminal_candidates(anchor_hex):
                cand_len = depth_toks + rem_len
                if cand_len <= best_len or cand_len > max_match_len:
                    continue
                th = hash_token_slice(anchor_bytes, token_ids[depth_toks:cand_len]).hex()
                if th == tail_hex:
                    best = (cand_len, "terminal", depth, tkey)
                    best_len = cand_len
            # 2. Check aligned BoundarySnapshot at this block
            if depth_toks > best_len and depth_toks <= max_match_len and self.disk_offload.has(anchor_hex):
                best = (depth_toks, "boundary", depth, anchor_hex)
                best_len = depth_toks
        return best

    def _load_prefix_from_disk(
        self,
        token_ids: list[int],
        block_hashes: list[bytes],
        slot_id: int,
        *,
        max_match_len: int,
        min_beat_len: int = 0,
    ) -> Optional[tuple[int, list[int], list[Optional[RadixNode]]]]:
        """Check SSD L2 cache for a match strictly deeper than `min_beat_len` and restore into GPU pool."""
        if self.disk_offload is None or not block_hashes:
            return None
        match = self._find_best_disk_match(token_ids, block_hashes, max_match_len, min_beat_len)
        if match is None:
            return None
        hit_len, kind, depth, key = match
        loaded = self.disk_offload.load(key)
        if loaded is None:
            return None
        tensors, meta = loaded
        n_pages = int(meta.get("num_pages", "0"))
        seq_len = int(meta.get("seq_len", "0"))
        n_swa = int(meta.get("n_swa", "0"))
        rem_len = int(meta.get("rem_len", "0")) if kind == "terminal" else 0
        if n_pages != depth or seq_len != depth * PAGE_SIZE + rem_len:
            return None
        snap = self._deserialize_boundary_from_dict(tensors, meta, seq_len, n_swa)
        if snap is None:
            return None

        need_pages = n_pages + (1 if kind == "terminal" else 0)
        if not self.can_allocate(need_pages, need_slot=False):
            return None
        phys_pages = self.allocate_pages(n_pages)
        dst_idx = mx.array(phys_pages, dtype=mx.int32)
        deps: list[mx.array] = []
        for g in range(self.num_global):
            args = []
            for name in ("kq", "ks", "vq", "vs", "pmn", "pmx"):
                kname = f"g{g}_{name}"
                args.append(_np_raw_to_mx(tensors[kname], meta.get(f"dt_{kname}", "")))
            deps.append(
                paged_k8v4_copy_raw_pages_inplace(
                    self.global_k_q[g], self.global_k_s[g],
                    self.global_v_q[g], self.global_v_s[g],
                    self.global_p_min[g], self.global_p_max[g],
                    *args, dst_idx,
                )
            )
        mx.eval(*deps)

        self.restore_boundary_snapshot(slot_id, snap)
        # Re-attach loaded full pages into Radix tree (deduplicating any shared prefix already in RAM!)
        nodes: list[Optional[RadixNode]] = []
        cur = self.radix_root
        now = time.monotonic()
        for i in range(n_pages):
            bh = block_hashes[i]
            child = cur.children.get(bh)
            if child is None:
                child = RadixNode(
                    block_hash=bh,
                    parent=cur,
                    depth_pages=i + 1,
                    phys_page=phys_pages[i],
                    refcount=1,
                    last_used=now,
                    hit_count=1,
                )
                cur.children[bh] = child
                self._radix_nodes_count += 1
            else:
                self.free_pages.append(phys_pages[i])
                phys_pages[i] = child.phys_page
                child.refcount += 1
                child.last_used = now
                child.hit_count += 1
            nodes.append(child)
            cur = child

        if kind == "terminal":
            tail_pages: list[tuple[mx.array, ...]] = []
            tp_bytes = 0
            for g in range(self.num_global):
                t_arrs = tuple(
                    _np_raw_to_mx(tensors[f"tg{g}_{name}"], meta.get(f"dt_tg{g}_{name}", ""))
                    for name in ("kq", "ks", "vq", "vs", "pmn", "pmx")
                )
                tail_pages.append(t_arrs)
                tp_bytes += sum(int(a.nbytes) for a in t_arrs)
            tail_phys = self.allocate_pages(1)[0]
            self._restore_tail_page(tail_phys, tail_pages)
            phys_pages.append(tail_phys)
            nodes.append(None)  # Private writable tail page
            tail_hash = bytes.fromhex(meta["tail_hash"])
            if tail_hash not in cur.terminal_children:
                ts = TerminalSnapshot(
                    rem_len=rem_len,
                    tail_hash=tail_hash,
                    boundary=snap,
                    tail_pages=tail_pages,  # type: ignore[arg-type]
                    nbytes=snap.nbytes + tp_bytes,
                    hit_count=1,
                )
                cur.terminal_children[tail_hash] = ts
                self._checkpoint_bytes += ts.nbytes
                self._trim_checkpoints_lru()
            self.terminal_hits += 1
        else:
            if cur.snapshot is None:
                cur.snapshot = snap
                self._checkpoint_bytes += snap.nbytes
                self._trim_checkpoints_lru()

        self.disk_hits += 1
        return seq_len, phys_pages, nodes

    def _detach_node_snapshots(self, node: RadixNode, *, offload: bool = False) -> None:
        if node.snapshot is not None:
            if offload:
                self._offload_node_to_disk(node)
            self._checkpoint_bytes = max(0, self._checkpoint_bytes - node.snapshot.nbytes)
            node.snapshot = None
        if node.terminal_children:
            for ts in node.terminal_children.values():
                if offload:
                    self._offload_terminal_to_disk(node, ts)
                self._checkpoint_bytes = max(0, self._checkpoint_bytes - ts.nbytes)
            node.terminal_children.clear()

    def _trim_checkpoints_lru(self) -> None:
        """Keep BoundarySnapshot + TerminalSnapshot RAM strictly under `prefix_checkpoint_budget_bytes`."""
        if self._checkpoint_bytes <= self.prefix_checkpoint_budget_bytes:
            return
        # Gather all snapshots: evict private leaf terminal snapshots BEFORE shared parent boundary snapshots
        candidates: list[tuple[int, float, str, RadixNode, Optional[bytes]]] = []
        stack = [self.radix_root]
        while stack:
            n = stack.pop()
            if n.snapshot is not None:
                is_shared = 1 if (len(n.children) > 0 or n.refcount > 0) else 0
                score = (
                    n.snapshot.last_used
                    + min(300.0, 45.0 * math.log1p(max(0, n.snapshot.hit_count)))
                    + min(180.0, (float(n.snapshot.seq_len) / float(PAGE_SIZE)) * 2.5)
                )
                candidates.append((is_shared, score, "boundary", n, None))
            for tk, ts in n.terminal_children.items():
                score = (
                    ts.last_used
                    + min(300.0, 45.0 * math.log1p(max(0, ts.hit_count)))
                    + min(180.0, (float(ts.boundary.seq_len) / float(PAGE_SIZE)) * 2.5)
                )
                candidates.append((0, score, "terminal", n, tk))
            stack.extend(n.children.values())
        candidates.sort(key=lambda item: (item[0], item[1]))
        for _, _, kind, node, tk in candidates:
            if self._checkpoint_bytes <= self.prefix_checkpoint_budget_bytes:
                break
            if kind == "boundary" and node.snapshot is not None:
                self._offload_node_to_disk(node)
                self._checkpoint_bytes = max(0, self._checkpoint_bytes - node.snapshot.nbytes)
                node.snapshot = None
            elif kind == "terminal" and tk is not None:
                ts = node.terminal_children.pop(tk, None)
                if ts is not None:
                    self._offload_terminal_to_disk(node, ts)
                    self._checkpoint_bytes = max(0, self._checkpoint_bytes - ts.nbytes)

    # ------------------------------------------------------------------
    # Sequence Lifecycle API (Prefix Match, Create, Append, Commit, Release)
    # ------------------------------------------------------------------

    def create_sequence(self, token_ids: list[int]) -> PagedSequenceState:
        """Allocate a slot and attach deepest 0-Copy Radix/Terminal/Disk prefix match."""
        if not self.free_slots:
            raise KVPoolExhaustedError("No free active SWA/Conv slots in HybridPagedKVPool")
        slot_id = self.free_slots.popleft()
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        seq = PagedSequenceState(seq_id=seq_id, slot_id=slot_id, ring_window=self.window)

        prompt_len = len(token_ids)
        # Never match 100% of prompt: we always leave at least 1 token to run forward and emit logits!
        max_match_len = max(0, prompt_len - 1)
        block_hashes = chain_hash_blocks(token_ids[:max_match_len])

        try:
            # 1. Walk RadixPrefixTree along complete 64-token blocks
            matched_nodes: list[RadixNode] = []
            cur = self.radix_root
            best_boundary_depth = 0
            best_terminal: Optional[tuple[int, TerminalSnapshot]] = None

            # Check root terminal snapshots (for short <64-tok prompts!)
            if cur.terminal_children and max_match_len > 0:
                for ts in cur.terminal_children.values():
                    if ts.rem_len <= max_match_len:
                        th = hash_token_slice(b"", token_ids[: ts.rem_len])
                        if th == ts.tail_hash and (best_terminal is None or ts.rem_len > best_terminal[0]):
                            best_terminal = (ts.rem_len, ts)

            for i, bh in enumerate(block_hashes):
                nxt = cur.children.get(bh)
                if nxt is None:
                    break
                matched_nodes.append(nxt)
                cur = nxt
                depth_toks = (i + 1) * PAGE_SIZE
                if cur.snapshot is not None and depth_toks <= max_match_len:
                    best_boundary_depth = i + 1
                # Check exact multi-turn TerminalSnapshot hanging off this aligned node
                if cur.terminal_children:
                    for ts in cur.terminal_children.values():
                        cand_len = depth_toks + ts.rem_len
                        if cand_len <= max_match_len:
                            th = hash_token_slice(cur.block_hash, token_ids[depth_toks:cand_len])
                            if th == ts.tail_hash and (best_terminal is None or cand_len > best_terminal[0]):
                                best_terminal = (cand_len, ts)

            best_boundary_toks = best_boundary_depth * PAGE_SIZE
            best_terminal_toks = best_terminal[0] if best_terminal is not None else 0
            best_ram_toks = max(best_boundary_toks, best_terminal_toks)

            # Check SSD L2 cache BEFORE committing a shallow RAM hit (e.g. shared system prompt in RAM
            # while a 256K conversation A was spilled to SSD during conversation B!)
            if self.disk_offload is not None and block_hashes:
                disk_res = self._load_prefix_from_disk(
                    token_ids,
                    block_hashes,
                    slot_id,
                    max_match_len=max_match_len,
                    min_beat_len=best_ram_toks,
                )
                if disk_res is not None:
                    hit_len, phys_pages, nodes = disk_res
                    seq.block_table.extend(phys_pages)
                    seq.radix_nodes.extend(nodes)
                    seq.seq_len = hit_len
                    seq.cached_tokens = hit_len
                    seq.cache_hit_type = "disk"
                    self.prefix_hits += 1
                    self.prefix_saved_tokens += hit_len
                    return seq

            now = time.monotonic()
            if best_terminal is not None and best_terminal_toks > best_boundary_toks:
                # Exact multi-turn TerminalSnapshot hit!
                # Pin matched shared Radix pages BEFORE allocating tail page so eviction cannot reclaim them.
                hit_len, ts = best_terminal
                full_blocks = hit_len // PAGE_SIZE
                for n in matched_nodes[:full_blocks]:
                    n.refcount += 1
                    n.last_used = now
                    n.hit_count += 1
                    seq.block_table.append(n.phys_page)
                    seq.radix_nodes.append(n)
                tail_phys = self.allocate_pages(1)[0]
                self._restore_tail_page(tail_phys, ts.tail_pages)
                self.restore_boundary_snapshot(slot_id, ts.boundary)
                ts.last_used = now
                ts.hit_count += 1
                seq.block_table.append(tail_phys)
                seq.radix_nodes.append(None)  # Private writable tail page!
                seq.seq_len = hit_len
                seq.cached_tokens = hit_len
                seq.cache_hit_type = "terminal_ram"
                self.prefix_hits += 1
                self.prefix_saved_tokens += hit_len
                self.terminal_hits += 1
                return seq

            if best_boundary_depth > 0:
                # 0-Copy Radix Prefix Hit!
                target_node = matched_nodes[best_boundary_depth - 1]
                assert target_node.snapshot is not None
                self.restore_boundary_snapshot(slot_id, target_node.snapshot)
                target_node.snapshot.last_used = now
                target_node.snapshot.hit_count += 1
                for n in matched_nodes[:best_boundary_depth]:
                    n.refcount += 1
                    n.last_used = now
                    n.hit_count += 1
                    seq.block_table.append(n.phys_page)
                    seq.radix_nodes.append(n)
                seq.seq_len = best_boundary_toks
                seq.cached_tokens = best_boundary_toks
                seq.cache_hit_type = "radix_ram"
                self.prefix_hits += 1
                self.prefix_saved_tokens += best_boundary_toks
                return seq

            # 3. Cold miss -> zero-init slot Conv states
            self._zero_slot_conv(slot_id)
            self.prefix_misses += 1
            return seq
        except Exception:
            # Never leak slot_id if allocation fails mid-way
            self.release_sequence(seq)
            raise

    def ensure_pages_for_append(self, seq: PagedSequenceState, num_new_tokens: int) -> None:
        """Ensure `seq.block_table` has enough Global pages for `seq.seq_len + num_new_tokens`."""
        need_total_pages = (seq.seq_len + num_new_tokens + PAGE_SIZE - 1) // PAGE_SIZE
        add = need_total_pages - len(seq.block_table)
        if add <= 0:
            return
        new_pages = self.allocate_pages(add)
        seq.block_table.extend(new_pages)
        seq.radix_nodes.extend([None] * add)

    def commit_prefix_boundary(
        self,
        seq: PagedSequenceState,
        token_ids: list[int],
        *,
        capture_snapshot: bool = True,
    ) -> Optional[RadixNode]:
        """Promote `seq`'s complete 64-token prefix blocks into the 0-Copy RadixPrefixTree.

        If `capture_snapshot=True` and `seq.seq_len % 64 == 0`, also captures and attaches
        the exact SWA + ShortConv `BoundarySnapshot` at `seq.seq_len`.
        """
        n_full_blocks = min(seq.seq_len, len(token_ids)) // PAGE_SIZE
        if n_full_blocks <= 0:
            return None
        block_hashes = chain_hash_blocks(token_ids[: n_full_blocks * PAGE_SIZE])
        now = time.monotonic()
        cur = self.radix_root

        for i, bh in enumerate(block_hashes):
            existing = cur.children.get(bh)
            if existing is not None:
                if seq.radix_nodes[i] is None:
                    # Deduplicate: swap seq's private page for the canonical shared page!
                    old_phys = seq.block_table[i]
                    seq.block_table[i] = existing.phys_page
                    seq.radix_nodes[i] = existing
                    existing.refcount += 1
                    if old_phys != existing.phys_page:
                        self.free_pages.append(old_phys)
                        self.deduped_pages += 1
                existing.last_used = now
                existing.hit_count += 1
                cur = existing
            else:
                # Promote seq's private page into Radix tree (refcount=1, still held by seq)
                phys_pg = seq.block_table[i]
                node = RadixNode(
                    block_hash=bh,
                    parent=cur,
                    depth_pages=i + 1,
                    phys_page=phys_pg,
                    refcount=1,
                    last_used=now,
                )
                cur.children[bh] = node
                seq.radix_nodes[i] = node
                self._radix_nodes_count += 1
                cur = node

        if capture_snapshot and seq.seq_len == n_full_blocks * PAGE_SIZE:
            if cur.snapshot is None:
                snap = self.capture_boundary_snapshot(seq.slot_id, seq.seq_len)
                cur.snapshot = snap
                self._checkpoint_bytes += snap.nbytes
                self._trim_checkpoints_lru()
            else:
                cur.snapshot.last_used = now
        return cur

    def commit_sequence_turn(self, seq: PagedSequenceState, full_tokens: list[int]) -> None:
        """Commit completed request (prompt + generated tokens) for zero-waste next-turn reuse."""
        eff_len = min(seq.seq_len, len(full_tokens))
        if eff_len <= 0:
            return
        n_full = eff_len // PAGE_SIZE
        rem = eff_len % PAGE_SIZE

        if n_full > 0:
            anchor = self.commit_prefix_boundary(
                seq, full_tokens[: n_full * PAGE_SIZE], capture_snapshot=(rem == 0)
            )
        else:
            anchor = self.radix_root

        if rem > 0 and anchor is not None and len(seq.block_table) > n_full:
            parent_hash = anchor.block_hash
            tail_hash = hash_token_slice(parent_hash, full_tokens[n_full * PAGE_SIZE : eff_len])
            if tail_hash not in anchor.terminal_children:
                boundary = self.capture_boundary_snapshot(seq.slot_id, eff_len)
                tail_pages, tp_bytes = self._capture_tail_page(seq.block_table[n_full])
                ts = TerminalSnapshot(
                    rem_len=rem,
                    tail_hash=tail_hash,
                    boundary=boundary,
                    tail_pages=tail_pages,
                    nbytes=boundary.nbytes + tp_bytes,
                )
                anchor.terminal_children[tail_hash] = ts
                self._checkpoint_bytes += ts.nbytes
                self._trim_checkpoints_lru()
            else:
                anchor.terminal_children[tail_hash].last_used = time.monotonic()

    def release_sequence(self, seq: PagedSequenceState) -> None:
        """Release active slot and decrement refcounts (freeing private pages, keeping Radix pages)."""
        if seq.slot_id >= 0:
            self.free_slots.append(seq.slot_id)
            seq.slot_id = -1
        for phys_pg, node in zip(seq.block_table, seq.radix_nodes):
            if node is not None:
                node.refcount = max(0, node.refcount - 1)
                node.last_used = time.monotonic()
            else:
                self.free_pages.append(phys_pg)
        seq.block_table.clear()
        seq.radix_nodes.clear()

    def clear_prefix_cache(self) -> int:
        """Evict all unpinned Radix nodes and snapshots. Returns number of pages reclaimed."""
        return self._evict_radix_pages(self.num_pages)

    def close(self) -> None:
        if self.disk_offload is not None:
            self.disk_offload.close()


# =============================================================================
# PagedBatchContext (GPU Metadata Passed to TextModel.forward_paged)
# =============================================================================


@dataclass
class PagedBatchContext:
    """Per-iteration GPU metadata shared across all 48 visits of `forward_paged`."""

    pool: HybridPagedKVPool
    mode: str  # "decode" | "prefill"
    seqs: list[PagedSequenceState]
    # Decode mode (B >= 1, L = 1)
    slot_ids: Optional[mx.array] = None
    seq_offsets: Optional[mx.array] = None
    seq_lens_after: Optional[mx.array] = None
    max_seq_len: int = 0
    ring_write_pos: Optional[mx.array] = None
    ring_slot_meta: Optional[mx.array] = None
    # Shared by decode & prefill
    write_pages: Optional[mx.array] = None
    write_slots: Optional[mx.array] = None
    block_table: Optional[mx.array] = None
    # Prefill mode (B = 1, L >= 1)
    prefill_slot_id: int = -1
    prefill_start_pos: int = 0
    prefill_chunk_len: int = 0
    touched_phys_pages: Optional[mx.array] = None
    touched_valid_lens: Optional[mx.array] = None
    # Side-effect Metal dep_toks that MUST be evaluated so MLX never prunes in-place writes
    pending_deps: list[mx.array] = field(default_factory=list)
    # Speculative verify rollback recording (B=1, L=2..16 in multi_user low-concurrency path)
    verify_record: bool = False
    verify_prev_convs: list[tuple[mx.array, mx.array, mx.array, mx.array]] = field(default_factory=list)
    verify_conv_inputs: dict[tuple[int, int], mx.array] = field(default_factory=dict)
    verify_swa_backup: list[tuple[mx.array, mx.array]] = field(default_factory=list)

    def advance_seq_lens(self) -> None:
        """Advance logical `seq_len` for every sequence after the GPU step is enqueued/evaluated."""
        if self.mode == "decode":
            for s in self.seqs:
                s.seq_len += 1
        else:
            for s in self.seqs:
                s.seq_len += self.prefill_chunk_len


def build_decode_context(
    pool: HybridPagedKVPool, seqs: list[PagedSequenceState]
) -> PagedBatchContext:
    """Ensure 1 new token fits in every sequence and pack all GPU int32 batch metadata."""
    if not seqs:
        raise ValueError("build_decode_context requires at least 1 sequence")
    for s in seqs:
        pool.ensure_pages_for_append(s, 1)

    slot_ids_l: list[int] = []
    offsets_l: list[int] = []
    lens_after_l: list[int] = []
    ring_wp_l: list[int] = []
    ring_meta_l: list[int] = []
    wr_pages_l: list[int] = []
    wr_slots_l: list[int] = []
    max_bt = max(len(s.block_table) for s in seqs)
    bt_rows: list[list[int]] = []

    for s in seqs:
        slot_ids_l.append(s.slot_id)
        offsets_l.append(s.seq_len)
        lens_after_l.append(s.seq_len + 1)
        ring_wp_l.append(s.ring_write_pos)
        ring_meta_l.extend(s.ring_meta_after_append(1))
        wr_pages_l.append(s.block_table[s.seq_len // PAGE_SIZE])
        wr_slots_l.append(s.seq_len % PAGE_SIZE)
        bt_rows.append(s.block_table + [0] * (max_bt - len(s.block_table)))

    return PagedBatchContext(
        pool=pool,
        mode="decode",
        seqs=list(seqs),
        slot_ids=mx.array(slot_ids_l, dtype=mx.int32),
        seq_offsets=mx.array(offsets_l, dtype=mx.int32),
        seq_lens_after=mx.array(lens_after_l, dtype=mx.int32),
        max_seq_len=max(lens_after_l),
        ring_write_pos=mx.array(ring_wp_l, dtype=mx.int32),
        ring_slot_meta=mx.array(ring_meta_l, dtype=mx.int32),
        write_pages=mx.array(wr_pages_l, dtype=mx.int32),
        write_slots=mx.array(wr_slots_l, dtype=mx.int32),
        block_table=mx.array(bt_rows, dtype=mx.int32),
    )


def build_prefill_context(
    pool: HybridPagedKVPool, seq: PagedSequenceState, chunk_len: int
) -> PagedBatchContext:
    """Ensure `chunk_len` new tokens fit in `seq` and pack GPU metadata for paged chunk prefill."""
    if chunk_len <= 0:
        raise ValueError(f"chunk_len must be > 0, got {chunk_len}")
    pool.ensure_pages_for_append(seq, chunk_len)
    start_pos = seq.seq_len
    total_len = start_pos + chunk_len
    wr_pages = [seq.block_table[(start_pos + i) // PAGE_SIZE] for i in range(chunk_len)]
    wr_slots = [(start_pos + i) % PAGE_SIZE for i in range(chunk_len)]
    touched_lp = list(range(start_pos // PAGE_SIZE, (total_len - 1) // PAGE_SIZE + 1))
    touched_pg = [seq.block_table[lp] for lp in touched_lp]
    touched_vl = [min(PAGE_SIZE, total_len - lp * PAGE_SIZE) for lp in touched_lp]

    return PagedBatchContext(
        pool=pool,
        mode="prefill",
        seqs=[seq],
        max_seq_len=total_len,
        write_pages=mx.array(wr_pages, dtype=mx.int32),
        write_slots=mx.array(wr_slots, dtype=mx.int32),
        block_table=mx.array(seq.block_table, dtype=mx.int32),
        prefill_slot_id=seq.slot_id,
        prefill_start_pos=start_pos,
        prefill_chunk_len=chunk_len,
        touched_phys_pages=mx.array(touched_pg, dtype=mx.int32),
        touched_valid_lens=mx.array(touched_vl, dtype=mx.int32),
    )


def build_verify_context(
    pool: HybridPagedKVPool, seq: PagedSequenceState, verify_len: int
) -> PagedBatchContext:
    """Prepare a B=1, L=verify_len paged verify context with O(1) atomic rollback backup."""
    ctx = build_prefill_context(pool, seq, verify_len)
    ctx.verify_record = True
    slot_id = seq.slot_id
    start_pos = seq.seq_len

    prev_convs: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
    eval_list: list[mx.array] = []
    for v in range(pool.num_visits):
        c0 = mx.array(pool.conv_pools[v][0][slot_id : slot_id + 1])
        c1 = mx.array(pool.conv_pools[v][1][slot_id : slot_id + 1])
        c2 = mx.array(pool.conv_pools[v][2][slot_id : slot_id + 1])
        c3 = mx.array(pool.conv_pools[v][3][slot_id : slot_id + 1])
        prev_convs.append((c0, c1, c2, c3))
        eval_list.extend((c0, c1, c2, c3))
    ctx.verify_prev_convs = prev_convs

    # Only back up the `verify_len` overwritten SWA ring slots when the ring has wrapped
    if start_pos + verify_len > pool.window:
        swa_backup: list[tuple[mx.array, mx.array]] = []
        ring_start = start_pos % pool.window
        for s in range(pool.num_swa):
            ks_p = pool.swa_k_s[s] if pool.swa_k_s is not None else None
            vs_p = pool.swa_v_s[s] if pool.swa_v_s is not None else None
            ek, ev = ring_extract_ordered(
                pool.swa_k[s],
                pool.swa_v[s],
                slot_id,
                verify_len,
                ring_start,
                pool.window,
                mx.bfloat16,
                k_s_pool=ks_p,
                v_s_pool=vs_p,
                force_start=True,
            )
            swa_backup.append((ek, ev))
            eval_list.extend((ek, ev))
        ctx.verify_swa_backup = swa_backup

    if eval_list:
        mx.eval(*eval_list)
    return ctx


def commit_paged_verify(ctx: PagedBatchContext, n_keep: int) -> None:
    """Commit the first `n_keep` verified tokens and atomically roll back rejected tail state."""
    assert ctx.verify_record and len(ctx.seqs) == 1
    seq = ctx.seqs[0]
    pool = ctx.pool
    slot_id = ctx.prefill_slot_id
    start_pos = ctx.prefill_start_pos
    verify_len = ctx.prefill_chunk_len
    n_keep = max(1, min(verify_len, int(n_keep)))
    n_trim = verify_len - n_keep

    seq.seq_len = start_pos + n_keep
    ctx.verify_record = False

    if n_trim <= 0:
        ctx.verify_conv_inputs.clear()
        ctx.verify_prev_convs.clear()
        ctx.verify_swa_backup.clear()
        return

    deps: list[mx.array] = []
    # 1. Roll back 48 x 4 ShortConv states to exact `start_pos + n_keep`
    for (v, cidx), x_in in ctx.verify_conv_inputs.items():
        prev_st = ctx.verify_prev_convs[v][cidx]
        cat = mx.concatenate([prev_st.astype(mx.float32), x_in.astype(mx.float32)], axis=1)
        restored = cat[:, n_keep : n_keep + 3, :]
        deps.append(conv_state_pool_write_slot_inplace(pool.conv_pools[v][cidx], slot_id, restored))

    # 2. Restore overwritten wrapped SWA ring slots (if ring wrapped)
    if ctx.verify_swa_backup:
        restore_start = (start_pos + n_keep) % pool.window
        for s, (ek, ev) in enumerate(ctx.verify_swa_backup):
            ks_p = pool.swa_k_s[s] if pool.swa_k_s is not None else None
            vs_p = pool.swa_v_s[s] if pool.swa_v_s is not None else None
            # Metal kernels read raw contiguous buffers; materialize the tail slice contiguously!
            k_tail = mx.contiguous(ek[:, :, n_keep:, :])
            v_tail = mx.contiguous(ev[:, :, n_keep:, :])
            deps.append(
                ring_write_chunk_inplace(
                    pool.swa_k[s],
                    pool.swa_v[s],
                    k_tail,
                    v_tail,
                    slot_id,
                    restore_start,
                    pool.window,
                    k_s_pool=ks_p,
                    v_s_pool=vs_p,
                )
            )

    # 3. Reclaim any newly allocated private global pages beyond `seq.seq_len`
    needed_pages = (seq.seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    while len(seq.block_table) > needed_pages:
        node = seq.radix_nodes.pop()
        phys_pg = seq.block_table.pop()
        if node is not None:
            node.refcount = max(0, node.refcount - 1)
            node.last_used = time.monotonic()
        else:
            pool.free_pages.append(phys_pg)

    # 4. Recompute exact Quest (p_min, p_max) bounds on the partial last page
    if seq.seq_len > 0 and seq.block_table:
        last_lp = (seq.seq_len - 1) // PAGE_SIZE
        last_phys = mx.array([seq.block_table[last_lp]], dtype=mx.int32)
        last_valid = mx.array([((seq.seq_len - 1) % PAGE_SIZE) + 1], dtype=mx.int32)
        dep_seed = deps[-1] if deps else mx.zeros((1,), dtype=mx.int32)
        for g in range(pool.num_global):
            deps.append(
                paged_k8v4_update_bounds(
                    pool.global_k_q[g],
                    pool.global_k_s[g],
                    pool.global_p_min[g],
                    pool.global_p_max[g],
                    last_phys,
                    last_valid,
                    dep_seed,
                )
            )

    if deps:
        mx.eval(*deps)
    ctx.verify_conv_inputs.clear()
    ctx.verify_prev_convs.clear()
    ctx.verify_swa_backup.clear()
