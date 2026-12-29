# SPDX-License-Identifier: Apache-2.0
"""KV, Ring SWA, and ShortConv state caches with exact snapshot/rollback support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx


def _clone_array(arr: Optional[mx.array]) -> Optional[mx.array]:
    return None if arr is None else mx.array(arr)


class SinkKVCache:
    """Global-attention FP16/BF16 KV cache with a permanently zeroed trailing sink slot."""

    step: int = 256

    def __init__(self) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0
        self._verify_pre_offset: Optional[int] = None
        self._reserve_len: int = 0

    def reserve(self, target_len: int) -> None:
        """Hint final expected sequence length so the initial allocation covers it in one shot."""
        self._reserve_len = max(self._reserve_len, int(target_len))

    def update_and_fetch_with_sink(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        prev = self.offset
        seq_len = keys.shape[2]
        need = prev + seq_len + 1
        alloc_need = max(need, self._reserve_len + 1)
        if self.keys is None or need > self.keys.shape[2]:
            b, h, _, d = keys.shape
            have = 0 if self.keys is None else prev
            n_steps = (alloc_need - have + self.step - 1) // self.step
            new_k = mx.zeros((b, h, n_steps * self.step, d), keys.dtype)
            new_v = mx.zeros((b, h, n_steps * self.step, values.shape[3]), values.dtype)
            if self.keys is None:
                self.keys, self.values = new_k, new_v
            else:
                self.keys = mx.concatenate([self.keys[..., :prev, :], new_k], axis=2)
                self.values = mx.concatenate([self.values[..., :prev, :], new_v], axis=2)
            self._reserve_len = 0

        self.offset += seq_len
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        # Keep the slot immediately after valid entries zeroed for the attention sink.
        self.keys[..., self.offset : self.offset + 1, :] = 0
        self.values[..., self.offset : self.offset + 1, :] = 0
        return self.keys[..., : self.offset + 1, :], self.values[..., : self.offset + 1, :]

    def prepare_tree_verify_with_sink(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array, int]:
        """Read-only tree verify prep: returns `(k_all_with_sink, v_all_with_sink, prev_len)`."""
        prev = self.offset
        self._pending_verify = (keys, values)
        b, h, _, d = keys.shape
        zero_k = mx.zeros((b, h, 1, d), keys.dtype)
        zero_v = mx.zeros((b, h, 1, values.shape[3]), values.dtype)
        if self.keys is None or prev == 0:
            return (
                mx.concatenate([keys, zero_k], axis=2),
                mx.concatenate([values, zero_v], axis=2),
                0,
            )
        return (
            mx.concatenate([self.keys[..., :prev, :], keys, zero_k], axis=2),
            mx.concatenate([self.values[..., :prev, :], values, zero_v], axis=2),
            prev,
        )

    def commit_tree_verify(self, accepted_nodes: list[int]) -> None:
        pending = getattr(self, "_pending_verify", None)
        self._pending_verify = None
        self._verify_pre_offset = None
        if pending is None or not accepted_nodes:
            return
        new_k, new_v = pending
        sel = mx.array(accepted_nodes, dtype=mx.int32)
        self.update_and_fetch_with_sink(new_k[:, :, sel, :], new_v[:, :, sel, :])

    def trim(self, n: int) -> int:
        if n <= 0:
            return 0
        trimmed = min(self.offset, n)
        self.offset -= trimmed
        if self.keys is not None:
            self.keys[..., self.offset : self.offset + 1, :] = 0
            self.values[..., self.offset : self.offset + 1, :] = 0
        return trimmed

    def snapshot(self) -> dict[str, Any]:
        # Global KV appends monotonically, so saving offset suffices for rollback;
        # we still zero the sink slot on restore.
        return {"offset": self.offset}

    def restore(self, snap: dict[str, Any]) -> None:
        self.offset = snap["offset"]
        if self.keys is not None:
            self.keys[..., self.offset : self.offset + 1, :] = 0
            self.values[..., self.offset : self.offset + 1, :] = 0

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    def eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        if self.keys is not None:
            out.append(self.keys)
        if self.values is not None:
            out.append(self.values)
        return out


class HadamardK8V4SinkKVCache(SinkKVCache):
    """FWHT-128 rotated k8v4 Global KV cache (196 B/tok/head vs 512 B FP16, 2.61x compression).

    When `sparse_budget > 0`, also maintains per-64-token page (p_min, p_max) Hadamard-space
    summaries (~512 B/page/head = 128 MiB at 256K across 8 visits) for Quest-style Top-K sparse decode.
    """

    step: int = 256
    page_size: int = 64

    def __init__(self, sparse_budget: int = 0) -> None:
        super().__init__()
        self.sparse_budget: int = int(sparse_budget)
        self.k_q: Optional[mx.array] = None
        self.k_s: Optional[mx.array] = None
        self.v_q: Optional[mx.array] = None
        self.v_s: Optional[mx.array] = None
        self.p_min: Optional[mx.array] = None
        self.p_max: Optional[mx.array] = None

    def update_k8v4(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        from .kernels.kv_hadamard import hadamard_k8v4_page_bounds, hadamard_k8v4_quantize

        prev = self.offset
        seq_len = keys.shape[2]
        need = prev + seq_len
        alloc_need = max(need, self._reserve_len)
        kq_new, ks_new, vq_new, vs_new = hadamard_k8v4_quantize(keys, values)

        if self.k_q is None or need > self.k_q.shape[2]:
            b, h = keys.shape[0], keys.shape[1]
            have = 0 if self.k_q is None else prev
            n_steps = (alloc_need - have + self.step - 1) // self.step
            cap_add = n_steps * self.step
            new_kq = mx.zeros((b, h, cap_add, 128), mx.int8)
            new_ks = mx.zeros((b, h, cap_add, 1), mx.float16)
            new_vq = mx.zeros((b, h, cap_add, 64), mx.uint8)
            new_vs = mx.zeros((b, h, cap_add, 1), mx.float16)
            if self.k_q is None:
                self.k_q, self.k_s, self.v_q, self.v_s = new_kq, new_ks, new_vq, new_vs
            else:
                self.k_q = mx.concatenate([self.k_q[..., :prev, :], new_kq], axis=2)
                self.k_s = mx.concatenate([self.k_s[..., :prev, :], new_ks], axis=2)
                self.v_q = mx.concatenate([self.v_q[..., :prev, :], new_vq], axis=2)
                self.v_s = mx.concatenate([self.v_s[..., :prev, :], new_vs], axis=2)
            self._reserve_len = 0

        self.offset += seq_len
        self.k_q[..., prev : self.offset, :] = kq_new
        self.k_s[..., prev : self.offset, :] = ks_new
        self.v_q[..., prev : self.offset, :] = vq_new
        self.v_s[..., prev : self.offset, :] = vs_new

        if self.sparse_budget > 0 and self.offset > self.sparse_budget:
            total_pages = (self.offset + self.page_size - 1) // self.page_size
            cap_pages = (self.k_q.shape[2] + self.page_size - 1) // self.page_size
            if self.p_min is None:
                # Lazily build all page summaries once context actually exceeds sparse_budget!
                p_mn, p_mx = hadamard_k8v4_page_bounds(
                    self.k_q, self.k_s, 0, total_pages, self.offset
                )
                pad_p = max(0, cap_pages - total_pages)
                if pad_p > 0:
                    z = mx.zeros((keys.shape[0], keys.shape[1], pad_p, 128), mx.float16)
                    self.p_min = mx.concatenate([p_mn, z], axis=2)
                    self.p_max = mx.concatenate([p_mx, z], axis=2)
                else:
                    self.p_min, self.p_max = p_mn, p_mx
            else:
                if total_pages > self.p_min.shape[2]:
                    b, h = keys.shape[0], keys.shape[1]
                    have_p = (prev + self.page_size - 1) // self.page_size
                    add_p = max(1, cap_pages - have_p)
                    new_mn = mx.zeros((b, h, add_p, 128), mx.float16)
                    new_mx = mx.zeros((b, h, add_p, 128), mx.float16)
                    self.p_min = mx.concatenate([self.p_min[..., :have_p, :], new_mn], axis=2)
                    self.p_max = mx.concatenate([self.p_max[..., :have_p, :], new_mx], axis=2)
                start_p = prev // self.page_size
                end_p = (self.offset - 1) // self.page_size + 1
                upd_mn, upd_mx = hadamard_k8v4_page_bounds(
                    self.k_q, self.k_s, start_p, end_p - start_p, self.offset
                )
                self.p_min[..., start_p:end_p, :] = upd_mn
                self.p_max[..., start_p:end_p, :] = upd_mx

        return self.k_q, self.k_s, self.v_q, self.v_s

    def update_and_fetch_with_sink(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        from .kernels.kv_hadamard import hadamard_k8v4_dequantize

        prev = self.offset
        self.update_k8v4(keys, values)
        b, h, _, d = keys.shape
        zero_k = mx.zeros((b, h, 1, d), keys.dtype)
        zero_v = mx.zeros((b, h, 1, values.shape[3]), values.dtype)
        if prev == 0:
            return mx.concatenate([keys, zero_k], axis=2), mx.concatenate(
                [values, zero_v], axis=2
            )
        assert (
            self.k_q is not None
            and self.k_s is not None
            and self.v_q is not None
            and self.v_s is not None
        )
        pk, pv = hadamard_k8v4_dequantize(
            self.k_q[..., :prev, :],
            self.k_s[..., :prev, :],
            self.v_q[..., :prev, :],
            self.v_s[..., :prev, :],
            out_dtype=keys.dtype,
        )
        return mx.concatenate([pk, keys, zero_k], axis=2), mx.concatenate(
            [pv, values, zero_v], axis=2
        )

    def prepare_tree_verify_with_sink(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array, int]:
        """Read-only tree verify prep for Hadamard k8v4 Global KV cache."""
        from .kernels.kv_hadamard import hadamard_k8v4_dequantize

        prev = self.offset
        self._pending_verify = (keys, values)
        b, h, _, d = keys.shape
        zero_k = mx.zeros((b, h, 1, d), keys.dtype)
        zero_v = mx.zeros((b, h, 1, values.shape[3]), values.dtype)
        if prev == 0 or self.k_q is None:
            return (
                mx.concatenate([keys, zero_k], axis=2),
                mx.concatenate([values, zero_v], axis=2),
                0,
            )
        assert (
            self.k_s is not None
            and self.v_q is not None
            and self.v_s is not None
        )
        pk, pv = hadamard_k8v4_dequantize(
            self.k_q[..., :prev, :],
            self.k_s[..., :prev, :],
            self.v_q[..., :prev, :],
            self.v_s[..., :prev, :],
            out_dtype=keys.dtype,
        )
        return (
            mx.concatenate([pk, keys, zero_k], axis=2),
            mx.concatenate([pv, values, zero_v], axis=2),
            prev,
        )

    def commit_tree_verify(self, accepted_nodes: list[int]) -> None:
        pending = getattr(self, "_pending_verify", None)
        self._pending_verify = None
        self._verify_pre_offset = None
        if pending is None or not accepted_nodes:
            return
        new_k, new_v = pending
        sel = mx.array(accepted_nodes, dtype=mx.int32)
        self.update_k8v4(new_k[:, :, sel, :], new_v[:, :, sel, :])

    def trim(self, n: int) -> int:
        if n <= 0:
            return 0
        trimmed = min(self.offset, n)
        self.offset -= trimmed
        return trimmed

    def restore(self, snap: dict[str, Any]) -> None:
        self.offset = snap["offset"]

    @property
    def nbytes(self) -> int:
        if self.k_q is None:
            return 0
        tot = int(self.k_q.nbytes + self.k_s.nbytes + self.v_q.nbytes + self.v_s.nbytes)
        if self.p_min is not None and self.p_max is not None:
            tot += int(self.p_min.nbytes + self.p_max.nbytes)
        return tot

    def eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        for arr in (self.k_q, self.k_s, self.v_q, self.v_s, self.p_min, self.p_max):
            if arr is not None:
                out.append(arr)
        return out


class SinkRingKVCache:
    """Fixed-window (W=1024) rotating FP16/BF16 KV cache with permanent zero sink at slot W."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0
        self._idx: int = 0
        self._verify_backup: Optional[
            tuple[int, int, int, int, Optional[mx.array], Optional[mx.array]]
        ] = None
        self._last_overwritten: tuple[Optional[mx.array], Optional[mx.array], int] = (
            None,
            None,
            0,
        )
        self._pending_verify: Optional[tuple[mx.array, mx.array]] = None

    def _temporal_order(self, v: mx.array) -> mx.array:
        w = self.max_size
        if self.offset <= w:
            return v[..., : self.offset, :]
        idx = self._idx
        if idx == 0:
            return v[..., :w, :]
        return mx.concatenate([v[..., idx:w, :], v[..., :idx, :]], axis=2)

    def _rebuild(self, chrono_k: mx.array, chrono_v: mx.array) -> None:
        w = self.max_size
        n = chrono_k.shape[2]
        keep = min(n, w)
        b, h, _, d = chrono_k.shape
        pad = w + 1 - keep
        self.keys = mx.concatenate(
            [chrono_k[..., n - keep :, :], mx.zeros((b, h, pad, d), chrono_k.dtype)],
            axis=2,
        )
        self.values = mx.concatenate(
            [
                chrono_v[..., n - keep :, :],
                mx.zeros((b, h, pad, chrono_v.shape[3]), chrono_v.dtype),
            ],
            axis=2,
        )
        self._idx = keep % w

    def update_and_fetch_chrono_with_sink(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Multi-token update (prefill / verify): returns chronological [entries, sink]."""
        w = self.max_size
        seq_len = keys.shape[2]
        if self.keys is None or self.offset == 0:
            out_k, out_v = keys, values
            all_k, all_v = keys, values
        else:
            old_k = self._temporal_order(self.keys)
            old_v = self._temporal_order(self.values)
            ctx = min(old_k.shape[2], w - 1)
            all_k = mx.concatenate([old_k, keys], axis=2)
            all_v = mx.concatenate([old_v, values], axis=2)
            start = old_k.shape[2] - ctx
            out_k, out_v = all_k[..., start:, :], all_v[..., start:, :]

        self.offset += seq_len
        self._rebuild(all_k, all_v)

        b, h, _, d = out_k.shape
        zero_k = mx.zeros((b, h, 1, d), out_k.dtype)
        zero_v = mx.zeros((b, h, 1, out_v.shape[3]), out_v.dtype)
        return mx.concatenate([out_k, zero_k], axis=2), mx.concatenate(
            [out_v, zero_v], axis=2
        )

    def update_and_fetch_ring_with_sink(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array, int, int]:
        """Single-token in-place ring write: returns (keys, values, oldest_slot, valid_count)."""
        w = self.max_size
        if self.keys is None:
            b, h, _, d = keys.shape
            self.keys = mx.zeros((b, h, w + 1, d), keys.dtype)
            self.values = mx.zeros((b, h, w + 1, values.shape[3]), values.dtype)
            self._idx = 0

        slot = self._idx
        self.keys[..., slot : slot + 1, :] = keys
        self.values[..., slot : slot + 1, :] = values
        self.offset += 1
        self._idx = (slot + 1) % w
        return self.keys, self.values, self._idx, min(self.offset, w)

    def _read_ring_slots(self, buf: mx.array, start: int, length: int) -> mx.array:
        w = self.max_size
        if start + length <= w:
            return mx.array(buf[..., start : start + length, :])
        first = w - start
        return mx.concatenate(
            [buf[..., start:w, :], buf[..., : length - first, :]], axis=2
        )

    def _write_ring_slots(
        self, buf: mx.array, src: mx.array, start: int, length: int
    ) -> None:
        w = self.max_size
        if start + length <= w:
            buf[..., start : start + length, :] = src
        else:
            first = w - start
            buf[..., start:w, :] = src[..., :first, :]
            buf[..., : length - first, :] = src[..., first:length, :]

    def update_and_fetch_ring_block(
        self, keys: mx.array, values: mx.array, record_backup: bool = False
    ) -> tuple[mx.array, mx.array, int, int]:
        """Multi-token (1 <= L <= W) in-place ring write with optional O(L) verify backup."""
        w = self.max_size
        length = keys.shape[2]
        if length > w:
            raise ValueError(f"Ring block length {length} exceeds max_size {w}")
        if self.keys is None:
            b, h, _, d = keys.shape
            self.keys = mx.zeros((b, h, w + 1, d), keys.dtype)
            self.values = mx.zeros((b, h, w + 1, values.shape[3]), values.dtype)
            self._idx = 0

        start = self._idx
        if self.offset + length > w:
            old_k = self._read_ring_slots(self.keys, start, length)
            old_v = self._read_ring_slots(self.values, start, length)
            n_over_valid = min(length, self.offset + length - w)
            old_valid_start = length - n_over_valid
        else:
            old_k = old_v = None
            old_valid_start = length
        self._last_overwritten = (old_k, old_v, old_valid_start)

        if record_backup:
            self._verify_backup = (start, self.offset, self._idx, length, old_k, old_v)

        self._write_ring_slots(self.keys, keys, start, length)
        self._write_ring_slots(self.values, values, start, length)
        self.offset += length
        self._idx = (start + length) % w
        return self.keys, self.values, self._idx, min(self.offset, w)

    def prepare_verify_ring_block(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array, int, int]:
        """Read-only ring verify prep: avoids 160 MiB copy-on-write until commit_verify."""
        w = self.max_size
        length = keys.shape[2]
        if length > w:
            raise ValueError(f"Ring block length {length} exceeds max_size {w}")
        if self.keys is None:
            b, h, _, d = keys.shape
            self.keys = mx.zeros((b, h, w + 1, d), keys.dtype)
            self.values = mx.zeros((b, h, w + 1, values.shape[3]), values.dtype)
            self._idx = 0
        self._verify_backup = None
        self._pending_verify = (keys, values)
        n_hist = min(self.offset, w)
        oldest_hist = self._idx if self.offset >= w else 0
        return self.keys, self.values, oldest_hist, n_hist

    def prepare_tree_verify_with_sink(
        self, keys: mx.array, values: mx.array
    ) -> tuple[mx.array, mx.array, int]:
        """Read-only tree verify prep for SWA ring cache (returns chronological prefix + tree + sink)."""
        w = self.max_size
        if self.keys is None:
            b, h, _, d = keys.shape
            self.keys = mx.zeros((b, h, w + 1, d), keys.dtype)
            self.values = mx.zeros((b, h, w + 1, values.shape[3]), values.dtype)
            self._idx = 0
        self._verify_backup = None
        self._pending_verify = (keys, values)
        b, h, _, d = keys.shape
        zero_k = mx.zeros((b, h, 1, d), keys.dtype)
        zero_v = mx.zeros((b, h, 1, values.shape[3]), values.dtype)
        if self.offset == 0:
            return (
                mx.concatenate([keys, zero_k], axis=2),
                mx.concatenate([values, zero_v], axis=2),
                0,
            )
        old_k = self._temporal_order(self.keys)
        old_v = self._temporal_order(self.values)
        ctx = min(int(old_k.shape[2]), w - 1)
        pk = old_k[..., -ctx:, :]
        pv = old_v[..., -ctx:, :]
        return (
            mx.concatenate([pk, keys, zero_k], axis=2),
            mx.concatenate([pv, values, zero_v], axis=2),
            ctx,
        )

    def commit_tree_verify(self, accepted_nodes: list[int]) -> None:
        pending = self._pending_verify
        self._pending_verify = None
        self._verify_backup = None
        if pending is None or not accepted_nodes:
            return
        new_k, new_v = pending
        if self.keys is not None and self.values is not None:
            sel = mx.array(accepted_nodes, dtype=mx.int32)
            n_keep = len(accepted_nodes)
            w = self.max_size
            self._write_ring_slots(self.keys, new_k[:, :, sel, :], self._idx, n_keep)
            self._write_ring_slots(self.values, new_v[:, :, sel, :], self._idx, n_keep)
            self.offset += n_keep
            self._idx = (self._idx + n_keep) % w

    def commit_verify(self, n_keep: int) -> None:
        """Commit accepted verify tokens in-place (read-only path) or roll back legacy backup."""
        pending = self._pending_verify
        self._pending_verify = None
        if pending is not None:
            new_k, new_v = pending
            if n_keep > 0 and self.keys is not None and self.values is not None:
                w = self.max_size
                self._write_ring_slots(self.keys, new_k[..., :n_keep, :], self._idx, n_keep)
                self._write_ring_slots(self.values, new_v[..., :n_keep, :], self._idx, n_keep)
                self.offset += n_keep
                self._idx = (self._idx + n_keep) % w
            return

        backup = self._verify_backup
        self._verify_backup = None
        if backup is None:
            return
        start, old_offset, old_idx, length, old_k, old_v = backup
        n_trim = length - n_keep
        if n_trim <= 0:
            return
        w = self.max_size
        self.offset = old_offset + n_keep
        self._idx = (old_idx + n_keep) % w
        if old_k is not None and old_v is not None and self.keys is not None and self.values is not None:
            restore_start = (start + n_keep) % w
            self._write_ring_slots(self.keys, old_k[..., n_keep:, :], restore_start, n_trim)
            self._write_ring_slots(self.values, old_v[..., n_keep:, :], restore_start, n_trim)

    def snapshot(self) -> dict[str, Any]:
        return {
            "keys": _clone_array(self.keys),
            "values": _clone_array(self.values),
            "offset": self.offset,
            "idx": self._idx,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.keys = _clone_array(snap["keys"])
        self.values = _clone_array(snap["values"])
        self.offset = snap["offset"]
        self._idx = snap["idx"]

    @property
    def nbytes(self) -> int:
        if self.keys is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    def eval_arrays(self) -> list[mx.array]:
        out: list[mx.array] = []
        if self.keys is not None:
            out.append(self.keys)
        if self.values is not None:
            out.append(self.values)
        return out


class ConvStateCache:
    """Holds the 4 short-conv rolling states (k_sconv, v_sconv, attn_sconv, mlp_sconv) for one visit."""

    def __init__(self, num_slots: int = 4) -> None:
        self.states: list[Optional[mx.array]] = [None] * num_slots
        self.offset: int = 0
        self.recording: bool = False
        self._verify_records: dict[int, tuple[mx.array, mx.array]] = {}
        self._verify_pre_offset: Optional[int] = None

    def __getitem__(self, idx: int) -> Optional[mx.array]:
        return self.states[idx]

    def __setitem__(self, idx: int, val: Optional[mx.array]) -> None:
        self.states[idx] = val

    def advance(self, n: int) -> None:
        self.offset += n

    def record_input(self, idx: int, prev_state: mx.array, x: mx.array) -> None:
        if self.recording:
            self._verify_records[idx] = (prev_state, x)

    def commit_verify(self, n_keep: int, block_len: int) -> None:
        self.recording = False
        records = self._verify_records
        self._verify_records = {}
        pre_offset = self._verify_pre_offset
        self._verify_pre_offset = None
        if pre_offset is not None and self.offset <= pre_offset:
            return
        n_trim = block_len - n_keep
        if n_trim <= 0:
            return
        for idx, (prev_state, x) in records.items():
            ctx = mx.concatenate(
                [prev_state.astype(mx.float32), x.astype(mx.float32)], axis=1
            )
            self.states[idx] = ctx[:, n_keep : n_keep + 3, :]
        self.offset -= n_trim

    def commit_tree_verify(self, accepted_nodes: list[int]) -> None:
        self.recording = False
        records = self._verify_records
        self._verify_records = {}
        pre_offset = self._verify_pre_offset
        self._verify_pre_offset = None
        n_keep = len(accepted_nodes)
        sel = mx.array(accepted_nodes, dtype=mx.int32)
        for idx, (prev_state, x) in records.items():
            x_sel = x[:, sel, :].astype(mx.float32)
            ctx = mx.concatenate([prev_state.astype(mx.float32), x_sel], axis=1)
            self.states[idx] = ctx[:, n_keep : n_keep + 3, :]
        if pre_offset is not None:
            self.offset = pre_offset + n_keep

    def snapshot(self) -> dict[str, Any]:
        return {
            "states": [_clone_array(s) for s in self.states],
            "offset": self.offset,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.states = [_clone_array(s) for s in snap["states"]]
        self.offset = snap["offset"]

    @property
    def nbytes(self) -> int:
        return sum(int(s.nbytes) for s in self.states if s is not None)


@dataclass
class VisitCache:
    """Combined KV + ShortConv state for a single logical layer visit (0..47)."""

    kv: SinkKVCache | SinkRingKVCache
    conv: ConvStateCache

    def snapshot(self) -> dict[str, Any]:
        return {
            "kv": self.kv.snapshot(),
            "conv": self.conv.snapshot(),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.kv.restore(snap["kv"])
        self.conv.restore(snap["conv"])

    @property
    def nbytes(self) -> int:
        return self.kv.nbytes + self.conv.nbytes


class Inkling2Cache:
    """Full 48-visit cache manager with atomic snapshot/rollback for speculative decoding."""

    def __init__(self, visits: list[VisitCache]) -> None:
        self.visits = visits

    def __len__(self) -> int:
        return len(self.visits)

    def __getitem__(self, idx: int) -> VisitCache:
        return self.visits[idx]

    @property
    def offset(self) -> int:
        return self.visits[0].kv.offset if self.visits else 0

    def reserve(self, target_len: int) -> None:
        """Pre-hint total expected KV length on all global SinkKVCache visits."""
        for visit in self.visits:
            if isinstance(visit.kv, SinkKVCache):
                visit.kv.reserve(target_len)

    def snapshot(self) -> list[dict[str, Any]]:
        snaps = [v.snapshot() for v in self.visits]
        arrays: list[mx.array] = []
        for s in snaps:
            for sub in (s["kv"], s["conv"]):
                for val in sub.values():
                    if isinstance(val, mx.array):
                        arrays.append(val)
                    elif isinstance(val, list):
                        arrays.extend(a for a in val if isinstance(a, mx.array))
        if arrays:
            mx.eval(arrays)
        return snaps

    def restore(self, snaps: list[dict[str, Any]]) -> None:
        for visit, snap in zip(self.visits, snaps):
            visit.restore(snap)

    def begin_verify(self) -> None:
        for visit in self.visits:
            if isinstance(visit.kv, SinkKVCache):
                visit.kv._verify_pre_offset = visit.kv.offset
            visit.conv.recording = True
            visit.conv._verify_records.clear()
            visit.conv._verify_pre_offset = visit.conv.offset

    def commit_verify(self, n_keep: int, block_len: int) -> None:
        n_trim = block_len - n_keep
        for visit in self.visits:
            if isinstance(visit.kv, SinkRingKVCache):
                visit.kv.commit_verify(n_keep)
            else:
                pre = visit.kv._verify_pre_offset
                visit.kv._verify_pre_offset = None
                if pre is not None:
                    n_trim_kv = max(0, visit.kv.offset - (pre + n_keep))
                    if n_trim_kv > 0:
                        visit.kv.trim(n_trim_kv)
                elif n_trim > 0:
                    visit.kv.trim(n_trim)
            visit.conv.commit_verify(n_keep, block_len)

    def commit_tree_verify(self, accepted_nodes: list[int]) -> None:
        """Atomically commit only the exact accepted root-to-node path of a tree verify step."""
        for visit in self.visits:
            visit.kv.commit_tree_verify(accepted_nodes)
            visit.conv.commit_tree_verify(accepted_nodes)

    @property
    def nbytes(self) -> int:
        return sum(v.nbytes for v in self.visits)
