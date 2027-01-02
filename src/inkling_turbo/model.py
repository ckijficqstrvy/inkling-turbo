# SPDX-License-Identifier: Apache-2.0
"""MLX implementation of Inkling-2-Mini (`inkling2_loop`, text-only) with Phase 1 fused Metal 4 kernels."""

from __future__ import annotations

import math
import time
from typing import Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwitchGLU,
    SwitchLinear,
    _scatter_unsort,
)

from .cache import (
    ConvStateCache,
    HadamardK8V4SinkKVCache,
    Inkling2Cache,
    SinkKVCache,
    SinkRingKVCache,
    VisitCache,
)
from .config import RuntimeConfig, TextConfig
from .kernels import (
    gather_qmm_grouped_b2,
    gather_qmm_grouped_b3,
    gather_qmv,
    grouped_b2_supported,
    grouped_b3_supported,
    identity_inverse,
    kernels_available,
    pair_order,
    pair_order_and_chunks,
    sort_routes,
    sorted_gather_qmm_nax,
    sorted_gather_qmm_softcapped_swiglu_nax,
    verify_gather_supported,
)
from .kernels.attention import (
    attn_prep,
    band_attention_nax,
    full_decode_attention_1pass_gated,
    full_decode_attention_gated,
    nax_available,
    ring_decode_attention_1pass_gated,
    ring_verify_attention_gated,
    ring_verify_ro_attention_gated,
    swa_sconv_attn_prep_1tok,
    swa_sconv_attn_prep_block,
)
from .kernels.conv import dynamic_conv, short_conv
from .kernels.depth import NormCache, attention_residual, depth_mix, message_gates
from .kernels.kv_hadamard import (
    full_decode_attention_k8v4_gated,
    full_decode_attention_k8v4_sparse_gated,
    prefill_attention_k8v4_gated,
)
from .kernels.moe import (
    combine_routes,
    combine_routes_sconv_1tok,
    combine_routes_sconv_block,
    route_decode,
    softcapped_swiglu_fused,
)
from .kernels.paged_kv import (
    batched_attn_prep_1tok,
    batched_dynamic_conv_pool_1tok,
    batched_paged_k8v4_decode_gated,
    batched_ring_decode_attention_1pass_gated,
    batched_ring_write_1tok,
    batched_short_conv_pool_1tok,
    batched_swa_sconv_attn_prep_pool_1tok,
    conv_state_pool_write_slot_inplace,
    paged_k8v4_dequantize,
    paged_k8v4_quantize_and_write,
    paged_k8v4_update_bounds,
    paged_prefill_attention_k8v4_gated,
    paged_verify_attention_k8v4_sparse_gated,
    ring_extract_ordered,
    ring_write_chunk_inplace,
)
from .paged_cache import PagedBatchContext


def _rup(a: int, m: int) -> int:
    return ((a + m - 1) // m) * m


_MASK_V2_SRC = r"""
    const int B  = rel_shape[0];
    const int LQ = rel_shape[1];
    const int H  = rel_shape[2];
    const int S  = kshape_shape[2];
    uint j  = thread_position_in_grid.x;
    uint i  = thread_position_in_grid.y;
    uint bh = thread_position_in_grid.z;
    if ((int)i >= LQ || (int)j >= S || (int)bh >= B * H) return;
    uint b = bh / H, h = bh % H;
    int dist = ((int)i + (S - LQ)) - (int)j;
    T val;
    if (dist < 0) {
        val = (T)(-1e30f);
    } else if (SLIDING > 0 && dist >= (int)SLIDING) {
        val = (T)(-1e30f);
    } else if (dist < (int)REL_EXTENT) {
        float acc = 0.0f;
        const size_t rbase = (size_t)b * rel_strides[0]
            + (size_t)i * rel_strides[1] + (size_t)h * rel_strides[2];
        for (uint d = 0; d < D_REL; ++d)
            acc += (float)rel[rbase + (size_t)d * rel_strides[3]]
                 * (float)proj[(size_t)d * proj_strides[0]
                               + (size_t)dist * proj_strides[1]];
        val = (T)acc;
    } else {
        val = (T)0;
    }
    out[(((size_t)b * H + h) * LQ + i) * S + j] = val;
"""

_mask_v2_kernel = mx.fast.metal_kernel(
    name="inkling_turbo_banded_mask_v2",
    input_names=["rel", "proj", "kshape"],
    output_names=["out"],
    source=_MASK_V2_SRC,
    ensure_row_contiguous=False,
)


def banded_additive_mask(
    rel: mx.array,
    proj: mx.array,
    q_offset: int,
    seq_len: int,
    sliding: int,
    rel_extent: int,
    shape_ref: Optional[mx.array] = None,
) -> mx.array:
    """Compute relative-position + causal/sliding additive attention mask [B, H, LQ, S]."""
    b, lq, h, d_rel = rel.shape
    dtype = rel.dtype
    q_offset = int(q_offset)
    seq_len = int(seq_len)
    sliding = int(sliding)
    rel_extent = int(rel_extent)

    if (
        shape_ref is not None
        and shape_ref.ndim >= 3
        and shape_ref.shape[2] == seq_len
        and q_offset == seq_len - lq
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    ):
        return _mask_v2_kernel(
            inputs=[rel, proj, shape_ref],
            template=[
                ("T", dtype),
                ("D_REL", d_rel),
                ("REL_EXTENT", rel_extent),
                ("SLIDING", sliding),
            ],
            grid=(_rup(seq_len, 8), _rup(lq, 8), b * h),
            threadgroup=(8, 8, 1),
            output_shapes=[(b, h, lq, seq_len)],
            output_dtypes=[dtype],
        )[0]

    rl = (rel @ proj).transpose(0, 2, 1, 3)
    qp = mx.arange(lq) + q_offset
    kp = mx.arange(seq_len)
    dist = qp[:, None] - kp[None, :]
    gidx = mx.broadcast_to(
        mx.clip(dist, 0, rel_extent - 1)[None, None], (b, h, lq, seq_len)
    )
    pb = mx.take_along_axis(rl, gidx, axis=-1)
    pb = mx.where((dist >= rel_extent)[None, None], mx.array(0.0, dtype), pb)
    masked = dist < 0
    if sliding > 0:
        masked = masked | (dist >= sliding)
    return mx.where(masked[None, None], mx.array(-1e30, dtype), pb).astype(dtype)


def banded_additive_mask_tree(
    rel: mx.array,
    proj: mx.array,
    prev_len: int,
    parents: tuple[int, ...],
    depths: tuple[int, ...],
    sliding: int,
    rel_extent: int,
) -> mx.array:
    """Exact tree-causal relative-position additive attention mask `[B, H, L, prev_len + L]`."""
    b, lq, h, _ = rel.shape
    dtype = rel.dtype
    total = int(prev_len) + lq
    rl = (rel @ proj).transpose(0, 2, 1, 3)

    q_pos = [int(prev_len) + int(d) for d in depths]
    k_pos = list(range(int(prev_len))) + q_pos

    # Ancestor closure inside the tree
    ancestors: list[set[int]] = []
    for i in range(lq):
        anc = {i}
        p = parents[i]
        while p >= 0:
            anc.add(p)
            p = parents[p]
        ancestors.append(anc)

    qp_arr = mx.array(q_pos, dtype=mx.int32)
    kp_arr = mx.array(k_pos, dtype=mx.int32)
    dist = qp_arr[:, None] - kp_arr[None, :]
    gidx = mx.broadcast_to(
        mx.clip(dist, 0, rel_extent - 1)[None, None], (b, h, lq, total)
    )
    pb = mx.take_along_axis(rl, gidx, axis=-1)
    pb = mx.where((dist >= rel_extent)[None, None], mx.array(0.0, dtype), pb)

    # Allow prefix [0..prev_len-1] and exact tree ancestors (subject to optional sliding window)
    allow_rows: list[list[bool]] = []
    for i in range(lq):
        row = [True] * int(prev_len) + [False] * lq
        for a in ancestors[i]:
            row[int(prev_len) + a] = True
        allow_rows.append(row)
    allowed = mx.array(allow_rows, dtype=mx.bool_)
    masked = (~allowed) | (dist < 0)
    if sliding > 0:
        masked = masked | (dist >= sliding)
    return mx.where(masked[None, None], mx.array(-1e30, dtype), pb).astype(dtype)


@mx.compile
def l2_clip(
    x: mx.array, threshold: float, scale: Optional[mx.array] = None
) -> mx.array:
    dtype = x.dtype
    xf = x.astype(mx.float32)
    if scale is not None:
        xf = xf * scale.astype(mx.float32)
    norm = mx.sqrt(mx.sum(mx.square(xf), axis=-1, keepdims=True))
    return (xf * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(dtype)


@mx.compile
def _softcapped_swiglu(
    up: mx.array, gate: mx.array, gate_cap: float, up_cap: float
) -> mx.array:
    dtype = gate.dtype
    gate_f, up_f = gate.astype(mx.float32), up.astype(mx.float32)
    return (
        mx.tanh(gate_f / gate_cap)
        * gate_cap
        * mx.sigmoid(gate_f)
        * mx.tanh(up_f / up_cap)
        * up_cap
    ).astype(dtype)


@mx.compile
def _route(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    top_k: int,
    route_scale: float,
) -> tuple[mx.array, mx.array]:
    scores = mx.sigmoid(x.astype(mx.float32) @ weight.astype(mx.float32).T)
    indices = mx.argpartition(-(scores + bias), top_k - 1, axis=-1)[..., :top_k]
    indices = mx.stop_gradient(indices)
    weights = mx.take_along_axis(scores, indices, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20) * route_scale
    return indices, weights


@mx.compile
def _combine_routes(out: mx.array, weights: mx.array) -> mx.array:
    return (out.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(out.dtype)


@mx.compile
def _attention_residual(
    states: mx.array, query: mx.array, normalize_values: bool
) -> mx.array:
    states_f = states.astype(mx.float32)
    keys = mx.fast.rms_norm(states_f, None, 1e-6)
    scores = (keys @ query.reshape(-1, states_f.shape[-1]).T) * (
        states_f.shape[-1] ** -0.5
    )
    weights = mx.softmax(scores, axis=-2).swapaxes(-1, -2)
    return weights @ (keys if normalize_values else states_f)


class ShortConvolution(nn.Module):
    """Static depthwise causal short convolution (used on SWA & residual paths)."""

    def __init__(self, channels: int, kernel_size: int, conv_idx: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv_idx = conv_idx
        self.conv = nn.Conv1d(
            channels, channels, kernel_size, groups=channels, bias=False
        )

    def __call__(
        self,
        x: mx.array,
        cache: Optional[ConvStateCache] = None,
        residual: Optional[mx.array] = None,
        output_dtype: Optional[mx.Dtype] = None,
        use_fused: bool = False,
        tree_parents: Optional[tuple[int, ...]] = None,
    ) -> mx.array:
        out_dt = x.dtype if output_dtype is None else output_dtype
        k = self.kernel_size
        if tree_parents is not None and k == 4:
            from .tree_spec import tree_short_conv

            state = cache[self.conv_idx] if cache is not None else None
            if state is None:
                state = mx.zeros((x.shape[0], k - 1, x.shape[-1]), dtype=mx.float32)
            if cache is not None and cache.recording:
                cache.record_input(self.conv_idx, state, x)
            return tree_short_conv(
                x,
                state,
                self.conv.weight,
                tree_parents,
                residual=residual,
                out_dtype=out_dt,
            )
        if (
            use_fused
            and k == 4
            and x.dtype == mx.bfloat16
            and kernels_available()
        ):
            state = cache[self.conv_idx] if cache is not None else None
            if state is None:
                state = mx.zeros((x.shape[0], k - 1, x.shape[-1]), dtype=mx.float32)
            out, nstate = short_conv(
                x, state, self.conv.weight, residual=residual, out_dtype=out_dt
            )
            if cache is not None:
                if cache.recording:
                    cache.record_input(self.conv_idx, state, x)
                cache[self.conv_idx] = nstate
            return out

        xf = x.astype(mx.float32)
        if cache is not None:
            state = cache[self.conv_idx]
            if state is None:
                state = mx.zeros((x.shape[0], k - 1, x.shape[-1]), dtype=mx.float32)
            if cache.recording:
                cache.record_input(self.conv_idx, state, x)
            context = mx.concatenate([state, xf], axis=1)
            cache[self.conv_idx] = context[:, -(k - 1) :]
        else:
            context = mx.pad(xf, [(0, 0), (k - 1, 0), (0, 0)])

        out = mx.conv1d(context, self.conv.weight.astype(mx.float32), groups=x.shape[-1])
        out = ((out + xf) / math.sqrt(k + 1)).astype(x.dtype)
        if residual is not None:
            out = out.astype(mx.float32) + residual.astype(mx.float32)
        return out.astype(out_dt)


class DynamicShortConvolution(nn.Module):
    """Input-dependent head-grouped short convolution (used on Global K/V)."""

    def __init__(
        self, config: TextConfig, channels: int, num_heads: int, conv_idx: int
    ) -> None:
        super().__init__()
        self.kernel_size = config.sconv_kernel_size
        self.num_heads = num_heads
        self.conv_idx = conv_idx
        self.static_weight = mx.zeros((self.kernel_size, channels))
        self.weight_proj = nn.Linear(
            config.hidden_size, num_heads * self.kernel_size, bias=False
        )

    def __call__(
        self,
        x: mx.array,
        dynamic_input: mx.array,
        cache: Optional[ConvStateCache] = None,
        use_fused: bool = False,
        tree_parents: Optional[tuple[int, ...]] = None,
    ) -> mx.array:
        b, length, channels = x.shape
        k = self.kernel_size
        if tree_parents is not None and k == 4:
            xf = x.astype(mx.float32)
            state = cache[self.conv_idx] if cache is not None else None
            if state is None:
                state = mx.zeros((b, k - 1, channels), dtype=mx.float32)
            if cache is not None and cache.recording:
                cache.record_input(self.conv_idx, state, x)
            buf = mx.concatenate([state.astype(mx.float32), xf], axis=1)
            # Build exact tree-ancestor tap indices for lags 0..3
            lag_idx: list[list[int]] = [[] for _ in range(k)]
            for node in range(length):
                cur = node
                for lag in range(k):
                    lag_idx[lag].append(max(0, cur + (k - 1)))
                    cur = tree_parents[cur] if cur >= 0 else (cur - 1)
            dynamic = (
                self.weight_proj(dynamic_input)
                .astype(mx.float32)
                .reshape(b, length, self.num_heads, 1, k)
            )
            weights = self.static_weight.T.reshape(self.num_heads, -1, k) + dynamic
            out = mx.zeros_like(xf).reshape(b, length, self.num_heads, -1)
            for lag in range(k):
                # lag=0 -> current node (tap weight[..., 0] in DynamicShortConvolution)
                vals = buf[:, mx.array(lag_idx[lag], dtype=mx.int32), :].reshape(out.shape)
                out = out + vals * weights[..., lag]
            return ((out.reshape(x.shape) + xf) / math.sqrt(2 * k + 1)).astype(x.dtype)
        if (
            use_fused
            and k == 4
            and x.dtype == mx.bfloat16
            and kernels_available()
        ):
            state = cache[self.conv_idx] if cache is not None else None
            if state is None:
                state = mx.zeros((b, k - 1, channels), dtype=mx.float32)
            dyn = self.weight_proj(dynamic_input).astype(mx.float32)
            out, nstate = dynamic_conv(x, state, self.static_weight, dyn, self.num_heads)
            if cache is not None:
                if cache.recording:
                    cache.record_input(self.conv_idx, state, x)
                cache[self.conv_idx] = nstate
            return out

        xf = x.astype(mx.float32)
        if cache is not None:
            state = cache[self.conv_idx]
            if state is None:
                state = mx.zeros((b, k - 1, channels), dtype=mx.float32)
            if cache.recording:
                cache.record_input(self.conv_idx, state, x)
            context = mx.concatenate([state, xf], axis=1)
            cache[self.conv_idx] = context[:, -(k - 1) :]
        else:
            context = mx.pad(xf, [(0, 0), (k - 1, 0), (0, 0)])

        dynamic = (
            self.weight_proj(dynamic_input)
            .astype(mx.float32)
            .reshape(b, length, self.num_heads, 1, k)
        )
        weights = self.static_weight.T.reshape(self.num_heads, -1, k) + dynamic
        out = mx.zeros_like(xf).reshape(b, length, self.num_heads, -1)
        for lag in range(k):
            values = context[:, k - 1 - lag : k - 1 - lag + length].reshape(out.shape)
            out = out + values * weights[..., lag]
        return ((out.reshape(x.shape) + xf) / math.sqrt(2 * k + 1)).astype(x.dtype)


_ATTN_PROJ_NAMES = ("q_proj", "gate_proj", "r_proj", "sink_proj", "k_proj", "v_proj")


class Attention(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.is_sliding = config.layer_is_sliding(layer_idx)
        self.head_dim = config.swa_head_dim if self.is_sliding else config.head_dim
        self.n_heads = (
            config.swa_num_attention_heads
            if self.is_sliding
            else config.num_attention_heads
        )
        self.n_kv = (
            config.swa_num_key_value_heads
            if self.is_sliding
            else config.num_key_value_heads
        )
        self.sliding = config.sliding_window_size if self.is_sliding else 0
        self.rel_extent = self.sliding or config.rel_extent

        self.q_proj = nn.Linear(
            config.hidden_size, self.n_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.n_kv * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.n_kv * self.head_dim, bias=False
        )
        self.r_proj = nn.Linear(
            config.hidden_size, self.n_heads * config.d_rel, bias=False
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, config.hidden_size, bias=False
        )
        self.gate_proj = nn.Linear(
            config.hidden_size, self.n_heads * self.head_dim, bias=False
        )
        self.sink_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)
        self.q_scale = mx.ones((self.n_heads, self.head_dim))
        self.rel_scale = mx.ones((self.n_heads, config.d_rel))
        self.rel_proj = mx.zeros((config.d_rel, self.rel_extent))

        channels = self.n_kv * self.head_dim
        self.k_sconv = (
            ShortConvolution(channels, config.sconv_kernel_size, 0)
            if self.is_sliding
            else DynamicShortConvolution(config, channels, self.n_kv, 0)
        )
        self.v_sconv = (
            ShortConvolution(channels, config.sconv_kernel_size, 1)
            if self.is_sliding
            else DynamicShortConvolution(config, channels, self.n_kv, 1)
        )
        self.fused = False

    def fuse(self) -> None:
        if self.fused:
            return
        first = self.q_proj
        if isinstance(first, nn.QuantizedLinear) and not isinstance(
            self.sink_proj, nn.QuantizedLinear
        ):
            self.sink_proj = nn.QuantizedLinear.from_linear(
                self.sink_proj,
                group_size=first.group_size,
                bits=first.bits,
                mode=first.mode,
            )
        mods = [getattr(self, n) for n in _ATTN_PROJ_NAMES]
        self._sizes = tuple(m.weight.shape[0] for m in mods)
        if isinstance(first, nn.QuantizedLinear):
            same = all(
                isinstance(m, nn.QuantizedLinear)
                and (m.bits, m.group_size, m.mode)
                == (first.bits, first.group_size, first.mode)
                for m in mods
            )
            if not same:
                raise ValueError("Cannot fuse attention projections with mixed quant specs")
            out_dim = sum(self._sizes)
            fused = nn.QuantizedLinear(
                first.scales.shape[-1] * first.group_size,
                out_dim,
                bias=False,
                group_size=first.group_size,
                bits=first.bits,
                mode=first.mode,
            )
            fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
            fused.scales = mx.concatenate([m.scales for m in mods], axis=0)
            if first.get("biases") is not None:
                fused.biases = mx.concatenate([m.biases for m in mods], axis=0)
        else:
            fused = nn.Linear(first.weight.shape[1], sum(self._sizes), bias=False)
            fused.weight = mx.concatenate([m.weight for m in mods], axis=0)

        for n in _ATTN_PROJ_NAMES:
            delattr(self, n)
        self.qkvrg_proj = fused
        self._rel_t_cache = mx.contiguous(self.rel_proj.T.astype(mx.bfloat16))
        mx.eval(fused.parameters(), self._rel_t_cache)
        self.fused = True

    def _rel_table(self, dtype: mx.Dtype) -> mx.array:
        t = getattr(self, "_rel_t_cache", None)
        if t is None or t.dtype != dtype:
            t = self._rel_t_cache = mx.contiguous(self.rel_proj.T.astype(dtype))
            mx.eval(t)
        return t

    def _rows(self, x: mx.array, a: int, b: int) -> mx.array:
        f = self.qkvrg_proj
        if isinstance(f, nn.QuantizedLinear):
            biases = f.get("biases")
            return mx.quantized_matmul(
                x,
                f.weight[a:b],
                f.scales[a:b],
                biases[a:b] if biases is not None else None,
                transpose=True,
                group_size=f.group_size,
                bits=f.bits,
                mode=f.mode,
            )
        return x @ f.weight[a:b].T

    def __call__(
        self,
        x: mx.array,
        key_input: Optional[mx.array] = None,
        value_input: Optional[mx.array] = None,
        cache: Optional[VisitCache] = None,
        use_fused: bool = False,
        step_metas: Optional[dict[str, Any]] = None,
        tree_spec: Any = None,
    ) -> mx.array:
        if use_fused and self.fused:
            return self._call_fused(x, key_input, value_input, cache, step_metas, tree_spec=tree_spec)

        b, length, _ = x.shape
        cfg = self.config
        kv = cache.kv if cache is not None else None
        conv = cache.conv if cache is not None else None
        key_in = x if key_input is None else key_input
        val_in = x if value_input is None else value_input

        q = self.q_proj(x).reshape(b, length, self.n_heads, self.head_dim)
        k = self.k_proj(key_in)
        v = self.v_proj(val_in)
        r = self.r_proj(x).reshape(b, length, self.n_heads, cfg.d_rel)

        if self.is_sliding:
            k = self.k_sconv(k, conv)
            v = self.v_sconv(v, conv)
        else:
            k = self.k_sconv(k, key_in, conv)
            v = self.v_sconv(v, val_in, conv)

        k = k.reshape(b, length, self.n_kv, self.head_dim)
        v = v.reshape(b, length, self.n_kv, self.head_dim)

        q = l2_clip(q, cfg.qk_l2_clip_threshold, self.q_scale)
        k = l2_clip(k, cfg.qk_l2_clip_threshold)
        if cfg.use_value_norm_no_gamma:
            v = mx.fast.rms_norm(v.astype(mx.float32), None, cfg.rms_norm_eps).astype(
                x.dtype
            )
        r = l2_clip(r, cfg.rel_l2_clip_threshold, self.rel_scale)

        if not self.is_sliding and cfg.log_scaling_n_floor is not None:
            offset = kv.offset if kv is not None else 0
            positions = mx.arange(length) + mx.array(offset)[..., None] + 1
            tau = 1.0 + cfg.log_scaling_alpha * mx.log(
                mx.maximum(positions / cfg.log_scaling_n_floor, 1.0)
            )
            q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
            r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        sinks = self.sink_proj(x).transpose(0, 2, 1)[..., None]
        rel_proj = self.rel_proj.astype(x.dtype)

        if isinstance(kv, SinkRingKVCache):
            if length == 1:
                k, v, oldest, n = kv.update_and_fetch_ring_with_sink(k, v)
                w = kv.max_size
                chrono = banded_additive_mask(
                    r,
                    rel_proj,
                    n - 1,
                    n,
                    self.sliding,
                    self.rel_extent,
                    shape_ref=k[..., :n, :],
                )
                if n < w:
                    pad = mx.full((*chrono.shape[:-1], w - n), -1e30, chrono.dtype)
                    phys = mx.concatenate([chrono, pad], axis=-1)
                else:
                    phys = mx.roll(chrono, oldest, axis=-1) if oldest else chrono
                mask = mx.concatenate([phys, sinks.astype(phys.dtype)], axis=-1)
            else:
                if conv is not None and conv.recording and length <= kv.max_size:
                    old_k = kv._temporal_order(kv.keys) if (kv.keys is not None and kv.offset > 0) else None
                    old_v = kv._temporal_order(kv.values) if (kv.values is not None and kv.offset > 0) else None
                    kv.update_and_fetch_ring_block(k, v, record_backup=True)
                    if old_k is not None:
                        keep_ctx = min(old_k.shape[2], kv.max_size - 1)
                        ck = mx.concatenate([old_k[..., -keep_ctx:, :], k], axis=2)
                        cv = mx.concatenate([old_v[..., -keep_ctx:, :], v], axis=2)
                    else:
                        ck, cv = k, v
                    b0, h0, _, d0 = ck.shape
                    k = mx.concatenate([ck, mx.zeros((b0, h0, 1, d0), ck.dtype)], axis=2)
                    v = mx.concatenate([cv, mx.zeros((b0, h0, 1, cv.shape[3]), cv.dtype)], axis=2)
                else:
                    k, v = kv.update_and_fetch_chrono_with_sink(k, v)
                size = k.shape[2] - 1
                mask = banded_additive_mask(
                    r,
                    rel_proj,
                    size - length,
                    size,
                    self.sliding,
                    self.rel_extent,
                    shape_ref=k[..., :size, :],
                )
                mask = mx.concatenate([mask, sinks.astype(mask.dtype)], axis=-1)
        elif isinstance(kv, SinkKVCache):
            k, v = kv.update_and_fetch_with_sink(k, v)
            size = k.shape[2] - 1
            mask = banded_additive_mask(
                r,
                rel_proj,
                size - length,
                size,
                self.sliding,
                self.rel_extent,
                shape_ref=k[..., :size, :],
            )
            mask = mx.concatenate([mask, sinks.astype(mask.dtype)], axis=-1)
        else:
            size = k.shape[2]
            mask = banded_additive_mask(
                r,
                rel_proj,
                size - length,
                size,
                self.sliding,
                self.rel_extent,
                shape_ref=k,
            )
            mask = mx.concatenate([mask, sinks.astype(mask.dtype)], axis=-1)
            zeros = mx.zeros((b, self.n_kv, 1, self.head_dim), k.dtype)
            k = mx.concatenate([k, zeros], axis=2)
            v = mx.concatenate([v, zeros], axis=2)

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        gate = mx.sigmoid(self.gate_proj(x).astype(mx.float32))
        out = (out.astype(mx.float32) * gate).astype(x.dtype)
        return self.o_proj(out)

    def _call_fused(
        self,
        x: mx.array,
        key_input: Optional[mx.array],
        value_input: Optional[mx.array],
        cache: Optional[VisitCache],
        step_metas: Optional[dict[str, Any]] = None,
        tree_spec: Any = None,
    ) -> mx.array:
        b, length, _ = x.shape
        cfg = self.config
        kv = cache.kv if cache is not None else None
        conv = cache.conv if cache is not None else None

        nq, ng, nr, ns, nk, nv = self._sizes
        o1 = nq
        o2 = o1 + ng
        o3 = o2 + nr
        os = o3 + ns
        o4 = os + nk
        same = (key_input is None or key_input is x) and (
            value_input is None or value_input is x
        )
        if same:
            y = self.qkvrg_proj(x)
            key_in = val_in = x
        else:
            y = self._rows(x, 0, os)
            key_in, val_in = key_input, value_input

        log_scaling = (
            (cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
            if not self.is_sliding and cfg.log_scaling_n_floor is not None
            else None
        )
        offset = kv.offset if kv is not None else 0

        if tree_spec is not None and b == 1 and kv is not None:
            k_in_raw = y[..., os:o4] if same else self._rows(key_in, os, o4)
            v_in_raw = y[..., o4 : o4 + nv] if same else self._rows(val_in, o4, o4 + nv)
            if self.is_sliding:
                k = self.k_sconv(k_in_raw, conv, tree_parents=tree_spec.parents)
                v = self.v_sconv(v_in_raw, conv, tree_parents=tree_spec.parents)
            else:
                k = self.k_sconv(k_in_raw, key_in, conv, tree_parents=tree_spec.parents)
                v = self.v_sconv(v_in_raw, val_in, conv, tree_parents=tree_spec.parents)

            q = l2_clip(
                y[..., :o1].reshape(b, length, self.n_heads, self.head_dim),
                cfg.qk_l2_clip_threshold,
                self.q_scale,
            )
            k = l2_clip(k.reshape(b, length, self.n_kv, self.head_dim), cfg.qk_l2_clip_threshold)
            v = v.reshape(b, length, self.n_kv, self.head_dim)
            if cfg.use_value_norm_no_gamma:
                v = mx.fast.rms_norm(v.astype(mx.float32), None, cfg.rms_norm_eps).astype(x.dtype)
            r = l2_clip(
                y[..., o2:o3].reshape(b, length, self.n_heads, cfg.d_rel),
                cfg.rel_l2_clip_threshold,
                self.rel_scale,
            )
            if log_scaling is not None:
                positions = mx.array(tree_spec.depths, dtype=mx.int32)[None, :] + offset + 1
                tau = 1.0 + cfg.log_scaling_alpha * mx.log(
                    mx.maximum(positions / cfg.log_scaling_n_floor, 1.0)
                )
                q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
            q, k, v = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)

            sinks_2d = y[..., o3:os].transpose(0, 2, 1)
            sinks = sinks_2d[..., None]
            rel_proj = self.rel_proj.astype(x.dtype)
            k_all, v_all, prev_len = kv.prepare_tree_verify_with_sink(k, v)
            mask = banded_additive_mask_tree(
                r, rel_proj, prev_len, tree_spec.parents, tree_spec.depths, self.sliding, self.rel_extent
            )
            mask = mx.concatenate([mask, sinks.astype(mask.dtype)], axis=-1)
            out = mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=self.head_dim**-0.5, mask=mask
            )
            out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
            gate = mx.sigmoid(y[..., o1:o2].astype(mx.float32))
            out = (out.astype(mx.float32) * gate).astype(x.dtype)
            return self.o_proj(out)

        if (
            b == 1
            and 1 <= length <= 16
            and self.is_sliding
            and self.head_dim == 128
            and cfg.use_value_norm_no_gamma
            and kernels_available()
        ):
            k_state = (
                conv[0]
                if (conv is not None and conv[0] is not None)
                else mx.zeros((1, 3, nk), dtype=mx.float32)
            )
            v_state = (
                conv[1]
                if (conv is not None and conv[1] is not None)
                else mx.zeros((1, 3, nv), dtype=mx.float32)
            )
            k_raw = None if same else self._rows(key_in, os, o4)
            v_raw = None if same else self._rows(val_in, o4, o4 + nv)
            prep_fn = swa_sconv_attn_prep_1tok if length == 1 else swa_sconv_attn_prep_block
            q, k, v, r, k_ns, v_ns = prep_fn(
                y,
                k_raw,
                v_raw,
                k_state,
                self.k_sconv.conv.weight,
                v_state,
                self.v_sconv.conv.weight,
                self.q_scale,
                self.rel_scale,
                o2,
                self.n_heads,
                self.n_kv,
                cfg.d_rel,
                cfg.qk_l2_clip_threshold,
                cfg.rel_l2_clip_threshold,
                cfg.rms_norm_eps,
                o_k=os,
                o_v=o4,
            )
            if conv is not None:
                if conv.recording:
                    conv.record_input(0, k_state, y[..., os:o4] if same else k_raw)
                    conv.record_input(1, v_state, y[..., o4 : o4 + nv] if same else v_raw)
                conv[0] = k_ns
                conv[1] = v_ns
        else:
            k = y[..., os:o4] if same else self._rows(key_in, os, o4)
            v = y[..., o4 : o4 + nv] if same else self._rows(val_in, o4, o4 + nv)
            if self.is_sliding:
                k = self.k_sconv(k, conv, use_fused=True)
                v = self.v_sconv(v, conv, use_fused=True)
            else:
                k = self.k_sconv(k, key_in, conv, use_fused=True)
                v = self.v_sconv(v, val_in, conv, use_fused=True)

            if (
                b == 1
                and self.head_dim == 128
                and cfg.use_value_norm_no_gamma
                and kernels_available()
            ):
                p_meta = None
                if step_metas is not None and length == 1 and "prep" in step_metas:
                    po, pm = step_metas["prep"]
                    if po == offset:
                        p_meta = pm
                q, k, v, r = attn_prep(
                    y,
                    k,
                    v,
                    self.q_scale,
                    self.rel_scale,
                    o2,
                    self.n_heads,
                    self.n_kv,
                    cfg.d_rel,
                    cfg.qk_l2_clip_threshold,
                    cfg.rel_l2_clip_threshold,
                    cfg.rms_norm_eps,
                    offset=offset,
                    log_scaling=log_scaling,
                    meta=p_meta,
                )
            else:
                q = l2_clip(y[..., :o1].reshape(b, length, self.n_heads, self.head_dim), cfg.qk_l2_clip_threshold, self.q_scale)
                k = l2_clip(k.reshape(b, length, self.n_kv, self.head_dim), cfg.qk_l2_clip_threshold)
                v = v.reshape(b, length, self.n_kv, self.head_dim)
                if cfg.use_value_norm_no_gamma:
                    v = mx.fast.rms_norm(v.astype(mx.float32), None, cfg.rms_norm_eps).astype(x.dtype)
                r = l2_clip(y[..., o2:o3].reshape(b, length, self.n_heads, cfg.d_rel), cfg.rel_l2_clip_threshold, self.rel_scale)
                if log_scaling is not None:
                    positions = mx.arange(length) + mx.array(offset)[..., None] + 1
                    tau = 1.0 + cfg.log_scaling_alpha * mx.log(mx.maximum(positions / cfg.log_scaling_n_floor, 1.0))
                    q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                    r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
                q, k, v = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)

        if b == 1 and isinstance(kv, SinkRingKVCache) and length == 1 and self.head_dim == 128:
            k, v, oldest, n = kv.update_and_fetch_ring_with_sink(k, v)
            r_meta = None
            if step_metas is not None and "ring" in step_metas:
                rsig, rm = step_metas["ring"]
                if rsig == (n, oldest if n >= kv.max_size else 0, int(n >= kv.max_size)):
                    r_meta = rm
            out = ring_decode_attention_1pass_gated(
                q,
                k,
                v,
                n,
                oldest,
                kv.max_size,
                r,
                self._rel_table(x.dtype),
                y,
                o1,
                o_sink=o3,
                meta=r_meta,
            )
            return self.o_proj(out)

        if (
            b == 1
            and isinstance(kv, SinkRingKVCache)
            and 1 < length <= 16
            and self.head_dim == 128
        ):
            record_b = bool(conv is not None and conv.recording)
            if record_b:
                k_buf, v_buf, oldest, n_hist = kv.prepare_verify_ring_block(k, v)
                out = ring_verify_ro_attention_gated(
                    q,
                    k_buf,
                    v_buf,
                    k,
                    v,
                    n_hist,
                    oldest,
                    kv.max_size,
                    r,
                    self._rel_table(x.dtype),
                    y,
                    o1,
                    o_sink=o3,
                )
            else:
                k, v, oldest, n = kv.update_and_fetch_ring_block(
                    k, v, record_backup=False
                )
                old_k, old_v, old_start = kv._last_overwritten
                out = ring_verify_attention_gated(
                    q,
                    k,
                    v,
                    n,
                    oldest,
                    kv.max_size,
                    r,
                    self._rel_table(x.dtype),
                    y,
                    o1,
                    o_sink=o3,
                    prev_keys=old_k,
                    prev_values=old_v,
                    prev_start=old_start,
                )
            return self.o_proj(out)

        if b == 1 and isinstance(kv, HadamardK8V4SinkKVCache) and length <= 16 and self.head_dim == 128:
            k_q, k_s, v_q, v_s = kv.update_k8v4(k, v)
            if (
                kv.sparse_budget > 0
                and kv.offset > kv.sparse_budget
                and kv.p_min is not None
                and kv.p_max is not None
            ):
                out = full_decode_attention_k8v4_sparse_gated(
                    q,
                    k_q,
                    k_s,
                    v_q,
                    v_s,
                    kv.p_min,
                    kv.p_max,
                    kv.offset,
                    kv.sparse_budget,
                    r,
                    self._rel_table(x.dtype),
                    None,
                    y,
                    o1,
                    o_sink=o3,
                )
                return self.o_proj(out)
            f2_meta = None
            if step_metas is not None and length == 1 and "full2" in step_metas:
                fo, fm = step_metas["full2"]
                if fo == kv.offset:
                    f2_meta = fm
            out = full_decode_attention_k8v4_gated(
                q,
                k_q,
                k_s,
                v_q,
                v_s,
                kv.offset,
                r,
                self._rel_table(x.dtype),
                None,
                y,
                o1,
                o_sink=o3,
                meta=f2_meta,
            )
            return self.o_proj(out)

        if b == 1 and isinstance(kv, SinkKVCache) and length <= 8 and self.head_dim == 128:
            k, v = kv.update_and_fetch_with_sink(k, v)
            if length == 1 and kv.offset <= 512:
                f1_meta = None
                if step_metas is not None and "full1" in step_metas:
                    fo, fm = step_metas["full1"]
                    if fo == kv.offset:
                        f1_meta = fm
                out = full_decode_attention_1pass_gated(
                    q,
                    k,
                    v,
                    kv.offset,
                    r,
                    self._rel_table(x.dtype),
                    y,
                    o1,
                    o_sink=o3,
                    meta=f1_meta,
                )
            else:
                f2_meta = None
                if step_metas is not None and length == 1 and "full2" in step_metas:
                    fo, fm = step_metas["full2"]
                    if fo == kv.offset:
                        f2_meta = fm
                out = full_decode_attention_gated(
                    q,
                    k,
                    v,
                    kv.offset,
                    r,
                    self._rel_table(x.dtype),
                    None,
                    y,
                    o1,
                    o_sink=o3,
                    meta=f2_meta,
                )
            return self.o_proj(out)

        sinks_2d = y[..., o3:os].transpose(0, 2, 1)  # (B, H, L)
        rel_proj = self.rel_proj.astype(x.dtype)

        if b == 1 and isinstance(kv, HadamardK8V4SinkKVCache) and length >= 16 and self.head_dim == 128:
            prev = kv.offset
            if prev <= _global_nax_prev_limit() and nax_available():
                k_fp, v_fp = kv.update_and_fetch_with_sink(k, v)
                k_fp, v_fp = k_fp[..., :-1, :], v_fp[..., :-1, :]
                rel_logits = (r @ rel_proj).transpose(0, 2, 1, 3)
                out = band_attention_nax(
                    q, k_fp, v_fp, rel_logits, sinks_2d, self.rel_extent, self.sliding
                )
                gate = mx.sigmoid(y[..., o1:o2].astype(mx.float32))
                out = (
                    out.transpose(0, 2, 1, 3).reshape(b, length, -1).astype(mx.float32) * gate
                ).astype(x.dtype)
                return self.o_proj(out)
            k_q, k_s, v_q, v_s = kv.update_k8v4(k, v)
            out = prefill_attention_k8v4_gated(
                q,
                k_q,
                k_s,
                v_q,
                v_s,
                kv.offset,
                r,
                self._rel_table(x.dtype),
                y,
                o1,
                o_sink=o3,
            )
            return self.o_proj(out)

        if b == 1 and length >= 16 and self.head_dim == 128 and nax_available():
            if isinstance(kv, SinkRingKVCache):
                k, v = kv.update_and_fetch_chrono_with_sink(k, v)
                k, v = k[..., :-1, :], v[..., :-1, :]
            elif isinstance(kv, SinkKVCache):
                k, v = kv.update_and_fetch_with_sink(k, v)
                k, v = k[..., :-1, :], v[..., :-1, :]
            rel_logits = (r @ rel_proj).transpose(0, 2, 1, 3)
            out = band_attention_nax(
                q, k, v, rel_logits, sinks_2d, self.rel_extent, self.sliding
            )
            gate = mx.sigmoid(y[..., o1:o2].astype(mx.float32))
            out = (
                out.transpose(0, 2, 1, 3).reshape(b, length, -1).astype(mx.float32) * gate
            ).astype(x.dtype)
            return self.o_proj(out)

        # Fallback for 1 < length < 16 on SWA or un-cached forward
        sinks = sinks_2d[..., None]
        if isinstance(kv, SinkRingKVCache):
            k, v = kv.update_and_fetch_chrono_with_sink(k, v)
            size = k.shape[2] - 1
            mask = banded_additive_mask(
                r, rel_proj, size - length, size, self.sliding, self.rel_extent, shape_ref=k[..., :size, :]
            )
            mask = mx.concatenate([mask, sinks.astype(mask.dtype)], axis=-1)
        elif isinstance(kv, SinkKVCache):
            k, v = kv.update_and_fetch_with_sink(k, v)
            size = k.shape[2] - 1
            mask = banded_additive_mask(
                r, rel_proj, size - length, size, self.sliding, self.rel_extent, shape_ref=k[..., :size, :]
            )
            mask = mx.concatenate([mask, sinks.astype(mask.dtype)], axis=-1)
        else:
            size = k.shape[2]
            mask = banded_additive_mask(
                r, rel_proj, size - length, size, self.sliding, self.rel_extent, shape_ref=k
            )
            mask = mx.concatenate([mask, sinks.astype(mask.dtype)], axis=-1)
            zeros = mx.zeros((b, self.n_kv, 1, self.head_dim), k.dtype)
            k = mx.concatenate([k, zeros], axis=2)
            v = mx.concatenate([v, zeros], axis=2)

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.head_dim**-0.5, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        gate = mx.sigmoid(y[..., o1:o2].astype(mx.float32))
        out = (out.astype(mx.float32) * gate).astype(x.dtype)
        return self.o_proj(out)

    def _call_paged(
        self,
        x: mx.array,
        key_input: Optional[mx.array],
        value_input: Optional[mx.array],
        ctx: PagedBatchContext,
        visit: int,
    ) -> mx.array:
        """Zero-copy batched decode (B>=1, L=1) and paged chunked prefill (B=1, L>=1)."""
        if not self.fused:
            self.fuse()
        b, length, _ = x.shape
        cfg = self.config
        pool = ctx.pool
        nq, ng, nr, ns, nk, nv = self._sizes
        o1 = nq
        o2 = o1 + ng
        o3 = o2 + nr
        os = o3 + ns
        o4 = os + nk
        same = (key_input is None or key_input is x) and (
            value_input is None or value_input is x
        )
        if same:
            y = self.qkvrg_proj(x)
            key_in = val_in = x
        else:
            y = self._rows(x, 0, os)
            key_in, val_in = key_input, value_input

        log_scaling = (
            (cfg.log_scaling_alpha, cfg.log_scaling_n_floor)
            if not self.is_sliding and cfg.log_scaling_n_floor is not None
            else None
        )
        k_conv_pool = pool.conv_pools[visit][0]
        v_conv_pool = pool.conv_pools[visit][1]

        if ctx.mode == "decode":
            assert length == 1
            assert ctx.slot_ids is not None
            if self.is_sliding:
                swa_id = pool.visit_to_swa[visit]
                k_raw = None if same else self._rows(key_in, os, o4)
                v_raw = None if same else self._rows(val_in, o4, o4 + nv)
                q, k, v, r, _ = batched_swa_sconv_attn_prep_pool_1tok(
                    y,
                    k_raw,
                    v_raw,
                    k_conv_pool,
                    self.k_sconv.conv.weight,
                    v_conv_pool,
                    self.v_sconv.conv.weight,
                    self.q_scale,
                    self.rel_scale,
                    ctx.slot_ids,
                    o2,
                    self.n_heads,
                    self.n_kv,
                    cfg.d_rel,
                    cfg.qk_l2_clip_threshold,
                    cfg.rel_l2_clip_threshold,
                    cfg.rms_norm_eps,
                    o_k=os,
                    o_v=o4,
                )
                ks_p = pool.swa_k_s[swa_id] if pool.swa_k_s is not None else None
                vs_p = pool.swa_v_s[swa_id] if pool.swa_v_s is not None else None
                assert ctx.ring_write_pos is not None and ctx.ring_slot_meta is not None
                dep_w = batched_ring_write_1tok(
                    pool.swa_k[swa_id],
                    pool.swa_v[swa_id],
                    k,
                    v,
                    ctx.slot_ids,
                    ctx.ring_write_pos,
                    k_s_pool=ks_p,
                    v_s_pool=vs_p,
                )
                out = batched_ring_decode_attention_1pass_gated(
                    q,
                    pool.swa_k[swa_id],
                    pool.swa_v[swa_id],
                    r,
                    self._rel_table(x.dtype),
                    y,
                    ctx.ring_slot_meta,
                    pool.window,
                    o1,
                    o3,
                    dep_w,
                    k_s_pool=ks_p,
                    v_s_pool=vs_p,
                )
                return self.o_proj(out)

            # Global visit batched paged k8v4 decode
            glob_id = pool.visit_to_global[visit]
            k_raw = y[..., os:o4] if same else self._rows(key_in, os, o4)
            v_raw = y[..., o4 : o4 + nv] if same else self._rows(val_in, o4, o4 + nv)
            dyn_k = self.k_sconv.weight_proj(key_in).astype(mx.float32)
            dyn_v = self.v_sconv.weight_proj(val_in).astype(mx.float32)
            k_c = batched_dynamic_conv_pool_1tok(
                k_raw, k_conv_pool, self.k_sconv.static_weight, dyn_k, self.k_sconv.num_heads, ctx.slot_ids
            )
            v_c = batched_dynamic_conv_pool_1tok(
                v_raw, v_conv_pool, self.v_sconv.static_weight, dyn_v, self.v_sconv.num_heads, ctx.slot_ids
            )
            assert (
                ctx.seq_offsets is not None
                and ctx.write_pages is not None
                and ctx.write_slots is not None
                and ctx.block_table is not None
                and ctx.seq_lens_after is not None
            )
            q, k, v, r = batched_attn_prep_1tok(
                y,
                k_c,
                v_c,
                self.q_scale,
                self.rel_scale,
                o2,
                self.n_heads,
                self.n_kv,
                cfg.d_rel,
                cfg.qk_l2_clip_threshold,
                cfg.rel_l2_clip_threshold,
                cfg.rms_norm_eps,
                offsets=ctx.seq_offsets,
                log_scaling=log_scaling,
            )
            dep_g = paged_k8v4_quantize_and_write(
                k,
                v,
                pool.global_k_q[glob_id],
                pool.global_k_s[glob_id],
                pool.global_v_q[glob_id],
                pool.global_v_s[glob_id],
                pool.global_p_min[glob_id],
                pool.global_p_max[glob_id],
                ctx.write_pages,
                ctx.write_slots,
                update_bounds=True,
            )
            out = batched_paged_k8v4_decode_gated(
                q,
                pool.global_k_q[glob_id],
                pool.global_k_s[glob_id],
                pool.global_v_q[glob_id],
                pool.global_v_s[glob_id],
                pool.global_p_min[glob_id],
                pool.global_p_max[glob_id],
                ctx.block_table,
                ctx.seq_lens_after,
                ctx.max_seq_len,
                pool.sparse_budget,
                r,
                self._rel_table(x.dtype),
                y,
                o1,
                o3,
                dep_g,
            )
            return self.o_proj(out)

        # ---- Prefill mode (B = 1, L >= 1) ----
        assert b == 1
        slot_id = ctx.prefill_slot_id
        start_pos = ctx.prefill_start_pos
        total_len = start_pos + length

        k_raw = y[..., os:o4] if same else self._rows(key_in, os, o4)
        v_raw = y[..., o4 : o4 + nv] if same else self._rows(val_in, o4, o4 + nv)
        if ctx.verify_record:
            ctx.verify_conv_inputs[(visit, 0)] = k_raw
            ctx.verify_conv_inputs[(visit, 1)] = v_raw
        k_st = k_conv_pool[slot_id : slot_id + 1]
        v_st = v_conv_pool[slot_id : slot_id + 1]
        if self.is_sliding:
            k_c, k_ns = short_conv(k_raw, k_st, self.k_sconv.conv.weight)
            v_c, v_ns = short_conv(v_raw, v_st, self.v_sconv.conv.weight)
        else:
            dyn_k = self.k_sconv.weight_proj(key_in).astype(mx.float32)
            dyn_v = self.v_sconv.weight_proj(val_in).astype(mx.float32)
            k_c, k_ns = dynamic_conv(k_raw, k_st, self.k_sconv.static_weight, dyn_k, self.k_sconv.num_heads)
            v_c, v_ns = dynamic_conv(v_raw, v_st, self.v_sconv.static_weight, dyn_v, self.v_sconv.num_heads)
        ctx.pending_deps.append(conv_state_pool_write_slot_inplace(k_conv_pool, slot_id, k_ns))
        ctx.pending_deps.append(conv_state_pool_write_slot_inplace(v_conv_pool, slot_id, v_ns))

        q, k, v, r = attn_prep(
            y,
            k_c,
            v_c,
            self.q_scale,
            self.rel_scale,
            o2,
            self.n_heads,
            self.n_kv,
            cfg.d_rel,
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.rms_norm_eps,
            offset=start_pos,
            log_scaling=log_scaling,
        )

        if not self.is_sliding:
            glob_id = pool.visit_to_global[visit]
            assert (
                ctx.write_pages is not None
                and ctx.write_slots is not None
                and ctx.touched_phys_pages is not None
                and ctx.touched_valid_lens is not None
                and ctx.block_table is not None
            )
            dep_w = paged_k8v4_quantize_and_write(
                k,
                v,
                pool.global_k_q[glob_id],
                pool.global_k_s[glob_id],
                pool.global_v_q[glob_id],
                pool.global_v_s[glob_id],
                pool.global_p_min[glob_id],
                pool.global_p_max[glob_id],
                ctx.write_pages,
                ctx.write_slots,
                update_bounds=False,
            )
            dep_b = paged_k8v4_update_bounds(
                pool.global_k_q[glob_id],
                pool.global_k_s[glob_id],
                pool.global_p_min[glob_id],
                pool.global_p_max[glob_id],
                ctx.touched_phys_pages,
                ctx.touched_valid_lens,
                dep_w,
            )
            ctx.pending_deps.append(dep_b)
            nax_prev_limit = _global_nax_prev_limit()
            if length >= 16 and start_pos <= nax_prev_limit and self.head_dim == 128 and nax_available():
                if start_pos == 0:
                    k_fp, v_fp = k, v
                else:
                    pk, pv = paged_k8v4_dequantize(
                        pool.global_k_q[glob_id],
                        pool.global_k_s[glob_id],
                        pool.global_v_q[glob_id],
                        pool.global_v_s[glob_id],
                        ctx.block_table,
                        start_pos,
                        x.dtype,
                        dep_tok=dep_w,
                    )
                    k_fp = mx.concatenate([pk, k], axis=2)
                    v_fp = mx.concatenate([pv, v], axis=2)
                sinks_2d = y[..., o3:os].transpose(0, 2, 1)
                rel_logits = (r @ self.rel_proj.astype(x.dtype)).transpose(0, 2, 1, 3)
                out = band_attention_nax(
                    q, k_fp, v_fp, rel_logits, sinks_2d, self.rel_extent, self.sliding
                )
                gate = mx.sigmoid(y[..., o1:o2].astype(mx.float32))
                out = (
                    out.transpose(0, 2, 1, 3).reshape(1, length, -1).astype(mx.float32) * gate
                ).astype(x.dtype)
                return self.o_proj(out)
            if length <= 16 and pool.sparse_budget > 0 and total_len > pool.sparse_budget:
                out = paged_verify_attention_k8v4_sparse_gated(
                    q,
                    pool.global_k_q[glob_id],
                    pool.global_k_s[glob_id],
                    pool.global_v_q[glob_id],
                    pool.global_v_s[glob_id],
                    pool.global_p_min[glob_id],
                    pool.global_p_max[glob_id],
                    ctx.block_table,
                    total_len,
                    pool.sparse_budget,
                    r,
                    self._rel_table(x.dtype),
                    y,
                    o1,
                    o3,
                    dep_b,
                )
                return self.o_proj(out)
            out = paged_prefill_attention_k8v4_gated(
                q,
                pool.global_k_q[glob_id],
                pool.global_k_s[glob_id],
                pool.global_v_q[glob_id],
                pool.global_v_s[glob_id],
                ctx.block_table,
                total_len,
                r,
                self._rel_table(x.dtype),
                y,
                o1,
                o3,
                dep_w,
            )
            return self.o_proj(out)

        # SWA chunked prefill
        swa_id = pool.visit_to_swa[visit]
        ks_p = pool.swa_k_s[swa_id] if pool.swa_k_s is not None else None
        vs_p = pool.swa_v_s[swa_id] if pool.swa_v_s is not None else None
        if start_pos > 0:
            n_hist = min(start_pos, pool.window)
            oldest_hist = (start_pos % pool.window) if start_pos >= pool.window else 0
            ek, ev = ring_extract_ordered(
                pool.swa_k[swa_id],
                pool.swa_v[swa_id],
                slot_id,
                n_hist,
                oldest_hist,
                pool.window,
                x.dtype,
                k_s_pool=ks_p,
                v_s_pool=vs_p,
            )
            keep_ctx = min(n_hist, pool.window - 1)
            k_att = mx.concatenate([ek[..., -keep_ctx:, :], k], axis=2)
            v_att = mx.concatenate([ev[..., -keep_ctx:, :], v], axis=2)
        else:
            k_att, v_att = k, v

        sinks_2d = y[..., o3:os].transpose(0, 2, 1)
        rel_proj = self.rel_proj.astype(x.dtype)
        if length >= 16 and self.head_dim == 128 and nax_available():
            rel_logits = (r @ rel_proj).transpose(0, 2, 1, 3)
            out = band_attention_nax(
                q, k_att, v_att, rel_logits, sinks_2d, self.rel_extent, self.sliding
            )
            gate = mx.sigmoid(y[..., o1:o2].astype(mx.float32))
            out = (
                out.transpose(0, 2, 1, 3).reshape(1, length, -1).astype(mx.float32) * gate
            ).astype(x.dtype)
        else:
            size = k_att.shape[2]
            mask = banded_additive_mask(
                r, rel_proj, size - length, size, self.sliding, self.rel_extent, shape_ref=k_att
            )
            mask = mx.concatenate([mask, sinks_2d[..., None].astype(mask.dtype)], axis=-1)
            zeros = mx.zeros((1, self.n_kv, 1, self.head_dim), k_att.dtype)
            out = mx.fast.scaled_dot_product_attention(
                q,
                mx.concatenate([k_att, zeros], axis=2),
                mx.concatenate([v_att, zeros], axis=2),
                scale=self.head_dim**-0.5,
                mask=mask,
            )
            out = out.transpose(0, 2, 1, 3).reshape(1, length, -1)
            gate = mx.sigmoid(y[..., o1:o2].astype(mx.float32))
            out = (out.astype(mx.float32) * gate).astype(x.dtype)

        # `guard=out` enforces read-before-write DAG ordering on `pool.swa_k/v[swa_id]`
        dep_r = ring_write_chunk_inplace(
            pool.swa_k[swa_id],
            pool.swa_v[swa_id],
            k,
            v,
            slot_id,
            start_pos % pool.window,
            pool.window,
            k_s_pool=ks_p,
            v_s_pool=vs_p,
            guard=out,
        )
        ctx.pending_deps.append(dep_r)
        return self.o_proj(out)


class SoftcappedSwiGLU(nn.Module):
    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap

    def __call__(self, up: mx.array, gate: mx.array) -> mx.array:
        return _softcapped_swiglu(up, gate, self.gate_cap, self.up_cap)


def _apply_top_p_elision(
    indices: mx.array,
    weights: mx.array,
    top_p: float,
    min_k: int = 2,
) -> tuple[mx.array, mx.array]:
    """Prune tail MoE experts without host sync by redirecting dropped slots to top-1 (weight=0)."""
    k = indices.shape[-1]
    if k <= min_k or top_p >= 1.0:
        return indices, weights
    order = mx.argsort(-weights, axis=-1)
    w_s = mx.take_along_axis(weights, order, axis=-1)
    idx_s = mx.take_along_axis(indices, order, axis=-1)
    w_sum = mx.maximum(mx.sum(w_s, axis=-1, keepdims=True), 1e-20)
    csum = mx.cumsum(w_s, axis=-1) - w_s
    rank = mx.arange(k)
    keep = (rank < min_k) | (csum < top_p * w_sum)
    zero = mx.array(0.0, dtype=weights.dtype)
    kept_sum = mx.maximum(mx.sum(mx.where(keep, w_s, zero), axis=-1, keepdims=True), 1e-20)
    w_new = mx.where(keep, w_s * (w_sum / kept_sum), zero)
    idx_new = mx.where(keep, idx_s, idx_s[..., :1])
    return idx_new, w_new


class SparseMoE(nn.Module):
    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.inter = config.intermediate_size
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        self.gate_weight = mx.zeros((config.n_routed_experts, config.hidden_size))
        self.e_score_correction_bias = mx.zeros((config.n_routed_experts,))
        self.switch_mlp = SwitchGLU(
            config.hidden_size,
            config.intermediate_size,
            config.n_routed_experts,
            activation=SoftcappedSwiGLU(config),
            bias=False,
        )
        self.fused = False

    def fuse(self) -> None:
        if self.fused:
            return
        sw = self.switch_mlp
        gp, up = sw.gate_proj, sw.up_proj
        num_experts = sw.down_proj.num_experts if hasattr(sw.down_proj, "num_experts") else gp.weight.shape[0]
        if isinstance(gp, QuantizedSwitchLinear):
            merged = QuantizedSwitchLinear(
                self.hidden_size,
                2 * self.inter,
                num_experts,
                bias=False,
                group_size=gp.group_size,
                bits=gp.bits,
                mode=gp.mode,
            )
            merged.weight = mx.concatenate([gp.weight, up.weight], axis=-2)
            merged.scales = mx.concatenate([gp.scales, up.scales], axis=-2)
            if gp.get("biases") is not None:
                merged.biases = mx.concatenate([gp.biases, up.biases], axis=-2)
        else:
            merged = SwitchLinear(
                self.hidden_size, 2 * self.inter, num_experts, bias=False
            )
            merged.weight = mx.concatenate([gp.weight, up.weight], axis=-2)

        delattr(sw, "gate_proj")
        delattr(sw, "up_proj")
        sw.gate_up = merged
        self._gate_t32 = mx.contiguous(self.gate_weight.astype(mx.float32).T)
        mx.eval(merged.parameters(), self._gate_t32)
        self.fused = True

    def _run_fused(
        self,
        x: mx.array,
        sconv: Optional[tuple[mx.array, mx.array, mx.array]] = None,
        block_sconv: Optional[tuple[mx.array, mx.array, mx.array, bool]] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        min_k: int = 2,
    ) -> tuple[mx.array, Optional[mx.array], Optional[mx.array]]:
        eff_k = self.top_k if top_k is None else top_k
        tokens = x.shape[0] * x.shape[1]
        if kernels_available():
            indices, weights = route_decode(
                x,
                self.gate_weight,
                self.e_score_correction_bias,
                eff_k,
                self.route_scale,
                gate_weight_t32=self._gate_t32,
            )
        else:
            indices, weights = _route(
                x,
                self.gate_weight,
                self.e_score_correction_bias,
                eff_k,
                self.route_scale,
            )
        if top_p is not None:
            indices, weights = _apply_top_p_elision(indices, weights, top_p, min_k)

        sw = self.switch_mlp
        xe = mx.expand_dims(x, (-2, -3))
        num_experts = sw.down_proj.weight.shape[0]
        pairs = tokens * eff_k
        grouped = tokens > 1

        if tokens == 1:
            idx = indices.astype(mx.uint32)
            use_b2_vpt8 = (
                kernels_available()
                and getattr(sw.gate_up, "bits", None) == 2
                and getattr(sw.down_proj, "bits", None) == 2
                and verify_gather_supported(sw.gate_up, x.dtype)
                and verify_gather_supported(sw.down_proj, x.dtype)
            )
            if use_b2_vpt8:
                flat_pairs = idx.reshape(-1)
                order = identity_inverse(eff_k)
                gate_up = gather_qmv(sw.gate_up, x.reshape(1, -1), flat_pairs, eff_k, order)
                act = softcapped_swiglu_fused(gate_up, self.inter, self.gate_cap, self.up_cap)
                out = gather_qmv(sw.down_proj, act, flat_pairs, 1, order)
            else:
                gate_up = sw.gate_up(xe, idx, sorted_indices=False)
                if kernels_available():
                    act = softcapped_swiglu_fused(
                        gate_up, self.inter, self.gate_cap, self.up_cap
                    )
                else:
                    act = sw.activation(gate_up[..., self.inter :], gate_up[..., : self.inter])
                out = sw.down_proj(act, idx, sorted_indices=False)
            inverse = None
        elif (
            pairs < _moe_nax_min_pairs(sw, num_experts)
            and pairs <= 1024
            and kernels_available()
            and verify_gather_supported(sw.gate_up, x.dtype)
            and verify_gather_supported(sw.down_proj, x.dtype)
        ):
            flat_pairs = indices.reshape(-1).astype(mx.uint32)
            if (
                pairs >= _MOE_GROUPED_B2_MIN_PAIRS
                and grouped_b2_supported(sw.gate_up, x.dtype)
                and grouped_b2_supported(sw.down_proj, x.dtype)
            ):
                order, chunk_starts, chunk_lens = pair_order_and_chunks(flat_pairs, max_group=4)
                gate_up = gather_qmm_grouped_b2(
                    sw.gate_up, x.reshape(tokens, -1), flat_pairs, eff_k, order, chunk_starts, chunk_lens
                )
                act = softcapped_swiglu_fused(gate_up, self.inter, self.gate_cap, self.up_cap)
                out = gather_qmm_grouped_b2(
                    sw.down_proj, act, flat_pairs, 1, order, chunk_starts, chunk_lens
                )
            elif (
                pairs >= _MOE_GROUPED_B3_MIN_PAIRS
                and grouped_b3_supported(sw.gate_up, x.dtype)
                and grouped_b3_supported(sw.down_proj, x.dtype)
            ):
                order, chunk_starts, chunk_lens = pair_order_and_chunks(flat_pairs, max_group=4)
                gate_up = gather_qmm_grouped_b3(
                    sw.gate_up, x.reshape(tokens, -1), flat_pairs, eff_k, order, chunk_starts, chunk_lens
                )
                act = softcapped_swiglu_fused(gate_up, self.inter, self.gate_cap, self.up_cap)
                out = gather_qmm_grouped_b3(
                    sw.down_proj, act, flat_pairs, 1, order, chunk_starts, chunk_lens
                )
            else:
                order = pair_order(flat_pairs)
                gate_up = gather_qmv(sw.gate_up, x.reshape(tokens, -1), flat_pairs, eff_k, order)
                act = softcapped_swiglu_fused(gate_up, self.inter, self.gate_cap, self.up_cap)
                out = gather_qmv(sw.down_proj, act, flat_pairs, 1, order)
            inverse = identity_inverse(pairs)
        else:
            x_tok, row_map, idx, inverse = sort_routes(xe, indices)
            act = None
            gate_up = None
            nax_ok = (
                kernels_available()
                and isinstance(sw.gate_up, QuantizedSwitchLinear)
                and isinstance(sw.down_proj, QuantizedSwitchLinear)
                and getattr(sw.gate_up, "mode", "affine") == "affine"
                and getattr(sw.down_proj, "mode", "affine") == "affine"
            )
            if nax_ok:
                act = sorted_gather_qmm_softcapped_swiglu_nax(
                    x_tok,
                    sw.gate_up.weight,
                    sw.gate_up.scales,
                    sw.gate_up.biases,
                    idx,
                    group_size=sw.gate_up.group_size,
                    bits=sw.gate_up.bits,
                    gate_cap=self.gate_cap,
                    up_cap=self.up_cap,
                    row_map=row_map,
                )
                if act is None:
                    gate_up = sorted_gather_qmm_nax(
                        x_tok,
                        sw.gate_up.weight,
                        sw.gate_up.scales,
                        sw.gate_up.biases,
                        idx,
                        group_size=sw.gate_up.group_size,
                        bits=sw.gate_up.bits,
                        row_map=row_map,
                    )
            if act is None:
                if gate_up is None:
                    gate_up = sw.gate_up(x_tok[row_map], idx, sorted_indices=True)
                if kernels_available():
                    act = softcapped_swiglu_fused(
                        gate_up, self.inter, self.gate_cap, self.up_cap
                    )
                else:
                    act = sw.activation(
                        gate_up[..., self.inter :], gate_up[..., : self.inter]
                    )
            out = None
            if nax_ok:
                out = sorted_gather_qmm_nax(
                    act,
                    sw.down_proj.weight,
                    sw.down_proj.scales,
                    sw.down_proj.biases,
                    idx,
                    group_size=sw.down_proj.group_size,
                    bits=sw.down_proj.bits,
                )
            if out is None:
                out = sw.down_proj(act, idx, sorted_indices=True)
        if kernels_available():
            if tokens == 1 and sconv is not None:
                state, cw, residual = sconv
                comb, nstate = combine_routes_sconv_1tok(
                    out.reshape(eff_k, x.shape[-1]), weights, state, cw, residual
                )
                return comb, nstate, None
            if inverse is None:
                inverse = mx.arange(out.size // x.shape[-1], dtype=mx.uint32)
            if block_sconv is not None and 1 < tokens <= 16:
                state, cw, residual, return_comb = block_sconv
                return combine_routes_sconv_block(
                    out.reshape(-1, x.shape[-1]),
                    inverse,
                    weights.reshape(tokens, -1),
                    state,
                    cw,
                    residual,
                    return_comb=return_comb,
                )
            comb = combine_routes(
                out.reshape(-1, x.shape[-1]), inverse, weights.reshape(tokens, -1)
            )
            return comb.reshape(*x.shape), None, None
        if grouped:
            out = _scatter_unsort(out, inverse, indices.shape)
        return _combine_routes(out.squeeze(-2), weights), None, None

    def __call__(
        self,
        x: mx.array,
        use_fused: bool = False,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        min_k: int = 2,
    ) -> mx.array:
        eff_k = self.top_k if top_k is None else top_k
        if eff_k <= 0:
            return mx.zeros_like(x)
        if use_fused and self.fused:
            return self._run_fused(x, top_k=eff_k, top_p=top_p, min_k=min_k)[0]

        indices, weights = _route(
            x,
            self.gate_weight,
            self.e_score_correction_bias,
            eff_k,
            self.route_scale,
        )
        if top_p is not None:
            indices, weights = _apply_top_p_elision(indices, weights, top_p, min_k)
        out = self.switch_mlp(x, indices)
        return _combine_routes(out, weights)


class AttentionResidual(nn.Module):
    def __init__(self, config: TextConfig, num_queries: int = 1) -> None:
        super().__init__()
        self.query = mx.zeros(
            (config.hidden_size,)
            if num_queries == 1
            else (num_queries, config.hidden_size)
        )
        self.normalize_values = config.attn_res_normalize_values

    def __call__(self, blocks: list[mx.array], partial: mx.array) -> mx.array:
        return _attention_residual(
            mx.stack([*blocks, partial], axis=-2), self.query, self.normalize_values
        )


class MessageController(nn.Module):
    """Blend previous-pass message into sublayer input."""

    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        rank, width = config.gate_rank, config.hidden_size
        self.down_weight = mx.zeros((rank, 2 * width))
        self.forget_weight = mx.zeros((width, rank))
        self.gain_weight = mx.zeros((width, rank))
        self.eps = config.rms_norm_eps

    def __call__(self, x: mx.array, message: mx.array) -> mx.array:
        pair = mx.concatenate(
            [mx.fast.rms_norm(v, None, self.eps) for v in (x, message)], axis=-1
        )
        hidden = (pair.astype(self.down_weight.dtype) @ self.down_weight.T).astype(
            mx.float32
        )
        forget = mx.tanh(hidden @ self.forget_weight.T)
        gain = mx.tanh(hidden @ self.gain_weight.T)
        return (1.0 - forget) * x + gain * message


def _stack_gates(gate_modules: list[MessageController]) -> tuple[mx.array, mx.array]:
    down = mx.stack([g.down_weight for g in gate_modules]).astype(mx.bfloat16)
    fg = mx.stack(
        [mx.concatenate([g.forget_weight, g.gain_weight], axis=0) for g in gate_modules]
    ).astype(mx.float32)
    return down, fg


class DecoderLayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_block_boundary = layer_idx % config.n_layers_per_attn_res_block == 0
        self.is_sliding = config.layer_is_sliding(layer_idx)
        self.attention_input = (
            AttentionResidual(config, 1 if self.is_sliding else 3)
            if layer_idx > 0
            else None
        )
        self.mlp_input = AttentionResidual(config)
        self.self_attn = Attention(config, layer_idx)
        self.mlp = SparseMoE(config)

        if self.is_sliding:
            self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.q_input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.k_input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.v_input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.attn_sconv = ShortConvolution(
            config.hidden_size, config.sconv_kernel_size, 2
        )
        self.mlp_sconv = ShortConvolution(
            config.hidden_size, config.sconv_kernel_size, 3
        )
        if config.loop_start <= layer_idx < config.loop_end:
            self.controllers = {
                name: MessageController(config) for name in ("attn", "k", "v", "mlp")
            }
        self.fused = False

    def fuse(self) -> None:
        if self.fused:
            return
        self.self_attn.fuse()
        self.mlp.fuse()
        if self.is_sliding:
            self._qkv_norm = None
        else:
            self._qkv_norm = mx.stack(
                [
                    self.q_input_layernorm.weight,
                    self.k_input_layernorm.weight,
                    self.v_input_layernorm.weight,
                ]
            )
            mx.eval(self._qkv_norm)
        if hasattr(self, "controllers"):
            self._gates3 = _stack_gates(
                [self.controllers["attn"], self.controllers["k"], self.controllers["v"]]
            )
            self._gate_mlp = _stack_gates([self.controllers["mlp"]])
            mx.eval(self._gates3, self._gate_mlp)
        self.fused = True

    def _qkv_weight(self) -> mx.array:
        if self.is_sliding:
            return self.input_layernorm.weight
        return self._qkv_norm

    def _attention_inputs_fused(
        self,
        x: mx.array,
        blocks: list[mx.array],
        messages: Optional[mx.array],
        norm_cache: Optional[NormCache],
    ) -> tuple[mx.array, mx.array, mx.array]:
        b, length, h = x.shape
        dtype = x.dtype
        if self.attention_input is None:
            normed = self.input_layernorm(x).astype(dtype)
            return normed, normed, normed

        if messages is None:
            if norm_cache is not None:
                normed = depth_mix(
                    norm_cache,
                    blocks,
                    self.attention_input.query,
                    last=x,
                    norm_weight=self._qkv_weight(),
                    out_dtype=dtype,
                )["normed"]
            else:
                _, normed = attention_residual(
                    [*blocks, x],
                    self.attention_input.query,
                    norm_weight=self._qkv_weight(),
                    write_mixed=False,
                    out_dtype=dtype,
                )
            if self.is_sliding:
                out = normed[..., 0, :]
                return out, out, out
            return normed[..., 0, :], normed[..., 1, :], normed[..., 2, :]

        if norm_cache is not None:
            mixed = depth_mix(
                norm_cache,
                blocks,
                self.attention_input.query,
                last=x,
                write_mixed=True,
            )["mixed"]
        else:
            mixed, _ = attention_residual(
                [*blocks, x],
                self.attention_input.query,
                write_mixed=True,
            )
        n = b * length
        down, fg = self._gates3
        normed = message_gates(
            mixed.reshape(n, -1, h),
            messages.reshape(n, 4, h),
            0,
            3,
            down,
            fg,
            self._qkv_weight(),
        ).reshape(3, b, length, h)
        return normed[0], normed[1], normed[2]

    def __call__(
        self,
        x: mx.array,
        blocks: list[mx.array],
        cache: Optional[VisitCache] = None,
        messages: Optional[mx.array] = None,
        use_fused: bool = False,
        norm_cache: Optional[NormCache] = None,
        step_metas: Optional[dict[str, Any]] = None,
        moe_top_k: Optional[int] = None,
        moe_top_p: Optional[float] = None,
        moe_min_k: int = 2,
        tree_spec: Any = None,
    ) -> mx.array:
        if use_fused and self.fused and kernels_available():
            return self._call_fused(
                x,
                blocks,
                cache,
                messages,
                norm_cache,
                step_metas,
                moe_top_k=moe_top_k,
                moe_top_p=moe_top_p,
                moe_min_k=moe_min_k,
                tree_spec=tree_spec,
            )

        conv = cache.conv if cache is not None else None
        mixed = (
            self.attention_input(blocks, x)
            if self.attention_input is not None
            else x[..., None, :]
        )
        if self.is_sliding and messages is None:
            attn = self.self_attn(
                self.input_layernorm(mixed[..., 0, :]).astype(x.dtype),
                cache=cache,
            )
        else:
            parts = [mixed[..., min(i, mixed.shape[-2] - 1), :] for i in range(3)]
            if messages is not None:
                parts = [
                    self.controllers[name](part, messages[..., i, :])
                    for i, (name, part) in enumerate(zip(("attn", "k", "v"), parts))
                ]
            norms = (
                (self.input_layernorm,) * 3
                if self.is_sliding
                else (
                    self.q_input_layernorm,
                    self.k_input_layernorm,
                    self.v_input_layernorm,
                )
            )
            parts = [norm(part).astype(x.dtype) for norm, part in zip(norms, parts)]
            attn = self.self_attn(*parts, cache=cache)

        residual = self.attn_sconv(
            attn,
            conv,
            residual=None if self.is_block_boundary else x,
            output_dtype=mx.float32,
        )
        if self.is_block_boundary:
            blocks.append(x)

        if moe_top_k == 0:
            if conv is not None:
                conv.advance(x.shape[1])
            return residual.astype(x.dtype)

        hidden = self.mlp_input(blocks, residual)[..., 0, :]
        if messages is not None:
            hidden = self.controllers["mlp"](hidden, messages[..., 3, :])
        hidden = self.mlp(
            self.post_attention_layernorm(hidden).astype(x.dtype),
            top_k=moe_top_k,
            top_p=moe_top_p,
            min_k=moe_min_k,
        )
        out = self.mlp_sconv(hidden, conv, residual=residual, output_dtype=x.dtype)
        if conv is not None:
            conv.advance(x.shape[1])
        return out

    def _call_fused(
        self,
        x: mx.array,
        blocks: list[mx.array],
        cache: Optional[VisitCache],
        messages: Optional[mx.array],
        norm_cache: Optional[NormCache],
        step_metas: Optional[dict[str, Any]] = None,
        moe_top_k: Optional[int] = None,
        moe_top_p: Optional[float] = None,
        moe_min_k: int = 2,
        tree_spec: Any = None,
    ) -> mx.array:
        b, length, h = x.shape
        dtype = x.dtype
        conv = cache.conv if cache is not None else None
        t_parents = tree_spec.parents if tree_spec is not None else None

        q_in, k_in, v_in = self._attention_inputs_fused(x, blocks, messages, norm_cache)
        attn = self.self_attn(
            q_in, k_in, v_in, cache=cache, use_fused=True, step_metas=step_metas, tree_spec=tree_spec
        )

        sc = self.attn_sconv
        if (
            t_parents is None
            and moe_top_k != 0
            and norm_cache is not None
            and sc.kernel_size == 4
            and b * length == 1
            and attn.dtype == mx.bfloat16
        ):
            state = conv[sc.conv_idx] if conv is not None else None
            if state is None:
                state = mx.zeros((1, 3, h), dtype=mx.float32)
            base = None if self.is_block_boundary else x
            if self.is_block_boundary:
                blocks.append(x)
            conv_args = (attn, state, sc.conv.weight, base)
            if messages is None:
                dm = depth_mix(
                    norm_cache,
                    blocks,
                    self.mlp_input.query,
                    norm_weight=self.post_attention_layernorm.weight,
                    out_dtype=dtype,
                    conv=conv_args,
                )
                hidden = dm["normed"][..., 0, :]
            else:
                dm = depth_mix(
                    norm_cache,
                    blocks,
                    self.mlp_input.query,
                    write_mixed=True,
                    conv=conv_args,
                )
                down, fg = self._gate_mlp
                hidden = message_gates(
                    dm["mixed"].reshape(1, 1, h),
                    messages.reshape(1, 4, h),
                    3,
                    1,
                    down,
                    fg,
                    self.post_attention_layernorm.weight,
                )[0].reshape(1, 1, h)
            if conv is not None:
                if conv.recording:
                    conv.record_input(sc.conv_idx, state, attn)
                conv[sc.conv_idx] = dm["nstate"]
            residual = dm["res_out"]
        else:
            if self.is_block_boundary:
                residual = sc(attn, conv, output_dtype=mx.float32, use_fused=True, tree_parents=t_parents)
                blocks.append(x)
            else:
                residual = sc(attn, conv, residual=x, output_dtype=mx.float32, use_fused=True, tree_parents=t_parents)

            if moe_top_k == 0:
                if conv is not None:
                    conv.advance(length)
                return residual.astype(dtype)

            if messages is None:
                if norm_cache is not None:
                    hidden = depth_mix(
                        norm_cache,
                        blocks,
                        self.mlp_input.query,
                        last=residual,
                        norm_weight=self.post_attention_layernorm.weight,
                        out_dtype=dtype,
                    )["normed"][..., 0, :]
                else:
                    _, normed = attention_residual(
                        [*blocks, residual],
                        self.mlp_input.query,
                        norm_weight=self.post_attention_layernorm.weight,
                        write_mixed=False,
                        out_dtype=dtype,
                    )
                    hidden = normed[..., 0, :]
            else:
                if norm_cache is not None:
                    mixed = depth_mix(
                        norm_cache,
                        blocks,
                        self.mlp_input.query,
                        last=residual,
                        write_mixed=True,
                    )["mixed"]
                else:
                    mixed, _ = attention_residual(
                        [*blocks, residual],
                        self.mlp_input.query,
                        write_mixed=True,
                    )
                down, fg = self._gate_mlp
                hidden = message_gates(
                    mixed.reshape(b * length, 1, h),
                    messages.reshape(b * length, 4, h),
                    3,
                    1,
                    down,
                    fg,
                    self.post_attention_layernorm.weight,
                )[0].reshape(b, length, h)

        sc_mlp = self.mlp_sconv
        if (
            t_parents is None
            and b == 1
            and 1 <= length <= 16
            and sc_mlp.kernel_size == 4
            and dtype == mx.bfloat16
            and self.mlp.fused
            and kernels_available()
        ):
            state = conv[sc_mlp.conv_idx] if conv is not None else None
            if state is None:
                state = mx.zeros((1, 3, h), dtype=mx.float32)
            if length == 1:
                out, nstate, _ = self.mlp._run_fused(
                    hidden,
                    sconv=(state, sc_mlp.conv.weight, residual),
                    top_k=moe_top_k,
                    top_p=moe_top_p,
                    min_k=moe_min_k,
                )
                comb_rec = None
            else:
                recording = bool(conv is not None and conv.recording)
                out, nstate, comb_rec = self.mlp._run_fused(
                    hidden,
                    block_sconv=(state, sc_mlp.conv.weight, residual, recording),
                    top_k=moe_top_k,
                    top_p=moe_top_p,
                    min_k=moe_min_k,
                )
            if conv is not None:
                if conv.recording and comb_rec is not None:
                    conv.record_input(sc_mlp.conv_idx, state, comb_rec)
                conv[sc_mlp.conv_idx] = nstate
                conv.advance(length)
            return out

        mlp_out = self.mlp(
            hidden, use_fused=True, top_k=moe_top_k, top_p=moe_top_p, min_k=moe_min_k
        )
        out = self.mlp_sconv(
            mlp_out, conv, residual=residual, output_dtype=dtype, use_fused=True, tree_parents=t_parents
        )
        if conv is not None and t_parents is None:
            conv.advance(length)
        return out

    def _call_paged(
        self,
        x: mx.array,
        blocks: list[mx.array],
        ctx: PagedBatchContext,
        visit: int,
        messages: Optional[mx.array],
        norm_cache: Optional[NormCache],
        moe_top_k: Optional[int] = None,
        moe_top_p: Optional[float] = None,
        moe_min_k: int = 2,
    ) -> mx.array:
        if not self.fused:
            self.fuse()
        b, length, h = x.shape
        dtype = x.dtype
        pool = ctx.pool

        q_in, k_in, v_in = self._attention_inputs_fused(x, blocks, messages, norm_cache)
        attn = self.self_attn._call_paged(q_in, k_in, v_in, ctx, visit)

        attn_conv_pool = pool.conv_pools[visit][2]
        mlp_conv_pool = pool.conv_pools[visit][3]
        base_res = None if self.is_block_boundary else x

        if ctx.mode == "decode":
            assert ctx.slot_ids is not None
            residual = batched_short_conv_pool_1tok(
                attn,
                attn_conv_pool,
                self.attn_sconv.conv.weight,
                ctx.slot_ids,
                residual=base_res,
                out_dtype=mx.float32,
            )
            if self.is_block_boundary:
                blocks.append(x)
        else:
            slot_id = ctx.prefill_slot_id
            if ctx.verify_record:
                ctx.verify_conv_inputs[(visit, 2)] = attn
            a_st = attn_conv_pool[slot_id : slot_id + 1]
            residual, a_ns = short_conv(
                attn, a_st, self.attn_sconv.conv.weight, residual=base_res, out_dtype=mx.float32
            )
            ctx.pending_deps.append(conv_state_pool_write_slot_inplace(attn_conv_pool, slot_id, a_ns))
            if self.is_block_boundary:
                blocks.append(x)

        if moe_top_k == 0:
            return residual.astype(dtype)

        if messages is None:
            if norm_cache is not None:
                hidden = depth_mix(
                    norm_cache,
                    blocks,
                    self.mlp_input.query,
                    last=residual,
                    norm_weight=self.post_attention_layernorm.weight,
                    out_dtype=dtype,
                )["normed"][..., 0, :]
            else:
                _, normed = attention_residual(
                    [*blocks, residual],
                    self.mlp_input.query,
                    norm_weight=self.post_attention_layernorm.weight,
                    write_mixed=False,
                    out_dtype=dtype,
                )
                hidden = normed[..., 0, :]
        else:
            if norm_cache is not None:
                mixed = depth_mix(
                    norm_cache,
                    blocks,
                    self.mlp_input.query,
                    last=residual,
                    write_mixed=True,
                )["mixed"]
            else:
                mixed, _ = attention_residual(
                    [*blocks, residual],
                    self.mlp_input.query,
                    write_mixed=True,
                )
            down, fg = self._gate_mlp
            hidden = message_gates(
                mixed.reshape(b * length, 1, h),
                messages.reshape(b * length, 4, h),
                3,
                1,
                down,
                fg,
                self.post_attention_layernorm.weight,
            )[0].reshape(b, length, h)

        mlp_out = self.mlp(
            hidden, use_fused=True, top_k=moe_top_k, top_p=moe_top_p, min_k=moe_min_k
        )
        if ctx.mode == "decode":
            assert ctx.slot_ids is not None
            return batched_short_conv_pool_1tok(
                mlp_out,
                mlp_conv_pool,
                self.mlp_sconv.conv.weight,
                ctx.slot_ids,
                residual=residual,
                out_dtype=dtype,
            )
        slot_id = ctx.prefill_slot_id
        if ctx.verify_record:
            ctx.verify_conv_inputs[(visit, 3)] = mlp_out
        m_st = mlp_conv_pool[slot_id : slot_id + 1]
        out, m_ns = short_conv(
            mlp_out, m_st, self.mlp_sconv.conv.weight, residual=residual, out_dtype=dtype
        )
        ctx.pending_deps.append(conv_state_pool_write_slot_inplace(mlp_conv_pool, slot_id, m_ns))
        return out


class TextModel(nn.Module):
    def __init__(self, config: TextConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [
            DecoderLayer(config, i) for i in range(config.num_hidden_layers)
        ]
        self.layer_indices = config.layer_indices
        self.loop = config.loop_config
        if self.loop is not None:
            self.message_queries = mx.zeros(
                (self.loop.core_end - self.loop.core_start, 4, config.hidden_size)
            )
        self.final_input = AttentionResidual(config)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._fused = False
        self._visit_plan_cache: dict[
            tuple[Any, ...], list[tuple[Optional[int], Optional[int], Optional[float], int]]
        ] = {}

    def _get_visit_plan(
        self, runtime: Optional[RuntimeConfig]
    ) -> list[tuple[Optional[int], Optional[int], Optional[float], int]]:
        if runtime is None:
            key: tuple[Any, ...] = ("none",)
        else:
            key = (
                runtime.moe_top_k,
                runtime.moe_core_top_k,
                runtime.moe_pass3_top_k,
                runtime.moe_top_p,
                runtime.moe_min_k,
                runtime.varloop_mode,
                runtime.varloop_pass3_k,
            )
        cached = self._visit_plan_cache.get(key)
        if cached is not None:
            return cached

        core_start = self.loop.core_start if self.loop is not None else 0
        core_len = self.config.num_loop_layers if self.loop is not None else 0
        num_passes = self.loop.num_passes if self.loop is not None else 1
        coda_visit = core_start + core_len * num_passes
        plan: list[tuple[Optional[int], Optional[int], Optional[float], int]] = []
        default_k = (
            runtime.moe_top_k
            if (runtime is not None and runtime.moe_top_k != self.config.num_experts_per_tok)
            else None
        )
        for visit in range(len(self.layer_indices)):
            if runtime is None:
                plan.append((None, None, None, 2))
                continue
            if self.loop is not None and core_start <= visit < coda_visit:
                pass_idx = 1 + (visit - core_start) // core_len
                if pass_idx == 3:
                    k_def = runtime.moe_pass3_top_k if runtime.moe_pass3_top_k is not None else default_k
                    k_p3 = runtime.varloop_pass3_k
                elif pass_idx in (1, 2) and runtime.moe_core_top_k is not None:
                    k_def = runtime.moe_core_top_k
                    k_p3 = k_def
                else:
                    k_def = default_k
                    k_p3 = default_k
                top_p_v = runtime.moe_top_p if k_def != 0 else None
                plan.append((k_def, k_p3, top_p_v, runtime.moe_min_k))
            else:
                plan.append((default_k, default_k, None, runtime.moe_min_k))
        self._visit_plan_cache[key] = plan
        return plan

    def fuse(self) -> None:
        if self._fused:
            return
        for layer in self.layers:
            layer.fuse()
        self._fused = True

    def embed(self, input_ids: mx.array) -> mx.array:
        return self.embed_norm(self.embed_tokens(input_ids))

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        cache: Optional[Inkling2Cache] = None,
        capture_layer_ids: Optional[tuple[int, ...]] = None,
        profile_stats: Optional[dict[str, float]] = None,
        use_fused: bool = False,
        runtime: Optional[RuntimeConfig] = None,
        inputs_embeds: Optional[mx.array] = None,
        tree_spec: Any = None,
    ) -> tuple[mx.array, Optional[list[mx.array]]]:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")

        requested = set(capture_layer_ids or ())
        captures: dict[int, mx.array] = {}

        if inputs_embeds is not None:
            x = inputs_embeds
            batch_size, seq_len = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
        else:
            assert input_ids is not None
            x = self.embed(input_ids)
            batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

        tokens = batch_size * seq_len
        fused_active = use_fused and self._fused and kernels_available()
        norm_cache = NormCache() if (fused_active and tokens <= 8) else None

        step_metas: Optional[dict[str, Any]] = None
        if fused_active and batch_size == 1 and seq_len == 1 and cache is not None:
            step_metas = {}
            kv_r = next((vc.kv for vc in cache if isinstance(vc.kv, SinkRingKVCache)), None)
            if kv_r is not None:
                n_r = min(kv_r.offset + 1, kv_r.max_size)
                full_r = int(kv_r.offset + 1 >= kv_r.max_size)
                oldest_r = ((kv_r._idx + 1) % kv_r.max_size) if full_r else 0
                step_metas["ring"] = (
                    (n_r, oldest_r, full_r),
                    mx.array([n_r, oldest_r, full_r], mx.int32),
                )
            kv_g = next((vc.kv for vc in cache if isinstance(vc.kv, SinkKVCache)), None)
            if kv_g is not None:
                g_off = kv_g.offset
                g_n = g_off + 1
                step_metas["prep"] = (g_off, mx.array([1, g_off], mx.int32))
                if g_n <= 512:
                    step_metas["full1"] = (g_n, mx.array([g_n], mx.int32))
                else:
                    gqa = self.config.num_attention_heads // self.config.num_key_value_heads
                    blocks_k = max(1, min(32, (g_n + 511) // 512))
                    step_metas["full2"] = (g_n, mx.array([g_n, blocks_k * gqa, 1], mx.int32))

        blocks: list[mx.array] = []
        bank: Optional[mx.array] = None
        all_messages: Optional[mx.array] = None
        prelude: Optional[mx.array] = None
        prelude_blocks: list[mx.array] = []

        if cache is not None and len(cache) != len(self.layer_indices):
            raise ValueError(
                f"Expected {len(self.layer_indices)} visit caches, got {len(cache)}"
            )

        core_start = self.loop.core_start if self.loop is not None else 0
        core_len = self.config.num_loop_layers if self.loop is not None else 0
        num_passes = self.loop.num_passes if self.loop is not None else 1
        coda_visit = core_start + core_len * num_passes
        visit_plan = self._get_visit_plan(runtime)
        pass1_out: Optional[mx.array] = None
        skip_pass3_visits = False
        pass3_converged = False

        for visit, index in enumerate(self.layer_indices):
            if skip_pass3_visits and core_start + 2 * core_len <= visit < coda_visit:
                if visit in requested and visit not in captures:
                    captures[visit] = x.astype(mx.bfloat16)
                continue

            if self.loop is not None and index == self.loop.core_start:
                if visit == index:
                    prelude, prelude_blocks = x, blocks.copy()
                else:
                    if visit == core_start + core_len:
                        pass1_out = x
                    elif (
                        visit == core_start + 2 * core_len
                        and runtime is not None
                        and runtime.varloop_mode in ("moe_skip", "pass_exit")
                    ):
                        if (
                            runtime.varloop_mode == "pass_exit"
                            and runtime.varloop_max_passes <= 2
                        ) or runtime.varloop_cos_thresh <= 0.0:
                            converged = True
                        elif tokens <= 16 and pass1_out is not None:
                            p1 = pass1_out.astype(mx.float32)
                            p2 = x.astype(mx.float32)
                            cos = mx.sum(p1 * p2, axis=-1) / mx.maximum(
                                mx.sqrt(
                                    mx.sum(p1 * p1, axis=-1) * mx.sum(p2 * p2, axis=-1)
                                ),
                                1e-8,
                            )
                            converged = bool(
                                mx.all(cos >= runtime.varloop_cos_thresh).item()
                            )
                        else:
                            converged = False

                        if converged:
                            if runtime.varloop_mode == "pass_exit":
                                skip_pass3_visits = True
                                if visit in requested and visit not in captures:
                                    captures[visit] = x.astype(mx.bfloat16)
                                continue
                            pass3_converged = True

                    prev_states = [*blocks[len(prelude_blocks) + 1 :], x]
                    if fused_active and tokens <= 64:
                        queries = self.message_queries.reshape(-1, self.config.hidden_size)
                        all_messages, _ = attention_residual(
                            prev_states, queries, write_mixed=True
                        )
                        bank = None
                    else:
                        states = mx.stack(prev_states, axis=-2)
                        bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                        all_messages = None
                    x, blocks = prelude, prelude_blocks.copy()

            messages = None
            if self.loop is not None and index < self.loop.core_end:
                if all_messages is not None:
                    j = index - self.loop.core_start
                    messages = all_messages[..., 4 * j : 4 * j + 4, :]
                elif bank is not None:
                    query = self.message_queries[index - self.loop.core_start]
                    scores = (query @ bank.swapaxes(-1, -2)) * (x.shape[-1] ** -0.5)
                    messages = mx.softmax(scores, axis=-1) @ bank

            if visit in requested:
                captures[visit] = x.astype(mx.bfloat16)

            k_def, k_p3, layer_top_p, layer_min_k = visit_plan[visit]
            layer_top_k = k_p3 if pass3_converged else k_def
            if pass3_converged and layer_top_k == 0:
                layer_top_p = None

            t0 = time.perf_counter() if profile_stats is not None else 0.0
            x = self.layers[index](
                x,
                blocks,
                cache[visit] if cache is not None else None,
                messages,
                use_fused=fused_active,
                norm_cache=norm_cache,
                step_metas=step_metas,
                moe_top_k=layer_top_k,
                moe_top_p=layer_top_p,
                moe_min_k=layer_min_k,
                tree_spec=tree_spec,
            )
            if (seq_len > 32 and (visit + 1) % 2 == 0) or (
                seq_len >= 16 and not self.layers[index].self_attn.is_sliding
            ):
                mx.eval(x)
            if profile_stats is not None:
                mx.eval(x)
                key = f"visit_{visit:02d}_layer_{index:02d}"
                profile_stats[key] = profile_stats.get(key, 0.0) + (
                    time.perf_counter() - t0
                )

        if fused_active:
            if norm_cache is not None:
                normalized = depth_mix(
                    norm_cache,
                    blocks,
                    self.final_input.query,
                    last=x,
                    norm_weight=self.norm.weight,
                    out_dtype=x.dtype,
                )["normed"][..., 0, :]
            else:
                _, normed = attention_residual(
                    [*blocks, x],
                    self.final_input.query,
                    norm_weight=self.norm.weight,
                    write_mixed=False,
                    out_dtype=x.dtype,
                )
                normalized = normed[..., 0, :]
        else:
            h = self.final_input(blocks, x)[..., 0, :]
            normalized = self.norm(h).astype(x.dtype)

        if len(self.layer_indices) in requested:
            captures[len(self.layer_indices)] = normalized.astype(mx.bfloat16)

        if capture_layer_ids is not None:
            return normalized, [captures[i] for i in capture_layer_ids]
        return normalized, None

    def forward_paged(
        self,
        ctx: PagedBatchContext,
        input_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        capture_layer_ids: Optional[tuple[int, ...]] = None,
        runtime: Optional[RuntimeConfig] = None,
    ) -> tuple[mx.array, Optional[list[mx.array]]]:
        """Zero-copy batched decode / paged chunked prefill sharing 100% of weights."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if not self._fused:
            self.fuse()

        requested = set(capture_layer_ids or ())
        captures: dict[int, mx.array] = {}

        if inputs_embeds is not None:
            x = inputs_embeds
            batch_size, seq_len = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
        else:
            assert input_ids is not None
            x = self.embed(input_ids)
            batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])

        tokens = batch_size * seq_len
        norm_cache = NormCache() if tokens <= 8 else None

        blocks: list[mx.array] = []
        bank: Optional[mx.array] = None
        all_messages: Optional[mx.array] = None
        prelude: Optional[mx.array] = None
        prelude_blocks: list[mx.array] = []
        visit_plan = self._get_visit_plan(runtime)

        for visit, index in enumerate(self.layer_indices):
            if self.loop is not None and index == self.loop.core_start:
                if visit == index:
                    prelude, prelude_blocks = x, blocks.copy()
                else:
                    prev_states = [*blocks[len(prelude_blocks) + 1 :], x]
                    if tokens <= 64:
                        queries = self.message_queries.reshape(-1, self.config.hidden_size)
                        all_messages, _ = attention_residual(
                            prev_states, queries, write_mixed=True
                        )
                        bank = None
                    else:
                        states = mx.stack(prev_states, axis=-2)
                        bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                        all_messages = None
                    x, blocks = prelude, prelude_blocks.copy()

            messages = None
            if self.loop is not None and index < self.loop.core_end:
                if all_messages is not None:
                    j = index - self.loop.core_start
                    messages = all_messages[..., 4 * j : 4 * j + 4, :]
                elif bank is not None:
                    query = self.message_queries[index - self.loop.core_start]
                    scores = (query @ bank.swapaxes(-1, -2)) * (x.shape[-1] ** -0.5)
                    messages = mx.softmax(scores, axis=-1) @ bank

            if visit in requested:
                captures[visit] = x.astype(mx.bfloat16)

            k_def, _, layer_top_p, layer_min_k = visit_plan[visit]
            x = self.layers[index]._call_paged(
                x,
                blocks,
                ctx,
                visit,
                messages,
                norm_cache,
                moe_top_k=k_def,
                moe_top_p=layer_top_p,
                moe_min_k=layer_min_k,
            )
            if (seq_len > 32 and (visit + 1) % 2 == 0) or (
                seq_len >= 16 and not self.layers[index].self_attn.is_sliding
            ):
                if ctx.pending_deps:
                    mx.eval(x, *ctx.pending_deps)
                    ctx.pending_deps.clear()
                else:
                    mx.eval(x)

        if norm_cache is not None:
            normalized = depth_mix(
                norm_cache,
                blocks,
                self.final_input.query,
                last=x,
                norm_weight=self.norm.weight,
                out_dtype=x.dtype,
            )["normed"][..., 0, :]
        else:
            _, normed = attention_residual(
                [*blocks, x],
                self.final_input.query,
                norm_weight=self.norm.weight,
                write_mixed=False,
                out_dtype=x.dtype,
            )
            normalized = normed[..., 0, :]

        if len(self.layer_indices) in requested:
            captures[len(self.layer_indices)] = normalized.astype(mx.bfloat16)

        if capture_layer_ids is not None:
            return normalized, [captures[i] for i in capture_layer_ids]
        return normalized, None


@mx.compile
def _softcap_logits(logits: mx.array, cap: float) -> mx.array:
    logits = logits.astype(mx.float32)
    return mx.tanh(logits / cap) * cap


# Tunable MoE dispatch thresholds (calibrated on Apple M5 Metal 4 / mix18)
_MOE_GROUPED_B2_MIN_PAIRS: int = 8
_MOE_GROUPED_B3_MIN_PAIRS: int = 12
_MOE_NAX_MIN_PAIRS_B2: int = 64
_MOE_NAX_MIN_PAIRS_B3: int = 64
_CACHED_GLOBAL_NAX_PREV_LIMIT: Optional[int] = None


def _global_nax_prev_limit() -> int:
    """Allow Metal 4 NAX Global Prefill up to 256K on >=20 GB Apple Silicon (~10x faster 64K-256K prefill;
    1.48 GiB temporary dequant buffer freed after every Global visit), falling back to 64K on 16 GB Macs."""
    global _CACHED_GLOBAL_NAX_PREV_LIMIT
    if _CACHED_GLOBAL_NAX_PREV_LIMIT is None:
        try:
            mem_bytes = int(mx.device_info().get("memory_size", 0))
        except Exception:
            mem_bytes = 0
        _CACHED_GLOBAL_NAX_PREV_LIMIT = 262144 if mem_bytes >= 20 * (1024**3) else 65536
    return _CACHED_GLOBAL_NAX_PREV_LIMIT


def _moe_nax_min_pairs(sw: Any, num_experts: int) -> int:
    if not nax_available():
        return 4 * num_experts
    if getattr(sw.gate_up, "bits", None) == 2 and getattr(sw.down_proj, "bits", None) == 2:
        return _MOE_NAX_MIN_PAIRS_B2
    return _MOE_NAX_MIN_PAIRS_B3


class Inkling2LoopForCausalLM(nn.Module):
    """Text-only Inkling-2-Mini CausalLM with cache factory and capture hooks."""

    def __init__(
        self, config: TextConfig, runtime: Optional[RuntimeConfig] = None
    ) -> None:
        super().__init__()
        self.config = config
        self.runtime = runtime or RuntimeConfig()
        self.model = TextModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def fuse(self) -> None:
        self.model.fuse()

    def _logits_from_norm(self, h: mx.array) -> mx.array:
        if isinstance(self.lm_head, nn.QuantizedLinear):
            h_in = h.astype(self.model.embed_norm.weight.dtype)
        else:
            h_in = h.astype(self.model.embed_norm.weight.dtype).astype(mx.float32)
        logits = self.lm_head(h_in)
        if self.config.unpadded_vocab_size is not None:
            logits = logits[..., : self.config.unpadded_vocab_size]
        cap = self.config.final_logit_softcapping
        if cap:
            return _softcap_logits(logits, float(cap))
        return logits.astype(mx.float32)

    def __call__(
        self,
        input_ids: Optional[mx.array] = None,
        cache: Optional[Inkling2Cache] = None,
        last_only: bool = True,
        capture_layer_ids: Optional[tuple[int, ...]] = None,
        profile_stats: Optional[dict[str, float]] = None,
        inputs_embeds: Optional[mx.array] = None,
        runtime_override: Optional[RuntimeConfig] = None,
        tree_spec: Any = None,
    ) -> mx.array | tuple[mx.array, list[mx.array]]:
        eff_rt = runtime_override if runtime_override is not None else self.runtime
        normed, captured = self.model(
            input_ids,
            cache=cache,
            capture_layer_ids=capture_layer_ids,
            profile_stats=profile_stats,
            use_fused=eff_rt.use_fused_kernels,
            runtime=eff_rt,
            inputs_embeds=inputs_embeds,
            tree_spec=tree_spec,
        )
        if last_only:
            normed = normed[:, -1:]
        logits = self._logits_from_norm(normed)
        if captured is not None:
            return logits, captured
        return logits

    def forward_paged(
        self,
        ctx: PagedBatchContext,
        input_ids: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        last_only: bool = True,
        capture_layer_ids: Optional[tuple[int, ...]] = None,
        runtime_override: Optional[RuntimeConfig] = None,
    ) -> mx.array | tuple[mx.array, list[mx.array]]:
        """Continuous-batching paged forward (decode B>=1, L=1 or chunked prefill B=1, L>=1)."""
        eff_rt = runtime_override if runtime_override is not None else self.runtime
        normed, captured = self.model.forward_paged(
            ctx,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            capture_layer_ids=capture_layer_ids,
            runtime=eff_rt,
        )
        if last_only:
            normed = normed[:, -1:]
        logits = self._logits_from_norm(normed)
        if ctx.pending_deps:
            mx.eval(logits, *ctx.pending_deps)
            ctx.pending_deps.clear()
        if captured is not None:
            return logits, captured
        return logits

    def make_cache(self) -> Inkling2Cache:
        cfg = self.config
        visits: list[VisitCache] = []
        use_k8v4 = self.runtime.global_kv_mode == "k8v4"
        sparse_budget = int(self.runtime.global_kv_sparse_budget)
        for idx in cfg.layer_indices:
            kv = (
                SinkRingKVCache(cfg.sliding_window_size)
                if cfg.layer_is_sliding(idx)
                else (
                    HadamardK8V4SinkKVCache(sparse_budget=sparse_budget)
                    if use_k8v4
                    else SinkKVCache()
                )
            )
            visits.append(VisitCache(kv=kv, conv=ConvStateCache(4)))
        return Inkling2Cache(visits)
