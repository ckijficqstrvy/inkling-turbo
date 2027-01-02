# SPDX-License-Identifier: Apache-2.0
"""Zero-copy batched & 64-token paged Metal 4 kernels for continuous batching.

All in-place pool-write kernels run strictly serialized on the single GPU scheduler
stream and return a 4-byte `dep_tok` array passed into downstream attention kernels so
MLX's DAG scheduler enforces write-before-read ordering without any host sync or buffer copy.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import mlx.core as mx

from .kv_hadamard import _FWHT128_INLINE, _fwht, _get_kernels as _get_hadamard_kernels, _get_sparse_kernels as _get_hadamard_sparse_kernels

_KERNELS: dict[Any, mx.fast.metal_kernel] = {}
_DUMMY_BUF: dict[mx.Dtype, mx.array] = {}


def _dummy(dtype: mx.Dtype) -> mx.array:
    arr = _DUMMY_BUF.get(dtype)
    if arr is None:
        arr = mx.zeros((1,), dtype=dtype)
        mx.eval(arr)
        _DUMMY_BUF[dtype] = arr
    return arr


# =============================================================================
# 1. Batched Attention Prep (L = 1, arbitrary B >= 1, per-sequence offsets[B])
# =============================================================================

_BATCHED_PREP_1TOK_SRC = r"""
    const int row = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int lane = thread_index_in_simdgroup;
    const int offset = offsets[b];
    float tau = 1.0f;
    if (LOGSCALE) {
        float pos = float(offset + 1);
        tau = 1.0f + ALPHA * metal::precise::log(metal::max(pos / NFLOOR, 1.0f));
    }
    if (row < H + 2 * KV) {
        const bool is_q = row < H;
        const bool is_k = !is_q && row < H + KV;
        float xv[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float a = is_q ? float(y[int64_t(b) * y_shape[2] + row * 128 + lane * 4 + i])
                    : is_k ? float(k[(int64_t(b) * KV + (row - H)) * 128 + lane * 4 + i])
                           : float(v[(int64_t(b) * KV + (row - H - KV)) * 128 + lane * 4 + i]);
            if (is_q) a *= float(q_scale[row * 128 + lane * 4 + i]);
            xv[i] = a;
            ss += a * a;
        }
        ss = simd_sum(ss);
        device T* dst;
        if (is_q) dst = q_out + (int64_t(b) * H + row) * 128;
        else if (is_k) dst = k_out + (int64_t(b) * KV + (row - H)) * 128;
        else dst = v_out + (int64_t(b) * KV + (row - H - KV)) * 128;
        if (!is_q && !is_k) {
            float r = metal::rsqrt(ss / 128.0f + EPS);
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = static_cast<T>(xv[i] * r);
        } else {
            float f = metal::min(QK_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
            for (int i = 0; i < 4; ++i) {
                float c = float(static_cast<T>(xv[i] * f));
                dst[lane * 4 + i] = static_cast<T>(is_q && LOGSCALE ? c * tau : c);
            }
        }
    } else {
        const int h = row - H - 2 * KV;
        float a = 0.0f;
        if (lane < D_REL) {
            a = float(y[int64_t(b) * y_shape[2] + R_OFF + h * D_REL + lane])
              * float(rel_scale[h * D_REL + lane]);
        }
        float ss = simd_sum(a * a);
        float f = metal::min(REL_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        if (lane < D_REL) {
            float c = float(static_cast<T>(a * f));
            r_out[(int64_t(b) * H + h) * D_REL + lane] = static_cast<T>(LOGSCALE ? c * tau : c);
        }
    }
"""


def batched_attn_prep_1tok(
    y: mx.array,
    k: mx.array,
    v: mx.array,
    q_scale: mx.array,
    rel_scale: mx.array,
    r_off: int,
    n_heads: int,
    n_kv: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    offsets: mx.array,
    log_scaling: Optional[tuple[float, int]] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused L2-clip, Value RMSNorm, per-sequence log scaling, and transpose for [B, 1, *]."""
    b = y.shape[0]
    key = ("b_prep_1tok", n_heads, n_kv, d_rel, float(qk_clip), float(rel_clip), float(eps), log_scaling, r_off)
    if key not in _KERNELS:
        alpha, nfloor = log_scaling or (0.0, 1.0)
        src = (
            _BATCHED_PREP_1TOK_SRC.replace("QK_CLIP", f"{qk_clip:.9e}f")
            .replace("REL_CLIP", f"{rel_clip:.9e}f")
            .replace("EPS", f"{eps:.9e}f")
            .replace("ALPHA", f"{alpha:.9e}f")
            .replace("NFLOOR", f"{float(nfloor):.9e}f")
            .replace("R_OFF", str(r_off))
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_batched_attn_prep_1tok",
            input_names=["y", "k", "v", "q_scale", "rel_scale", "offsets"],
            output_names=["q_out", "k_out", "v_out", "r_out"],
            source=src,
        )
    rows = n_heads + 2 * n_kv + n_heads
    q_out, k_out, v_out, r_out = _KERNELS[key](
        inputs=[y, k, v, q_scale, rel_scale, offsets],
        template=[
            ("T", y.dtype),
            ("H", n_heads),
            ("KV", n_kv),
            ("D_REL", d_rel),
            ("LOGSCALE", log_scaling is not None),
        ],
        grid=(32, rows, b),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (b, n_heads, 1, 128),
            (b, n_kv, 1, 128),
            (b, n_kv, 1, 128),
            (b, 1, n_heads, d_rel),
        ],
        output_dtypes=[y.dtype] * 4,
    )
    return q_out, k_out, v_out, r_out


# =============================================================================
# 2. Batched In-Place ShortConv & DynamicConv Pool Ops (L = 1, arbitrary B >= 1)
# =============================================================================

_BATCHED_SWA_CONV_PREP_POOL_SRC = r"""
    const int row = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int lane = thread_index_in_simdgroup;
    const int slot = slot_ids[b];
    const int YW = y_shape[2];
    const int64_t y_base = int64_t(b) * YW;

    if (row < H) {
        float xv[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float a = float(y[y_base + int64_t(row) * 128 + lane * 4 + i]) * float(q_scale[row * 128 + lane * 4 + i]);
            xv[i] = a; ss += a * a;
        }
        ss = simd_sum(ss);
        float f = metal::min(QK_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        device T* dst = q_out + (int64_t(b) * H + row) * 128;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = static_cast<T>(xv[i] * f);
        if (row == 0 && b == 0 && lane == 0) dep_tok[0] = 1;
    } else if (row < H + KV) {
        const int kh = row - H;
        const int C = KV * 128;
        device float* ks = const_cast<device float*>(k_state_pool) + int64_t(slot) * 3 * C;
        float cv[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            float x0 = USE_Y_KV ? float(y[y_base + K_OFF + c]) : float(k_raw[int64_t(b) * C + c]);
            float xm3 = ks[c];
            float xm2 = ks[C + c];
            float xm1 = ks[2 * C + c];
            int64_t wb = int64_t(c) * 4;
            float acc = float(k_cw[wb]) * xm3 + float(k_cw[wb + 1]) * xm2 + float(k_cw[wb + 2]) * xm1 + float(k_cw[wb + 3]) * x0;
            float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
            cv[i] = r;
            ss += r * r;
            ks[c] = xm2;
            ks[C + c] = xm1;
            ks[2 * C + c] = x0;
        }
        ss = simd_sum(ss);
        float f = metal::min(QK_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        device T* dst = k_out + (int64_t(b) * KV + kh) * 128;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = static_cast<T>(cv[i] * f);
    } else if (row < H + 2 * KV) {
        const int kh = row - H - KV;
        const int C = KV * 128;
        device float* vs = const_cast<device float*>(v_state_pool) + int64_t(slot) * 3 * C;
        float cv[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            float x0 = USE_Y_KV ? float(y[y_base + V_OFF + c]) : float(v_raw[int64_t(b) * C + c]);
            float xm3 = vs[c];
            float xm2 = vs[C + c];
            float xm1 = vs[2 * C + c];
            int64_t wb = int64_t(c) * 4;
            float acc = float(v_cw[wb]) * xm3 + float(v_cw[wb + 1]) * xm2 + float(v_cw[wb + 2]) * xm1 + float(v_cw[wb + 3]) * x0;
            float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
            cv[i] = r;
            ss += r * r;
            vs[c] = xm2;
            vs[C + c] = xm1;
            vs[2 * C + c] = x0;
        }
        ss = simd_sum(ss);
        float inv_rms = metal::rsqrt(ss / 128.0f + EPS);
        device T* dst = v_out + (int64_t(b) * KV + kh) * 128;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = static_cast<T>(cv[i] * inv_rms);
    } else {
        const int h = row - H - 2 * KV;
        float a = 0.0f;
        if (lane < D_REL) {
            a = float(y[y_base + R_OFF + h * D_REL + lane]) * float(rel_scale[h * D_REL + lane]);
        }
        float ss = simd_sum(a * a);
        float f = metal::min(REL_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        if (lane < D_REL) {
            r_out[(int64_t(b) * H + h) * D_REL + lane] = static_cast<T>(a * f);
        }
    }
"""


def batched_swa_sconv_attn_prep_pool_1tok(
    y: mx.array,
    k_raw: Optional[mx.array],
    v_raw: Optional[mx.array],
    k_state_pool: mx.array,
    k_cw: mx.array,
    v_state_pool: mx.array,
    v_cw: mx.array,
    q_scale: mx.array,
    rel_scale: mx.array,
    slot_ids: mx.array,
    o_r: int,
    n_heads: int,
    n_kv: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    o_k: int = 0,
    o_v: int = 0,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused batched 1-token SWA k/v 4-tap conv (in-place pool update) + attn prep."""
    b = y.shape[0]
    use_y_kv = k_raw is None or v_raw is None
    key = (
        "b_swa_conv_prep_pool",
        n_heads,
        n_kv,
        d_rel,
        float(qk_clip),
        float(rel_clip),
        float(eps),
        o_r,
        o_k if use_y_kv else -1,
        o_v if use_y_kv else -1,
    )
    if key not in _KERNELS:
        src = (
            _BATCHED_SWA_CONV_PREP_POOL_SRC.replace("QK_CLIP", f"{qk_clip:.9e}f")
            .replace("REL_CLIP", f"{rel_clip:.9e}f")
            .replace("EPS", f"{eps:.9e}f")
            .replace("CONV_SCALE", f"{math.sqrt(5):.9e}f")
            .replace("R_OFF", str(o_r))
            .replace("K_OFF", str(o_k))
            .replace("V_OFF", str(o_v))
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_batched_swa_conv_prep_pool",
            input_names=[
                "y",
                "k_raw",
                "v_raw",
                "k_state_pool",
                "k_cw",
                "v_state_pool",
                "v_cw",
                "q_scale",
                "rel_scale",
                "slot_ids",
            ],
            output_names=["q_out", "k_out", "v_out", "r_out", "dep_tok"],
            source=src,
            ensure_row_contiguous=False,
        )
    rows = n_heads + 2 * n_kv + n_heads
    dummy = _dummy(y.dtype) if use_y_kv else None
    q_out, k_out, v_out, r_out, dep = _KERNELS[key](
        inputs=[
            mx.contiguous(y),
            dummy if k_raw is None else mx.contiguous(k_raw),
            dummy if v_raw is None else mx.contiguous(v_raw),
            k_state_pool,
            mx.contiguous(k_cw),
            v_state_pool,
            mx.contiguous(v_cw),
            mx.contiguous(q_scale),
            mx.contiguous(rel_scale),
            slot_ids,
        ],
        template=[
            ("T", y.dtype),
            ("KCW", k_cw.dtype),
            ("VCW", v_cw.dtype),
            ("H", n_heads),
            ("KV", n_kv),
            ("D_REL", d_rel),
            ("USE_Y_KV", use_y_kv),
        ],
        grid=(32, rows, b),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (b, n_heads, 1, 128),
            (b, n_kv, 1, 128),
            (b, n_kv, 1, 128),
            (b, 1, n_heads, d_rel),
            (1,),
        ],
        output_dtypes=[y.dtype, y.dtype, y.dtype, y.dtype, mx.int32],
    )
    return q_out, k_out, v_out, r_out, dep


_SHORT_CONV_POOL_1TOK_SRC = r"""
    uint c = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    const int C = x_shape[2];
    if (int(c) >= C) return;
    const int slot = slot_ids[b];
    const int64_t sb = int64_t(slot) * 3 * C + c;
    device float* sp = const_cast<device float*>(state_pool);
    float xm3 = sp[sb];
    float xm2 = sp[sb + C];
    float xm1 = sp[sb + 2 * C];
    const int64_t idx = int64_t(b) * C + c;
    float x0 = float(x[idx]);
    const float w0 = float(w[c * 4 + 0]), w1 = float(w[c * 4 + 1]);
    const float w2 = float(w[c * 4 + 2]), w3 = float(w[c * 4 + 3]);
    float acc = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0;
    float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
    STORE
    sp[sb] = xm2;
    sp[sb + C] = xm1;
    sp[sb + 2 * C] = x0;
""".replace("CONV_SCALE", f"{math.sqrt(5):.9e}f")


_DYN_CONV_POOL_1TOK_SRC = r"""
    uint c = thread_position_in_grid.x;
    uint b = thread_position_in_grid.y;
    const int C = x_shape[2];
    if (int(c) >= C) return;
    const int slot = slot_ids[b];
    const int head = int(c) / (C / HEADS);
    const int64_t sb = int64_t(slot) * 3 * C + c;
    device float* sp = const_cast<device float*>(state_pool);
    float xm3 = sp[sb];
    float xm2 = sp[sb + C];
    float xm1 = sp[sb + 2 * C];
    const int64_t idx = int64_t(b) * C + c;
    const int64_t db = (int64_t(b) * HEADS + head) * 4;
    float x0 = float(x[idx]);
    float acc = x0 * (float(sw[0 * C + c]) + dyn[db])
              + xm1 * (float(sw[1 * C + c]) + dyn[db + 1])
              + xm2 * (float(sw[2 * C + c]) + dyn[db + 2])
              + xm3 * (float(sw[3 * C + c]) + dyn[db + 3]);
    out[idx] = static_cast<T>((acc + x0) / CONV_SCALE);
    sp[sb] = xm2;
    sp[sb + C] = xm1;
    sp[sb + 2 * C] = x0;
""".replace("CONV_SCALE", f"{math.sqrt(9):.9e}f")


def batched_short_conv_pool_1tok(
    x: mx.array,
    state_pool: mx.array,
    weight: mx.array,
    slot_ids: mx.array,
    residual: Optional[mx.array] = None,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """In-place 4-tap static short-conv over [MAX_SLOTS, 3, C] for batched [B, 1, C]."""
    b, _, c = x.shape
    has_res = residual is not None
    out_dt = out_dtype or (residual.dtype if has_res else x.dtype)
    key = ("b_sc_pool", has_res)
    if key not in _KERNELS:
        store = (
            "out[idx] = static_cast<O>(r + float(res[idx]));"
            if has_res
            else "out[idx] = static_cast<O>(r);"
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_sc_pool_1tok_r{int(has_res)}",
            input_names=["x", "state_pool", "w", "slot_ids"] + (["res"] if has_res else []),
            output_names=["out"],
            source=_SHORT_CONV_POOL_1TOK_SRC.replace("STORE", store),
            ensure_row_contiguous=False,
        )
    w = mx.contiguous(weight.reshape(c, 4))
    inputs = [mx.contiguous(x), state_pool, w, slot_ids] + ([mx.contiguous(residual)] if has_res else [])
    gx = ((c + 255) // 256) * 256
    return _KERNELS[key](
        inputs=inputs,
        template=[("T", x.dtype), ("O", out_dt)],
        grid=(gx, b, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, 1, c)],
        output_dtypes=[out_dt],
    )[0]


def batched_dynamic_conv_pool_1tok(
    x: mx.array,
    state_pool: mx.array,
    static_weight: mx.array,
    dyn: mx.array,
    num_heads: int,
    slot_ids: mx.array,
) -> mx.array:
    """In-place 4-tap dynamic short-conv over [MAX_SLOTS, 3, C] for batched [B, 1, C]."""
    b, _, c = x.shape
    key = ("b_dc_pool", num_heads)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_dc_pool_1tok_h{num_heads}",
            input_names=["x", "state_pool", "sw", "dyn", "slot_ids"],
            output_names=["out"],
            source=_DYN_CONV_POOL_1TOK_SRC,
            ensure_row_contiguous=False,
        )
    gx = ((c + 255) // 256) * 256
    return _KERNELS[key](
        inputs=[mx.contiguous(x), state_pool, mx.contiguous(static_weight), mx.contiguous(dyn.astype(mx.float32)), slot_ids],
        template=[("T", x.dtype), ("HEADS", num_heads)],
        grid=(gx, b, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, 1, c)],
        output_dtypes=[x.dtype],
    )[0]


# =============================================================================
# 3. Batched SWA Ring KV Pool (BF16 & INT8) — Zero-Copy Write + 1-Pass Attention
# =============================================================================

_RING_WRITE_1TOK_BF16_SRC = r"""
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int slot = slot_ids[b];
    const int wpos = write_pos[b];
    const int64_t in_off = (int64_t(b) * KV + kv) * 128 + lane * 4;
    const int64_t dst_off = ((int64_t(slot) * KV + kv) * STRIDE_W + wpos) * 128 + lane * 4;
    device T* kp = const_cast<device T*>(k_pool) + dst_off;
    device T* vp = const_cast<device T*>(v_pool) + dst_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kp[i] = k_new[in_off + i];
        vp[i] = v_new[in_off + i];
    }
    if (b == 0 && kv == 0 && lane == 0) dep_tok[0] = 1;
"""

_RING_WRITE_CHUNK_BF16_SRC = r"""
    if (float(guard[0]) > 1e37f) return;
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int t = threadgroup_position_in_grid.z;
    const int slot = meta[0];
    const int start_pos = meta[1];
    const int L = meta[2];
    const int wpos = (start_pos + t) % W;
    const int64_t in_off = (int64_t(kv) * L + t) * 128 + lane * 4;
    const int64_t dst_off = ((int64_t(slot) * KV + kv) * STRIDE_W + wpos) * 128 + lane * 4;
    device T* kp = const_cast<device T*>(k_pool) + dst_off;
    device T* vp = const_cast<device T*>(v_pool) + dst_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kp[i] = k_chunk[in_off + i];
        vp[i] = v_chunk[in_off + i];
    }
    if (t == 0 && kv == 0 && lane == 0) dep_tok[0] = 1;
"""

_RING_WRITE_1TOK_INT8_SRC = r"""
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int slot = slot_ids[b];
    const int wpos = write_pos[b];
    const int64_t in_off = (int64_t(b) * KV + kv) * 128 + lane * 4;
    const int64_t row_idx = (int64_t(slot) * KV + kv) * STRIDE_W + wpos;

    float kv_r[4], vv_r[4];
    float km = 0.0f, vm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv_r[i] = float(k_new[in_off + i]);
        vv_r[i] = float(v_new[in_off + i]);
        km = max(km, metal::abs(kv_r[i]));
        vm = max(vm, metal::abs(vv_r[i]));
    }
    km = simd_max(km);
    vm = simd_max(vm);
    float ks = max(km / 127.0f, 1e-8f);
    float vs = max(vm / 127.0f, 1e-8f);
    float inv_ks = 1.0f / ks;
    float inv_vs = 1.0f / vs;

    device int8_t* kp = const_cast<device int8_t*>(k_q_pool) + row_idx * 128 + lane * 4;
    device int8_t* vp = const_cast<device int8_t*>(v_q_pool) + row_idx * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kp[i] = static_cast<int8_t>(clamp(int(metal::rint(kv_r[i] * inv_ks)), -127, 127));
        vp[i] = static_cast<int8_t>(clamp(int(metal::rint(vv_r[i] * inv_vs)), -127, 127));
    }
    if (lane == 0) {
        const_cast<device half*>(k_s_pool)[row_idx] = static_cast<half>(ks);
        const_cast<device half*>(v_s_pool)[row_idx] = static_cast<half>(vs);
    }
    if (b == 0 && kv == 0 && lane == 0) dep_tok[0] = 1;
"""

_RING_WRITE_CHUNK_INT8_SRC = r"""
    if (float(guard[0]) > 1e37f) return;
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int t = threadgroup_position_in_grid.z;
    const int slot = meta[0];
    const int start_pos = meta[1];
    const int L = meta[2];
    const int wpos = (start_pos + t) % W;
    const int64_t in_off = (int64_t(kv) * L + t) * 128 + lane * 4;
    const int64_t row_idx = (int64_t(slot) * KV + kv) * STRIDE_W + wpos;

    float kv_r[4], vv_r[4];
    float km = 0.0f, vm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kv_r[i] = float(k_chunk[in_off + i]);
        vv_r[i] = float(v_chunk[in_off + i]);
        km = max(km, metal::abs(kv_r[i]));
        vm = max(vm, metal::abs(vv_r[i]));
    }
    km = simd_max(km);
    vm = simd_max(vm);
    float ks = max(km / 127.0f, 1e-8f);
    float vs = max(vm / 127.0f, 1e-8f);
    float inv_ks = 1.0f / ks;
    float inv_vs = 1.0f / vs;

    device int8_t* kp = const_cast<device int8_t*>(k_q_pool) + row_idx * 128 + lane * 4;
    device int8_t* vp = const_cast<device int8_t*>(v_q_pool) + row_idx * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        kp[i] = static_cast<int8_t>(clamp(int(metal::rint(kv_r[i] * inv_ks)), -127, 127));
        vp[i] = static_cast<int8_t>(clamp(int(metal::rint(vv_r[i] * inv_vs)), -127, 127));
    }
    if (lane == 0) {
        const_cast<device half*>(k_s_pool)[row_idx] = static_cast<half>(ks);
        const_cast<device half*>(v_s_pool)[row_idx] = static_cast<half>(vs);
    }
    if (t == 0 && kv == 0 && lane == 0) dep_tok[0] = 1;
"""

_BATCHED_RING_1PASS_GATED_BF16_SRC = r"""
    constexpr int NSG = 4;
    if (dep_tok[0] < -999999) return;
    const int h = threadgroup_position_in_grid.x;
    const int batch = threadgroup_position_in_grid.y;
    const int simd_lid = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;

    const int slot = slot_meta[batch * 4 + 0];
    const int n = slot_meta[batch * 4 + 1];
    const int oldest = slot_meta[batch * 4 + 2];
    const int full = slot_meta[batch * 4 + 3];

    const int kv_head = h / G;
    const int chunk = (n + NSG - 1) / NSG;
    const int s0 = sg * chunk, s1 = min(n, s0 + chunk);
    const int64_t base_slot = (int64_t(slot) * KV + kv_head) * STRIDE_W;
    const device T* kp = k_pool + (base_slot + s0) * 128 + simd_lid * 4;
    const device T* vp = v_pool + (base_slot + s0) * 128 + simd_lid * 4;

    float qv[4];
    const int head_idx = batch * H + h;
    for (int i = 0; i < 4; i++) {
        qv[i] = SCALE * float(queries[head_idx * 128 + simd_lid * 4 + i]);
    }
    float rq = simd_lid < D_REL ? float(r[head_idx * D_REL + simd_lid]) : 0.0f;

    float mx_loc = -INFINITY, se_loc = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = s0; t < s1; t++) {
        float kr[4], vr[4];
        for (int i = 0; i < 4; i++) { kr[i] = float(kp[i]); vr[i] = float(vp[i]); }
        kp += 128; vp += 128;
        float score = 0.0f;
        for (int i = 0; i < 4; i++) score += qv[i] * kr[i];
        score = simd_sum(score);
        const int c = full ? (t - oldest + W) % W : t;
        const int dist = n - 1 - c;
        if (dist < REL) {
            float b = simd_sum(simd_lid < D_REL ? rq * float(rel_table[dist * D_REL + simd_lid]) : 0.0f);
            score += float(static_cast<T>(b));
        }
        float new_max = max(mx_loc, score);
        float factor = fast::exp(mx_loc - new_max);
        float e = fast::exp(score - new_max);
        mx_loc = new_max;
        se_loc = se_loc * factor + e;
        for (int i = 0; i < 4; i++) o[i] = o[i] * factor + e * vr[i];
    }

    threadgroup float tg_o[NSG][128];
    threadgroup float tg_m[NSG];
    threadgroup float tg_s[NSG];
    for (int i = 0; i < 4; i++) tg_o[sg][simd_lid * 4 + i] = o[i];
    if (simd_lid == 0) { tg_m[sg] = mx_loc; tg_s[sg] = se_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int d = sg * 32 + simd_lid;
    const int64_t y_base = int64_t(batch) * y_shape[2];
    float sink = float(y[y_base + O_SINK + h]);
    float M = sink;
    for (int p = 0; p < NSG; p++) M = max(M, tg_m[p]);
    float denom = fast::exp(sink - M);
    float acc = 0.0f;
    for (int p = 0; p < NSG; p++) {
        float w = (tg_m[p] == -INFINITY) ? 0.0f : fast::exp(tg_m[p] - M);
        denom += w * tg_s[p];
        acc += w * tg_o[p][d];
    }
    float a = float(static_cast<T>(acc / denom));
    float g = float(y[y_base + O_GATE + h * 128 + d]);
    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    float sg_val = g < 0.0f ? 1.0f - sy : sy;
    out[head_idx * 128 + d] = static_cast<T>(a * sg_val);
"""

_BATCHED_RING_1PASS_GATED_INT8_SRC = r"""
    constexpr int NSG = 4;
    if (dep_tok[0] < -999999) return;
    const int h = threadgroup_position_in_grid.x;
    const int batch = threadgroup_position_in_grid.y;
    const int simd_lid = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;

    const int slot = slot_meta[batch * 4 + 0];
    const int n = slot_meta[batch * 4 + 1];
    const int oldest = slot_meta[batch * 4 + 2];
    const int full = slot_meta[batch * 4 + 3];

    const int kv_head = h / G;
    const int chunk = (n + NSG - 1) / NSG;
    const int s0 = sg * chunk, s1 = min(n, s0 + chunk);
    const int64_t base_slot = (int64_t(slot) * KV + kv_head) * STRIDE_W;
    const device int8_t* kp = k_q_pool + (base_slot + s0) * 128 + simd_lid * 4;
    const device int8_t* vp = v_q_pool + (base_slot + s0) * 128 + simd_lid * 4;
    const device half* ksp = k_s_pool + (base_slot + s0);
    const device half* vsp = v_s_pool + (base_slot + s0);

    float qv[4];
    const int head_idx = batch * H + h;
    for (int i = 0; i < 4; i++) {
        qv[i] = SCALE * float(queries[head_idx * 128 + simd_lid * 4 + i]);
    }
    float rq = simd_lid < D_REL ? float(r[head_idx * D_REL + simd_lid]) : 0.0f;

    float mx_loc = -INFINITY, se_loc = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = s0; t < s1; t++) {
        float ks = float(*ksp++);
        float vs = float(*vsp++);
        float kr[4], vr[4];
        for (int i = 0; i < 4; i++) { kr[i] = float(kp[i]) * ks; vr[i] = float(vp[i]) * vs; }
        kp += 128; vp += 128;
        float score = 0.0f;
        for (int i = 0; i < 4; i++) score += qv[i] * kr[i];
        score = simd_sum(score);
        const int c = full ? (t - oldest + W) % W : t;
        const int dist = n - 1 - c;
        if (dist < REL) {
            float b = simd_sum(simd_lid < D_REL ? rq * float(rel_table[dist * D_REL + simd_lid]) : 0.0f);
            score += float(static_cast<T>(b));
        }
        float new_max = max(mx_loc, score);
        float factor = fast::exp(mx_loc - new_max);
        float e = fast::exp(score - new_max);
        mx_loc = new_max;
        se_loc = se_loc * factor + e;
        for (int i = 0; i < 4; i++) o[i] = o[i] * factor + e * vr[i];
    }

    threadgroup float tg_o[NSG][128];
    threadgroup float tg_m[NSG];
    threadgroup float tg_s[NSG];
    for (int i = 0; i < 4; i++) tg_o[sg][simd_lid * 4 + i] = o[i];
    if (simd_lid == 0) { tg_m[sg] = mx_loc; tg_s[sg] = se_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int d = sg * 32 + simd_lid;
    const int64_t y_base = int64_t(batch) * y_shape[2];
    float sink = float(y[y_base + O_SINK + h]);
    float M = sink;
    for (int p = 0; p < NSG; p++) M = max(M, tg_m[p]);
    float denom = fast::exp(sink - M);
    float acc = 0.0f;
    for (int p = 0; p < NSG; p++) {
        float w = (tg_m[p] == -INFINITY) ? 0.0f : fast::exp(tg_m[p] - M);
        denom += w * tg_s[p];
        acc += w * tg_o[p][d];
    }
    float a = float(static_cast<T>(acc / denom));
    float g = float(y[y_base + O_GATE + h * 128 + d]);
    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    float sg_val = g < 0.0f ? 1.0f - sy : sy;
    out[head_idx * 128 + d] = static_cast<T>(a * sg_val);
"""


def batched_ring_write_1tok(
    k_pool: mx.array,
    v_pool: mx.array,
    k_new: mx.array,
    v_new: mx.array,
    slot_ids: mx.array,
    write_pos: mx.array,
    *,
    k_s_pool: Optional[mx.array] = None,
    v_s_pool: Optional[mx.array] = None,
) -> mx.array:
    """In-place scatter write of B single-token SWA K/V vectors into ring slot pool."""
    b, kv = k_new.shape[0], k_new.shape[1]
    stride_w = k_pool.shape[2]
    is_int8 = k_s_pool is not None and v_s_pool is not None
    if is_int8:
        key = ("ring_wr_1tok_i8", kv, stride_w)
        if key not in _KERNELS:
            _KERNELS[key] = mx.fast.metal_kernel(
                name=f"inkling_turbo_ring_wr_1tok_i8_{kv}_{stride_w}",
                input_names=["k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool", "k_new", "v_new", "slot_ids", "write_pos"],
                output_names=["dep_tok"],
                source=_RING_WRITE_1TOK_INT8_SRC,
                ensure_row_contiguous=False,
            )
        return _KERNELS[key](
            inputs=[k_pool, k_s_pool, v_pool, v_s_pool, mx.contiguous(k_new), mx.contiguous(v_new), slot_ids, write_pos],
            template=[("T", k_new.dtype), ("KV", kv), ("STRIDE_W", stride_w)],
            grid=(32, kv, b),
            threadgroup=(32, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.int32],
        )[0]

    key = ("ring_wr_1tok_bf16", kv, stride_w)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_ring_wr_1tok_bf16_{kv}_{stride_w}",
            input_names=["k_pool", "v_pool", "k_new", "v_new", "slot_ids", "write_pos"],
            output_names=["dep_tok"],
            source=_RING_WRITE_1TOK_BF16_SRC,
            ensure_row_contiguous=False,
        )
    return _KERNELS[key](
        inputs=[k_pool, v_pool, mx.contiguous(k_new), mx.contiguous(v_new), slot_ids, write_pos],
        template=[("T", k_new.dtype), ("KV", kv), ("STRIDE_W", stride_w)],
        grid=(32, kv, b),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def ring_write_chunk_inplace(
    k_pool: mx.array,
    v_pool: mx.array,
    k_chunk: mx.array,
    v_chunk: mx.array,
    slot_id: int,
    start_pos: int,
    window: int,
    *,
    k_s_pool: Optional[mx.array] = None,
    v_s_pool: Optional[mx.array] = None,
    guard: Optional[mx.array] = None,
) -> mx.array:
    """In-place write of a prefill chunk's last min(L, W) tokens into SWA ring slot `slot_id`."""
    kv = k_chunk.shape[1]
    length = k_chunk.shape[2]
    if length > window:
        skip = length - window
        k_chunk = k_chunk[..., skip:, :]
        v_chunk = v_chunk[..., skip:, :]
        start_pos = (start_pos + skip) % window
        length = window
    meta = mx.array([int(slot_id), int(start_pos % window), int(length)], mx.int32)
    stride_w = int(k_pool.shape[2])
    guard_arr = _dummy(k_chunk.dtype) if guard is None else guard
    is_int8 = k_s_pool is not None and v_s_pool is not None
    if is_int8:
        key = ("ring_wr_chk_i8", kv, window, stride_w)
        if key not in _KERNELS:
            _KERNELS[key] = mx.fast.metal_kernel(
                name=f"inkling_turbo_ring_wr_chk_i8_{kv}_{window}_{stride_w}",
                input_names=["k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool", "k_chunk", "v_chunk", "meta", "guard"],
                output_names=["dep_tok"],
                source=_RING_WRITE_CHUNK_INT8_SRC,
                ensure_row_contiguous=False,
            )
        return _KERNELS[key](
            inputs=[k_pool, k_s_pool, v_pool, v_s_pool, mx.contiguous(k_chunk), mx.contiguous(v_chunk), meta, guard_arr],
            template=[("T", k_chunk.dtype), ("KV", kv), ("W", window), ("STRIDE_W", stride_w)],
            grid=(32, kv, length),
            threadgroup=(32, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.int32],
        )[0]

    key = ("ring_wr_chk_bf16", kv, window, stride_w)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_ring_wr_chk_bf16_{kv}_{window}_{stride_w}",
            input_names=["k_pool", "v_pool", "k_chunk", "v_chunk", "meta", "guard"],
            output_names=["dep_tok"],
            source=_RING_WRITE_CHUNK_BF16_SRC,
            ensure_row_contiguous=False,
        )
    return _KERNELS[key](
        inputs=[k_pool, v_pool, mx.contiguous(k_chunk), mx.contiguous(v_chunk), meta, guard_arr],
        template=[("T", k_chunk.dtype), ("KV", kv), ("W", window), ("STRIDE_W", stride_w)],
        grid=(32, kv, length),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def batched_ring_decode_attention_1pass_gated(
    q: mx.array,
    k_pool: mx.array,
    v_pool: mx.array,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    slot_meta: mx.array,
    window: int,
    o_gate: int,
    o_sink: int,
    dep_tok: mx.array,
    *,
    k_s_pool: Optional[mx.array] = None,
    v_s_pool: Optional[mx.array] = None,
) -> mx.array:
    """1-pass 4-SIMD-group batched SWA ring decode attention over shared slot pool."""
    b, h, _, d = q.shape
    kv = k_pool.shape[1]
    stride_w = int(k_pool.shape[2])
    g = h // kv
    is_int8 = k_s_pool is not None and v_s_pool is not None
    scale_str = f"{d ** -0.5:.9e}f"

    if is_int8:
        key = ("b_ring_1p_i8", h, kv, window, stride_w, rel_table.shape[0], rel_table.shape[1], o_gate, o_sink)
        if key not in _KERNELS:
            _KERNELS[key] = mx.fast.metal_kernel(
                name="inkling_turbo_batched_ring_1p_i8",
                input_names=["queries", "k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool", "r", "rel_table", "y", "slot_meta", "dep_tok"],
                output_names=["out"],
                source=_BATCHED_RING_1PASS_GATED_INT8_SRC.replace("SCALE", scale_str),
                ensure_row_contiguous=False,
            )
        return _KERNELS[key](
            inputs=[mx.contiguous(q), k_pool, k_s_pool, v_pool, v_s_pool, mx.contiguous(r), rel_table, mx.contiguous(y), slot_meta, dep_tok],
            template=[
                ("T", q.dtype), ("H", h), ("KV", kv), ("G", g), ("W", window), ("STRIDE_W", stride_w),
                ("REL", rel_table.shape[0]), ("D_REL", rel_table.shape[1]),
                ("O_GATE", o_gate), ("O_SINK", o_sink),
            ],
            grid=(h * 128, b, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(b, 1, h * d)],
            output_dtypes=[q.dtype],
        )[0]

    key = ("b_ring_1p_bf16", h, kv, window, stride_w, rel_table.shape[0], rel_table.shape[1], o_gate, o_sink)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_batched_ring_1p_bf16",
            input_names=["queries", "k_pool", "v_pool", "r", "rel_table", "y", "slot_meta", "dep_tok"],
            output_names=["out"],
            source=_BATCHED_RING_1PASS_GATED_BF16_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
    return _KERNELS[key](
        inputs=[mx.contiguous(q), k_pool, v_pool, mx.contiguous(r), rel_table, mx.contiguous(y), slot_meta, dep_tok],
        template=[
            ("T", q.dtype), ("H", h), ("KV", kv), ("G", g), ("W", window), ("STRIDE_W", stride_w),
            ("REL", rel_table.shape[0]), ("D_REL", rel_table.shape[1]),
            ("O_GATE", o_gate), ("O_SINK", o_sink),
        ],
        grid=(h * 128, b, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, 1, h * d)],
        output_dtypes=[q.dtype],
    )[0]


# =============================================================================
# 4. 64-Token Paged Global FWHT-128 k8v4 KV Pool — Write, Bounds, Decode, Prefill
# =============================================================================

_PAGED_K8V4_WRITE_SRC = (
    r"""
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int tok = threadgroup_position_in_grid.z;
    const int L = meta[0];
    const int b = tok / L;
    const int l = tok % L;
    const int pg = page_ids[tok];
    const int sl = slot_in_page[tok];

    const int64_t in_off = ((int64_t(b) * KV + kv) * L + l) * 128 + lane * 4;
    const int64_t row_idx = (int64_t(pg) * KV + kv) * 64 + sl;

    float kv_r[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) kv_r[i] = float(k_in[in_off + i]);
"""
    + _fwht("kv_r", "lane")
    + r"""
    float km = max(max(metal::abs(kv_r[0]), metal::abs(kv_r[1])),
                   max(metal::abs(kv_r[2]), metal::abs(kv_r[3])));
    km = simd_max(km);
    float ks = max(km / 127.0f, 1e-8f);
    float inv_ks = 1.0f / ks;
    device int8_t* kqp = const_cast<device int8_t*>(k_q_pool) + row_idx * 128 + lane * 4;
    float deq_k[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = clamp(int(metal::rint(kv_r[i] * inv_ks)), -127, 127);
        kqp[i] = static_cast<int8_t>(q);
        deq_k[i] = float(q) * float(static_cast<half>(ks));
    }
    if (lane == 0) const_cast<device half*>(k_s_pool)[row_idx] = static_cast<half>(ks);

    if (UPDATE_BOUNDS) {
        const int64_t p_off = (int64_t(pg) * KV + kv) * 128 + lane * 4;
        device half* pmn = const_cast<device half*>(p_min_pool) + p_off;
        device half* pmx = const_cast<device half*>(p_max_pool) + p_off;
        if (sl == 0) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pmn[i] = static_cast<half>(deq_k[i]);
                pmx[i] = static_cast<half>(deq_k[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                pmn[i] = static_cast<half>(min(float(pmn[i]), deq_k[i]));
                pmx[i] = static_cast<half>(max(float(pmx[i]), deq_k[i]));
            }
        }
    }

    float vv_r[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) vv_r[i] = float(v_in[in_off + i]);
"""
    + _fwht("vv_r", "lane")
    + r"""
    float vm = max(max(metal::abs(vv_r[0]), metal::abs(vv_r[1])),
                   max(metal::abs(vv_r[2]), metal::abs(vv_r[3])));
    vm = simd_max(vm);
    float vs = max(vm / 7.0f, 1e-8f);
    float inv_vs = 1.0f / vs;
    int qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = clamp(int(metal::rint(vv_r[i] * inv_vs)), -7, 7) + 8;
    }
    device uint8_t* vqp = const_cast<device uint8_t*>(v_q_pool) + row_idx * 64 + lane * 2;
    vqp[0] = static_cast<uint8_t>((qv[0] & 0xF) | ((qv[1] & 0xF) << 4));
    vqp[1] = static_cast<uint8_t>((qv[2] & 0xF) | ((qv[3] & 0xF) << 4));
    if (lane == 0) const_cast<device half*>(v_s_pool)[row_idx] = static_cast<half>(vs);

    if (tok == 0 && kv == 0 && lane == 0) dep_tok[0] = 1;
"""
)


_PAGED_UPDATE_BOUNDS_SRC = r"""
    if (dep_tok[0] < -999999) return;
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int idx = threadgroup_position_in_grid.z;
    const int pg = page_ids[idx];
    const int vlen = valid_lens[idx];
    const int64_t base_row = (int64_t(pg) * KV + kv) * 64;

    float mn[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (int s = 0; s < vlen; ++s) {
        const int64_t r = base_row + s;
        float ks = float(k_s_pool[r]);
        const device int8_t* kp = k_q_pool + r * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = float(kp[i]) * ks;
            mn[i] = min(mn[i], v);
            mx[i] = max(mx[i], v);
        }
    }
    const int64_t p_off = (int64_t(pg) * KV + kv) * 128 + lane * 4;
    device half* pmn = const_cast<device half*>(p_min_pool) + p_off;
    device half* pmx = const_cast<device half*>(p_max_pool) + p_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        pmn[i] = static_cast<half>(vlen > 0 ? mn[i] : 0.0f);
        pmx[i] = static_cast<half>(vlen > 0 ? mx[i] : 0.0f);
    }
    if (idx == 0 && kv == 0 && lane == 0) dep_out[0] = 1;
"""


_BATCHED_PAGED_K8V4_P1_DENSE_SRC = (
    r"""
    if (dep_tok[0] < -999999) return;
    const int MAX_BT = meta[0];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int lane = thread_index_in_simdgroup;
    const int c = simdgroup_index_in_threadgroup;
    const int kv_head = tid.x, batch = tid.y, block = tid.z, blocks = tpg.z;
    const int num_q = tpg.x * G;
    const int base_head = batch * num_q + kv_head * G;
    const int N = seq_lens[batch];
    const int qpos = N - 1;

    const int chunk = (N + blocks - 1) / blocks;
    const int kstart = block * chunk, kend = min(N, kstart + chunk);
    const int sub = (chunk + G - 1) / G;
    const int s0 = kstart + c * sub, s1 = min(kend, s0 + sub);

    float q[G][4];
    for (int j = 0; j < G; ++j) {
        float qv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            qv[i] = SCALE * float(queries[(base_head + j) * 128 + lane * 4 + i]);
"""
    + _fwht("qv", "lane")
    + r"""
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[j][i] = qv[i];
    }
    float rq[G];
    for (int j = 0; j < G; ++j)
        rq[j] = lane < D_REL ? float(r[(base_head + j) * D_REL + lane]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; ++j) {
        mx_[j] = -INFINITY; se[j] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    }

    const int64_t bt_base = int64_t(batch) * MAX_BT;
    int cached_lp = -1;
    int64_t cached_pg_base = 0;

    for (int t = s0; t < s1; ++t) {
        const int lp = t >> 6;
        const int sl = t & 63;
        if (lp != cached_lp) {
            cached_lp = lp;
            cached_pg_base = (int64_t(block_table[bt_base + lp]) * KV + kv_head) * 64;
        }
        const int64_t row = cached_pg_base + sl;
        const device int8_t* kqp = k_q_pool + row * 128 + lane * 4;
        const device uint8_t* vqp = v_q_pool + row * 64 + lane * 2;
        float ks = float(k_s_pool[row]);
        float vs = float(v_s_pool[row]);

        float kr[4], vr[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) kr[i] = float(kqp[i]) * ks;
        uint8_t b0 = vqp[0], b1 = vqp[1];
        vr[0] = float(int(b0 & 0xF) - 8) * vs;
        vr[1] = float(int(b0 >> 4) - 8) * vs;
        vr[2] = float(int(b1 & 0xF) - 8) * vs;
        vr[3] = float(int(b1 >> 4) - 8) * vs;

        const int dist = qpos - t;
        for (int j = 0; j < G; ++j) {
            float score = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) score += q[j][i] * kr[i];
            score = simd_sum(score);
            if (dist < REL) {
                float rb = simd_sum(lane < D_REL ? rq[j] * float(rel_table[dist * D_REL + lane]) : 0.0f);
                score += float(static_cast<T>(rb));
            }
            float new_max = max(mx_[j], score);
            float factor = fast::exp(mx_[j] - new_max);
            float e = fast::exp(score - new_max);
            mx_[j] = new_max;
            se[j] = se[j] * factor + e;
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[j][i] = o[j][i] * factor + e * vr[i];
        }
    }

    const int parts = blocks * G, part = block * G + c;
    for (int j = 0; j < G; ++j) {
        const int row = base_head + j;
        device float* op = partials + (int64_t(row) * parts + part) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = o[j][i];
        if (lane == 0) { sums[row * parts + part] = se[j]; maxs[row * parts + part] = mx_[j]; }
    }
"""
)


_BATCHED_PAGED_SCORE_PAGES_SRC = r"""
    if (dep_tok[0] < -999999) return;
    const int MAX_P = meta[0], MAX_BT = meta[1];
    const int row = threadgroup_position_in_grid.y;
    const int lp = row % MAX_P;
    const int bkv = row / MAX_P;
    const int batch = bkv / KV;
    const int kv_head = bkv % KV;
    const int lane = thread_index_in_simdgroup;

    const int N = seq_lens[batch];
    const int num_pages = (N + 63) >> 6;
    if (lp >= num_pages) {
        if (lane == 0) {
            scores_a[row] = -1e20f;
            scores_b[row] = -1e20f;
        }
        return;
    }
    if (lp < 2 || lp >= num_pages - 16) {
        if (lane == 0) {
            scores_a[row] = 1e30f;
            scores_b[row] = -1e30f;
        }
        return;
    }

    const int phys_pg = block_table[int64_t(batch) * MAX_BT + lp];
    const int64_t p_off = (int64_t(phys_pg) * KV + kv_head) * 128 + lane * 4;
    float mn[4], mx[4], mid[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mn[i] = float(p_min_pool[p_off + i]);
        mx[i] = float(p_max_pool[p_off + i]);
        mid[i] = 0.5f * (mn[i] + mx[i]);
    }

    const int base_head = (batch * KV + kv_head) * G;
    float best_a = -INFINITY;
    float best_b = -INFINITY;
    for (int j = 0; j < G; ++j) {
        const int64_t q_off = int64_t(base_head + j) * 128 + lane * 4;
        float sa = 0.0f;
        float sb = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float qv = q_rot[q_off + i];
            sa += max(qv * mn[i], qv * mx[i]);
            sb += qv * mid[i];
        }
        sa = simd_sum(sa);
        sb = simd_sum(sb);
        best_a = max(best_a, sa);
        best_b = max(best_b, sb);
    }
    if (lane == 0) {
        scores_a[row] = best_a;
        scores_b[row] = best_b;
    }
"""


_BATCHED_PAGED_K8V4_P1_SPARSE_SRC = r"""
    if (dep_tok[0] < -999999) return;
    const int MAX_BT = meta[0], K_PAGES = meta[1];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int lane = thread_index_in_simdgroup;
    const int kv_head = tid.x, batch = tid.y, block = tid.z, blocks = tpg.z;
    const int num_q = KV * G;
    const int base_head = batch * num_q + kv_head * G;
    const int N = seq_lens[batch];
    const int num_pages = (N + 63) >> 6;
    const int qpos = N - 1;

    const int p_chunk = (K_PAGES + blocks - 1) / blocks;
    const int p0 = block * p_chunk;
    const int p1 = min(K_PAGES, p0 + p_chunk);

    float q[G][4];
    for (int j = 0; j < G; ++j) {
        const int64_t q_off = int64_t(base_head + j) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[j][i] = q_rot[q_off + i];
    }
    float rq[G];
    for (int j = 0; j < G; ++j)
        rq[j] = lane < D_REL ? float(r[(base_head + j) * D_REL + lane]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; ++j) {
        mx_[j] = -INFINITY; se[j] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    }

    const int64_t bt_base = int64_t(batch) * MAX_BT;
    const int64_t pids_base = int64_t(batch * KV + kv_head) * K_PAGES;

    for (int pi = p0; pi < p1; ++pi) {
        const int lp = page_ids[pids_base + pi];
        if (lp < 0 || lp >= num_pages) continue;
        const int phys_pg = block_table[bt_base + lp];
        const int64_t pg_base = (int64_t(phys_pg) * KV + kv_head) * 64;
        const int page_start = lp * 64;
        const int vlen = min(64, N - page_start);
        for (int sl = 0; sl < vlen; ++sl) {
            const int64_t row = pg_base + sl;
            const device int8_t* kqp = k_q_pool + row * 128 + lane * 4;
            const device uint8_t* vqp = v_q_pool + row * 64 + lane * 2;
            float ks = float(k_s_pool[row]);
            float vs = float(v_s_pool[row]);

            float kr[4], vr[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) kr[i] = float(kqp[i]) * ks;
            uint8_t b0 = vqp[0], b1 = vqp[1];
            vr[0] = float(int(b0 & 0xF) - 8) * vs;
            vr[1] = float(int(b0 >> 4) - 8) * vs;
            vr[2] = float(int(b1 & 0xF) - 8) * vs;
            vr[3] = float(int(b1 >> 4) - 8) * vs;

            const int dist = qpos - (page_start + sl);
            for (int j = 0; j < G; ++j) {
                float score = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) score += q[j][i] * kr[i];
                score = simd_sum(score);
                if (dist < REL) {
                    float rb = simd_sum(lane < D_REL ? rq[j] * float(rel_table[dist * D_REL + lane]) : 0.0f);
                    score += float(static_cast<T>(rb));
                }
                float new_max = max(mx_[j], score);
                float factor = fast::exp(mx_[j] - new_max);
                float e = fast::exp(score - new_max);
                mx_[j] = new_max;
                se[j] = se[j] * factor + e;
                #pragma unroll
                for (int i = 0; i < 4; ++i) o[j][i] = o[j][i] * factor + e * vr[i];
            }
        }
    }

    for (int j = 0; j < G; ++j) {
        const int row = base_head + j;
        device float* op = partials + (int64_t(row) * blocks + block) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = o[j][i];
        if (lane == 0) { sums[row * blocks + block] = se[j]; maxs[row * blocks + block] = mx_[j]; }
    }
"""


_PAGED_PREFILL_K8V4_GATED_SRC = (
    r"""
    if (dep_tok[0] < -999999) return;
    const int N = meta[0], L = meta[1];
    const int kv_head = threadgroup_position_in_grid.x;
    const int q_blk = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int l = q_blk * 4 + sg;
    const bool valid_l = (l < L);
    const int num_q = KV * G;
    const int base_head = kv_head * G;
    const int qpos_max = min(N - 1, N - L + q_blk * 4 + 3);
    const int qpos = N - L + l;

    float q[G][4];
    float rq[G];
    if (valid_l) {
        for (int j = 0; j < G; ++j) {
            float qv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                qv[i] = SCALE * float(queries[((base_head + j) * L + l) * 128 + lane * 4 + i]);
"""
    + _fwht("qv", "lane")
    + r"""
            #pragma unroll
            for (int i = 0; i < 4; ++i) q[j][i] = qv[i];
            rq[j] = lane < D_REL ? float(r[(int64_t(l) * num_q + base_head + j) * D_REL + lane]) : 0.0f;
        }
    }

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; ++j) {
        mx_[j] = -INFINITY; se[j] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    }

    threadgroup half k_tile[16][128];
    threadgroup half v_tile[16][128];

    for (int t_base = 0; t_base <= qpos_max; t_base += 16) {
        for (int u = sg; u < 16; u += 4) {
            int t = t_base + u;
            if (t <= qpos_max) {
                const int phys_pg = block_table[t >> 6];
                const int64_t row = (int64_t(phys_pg) * KV + kv_head) * 64 + (t & 63);
                const device int8_t* kqp = k_q_pool + row * 128 + lane * 4;
                const device uint8_t* vqp = v_q_pool + row * 64 + lane * 2;
                float ks = float(k_s_pool[row]);
                float vs = float(v_s_pool[row]);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    k_tile[u][lane * 4 + i] = static_cast<half>(float(kqp[i]) * ks);
                uint8_t b0 = vqp[0], b1 = vqp[1];
                v_tile[u][lane * 4 + 0] = static_cast<half>(float(int(b0 & 0xF) - 8) * vs);
                v_tile[u][lane * 4 + 1] = static_cast<half>(float(int(b0 >> 4) - 8) * vs);
                v_tile[u][lane * 4 + 2] = static_cast<half>(float(int(b1 & 0xF) - 8) * vs);
                v_tile[u][lane * 4 + 3] = static_cast<half>(float(int(b1 >> 4) - 8) * vs);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_l) {
            int u_end = min(16, qpos - t_base + 1);
            for (int u = 0; u < u_end; ++u) {
                int t = t_base + u;
                float kr[4], vr[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kr[i] = float(k_tile[u][lane * 4 + i]);
                    vr[i] = float(v_tile[u][lane * 4 + i]);
                }
                int dist = qpos - t;
                for (int j = 0; j < G; ++j) {
                    float score = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) score += q[j][i] * kr[i];
                    score = simd_sum(score);
                    if (dist < REL) {
                        float rb = simd_sum(lane < D_REL ? rq[j] * float(rel_table[dist * D_REL + lane]) : 0.0f);
                        score += float(static_cast<T>(rb));
                    }
                    float new_max = max(mx_[j], score);
                    float factor = fast::exp(mx_[j] - new_max);
                    float e = fast::exp(score - new_max);
                    mx_[j] = new_max;
                    se[j] = se[j] * factor + e;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) o[j][i] = o[j][i] * factor + e * vr[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_l) {
        const int64_t y_base = int64_t(l) * YW;
        for (int j = 0; j < G; ++j) {
            int h = base_head + j;
            float sink = float(y[y_base + O_SINK + h]);
            float M = max(mx_[j], sink);
            float w_kv = (mx_[j] == -INFINITY) ? 0.0f : fast::exp(mx_[j] - M);
            float denom = fast::exp(sink - M) + w_kv * se[j];
            float inv_denom = w_kv / denom;
            float a[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = o[j][i] * inv_denom;
"""
    + _fwht("a", "lane")
    + r"""
            int64_t out_base = (int64_t(l) * num_q + h) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float av = float(static_cast<T>(a[i]));
                float g = float(y[y_base + O_GATE + h * 128 + lane * 4 + i]);
                float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
                float sg_v = g < 0.0f ? 1.0f - sy : sy;
                out[out_base + i] = static_cast<T>(av * sg_v);
            }
        }
    }
"""
)


def paged_k8v4_quantize_and_write(
    k_in: mx.array,
    v_in: mx.array,
    k_q_pool: mx.array,
    k_s_pool: mx.array,
    v_q_pool: mx.array,
    v_s_pool: mx.array,
    p_min_pool: mx.array,
    p_max_pool: mx.array,
    page_ids: mx.array,
    slot_in_page: mx.array,
    *,
    update_bounds: bool = True,
) -> mx.array:
    """FWHT-128 quantize (B, KV, L, 128) K/V and write directly in-place into 64-tok paged pool."""
    b, kv, length, d = k_in.shape
    if d != 128:
        raise ValueError(f"paged_k8v4_quantize_and_write requires head_dim=128, got {d}")
    key = ("paged_k8v4_wr", kv, bool(update_bounds))
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_paged_k8v4_wr_{kv}_b{int(update_bounds)}",
            input_names=[
                "k_in", "v_in",
                "k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool",
                "p_min_pool", "p_max_pool",
                "page_ids", "slot_in_page", "meta",
            ],
            output_names=["dep_tok"],
            source=_PAGED_K8V4_WRITE_SRC,
            ensure_row_contiguous=False,
        )
    meta = mx.array([int(length)], mx.int32)
    return _KERNELS[key](
        inputs=[
            mx.contiguous(k_in), mx.contiguous(v_in),
            k_q_pool, k_s_pool, v_q_pool, v_s_pool,
            p_min_pool, p_max_pool,
            page_ids, slot_in_page, meta,
        ],
        template=[("T", k_in.dtype), ("KV", kv), ("UPDATE_BOUNDS", bool(update_bounds))],
        grid=(32, kv, b * length),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def paged_k8v4_update_bounds(
    k_q_pool: mx.array,
    k_s_pool: mx.array,
    p_min_pool: mx.array,
    p_max_pool: mx.array,
    page_ids: mx.array,
    valid_lens: mx.array,
    dep_tok: mx.array,
) -> mx.array:
    """Race-free per-page (p_min, p_max) recomputation for pages touched during chunked prefill."""
    kv = k_q_pool.shape[1]
    n_pages = int(page_ids.shape[0])
    key = ("paged_upd_bounds", kv)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_paged_upd_bounds_{kv}",
            input_names=["k_q_pool", "k_s_pool", "p_min_pool", "p_max_pool", "page_ids", "valid_lens", "dep_tok"],
            output_names=["dep_out"],
            source=_PAGED_UPDATE_BOUNDS_SRC,
            ensure_row_contiguous=False,
        )
    return _KERNELS[key](
        inputs=[k_q_pool, k_s_pool, p_min_pool, p_max_pool, page_ids, valid_lens, dep_tok],
        template=[("KV", kv)],
        grid=(32, kv, n_pages),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


def batched_paged_k8v4_decode_gated(
    q: mx.array,
    k_q_pool: mx.array,
    k_s_pool: mx.array,
    v_q_pool: mx.array,
    v_s_pool: mx.array,
    p_min_pool: mx.array,
    p_max_pool: mx.array,
    block_table: mx.array,
    seq_lens: mx.array,
    max_seq_len: int,
    sparse_budget: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int,
    dep_tok: mx.array,
) -> mx.array:
    """Batched 1-tok Global decode over 64-tok Paged FWHT-128 k8v4 pool (Dense or Quest Sparse)."""
    b, h, _, d = q.shape
    kv = k_q_pool.shape[1]
    g = h // kv
    max_bt = int(block_table.shape[1])
    scale_str = f"{d ** -0.5:.9e}f"
    _, _, _, _, full_p2, _ = _get_hadamard_kernels()

    max_pages = (max_seq_len + 63) // 64
    use_sparse = sparse_budget > 0 and max_seq_len > sparse_budget and max_pages > max(20, (sparse_budget + 63) // 64)

    if use_sparse:
        k_pages = max(20, min(max_pages, (sparse_budget + 63) // 64))
        _, rotate_q_k, _, _ = _get_hadamard_sparse_kernels()
        q_flat = mx.contiguous(q.reshape(b * h, d))
        q_rot = rotate_q_k(
            inputs=[q_flat],
            template=[("T", q.dtype)],
            grid=(32, b * h, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(b * h, d)],
            output_dtypes=[mx.float32],
        )[0]

        sk_key = ("b_paged_score_dual", kv, g)
        if sk_key not in _KERNELS:
            _KERNELS[sk_key] = mx.fast.metal_kernel(
                name=f"inkling_turbo_b_paged_score_dual_{kv}_{g}",
                input_names=["q_rot", "p_min_pool", "p_max_pool", "block_table", "seq_lens", "meta", "dep_tok"],
                output_names=["scores_a", "scores_b"],
                source=_BATCHED_PAGED_SCORE_PAGES_SRC,
                ensure_row_contiguous=False,
            )
        s_meta = mx.array([max_pages, max_bt], mx.int32)
        scores_a, scores_b = _KERNELS[sk_key](
            inputs=[q_rot, p_min_pool, p_max_pool, block_table, seq_lens, s_meta, dep_tok],
            template=[("KV", kv), ("G", g)],
            grid=(32, b * kv * max_pages, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(b, kv, max_pages), (b, kv, max_pages)],
            output_dtypes=[mx.float32, mx.float32],
        )

        # Dual-Channel selection matching full_decode_attention_k8v4_sparse_gated:
        # Ordering for heterogeneous batches: valid_unselected_middle >> out_of_range (-1e20) >> selected (-1e30)
        n_fixed = min(18, max_pages)
        cold_budget = max(0, k_pages - n_fixed)
        k_a = min(max_pages, n_fixed + cold_budget // 2)
        k_b = k_pages - k_a
        ids_a = mx.argpartition(-scores_a, k_a - 1, axis=-1)[..., :k_a].astype(mx.int32)
        if k_b > 0:
            flat_b = b * kv
            ids_a_flat = ids_a.reshape(flat_b, k_a)
            rows = mx.arange(flat_b, dtype=mx.int32)[:, None]
            sel_mask = mx.zeros((flat_b, max_pages), dtype=mx.uint8)
            sel_mask = sel_mask.at[rows, ids_a_flat].add(mx.array(1, dtype=mx.uint8))
            scores_b_masked = mx.where(
                sel_mask.reshape(b, kv, max_pages) > 0,
                mx.array(-1e30, dtype=mx.float32),
                scores_b,
            )
            ids_b = mx.argpartition(-scores_b_masked, k_b - 1, axis=-1)[..., :k_b].astype(mx.int32)
            page_ids = mx.concatenate([ids_a, ids_b], axis=-1)
        else:
            page_ids = ids_a
        blocks = max(1, min(16, k_pages))

        sp_key = ("b_paged_p1_sparse", kv, g, rel_table.shape[0], rel_table.shape[1])
        if sp_key not in _KERNELS:
            _KERNELS[sp_key] = mx.fast.metal_kernel(
                name="inkling_turbo_b_paged_k8v4_p1_sparse",
                input_names=[
                    "q_rot", "k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool",
                    "block_table", "seq_lens", "page_ids", "r", "rel_table", "meta", "dep_tok",
                ],
                output_names=["partials", "sums", "maxs"],
                source=_BATCHED_PAGED_K8V4_P1_SPARSE_SRC,
                ensure_row_contiguous=False,
            )
        p1_meta = mx.array([max_bt, k_pages], mx.int32)
        partials, sums, maxs = _KERNELS[sp_key](
            inputs=[
                q_rot, k_q_pool, k_s_pool, v_q_pool, v_s_pool,
                block_table, seq_lens, mx.contiguous(page_ids), mx.contiguous(r), rel_table, p1_meta, dep_tok,
            ],
            template=[("T", q.dtype), ("KV", kv), ("G", g), ("REL", rel_table.shape[0]), ("D_REL", rel_table.shape[1])],
            grid=(kv * 32, b, blocks),
            threadgroup=(32, 1, 1),
            output_shapes=[(b * h, blocks, d), (b * h, blocks), (b * h, blocks)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        p2_meta = mx.array([max_seq_len, blocks, 1], mx.int32)
    else:
        blocks = max(1, min(32, (max_seq_len + 511) // 512))
        parts = blocks * g
        dn_key = ("b_paged_p1_dense", kv, g, rel_table.shape[0], rel_table.shape[1])
        if dn_key not in _KERNELS:
            _KERNELS[dn_key] = mx.fast.metal_kernel(
                name="inkling_turbo_b_paged_k8v4_p1_dense",
                input_names=[
                    "queries", "k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool",
                    "block_table", "seq_lens", "r", "rel_table", "meta", "dep_tok",
                ],
                output_names=["partials", "sums", "maxs"],
                source=_BATCHED_PAGED_K8V4_P1_DENSE_SRC.replace("SCALE", scale_str),
                ensure_row_contiguous=False,
            )
        p1_meta = mx.array([max_bt], mx.int32)
        partials, sums, maxs = _KERNELS[dn_key](
            inputs=[
                mx.contiguous(q.reshape(b * h, d)),
                k_q_pool, k_s_pool, v_q_pool, v_s_pool,
                block_table, seq_lens, mx.contiguous(r), rel_table, p1_meta, dep_tok,
            ],
            template=[("T", q.dtype), ("KV", kv), ("G", g), ("REL", rel_table.shape[0]), ("D_REL", rel_table.shape[1])],
            grid=(kv * 32, b * g, blocks),
            threadgroup=(32, g, 1),
            output_shapes=[(b * h, parts, d), (b * h, parts), (b * h, parts)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        p2_meta = mx.array([max_seq_len, parts, 1], mx.int32)

    return full_p2(
        inputs=[partials, sums, maxs, _dummy(mx.float32), mx.contiguous(y), p2_meta],
        template=[
            ("T", q.dtype),
            ("NH", h),
            ("YW", y.shape[-1]),
            ("O_GATE", o_gate),
            ("O_SINK", int(o_sink)),
        ],
        grid=(32, b * h, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, 1, h * d)],
        output_dtypes=[q.dtype],
    )[0]


def paged_prefill_attention_k8v4_gated(
    q: mx.array,
    k_q_pool: mx.array,
    k_s_pool: mx.array,
    v_q_pool: mx.array,
    v_s_pool: mx.array,
    block_table: mx.array,
    total_len: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int,
    dep_tok: mx.array,
) -> mx.array:
    """Zero-dequant tiled chunked flash prefill directly over 64-tok paged k8v4 pool."""
    b, h, length, d = q.shape
    if b != 1 or d != 128:
        raise ValueError(f"paged_prefill_attention_k8v4_gated expects B=1, D=128, got B={b}, D={d}")
    kv = k_q_pool.shape[1]
    g = h // kv
    scale_str = f"{d ** -0.5:.9e}f"
    key = ("paged_prefill_k8v4", kv, g, rel_table.shape[0], rel_table.shape[1], y.shape[-1], o_gate, o_sink)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_paged_prefill_k8v4",
            input_names=["queries", "k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool", "block_table", "r", "rel_table", "y", "meta", "dep_tok"],
            output_names=["out"],
            source=_PAGED_PREFILL_K8V4_GATED_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
    meta = mx.array([int(total_len), int(length)], mx.int32)
    q_blocks = (length + 3) // 4
    return _KERNELS[key](
        inputs=[
            mx.contiguous(q.reshape(h, length, d)),
            k_q_pool, k_s_pool, v_q_pool, v_s_pool,
            block_table, mx.contiguous(r), rel_table, mx.contiguous(y), meta, dep_tok,
        ],
        template=[
            ("T", q.dtype), ("KV", kv), ("G", g),
            ("REL", rel_table.shape[0]), ("D_REL", rel_table.shape[1]),
            ("YW", y.shape[-1]), ("O_GATE", o_gate), ("O_SINK", o_sink),
        ],
        grid=(kv * 32, q_blocks * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]


_PAGED_SCORE_PAGES_VERIFY_SRC = r"""
    if (dep_tok[0] < -999999) return;
    const int num_pages = meta[0], L = meta[1];
    const int row = threadgroup_position_in_grid.y;
    const int kv_head = row / num_pages;
    const int lp = row % num_pages;
    const int lane = thread_index_in_simdgroup;

    // Always retain anchor pages (0..1) and local 1024-token window (last 16 pages)
    if (lp < 2 || lp >= num_pages - 16) {
        if (lane == 0) {
            scores_a[row] = 1e30f;
            scores_b[row] = -1e30f;
        }
        return;
    }

    const int phys_pg = block_table[lp];
    const int64_t p_off = (int64_t(phys_pg) * KV + kv_head) * 128 + lane * 4;
    float mn[4], mx[4], mid[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mn[i] = float(p_min_pool[p_off + i]);
        mx[i] = float(p_max_pool[p_off + i]);
        mid[i] = 0.5f * (mn[i] + mx[i]);
    }

    const int base_head = kv_head * G;
    float best_a = -INFINITY;
    float best_b = -INFINITY;
    for (int j = 0; j < G; ++j) {
        for (int l = 0; l < L; ++l) {
            const device float* qp = q_rot + int64_t((base_head + j) * L + l) * 128 + lane * 4;
            float sa = 0.0f;
            float sb = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float qv = qp[i];
                sa += max(qv * mn[i], qv * mx[i]);
                sb += qv * mid[i];
            }
            sa = simd_sum(sa);
            sb = simd_sum(sb);
            best_a = max(best_a, sa);
            best_b = max(best_b, sb);
        }
    }
    if (lane == 0) {
        scores_a[row] = best_a;
        scores_b[row] = best_b;
    }
"""


_PAGED_K8V4_P1_VERIFY_SPARSE_SRC = r"""
    if (dep_tok[0] < -999999) return;
    const int N = meta[0], L = meta[2], K_PAGES = meta[3];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int lane = thread_index_in_simdgroup;
    const int l = simdgroup_index_in_threadgroup;
    const int kv_head = tid.x, block = tid.z, blocks = tpg.z;
    const int num_q = KV * G;
    const int base_head = kv_head * G;
    const int qpos = N - L + l;

    const int p_chunk = (K_PAGES + blocks - 1) / blocks;
    const int p0 = block * p_chunk;
    const int p1 = min(K_PAGES, p0 + p_chunk);

    float q[G][4];
    for (int j = 0; j < G; ++j) {
        const device float* qp = q_rot + int64_t((base_head + j) * L + l) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[j][i] = qp[i];
    }
    float rq[G];
    for (int j = 0; j < G; ++j)
        rq[j] = lane < D_REL ? float(r[(int64_t(l) * num_q + base_head + j) * D_REL + lane]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; ++j) {
        mx_[j] = -INFINITY; se[j] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    }

    threadgroup half k_tile[16][128];
    threadgroup half v_tile[16][128];

    for (int pi = p0; pi < p1; ++pi) {
        const int lp = page_ids[kv_head * K_PAGES + pi];
        const int phys_pg = block_table[lp];
        const int64_t pg_base = (int64_t(phys_pg) * KV + kv_head) * 64;
        const int page_start = lp * 64;
        const int page_end = min(N, page_start + 64);
        for (int t_base = page_start; t_base < page_end; t_base += 16) {
            for (int u = l; u < 16; u += L) {
                int t = t_base + u;
                if (t < page_end) {
                    const int64_t row = pg_base + (t & 63);
                    const device int8_t* kqp = k_q_pool + row * 128 + lane * 4;
                    const device uint8_t* vqp = v_q_pool + row * 64 + lane * 2;
                    float ks = float(k_s_pool[row]);
                    float vs = float(v_s_pool[row]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        k_tile[u][lane * 4 + i] = static_cast<half>(float(kqp[i]) * ks);
                    uint8_t b0 = vqp[0], b1 = vqp[1];
                    v_tile[u][lane * 4 + 0] = static_cast<half>(float(int(b0 & 0xF) - 8) * vs);
                    v_tile[u][lane * 4 + 1] = static_cast<half>(float(int(b0 >> 4) - 8) * vs);
                    v_tile[u][lane * 4 + 2] = static_cast<half>(float(int(b1 & 0xF) - 8) * vs);
                    v_tile[u][lane * 4 + 3] = static_cast<half>(float(int(b1 >> 4) - 8) * vs);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int u_end = min(16, min(page_end, qpos + 1) - t_base);
            for (int u = 0; u < u_end; ++u) {
                int t = t_base + u;
                float kr[4], vr[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kr[i] = float(k_tile[u][lane * 4 + i]);
                    vr[i] = float(v_tile[u][lane * 4 + i]);
                }
                const int dist = qpos - t;
                for (int j = 0; j < G; ++j) {
                    float score = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) score += q[j][i] * kr[i];
                    score = simd_sum(score);
                    if (dist < REL) {
                        float rb = simd_sum(lane < D_REL ? rq[j] * float(rel_table[dist * D_REL + lane]) : 0.0f);
                        score += float(static_cast<T>(rb));
                    }
                    float new_max = max(mx_[j], score);
                    float factor = fast::exp(mx_[j] - new_max);
                    float e = fast::exp(score - new_max);
                    mx_[j] = new_max;
                    se[j] = se[j] * factor + e;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) o[j][i] = o[j][i] * factor + e * vr[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int j = 0; j < G; ++j) {
        const int row = (base_head + j) * L + l;
        device float* op = partials + (int64_t(row) * blocks + block) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = o[j][i];
        if (lane == 0) { sums[row * blocks + block] = se[j]; maxs[row * blocks + block] = mx_[j]; }
    }
"""


def paged_verify_attention_k8v4_sparse_gated(
    q: mx.array,
    k_q_pool: mx.array,
    k_s_pool: mx.array,
    v_q_pool: mx.array,
    v_s_pool: mx.array,
    p_min_pool: mx.array,
    p_max_pool: mx.array,
    block_table: mx.array,
    total_len: int,
    sparse_budget: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int,
    dep_tok: mx.array,
) -> mx.array:
    """Dual-Channel (A+B) Quest 64-tok Page-Level Sparse Verify (B=1, L<=16) over Paged k8v4 pool."""
    b, h, length, d = q.shape
    if b != 1 or d != 128 or length < 1 or length > 16:
        raise ValueError(
            f"paged_verify_attention_k8v4_sparse_gated expects B=1, 1<=L<=16, D=128; got {(b, h, length, d)}"
        )
    kv = k_q_pool.shape[1]
    g = h // kv
    num_pages = (int(total_len) + 63) // 64
    k_pages = max(20, min(num_pages, (int(sparse_budget) + 63) // 64))
    if k_pages >= num_pages:
        return paged_prefill_attention_k8v4_gated(
            q, k_q_pool, k_s_pool, v_q_pool, v_s_pool, block_table, total_len, r, rel_table, y, o_gate, o_sink, dep_tok
        )

    _, rotate_q_k, _, _ = _get_hadamard_sparse_kernels()
    _, _, _, _, full_p2, _ = _get_hadamard_kernels()

    q_flat = mx.contiguous(q.reshape(h * length, d))
    q_rot = rotate_q_k(
        inputs=[q_flat],
        template=[("T", q.dtype)],
        grid=(32, h * length, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(h * length, d)],
        output_dtypes=[mx.float32],
    )[0]

    sk_key = ("paged_score_verify_dual", kv, g)
    if sk_key not in _KERNELS:
        _KERNELS[sk_key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_paged_score_verify_dual_{kv}_{g}",
            input_names=["q_rot", "p_min_pool", "p_max_pool", "block_table", "meta", "dep_tok"],
            output_names=["scores_a", "scores_b"],
            source=_PAGED_SCORE_PAGES_VERIFY_SRC,
            ensure_row_contiguous=False,
        )
    score_meta = mx.array([num_pages, length], mx.int32)
    scores_a, scores_b = _KERNELS[sk_key](
        inputs=[q_rot, p_min_pool, p_max_pool, block_table, score_meta, dep_tok],
        template=[("KV", kv), ("G", g)],
        grid=(32, kv * num_pages, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(kv, num_pages), (kv, num_pages)],
        output_dtypes=[mx.float32, mx.float32],
    )

    n_fixed = min(18, num_pages)
    cold_budget = max(0, k_pages - n_fixed)
    k_a = min(num_pages, n_fixed + cold_budget // 2)
    k_b = k_pages - k_a
    ids_a = mx.argpartition(-scores_a, k_a - 1, axis=-1)[:, :k_a].astype(mx.int32)
    if k_b > 0:
        rows = mx.arange(kv, dtype=mx.int32)[:, None]
        sel_mask = mx.zeros((kv, num_pages), dtype=mx.uint8)
        sel_mask = sel_mask.at[rows, ids_a].add(mx.array(1, dtype=mx.uint8))
        scores_b_masked = mx.where(sel_mask > 0, mx.array(-1e30, dtype=mx.float32), scores_b)
        ids_b = mx.argpartition(-scores_b_masked, k_b - 1, axis=-1)[:, :k_b].astype(mx.int32)
        page_ids = mx.concatenate([ids_a, ids_b], axis=-1)
    else:
        page_ids = ids_a

    blocks = max(1, min(16, k_pages))
    meta = mx.array([int(total_len), blocks, int(length), k_pages], mx.int32)

    p1_key = ("paged_p1_verify_sparse", kv, g, rel_table.shape[0], rel_table.shape[1])
    if p1_key not in _KERNELS:
        _KERNELS[p1_key] = mx.fast.metal_kernel(
            name="inkling_turbo_paged_k8v4_p1_verify_sparse",
            input_names=[
                "q_rot", "k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool",
                "block_table", "page_ids", "r", "rel_table", "meta", "dep_tok",
            ],
            output_names=["partials", "sums", "maxs"],
            source=_PAGED_K8V4_P1_VERIFY_SPARSE_SRC,
            ensure_row_contiguous=False,
        )
    partials, sums, maxs = _KERNELS[p1_key](
        inputs=[
            q_rot, k_q_pool, k_s_pool, v_q_pool, v_s_pool,
            block_table, mx.contiguous(page_ids), mx.contiguous(r), rel_table, meta, dep_tok,
        ],
        template=[("T", q.dtype), ("KV", kv), ("G", g), ("REL", rel_table.shape[0]), ("D_REL", rel_table.shape[1])],
        grid=(kv * 32, length, blocks),
        threadgroup=(32, length, 1),
        output_shapes=[(h * length, blocks, d), (h * length, blocks), (h * length, blocks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return full_p2(
        inputs=[partials, sums, maxs, _dummy(mx.float32), mx.contiguous(y), meta],
        template=[
            ("T", q.dtype),
            ("NH", h),
            ("YW", y.shape[-1]),
            ("O_GATE", o_gate),
            ("O_SINK", int(o_sink)),
        ],
        grid=(32, h * length, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]


# =============================================================================
# 5. Zero-Copy Pool Utilities (Conv Slot Write, SWA Ordered Read, Raw Page Copy)
# =============================================================================

_CONV_POOL_WRITE_SLOT_SRC = r"""
    uint idx = thread_position_in_grid.x;
    const int N = meta[0];
    if (int(idx) >= N) return;
    const int slot = meta[1];
    const int is_zero = meta[2];
    device float* dst = const_cast<device float*>(state_pool) + int64_t(slot) * N;
    dst[idx] = is_zero ? 0.0f : float(src_state[idx]);
    if (idx == 0) dep_tok[0] = 1;
"""


def conv_state_pool_write_slot_inplace(
    state_pool: mx.array,
    slot_id: int,
    new_state: Optional[mx.array] = None,
) -> mx.array:
    """Write (1, 3, C) or zeros into `state_pool[slot_id]` in-place without copying the pool."""
    n = int(state_pool.shape[1] * state_pool.shape[2])
    if "conv_wr_slot" not in _KERNELS:
        _KERNELS["conv_wr_slot"] = mx.fast.metal_kernel(
            name="inkling_turbo_conv_pool_wr_slot",
            input_names=["state_pool", "src_state", "meta"],
            output_names=["dep_tok"],
            source=_CONV_POOL_WRITE_SLOT_SRC,
            ensure_row_contiguous=False,
        )
    is_zero = new_state is None
    src = _dummy(mx.float32) if is_zero else mx.contiguous(new_state.reshape(-1).astype(mx.float32))
    meta = mx.array([n, int(slot_id), int(is_zero)], mx.int32)
    gx = ((n + 255) // 256) * 256
    return _KERNELS["conv_wr_slot"](
        inputs=[state_pool, src, meta],
        grid=(gx, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


_RING_EXTRACT_ORDERED_BF16_SRC = r"""
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int pos = threadgroup_position_in_grid.z;
    const int slot = meta[0];
    const int n = meta[1];
    const int oldest = meta[2];
    const int full = meta[3];
    const int src_t = full ? (oldest + pos) % W : pos;
    const int64_t src_off = ((int64_t(slot) * KV + kv) * STRIDE_W + src_t) * 128 + lane * 4;
    const int64_t dst_off = (int64_t(kv) * n + pos) * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        k_out[dst_off + i] = static_cast<O>(k_pool[src_off + i]);
        v_out[dst_off + i] = static_cast<O>(v_pool[src_off + i]);
    }
"""

_RING_EXTRACT_ORDERED_INT8_SRC = r"""
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int pos = threadgroup_position_in_grid.z;
    const int slot = meta[0];
    const int n = meta[1];
    const int oldest = meta[2];
    const int full = meta[3];
    const int src_t = full ? (oldest + pos) % W : pos;
    const int64_t row_idx = (int64_t(slot) * KV + kv) * STRIDE_W + src_t;
    const float ks = float(k_s_pool[row_idx]);
    const float vs = float(v_s_pool[row_idx]);
    const device int8_t* kp = k_q_pool + row_idx * 128 + lane * 4;
    const device int8_t* vp = v_q_pool + row_idx * 128 + lane * 4;
    const int64_t dst_off = (int64_t(kv) * n + pos) * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        k_out[dst_off + i] = static_cast<O>(float(kp[i]) * ks);
        v_out[dst_off + i] = static_cast<O>(float(vp[i]) * vs);
    }
"""


def ring_extract_ordered(
    k_pool: mx.array,
    v_pool: mx.array,
    slot_id: int,
    n: int,
    oldest: int,
    window: int,
    out_dtype: mx.Dtype,
    *,
    k_s_pool: Optional[mx.array] = None,
    v_s_pool: Optional[mx.array] = None,
    force_start: bool = False,
) -> tuple[mx.array, mx.array]:
    """Extract chronological (1, KV, n, 128) K/V from SWA ring slot `slot_id`."""
    kv = int(k_pool.shape[1])
    stride_w = int(k_pool.shape[2])
    if n <= 0:
        empty = mx.zeros((1, kv, 0, 128), dtype=out_dtype)
        return empty, empty
    full = 1 if (force_start or n >= window) else 0
    meta = mx.array([int(slot_id), int(n), int(oldest if full else 0), full], mx.int32)
    is_int8 = k_s_pool is not None and v_s_pool is not None
    if is_int8:
        key = ("ring_ext_i8", kv, window, stride_w)
        if key not in _KERNELS:
            _KERNELS[key] = mx.fast.metal_kernel(
                name=f"inkling_turbo_ring_ext_i8_{kv}_{window}_{stride_w}",
                input_names=["k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool", "meta"],
                output_names=["k_out", "v_out"],
                source=_RING_EXTRACT_ORDERED_INT8_SRC,
                ensure_row_contiguous=False,
            )
        return _KERNELS[key](
            inputs=[k_pool, k_s_pool, v_pool, v_s_pool, meta],
            template=[("O", out_dtype), ("KV", kv), ("W", window), ("STRIDE_W", stride_w)],
            grid=(32, kv, n),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, kv, n, 128), (1, kv, n, 128)],
            output_dtypes=[out_dtype, out_dtype],
        )

    key = ("ring_ext_bf16", kv, window, stride_w)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_ring_ext_bf16_{kv}_{window}_{stride_w}",
            input_names=["k_pool", "v_pool", "meta"],
            output_names=["k_out", "v_out"],
            source=_RING_EXTRACT_ORDERED_BF16_SRC,
            ensure_row_contiguous=False,
        )
    return _KERNELS[key](
        inputs=[k_pool, v_pool, meta],
        template=[("O", out_dtype), ("KV", kv), ("W", window), ("STRIDE_W", stride_w)],
        grid=(32, kv, n),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, kv, n, 128), (1, kv, n, 128)],
        output_dtypes=[out_dtype, out_dtype],
    )


_PAGED_COPY_RAW_PAGES_SRC = r"""
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int idx = threadgroup_position_in_grid.z;
    const int pg = dst_page_ids[idx];
    const int64_t src_base = (int64_t(idx) * KV + kv) * 64;
    const int64_t dst_base = (int64_t(pg) * KV + kv) * 64;

    for (int s = 0; s < 64; ++s) {
        const int64_t sr = src_base + s;
        const int64_t dr = dst_base + s;
        device int8_t* kqd = const_cast<device int8_t*>(k_q_pool) + dr * 128 + lane * 4;
        const int64_t kqs_off = sr * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) kqd[i] = src_k_q[kqs_off + i];
        device uint8_t* vqd = const_cast<device uint8_t*>(v_q_pool) + dr * 64 + lane * 2;
        const int64_t vqs_off = sr * 64 + lane * 2;
        vqd[0] = src_v_q[vqs_off + 0];
        vqd[1] = src_v_q[vqs_off + 1];
        if (lane == 0) {
            const_cast<device half*>(k_s_pool)[dr] = src_k_s[sr];
            const_cast<device half*>(v_s_pool)[dr] = src_v_s[sr];
        }
    }
    const int64_t sp_off = (int64_t(idx) * KV + kv) * 128 + lane * 4;
    const int64_t dp_off = (int64_t(pg) * KV + kv) * 128 + lane * 4;
    device half* pmn = const_cast<device half*>(p_min_pool) + dp_off;
    device half* pmx = const_cast<device half*>(p_max_pool) + dp_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        pmn[i] = src_p_min[sp_off + i];
        pmx[i] = src_p_max[sp_off + i];
    }
    if (idx == 0 && kv == 0 && lane == 0) dep_tok[0] = 1;
"""


def paged_k8v4_copy_raw_pages_inplace(
    k_q_pool: mx.array,
    k_s_pool: mx.array,
    v_q_pool: mx.array,
    v_s_pool: mx.array,
    p_min_pool: mx.array,
    p_max_pool: mx.array,
    src_k_q: mx.array,
    src_k_s: mx.array,
    src_v_q: mx.array,
    src_v_s: mx.array,
    src_p_min: mx.array,
    src_p_max: mx.array,
    dst_page_ids: mx.array,
) -> mx.array:
    """Copy M pre-quantized 64-tok pages into `dst_page_ids` in-place (for Disk KV restore)."""
    m = int(dst_page_ids.shape[0])
    kv = int(k_q_pool.shape[1])
    key = ("paged_copy_raw", kv)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_paged_copy_raw_{kv}",
            input_names=[
                "k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool", "p_min_pool", "p_max_pool",
                "src_k_q", "src_k_s", "src_v_q", "src_v_s", "src_p_min", "src_p_max",
                "dst_page_ids",
            ],
            output_names=["dep_tok"],
            source=_PAGED_COPY_RAW_PAGES_SRC,
            ensure_row_contiguous=False,
        )
    return _KERNELS[key](
        inputs=[
            k_q_pool, k_s_pool, v_q_pool, v_s_pool, p_min_pool, p_max_pool,
            mx.contiguous(src_k_q), mx.contiguous(src_k_s),
            mx.contiguous(src_v_q), mx.contiguous(src_v_s),
            mx.contiguous(src_p_min), mx.contiguous(src_p_max),
            dst_page_ids,
        ],
        template=[("KV", kv)],
        grid=(32, kv, m),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )[0]


_PAGED_K8V4_DEQUANT_SRC = (
    r"""
    if (dep_tok[0] < -999999) return;
    const int lane = thread_index_in_simdgroup;
    const int kv = threadgroup_position_in_grid.y;
    const int t = threadgroup_position_in_grid.z;
    const int N_PREV = meta[0];
    const int phys_pg = block_table[t >> 6];
    const int64_t row = (int64_t(phys_pg) * KV + kv) * 64 + (t & 63);
    const int64_t kq_off = row * 128 + lane * 4;
    const int64_t vq_off = row * 64 + lane * 2;
    const float ks = float(k_s_pool[row]);
    const float vs = float(v_s_pool[row]);

    float kr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) kr[i] = float(k_q_pool[kq_off + i]) * ks;
"""
    + _fwht("kr", "lane")
    + r"""
    const int64_t out_off = (int64_t(kv) * N_PREV + t) * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) k_out[out_off + i] = static_cast<T>(kr[i]);

    const uint8_t b0 = v_q_pool[vq_off + 0];
    const uint8_t b1 = v_q_pool[vq_off + 1];
    float vr[4];
    vr[0] = float(int(b0 & 0xF) - 8) * vs;
    vr[1] = float(int(b0 >> 4) - 8) * vs;
    vr[2] = float(int(b1 & 0xF) - 8) * vs;
    vr[3] = float(int(b1 >> 4) - 8) * vs;
"""
    + _fwht("vr", "lane")
    + r"""
    #pragma unroll
    for (int i = 0; i < 4; ++i) v_out[out_off + i] = static_cast<T>(vr[i]);
"""
)


def paged_k8v4_dequantize(
    k_q_pool: mx.array,
    k_s_pool: mx.array,
    v_q_pool: mx.array,
    v_s_pool: mx.array,
    block_table: mx.array,
    n_prev: int,
    out_dtype: mx.Dtype,
    dep_tok: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """Dequantize & inverse-FWHT-128 `0..n_prev-1` from 64-tok paged pool to `(1, KV, n_prev, 128)`."""
    kv = int(k_q_pool.shape[1])
    key = ("paged_k8v4_deq", kv)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_paged_k8v4_deq_{kv}",
            input_names=["k_q_pool", "k_s_pool", "v_q_pool", "v_s_pool", "block_table", "meta", "dep_tok"],
            output_names=["k_out", "v_out"],
            source=_PAGED_K8V4_DEQUANT_SRC,
            ensure_row_contiguous=False,
        )
    dep = dep_tok if dep_tok is not None else _dummy(mx.int32)
    meta = mx.array([int(n_prev)], mx.int32)
    k_out, v_out = _KERNELS[key](
        inputs=[k_q_pool, k_s_pool, v_q_pool, v_s_pool, block_table, meta, dep],
        template=[("T", out_dtype), ("KV", kv)],
        grid=(32, kv, int(n_prev)),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, kv, int(n_prev), 128), (1, kv, int(n_prev), 128)],
        output_dtypes=[out_dtype, out_dtype],
    )
    return k_out, v_out
