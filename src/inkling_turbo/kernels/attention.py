# SPDX-License-Identifier: Apache-2.0
"""Fused Metal 4 attention prep, SWA ring decode, Global split-K decode, and NAX Flash prefill."""

from __future__ import annotations

import math
import pathlib
import re
from typing import Any, Optional

import mlx
import mlx.core as mx

_KERNELS: dict[Any, Any] = {}
_DUMMY_SINK: Optional[mx.array] = None


def _dummy_sink(dtype: mx.Dtype) -> mx.array:
    global _DUMMY_SINK
    if _DUMMY_SINK is None or _DUMMY_SINK.dtype != dtype:
        _DUMMY_SINK = mx.zeros((1,), dtype=dtype)
        mx.eval(_DUMMY_SINK)
    return _DUMMY_SINK

_PREP_SRC = r"""
    const int t = threadgroup_position_in_grid.x;
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int L = meta[0];
    const int offset = meta[1];
    float tau = 1.0f;
    if (LOGSCALE) {
        float pos = float(offset + t + 1);
        tau = 1.0f + ALPHA * metal::precise::log(metal::max(pos / NFLOOR, 1.0f));
    }
    if (row < H + 2 * KV) {
        const bool is_q = row < H, is_k = !is_q && row < H + KV;
        const device T* src = is_q ? y + int64_t(t) * y_shape[2] + row * 128
                            : is_k ? k + (int64_t(t) * KV + (row - H)) * 128
                                   : v + (int64_t(t) * KV + (row - H - KV)) * 128;
        float xv[4], ss = 0;
        for (int i = 0; i < 4; ++i) {
            float a = float(src[lane * 4 + i]);
            if (is_q) a *= float(q_scale[row * 128 + lane * 4 + i]);
            xv[i] = a; ss += a * a;
        }
        ss = simd_sum(ss);
        device T* dst;
        if (is_q) dst = q_out + (int64_t(row) * L + t) * 128;
        else if (is_k) dst = k_out + (int64_t(row - H) * L + t) * 128;
        else dst = v_out + (int64_t(row - H - KV) * L + t) * 128;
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
        float a = 0;
        if (lane < D_REL) a = float(y[int64_t(t) * y_shape[2] + R_OFF + h * D_REL + lane]) * float(rel_scale[h * D_REL + lane]);
        float ss = simd_sum(a * a);
        float f = metal::min(REL_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        if (lane < D_REL) {
            float c = float(static_cast<T>(a * f));
            r_out[(int64_t(t) * H + h) * D_REL + lane] = static_cast<T>(LOGSCALE ? c * tau : c);
        }
    }
"""


def attn_prep(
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
    offset: int = 0,
    log_scaling: Optional[tuple[float, int]] = None,
    meta: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused L2-clip, value RMSNorm, log position scale, and head transpose for B=1."""
    _, length, _ = y.shape
    key = ("prep", n_heads, n_kv, d_rel, float(qk_clip), float(rel_clip), float(eps), log_scaling, r_off)
    if key not in _KERNELS:
        alpha, nfloor = log_scaling or (0.0, 1.0)
        src = (
            _PREP_SRC.replace("QK_CLIP", f"{qk_clip:.9e}f")
            .replace("REL_CLIP", f"{rel_clip:.9e}f")
            .replace("EPS", f"{eps:.9e}f")
            .replace("ALPHA", f"{alpha:.9e}f")
            .replace("NFLOOR", f"{float(nfloor):.9e}f")
            .replace("R_OFF", str(r_off))
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_attn_prep",
            input_names=["y", "k", "v", "q_scale", "rel_scale", "meta"],
            output_names=["q_out", "k_out", "v_out", "r_out"],
            source=src,
        )
    if meta is None:
        meta = mx.array([length, int(offset)], mx.int32)
    rows = n_heads + 2 * n_kv + n_heads
    q_out, k_out, v_out, r_out = _KERNELS[key](
        inputs=[y, k, v, q_scale, rel_scale, meta],
        template=[
            ("T", y.dtype),
            ("H", n_heads),
            ("KV", n_kv),
            ("D_REL", d_rel),
            ("LOGSCALE", log_scaling is not None),
        ],
        grid=(length * 32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, n_heads, length, 128),
            (1, n_kv, length, 128),
            (1, n_kv, length, 128),
            (1, length, n_heads, d_rel),
        ],
        output_dtypes=[y.dtype] * 4,
    )
    return q_out, k_out, v_out, r_out


_RING_PASS1_SRC = r"""
    const int n = meta[0], oldest = meta[2], full = meta[3];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int simd_lid = thread_index_in_simdgroup;
    const int g = simdgroup_index_in_threadgroup;
    const int kv_head = tid.x, batch = tid.y, block = tid.z, blocks = tpg.z;
    const int num_q = tpg.x * G;
    const int base_head = batch * num_q + kv_head * G;
    const int chunk = (n + blocks - 1) / blocks;
    const int kstart = block * chunk, kend = min(n, kstart + chunk);
    const int sub = (chunk + G - 1) / G;
    const int s0 = kstart + g * sub, s1 = min(kend, s0 + sub);
    const int64_t ks = k_strides[2], vs = v_strides[2];
    const device T* kp = k + int64_t(batch) * k_strides[0] + kv_head * k_strides[1] + int64_t(s0) * ks + simd_lid * 4;
    const device T* vp = v + int64_t(batch) * v_strides[0] + kv_head * v_strides[1] + int64_t(s0) * vs + simd_lid * 4;

    float q[G][4];
    for (int j = 0; j < G; j++)
        for (int i = 0; i < 4; i++)
            q[j][i] = SCALE * float(queries[(base_head + j) * 128 + simd_lid * 4 + i]);
    float rq[G];
    for (int j = 0; j < G; j++)
        rq[j] = simd_lid < D_REL ? float(r[(base_head + j) * D_REL + simd_lid]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; j++) {
        mx_[j] = -INFINITY; se[j] = 0;
        for (int i = 0; i < 4; i++) o[j][i] = 0;
    }
    for (int t = s0; t < s1; t++) {
        float kr[4], vr[4];
        for (int i = 0; i < 4; i++) { kr[i] = float(kp[i]); vr[i] = float(vp[i]); }
        kp += ks; vp += vs;
        const int c = full ? (t - oldest + W) % W : t;
        const int dist = n - 1 - c;
        for (int j = 0; j < G; j++) {
            float score = 0;
            for (int i = 0; i < 4; i++) score += q[j][i] * kr[i];
            score = simd_sum(score);
            if (dist < REL) {
                float b = simd_sum(simd_lid < D_REL ? rq[j] * float(rel_table[dist * D_REL + simd_lid]) : 0.0f);
                score += float(static_cast<T>(b));
            }
            float new_max = max(mx_[j], score);
            float factor = fast::exp(mx_[j] - new_max);
            float e = fast::exp(score - new_max);
            mx_[j] = new_max;
            se[j] = se[j] * factor + e;
            for (int i = 0; i < 4; i++) o[j][i] = o[j][i] * factor + e * vr[i];
        }
    }
    const int parts = blocks * G, part = block * G + g;
    for (int j = 0; j < G; j++) {
        const int row = base_head + j;
        device float* op = partials + (int64_t(row) * parts + part) * 128 + simd_lid * 4;
        for (int i = 0; i < 4; i++) op[i] = o[j][i];
        if (simd_lid == 0) { sums[row * parts + part] = se[j]; maxs[row * parts + part] = mx_[j]; }
    }
"""

_FULL_PASS1_SRC = r"""
    const int N = meta[0], L = meta[2];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int simd_lid = thread_index_in_simdgroup;
    const int g_tot = simdgroup_index_in_threadgroup;
    const int c = g_tot % G, l = g_tot / G;
    const int kv_head = tid.x, batch = tid.y, block = tid.z, blocks = tpg.z;
    const int num_q = tpg.x * G;
    const int base_head = batch * num_q + kv_head * G;
    const int qpos = N - L + l;
    const int chunk = (N + blocks - 1) / blocks;
    const int kstart = block * chunk, kend = min(qpos + 1, min(N, kstart + chunk));
    const int sub = (chunk + G - 1) / G;
    const int s0 = kstart + c * sub, s1 = min(kend, s0 + sub);

    const int64_t ks = k_strides[2], vs = v_strides[2];
    const device T* kp = k + int64_t(batch) * k_strides[0] + kv_head * k_strides[1] + int64_t(s0) * ks + simd_lid * 4;
    const device T* vp = v + int64_t(batch) * v_strides[0] + kv_head * v_strides[1] + int64_t(s0) * vs + simd_lid * 4;

    float q[G][4];
    for (int j = 0; j < G; j++)
        for (int i = 0; i < 4; i++)
            q[j][i] = SCALE * float(queries[((base_head + j) * L + l) * 128 + simd_lid * 4 + i]);
    float rq[G];
    for (int j = 0; j < G; j++)
        rq[j] = simd_lid < D_REL ? float(r[(int64_t(l) * num_q + base_head + j) * D_REL + simd_lid]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; j++) {
        mx_[j] = -INFINITY; se[j] = 0;
        for (int i = 0; i < 4; i++) o[j][i] = 0;
    }
    for (int t = s0; t < s1; t++) {
        float kr[4], vr[4];
        for (int i = 0; i < 4; i++) { kr[i] = float(kp[i]); vr[i] = float(vp[i]); }
        kp += ks; vp += vs;
        const int dist = qpos - t;
        for (int j = 0; j < G; j++) {
            float score = 0;
            for (int i = 0; i < 4; i++) score += q[j][i] * kr[i];
            score = simd_sum(score);
            if (dist < REL) {
                float b = simd_sum(simd_lid < D_REL ? rq[j] * float(rel_table[dist * D_REL + simd_lid]) : 0.0f);
                score += float(static_cast<T>(b));
            }
            float new_max = max(mx_[j], score);
            float factor = fast::exp(mx_[j] - new_max);
            float e = fast::exp(score - new_max);
            mx_[j] = new_max;
            se[j] = se[j] * factor + e;
            for (int i = 0; i < 4; i++) o[j][i] = o[j][i] * factor + e * vr[i];
        }
    }
    const int parts = blocks * G, part = block * G + c;
    for (int j = 0; j < G; j++) {
        const int row = (base_head + j) * L + l;
        device float* op = partials + (int64_t(row) * parts + part) * 128 + simd_lid * 4;
        for (int i = 0; i < 4; i++) op[i] = o[j][i];
        if (simd_lid == 0) { sums[row * parts + part] = se[j]; maxs[row * parts + part] = mx_[j]; }
    }
"""

_SWA_CONV_PREP_1TOK_SRC = r"""
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    if (row < H) {
        const device T* src = y + int64_t(row) * 128;
        float xv[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float a = float(src[lane * 4 + i]) * float(q_scale[row * 128 + lane * 4 + i]);
            xv[i] = a; ss += a * a;
        }
        ss = simd_sum(ss);
        float f = metal::min(QK_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        device T* dst = q_out + int64_t(row) * 128;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = static_cast<T>(xv[i] * f);
    } else if (row < H + KV) {
        const int kh = row - H;
        const int C = KV * 128;
        float cv[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            float x0 = USE_Y_KV ? float(y[K_OFF + c]) : float(k_raw[c]);
            float xm3 = k_state[c];
            float xm2 = k_state[C + c];
            float xm1 = k_state[2 * C + c];
            const device KCW* wp = k_cw + int64_t(c) * 4;
            float acc = float(wp[0]) * xm3 + float(wp[1]) * xm2 + float(wp[2]) * xm1 + float(wp[3]) * x0;
            float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
            cv[i] = r;
            ss += r * r;
            k_nstate[c] = xm2;
            k_nstate[C + c] = xm1;
            k_nstate[2 * C + c] = x0;
        }
        ss = simd_sum(ss);
        float f = metal::min(QK_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        device T* dst = k_out + int64_t(kh) * 128;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = static_cast<T>(cv[i] * f);
    } else if (row < H + 2 * KV) {
        const int kh = row - H - KV;
        const int C = KV * 128;
        float cv[4], ss = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            float x0 = USE_Y_KV ? float(y[V_OFF + c]) : float(v_raw[c]);
            float xm3 = v_state[c];
            float xm2 = v_state[C + c];
            float xm1 = v_state[2 * C + c];
            const device VCW* wp = v_cw + int64_t(c) * 4;
            float acc = float(wp[0]) * xm3 + float(wp[1]) * xm2 + float(wp[2]) * xm1 + float(wp[3]) * x0;
            float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
            cv[i] = r;
            ss += r * r;
            v_nstate[c] = xm2;
            v_nstate[C + c] = xm1;
            v_nstate[2 * C + c] = x0;
        }
        ss = simd_sum(ss);
        float inv_rms = metal::rsqrt(ss / 128.0f + EPS);
        device T* dst = v_out + int64_t(kh) * 128;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = static_cast<T>(cv[i] * inv_rms);
    } else {
        const int h = row - H - 2 * KV;
        float a = 0.0f;
        if (lane < D_REL) {
            a = float(y[R_OFF + h * D_REL + lane]) * float(rel_scale[h * D_REL + lane]);
        }
        float ss = simd_sum(a * a);
        float f = metal::min(REL_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
        if (lane < D_REL) {
            r_out[h * D_REL + lane] = static_cast<T>(a * f);
        }
    }
"""


def swa_sconv_attn_prep_1tok(
    y: mx.array,
    k_raw: Optional[mx.array],
    v_raw: Optional[mx.array],
    k_state: mx.array,
    k_cw: mx.array,
    v_state: mx.array,
    v_cw: mx.array,
    q_scale: mx.array,
    rel_scale: mx.array,
    o_r: int,
    n_heads: int,
    n_kv: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    o_k: int = 0,
    o_v: int = 0,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused 1-token SWA k/v 4-tap short-conv + Q/K/V/R L2-clip/RMSNorm/transpose."""
    use_y_kv = k_raw is None or v_raw is None
    key = (
        "swa_conv_prep_1tok",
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
            _SWA_CONV_PREP_1TOK_SRC.replace("QK_CLIP", f"{qk_clip:.9e}f")
            .replace("REL_CLIP", f"{rel_clip:.9e}f")
            .replace("EPS", f"{eps:.9e}f")
            .replace("CONV_SCALE", f"{math.sqrt(5):.9e}f")
            .replace("R_OFF", str(o_r))
            .replace("K_OFF", str(o_k))
            .replace("V_OFF", str(o_v))
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_swa_conv_prep_1tok",
            input_names=[
                "y",
                "k_raw",
                "v_raw",
                "k_state",
                "k_cw",
                "v_state",
                "v_cw",
                "q_scale",
                "rel_scale",
            ],
            output_names=["q_out", "k_out", "v_out", "r_out", "k_nstate", "v_nstate"],
            source=src,
        )
    kv_channels = n_kv * 128
    rows = n_heads + 2 * n_kv + n_heads
    dummy = _dummy_sink(y.dtype) if use_y_kv else None
    kr_in = dummy if k_raw is None else k_raw
    vr_in = dummy if v_raw is None else v_raw
    q_out, k_out, v_out, r_out, k_ns, v_ns = _KERNELS[key](
        inputs=[y, kr_in, vr_in, k_state, k_cw, v_state, v_cw, q_scale, rel_scale],
        template=[
            ("T", y.dtype),
            ("KCW", k_cw.dtype),
            ("VCW", v_cw.dtype),
            ("H", n_heads),
            ("KV", n_kv),
            ("D_REL", d_rel),
            ("USE_Y_KV", use_y_kv),
        ],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, n_heads, 1, 128),
            (1, n_kv, 1, 128),
            (1, n_kv, 1, 128),
            (1, 1, n_heads, d_rel),
            (1, 3, kv_channels),
            (1, 3, kv_channels),
        ],
        output_dtypes=[y.dtype, y.dtype, y.dtype, y.dtype, mx.float32, mx.float32],
    )
    return q_out, k_out, v_out, r_out, k_ns, v_ns


_SWA_CONV_PREP_BLOCK_SRC = r"""
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int YW = y_shape[2];
    if (row < H) {
        for (int t = 0; t < L; ++t) {
            int64_t src_b = int64_t(t) * YW + int64_t(row) * 128;
            float xv[4], ss = 0.0f;
            for (int i = 0; i < 4; ++i) {
                float a = float(y[src_b + lane * 4 + i]) * float(q_scale[row * 128 + lane * 4 + i]);
                xv[i] = a; ss += a * a;
            }
            ss = simd_sum(ss);
            float f = metal::min(QK_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
            int64_t dst_b = (int64_t(row) * L + t) * 128;
            for (int i = 0; i < 4; ++i) q_out[dst_b + lane * 4 + i] = static_cast<T>(xv[i] * f);
        }
    } else if (row < H + KV) {
        const int kh = row - H;
        const int C = KV * 128;
        float xm3[4], xm2[4], xm1[4], kw0[4], kw1[4], kw2[4], kw3[4];
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            xm3[i] = k_state[c]; xm2[i] = k_state[C + c]; xm1[i] = k_state[2 * C + c];
            int64_t kb = int64_t(c) * 4;
            kw0[i] = float(k_cw[kb]); kw1[i] = float(k_cw[kb + 1]);
            kw2[i] = float(k_cw[kb + 2]); kw3[i] = float(k_cw[kb + 3]);
        }
        for (int t = 0; t < L; ++t) {
            float cv[4], ss = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int c = kh * 128 + lane * 4 + i;
                float x0 = USE_Y_KV ? float(y[int64_t(t) * YW + K_OFF + c]) : float(k_raw[int64_t(t) * C + c]);
                float acc = kw0[i] * xm3[i] + kw1[i] * xm2[i] + kw2[i] * xm1[i] + kw3[i] * x0;
                float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
                cv[i] = r; ss += r * r;
                xm3[i] = xm2[i]; xm2[i] = xm1[i]; xm1[i] = x0;
            }
            ss = simd_sum(ss);
            float f = metal::min(QK_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
            int64_t dst_b = (int64_t(kh) * L + t) * 128;
            for (int i = 0; i < 4; ++i) k_out[dst_b + lane * 4 + i] = static_cast<T>(cv[i] * f);
        }
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            k_nstate[c] = xm3[i]; k_nstate[C + c] = xm2[i]; k_nstate[2 * C + c] = xm1[i];
        }
    } else if (row < H + 2 * KV) {
        const int kh = row - H - KV;
        const int C = KV * 128;
        float xm3[4], xm2[4], xm1[4], vw0[4], vw1[4], vw2[4], vw3[4];
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            xm3[i] = v_state[c]; xm2[i] = v_state[C + c]; xm1[i] = v_state[2 * C + c];
            int64_t vb = int64_t(c) * 4;
            vw0[i] = float(v_cw[vb]); vw1[i] = float(v_cw[vb + 1]);
            vw2[i] = float(v_cw[vb + 2]); vw3[i] = float(v_cw[vb + 3]);
        }
        for (int t = 0; t < L; ++t) {
            float cv[4], ss = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int c = kh * 128 + lane * 4 + i;
                float x0 = USE_Y_KV ? float(y[int64_t(t) * YW + V_OFF + c]) : float(v_raw[int64_t(t) * C + c]);
                float acc = vw0[i] * xm3[i] + vw1[i] * xm2[i] + vw2[i] * xm1[i] + vw3[i] * x0;
                float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
                cv[i] = r; ss += r * r;
                xm3[i] = xm2[i]; xm2[i] = xm1[i]; xm1[i] = x0;
            }
            ss = simd_sum(ss);
            float inv_rms = metal::rsqrt(ss / 128.0f + EPS);
            int64_t dst_b = (int64_t(kh) * L + t) * 128;
            for (int i = 0; i < 4; ++i) v_out[dst_b + lane * 4 + i] = static_cast<T>(cv[i] * inv_rms);
        }
        for (int i = 0; i < 4; ++i) {
            int c = kh * 128 + lane * 4 + i;
            v_nstate[c] = xm3[i]; v_nstate[C + c] = xm2[i]; v_nstate[2 * C + c] = xm1[i];
        }
    } else {
        const int h = row - H - 2 * KV;
        for (int t = 0; t < L; ++t) {
            float a = 0.0f;
            if (lane < D_REL) {
                a = float(y[int64_t(t) * YW + R_OFF + h * D_REL + lane]) * float(rel_scale[h * D_REL + lane]);
            }
            float ss = simd_sum(a * a);
            float f = metal::min(REL_CLIP / (metal::sqrt(ss) + 1e-6f), 1.0f);
            if (lane < D_REL) {
                r_out[(int64_t(t) * H + h) * D_REL + lane] = static_cast<T>(a * f);
            }
        }
    }
"""


def swa_sconv_attn_prep_block(
    y: mx.array,
    k_raw: Optional[mx.array],
    v_raw: Optional[mx.array],
    k_state: mx.array,
    k_cw: mx.array,
    v_state: mx.array,
    v_cw: mx.array,
    q_scale: mx.array,
    rel_scale: mx.array,
    o_r: int,
    n_heads: int,
    n_kv: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
    o_k: int = 0,
    o_v: int = 0,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused multi-token (B=1, L<=16) SWA k/v 4-tap short-conv + Q/K/V/R clip/RMSNorm/transpose."""
    length = y.shape[1]
    use_y_kv = k_raw is None or v_raw is None
    key = (
        "swa_conv_prep_block",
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
            _SWA_CONV_PREP_BLOCK_SRC.replace("QK_CLIP", f"{qk_clip:.9e}f")
            .replace("REL_CLIP", f"{rel_clip:.9e}f")
            .replace("EPS", f"{eps:.9e}f")
            .replace("CONV_SCALE", f"{math.sqrt(5):.9e}f")
            .replace("R_OFF", str(o_r))
            .replace("K_OFF", str(o_k))
            .replace("V_OFF", str(o_v))
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_swa_conv_prep_block",
            input_names=[
                "y",
                "k_raw",
                "v_raw",
                "k_state",
                "k_cw",
                "v_state",
                "v_cw",
                "q_scale",
                "rel_scale",
            ],
            output_names=["q_out", "k_out", "v_out", "r_out", "k_nstate", "v_nstate"],
            source=src,
        )
    kv_channels = n_kv * 128
    rows = n_heads + 2 * n_kv + n_heads
    dummy = _dummy_sink(y.dtype) if use_y_kv else None
    kr_in = dummy if k_raw is None else k_raw
    vr_in = dummy if v_raw is None else v_raw
    q_out, k_out, v_out, r_out, k_ns, v_ns = _KERNELS[key](
        inputs=[y, kr_in, vr_in, k_state, k_cw, v_state, v_cw, q_scale, rel_scale],
        template=[
            ("T", y.dtype),
            ("KCW", k_cw.dtype),
            ("VCW", v_cw.dtype),
            ("H", n_heads),
            ("KV", n_kv),
            ("D_REL", d_rel),
            ("L", length),
            ("USE_Y_KV", use_y_kv),
        ],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (1, n_heads, length, 128),
            (1, n_kv, length, 128),
            (1, n_kv, length, 128),
            (1, length, n_heads, d_rel),
            (1, 3, kv_channels),
            (1, 3, kv_channels),
        ],
        output_dtypes=[y.dtype, y.dtype, y.dtype, y.dtype, mx.float32, mx.float32],
    )
    return q_out, k_out, v_out, r_out, k_ns, v_ns


_PASS2_GATED_SRC = r"""
    const int row = threadgroup_position_in_grid.x;
    const int d = thread_position_in_threadgroup.x;
    const int parts = meta[1], L = meta[2];
    const int l = row % L, h = (row / L) % NH, b = row / (L * NH);
    const device T* yr = y + (int64_t(b) * L + l) * YW;
    const device float* m = maxs + row * parts;
    const device float* s = sums + row * parts;
    float sink = (O_SINK >= 0) ? float(yr[O_SINK + h]) : sinks[row];
    float M = sink;
    for (int k = 0; k < parts; k++) M = max(M, m[k]);
    float denom = fast::exp(sink - M), acc = 0;
    for (int k = 0; k < parts; k++) {
        float w = (m[k] == -INFINITY) ? 0.0f : fast::exp(m[k] - M);
        denom += w * s[k];
        acc += w * partials[(int64_t(row) * parts + k) * 128 + d];
    }
    float a = float(static_cast<T>(acc / denom));
    float g = float(yr[O_GATE + h * 128 + d]);
    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    float sg = g < 0 ? 1.0f - sy : sy;
    out[((int64_t(b) * L + l) * NH + h) * 128 + d] = static_cast<T>(a * sg);
"""


def _get_decode_kernels():
    if "ring_p1" not in _KERNELS:
        scale_str = f"{128 ** -0.5:.9e}f"
        _KERNELS["ring_p1"] = mx.fast.metal_kernel(
            name="inkling_turbo_ring_p1",
            input_names=["queries", "k", "v", "r", "rel_table", "meta"],
            output_names=["partials", "sums", "maxs"],
            source=_RING_PASS1_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
        _KERNELS["full_p1"] = mx.fast.metal_kernel(
            name="inkling_turbo_full_p1",
            input_names=["queries", "k", "v", "r", "rel_table", "meta"],
            output_names=["partials", "sums", "maxs"],
            source=_FULL_PASS1_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
        _KERNELS["p2_gated"] = mx.fast.metal_kernel(
            name="inkling_turbo_p2_gated",
            input_names=["partials", "sums", "maxs", "sinks", "y", "meta"],
            output_names=["out"],
            source=_PASS2_GATED_SRC,
        )
    return _KERNELS["ring_p1"], _KERNELS["full_p1"], _KERNELS["p2_gated"]


def ring_decode_attention_gated(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    n: int,
    oldest: int,
    window: int,
    r: mx.array,
    rel_table: mx.array,
    sinks: mx.array,
    y: mx.array,
    o_gate: int,
    blocks: int = 8,
) -> mx.array:
    """Single-token SWA ring decode with on-the-fly d_rel bias, sink, and output gate."""
    b, h, _, d = q.shape
    kv = keys.shape[1]
    g = h // kv
    ring_p1, _, p2 = _get_decode_kernels()
    blocks = max(1, min(blocks, n))
    parts = blocks * g
    full = int(n >= window)
    meta = mx.array([n, parts, oldest if full else 0, full], mx.int32)
    partials, sums, maxs = ring_p1(
        inputs=[q.reshape(b * h, d), keys, values, r, rel_table, meta],
        template=[
            ("T", q.dtype),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("W", window),
            ("D_REL", rel_table.shape[1]),
        ],
        grid=(kv * 32, b * g, blocks),
        threadgroup=(32, g, 1),
        output_shapes=[(b * h, parts, d), (b * h, parts), (b * h, parts)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    meta2 = mx.array([n, parts, 1], mx.int32)
    return p2(
        inputs=[
            partials,
            sums,
            maxs,
            mx.contiguous(sinks.reshape(b * h).astype(mx.float32)),
            y,
            meta2,
        ],
        template=[("T", q.dtype), ("NH", h), ("YW", y.shape[-1]), ("O_GATE", o_gate), ("O_SINK", -1)],
        grid=(b * h * d, 1, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[(b, 1, h * d)],
        output_dtypes=[q.dtype],
    )[0]


_RING_1PASS_GATED_SRC = r"""
    constexpr int NSG = 4;
    const int n = meta[0], oldest = meta[1], full = meta[2];
    const int h = threadgroup_position_in_grid.x;
    const int batch = threadgroup_position_in_grid.y;
    const int simd_lid = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int kv_head = h / G;
    const int chunk = (n + NSG - 1) / NSG;
    const int s0 = sg * chunk, s1 = min(n, s0 + chunk);
    const int64_t ks = k_strides[2], vs = v_strides[2];
    const device T* kp = k + int64_t(batch) * k_strides[0] + kv_head * k_strides[1] + int64_t(s0) * ks + simd_lid * 4;
    const device T* vp = v + int64_t(batch) * v_strides[0] + kv_head * v_strides[1] + int64_t(s0) * vs + simd_lid * 4;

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
        kp += ks; vp += vs;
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
    const device T* yr = y + int64_t(batch) * y_shape[2];
    float sink = (O_SINK >= 0) ? float(yr[O_SINK + h]) : float(sinks[head_idx]);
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
    float g = float(yr[O_GATE + h * 128 + d]);
    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    float sg_val = g < 0.0f ? 1.0f - sy : sy;
    out[head_idx * 128 + d] = static_cast<T>(a * sg_val);
"""

_FULL_1PASS_GATED_SRC = r"""
    constexpr int NSG = 4;
    const int n = meta[0];
    const int h = threadgroup_position_in_grid.x;
    const int batch = threadgroup_position_in_grid.y;
    const int simd_lid = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int kv_head = h / G;
    const int chunk = (n + NSG - 1) / NSG;
    const int s0 = sg * chunk, s1 = min(n, s0 + chunk);
    const int64_t ks = k_strides[2], vs = v_strides[2];
    const device T* kp = k + int64_t(batch) * k_strides[0] + kv_head * k_strides[1] + int64_t(s0) * ks + simd_lid * 4;
    const device T* vp = v + int64_t(batch) * v_strides[0] + kv_head * v_strides[1] + int64_t(s0) * vs + simd_lid * 4;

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
        kp += ks; vp += vs;
        float score = 0.0f;
        for (int i = 0; i < 4; i++) score += qv[i] * kr[i];
        score = simd_sum(score);
        const int dist = (n - 1) - t;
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
    const device T* yr = y + int64_t(batch) * y_shape[2];
    float sink = (O_SINK >= 0) ? float(yr[O_SINK + h]) : float(sinks[head_idx]);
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
    float g = float(yr[O_GATE + h * 128 + d]);
    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    float sg_val = g < 0.0f ? 1.0f - sy : sy;
    out[head_idx * 128 + d] = static_cast<T>(a * sg_val);
"""


_RING_VERIFY_GATED_SRC = r"""
    constexpr int NSG = 4;
    const int n = meta[0], oldest = meta[1], full = meta[2], L = meta[3], prev_start = meta[4];
    const int h = threadgroup_position_in_grid.x;
    const int l = threadgroup_position_in_grid.y;
    const int simd_lid = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int kv_head = h / G;
    const int q_c = n - L + l;
    const int chunk = (n + NSG - 1) / NSG;
    const int s0 = sg * chunk, s1 = min(n, s0 + chunk);
    const int64_t ks = k_strides[2], vs = v_strides[2];
    const device T* kp = k + kv_head * k_strides[1] + int64_t(s0) * ks + simd_lid * 4;
    const device T* vp = v + kv_head * v_strides[1] + int64_t(s0) * vs + simd_lid * 4;

    float qv[4];
    for (int i = 0; i < 4; i++) {
        qv[i] = SCALE * float(queries[(h * L + l) * 128 + simd_lid * 4 + i]);
    }
    float rq = simd_lid < D_REL ? float(r[(int64_t(l) * H + h) * D_REL + simd_lid]) : 0.0f;

    float mx_loc = -INFINITY, se_loc = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = s0; t < s1; t++) {
        float kr[4], vr[4];
        for (int i = 0; i < 4; i++) { kr[i] = float(kp[i]); vr[i] = float(vp[i]); }
        kp += ks; vp += vs;
        const int c = full ? (t - oldest + W) % W : t;
        if (c <= q_c) {
            float score = 0.0f;
            for (int i = 0; i < 4; i++) score += qv[i] * kr[i];
            score = simd_sum(score);
            const int dist = q_c - c;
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
    }

    if (sg == 0 && prev_start < L) {
        const int j0 = max(l + 1, prev_start);
        for (int j = j0; j < L; j++) {
            const int64_t base_idx = (int64_t(kv_head) * L + j) * 128 + simd_lid * 4;
            float kr[4], vr[4];
            for (int i = 0; i < 4; i++) {
                kr[i] = float(prev_k[base_idx + i]);
                vr[i] = float(prev_v[base_idx + i]);
            }
            float score = 0.0f;
            for (int i = 0; i < 4; i++) score += qv[i] * kr[i];
            score = simd_sum(score);
            const int dist = W - (j - l);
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
    }

    threadgroup float tg_o[NSG][128];
    threadgroup float tg_m[NSG];
    threadgroup float tg_s[NSG];
    for (int i = 0; i < 4; i++) tg_o[sg][simd_lid * 4 + i] = o[i];
    if (simd_lid == 0) { tg_m[sg] = mx_loc; tg_s[sg] = se_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int d = sg * 32 + simd_lid;
    const device T* yr = y + int64_t(l) * y_shape[2];
    float sink = (O_SINK >= 0) ? float(yr[O_SINK + h]) : float(sinks[h * L + l]);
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
    float g = float(yr[O_GATE + h * 128 + d]);
    float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    float sg_val = g < 0.0f ? 1.0f - sy : sy;
    out[(int64_t(l) * H + h) * 128 + d] = static_cast<T>(a * sg_val);
"""


_RING_VERIFY_RO_GATED_SRC = r"""
    constexpr int NSG = 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const int n_hist = meta[0], oldest = meta[1], full = meta[2], L = meta[3];
    const int h = threadgroup_position_in_grid.x;
    const int l = threadgroup_position_in_grid.y;
    const int simd_lid = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int kv_head = h / G;
    const int q_pos = n_hist + l;
    const int chunk = (n_hist + NSG - 1) / NSG;
    const int s0 = sg * chunk, s1 = min(n_hist, s0 + chunk);
    const int64_t ks = k_strides[2], vs = v_strides[2];
    const device T* kp = k + kv_head * k_strides[1] + int64_t(s0) * ks + simd_lid * 4;
    const device T* vp = v + kv_head * v_strides[1] + int64_t(s0) * vs + simd_lid * 4;

    float qv[4];
    for (int i = 0; i < 4; i++) {
        qv[i] = SCALE * float(queries[(h * L + l) * 128 + simd_lid * 4 + i]);
    }
    float rq = simd_lid < D_REL ? float(r[(int64_t(l) * H + h) * D_REL + simd_lid]) : 0.0f;

    float mx_loc = -INFINITY, se_loc = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = s0; t < s1; t++) {
        int c = full ? (t - oldest) : t;
        if (c < 0) c += W;
        const int dist = q_pos - c;
        if (dist < W) {
            float kr[4], vr[4];
            for (int i = 0; i < 4; i++) { kr[i] = float(kp[i]); vr[i] = float(vp[i]); }
            float score = simd_sum(qv[0] * kr[0] + qv[1] * kr[1] + qv[2] * kr[2] + qv[3] * kr[3]);
            if (dist < REL) {
                float b = simd_sum(simd_lid < D_REL ? rq * float(rel_table[dist * D_REL + simd_lid]) : 0.0f);
                score += float(static_cast<T>(b));
            }
            score *= LOG2E;
            float new_max = max(mx_loc, score);
            float factor = fast::exp2(mx_loc - new_max);
            float e = fast::exp2(score - new_max);
            mx_loc = new_max;
            se_loc = se_loc * factor + e;
            for (int i = 0; i < 4; i++) o[i] = o[i] * factor + e * vr[i];
        }
        kp += ks; vp += vs;
    }

    if (sg == 0) {
        const int64_t nks = new_k_strides[2], nvs = new_v_strides[2];
        const device T* nkp = new_k + kv_head * new_k_strides[1] + simd_lid * 4;
        const device T* nvp = new_v + kv_head * new_v_strides[1] + simd_lid * 4;
        for (int j = 0; j <= l; j++) {
            float kr[4], vr[4];
            for (int i = 0; i < 4; i++) { kr[i] = float(nkp[i]); vr[i] = float(nvp[i]); }
            nkp += nks; nvp += nvs;
            float score = simd_sum(qv[0] * kr[0] + qv[1] * kr[1] + qv[2] * kr[2] + qv[3] * kr[3]);
            const int dist = l - j;
            if (dist < REL) {
                float b = simd_sum(simd_lid < D_REL ? rq * float(rel_table[dist * D_REL + simd_lid]) : 0.0f);
                score += float(static_cast<T>(b));
            }
            score *= LOG2E;
            float new_max = max(mx_loc, score);
            float factor = fast::exp2(mx_loc - new_max);
            float e = fast::exp2(score - new_max);
            mx_loc = new_max;
            se_loc = se_loc * factor + e;
            for (int i = 0; i < 4; i++) o[i] = o[i] * factor + e * vr[i];
        }
    }

    threadgroup float tg_o[NSG][128];
    threadgroup float tg_m[NSG];
    threadgroup float tg_s[NSG];
    for (int i = 0; i < 4; i++) tg_o[sg][simd_lid * 4 + i] = o[i];
    if (simd_lid == 0) { tg_m[sg] = mx_loc; tg_s[sg] = se_loc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4) {
        const int d = sg * 32 + simd_lid;
        const device T* yr = y + int64_t(l) * y_shape[2];
        float sink = ((O_SINK >= 0) ? float(yr[O_SINK + h]) : float(sinks[h * L + l])) * LOG2E;
        float M = sink;
        for (int p = 0; p < NSG; p++) M = max(M, tg_m[p]);
        float denom = fast::exp2(sink - M);
        float acc = 0.0f;
        for (int p = 0; p < NSG; p++) {
            float w = (tg_m[p] == -INFINITY) ? 0.0f : fast::exp2(tg_m[p] - M);
            denom += w * tg_s[p];
            acc += w * tg_o[p][d];
        }
        float a = float(static_cast<T>(acc / denom));
        float g = float(yr[O_GATE + h * 128 + d]);
        float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
        float sg_val = g < 0.0f ? 1.0f - sy : sy;
        out[(int64_t(l) * H + h) * 128 + d] = static_cast<T>(a * sg_val);
    }
"""


def _get_1pass_kernels():
    if "ring_1pass" not in _KERNELS:
        scale_str = f"{128 ** -0.5:.9e}f"
        _KERNELS["ring_1pass"] = mx.fast.metal_kernel(
            name="inkling_turbo_ring_1pass_gated",
            input_names=["queries", "k", "v", "r", "rel_table", "sinks", "y", "meta"],
            output_names=["out"],
            source=_RING_1PASS_GATED_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
        _KERNELS["full_1pass"] = mx.fast.metal_kernel(
            name="inkling_turbo_full_1pass_gated",
            input_names=["queries", "k", "v", "r", "rel_table", "sinks", "y", "meta"],
            output_names=["out"],
            source=_FULL_1PASS_GATED_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
        _KERNELS["ring_verify"] = mx.fast.metal_kernel(
            name="inkling_turbo_ring_verify_gated",
            input_names=["queries", "k", "v", "prev_k", "prev_v", "r", "rel_table", "sinks", "y", "meta"],
            output_names=["out"],
            source=_RING_VERIFY_GATED_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
        _KERNELS["ring_verify_ro"] = mx.fast.metal_kernel(
            name="inkling_turbo_ring_verify_ro_gated",
            input_names=["queries", "k", "v", "new_k", "new_v", "r", "rel_table", "sinks", "y", "meta"],
            output_names=["out"],
            source=_RING_VERIFY_RO_GATED_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
    return _KERNELS["ring_1pass"], _KERNELS["full_1pass"]


def ring_verify_ro_attention_gated(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    new_keys: mx.array,
    new_values: mx.array,
    n_hist: int,
    oldest_hist: int,
    window: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int = -1,
    sinks: Optional[mx.array] = None,
    meta: Optional[mx.array] = None,
) -> mx.array:
    """Read-only SWA ring verify kernel (L <= 16, B=1) with NSG=8, exp2, and zero CoW."""
    b, h, length, d = q.shape
    assert b == 1
    kv = keys.shape[1]
    g = h // kv
    _get_1pass_kernels()
    kern = _KERNELS["ring_verify_ro"]
    full = int(n_hist >= window)
    if meta is None:
        meta = mx.array([n_hist, oldest_hist if full else 0, full, length], mx.int32)
    dummy = _dummy_sink(q.dtype)
    sinks_in = (
        dummy
        if o_sink >= 0 or sinks is None
        else mx.contiguous(sinks.reshape(h * length).astype(mx.float32))
    )
    return kern(
        inputs=[mx.contiguous(q.reshape(h, length, d)), keys, values, new_keys, new_values, r, rel_table, sinks_in, y, meta],
        template=[
            ("T", q.dtype),
            ("H", h),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("W", window),
            ("D_REL", rel_table.shape[1]),
            ("O_GATE", o_gate),
            ("O_SINK", int(o_sink)),
        ],
        grid=(h * 32, length * 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(1, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]


def ring_verify_attention_gated(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    n: int,
    oldest: int,
    window: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int = -1,
    sinks: Optional[mx.array] = None,
    meta: Optional[mx.array] = None,
    prev_keys: Optional[mx.array] = None,
    prev_values: Optional[mx.array] = None,
    prev_start: Optional[int] = None,
) -> mx.array:
    """Multi-token (1 <= L <= 16, B=1) SWA ring verify kernel with fused gate & sink."""
    b, h, length, d = q.shape
    assert b == 1
    kv = keys.shape[1]
    g = h // kv
    _get_1pass_kernels()
    kern = _KERNELS["ring_verify"]
    full = int(n >= window)
    pstart = length if (prev_keys is None or prev_values is None or prev_start is None) else int(prev_start)
    if meta is None:
        meta = mx.array([n, oldest if full else 0, full, length, pstart], mx.int32)
    dummy = _dummy_sink(q.dtype)
    pk_in = dummy if pstart >= length else prev_keys
    pv_in = dummy if pstart >= length else prev_values
    sinks_in = (
        dummy
        if o_sink >= 0 or sinks is None
        else mx.contiguous(sinks.reshape(h * length).astype(mx.float32))
    )
    return kern(
        inputs=[mx.contiguous(q.reshape(h, length, d)), keys, values, pk_in, pv_in, r, rel_table, sinks_in, y, meta],
        template=[
            ("T", q.dtype),
            ("H", h),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("W", window),
            ("D_REL", rel_table.shape[1]),
            ("O_GATE", o_gate),
            ("O_SINK", int(o_sink)),
        ],
        grid=(h * 32, length * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]


def ring_decode_attention_1pass_gated(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    n: int,
    oldest: int,
    window: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int = -1,
    sinks: Optional[mx.array] = None,
    meta: Optional[mx.array] = None,
) -> mx.array:
    """Single-pass 1-token SWA ring decode (24x128 threads) with fused gate & sink."""
    b, h, _, d = q.shape
    kv = keys.shape[1]
    g = h // kv
    kern, _ = _get_1pass_kernels()
    full = int(n >= window)
    if meta is None:
        meta = mx.array([n, oldest if full else 0, full], mx.int32)
    sinks_in = (
        _dummy_sink(q.dtype)
        if o_sink >= 0 or sinks is None
        else mx.contiguous(sinks.reshape(b * h).astype(mx.float32))
    )
    return kern(
        inputs=[q.reshape(b * h, d), keys, values, r, rel_table, sinks_in, y, meta],
        template=[
            ("T", q.dtype),
            ("H", h),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("W", window),
            ("D_REL", rel_table.shape[1]),
            ("O_GATE", o_gate),
            ("O_SINK", int(o_sink)),
        ],
        grid=(h * 32, b * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(b, 1, h * d)],
        output_dtypes=[q.dtype],
    )[0]


def full_decode_attention_1pass_gated(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    n: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int = -1,
    sinks: Optional[mx.array] = None,
    meta: Optional[mx.array] = None,
) -> mx.array:
    """Single-pass 1-token Global decode (n <= 512) with fused gate & sink."""
    b, h, _, d = q.shape
    kv = keys.shape[1]
    g = h // kv
    _, kern = _get_1pass_kernels()
    if meta is None:
        meta = mx.array([n], mx.int32)
    sinks_in = (
        _dummy_sink(q.dtype)
        if o_sink >= 0 or sinks is None
        else mx.contiguous(sinks.reshape(b * h).astype(mx.float32))
    )
    return kern(
        inputs=[q.reshape(b * h, d), keys, values, r, rel_table, sinks_in, y, meta],
        template=[
            ("T", q.dtype),
            ("H", h),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("D_REL", rel_table.shape[1]),
            ("O_GATE", o_gate),
            ("O_SINK", int(o_sink)),
        ],
        grid=(h * 32, b * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(b, 1, h * d)],
        output_dtypes=[q.dtype],
    )[0]


def full_decode_attention_gated(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    n: int,
    r: mx.array,
    rel_table: mx.array,
    sinks: Optional[mx.array],
    y: mx.array,
    o_gate: int,
    o_sink: Optional[int] = None,
    meta: Optional[mx.array] = None,
) -> mx.array:
    """Split-K flash decode (L <= 8) over BF16/FP16 Global SinkKVCache."""
    b, h, length, d = q.shape
    kv = keys.shape[1]
    g = h // kv
    _, full_p1, p2 = _get_decode_kernels()
    blocks = (
        max(1, min(16, (n + 511) // 512))
        if length > 1
        else max(1, min(32, (n + 511) // 512))
    )
    parts = blocks * g
    if meta is None:
        meta = mx.array([n, parts, length], mx.int32)
    partials, sums, maxs = full_p1(
        inputs=[mx.contiguous(q.reshape(b * h, length, d)), keys, values, r, rel_table, meta],
        template=[
            ("T", q.dtype),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("D_REL", rel_table.shape[1]),
        ],
        grid=(kv * 32, b * g * length, blocks),
        threadgroup=(32, g * length, 1),
        output_shapes=[(b * h * length, parts, d), (b * h * length, parts), (b * h * length, parts)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    o_sink_val = -1 if o_sink is None else int(o_sink)
    sinks_in = (
        _dummy_sink(q.dtype)
        if o_sink_val >= 0 or sinks is None
        else mx.contiguous(sinks.reshape(b * h * length).astype(mx.float32))
    )
    return p2(
        inputs=[partials, sums, maxs, sinks_in, y, meta],
        template=[
            ("T", q.dtype),
            ("NH", h),
            ("YW", y.shape[-1]),
            ("O_GATE", o_gate),
            ("O_SINK", o_sink_val),
        ],
        grid=(b * h * length * d, 1, 1),
        threadgroup=(d, 1, 1),
        output_shapes=[(b, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]


# ------------------------------------------------------------------ NAX Flash Band Attention
_BQ, _BK, _WM, _WN = 64, 32, 4, 1


def _inline_mlx_header(rel: str, seen: set[str]) -> str:
    root = pathlib.Path(mlx.__path__[0]) / "include"
    if rel in seen:
        return ""
    seen.add(rel)
    out = []
    for line in (root / rel).read_text().splitlines():
        m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
        if m:
            out.append(_inline_mlx_header(m.group(1), seen))
        elif line.strip() != "#pragma once":
            out.append(line)
    return "\n".join(out)


_NAX_SOURCE = r"""
  const int qL = meta[0], kL = meta[1], gqa = meta[2];
  const int NK = (kL + BK - 1) / BK;
  const int NQ_aligned = qL / BQ, NK_aligned = kL / BK;
  const int qL_rem = qL - NQ_aligned * BQ, kL_rem = kL - NK_aligned * BK;
  const int qL_off = kL - qL;
  const int H = Q_shape[1];

  uint simd_lane_id = thread_index_in_simdgroup;
  uint simd_group_id = simdgroup_index_in_threadgroup;
  uint3 tid = threadgroup_position_in_grid;
  ulong3 tidl{tid.x, tid.y, tid.z};

  const int64_t q_s0 = Q_strides[0], q_s1 = Q_strides[1], q_s2 = Q_strides[2];
  const int64_t k_s0 = K_strides[0], k_s1 = K_strides[1], k_s2 = K_strides[2];
  const int64_t v_s0 = V_strides[0], v_s1 = V_strides[1], v_s2 = V_strides[2];
  const int64_t o_s2 = BD, o_s1 = int64_t(qL) * BD, o_s0 = int64_t(H) * qL * BD;

  const device T* Qp = Q + tidl.z * q_s0 + tidl.y * q_s1 + tidl.x * BQ * q_s2;
  ulong kv_head = int(tid.y) / gqa;
  const device T* Kp = K + tidl.z * k_s0 + kv_head * k_s1;
  const device T* Vp = V + tidl.z * v_s0 + kv_head * v_s1;
  device T* Op = O + tidl.z * o_s0 + tidl.y * o_s1 + tidl.x * BQ * o_s2;
  const device T* biasp = bias + (int64_t(tid.z) * H + tid.y) * int64_t(qL) * REL;
  const device T* sinkp = sinks + (int64_t(tid.z) * H + tid.y) * int64_t(qL);

  const float scale2 = 0.08838834764831845f * 1.44269504089f;
  constexpr short kU = 16;
  constexpr int kNWarps = WM * WN;
  constexpr int TQ = BQ / (kNWarps * kU);
  constexpr int TD = BD / kU;
  constexpr int TV = BD / kU;
  constexpr short TK = BK / kU;
  static_assert(TQ == 1, "TQ");

  using otile_t = NAXTile<float, TQ, TV>;
  otile_t Otile;
  Otile.clear();

  const short tm = kU * TQ * simd_group_id;
  Qp += tm * int(q_s2);
  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  metal::vec<float, kRowsPT> max_score;
  metal::vec<float, kRowsPT> sum_score{0};
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    const int r = int(tid.x) * BQ + tm + i * otile_t::kFragRowsJump + sm;
    max_score[i] = r < qL ? M_LOG2E_F * float(sinkp[r]) : 0.0f;
    sum_score[i] = 1;
  }

  int q_max = (tid.x + 1) * BQ + qL_off;
  int kb_lim = min(NK, (q_max + BK - 1) / BK);
  int q_min = max(0, int(tid.x) * BQ + qL_off);
  int kb_min_causal = q_min / BK;
  int kb_min_band = max(0, (q_min - REL + 1) / BK);
  int kb_first = SLIDING > 0 ? max(0, (q_min - SLIDING + 1) / BK) : 0;
  Kp += kb_first * BK * int(k_s2);
  Vp += kb_first * BK * int(v_s2);

  const bool is_last_q = int(tid.x) == NQ_aligned;
  const short lim_rows_q = qL_rem - tm;
  const short lim_rows_k = kL_rem;

  for (int kb = kb_first; kb < kb_lim; kb++) {
    const int is_last_k = (kb == NK_aligned);
    using stile_t = NAXTile<float, TQ, TK>;
    stile_t Stile;
    Stile.clear();

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
#pragma clang loop unroll_count(4)
        for (short id = 0; id < TD; id++) {
          NAXTile<T, 1, 1> Qtile;
          NAXTile<T, 2, 1> Ktile;
          const int Q_load_off = iq * kU * int(q_s2) + id * kU;
          const int K_load_off = ik * kU * int(k_s2) + id * kU;
          if (!ALIGN_Q && is_last_q) Qtile.load_rows(Qp + Q_load_off, int(q_s2), lim_rows_q - iq * kU);
          else Qtile.load(Qp + Q_load_off, int(q_s2));
          if (!ALIGN_K && is_last_k) Ktile.load_rows(Kp + K_load_off, int(k_s2), lim_rows_k - ik * kU);
          else Ktile.load(Kp + K_load_off, int(k_s2));
          stile_t::NAXFrag_t::mma(Stile.frag_at(iq, ik), Stile.frag_at(iq, ik + 1), Qtile.frag_at(0, 0),
                                  metal::false_type{}, Ktile.frag_at(0, 0), Ktile.frag_at(1, 0), metal::true_type{});
        }
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ii++) Stile.elems()[ii] *= scale2;

    constexpr auto neg_inf = Limits<float>::finite_min;
    if (!ALIGN_K && is_last_k) {
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          const short col_pos = ik * kU + sn;
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < kL_rem) ? fg[loc] : neg_inf;
            }
          }
        }
      }
    }

    if (kb >= kb_min_band) {
      const int base_row = int(tid.x) * BQ + tm;
      const int base_col = kb * BK;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const int r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const int c = base_col + ik * kU + jj + sn;
              const int dist = r + qL_off - c;
              const auto loc = ii * stile_t::kFragThrCols + jj;
              if (dist < 0 || (SLIDING > 0 && dist >= SLIDING)) {
                fg[loc] = neg_inf;
              } else if (dist < REL && r < qL) {
                fg[loc] += M_LOG2E_F * float(biasp[int64_t(r) * REL + dist]);
              }
            }
          }
        }
      }
    } else if (kb >= kb_min_causal) {
      const int base_row = int(tid.x) * BQ + qL_off + tm;
      const int base_col = kb * BK;
      STEEL_PRAGMA_UNROLL
      for (short iq = 0; iq < TQ; iq++) {
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          thread auto& fg = Stile.frag_at(iq, ik);
          STEEL_PRAGMA_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ii++) {
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; jj++) {
              const auto r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const auto c = base_col + ik * kU + jj + sn;
              const auto loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = (r < c) ? neg_inf : fg[loc];
            }
          }
        }
      }
    }

    metal::vec<float, kRowsPT> new_max;
    metal::vec<float, kRowsPT> factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) new_max[i] = max_score[i];
    Stile.template row_reduce<BandMaxOp>(new_max);
    Stile.template row_bin_op<BandExpSubOp>(new_max);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      factor[i] = fast::exp2(max_score[i] - new_max[i]);
      max_score[i] = new_max[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kRowsPT; ++i) sum_score[i] = sum_score[i] * factor[i];
    Stile.template row_reduce<BandSumOp>(sum_score);
    Otile.template row_bin_op<BandMulOp>(factor);
    simdgroup_barrier(mem_flags::mem_none);

    STEEL_PRAGMA_UNROLL
    for (short iq = 0; iq < TQ; iq++) {
      STEEL_PRAGMA_UNROLL
      for (short id = 0; id < TV; id += 2) {
        if (BD == 128 && id == 4) threadgroup_barrier(mem_flags::mem_none);
        STEEL_PRAGMA_UNROLL
        for (short ik = 0; ik < TK; ik++) {
          NAXTile<T, 1, 2> Vtile;
          const int V_load_off = ik * kU * int(v_s2) + id * kU;
          if (!ALIGN_K && is_last_k) Vtile.load_rows(Vp + V_load_off, int(v_s2), lim_rows_k - ik * kU);
          else Vtile.load(Vp + V_load_off, int(v_s2));
          otile_t::NAXFrag_t::mma(Otile.frag_at(iq, id), Otile.frag_at(iq, id + 1), Stile.frag_at(iq, ik),
                                  metal::false_type{}, Vtile.frag_at(0, 0), Vtile.frag_at(0, 1), metal::false_type{});
        }
      }
    }
    Kp += BK * int(k_s2);
    Vp += BK * int(v_s2);
  }

  threadgroup_barrier(mem_flags::mem_none);
  metal::vec<float, kRowsPT> rcp;
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kRowsPT; ++i) rcp[i] = 1.f / sum_score[i];
  Otile.template row_bin_op<BandMulOp>(rcp);

  Op += tm * int(o_s2);
  if (!ALIGN_Q && is_last_q) {
    if (lim_rows_q <= 0) return;
    Otile.store_rows(Op, int(o_s2), lim_rows_q);
  } else {
    Otile.store(Op, int(o_s2));
  }
"""


def _get_nax_kernel() -> mx.fast.metal_kernel:
    if "nax" not in _KERNELS:
        header = (
            _inline_mlx_header("mlx/backend/metal/kernels/steel/attn/nax.h", set())
            + r"""
using namespace mlx::steel;
struct BandMaxOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return metal::max(x, y); } };
struct BandSumOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x + y; } };
struct BandMulOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return x * y; } };
struct BandExpSubOp { template <typename T> METAL_FUNC static constexpr T apply(T x, T y) { return fast::exp2(x - y); } };
"""
        )
        _KERNELS["nax"] = mx.fast.metal_kernel(
            name="inkling_turbo_band_attention_nax",
            input_names=["Q", "K", "V", "bias", "sinks", "meta"],
            output_names=["O"],
            header=header,
            source=_NAX_SOURCE,
            ensure_row_contiguous=False,
        )
    return _KERNELS["nax"]


def band_attention_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel_logits: mx.array,
    sinks: mx.array,
    rel_extent: int,
    sliding: int = 0,
) -> mx.array:
    """NAX Flash Attention with in-band relative bias and per-query zero sink."""
    b, h, ql, d = q.shape
    kl = k.shape[2]
    assert d == 128 and rel_logits.shape[-1] == rel_extent
    meta = mx.array([ql, kl, h // k.shape[1]], mx.int32)
    nq = (ql + _BQ - 1) // _BQ
    return _get_nax_kernel()(
        inputs=[
            mx.contiguous(q),
            k,
            v,
            mx.contiguous(rel_logits.astype(q.dtype)),
            mx.contiguous(sinks.astype(q.dtype)),
            meta,
        ],
        template=[
            ("T", q.dtype),
            ("BQ", _BQ),
            ("BK", _BK),
            ("BD", d),
            ("WM", _WM),
            ("WN", _WN),
            ("REL", rel_extent),
            ("SLIDING", int(sliding)),
            ("ALIGN_Q", ql % _BQ == 0),
            ("ALIGN_K", kl % _BK == 0),
        ],
        grid=(nq * 32, h * _WM, b * _WN),
        threadgroup=(32, _WM, _WN),
        output_shapes=[(b, h, ql, d)],
        output_dtypes=[q.dtype],
    )[0]


def nax_available() -> bool:
    if "nax_ok" not in _KERNELS:
        try:
            q = mx.zeros((1, 2, 64, 128), mx.bfloat16)
            k = mx.zeros((1, 1, 64, 128), mx.bfloat16)
            out = band_attention_nax(
                q,
                k,
                k,
                mx.zeros((1, 2, 64, 16), mx.bfloat16),
                mx.zeros((1, 2, 64), mx.bfloat16),
                16,
                0,
            )
            mx.eval(out)
            _KERNELS["nax_ok"] = True
            _KERNELS["nax_error"] = None
        except Exception as exc:
            _KERNELS["nax_ok"] = False
            _KERNELS["nax_error"] = f"{type(exc).__name__}: {exc}"
    return bool(_KERNELS["nax_ok"]) and mx.default_device() == mx.gpu


def nax_probe_status() -> dict[str, Any]:
    """Return cached Metal 4 NAX probe result and any fallback diagnostic message."""
    ok = nax_available()
    return {
        "nax_available": ok,
        "mlx_version": getattr(mx, "__version__", "unknown"),
        "error": _KERNELS.get("nax_error"),
    }
