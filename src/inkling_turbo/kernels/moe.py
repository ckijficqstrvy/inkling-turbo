"""Fused Metal kernels for MoE routing, softcapped SwiGLU, and route combination."""

from __future__ import annotations

import math
from typing import Any, Optional

import mlx.core as mx

_KERNELS: dict[Any, mx.fast.metal_kernel] = {}

_ROUTE_SRC = r"""
    uint t = threadgroup_position_in_grid.x;
    uint e = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    constexpr int NSG = (E + 31) / 32;
    float score = 1.0f / (1.0f + metal::precise::exp(-logits[int64_t(t) * E + e]));
    float key = score + float(bias[e]);
    threadgroup float red_v[NSG];
    threadgroup int red_i[NSG];
    threadgroup float sel_score[K];
    threadgroup int sel_idx[K];
    bool taken = false;
    for (int k = 0; k < K; ++k) {
        float v = taken ? -INFINITY : key;
        float m = simd_max(v);
        int cand = (v == m) ? int(e) : E;
        int mi = simd_min(cand);
        if (lane == 0) { red_v[sg] = m; red_i[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = red_v[0]; int bi = red_i[0];
        for (int s = 1; s < NSG; ++s) {
            if (red_v[s] > bm || (red_v[s] == bm && red_i[s] < bi)) { bm = red_v[s]; bi = red_i[s]; }
        }
        if (int(e) == bi) { taken = true; sel_idx[k] = bi; sel_score[k] = score; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (e < K) {
        float tot = 0;
        for (int k = 0; k < K; ++k) tot += sel_score[k];
        indices[t * K + e] = uint32_t(sel_idx[e]);
        weights[t * K + e] = sel_score[e] / (tot + 1e-20f) * SCALE;
    }
"""

_SWIGLU_FUSED_SRC = r"""
    uint elem = thread_position_in_grid.x;
    uint row = elem / INTER;
    uint col = elem % INTER;
    const device T* row_ptr = gate_up + int64_t(row) * (2 * INTER);
    float g = float(row_ptr[col]);
    float u = float(row_ptr[INTER + col]);
    float sig = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
    sig = g < 0.0f ? 1.0f - sig : sig;
    float res = metal::precise::tanh(g / GCAP) * GCAP * sig * metal::precise::tanh(u / UCAP) * UCAP;
    act[elem] = static_cast<T>(res);
"""

_COMBINE_SRC = r"""
    uint h4 = thread_position_in_grid.x, t = thread_position_in_grid.y;
    const int H = y_shape[1];
    int h = int(h4) * 4;
    if (h >= H) return;
    float4 acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int r = int(inv[t * K + k]);
        float wk = float(w[t * K + k]);
        const device T* row = y + int64_t(r) * H + h;
        acc += wk * float4(float(row[0]), float(row[1]), float(row[2]), float(row[3]));
    }
    device T* o = out + int64_t(t) * H + h;
    o[0] = T(acc.x); o[1] = T(acc.y); o[2] = T(acc.z); o[3] = T(acc.w);
"""


def route_decode(
    x: mx.array,
    gate_weight: mx.array,
    bias: mx.array,
    top_k: int,
    route_scale: float,
    gate_weight_t32: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array]:
    """FP32 router GEMV + fused sigmoid/bias/top-K/normalize Metal kernel."""
    *lead, h = x.shape
    tokens = x.size // h
    experts = gate_weight.shape[0]
    wt = gate_weight_t32 if gate_weight_t32 is not None else gate_weight.astype(mx.float32).T
    logits = x.reshape(tokens, h).astype(mx.float32) @ wt
    key = ("route", float(route_scale))
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_route_decode",
            input_names=["logits", "bias"],
            output_names=["indices", "weights"],
            source=_ROUTE_SRC.replace("SCALE", f"{float(route_scale):.9e}f"),
        )
    idx, wts = _KERNELS[key](
        inputs=[logits, bias.astype(mx.float32)],
        template=[("E", experts), ("K", top_k)],
        grid=(tokens * experts, 1, 1),
        threadgroup=(experts, 1, 1),
        output_shapes=[(tokens, top_k), (tokens, top_k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return idx.reshape(*lead, top_k), wts.reshape(*lead, top_k)


def softcapped_swiglu_fused(
    gate_up: mx.array,
    inter: int,
    gate_cap: float,
    up_cap: float,
) -> mx.array:
    """Single-kernel softcapped SwiGLU reading concatenated [gate | up] (..., 2 * inter)."""
    *lead, two_inter = gate_up.shape
    assert two_inter == 2 * inter
    rows = gate_up.size // two_inter
    key = ("swiglu", float(gate_cap), float(up_cap))
    if key not in _KERNELS:
        src = _SWIGLU_FUSED_SRC.replace("GCAP", f"{float(gate_cap):.9e}f").replace(
            "UCAP", f"{float(up_cap):.9e}f"
        )
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_softcapped_swiglu",
            input_names=["gate_up"],
            output_names=["act"],
            source=src,
        )
    total = rows * inter
    tg = min(256, inter)
    out = _KERNELS[key](
        inputs=[gate_up],
        template=[("T", gate_up.dtype), ("INTER", inter)],
        grid=(total, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(*lead, inter)],
        output_dtypes=[gate_up.dtype],
    )[0]
    return out


_COMBINE_SCONV_1TOK_SRC = r"""
    uint c = thread_position_in_grid.x;
    const int H = state_shape[2];
    if (int(c) >= H) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += float(w[k]) * float(y[int64_t(k) * H + c]);
    }
    float x0 = float(static_cast<T>(sum));
    float xm3 = float(state[c]);
    float xm2 = float(state[H + c]);
    float xm1 = float(state[2 * H + c]);
    const device CW* wp = cw + int64_t(c) * 4;
    float acc = float(wp[0]) * xm3 + float(wp[1]) * xm2 + float(wp[2]) * xm1 + float(wp[3]) * x0;
    float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
    out[c] = static_cast<T>(r + float(res[c]));
    nstate[c] = xm2;
    nstate[H + c] = xm1;
    nstate[2 * H + c] = x0;
""".replace("CONV_SCALE", f"{math.sqrt(5):.9e}f")


def combine_routes_sconv_1tok(
    y: mx.array,
    weights: mx.array,
    state: mx.array,
    cw: mx.array,
    residual: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fused 1-token top-K route sum + 4-tap mlp_sconv + residual add."""
    _, h = y.shape
    k = weights.size
    if "combine_sconv_1tok" not in _KERNELS:
        _KERNELS["combine_sconv_1tok"] = mx.fast.metal_kernel(
            name="inkling_turbo_combine_sconv_1tok",
            input_names=["y", "w", "state", "cw", "res"],
            output_names=["out", "nstate"],
            source=_COMBINE_SCONV_1TOK_SRC,
        )
    out, nstate = _KERNELS["combine_sconv_1tok"](
        inputs=[y, weights.reshape(k).astype(mx.float32), state, cw, residual],
        template=[("T", y.dtype), ("CW", cw.dtype), ("K", k)],
        grid=(h, 1, 1),
        threadgroup=(min(256, h), 1, 1),
        output_shapes=[(1, 1, h), (1, 3, h)],
        output_dtypes=[y.dtype, mx.float32],
    )
    return out, nstate


def combine_routes(y: mx.array, inverse: mx.array, weights: mx.array) -> mx.array:
    """Fused un-sort + top-K weighted sum: y (R, H), inverse (R,), weights (T, K) -> (T, H)."""
    _, h = y.shape
    tokens, k = weights.shape
    if "combine" not in _KERNELS:
        _KERNELS["combine"] = mx.fast.metal_kernel(
            name="inkling_turbo_combine_routes",
            input_names=["y", "inv", "w"],
            output_names=["out"],
            source=_COMBINE_SRC,
        )
    return _KERNELS["combine"](
        inputs=[y, inverse.astype(mx.uint32), weights.astype(mx.float32)],
        template=[("T", y.dtype), ("K", k)],
        grid=(h // 4, tokens, 1),
        threadgroup=(min(256, h // 4), 1, 1),
        output_shapes=[(tokens, h)],
        output_dtypes=[y.dtype],
    )[0]


_COMBINE_SCONV_BLOCK_SRC = r"""
    uint c = thread_position_in_grid.x;
    const int H = state_shape[2];
    if (int(c) >= H) return;
    float xm3 = float(state[c]);
    float xm2 = float(state[H + c]);
    float xm1 = float(state[2 * H + c]);
    int64_t cw_b = int64_t(c) * 4;
    float w0 = float(cw[cw_b]);
    float w1 = float(cw[cw_b + 1]);
    float w2 = float(cw[cw_b + 2]);
    float w3 = float(cw[cw_b + 3]);
    for (int t = 0; t < L; ++t) {
        float sum = 0.0f;
        int row_base = t * K;
        for (int k = 0; k < K; ++k) {
            int r = int(inv[row_base + k]);
            sum += float(w[row_base + k]) * float(y[int64_t(r) * H + c]);
        }
        T x0_t = static_cast<T>(sum);
        float x0 = float(x0_t);
        if (SAVE_COMB) {
            comb[int64_t(t) * H + c] = x0_t;
        }
        float acc = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0;
        float r = float(static_cast<T>((acc + x0) / CONV_SCALE));
        out[int64_t(t) * H + c] = static_cast<T>(r + float(res[int64_t(t) * H + c]));
        xm3 = xm2;
        xm2 = xm1;
        xm1 = x0;
    }
    nstate[c] = xm3;
    nstate[H + c] = xm2;
    nstate[2 * H + c] = xm1;
""".replace("CONV_SCALE", f"{math.sqrt(5):.9e}f")


def combine_routes_sconv_block(
    y: mx.array,
    inverse: mx.array,
    weights: mx.array,
    state: mx.array,
    cw: mx.array,
    residual: mx.array,
    return_comb: bool = False,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    """Fused multi-token un-sort + top-K weighted sum + 4-tap mlp_sconv + residual add."""
    _, h = y.shape
    tokens, k = weights.shape
    if "combine_sconv_block" not in _KERNELS:
        _KERNELS["combine_sconv_block"] = mx.fast.metal_kernel(
            name="inkling_turbo_combine_sconv_block",
            input_names=["y", "inv", "w", "state", "cw", "res"],
            output_names=["out", "nstate", "comb"],
            source=_COMBINE_SCONV_BLOCK_SRC,
        )
    comb_shape = (1, tokens, h) if return_comb else (1, 1, 1)
    out, nstate, comb = _KERNELS["combine_sconv_block"](
        inputs=[
            y,
            inverse.astype(mx.uint32),
            weights.astype(mx.float32),
            state,
            cw,
            residual,
        ],
        template=[
            ("T", y.dtype),
            ("CW", cw.dtype),
            ("K", k),
            ("L", tokens),
            ("SAVE_COMB", int(return_comb)),
        ],
        grid=(h, 1, 1),
        threadgroup=(min(256, h), 1, 1),
        output_shapes=[(1, tokens, h), (1, 3, h), comb_shape],
        output_dtypes=[y.dtype, mx.float32, y.dtype],
    )
    return out, nstate, (comb if return_comb else None)


_GROUP_EXPERTS_SRC = r"""
    uint e = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint NSG = (E + 31) / 32;
    uint my_toks[8];
    uint my_slots[8];
    uint cnt = 0;
    for (uint s = 0; s < TOTAL; ++s) {
        if (indices[s] == e && cnt < 8) {
            my_toks[cnt] = s / K_TOPK;
            my_slots[cnt] = s;
            cnt++;
        }
    }
    uint active = cnt > 0 ? 1u : 0u;
    uint sg_off = simd_prefix_exclusive_sum(active);
    uint sg_tot = simd_sum(active);
    threadgroup uint sg_totals[NSG];
    if (lane == 0) sg_totals[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint s = 0; s < sg; ++s) base += sg_totals[s];
    uint u = base + sg_off;
    if (e == 0) {
        uint tot = 0;
        for (uint s = 0; s < NSG; ++s) tot += sg_totals[s];
        n_uniq[0] = tot;
    }
    if (cnt > 0) {
        uniq_ids[u] = e;
        counts[u] = cnt;
        for (uint m = 0; m < cnt; ++m) {
            toks[u * 8 + m] = my_toks[m];
            slots[u * 8 + m] = my_slots[m];
        }
    }
"""


_COALESCED_QMV_3BIT_SRC = r"""
    uint u = threadgroup_position_in_grid.y;
    if (u >= n_uniq[0]) return;
    uint row_blk = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid_flat = sg * 32 + lane;

    uint e = uniq_ids[u];
    int cnt = int(counts[u]);
    int src_idx[8];
    int dst_slot[8];
    for (int m = 0; m < cnt; ++m) {
        src_idx[m] = int(idx_map[u * 8 + m]);
        dst_slot[m] = int(slots[u * 8 + m]);
    }
    int out_row = int(row_blk) * 8 + int(sg) * 2;
    const device uint8_t* w_bytes = (const device uint8_t*)w;

    threadgroup T x_tg[8][512];
    float acc[2][8];
    for (int r = 0; r < 2; ++r)
        for (int m = 0; m < 8; ++m)
            acc[r][m] = 0.0f;

    for (int k0 = 0; k0 < K_DIM; k0 += 512) {
        int k_len = min(512, K_DIM - k0);
        int k_off = int(tid_flat) * 4;
        if (k_off + 3 < k_len) {
            for (int m = 0; m < cnt; ++m) {
                const device T* xp = x + int64_t(src_idx[m]) * K_DIM + k0 + k_off;
                x_tg[m][k_off]     = xp[0];
                x_tg[m][k_off + 1] = xp[1];
                x_tg[m][k_off + 2] = xp[2];
                x_tg[m][k_off + 3] = xp[3];
            }
        } else if (k_off < k_len) {
            for (int m = 0; m < cnt; ++m) {
                const device T* xp = x + int64_t(src_idx[m]) * K_DIM + k0 + k_off;
                for (int i = 0; i < 4 && (k_off + i) < k_len; ++i) {
                    x_tg[m][k_off + i] = xp[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int k_loc = int(lane) * 16;
        if (k_loc < k_len) {
            int g_idx = (k0 + k_loc) / 64;
            int w_kbyte = ((k0 + k_loc) / 8) * 3;
            for (int r = 0; r < 2; ++r) {
                int64_t row_abs = int64_t(e) * N_DIM + (out_row + r);
                float s = float(scales[row_abs * NG + g_idx]);
                float b = float(biases[row_abs * NG + g_idx]);
                const device uint8_t* wp = w_bytes + row_abs * K_BYTES + w_kbyte;
                uint32_t p0 = uint32_t(wp[0]) | (uint32_t(wp[1]) << 8) | (uint32_t(wp[2]) << 16);
                uint32_t p1 = uint32_t(wp[3]) | (uint32_t(wp[4]) << 8) | (uint32_t(wp[5]) << 16);
                float wv[16];
                for (int i = 0; i < 8; ++i) {
                    wv[i]     = fma(float((p0 >> (3 * i)) & 7u), s, b);
                    wv[8 + i] = fma(float((p1 >> (3 * i)) & 7u), s, b);
                }
                for (int m = 0; m < cnt; ++m) {
                    float dot = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        dot = fma(wv[i], float(x_tg[m][k_loc + i]), dot);
                    }
                    acc[r][m] += dot;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int r = 0; r < 2; ++r) {
        for (int m = 0; m < cnt; ++m) {
            float v = simd_sum(acc[r][m]);
            if (lane == 0) {
                out[int64_t(dst_slot[m]) * N_DIM + (out_row + r)] = static_cast<T>(v);
            }
        }
    }
"""


def group_experts_block(
    indices: mx.array, num_experts: int = 128
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Group L*K routed expert draws into unique active experts in a single Metal dispatch."""
    *lead, top_k = indices.shape
    tokens = indices.size // top_k
    total_slots = tokens * top_k
    max_u = min(num_experts, total_slots)
    if "group_experts" not in _KERNELS:
        _KERNELS["group_experts"] = mx.fast.metal_kernel(
            name="inkling_turbo_group_experts",
            input_names=["indices"],
            output_names=["uniq_ids", "n_uniq", "counts", "toks", "slots"],
            source=_GROUP_EXPERTS_SRC,
        )
    return _KERNELS["group_experts"](
        inputs=[indices.reshape(total_slots).astype(mx.uint32)],
        template=[("E", num_experts), ("K_TOPK", top_k), ("TOTAL", total_slots)],
        grid=(num_experts, 1, 1),
        threadgroup=(num_experts, 1, 1),
        output_shapes=[(max_u,), (1,), (max_u,), (max_u, 8), (max_u, 8)],
        output_dtypes=[mx.uint32] * 5,
    )


def coalesced_qmv_3bit(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    uniq_ids: mx.array,
    n_uniq: mx.array,
    counts: mx.array,
    idx_map: mx.array,
    slots: mx.array,
    total_slots: int,
) -> mx.array:
    """True expert-coalesced 3-bit affine (group_size=64) matmul across 1..8 tokens per expert."""
    _, k_dim = x.shape
    _, n_dim, _ = w.shape
    ng = scales.shape[2]
    k_bytes = (k_dim * 3) // 8
    max_u = uniq_ids.shape[0]
    assert n_dim % 8 == 0 and k_dim % 64 == 0
    if "coalesced_qmv_3bit" not in _KERNELS:
        _KERNELS["coalesced_qmv_3bit"] = mx.fast.metal_kernel(
            name="inkling_turbo_coalesced_qmv_3bit",
            input_names=[
                "x",
                "w",
                "scales",
                "biases",
                "uniq_ids",
                "n_uniq",
                "counts",
                "idx_map",
                "slots",
            ],
            output_names=["out"],
            source=_COALESCED_QMV_3BIT_SRC,
        )
    return _KERNELS["coalesced_qmv_3bit"](
        inputs=[x, w, scales, biases, uniq_ids, n_uniq, counts, idx_map, slots],
        template=[
            ("T", x.dtype),
            ("N_DIM", n_dim),
            ("K_DIM", k_dim),
            ("NG", ng),
            ("K_BYTES", k_bytes),
        ],
        grid=((n_dim // 8) * 32, max_u * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(total_slots, n_dim)],
        output_dtypes=[x.dtype],
    )[0]
