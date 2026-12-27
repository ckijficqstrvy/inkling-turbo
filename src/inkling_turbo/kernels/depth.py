# SPDX-License-Identifier: Apache-2.0
"""Fused block attention residual, single-token depth_mix (+sconv), and message_gates kernels."""

from __future__ import annotations

import math
from typing import Any, Optional

import mlx.core as mx

_TG_ATTNRES = 256
_TG_DEPTH = 512
_TG_GATE = 256
_EPS = 1e-6

_KERNELS: dict[tuple[Any, ...], Any] = {}


def _attnres_source(S: int, Q: int, H: int, norm: bool, write_mixed: bool, w_rows: int) -> tuple[str, str]:
    per = math.ceil(H / _TG_ATTNRES)
    load_blocks = []
    for s in range(S):
        load_blocks.append(
            f"""
    {{
        float acc = 0.0f;
        for (int i = 0; i < K_PER; ++i) {{
            int h = tid + i * K_TG;
            float v = h < K_H ? float(s{s}[tok * K_H + h]) : 0.0f;
            xs[{s}][i] = v;
            acc += v * v;
        }}
        part[{s}] = acc;
    }}"""
        )
    load = "\n".join(load_blocks)
    norm_code = ""
    if norm:
        wrow_expr = "q" if w_rows > 1 else "0"
        norm_code = f"""
    for (int q = 0; q < K_Q; ++q) {{
        float acc = 0.0f;
        for (int i = 0; i < K_PER; ++i) acc += outv[q][i] * outv[q][i];
        part[q] = acc;
    }}
    attnres_reduce(part, K_Q, red, tot, tid, lane, sg);
    for (int q = 0; q < K_Q; ++q) {{
        float r = metal::rsqrt(tot[q] / float(K_H) + {_EPS:.9e}f);
        int wrow = {wrow_expr};
        for (int i = 0; i < K_PER; ++i) {{
            int h = tid + i * K_TG;
            if (h < K_H) normed[(tok * K_Q + q) * K_H + h] = static_cast<T_OUT>(outv[q][i] * r * float(w[wrow * K_H + h]));
        }}
    }}"""
    mixed_code = ""
    if write_mixed:
        mixed_code = """
    for (int q = 0; q < K_Q; ++q)
        for (int i = 0; i < K_PER; ++i) {
            int h = tid + i * K_TG;
            if (h < K_H) mixed[(tok * K_Q + q) * K_H + h] = outv[q][i];
        }"""
    header = f"""
constant constexpr int K_TG = {_TG_ATTNRES};
constant constexpr int K_H = {H};
constant constexpr int K_S = {S};
constant constexpr int K_Q = {Q};
constant constexpr int K_PER = {per};
constant constexpr int K_NSG = K_TG / 32;
constant constexpr int K_MAXR = {max(S * Q, S, Q)};

inline void attnres_reduce(thread float* part, int n, threadgroup float (*red)[K_MAXR],
                   threadgroup float* tot, uint tid, uint lane, uint sg) {{
    for (int j = 0; j < n; ++j) {{
        float v = metal::simd_sum(part[j]);
        if (lane == 0) red[sg][j] = v;
    }}
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (tid < uint(n)) {{
        float acc = 0.0f;
        for (int g = 0; g < K_NSG; ++g) acc += red[g][tid];
        tot[tid] = acc;
    }}
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}}
"""
    body = f"""
    uint tok = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float red[K_NSG][K_MAXR];
    threadgroup float tot[K_MAXR];
    float xs[K_S][K_PER];
    float part[K_MAXR];

{load}
    attnres_reduce(part, K_S, red, tot, tid, lane, sg);
    float rms[K_S];
    for (int s = 0; s < K_S; ++s) rms[s] = metal::rsqrt(tot[s] / float(K_H) + {_EPS:.9e}f);
    for (int s = 0; s < K_S; ++s)
        for (int i = 0; i < K_PER; ++i) xs[s][i] *= rms[s];

    for (int q = 0; q < K_Q; ++q)
        for (int s = 0; s < K_S; ++s) {{
            float acc = 0.0f;
            for (int i = 0; i < K_PER; ++i) {{
                int h = tid + i * K_TG;
                acc += h < K_H ? xs[s][i] * query[q * K_H + h] : 0.0f;
            }}
            part[q * K_S + s] = acc;
        }}
    attnres_reduce(part, K_Q * K_S, red, tot, tid, lane, sg);

    float outv[K_Q][K_PER];
    const float scale = metal::rsqrt(float(K_H));
    for (int q = 0; q < K_Q; ++q) {{
        float m = -INFINITY;
        for (int s = 0; s < K_S; ++s) m = metal::max(m, tot[q * K_S + s] * scale);
        float wsum = 0.0f, wts[K_S];
        for (int s = 0; s < K_S; ++s) {{ wts[s] = metal::exp(tot[q * K_S + s] * scale - m); wsum += wts[s]; }}
        for (int i = 0; i < K_PER; ++i) {{
            float acc = 0.0f;
            for (int s = 0; s < K_S; ++s) acc += wts[s] * xs[s][i];
            outv[q][i] = acc / wsum;
        }}
    }}
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
{mixed_code}
{norm_code}
"""
    return header, body


def attention_residual(
    states: list[mx.array],
    query: mx.array,
    norm_weight: Optional[mx.array] = None,
    write_mixed: bool = True,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[Optional[mx.array], Optional[mx.array]]:
    """Single-kernel block attention residual (+ optional RMSNorm)."""
    b, length, h = states[-1].shape
    q = query.reshape(-1, h).astype(mx.float32)
    nq = q.shape[0]
    norm = norm_weight is not None
    w_rows = 1
    if norm:
        norm_weight = norm_weight.reshape(-1, h)
        w_rows = norm_weight.shape[0]
    s_len = len(states)
    key = ("attnres", s_len, nq, h, norm, write_mixed, w_rows)
    if key not in _KERNELS:
        header, body = _attnres_source(s_len, nq, h, norm, write_mixed, w_rows)
        inputs = [f"s{i}" for i in range(s_len)] + ["query"] + (["w"] if norm else [])
        outputs = (["mixed"] if write_mixed else []) + (["normed"] if norm else [])
        _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_attnres_s{s_len}_q{nq}_n{int(norm)}_m{int(write_mixed)}_w{w_rows}",
            input_names=inputs,
            output_names=outputs,
            header=header,
            source=body,
        )

    inputs = [s if s.shape == (b, length, h) else mx.broadcast_to(s, (b, length, h)) for s in states]
    inputs = inputs + [q] + ([norm_weight] if norm else [])
    shapes, dtypes = [], []
    if write_mixed:
        shapes.append((b, length, nq, h))
        dtypes.append(mx.float32)
    if norm:
        shapes.append((b, length, nq, h))
        dtypes.append(out_dtype)
    outs = _KERNELS[key](
        inputs=inputs,
        template=[("T_OUT", out_dtype)],
        grid=(b * length * _TG_ATTNRES, 1, 1),
        threadgroup=(_TG_ATTNRES, 1, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    mixed = outs[0] if write_mixed else None
    normed = outs[-1] if norm else None
    return mixed, normed


class NormCache:
    """Caches pre-normalized FP32 block states across visits within one forward pass."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[mx.array, mx.array]] = {}

    def put(self, x: mx.array, x_norm: mx.array) -> None:
        self._entries[id(x)] = (x, x_norm)

    def get(self, x: mx.array) -> mx.array:
        entry = self._entries.get(id(x))
        if entry is not None and entry[0] is x:
            return entry[1]
        xn = mx.fast.rms_norm(
            x.reshape(-1, x.shape[-1]).astype(mx.float32), None, _EPS
        )
        self.put(x, xn)
        return xn


def _depth_mix_source(
    nb: int, nq: int, h: int, write_mixed: bool, norm: bool, w_rows: int, has_conv: bool, has_base: bool
) -> str:
    s_len = nb + 1
    blocks = "\n".join(
        f"            {{ const float v = b{i}[tok * H + h]; xb[{i}][k] = v; for (int q = 0; q < Q; ++q) acc[q * S + {i}] += v * qv[q]; }}"
        for i in range(nb)
    )
    if has_conv:
        res_expr = "rc + float(base[h])" if has_base else "rc"
        last = f"""
            const float a0 = float(a[h]);
            const float s0 = state[h], s1 = state[H + h], s2 = state[2 * H + h];
            const float c = float(cw[h * 4 + 0]) * s0 + float(cw[h * 4 + 1]) * s1
                          + float(cw[h * 4 + 2]) * s2 + float(cw[h * 4 + 3]) * a0;
            const float rc = float(T((c + a0) / {math.sqrt(5):.9e}f));
            const float r = {res_expr};
            res_out[h] = r;
            nstate[h] = s1; nstate[H + h] = s2; nstate[2 * H + h] = a0;"""
    else:
        last = "\n            const float r = float(x[tok * H + h]);"

    mixed = "\n            if (WRITE_MIXED) mixed[(tok * Q + q) * H + h] = o;" if write_mixed else ""
    out_norm = ""
    if norm:
        wrow = "q" if w_rows > 1 else "0"
        out_norm = f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < Q; ++q) {{ const float v = simd_sum(sq[q]); if (lane == 0) red[q][sg] = v; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(Q)) {{
        float t = 0.0f;
        for (int g = 0; g < NR; ++g) t += red[tid][g];
        tot[tid] = metal::rsqrt(t / float(H) + {_EPS:.9e}f);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < Q; ++q) {{
        const float rq = tot[q];
        for (int k = 0; k < PER; ++k) {{
            const int h = tid + k * TG;
            if (h < H) normed[(tok * Q + q) * H + h] = static_cast<T_OUT>(outv[q][k] * rq * float(w[{wrow} * H + h]));
        }}
    }}"""
    return f"""
    constexpr int H = {h}, Q = {nq}, NB = {nb}, S = {s_len}, PER = (H + TG - 1) / TG, NR = TG / 32, NS = Q * S + 1;
    constexpr bool WRITE_MIXED = {str(write_mixed).lower()};
    const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint tok = threadgroup_position_in_grid.x;
    float acc[NS];
    for (int i = 0; i < NS; ++i) acc[i] = 0.0f;
    float xb[NB > 0 ? NB : 1][PER], xl[PER];
    for (int k = 0; k < PER; ++k) {{
        const int h = tid + k * TG;
        xl[k] = 0.0f;
        for (int i = 0; i < NB; ++i) xb[i][k] = 0.0f;
        if (h < H) {{
            float qv[Q];
            for (int q = 0; q < Q; ++q) qv[q] = query[q * H + h];
{blocks}{last}
            xl[k] = r;
            acc[Q * S] += r * r;
            for (int q = 0; q < Q; ++q) acc[q * S + NB] += r * qv[q];
        }}
    }}
    threadgroup float red[NS][NR];
    threadgroup float tot[NS];
    for (int i = 0; i < NS; ++i) {{ const float v = simd_sum(acc[i]); if (lane == 0) red[i][sg] = v; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(NS)) {{ float t = 0.0f; for (int g = 0; g < NR; ++g) t += red[tid][g]; tot[tid] = t; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rl = metal::rsqrt(tot[Q * S] / float(H) + {_EPS:.9e}f);
    const float scale = metal::rsqrt(float(H));
    for (int k = 0; k < PER; ++k) xl[k] *= rl;
    float outv[Q][PER], sq[Q];
    for (int q = 0; q < Q; ++q) {{
        float wts[S], m = -INFINITY;
        for (int s = 0; s < S; ++s) {{ wts[s] = tot[q * S + s] * (s == NB ? rl : 1.0f) * scale; m = metal::max(m, wts[s]); }}
        float z = 0.0f;
        for (int s = 0; s < S; ++s) {{ wts[s] = metal::exp(wts[s] - m); z += wts[s]; }}
        sq[q] = 0.0f;
        for (int k = 0; k < PER; ++k) {{
            float o = 0.0f;
            for (int s = 0; s < NB; ++s) o += wts[s] * xb[s][k];
            o += wts[NB] * xl[k];
            o /= z;
            outv[q][k] = o;
            sq[q] += o * o;
            const int h = tid + k * TG;
            if (h < H) {{{mixed}
            }}
        }}
    }}
    for (int k = 0; k < PER; ++k) {{ const int h = tid + k * TG; if (h < H) xnorm[tok * H + h] = xl[k]; }}{out_norm}
"""


def depth_mix(
    norm_cache: NormCache,
    blocks: list[mx.array],
    query: mx.array,
    last: Optional[mx.array] = None,
    norm_weight: Optional[mx.array] = None,
    write_mixed: bool = False,
    out_dtype: mx.Dtype = mx.bfloat16,
    conv: Optional[tuple[mx.array, mx.array, mx.array, Optional[mx.array]]] = None,
) -> dict[str, mx.array]:
    """Fused block attention residual using NormCache, optionally fused with 1-token attn_sconv."""
    q = query.reshape(-1, query.shape[-1]).astype(mx.float32)
    nq, h = q.shape
    nb = len(blocks)
    norm = norm_weight is not None
    w_rows = norm_weight.reshape(-1, h).shape[0] if norm else 1
    has_conv = conv is not None
    has_base = has_conv and conv[3] is not None
    key = ("depth", nb, nq, h, write_mixed, norm, w_rows, has_conv, has_base)
    if key not in _KERNELS:
        names = [f"b{i}" for i in range(nb)]
        names += (["a", "state", "cw"] + (["base"] if has_base else [])) if has_conv else ["x"]
        names += ["query"] + (["w"] if norm else [])
        outs = (["res_out", "nstate"] if has_conv else []) + (["mixed"] if write_mixed else []) + (["normed"] if norm else []) + ["xnorm"]
        _KERNELS[key] = (
            mx.fast.metal_kernel(
                name=f"inkling_turbo_depth_b{nb}_q{nq}_m{int(write_mixed)}_n{int(norm)}{w_rows}_c{int(has_conv)}{int(has_base)}",
                input_names=names,
                output_names=outs,
                source=_depth_mix_source(nb, nq, h, write_mixed, norm, w_rows, has_conv, has_base),
            ),
            outs,
        )
    kern, out_names = _KERNELS[key]

    if has_conv:
        attn, state, cw, base = conv
        assert attn.size == h
        toks = 1
        lead_shape = attn.shape[:-1]
    else:
        assert last is not None
        toks = last.size // h
        lead_shape = last.shape[:-1]

    inputs = [norm_cache.get(b) for b in blocks]
    inputs = [b if b.shape[0] == toks else mx.broadcast_to(b, (toks, h)) for b in inputs]
    template: list[tuple[str, Any]] = [("TG", _TG_DEPTH)]
    if has_conv:
        attn, state, cw, base = conv
        inputs += [attn.reshape(h), state.astype(mx.float32).reshape(3 * h), cw.reshape(h * 4)]
        if has_base:
            inputs.append(base.reshape(h))
        template.append(("T", attn.dtype))
    else:
        assert last is not None
        inputs.append(last.reshape(toks, h))
    inputs.append(q)
    if norm:
        inputs.append(norm_weight.reshape(w_rows, h))
        template.append(("T_OUT", out_dtype))

    shapes_map = {
        "res_out": (*lead_shape, h),
        "nstate": (1, 3, h),
        "mixed": (*lead_shape, nq, h),
        "normed": (*lead_shape, nq, h),
        "xnorm": (toks, h),
    }
    dtypes_map = {
        "res_out": mx.float32,
        "nstate": mx.float32,
        "mixed": mx.float32,
        "normed": out_dtype,
        "xnorm": mx.float32,
    }
    raw_outs = kern(
        inputs=inputs,
        template=template,
        grid=(toks * _TG_DEPTH, 1, 1),
        threadgroup=(_TG_DEPTH, 1, 1),
        output_shapes=[shapes_map[n] for n in out_names],
        output_dtypes=[dtypes_map[n] for n in out_names],
    )
    res = dict(zip(out_names, raw_outs))
    if last is not None:
        norm_cache.put(last, res["xnorm"])
    elif has_conv:
        norm_cache.put(res["res_out"], res["xnorm"])
    return res


_GATE_PREP_SRC = r"""
    uint t = threadgroup_position_in_grid.x, g = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int N = m_shape[0];
    const device float* hp = h + (int64_t(t) * QH + (QH > 1 ? g : 0)) * H;
    const device float* mp = m + (int64_t(t) * MQ + MOFF + g) * H;
    float hv[PER], mv[PER], sh = 0, sm2 = 0;
    for (int i = 0; i < PER; ++i) {
        int j = tid + i * TG;
        hv[i] = j < H ? hp[j] : 0; mv[i] = j < H ? mp[j] : 0;
        sh += hv[i] * hv[i]; sm2 += mv[i] * mv[i];
    }
    threadgroup float red[2][TG / 32];
    sh = simd_sum(sh); sm2 = simd_sum(sm2);
    if (lane == 0) { red[0][sg] = sh; red[1][sg] = sm2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh = 0; sm2 = 0;
    for (int i = 0; i < TG / 32; ++i) { sh += red[0][i]; sm2 += red[1][i]; }
    float rh = metal::rsqrt(sh / float(H) + EPS), rm = metal::rsqrt(sm2 / float(H) + EPS);
    device bfloat16_t* zp = zin + (int64_t(g) * N + t) * (2 * H);
    for (int i = 0; i < PER; ++i) {
        int j = tid + i * TG;
        if (j < H) { zp[j] = bfloat16_t(hv[i] * rh); zp[H + j] = bfloat16_t(mv[i] * rm); }
    }
"""

_GATE_APPLY_SRC = r"""
    uint t = threadgroup_position_in_grid.x, g = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int N = m_shape[0];
    const device float* hp = h + (int64_t(t) * QH + (QH > 1 ? g : 0)) * H;
    const device float* mp = m + (int64_t(t) * MQ + MOFF + g) * H;
    const device float* fp = fg + (int64_t(g) * N + t) * (2 * H);
    float ov[PER], ss = 0;
    for (int i = 0; i < PER; ++i) {
        int j = tid + i * TG;
        float o = 0;
        if (j < H) o = (1.0f - metal::precise::tanh(fp[j])) * hp[j] + metal::precise::tanh(fp[H + j]) * mp[j];
        ov[i] = o; ss += o * o;
    }
    threadgroup float red[TG / 32];
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0;
    for (int i = 0; i < TG / 32; ++i) ss += red[i];
    float r = metal::rsqrt(ss / float(H) + EPS);
    const device bfloat16_t* wp = w + (QW > 1 ? g : 0) * H;
    device bfloat16_t* op = out + (int64_t(g) * N + t) * H;
    for (int i = 0; i < PER; ++i) {
        int j = tid + i * TG;
        if (j < H) op[j] = bfloat16_t(ov[i] * r * float(wp[j]));
    }
"""


def message_gates(
    h: mx.array,
    messages: mx.array,
    moff: int,
    gates: int,
    down: mx.array,
    fg: mx.array,
    norm_weight: mx.array,
) -> mx.array:
    """Batched MessageController + input RMSNorm: returns (gates, N, H) bfloat16."""
    n, qh, width = h.shape
    per = (width + _TG_GATE - 1) // _TG_GATE
    w = norm_weight.reshape(-1, width).astype(mx.bfloat16)
    if ("gate_prep",) not in _KERNELS:
        _KERNELS[("gate_prep",)] = mx.fast.metal_kernel(
            name="inkling_turbo_gate_prep",
            input_names=["h", "m"],
            output_names=["zin"],
            source=_GATE_PREP_SRC.replace("EPS", f"{_EPS:.9e}f"),
        )
        _KERNELS[("gate_apply",)] = mx.fast.metal_kernel(
            name="inkling_turbo_gate_apply",
            input_names=["h", "m", "fg", "w"],
            output_names=["out"],
            source=_GATE_APPLY_SRC.replace("EPS", f"{_EPS:.9e}f"),
        )
    tmpl: list[tuple[str, Any]] = [
        ("H", width),
        ("PER", per),
        ("TG", _TG_GATE),
        ("QH", qh),
        ("MQ", messages.shape[1]),
        ("MOFF", moff),
    ]
    zin = _KERNELS[("gate_prep",)](
        inputs=[h, messages],
        template=tmpl,
        grid=(n * _TG_GATE, gates, 1),
        threadgroup=(_TG_GATE, 1, 1),
        output_shapes=[(gates, n, 2 * width)],
        output_dtypes=[mx.bfloat16],
    )[0]
    z = (zin @ down.swapaxes(-1, -2)).astype(mx.float32)
    fgo = z @ fg.swapaxes(-1, -2)
    return _KERNELS[("gate_apply",)](
        inputs=[h, messages, fgo, w],
        template=tmpl + [("QW", w.shape[0])],
        grid=(n * _TG_GATE, gates, 1),
        threadgroup=(_TG_GATE, 1, 1),
        output_shapes=[(gates, n, width)],
        output_dtypes=[mx.bfloat16],
    )[0]
