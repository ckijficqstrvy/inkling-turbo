# SPDX-License-Identifier: Apache-2.0
"""Fused 4-tap static and dynamic causal short-convolution Metal kernels."""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx

_K: dict[tuple[str, bool], mx.fast.metal_kernel] = {}
_TB = 16

_CONV_SRC = r"""
    uint c = thread_position_in_grid.x;
    uint tb = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    const int L = x_shape[1], C = x_shape[2];
    if (int(c) >= C) return;
    int t0 = int(tb) * TB;
    if (t0 >= L) return;
    const float w0 = float(w[c * 4 + 0]), w1 = float(w[c * 4 + 1]);
    const float w2 = float(w[c * 4 + 2]), w3 = float(w[c * 4 + 3]);
    float xm3, xm2, xm1;
    {
        float h[3];
        for (int j = 0; j < 3; ++j) {
            int t = t0 - 3 + j;
            h[j] = t >= 0 ? float(x[(int64_t(b) * L + t) * C + c])
                          : float(state[(int64_t(b) * 3 + (3 + t)) * C + c]);
        }
        xm3 = h[0]; xm2 = h[1]; xm1 = h[2];
    }
    int t1 = min(L, t0 + TB);
    for (int t = t0; t < t1; ++t) {
        int64_t i = (int64_t(b) * L + t) * C + c;
        float x0 = float(x[i]);
        float acc = w0 * xm3 + w1 * xm2 + w2 * xm1 + w3 * x0;
        float r = float(T((acc + x0) / CONV_SCALE));
        STORE
        xm3 = xm2; xm2 = xm1; xm1 = x0;
    }
    if (t1 == L) {
        int64_t sb = int64_t(b) * 3 * C + c;
        nstate[sb] = xm3;
        nstate[sb + C] = xm2;
        nstate[sb + 2 * C] = xm1;
    }
""".replace("CONV_SCALE", f"{math.sqrt(5):.9e}f")

_DYNCONV_SRC = r"""
    uint c = thread_position_in_grid.x;
    uint tb = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    const int L = x_shape[1], C = x_shape[2];
    if (int(c) >= C) return;
    int t0 = int(tb) * TB;
    if (t0 >= L) return;
    const int head = int(c) / (C / HEADS);
    const float s0 = float(sw[0 * C + c]), s1 = float(sw[1 * C + c]);
    const float s2 = float(sw[2 * C + c]), s3 = float(sw[3 * C + c]);
    float xm3, xm2, xm1;
    {
        float h[3];
        for (int j = 0; j < 3; ++j) {
            int t = t0 - 3 + j;
            h[j] = t >= 0 ? float(x[(int64_t(b) * L + t) * C + c])
                          : float(state[(int64_t(b) * 3 + (3 + t)) * C + c]);
        }
        xm3 = h[0]; xm2 = h[1]; xm1 = h[2];
    }
    int t1 = min(L, t0 + TB);
    for (int t = t0; t < t1; ++t) {
        int64_t i = (int64_t(b) * L + t) * C + c;
        int64_t db = ((int64_t(b) * L + t) * HEADS + head) * 4;
        float x0 = float(x[i]);
        float acc = x0 * (s0 + dyn[db]) + xm1 * (s1 + dyn[db + 1]) + xm2 * (s2 + dyn[db + 2]) + xm3 * (s3 + dyn[db + 3]);
        out[i] = static_cast<T>((acc + x0) / CONV_SCALE);
        xm3 = xm2; xm2 = xm1; xm1 = x0;
    }
    if (t1 == L) {
        int64_t sb = int64_t(b) * 3 * C + c;
        nstate[sb] = xm3;
        nstate[sb + C] = xm2;
        nstate[sb + 2 * C] = xm1;
    }
""".replace("CONV_SCALE", f"{math.sqrt(9):.9e}f")


def _get_conv_kernel(has_res: bool) -> mx.fast.metal_kernel:
    key = ("conv", has_res)
    if key not in _K:
        store = (
            "out[i] = static_cast<O>(r + float(res[i]));"
            if has_res
            else "out[i] = static_cast<O>(r);"
        )
        _K[key] = mx.fast.metal_kernel(
            name=f"inkling_turbo_short_conv_res{int(has_res)}",
            input_names=["x", "state", "w"] + (["res"] if has_res else []),
            output_names=["out", "nstate"],
            source=_CONV_SRC.replace("STORE", store),
        )
    return _K[key]


def short_conv(
    x: mx.array,
    state: mx.array,
    weight: mx.array,
    residual: Optional[mx.array] = None,
    out_dtype: Optional[mx.Dtype] = None,
) -> tuple[mx.array, mx.array]:
    """Run fused 4-tap depthwise conv + optional residual add, returning (out, nstate)."""
    b, length, c = x.shape
    w = weight.reshape(c, 4)
    has_res = residual is not None
    out_dt = out_dtype or (residual.dtype if has_res else x.dtype)
    inputs = [x, state.astype(mx.float32), w] + ([residual] if has_res else [])
    out, nstate = _get_conv_kernel(has_res)(
        inputs=inputs,
        template=[("T", x.dtype), ("O", out_dt), ("TB", _TB)],
        grid=(c, (length + _TB - 1) // _TB, b),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[(b, length, c), (b, 3, c)],
        output_dtypes=[out_dt, mx.float32],
    )
    return out, nstate


def dynamic_conv(
    x: mx.array,
    state: mx.array,
    static_weight: mx.array,
    dyn: mx.array,
    heads: int,
) -> tuple[mx.array, mx.array]:
    """Run fused 4-tap head-grouped dynamic conv, returning (out, nstate)."""
    b, length, c = x.shape
    key = ("dyn", False)
    if key not in _K:
        _K[key] = mx.fast.metal_kernel(
            name="inkling_turbo_dynamic_conv",
            input_names=["x", "state", "sw", "dyn"],
            output_names=["out", "nstate"],
            source=_DYNCONV_SRC,
        )
    out, nstate = _K[key](
        inputs=[x, state.astype(mx.float32), static_weight, dyn.astype(mx.float32)],
        template=[("T", x.dtype), ("TB", _TB), ("HEADS", heads)],
        grid=(c, (length + _TB - 1) // _TB, b),
        threadgroup=(min(256, c), 1, 1),
        output_shapes=[(b, length, c), (b, 3, c)],
        output_dtypes=[x.dtype, mx.float32],
    )
    return out, nstate
