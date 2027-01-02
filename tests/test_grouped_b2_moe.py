# SPDX-License-Identifier: Apache-2.0
"""Parity & grouping tests for multi-row grouped 2-bit gs=64 VPT=8 MoE kernels."""

from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.switch_layers import SwitchLinear
import pytest

from inkling_turbo.kernels.moe import softcapped_swiglu_fused
from inkling_turbo.kernels.moe_verify import (
    gather_qmm_grouped_b2,
    gather_qmm_grouped_b3,
    gather_qmm_grouped_softcapped_swiglu_b2,
    gather_qmv,
    grouped_b2_supported,
    grouped_b3_supported,
    pair_order,
    pair_order_and_chunks,
)


def _make_q2(experts: int, out_dims: int, in_dims: int, dtype: mx.Dtype, seed: int):
    mx.random.seed(seed)
    lin = SwitchLinear(in_dims, out_dims, experts, bias=False)
    lin.weight = (mx.random.normal((experts, out_dims, in_dims)) * 0.05).astype(dtype)
    mx.eval(lin.weight)
    return lin.to_quantized(group_size=64, bits=2)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tokens", [1, 2, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("top_k", [4, 6])
def test_grouped_b2_down_proj_bit_exact(dtype: mx.Dtype, tokens: int, top_k: int) -> None:
    experts, in_dims, out_dims = 16, 1152, 2304
    q_lin = _make_q2(experts, out_dims, in_dims, dtype=dtype, seed=700 + tokens)
    assert grouped_b2_supported(q_lin, dtype)

    mx.random.seed(800 + top_k + tokens)
    pairs = tokens * top_k
    x = mx.random.normal((pairs, in_dims), dtype=dtype)
    # Deliberate collisions across experts (1..6+ hits per expert)
    rhs = mx.random.randint(0, 8, (pairs,), dtype=mx.uint32)

    order_ref = pair_order(rhs)
    ref = gather_qmv(q_lin, x, rhs, 1, order_ref)

    order, starts, lens = pair_order_and_chunks(rhs, max_group=4)
    actual = gather_qmm_grouped_b2(q_lin, x, rhs, 1, order, starts, lens)
    mx.eval(ref, actual, order, order_ref)

    assert bool(mx.array_equal(order, order_ref).item())
    assert bool(mx.array_equal(actual.view(mx.uint16), ref.view(mx.uint16)).item())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tokens", [1, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("top_k", [4, 6])
def test_grouped_b2_fused_swiglu_bit_exact(dtype: mx.Dtype, tokens: int, top_k: int) -> None:
    experts, in_dims, inter = 16, 2304, 1152
    gate_cap, up_cap = 4.0, 25.0
    q_lin = _make_q2(experts, 2 * inter, in_dims, dtype=dtype, seed=900 + tokens)
    assert grouped_b2_supported(q_lin, dtype)

    mx.random.seed(950 + top_k + tokens)
    x = mx.random.normal((tokens, in_dims), dtype=dtype)
    rhs = mx.random.randint(0, 8, (tokens, top_k), dtype=mx.uint32).reshape(-1)

    order_ref = pair_order(rhs)
    ref_gu = gather_qmv(q_lin, x, rhs, top_k, order_ref)
    ref_act = softcapped_swiglu_fused(ref_gu, inter, gate_cap, up_cap)

    order, starts, lens = pair_order_and_chunks(rhs, max_group=4)
    actual_act = gather_qmm_grouped_softcapped_swiglu_b2(
        q_lin,
        x,
        rhs,
        top_k,
        order,
        starts,
        lens,
        inter=inter,
        gate_cap=gate_cap,
        up_cap=up_cap,
    )
    mx.eval(ref_act, actual_act)

    assert actual_act.shape == ref_act.shape
    assert actual_act.dtype == dtype
    assert bool(mx.array_equal(actual_act.view(mx.uint16), ref_act.view(mx.uint16)).item())


def _make_q3(experts: int, out_dims: int, in_dims: int, dtype: mx.Dtype, seed: int):
    mx.random.seed(seed)
    lin = SwitchLinear(in_dims, out_dims, experts, bias=False)
    lin.weight = (mx.random.normal((experts, out_dims, in_dims)) * 0.05).astype(dtype)
    mx.eval(lin.weight)
    return lin.to_quantized(group_size=64, bits=3)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("tokens", [1, 2, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("top_k", [4, 6])
def test_grouped_b3_parity(dtype: mx.Dtype, tokens: int, top_k: int) -> None:
    experts, in_dims, out_dims = 16, 1152, 2304
    q_lin = _make_q3(experts, out_dims, in_dims, dtype=dtype, seed=1100 + tokens)
    assert grouped_b3_supported(q_lin, dtype)

    mx.random.seed(1200 + top_k + tokens)
    pairs = tokens * top_k
    x = mx.random.normal((pairs, in_dims), dtype=dtype)
    rhs = mx.random.randint(0, 8, (pairs,), dtype=mx.uint32)

    order_ref = pair_order(rhs)
    ref = gather_qmv(q_lin, x, rhs, 1, order_ref)

    order, starts, lens = pair_order_and_chunks(rhs, max_group=4)
    actual = gather_qmm_grouped_b3(q_lin, x, rhs, 1, order, starts, lens)
    mx.eval(ref, actual, order, order_ref)

    assert bool(mx.array_equal(order, order_ref).item())
    max_diff = float(mx.max(mx.abs(actual.astype(mx.float32) - ref.astype(mx.float32))).item())
    tol = 1e-2 if dtype == mx.bfloat16 else 2e-3
    assert max_diff <= tol, f"grouped_b3 max_diff={max_diff} (dtype={dtype})"
