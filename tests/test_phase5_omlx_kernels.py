"""Phase 5 unit tests: oMLX Apache-2.0 verify L2 expert-ordered QMV & M5 NAX MoE kernels."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import SwitchLinear
import pytest

from inkling_turbo.config import TextConfig
from inkling_turbo.kernels.attention import nax_available
from inkling_turbo.kernels.moe import softcapped_swiglu_fused
from inkling_turbo.kernels.moe_nax import (
    sort_routes,
    sorted_gather_qmm_nax,
    sorted_gather_qmm_softcapped_swiglu_nax,
)
from inkling_turbo.kernels.moe_verify import (
    gather_qmv,
    identity_inverse,
    pair_order,
    supported as verify_supported,
)
from inkling_turbo.model import SparseMoE


def _make_quantized_switch_linear(
    experts: int, out_dims: int, in_dims: int, bits: int, group_size: int, dtype: mx.Dtype, seed: int
):
    mx.random.seed(seed)
    lin = SwitchLinear(in_dims, out_dims, experts, bias=False)
    lin.weight = (mx.random.normal((experts, out_dims, in_dims)) * 0.05).astype(dtype)
    mx.eval(lin.weight)
    return lin.to_quantized(group_size=group_size, bits=bits)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("length", [2, 4, 8])
@pytest.mark.parametrize("top_k", [3, 5, 8])
def test_moe_verify_gather_bit_exact(bits: int, dtype: mx.Dtype, length: int, top_k: int) -> None:
    experts, in_dims, out_dims, group_size = 32, 256, 128, 64
    q_lin = _make_quantized_switch_linear(
        experts, out_dims, in_dims, bits=bits, group_size=group_size, dtype=dtype, seed=101 + bits + length
    )
    assert verify_supported(q_lin, dtype)

    mx.random.seed(202 + top_k)
    x = mx.random.normal((length, in_dims), dtype=dtype)
    # Include deliberate repeated experts across tokens
    rhs = mx.random.randint(0, 12, (length, top_k), dtype=mx.uint32).reshape(-1)
    order = pair_order(rhs)

    actual = gather_qmv(q_lin, x, rhs, top_k, order)
    ref = mx.gather_qmm(
        mx.expand_dims(x.reshape(length, in_dims), (-2, -3)),
        q_lin.weight,
        q_lin.scales,
        q_lin.biases,
        rhs_indices=rhs.reshape(length, top_k),
        transpose=True,
        group_size=group_size,
        bits=bits,
        sorted_indices=False,
    ).reshape(length * top_k, out_dims)
    mx.eval(actual, ref)

    view = mx.uint16
    assert actual.dtype == dtype
    assert bool(mx.array_equal(actual.view(view), ref.view(view)).item())


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("shape_pair", [(2304, 2304), (1152, 2304)])
def test_moe_nax_sorted_gather_bit_exact(bits: int, shape_pair: tuple[int, int]) -> None:
    if not nax_available():
        pytest.skip("Metal NAX tensor units unavailable on this host")

    in_dims, out_dims = shape_pair
    experts, length, top_k, group_size = 16, 128, 8, 64
    q_lin = _make_quantized_switch_linear(
        experts, out_dims, in_dims, bits=bits, group_size=group_size, dtype=mx.bfloat16, seed=303 + in_dims + bits
    )

    mx.random.seed(404 + out_dims)
    x_tok_src = (mx.random.normal((1, length, in_dims)) * 0.25).astype(mx.bfloat16)
    indices = mx.random.randint(0, experts, (1, length, top_k), dtype=mx.uint32)
    xe = mx.expand_dims(x_tok_src, (-2, -3))
    x_tok, row_map, idx_sorted, inv = sort_routes(xe, indices)
    x_rep = x_tok[row_map]
    mx.eval(x_tok, row_map, idx_sorted, inv, x_rep)

    out_plain = sorted_gather_qmm_nax(
        x_rep,
        q_lin.weight,
        q_lin.scales,
        q_lin.biases,
        idx_sorted,
        group_size=group_size,
        bits=bits,
    )
    out_mapped = sorted_gather_qmm_nax(
        x_tok,
        q_lin.weight,
        q_lin.scales,
        q_lin.biases,
        idx_sorted,
        group_size=group_size,
        bits=bits,
        row_map=row_map,
    )
    ref = mx.gather_qmm(
        x_rep,
        q_lin.weight,
        q_lin.scales,
        q_lin.biases,
        rhs_indices=idx_sorted,
        transpose=True,
        group_size=group_size,
        bits=bits,
        sorted_indices=True,
    )
    mx.eval(out_plain, out_mapped, ref)

    assert out_plain is not None and out_mapped is not None
    assert bool(mx.array_equal(out_plain.view(mx.uint16), ref.view(mx.uint16)).item())
    assert bool(mx.array_equal(out_mapped.view(mx.uint16), ref.view(mx.uint16)).item())


@pytest.mark.parametrize("bits", [3, 4])
def test_moe_nax_softcapped_swiglu_epilogue_bit_exact(bits: int) -> None:
    if not nax_available():
        pytest.skip("Metal NAX tensor units unavailable on this host")

    experts, in_dims, inter, length, top_k, group_size = 16, 256, 128, 128, 8, 64
    gate_cap, up_cap = 4.0, 25.0
    q_gu = _make_quantized_switch_linear(
        experts, 2 * inter, in_dims, bits=bits, group_size=group_size, dtype=mx.bfloat16, seed=505 + bits
    )

    mx.random.seed(606)
    x_tok_src = (mx.random.normal((1, length, in_dims)) * 0.5).astype(mx.bfloat16)
    indices = mx.random.randint(0, experts, (1, length, top_k), dtype=mx.uint32)
    x_tok, row_map, idx_sorted, _ = sort_routes(mx.expand_dims(x_tok_src, (-2, -3)), indices)
    x_rep = x_tok[row_map]
    mx.eval(x_tok, row_map, idx_sorted, x_rep)

    act_plain = sorted_gather_qmm_softcapped_swiglu_nax(
        x_rep,
        q_gu.weight,
        q_gu.scales,
        q_gu.biases,
        idx_sorted,
        group_size=group_size,
        bits=bits,
        gate_cap=gate_cap,
        up_cap=up_cap,
    )
    act_mapped = sorted_gather_qmm_softcapped_swiglu_nax(
        x_tok,
        q_gu.weight,
        q_gu.scales,
        q_gu.biases,
        idx_sorted,
        group_size=group_size,
        bits=bits,
        gate_cap=gate_cap,
        up_cap=up_cap,
        row_map=row_map,
    )
    gu_ref = sorted_gather_qmm_nax(
        x_rep,
        q_gu.weight,
        q_gu.scales,
        q_gu.biases,
        idx_sorted,
        group_size=group_size,
        bits=bits,
    )
    assert gu_ref is not None
    act_ref = softcapped_swiglu_fused(gu_ref, inter, gate_cap, up_cap)
    mx.eval(act_plain, act_mapped, act_ref)

    assert act_plain is not None and act_mapped is not None
    assert bool(mx.array_equal(act_plain.view(mx.uint16), act_ref.view(mx.uint16)).item())
    assert bool(mx.array_equal(act_mapped.view(mx.uint16), act_ref.view(mx.uint16)).item())


@pytest.mark.parametrize("length", [1, 8, 128])
def test_sparse_moe_phase5_parity(length: int) -> None:
    mx.random.seed(707 + length)
    cfg = TextConfig(
        hidden_size=256,
        intermediate_size=128,
        n_routed_experts=16,
        num_experts_per_tok=8,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
    )
    moe = SparseMoE(cfg)
    moe.gate_weight = (mx.random.normal((16, 256)) * 0.05).astype(mx.bfloat16)
    moe.e_score_correction_bias = (mx.random.normal((16,)) * 0.02).astype(mx.float32)
    for name in ("gate_proj", "up_proj", "down_proj"):
        lin = getattr(moe.switch_mlp, name)
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(mx.bfloat16)
    nn.quantize(
        moe.switch_mlp,
        group_size=64,
        bits=3,
        class_predicate=lambda _, m: isinstance(m, SwitchLinear),
    )
    mx.eval(moe.parameters())

    x = (mx.random.normal((1, length, 256)) * 0.5).astype(mx.bfloat16)
    out_ref = moe(x, use_fused=False)

    moe.fuse()
    mx.eval(moe.parameters())
    out_fused = moe(x, use_fused=True)
    mx.eval(out_ref, out_fused)

    max_diff = float(mx.max(mx.abs(out_fused.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert max_diff < 5e-2
    assert identity_inverse(length * 8).shape == (length * 8,)
