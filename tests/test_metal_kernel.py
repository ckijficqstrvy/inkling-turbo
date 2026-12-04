"""Verify Apple M5 Metal availability and custom mx.fast.metal_kernel execution."""

from __future__ import annotations

import mlx.core as mx


def test_metal_device_and_custom_kernel() -> None:
    assert mx.metal.is_available(), "Metal must be available on Apple M5"
    info = mx.device_info()
    assert "Apple" in info["device_name"]

    kernel = mx.fast.metal_kernel(
        name="test_softcapped_swiglu_smoke",
        input_names=["up", "gate"],
        output_names=["out"],
        source=r"""
            uint i = thread_position_in_grid.x;
            float g = (float)gate[i];
            float u = (float)up[i];
            float sg = metal::tanh(g / 4.0f) * 4.0f * (1.0f / (1.0f + metal::exp(-g)));
            float su = metal::tanh(u / 25.0f) * 25.0f;
            out[i] = (T)(sg * su);
        """,
    )

    mx.random.seed(42)
    up = mx.random.normal((1024,), dtype=mx.bfloat16)
    gate = mx.random.normal((1024,), dtype=mx.bfloat16)
    out = kernel(
        inputs=[up, gate],
        template=[("T", mx.bfloat16)],
        grid=(1024, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1024,)],
        output_dtypes=[mx.bfloat16],
    )[0]

    up_f = up.astype(mx.float32)
    gate_f = gate.astype(mx.float32)
    ref = (
        mx.tanh(gate_f / 4.0)
        * 4.0
        * mx.sigmoid(gate_f)
        * mx.tanh(up_f / 25.0)
        * 25.0
    ).astype(mx.bfloat16)
    mx.eval(out, ref)
    diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
    assert diff < 2e-2, f"Custom Metal kernel mismatch: max_diff={diff}"
