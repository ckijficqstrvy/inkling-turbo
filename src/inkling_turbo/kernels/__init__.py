# SPDX-License-Identifier: Apache-2.0
"""Custom Metal 4 / MSL kernels for Inkling-2-Mini on Apple M5."""

from __future__ import annotations

import mlx.core as mx

from .moe_nax import (
    sort_routes,
    sorted_gather_qmm_nax,
    sorted_gather_qmm_softcapped_swiglu_nax,
)
from .moe_verify import (
    gather_qmm_grouped_b2,
    gather_qmm_grouped_b3,
    gather_qmm_grouped_softcapped_swiglu_b2,
    gather_qmv,
    grouped_b2_supported,
    grouped_b3_supported,
    identity_inverse,
    pair_order,
    pair_order_and_chunks,
    supported as verify_gather_supported,
)

__all__ = [
    "gather_qmm_grouped_b2",
    "gather_qmm_grouped_b3",
    "gather_qmm_grouped_softcapped_swiglu_b2",
    "gather_qmv",
    "grouped_b2_supported",
    "grouped_b3_supported",
    "identity_inverse",
    "kernels_available",
    "pair_order",
    "pair_order_and_chunks",
    "sort_routes",
    "sorted_gather_qmm_nax",
    "sorted_gather_qmm_softcapped_swiglu_nax",
    "verify_gather_supported",
]


def kernels_available() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()
