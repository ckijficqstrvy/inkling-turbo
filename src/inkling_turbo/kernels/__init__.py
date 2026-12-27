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
    gather_qmv,
    identity_inverse,
    pair_order,
    supported as verify_gather_supported,
)

__all__ = [
    "gather_qmv",
    "identity_inverse",
    "kernels_available",
    "pair_order",
    "sort_routes",
    "sorted_gather_qmm_nax",
    "sorted_gather_qmm_softcapped_swiglu_nax",
    "verify_gather_supported",
]


def kernels_available() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()
