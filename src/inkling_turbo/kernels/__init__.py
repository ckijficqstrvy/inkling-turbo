"""Custom Metal 4 / MSL kernels for Inkling-2-Mini on Apple M5."""

from __future__ import annotations

import mlx.core as mx


def kernels_available() -> bool:
    return mx.default_device() == mx.gpu and mx.metal.is_available()
