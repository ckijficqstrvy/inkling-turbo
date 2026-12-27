# SPDX-License-Identifier: Apache-2.0
"""Read-only inspector for DFlash 2 safetensors draft weights."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Optional

from .env import get_settings


DEFAULT_DFLASH2_PATH = get_settings().dflash2_path


def inspect_safetensors_header(path: Optional[Path] = None) -> dict[str, Any]:
    target_path = path if path is not None else get_settings().dflash2_path
    with target_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))

    metadata = header.get("__metadata__", {})
    tensors = {
        k: {"dtype": v["dtype"], "shape": v["shape"]}
        for k, v in header.items()
        if k != "__metadata__"
    }
    return {
        "path": str(target_path),
        "size_mb": target_path.stat().st_size / (1024 * 1024),
        "metadata": metadata,
        "num_tensors": len(tensors),
        "tensors": tensors,
    }
