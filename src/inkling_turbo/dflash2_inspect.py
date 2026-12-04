"""Read-only inspector for Strata's dflash2.safetensors draft weights."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any


DEFAULT_DFLASH2_PATH = Path(
    os.environ.get(
        "INKLING_DFLASH2_PATH",
        "models/incoai--Inkling-2-Mini-DFlash2/model.safetensors",
    )
)


def inspect_safetensors_header(path: Path = DEFAULT_DFLASH2_PATH) -> dict[str, Any]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))

    metadata = header.get("__metadata__", {})
    tensors = {
        k: {"dtype": v["dtype"], "shape": v["shape"]}
        for k, v in header.items()
        if k != "__metadata__"
    }
    return {
        "path": str(path),
        "size_mb": path.stat().st_size / (1024 * 1024),
        "metadata": metadata,
        "num_tensors": len(tensors),
        "tensors": tensors,
    }
