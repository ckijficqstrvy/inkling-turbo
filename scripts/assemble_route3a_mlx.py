# SPDX-License-Identifier: Apache-2.0
"""Assemble standalone MLX 2-bit / mixed 2+3-bit Inkling-2-Mini checkpoints locally on Apple Silicon.

Merges Colab Route 3A per-layer 2-bit GPTQ+AWQ safetensors patches (`layer_XX_b2.safetensors`)
with untouched dense/embed/lm_head/vision/3-bit tensors from `models/VisualInference--Inkling-2-Mini-MLX-3bit`,
producing a drop-in MLX checkpoint directory ready for `load_bundle(...)` with updated `config.json`
and `model.safetensors.index.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble standalone Route 3A MLX 2-bit / mixed checkpoint")
    parser.add_argument("--base-dir", type=Path, default=Path("models/VisualInference--Inkling-2-Mini-MLX-3bit"))
    parser.add_argument("--patch-dir", type=Path, required=True, help="Dir containing layer_XX_b2.safetensors")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--layers-2bit",
        type=str,
        default="0-23",
        help="Comma-separated layer IDs or ranges to replace with 2-bit GPTQ+AWQ (e.g. '0-23' or '1-5,6-17,19-22')",
    )
    parser.add_argument("--shard-max-gib", type=float, default=3.8)
    args = parser.parse_args()

    layers_2bit: set[int] = set()
    for part in args.layers_2bit.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            layers_2bit.update(range(int(lo), int(hi) + 1))
        else:
            layers_2bit.add(int(part))

    t0 = time.perf_counter()
    base_dir: Path = args.base_dir
    patch_dir: Path = args.patch_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all base shards + replace selected layers' MoE switch_mlp weights with 2-bit patches
    base_idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    base_shards = sorted(set(base_idx["weight_map"].values()))

    patch_tensors: dict[str, mx.array] = {}
    for li in sorted(layers_2bit):
        pf = patch_dir / f"layer_{li:02d}_b2.safetensors"
        if not pf.exists():
            raise FileNotFoundError(f"Missing 2-bit layer patch: {pf}")
        loaded = mx.load(str(pf))
        for k, v in loaded.items():
            patch_tensors[k] = v

    print(
        f"[assemble] Replacing {len(layers_2bit)} layers ({len(patch_tensors)} tensors) with 2-bit GPTQ+AWQ -> {out_dir}",
        flush=True,
    )

    all_weights: dict[str, mx.array] = {}
    for sname in base_shards:
        sw = mx.load(str(base_dir / sname))
        for k, v in sw.items():
            if k in patch_tensors:
                all_weights[k] = patch_tensors[k]
            else:
                all_weights[k] = v

    # Shard cleanly into <= shard_max_gib safetensors files
    max_bytes = int(args.shard_max_gib * (1024**3))
    shards: list[dict[str, mx.array]] = []
    cur: dict[str, mx.array] = {}
    cur_bytes = 0
    total_bytes = 0
    for k in sorted(all_weights.keys()):
        v = all_weights[k]
        nb = int(v.nbytes)
        total_bytes += nb
        if cur and cur_bytes + nb > max_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = v
        cur_bytes += nb
    if cur:
        shards.append(cur)

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    for si, sd in enumerate(shards, 1):
        sname = f"model-{si:05d}-of-{n_shards:05d}.safetensors"
        mx.save_safetensors(str(out_dir / sname), sd)
        for k in sd.keys():
            weight_map[k] = sname
        print(f"  [assemble] Wrote {sname} ({sum(int(v.nbytes) for v in sd.values())/(1024**3):.2f} GiB)", flush=True)

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )

    # Update config.json per-layer quantization metadata cleanly
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    for qkey in ("quantization", "quantization_config"):
        qcfg = cfg.get(qkey)
        if isinstance(qcfg, dict):
            for li in layers_2bit:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    full_k = f"language_model.model.layers.{li}.mlp.switch_mlp.{proj}"
                    qcfg[full_k] = {"group_size": 64, "bits": 2, "mode": "affine"}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=4, ensure_ascii=False), encoding="utf-8")

    # Copy tokenizer, chat template, and supporting json/txt files
    for extra in base_dir.iterdir():
        if extra.is_file() and not extra.name.endswith(".safetensors") and extra.name not in (
            "config.json",
            "model.safetensors.index.json",
        ):
            shutil.copy2(extra, out_dir / extra.name)

    text_bytes = sum(int(v.nbytes) for k, v in all_weights.items() if k.startswith("language_model."))
    print(
        f"[assemble] DONE in {time.perf_counter()-t0:.1f}s | total={total_bytes/(1024**3):.2f} GiB "
        f"(text={text_bytes/(1024**3):.2f} GiB) | 2-bit layers={sorted(layers_2bit)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
