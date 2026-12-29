# SPDX-License-Identifier: Apache-2.0
"""Native MLX Inkling2 Vision Transformer (`inkling2_vision`) and image preprocessing."""

from __future__ import annotations

import base64
import ctypes
import ctypes.util
import hashlib
import io
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import VisionConfig

MAX_IMAGE_PIXELS = 50_000_000  # 50 MP decompression-bomb guard (~200 MB RGBA cap)

try:
    from PIL import Image, ImageOps

    _HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    _HAS_PIL = False


def decode_image_uri(uri_or_path: str, *, allow_local_paths: bool = False) -> bytes:
    """Decode inline `data:image/...;base64,...` URI (or raw base64 / optional local path)."""
    text = uri_or_path.strip()
    if text.startswith("data:image/"):
        if ";base64," not in text:
            raise ValueError("Image data URI must use base64 encoding")
        b64_part = text.split(";base64,", 1)[1]
        return base64.b64decode(b64_part)
    if allow_local_paths:
        p = Path(text).expanduser()
        if p.is_file():
            return p.read_bytes()
    if not text.startswith(("http://", "https://", "file:", "/", "\\")):
        return base64.b64decode(text)
    raise ValueError("Only inline base64 data:image/... URIs are allowed")


def _decode_image_imageio_macos(raw: bytes) -> np.ndarray:
    """Zero-dependency macOS ImageIO/CoreGraphics fallback decoder when Pillow is unavailable."""
    cf_path = ctypes.util.find_library("CoreFoundation")
    iio_path = ctypes.util.find_library("ImageIO")
    cg_path = ctypes.util.find_library("CoreGraphics")
    if not (cf_path and iio_path and cg_path):
        raise RuntimeError("Pillow is not installed and macOS ImageIO libraries were not found")

    cf = ctypes.CDLL(cf_path)
    iio = ctypes.CDLL(iio_path)
    cg = ctypes.CDLL(cg_path)

    cf.CFDataCreate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
    cf.CFDataCreate.restype = ctypes.c_void_p
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None

    iio.CGImageSourceCreateWithData.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    iio.CGImageSourceCreateWithData.restype = ctypes.c_void_p
    iio.CGImageSourceCreateImageAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    iio.CGImageSourceCreateImageAtIndex.restype = ctypes.c_void_p

    cg.CGImageGetWidth.argtypes = [ctypes.c_void_p]
    cg.CGImageGetWidth.restype = ctypes.c_size_t
    cg.CGImageGetHeight.argtypes = [ctypes.c_void_p]
    cg.CGImageGetHeight.restype = ctypes.c_size_t
    cg.CGColorSpaceCreateDeviceRGB.argtypes = []
    cg.CGColorSpaceCreateDeviceRGB.restype = ctypes.c_void_p
    cg.CGColorSpaceRelease.argtypes = [ctypes.c_void_p]
    cg.CGColorSpaceRelease.restype = None

    class CGRect(ctypes.Structure):
        _fields_ = [
            ("x", ctypes.c_double),
            ("y", ctypes.c_double),
            ("w", ctypes.c_double),
            ("h", ctypes.c_double),
        ]

    cg.CGBitmapContextCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    cg.CGBitmapContextCreate.restype = ctypes.c_void_p
    cg.CGContextDrawImage.argtypes = [ctypes.c_void_p, CGRect, ctypes.c_void_p]
    cg.CGContextDrawImage.restype = None
    cg.CGContextRelease.argtypes = [ctypes.c_void_p]
    cg.CGContextRelease.restype = None
    cg.CGImageRelease.argtypes = [ctypes.c_void_p]
    cg.CGImageRelease.restype = None

    buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    cf_data = cf.CFDataCreate(None, ctypes.byref(buf), len(raw))
    if not cf_data:
        raise ValueError("Failed to create CFData from image bytes")
    src = None
    img = None
    cs = None
    ctx = None
    try:
        src = iio.CGImageSourceCreateWithData(cf_data, None)
        if not src:
            raise ValueError("Unsupported or corrupted image bytes")
        img = iio.CGImageSourceCreateImageAtIndex(src, 0, None)
        if not img:
            raise ValueError("Failed to decode image frame 0")
        w = int(cg.CGImageGetWidth(img))
        h = int(cg.CGImageGetHeight(img))
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid decoded image size: {w}x{h}")
        if w * h > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image dimensions {w}x{h} exceed safety limit ({MAX_IMAGE_PIXELS} pixels)")
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        cs = cg.CGColorSpaceCreateDeviceRGB()
        # kCGImageAlphaLast | kCGBitmapByteOrder32Big = 3
        ctx = cg.CGBitmapContextCreate(rgba.ctypes.data, w, h, 8, w * 4, cs, 3)
        if not ctx:
            raise RuntimeError("Failed to create CGBitmapContext")
        cg.CGContextDrawImage(ctx, CGRect(0.0, 0.0, float(w), float(h)), img)
        return rgba
    finally:
        if ctx:
            cg.CGContextRelease(ctx)
        if cs:
            cg.CGColorSpaceRelease(cs)
        if img:
            cg.CGImageRelease(img)
        if src:
            cf.CFRelease(src)
        cf.CFRelease(cf_data)


def decode_image_bytes(raw: bytes) -> np.ndarray:
    """Decode encoded image bytes into uint8 `(H, W, 3)` RGB or `(H, W, 4)` RGBA ndarray."""
    if _HAS_PIL and Image is not None and ImageOps is not None:
        with Image.open(io.BytesIO(raw)) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid decoded image size: {w}x{h}")
            if w * h > MAX_IMAGE_PIXELS:
                raise ValueError(f"Image dimensions {w}x{h} exceed safety limit ({MAX_IMAGE_PIXELS} pixels)")
            im = ImageOps.exif_transpose(im)
            has_alpha = bool(
                getattr(im, "has_transparency_data", False)
                or im.mode in ("RGBA", "LA", "PA")
                or (im.mode == "P" and "transparency" in im.info)
            )
            converted = im.convert("RGBA" if has_alpha else "RGB")
            return np.asarray(converted, dtype=np.uint8).copy()
    return _decode_image_imageio_macos(raw)


def _composite_rgba_checkerboard(rgba: np.ndarray) -> np.ndarray:
    """Composite RGBA onto Inkling2's 8x8 checkerboard (204 / 153) matching HF Inkling2ImageProcessor."""
    h, w, _ = rgba.shape
    rows = np.arange(h, dtype=np.int32)[:, None] // 8
    cols = np.arange(w, dtype=np.int32)[None, :] // 8
    bg = np.where((rows + cols) % 2 == 0, 204, 153)[..., None]
    arr = rgba.astype(np.int32)
    alpha = arr[..., 3:4]
    rgb = (arr[..., :3] * alpha + bg * (255 - alpha) + 127) // 255
    return rgb.astype(np.uint8)


def _resize_rgb(img: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    if _HAS_PIL and Image is not None:
        pil_im = Image.fromarray(img, mode="RGB")
        resized = pil_im.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)
        return np.asarray(resized, dtype=np.uint8)
    # Bilinear fallback using numpy if Pillow is absent
    old_h, old_w, _ = img.shape
    y_coords = np.linspace(0, old_h - 1, new_h, dtype=np.float32)
    x_coords = np.linspace(0, old_w - 1, new_w, dtype=np.float32)
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, old_h - 1)
    x1 = np.minimum(x0 + 1, old_w - 1)
    wy = (y_coords - y0)[:, None, None]
    wx = (x_coords - x0)[None, :, None]
    f = img.astype(np.float32)
    top = f[y0[:, None], x0[None, :]] * (1.0 - wx) + f[y0[:, None], x1[None, :]] * wx
    bot = f[y1[:, None], x0[None, :]] * (1.0 - wx) + f[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def compute_resized_dims(h: int, w: int, max_side: int) -> tuple[int, int]:
    """Compute aspect-preserving dimensions capped at `max_side * max_side` pixels (never upscales)."""
    if max_side > 0 and h * w > max_side * max_side:
        scale = math.sqrt((max_side * max_side) / float(h * w))
        return max(1, round(h * scale)), max(1, round(w * scale))
    return h, w


def count_image_grid_tokens(
    raw: bytes,
    *,
    patch_size: int = 20,
    merge_size: int = 2,
    max_side: int = 1280,
) -> tuple[int, int, int]:
    """Return `(1, rows, cols)` LM image token grid without running full pixel normalization."""
    if _HAS_PIL and Image is not None and ImageOps is not None:
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
    else:
        arr = decode_image_bytes(raw)
        h, w = arr.shape[:2]
    h, w = compute_resized_dims(h, w, max_side)
    cell = patch_size * merge_size
    return (1, math.ceil(h / cell), math.ceil(w / cell))


def preprocess_images(
    images: Sequence[np.ndarray],
    *,
    patch_size: int = 20,
    merge_size: int = 2,
    max_side: int = 1280,
    dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, np.ndarray]:
    """Preprocess decoded RGB/RGBA images into Inkling2 `pixel_values` & `image_grid_thw`."""
    if not images:
        raise ValueError("images must be non-empty")

    cell = patch_size * merge_size
    blocks_list: list[np.ndarray] = []
    grid_thw: list[list[int]] = []

    for arr in images:
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.ndim != 3:
            raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

        if arr.shape[2] == 4:
            rgb = _composite_rgba_checkerboard(arr)
        elif arr.shape[2] == 3:
            rgb = arr.astype(np.uint8, copy=False)
        else:
            rgb = arr[..., :3].astype(np.uint8, copy=False)

        h, w = rgb.shape[:2]
        new_h, new_w = compute_resized_dims(h, w, max_side)
        if (new_h, new_w) != (h, w):
            rgb = _resize_rgb(rgb, new_h, new_w)
            h, w = new_h, new_w

        rows = math.ceil(h / cell)
        cols = math.ceil(w / cell)
        pad_h = rows * cell
        pad_w = cols * cell

        # Pad on 0-255 scale with -1.0 before rescale/normalize (matches Inkling2ImageProcessor)
        padded = np.full((pad_h, pad_w, 3), -1.0, dtype=np.float32)
        padded[:h, :w, :] = rgb.astype(np.float32)
        normed = (padded / 255.0 - 0.5) / 0.5

        blocks = (
            normed.reshape(rows, cell, cols, cell, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(rows * cols, cell, cell, 3)
        )
        blocks_list.append(blocks)
        grid_thw.append([1, rows, cols])

    pixel_values = mx.array(np.concatenate(blocks_list, axis=0), dtype=dtype)
    return pixel_values, np.asarray(grid_thw, dtype=np.int32)


def _bilinear_axis_taps_weights(
    index: np.ndarray, size: np.ndarray, side: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact numpy match to `transformers.vision_utils._interpolation_axis_taps_weights` (bilinear, align_corners=False)."""
    src = (index.astype(np.float32) + 0.5) * float(side) / size.astype(np.float32) - 0.5
    floor = np.floor(src)
    offsets = np.array([0, 1], dtype=np.int32)
    raw_taps = floor.astype(np.int32)[:, None] + offsets[None, :]
    taps = np.clip(raw_taps, 0, side - 1)
    distance = np.abs(src[:, None] - floor[:, None] - offsets[None, :])
    weights = np.maximum(1.0 - distance, 0.0).astype(np.float32)
    return taps, weights


def get_vision_interpolation_indices_and_weights(
    patch_grid_thw: np.ndarray,
    num_grid_per_side: int = 32,
    spatial_merge_size: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bilinear position embedding gather indices `(total_patches, 4)` and weights."""
    counts = patch_grid_thw[:, 0] * patch_grid_thw[:, 1] * patch_grid_thw[:, 2]
    total = int(counts.sum())
    heights = np.repeat(patch_grid_thw[:, 1], counts)
    widths = np.repeat(patch_grid_thw[:, 2], counts)
    cum = np.concatenate([[0], np.cumsum(counts)[:-1]])
    starts = np.repeat(cum, counts)
    within = (np.arange(total, dtype=np.int32) - starts) % (heights * widths)

    m = spatial_merge_size
    blocks_w = widths // m
    in_col = within % m
    in_row = (within // m) % m
    block_col = (within // (m * m)) % blocks_w
    block_row = within // (m * m * blocks_w)
    row = block_row * m + in_row
    col = block_col * m + in_col

    h_taps, h_weights = _bilinear_axis_taps_weights(row, heights, num_grid_per_side)
    w_taps, w_weights = _bilinear_axis_taps_weights(col, widths, num_grid_per_side)
    indices = (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    return indices.astype(np.int32), weights.astype(np.float32)


def get_vision_position_ids(
    patch_grid_thw: np.ndarray,
    spatial_merge_size: int = 2,
) -> np.ndarray:
    """Compute 2D `(row, col)` position IDs for each image token (CLS at `(0,0)`, patches 1-indexed)."""
    m = spatial_merge_size
    parts: list[np.ndarray] = []
    for t, h, w in patch_grid_thw.tolist():
        h_grid = np.arange(h, dtype=np.int32)[:, None].repeat(w, axis=1)
        w_grid = np.arange(w, dtype=np.int32)[None, :].repeat(h, axis=0)
        h_flat = h_grid.reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
        w_flat = w_grid.reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
        patch_pos = np.stack([h_flat + 1, w_flat + 1], axis=-1)
        if t > 1:
            patch_pos = np.tile(patch_pos, (t, 1))
        cls_pos = np.zeros((1, 2), dtype=np.int32)
        parts.append(cls_pos)
        parts.append(patch_pos)
    return np.concatenate(parts, axis=0)


def compute_axial_rope(
    position_ids: np.ndarray,
    *,
    head_dim: int = 64,
    rope_theta: float = 10000.0,
) -> tuple[mx.array, mx.array]:
    """Compute 2D axial RoPE `(cos, sin)` of shape `(seq_len, head_dim)`, matching HF `[freq_w, freq_h]` order."""
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / float(spatial_dim))
    )
    freqs = position_ids[..., None].astype(np.float32) * inv_freq[None, None, :]
    freq_h = freqs[:, 0, :]
    freq_w = freqs[:, 1, :]
    # Width frequencies first, then height frequencies, repeated pairwise for interleaved rotation
    angles = np.repeat(np.concatenate([freq_w, freq_h], axis=-1), 2, axis=-1)
    return mx.array(np.cos(angles), dtype=mx.float32), mx.array(np.sin(angles), dtype=mx.float32)


def _rotate_pairwise(x: mx.array) -> mx.array:
    orig = x.shape
    xp = x.reshape(*orig[:-1], -1, 2)
    x1 = xp[..., 0]
    x2 = xp[..., 1]
    return mx.stack((-x2, x1), axis=-1).reshape(orig)


def _apply_vision_rope(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, mx.array]:
    # q, k: (1, num_heads, seq_len, head_dim); cos, sin: (seq_len, head_dim)
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    q_emb = qf * c + _rotate_pairwise(qf) * s
    k_emb = kf * c + _rotate_pairwise(kf) * s
    return q_emb.astype(orig_q_dtype), k_emb.astype(orig_k_dtype)


class Inkling2VisionEmbeddings(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.patch_size = config.native_patch_size
        self.merge_size = config.adapter_merge_size
        self.grid_size = config.posemb_grid_size
        self.patch_embedding = nn.Linear(
            config.num_channels * (self.patch_size**2),
            config.hidden_size,
            bias=False,
        )
        self.position_embedding = mx.zeros((self.grid_size**2, config.hidden_size))
        self.class_embedding = mx.zeros((config.hidden_size,))
        self.cls_position_embedding = mx.zeros((config.hidden_size,))

    def __call__(
        self,
        pixel_values: mx.array,
        patch_grid_thw: np.ndarray,
    ) -> mx.array:
        m, p = self.merge_size, self.patch_size
        c = pixel_values.shape[-1]
        # pixel_values: (total_lm_tokens, m*p, m*p, c) -> (total_patches, c*p*p)
        patches = pixel_values.reshape(-1, m, p, m, p, c).swapaxes(2, 3)
        patches = patches.reshape(-1, c * p * p)
        patch_emb = self.patch_embedding(patches)

        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            patch_grid_thw,
            num_grid_per_side=self.grid_size,
            spatial_merge_size=m,
        )
        pos_idx_mx = mx.array(interp_idx, dtype=mx.int32)
        pos_w_mx = mx.array(interp_w, dtype=mx.float32)[..., None]
        gathered = self.position_embedding[pos_idx_mx].astype(mx.float32)
        pos_emb = mx.sum(gathered * pos_w_mx, axis=1).astype(patch_emb.dtype)
        patch_emb = patch_emb + pos_emb

        cls_tok = (self.class_embedding + self.cls_position_embedding).astype(patch_emb.dtype)[None, :]
        counts = (patch_grid_thw[:, 0] * patch_grid_thw[:, 1] * patch_grid_thw[:, 2]).tolist()
        pieces: list[mx.array] = []
        offset = 0
        for cnt in counts:
            pieces.append(cls_tok)
            pieces.append(patch_emb[offset : offset + cnt])
            offset += cnt
        return mx.concatenate(pieces, axis=0)


class Inkling2VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def __call__(
        self,
        hidden_states: mx.array,
        seg_lengths: Sequence[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        seq_len = hidden_states.shape[0]
        q = self.q_proj(hidden_states).reshape(seq_len, self.num_heads, self.head_dim).swapaxes(0, 1)[None, ...]
        k = self.k_proj(hidden_states).reshape(seq_len, self.num_heads, self.head_dim).swapaxes(0, 1)[None, ...]
        v = self.v_proj(hidden_states).reshape(seq_len, self.num_heads, self.head_dim).swapaxes(0, 1)[None, ...]

        q, k = _apply_vision_rope(q, k, cos, sin)

        if len(seg_lengths) == 1:
            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=None)
        else:
            outs: list[mx.array] = []
            pos = 0
            for ln in seg_lengths:
                end = pos + ln
                outs.append(
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, pos:end, :],
                        k[:, :, pos:end, :],
                        v[:, :, pos:end, :],
                        scale=self.scaling,
                        mask=None,
                    )
                )
                pos = end
            attn_out = mx.concatenate(outs, axis=2)

        out = attn_out[0].swapaxes(0, 1).reshape(seq_len, self.embed_dim)
        return self.out_proj(out)


class Inkling2VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        inter = config.intermediate_size or int(config.hidden_size * config.mlp_ratio)
        self.fc1 = nn.Linear(config.hidden_size, inter, bias=True)
        self.fc2 = nn.Linear(inter, config.hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class Inkling2VisionEncoderLayer(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.self_attn = Inkling2VisionAttention(config)
        self.mlp = Inkling2VisionMLP(config)
        self.layernorm_before = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.lambda_1 = mx.full((config.hidden_size,), config.layer_scale_init_value)
        self.lambda_2 = mx.full((config.hidden_size,), config.layer_scale_init_value)

    def __call__(
        self,
        x: mx.array,
        seg_lengths: Sequence[int],
        cos: mx.array,
        sin: mx.array,
    ) -> mx.array:
        attn_res = self.self_attn(self.layernorm_before(x), seg_lengths, cos, sin)
        x = x + self.lambda_1.astype(attn_res.dtype) * attn_res
        mlp_res = self.mlp(self.layernorm_after(x))
        return x + self.lambda_2.astype(mlp_res.dtype) * mlp_res


class VisionEmbeddingCache:
    """Thread-safe SHA-256 LRU cache avoiding redundant 23-layer Vision Tower passes across multi-turn chats."""

    def __init__(self, max_entries: int = 16, max_bytes: int = 128 * 1024 * 1024) -> None:
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[mx.array, int]] = OrderedDict()
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(pixel_values: mx.array, image_grid_thw: np.ndarray) -> str:
        mx.eval(pixel_values)
        pv_np = np.asarray(pixel_values.astype(mx.float32))
        grid_np = np.asarray(image_grid_thw, dtype=np.int32)
        h = hashlib.sha256()
        h.update(str(pv_np.shape).encode("ascii"))
        h.update(grid_np.tobytes())
        h.update(pv_np.tobytes())
        return h.hexdigest()

    def get(self, key: str) -> Optional[mx.array]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self.misses += 1
                return None
            self.hits += 1
            self._entries.move_to_end(key)
            return item[0]

    def put(self, key: str, embeds: mx.array) -> None:
        nbytes = int(embeds.nbytes)
        if nbytes > self._max_bytes:
            return
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self._total_bytes -= old[1]
            self._entries[key] = (embeds, nbytes)
            self._total_bytes += nbytes
            while len(self._entries) > self._max_entries or self._total_bytes > self._max_bytes:
                _, (_, ev_bytes) = self._entries.popitem(last=False)
                self._total_bytes -= ev_bytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


class Inkling2VisionModel(nn.Module):
    """MLX implementation of Inkling2VisionModel matching `vision_tower.*` safetensors layout."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = Inkling2VisionEmbeddings(config)
        self.pre_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = [Inkling2VisionEncoderLayer(config) for _ in range(config.num_hidden_layers)]
        merged_dim = (config.adapter_merge_size**2) * config.hidden_size
        self.proj_in = nn.Linear(merged_dim, config.projection_hidden_dim, bias=config.projector_bias)
        self.proj_out = nn.Linear(
            config.projection_hidden_dim, config.text_hidden_size, bias=config.projector_bias
        )
        self._embed_cache = VisionEmbeddingCache()

    def __call__(
        self,
        pixel_values: mx.array,
        image_grid_thw: np.ndarray,
        *,
        use_cache: bool = False,
    ) -> mx.array:
        """Encode preprocessed image patches into LM space embeddings `(total_lm_tokens, text_hidden_size)`."""
        cache_key: Optional[str] = None
        if use_cache:
            cache_key = VisionEmbeddingCache.make_key(pixel_values, image_grid_thw)
            cached = self._embed_cache.get(cache_key)
            if cached is not None:
                return cached

        merge = self.config.adapter_merge_size
        patch_grid_thw = np.asarray(image_grid_thw, dtype=np.int32) * np.array([[1, merge, merge]], dtype=np.int32)
        counts = (patch_grid_thw[:, 0] * patch_grid_thw[:, 1] * patch_grid_thw[:, 2]).tolist()
        seg_lengths = [c + 1 for c in counts]  # +1 for prepended CLS token per image

        hidden = self.embeddings(pixel_values, patch_grid_thw)
        hidden = self.pre_layernorm(hidden)

        pos_ids = get_vision_position_ids(patch_grid_thw, spatial_merge_size=merge)
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        cos, sin = compute_axial_rope(pos_ids, head_dim=head_dim, rope_theta=self.config.rope_theta)

        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, seg_lengths, cos, sin)
            if (i + 1) % 6 == 0:
                mx.eval(hidden)

        # Strip each image's prepended CLS token before 2x2 spatial merge projection
        patch_chunks: list[mx.array] = []
        pos = 0
        for ln in seg_lengths:
            patch_chunks.append(hidden[pos + 1 : pos + ln])
            pos += ln
        patch_states = mx.concatenate(patch_chunks, axis=0)
        merged = patch_states.reshape(-1, (merge**2) * self.config.hidden_size)
        out = self.proj_out(nn.gelu(self.proj_in(merged)))
        if use_cache and cache_key is not None:
            mx.eval(out)
            self._embed_cache.put(cache_key, out)
        return out


def build_chunk_inputs_embeds(
    embed_fn: Any,
    chunk_ids: list[int],
    image_embeds: mx.array,
    cursor: int,
    image_token_id: int = 200054,
) -> tuple[mx.array, int]:
    """Build `[1, len(chunk_ids), D]` embeddings with `image_embeds` placed at `image_token_id` slots."""
    base = embed_fn(mx.array([chunk_ids], dtype=mx.int32))
    positions = [idx for idx, tid in enumerate(chunk_ids) if tid == image_token_id]
    if not positions:
        return base, cursor

    n_slots = len(positions)
    img_slice = image_embeds[cursor : cursor + n_slots].astype(base.dtype)
    if img_slice.shape[0] != n_slots:
        raise ValueError(
            f"Image embedding slice length {img_slice.shape[0]} does not match slot count {n_slots}"
        )

    # Assemble via contiguous slices for compatibility across all MLX array backends
    segments: list[mx.array] = []
    pos = 0
    img_idx = 0
    total = len(chunk_ids)
    while pos < total:
        if img_idx < n_slots and pos == positions[img_idx]:
            run_end = img_idx + 1
            while run_end < n_slots and positions[run_end] == positions[run_end - 1] + 1:
                run_end += 1
            segments.append(img_slice[img_idx:run_end])
            pos += run_end - img_idx
            img_idx = run_end
        else:
            next_img = positions[img_idx] if img_idx < n_slots else total
            segments.append(base[0, pos:next_img])
            pos = next_img

    combined = mx.concatenate(segments, axis=0)[None, :, :]
    return combined, cursor + n_slots
