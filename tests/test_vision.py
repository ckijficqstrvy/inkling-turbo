"""Unit and synthetic model tests for Inkling2 Vision (`inkling2_vision`) and multimodal parsing."""

from __future__ import annotations

import base64
import io

import mlx.core as mx
import numpy as np
from PIL import Image

from inkling_turbo.config import Inkling2Config, VisionConfig
from inkling_turbo.dialect import extract_message_images, sanitize_messages_for_template
from inkling_turbo.vision import (
    Inkling2VisionModel,
    build_chunk_inputs_embeds,
    compute_axial_rope,
    compute_resized_dims,
    count_image_grid_tokens,
    decode_image_bytes,
    decode_image_uri,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
    preprocess_images,
)


def _make_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_preprocess_rgb_and_rgba_checkerboard_and_padding() -> None:
    # 1) Pure red 40x40 RGB -> exact 1 LM token, values normalized to +1 / -1
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    pv, grid = preprocess_images([rgb], patch_size=20, merge_size=2, max_side=1280, dtype=mx.float32)
    assert grid.tolist() == [[1, 1, 1]]
    assert pv.shape == (1, 40, 40, 3)
    np_pv = np.asarray(pv)
    assert np.allclose(np_pv[0, ..., 0], 1.0, atol=1e-4)
    assert np.allclose(np_pv[0, ..., 1:], -1.0, atol=1e-4)

    # 2) Transparent 16x16 RGBA -> composites onto 8x8 checkerboard (204 at (0,0), 153 at (0,8))
    # and pads bottom/right with -1.0 on 0..255 scale -> ((-1/255)-0.5)/0.5
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    pv2, grid2 = preprocess_images([rgba], patch_size=20, merge_size=2, max_side=1280, dtype=mx.float32)
    assert grid2.tolist() == [[1, 1, 1]]
    arr = np.asarray(pv2)[0]
    exp_204 = (204.0 / 255.0 - 0.5) / 0.5
    exp_153 = (153.0 / 255.0 - 0.5) / 0.5
    exp_pad = (-1.0 / 255.0 - 0.5) / 0.5
    assert np.allclose(arr[0, 0], exp_204, atol=1e-4)
    assert np.allclose(arr[0, 8], exp_153, atol=1e-4)
    assert np.allclose(arr[25, 25], exp_pad, atol=1e-4)


def test_max_side_resize_and_token_count() -> None:
    assert compute_resized_dims(400, 600, 1280) == (400, 600)  # never upscales
    nh, nw = compute_resized_dims(2560, 1280, 1280)
    assert nh * nw <= 1280 * 1280 + 2560
    assert abs((nh / nw) - 2.0) < 0.02

    im = Image.new("RGB", (85, 45), color=(10, 200, 30))
    uri = _make_png_b64(im)
    raw = decode_image_uri(uri)
    dec = decode_image_bytes(raw)
    assert dec.shape == (45, 85, 3)
    assert count_image_grid_tokens(raw, patch_size=20, merge_size=2, max_side=1280) == (1, 2, 3)


def test_bilinear_posemb_and_axial_rope_parity() -> None:
    # Identity on 32x32 patch grid (16x16 LM tokens with merge=2)
    patch_grid = np.array([[1, 32, 32]], dtype=np.int32)
    idx, w = get_vision_interpolation_indices_and_weights(
        patch_grid, num_grid_per_side=32, spatial_merge_size=2
    )
    assert idx.shape == (1024, 4)
    assert w.shape == (1024, 4)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
    # Top-left block-major patch (0,0) maps exactly to flat index 0 with weight 1.0
    assert idx[0, 0] == 0 and abs(w[0, 0] - 1.0) < 1e-6

    pos = get_vision_position_ids(np.array([[1, 2, 2], [1, 2, 4]], dtype=np.int32), spatial_merge_size=2)
    # Image 1: CLS (0,0) + 4 patches; Image 2: CLS (0,0) + 8 patches
    assert pos.shape == (1 + 4 + 1 + 8, 2)
    assert pos[0].tolist() == [0, 0]
    assert pos[1].tolist() == [1, 1]
    assert pos[5].tolist() == [0, 0]

    cos, sin = compute_axial_rope(pos, head_dim=64, rope_theta=10000.0)
    assert cos.shape == (14, 64)
    assert sin.shape == (14, 64)
    # CLS at (0,0) -> cos=1, sin=0 everywhere
    assert np.allclose(np.asarray(cos[0]), 1.0, atol=1e-6)
    assert np.allclose(np.asarray(sin[0]), 0.0, atol=1e-6)


def test_vision_model_batch_isolation_and_embed_scatter() -> None:
    cfg = VisionConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        mlp_ratio=2.0,
        native_patch_size=4,
        adapter_merge_size=2,
        posemb_grid_size=4,
        projection_hidden_dim=64,
        text_hidden_size=48,
    )
    vmodel = Inkling2VisionModel(cfg)

    img1 = np.full((8, 8, 3), 120, dtype=np.uint8)   # 1 LM token (4 patches)
    img2 = np.full((8, 16, 3), 240, dtype=np.uint8)  # 2 LM tokens (8 patches)
    pv_both, grid_both = preprocess_images([img1, img2], patch_size=4, merge_size=2, dtype=mx.float32)
    out_both = vmodel(pv_both, grid_both)
    mx.eval(out_both)
    assert out_both.shape == (3, 48)

    # Batched attention must isolate image 1 from image 2 cleanly (exact on CPU, Metal GEMM tol on GPU)
    pv_1, grid_1 = preprocess_images([img1], patch_size=4, merge_size=2, dtype=mx.float32)
    pv_2, grid_2 = preprocess_images([img2], patch_size=4, merge_size=2, dtype=mx.float32)
    with mx.stream(mx.cpu):
        cpu_both = vmodel(pv_both, grid_both)
        cpu_1 = vmodel(pv_1, grid_1)
        cpu_2 = vmodel(pv_2, grid_2)
        mx.eval(cpu_both, cpu_1, cpu_2)
        assert np.allclose(np.asarray(cpu_both[:1]), np.asarray(cpu_1), atol=1e-5)
        assert np.allclose(np.asarray(cpu_both[1:]), np.asarray(cpu_2), atol=1e-5)

    out_1 = vmodel(pv_1, grid_1)
    mx.eval(out_1)
    assert np.allclose(np.asarray(out_both[:1]), np.asarray(out_1), atol=5e-3)

    # Test build_chunk_inputs_embeds scatters image embeds cleanly
    def fake_embed(ids: mx.array) -> mx.array:
        return mx.broadcast_to(ids[..., None].astype(mx.float32), (*ids.shape, 48))

    chunk_ids = [10, 200054, 200054, 11, 200054]
    emb, cursor = build_chunk_inputs_embeds(fake_embed, chunk_ids, out_both, 0, image_token_id=200054)
    mx.eval(emb)
    assert cursor == 3
    assert emb.shape == (1, 5, 48)
    assert np.allclose(np.asarray(emb[0, 0]), 10.0)
    assert np.allclose(np.asarray(emb[0, 1:3]), np.asarray(out_both[:2]), atol=1e-6)
    assert np.allclose(np.asarray(emb[0, 3]), 11.0)
    assert np.allclose(np.asarray(emb[0, 4]), np.asarray(out_both[2]), atol=1e-6)


def test_dialect_multimodal_extraction_and_ollama_images() -> None:
    im = Image.new("RGB", (40, 40), color=(255, 0, 0))
    uri = _make_png_b64(im)
    raw_b64 = uri.split(",", 1)[1]

    msgs = [
        {"role": "user", "content": "What color is this?", "images": [raw_b64]},
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": uri},
                {"type": "input_text", "text": "And this?"},
            ],
        },
    ]
    clean = sanitize_messages_for_template(msgs)
    assert "images" not in clean[0]
    assert clean[0]["content"][0]["type"] == "image_url"
    extracted = extract_message_images(clean)
    assert len(extracted) == 2
    assert extracted[0].startswith("data:image/png;base64,")
    assert extracted[1] == uri

    full_cfg = Inkling2Config.from_dict(
        {
            "model_type": "inkling2_loop",
            "text_config": {"hidden_size": 2304},
            "vision_config": {"native_patch_size": 20, "adapter_merge_size": 2, "text_hidden_size": 2304},
        }
    )
    assert full_cfg.vision_config is not None
    assert full_cfg.vision_config.native_patch_size == 20
