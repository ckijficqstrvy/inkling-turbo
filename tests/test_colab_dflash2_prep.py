"""Unit tests for Step 3 dataset prep, Colab Notebook integrity, and PyTorch DFlash 2 parity."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "colab") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "colab"))

from prepare_dflash2_dataset import (  # noqa: E402
    _build_synthetic_zhtw_json_prompts,
    has_simplified_only,
    is_contaminated,
    is_valid_prompt,
    text_fingerprint,
)


def test_dataset_cleaning_filters_and_decontamination() -> None:
    assert not has_simplified_only("請用繁體中文介紹台灣半導體產業與統一記憶體設計。")
    assert has_simplified_only("请用简体中文介绍台湾半导体产业。")
    assert is_valid_prompt("請用繁體中文詳細說明 Apple Silicon 統一記憶體架構如何改善推論頻寬。", "zh_tw")
    assert not is_valid_prompt("请说明人工智能的发展趋势与未来展望。", "zh_tw")
    assert not is_valid_prompt("Too short", "zh_tw")
    assert not is_valid_prompt("太短啦", "zh_tw")
    assert not is_valid_prompt("Write a clean Python implementation of a thread-safe LRU Cache using OrderedDict.", "code")
    assert is_contaminated("請回答以下數學問題：A bag has 5 red balls and 3 blue balls.")
    assert not is_contaminated("請寫一個 Python 非同步爬蟲並加上重試機制。")

    synth = _build_synthetic_zhtw_json_prompts(20)
    assert len(synth) == 20
    assert len({text_fingerprint(p) for p in synth}) == 20
    assert all(not is_contaminated(p) and not has_simplified_only(p) for p in synth)


def test_colab_notebook_valid_nbformat() -> None:
    nb_path = REPO_ROOT / "colab" / "dflash2_zhtw_finetune.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
    assert all("".join(c["source"]).strip() for c in code_cells)
    full_src = "\n".join("".join(c["source"]) for c in data["cells"])
    assert "dflash2_zhtw_finetune.py" in full_src
    assert "--stage generate" in full_src
    assert "--stage extract" in full_src
    assert "--stage train" in full_src


def test_dflash2_pytorch_mlx_key_and_forward_parity() -> None:
    torch = pytest.importorskip("torch")
    import mlx.core as mx
    import numpy as np

    from dflash2_pt import DFlash2Config as PTConfig, DFlash2DraftModelPT, configure_trainable_pt
    from inkling_turbo.dflash2 import DFlash2Config as MXConfig, DFlash2DraftModel as MXModel

    raw_cfg = {
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "intermediate_size": 256,
        "vocab_size": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 1024,
        "sliding_window": 64,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [1, 2, 3, 4],
            "mask_token_id": 15,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 32,
            "selector_top_k": 16,
            "final_logit_softcapping": 30.0,
        },
    }
    pt_model = DFlash2DraftModelPT(PTConfig.from_dict(raw_cfg)).eval()
    mx_model = MXModel(MXConfig.from_dict(raw_cfg), codebook_vocab=512)

    # Sync weights from PyTorch -> MLX
    np.random.seed(123)
    with torch.no_grad():
        for p in pt_model.parameters():
            p.copy_(torch.from_numpy((np.random.randn(*p.shape) * 0.05).astype(np.float32)))
    pt_sd = {k: v.detach().numpy() for k, v in pt_model.state_dict().items()}
    mx_sd = {
        (k if not k.endswith("_codebook") else f"{k}.weight"): mx.array(v, dtype=mx.float32)
        for k, v in pt_sd.items()
    }
    mx_model.load_weights(list(mx_sd.items()), strict=True)

    emb_np = (np.random.randn(512, 128) * 0.05).astype(np.float32)
    head_np = (np.random.randn(512, 128) * 0.05).astype(np.float32)
    inp_np = np.array([[5, 15, 15, 15, 15, 15, 15, 15]], dtype=np.int32)
    ctx_np = (np.random.randn(1, 24, 512) * 0.05).astype(np.float32)

    mx_model.embed_fn = lambda ids: mx.array(emb_np)[ids]
    mx_h = mx_model.hidden_states(mx.array(inp_np), mx.array(ctx_np), logits_start=1)
    mx.eval(mx_h)

    emb_pt = torch.from_numpy(emb_np)
    pt_h = pt_model.hidden_states(
        torch.from_numpy(inp_np),
        torch.from_numpy(ctx_np),
        lambda ids: torch.nn.functional.embedding(ids.long(), emb_pt),
        logits_start=1,
    )
    diff = np.max(np.abs(np.array(mx_h) - pt_h.detach().numpy()))
    assert diff < 1e-4, f"PyTorch vs MLX DFlash2 forward mismatch: {diff}"

    # Verify LoRA mode configures trainables cleanly
    n_train = configure_trainable_pt(pt_model, mode="lora", lora_rank=8, lora_alpha=16.0)
    assert n_train > 0
