"""Phase 3B unit tests: compact top-p rejection sampling, compiled conv, top-p DRAM elision, and distilled drafter."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_map
import pytest

from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.dflash2 import _grouped_dynamic_convolve, load_dflash2_draft
from inkling_turbo.env import get_settings
from inkling_turbo.generate import generate
from inkling_turbo.loader import DEFAULT_MODEL_REPO, LOCAL_MODEL_DIR, load_bundle
from inkling_turbo.model import Inkling2LoopForCausalLM, _apply_top_p_elision
from inkling_turbo.speculative import (
    _compact_rejection_sample,
    _compact_topp_probs,
    _sampling_probs,
    speculative_generate,
)

DISTILLED_DIR = get_settings().distill_out_dir


def test_compact_rejection_sample_topp_parity() -> None:
    mx.random.seed(101)
    # Create peaked logits over vocab=4096 so top-256 easily covers top_p=0.95
    logits = mx.random.normal((1, 8, 4096), dtype=mx.float32) * 0.4
    boost = mx.zeros((1, 8, 4096), dtype=mx.float32)
    hot_idx = mx.arange(64)[None, None, :] * 17
    boost = mx.put_along_axis(boost, hot_idx, mx.full((1, 8, 64), 8.0, mx.float32), axis=-1)
    logits = logits + boost

    for temp in (0.7, 1.0):
        ref = _sampling_probs(logits, temp, top_p=0.95)
        compact = _compact_topp_probs(logits, temp, top_p=0.95, k_p=256)
        assert compact is not None
        kept_idx, norm_vals = compact
        reconstructed = mx.put_along_axis(mx.zeros_like(ref), kept_idx, norm_vals, axis=-1)
        mx.eval(ref, reconstructed)
        diff = mx.max(mx.abs(ref - reconstructed)).item()
        assert diff < 1e-5, f"Compact top-p mismatch at T={temp}: {diff}"

        d_idx = kept_idx[:, :7, :16]
        d_probs = mx.softmax(mx.random.normal((1, 7, 16), dtype=mx.float32), axis=-1)
        d_toks = d_idx[:, :, 0]
        acc, bon, d_list = _compact_rejection_sample(
            logits, d_toks, d_probs, d_idx, temp, top_p=0.95
        )
        assert 0 <= acc <= 7
        assert 0 <= bon < 4096
        assert len(d_list) == 7

    # Flat uniform logits with top_p=0.99 must cleanly fall back to None
    flat_logits = mx.zeros((1, 4, 4096), dtype=mx.float32)
    assert _compact_topp_probs(flat_logits, 1.0, top_p=0.99, k_p=64) is None


def test_grouped_dynamic_convolve_compiled_parity() -> None:
    mx.random.seed(77)
    base = mx.random.normal((2, 256), dtype=mx.float32)
    for length in (1, 8, 32):
        x = mx.random.normal((1, length, 256), dtype=mx.bfloat16)
        dyn = mx.random.normal((1, length, 2, 16), dtype=mx.bfloat16)
        out_fast = _grouped_dynamic_convolve(x, dyn, base, group_size=16)

        blocks = x.reshape(1, length, 16, 16)
        d_r = dyn.reshape(1, length, 2, 16, 1)
        out_ref = mx.zeros_like(blocks)
        for off in range(2):
            vals = blocks if off == 0 else mx.concatenate([mx.zeros_like(blocks[:, :off]), blocks[:, :-off]], axis=1)
            k = base[off].reshape(1, 1, 16, 16).astype(x.dtype)
            out_ref = out_ref + (k + d_r[:, :, off].astype(x.dtype)) * vals
        out_ref = out_ref.reshape(x.shape)
        mx.eval(out_fast, out_ref)
        diff = mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item()
        assert diff < 1e-4, f"Compiled dyn conv mismatch (L={length}): {diff}"


def test_topp_elision_and_pass3_control_rollback() -> None:
    indices = mx.array([[[10, 20, 30, 40, 50]]], dtype=mx.uint32)
    weights = mx.array([[[0.5, 6.4, 0.2, 0.7, 0.2]]], dtype=mx.float32)
    new_idx, new_w = _apply_top_p_elision(indices, weights, top_p=0.88, min_k=2)
    mx.eval(new_idx, new_w)
    # 6.4 / 8.0 = 0.80, + 0.7/8.0 = 0.8875 -> keeps 2 experts (idx 20 & 40), zeros 3 tail slots to 20
    assert new_idx[0, 0].tolist() == [20, 40, 20, 20, 20]
    assert abs(float(mx.sum(new_w).item()) - float(mx.sum(weights).item())) < 1e-5
    assert float(mx.sum(new_w[0, 0, 2:]).item()) == 0.0

    cfg = TextConfig(
        hidden_size=256,
        num_hidden_layers=4,
        vocab_size=128,
        unpadded_vocab_size=120,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=128,
        sliding_window_size=16,
        local_layer_ids=[0, 1, 2],
        d_rel=16,
        rel_extent=16,
        sconv_kernel_size=4,
        intermediate_size=128,
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_layers_per_attn_res_block=2,
        log_scaling_n_floor=4,
        loop_config=LoopConfig(core_start=1, core_end=3, num_passes=3, gate_rank=16),
    )
    rt = RuntimeConfig(
        use_fused_kernels=True,
        moe_top_k=4,
        moe_core_top_k=3,
        moe_pass3_top_k=3,
        moe_top_p=0.85,
        moe_min_k=2,
    )
    mx.random.seed(505)
    model = Inkling2LoopForCausalLM(cfg, runtime=rt)
    model.update(tree_map(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a, model.parameters()))
    model.fuse()
    model.eval()
    mx.eval(model.parameters())

    prompt = mx.array([[(i * 5 + 1) % 100 for i in range(18)]], dtype=mx.int32)
    verify_block = mx.array([[12, 23, 34, 45, 56, 67]], dtype=mx.int32)
    next_tok = mx.array([[88]], dtype=mx.int32)

    c_spec = model.make_cache()
    _ = model(prompt, cache=c_spec, last_only=True)
    c_spec.begin_verify()
    _ = model(verify_block, cache=c_spec, last_only=False)
    c_spec.commit_verify(2, 6)
    logits_spec = model(next_tok, cache=c_spec, last_only=True)

    c_ref = model.make_cache()
    _ = model(prompt, cache=c_ref, last_only=True)
    for k_i in range(2):
        _ = model(verify_block[:, k_i : k_i + 1], cache=c_ref, last_only=True)
    logits_ref = model(next_tok, cache=c_ref, last_only=True)
    mx.eval(logits_spec, logits_ref)
    assert mx.argmax(logits_spec, axis=-1).item() == mx.argmax(logits_ref, axis=-1).item()
    assert mx.max(mx.abs(logits_spec - logits_ref)).item() < 2e-2


@pytest.mark.skipif(
    not (LOCAL_MODEL_DIR / "model-00003-of-00003.safetensors").exists()
    or not (DISTILLED_DIR / "model.safetensors").exists(),
    reason="Local target weights and distilled DFlash2 checkpoint required",
)
def test_distilled_dflash2_real_greedy_lossless() -> None:
    rt = RuntimeConfig(use_fused_kernels=True, dense_bits=4, head_bits=4)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=rt)
    draft, _, draft_gib = load_dflash2_draft(DISTILLED_DIR, draft_bits=4)
    assert 0.1 < draft_gib < 1.0

    code_msgs = [
        {
            "role": "user",
            "content": "Write a clean Python function `merge_intervals(intervals)` using sorting. Provide only code.",
        }
    ]
    ref = generate(bundle, code_msgs, max_tokens=32, temperature=0.0, reasoning_effort="none")
    spec = speculative_generate(
        bundle, draft, code_msgs, max_tokens=32, temperature=0.0, reasoning_effort="none", block_size=8
    )
    assert spec.token_ids == ref.token_ids
    assert spec.spec_stats is not None
    assert spec.spec_stats["mean_accept_len"] >= 2.0

    zh_msgs = [
        {
            "role": "user",
            "content": "請用繁體中文條列說明為何統一記憶體架構有利於本機執行大型語言模型。",
        }
    ]
    zh_spec = speculative_generate(
        bundle, draft, zh_msgs, max_tokens=32, temperature=0.0, reasoning_effort="none", block_size=8
    )
    assert len(zh_spec.token_ids) == 32
    assert zh_spec.spec_stats is not None
    assert zh_spec.spec_stats["mean_accept_len"] >= 1.5
