"""Phase 4B tests: swa_sconv_attn_prep_block, tuned split-K global attention, independent draft 3-bit head, and hierarchical 4->3->2-gram prompt lookup."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from inkling_turbo.cache import SinkKVCache
from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft
from inkling_turbo.generate import generate
from inkling_turbo.kernels.attention import (
    attn_prep,
    full_decode_attention_gated,
    swa_sconv_attn_prep_block,
)
from inkling_turbo.kernels.conv import short_conv
from inkling_turbo.loader import DEFAULT_MODEL_REPO, LOCAL_MODEL_DIR, load_bundle
from inkling_turbo.model import Inkling2LoopForCausalLM, banded_additive_mask
from inkling_turbo.speculative import speculative_generate


def test_swa_sconv_attn_prep_block_parity() -> None:
    mx.random.seed(64)
    h, kv, d, d_rel = 24, 8, 128, 16
    nq, ng, nr, ns, nk, nv = h * d, h * d, h * d_rel, h, kv * d, kv * d
    o2 = nq + ng
    os_ = o2 + nr + ns
    o4 = os_ + nk
    yw_same = o4 + nv
    yw_split = os_

    q_scale = mx.random.normal((nq,), dtype=mx.bfloat16)
    rel_scale = mx.random.normal((nr,), dtype=mx.bfloat16)
    k_cw = mx.random.normal((nk, 4), dtype=mx.bfloat16)
    v_cw = mx.random.normal((nv, 4), dtype=mx.bfloat16)

    for same in (True, False):
        for length in (2, 4, 8):
            y = mx.random.normal((1, length, yw_same if same else yw_split), dtype=mx.bfloat16)
            k_raw = None if same else mx.random.normal((1, length, nk), dtype=mx.bfloat16)
            v_raw = None if same else mx.random.normal((1, length, nv), dtype=mx.bfloat16)
            k_state = mx.random.normal((1, 3, nk), dtype=mx.float32)
            v_state = mx.random.normal((1, 3, nv), dtype=mx.float32)

            qb, kb, vb, rb, kns_b, vns_b = swa_sconv_attn_prep_block(
                y,
                k_raw,
                v_raw,
                k_state,
                k_cw,
                v_state,
                v_cw,
                q_scale,
                rel_scale,
                o2,
                h,
                kv,
                d_rel,
                22.627416997969522,
                8.0,
                1e-6,
                o_k=os_,
                o_v=o4,
            )

            kr_in = y[..., os_:o4] if same else k_raw
            vr_in = y[..., o4 : o4 + nv] if same else v_raw
            assert kr_in is not None and vr_in is not None
            kc_ref, kns_ref = short_conv(kr_in, k_state, k_cw, out_dtype=mx.bfloat16)
            vc_ref, vns_ref = short_conv(vr_in, v_state, v_cw, out_dtype=mx.bfloat16)
            q_ref, k_ref, v_ref, r_ref = attn_prep(
                y,
                kc_ref,
                vc_ref,
                q_scale,
                rel_scale,
                o2,
                h,
                kv,
                d_rel,
                22.627416997969522,
                8.0,
                1e-6,
            )

            mx.eval(qb, kb, vb, rb, kns_b, vns_b, q_ref, k_ref, v_ref, r_ref, kns_ref, vns_ref)
            for a, b, name in [
                (qb, q_ref, "q"),
                (kb, k_ref, "k"),
                (vb, v_ref, "v"),
                (rb, r_ref, "r"),
                (kns_b, kns_ref, "k_nstate"),
                (vns_b, vns_ref, "v_nstate"),
            ]:
                diff = mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()
                assert diff < 1e-3, f"swa_sconv_attn_prep_block {name} mismatch (same={same}, L={length}): {diff}"


def test_full_decode_attention_gated_tuned_splitk_parity() -> None:
    mx.random.seed(99)
    h, kv, d, d_rel, rel_ext = 24, 8, 128, 16, 1024
    nq, ng = h * d, h * d
    rel_proj = mx.random.normal((d_rel, rel_ext), dtype=mx.bfloat16)
    rel_t = mx.contiguous(rel_proj.T)

    for length in (1, 8):
        skv = SinkKVCache()
        kp = mx.random.normal((1, kv, 2500, d), dtype=mx.bfloat16)
        vp = mx.random.normal((1, kv, 2500, d), dtype=mx.bfloat16)
        skv.update_and_fetch_with_sink(kp, vp)

        y = mx.random.normal((1, length, nq + ng), dtype=mx.bfloat16)
        q = mx.random.normal((1, h, length, d), dtype=mx.bfloat16)
        k = mx.random.normal((1, kv, length, d), dtype=mx.bfloat16)
        v = mx.random.normal((1, kv, length, d), dtype=mx.bfloat16)
        r = mx.random.normal((1, length, h, d_rel), dtype=mx.bfloat16)
        sinks = mx.random.normal((1, h, length), dtype=mx.bfloat16)

        k_all, v_all = skv.update_and_fetch_with_sink(k, v)
        out_k = full_decode_attention_gated(q, k_all, v_all, skv.offset, r, rel_t, sinks, y, nq)

        m_f = banded_additive_mask(
            r, rel_proj, skv.offset - length, skv.offset, 0, rel_ext, shape_ref=k_all[..., : skv.offset, :]
        )
        m_f = mx.concatenate([m_f, sinks[..., None].astype(m_f.dtype)], axis=-1)
        out_f = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=d**-0.5, mask=m_f)
        out_f = out_f.transpose(0, 2, 1, 3).reshape(1, length, -1)
        out_f = (out_f.astype(mx.float32) * mx.sigmoid(y[..., nq:].astype(mx.float32))).astype(mx.bfloat16)
        mx.eval(out_k, out_f)
        diff = mx.max(mx.abs(out_k.astype(mx.float32) - out_f.astype(mx.float32))).item()
        assert diff < 2e-2, f"Tuned split-K global attn mismatch (L={length}, N=2508): {diff}"


def test_draft_independent_head_bits_caching() -> None:
    cfg = TextConfig(
        hidden_size=256,
        num_hidden_layers=2,
        vocab_size=512,
        unpadded_vocab_size=500,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        swa_head_dim=128,
        sliding_window_size=16,
        local_layer_ids=[0],
        d_rel=16,
        rel_extent=16,
        sconv_kernel_size=4,
        intermediate_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        log_scaling_n_floor=4,
        loop_config=None,
    )
    target = Inkling2LoopForCausalLM(cfg)
    nn.quantize(target, group_size=64, bits=4, mode="affine",
                class_predicate=lambda p, m: p == "lm_head")
    mx.eval(target.parameters())
    assert target.lm_head.bits == 4

    from inkling_turbo.dflash2 import DFlash2Config, DFlash2DraftModel
    dcfg = DFlash2Config(
        hidden_size=256, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, intermediate_size=512, vocab_size=512, rms_norm_eps=1e-6,
        rope_theta=10000.0, max_position_embeddings=1024, block_size=8,
        target_layer_ids=(0, 1), num_target_layers=2,
        layer_types=("sliding_attention",),
    )
    draft = DFlash2DraftModel(dcfg, codebook_vocab=512)
    draft.bind(target, draft_head_bits=None)
    assert draft.lm_head is target.lm_head

    draft.bind(target, draft_head_bits=3)
    assert target.lm_head.bits == 4  # target head stays untouched
    assert draft.lm_head is not target.lm_head
    assert isinstance(draft.lm_head, nn.QuantizedLinear) and draft.lm_head.bits == 3
    first_head = draft.lm_head
    draft.bind(target, draft_head_bits=3)
    assert draft.lm_head is first_head  # cached without re-quantizing


@pytest.mark.skipif(
    not (LOCAL_MODEL_DIR / "model-00003-of-00003.safetensors").exists(),
    reason="Local 3-bit weights required",
)
def test_hierarchical_prompt_lookup_long_context() -> None:
    rt = RuntimeConfig(use_fused_kernels=True, dense_bits=4, head_bits=4, moe_top_k=5, moe_core_top_k=3)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=rt)
    draft, _, _ = load_dflash2_draft(DEFAULT_DFLASH2_REPO, draft_bits=4)

    filler = (
        "分散式推論叢集監控摘要：各計算節點快取利用率與記憶體頻寬穩定維持在正常區間，無需調整排程。\n"
    )
    reps = max(1, 1200 // max(1, len(bundle.tokenizer.encode(filler).ids)))
    needle = "\n【稽核密鑰】授權編號 ZHTW-4920-OMEGA-FAST-99，驗證分頁固定為 1024。\n"
    prompt = (
        f"請從以下長文找出【稽核密鑰】內的完整授權編號與驗證分頁大小，只輸出原句：\n\n"
        f"{filler * (reps // 2)}{needle}{filler * (reps - reps // 2)}"
    )
    msgs = [{"role": "user", "content": prompt}]
    ref = generate(bundle, msgs, max_tokens=40, temperature=0.0, reasoning_effort="none")
    spec = speculative_generate(
        bundle, draft, msgs, max_tokens=40, temperature=0.0, reasoning_effort="none", block_size=8
    )
    assert spec.prompt_tokens >= 1024
    assert spec.token_ids == ref.token_ids
    assert spec.spec_stats is not None
    assert spec.spec_stats["prompt_lookup_steps"] >= 1
