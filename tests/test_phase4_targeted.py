"""Phase 4 unit tests: DFlash2 Metal top16/selector kernels, trunk fusion, block MoE+sconv, and prompt lookup."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map
import pytest

from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.dflash2 import (
    CandidateSelector,
    DEFAULT_DFLASH2_REPO,
    DFlash2Config,
    DFlash2DraftModel,
    load_dflash2_draft,
)
from inkling_turbo.generate import generate
from inkling_turbo.kernels.draft import candidate_select_path_fused, vocab_top16_fused
from inkling_turbo.kernels.moe import combine_routes, combine_routes_sconv_block
from inkling_turbo.loader import DEFAULT_MODEL_REPO, LOCAL_MODEL_DIR, load_bundle
from inkling_turbo.model import Inkling2LoopForCausalLM
from inkling_turbo.speculative import speculative_generate


def test_vocab_top16_fused_parity() -> None:
    mx.random.seed(19)
    valid_vocab = 200058
    logits = mx.random.normal((1, 7, 201024), dtype=mx.bfloat16) * 3.0
    # Inject distinct peaks across chunks to stress Stage 1 + Stage 2 tie-free selection
    peak_idx = mx.array([[[5, 3125, 3126, 62500, 125000, 199999, 200057, 200900]] * 7], dtype=mx.int32)
    peak_val = mx.array([[[25.0, 24.0, 23.0, 22.0, 21.0, 20.0, 19.0, 99.0]] * 7], dtype=mx.bfloat16)
    logits = mx.put_along_axis(logits, peak_idx, peak_val, axis=-1)

    top_vals, top_idxs = vocab_top16_fused(logits, valid_vocab)

    u = logits[..., :valid_vocab].astype(mx.float32)
    ref_idx = mx.argpartition(-u, 15, axis=-1)[..., :16]
    ref_val = mx.take_along_axis(u, ref_idx, axis=-1)
    order = mx.argsort(-ref_val, axis=-1)
    ref_val = mx.take_along_axis(ref_val, order, axis=-1)
    ref_idx = mx.take_along_axis(ref_idx, order, axis=-1).astype(mx.int32)

    mx.eval(top_vals, top_idxs, ref_val, ref_idx)
    assert top_idxs.tolist() == ref_idx.tolist()
    assert mx.max(mx.abs(top_vals - ref_val)).item() < 1e-5
    # Index 200900 (beyond valid_vocab=200058) must NOT appear
    assert all(i < valid_vocab for row in top_idxs[0].tolist() for i in row)


def test_candidate_select_path_fused_parity() -> None:
    mx.random.seed(23)
    gamma, rank, top_k, vocab = 7, 256, 16, 4096
    sel = CandidateSelector(hidden_size=512, vocab_size=vocab, selector_rank=rank, top_k=top_k)
    mx.eval(sel.parameters())

    raw_logits = mx.random.normal((1, gamma, vocab), dtype=mx.float32) * 3.0
    hidden = mx.random.normal((1, gamma, 512), dtype=mx.float32)
    anchor_ids = mx.array([42], dtype=mx.int32)

    # Greedy exact path match
    cands = mx.argpartition(raw_logits, -top_k, axis=-1)[..., -top_k:]
    unary = mx.take_along_axis(raw_logits, cands, axis=-1)
    h_proj = sel.hidden_projection(hidden).astype(mx.float32)

    # Python sequential reference using the exact same candidate ordering
    pred = anchor_ids
    ref_path = []
    ref_q = []
    for pos in range(gamma):
        edges = mx.sum(
            sel.predecessor_codebook(pred)[:, None]
            * h_proj[:, pos, None]
            * sel.successor_codebook(cands[:, pos]),
            axis=-1,
        )
        scores = mx.tanh((unary[:, pos] + edges) / 30.0) * 30.0
        ref_q.append(mx.softmax(scores / 1.0, axis=-1))
        w_idx = mx.argmax(scores, axis=-1)
        pred = mx.take_along_axis(cands[:, pos], w_idx[:, None], axis=-1)[:, 0]
        ref_path.append(pred)
    ref_path_arr = mx.stack(ref_path, axis=1)
    mx.eval(ref_path_arr)

    fused_path, fused_q_none = candidate_select_path_fused(
        cands, unary, h_proj, sel.predecessor_codebook.weight, sel.successor_codebook.weight,
        anchor_ids, temperature=0.0, softcap=30.0, softcap_after=True,
    )
    mx.eval(fused_path)
    assert fused_q_none is None
    assert fused_path.tolist() == ref_path_arr.tolist()

    # Stochastic q distribution check (when first tokens happen to agree or at pos=0 guaranteed exact!)
    fused_path_s, fused_q = candidate_select_path_fused(
        cands, unary, h_proj, sel.predecessor_codebook.weight, sel.successor_codebook.weight,
        anchor_ids, temperature=1.0, softcap=30.0, softcap_after=True,
    )
    assert fused_q is not None
    mx.eval(fused_path_s, fused_q, ref_q[0])
    # Position 0 sees identical anchor_id=42 so q[0] must match to float precision
    assert mx.max(mx.abs(fused_q[0, 0] - ref_q[0][0])).item() < 1e-5


def test_dflash2_trunk_fuse_parity() -> None:
    mx.random.seed(31)
    cfg = DFlash2Config(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=512,
        vocab_size=512,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        max_position_embeddings=1024,
        block_size=8,
        target_layer_ids=(1, 2),
        num_target_layers=4,
        mask_token_id=15,
        layer_types=("sliding_attention", "sliding_attention"),
    )
    draft = DFlash2DraftModel(cfg, codebook_vocab=512)
    # Use deterministic embedding table for clean comparison
    emb_w = mx.random.normal((512, 256), dtype=mx.bfloat16)
    draft.embed_fn = lambda ids: emb_w[ids]
    draft.eval()
    nn.quantize(draft, group_size=64, bits=4, mode="affine",
                class_predicate=lambda p, m: isinstance(m, nn.Linear) and "hidden_projection" not in p)
    mx.eval([v for _, v in tree_flatten(draft.parameters()) if isinstance(v, mx.array)])

    inputs = mx.array([[10] + [cfg.mask_token_id] * 7], dtype=mx.int32)
    ctx_h = mx.random.normal((1, 24, 2 * 256), dtype=mx.bfloat16)

    c_ref = draft.make_cache()
    out_ref = draft.hidden_states(inputs, ctx_h, c_ref, logits_start=1)
    mx.eval(out_ref)

    draft.fuse()
    c_fused = draft.make_cache()
    out_fused = draft.hidden_states(inputs, ctx_h, c_fused, logits_start=1)
    mx.eval(out_fused)

    diff = mx.max(mx.abs(out_fused.astype(mx.float32) - out_ref.astype(mx.float32))).item()
    assert diff < 2e-2, f"Fused DFlash2 trunk mismatch: {diff}"


def test_combine_routes_sconv_block_and_rollback_parity() -> None:
    mx.random.seed(51)
    h, k = 256, 5
    for length in (2, 4, 8):
        n_rows = length * k
        y = mx.random.normal((n_rows, h), dtype=mx.bfloat16)
        inv = mx.random.permutation(n_rows).astype(mx.uint32)
        w = mx.softmax(mx.random.normal((length, k), dtype=mx.float32), axis=-1)
        state = mx.random.normal((1, 3, h), dtype=mx.float32)
        cw = mx.random.normal((h, 4), dtype=mx.bfloat16)
        res = mx.random.normal((1, length, h), dtype=mx.float32)

        out_k, nstate_k, comb_k = combine_routes_sconv_block(
            y, inv, w, state, cw, res, return_comb=True
        )
        assert comb_k is not None

        comb_ref = combine_routes(y, inv, w)[None]
        # Reference 4-tap short conv + residual
        from inkling_turbo.kernels.conv import short_conv
        out_ref, nstate_ref = short_conv(comb_ref, state, cw, residual=res, out_dtype=mx.bfloat16)
        mx.eval(out_k, nstate_k, comb_k, out_ref, nstate_ref, comb_ref)

        assert mx.max(mx.abs(comb_k.astype(mx.float32) - comb_ref.astype(mx.float32))).item() < 1e-4
        assert mx.max(mx.abs(out_k.astype(mx.float32) - out_ref.astype(mx.float32))).item() < 1e-3
        assert mx.max(mx.abs(nstate_k - nstate_ref)).item() < 1e-4

    # Full tiny fused model verify + commit_verify rollback parity exercising combine_routes_sconv_block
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
    rt = RuntimeConfig(use_fused_kernels=True, moe_top_k=4, moe_core_top_k=3)
    model = Inkling2LoopForCausalLM(cfg, runtime=rt)
    model.update(tree_map(lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a, model.parameters()))
    model.fuse()
    model.eval()
    mx.eval(model.parameters())

    prompt = mx.array([[(i * 9 + 2) % 100 for i in range(18)]], dtype=mx.int32)
    verify_block = mx.array([[10, 21, 32, 43, 54, 65, 76, 87]], dtype=mx.int32)
    next_tok = mx.array([[91]], dtype=mx.int32)

    c_spec = model.make_cache()
    _ = model(prompt, cache=c_spec, last_only=True)
    c_spec.begin_verify()
    _ = model(verify_block, cache=c_spec, last_only=False)
    c_spec.commit_verify(3, 8)
    l_spec = model(next_tok, cache=c_spec, last_only=True)

    c_ref = model.make_cache()
    _ = model(prompt, cache=c_ref, last_only=True)
    for k_i in range(3):
        _ = model(verify_block[:, k_i : k_i + 1], cache=c_ref, last_only=True)
    l_ref = model(next_tok, cache=c_ref, last_only=True)
    mx.eval(l_spec, l_ref)
    assert mx.argmax(l_spec, axis=-1).item() == mx.argmax(l_ref, axis=-1).item()
    assert mx.max(mx.abs(l_spec - l_ref)).item() < 2e-2


@pytest.mark.skipif(
    not (LOCAL_MODEL_DIR / "model-00003-of-00003.safetensors").exists(),
    reason="Local 3-bit weights required",
)
def test_prompt_lookup_real_greedy_lossless() -> None:
    rt = RuntimeConfig(use_fused_kernels=True, dense_bits=4, head_bits=4)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=rt)
    draft, _, _ = load_dflash2_draft(DEFAULT_DFLASH2_REPO, draft_bits=4)

    msgs = [
        {
            "role": "user",
            "content": (
                "請一字不差地重述這段技術代號與參數："
                "「核心節點 ALPHA-9042-M5-ULTRA 的快取分頁大小為 1024，目標延遲門檻為 11.1 毫秒，通道數量為 2304。」"
                "請只輸出該引號內的完整句子。"
            ),
        }
    ]
    ref = generate(bundle, msgs, max_tokens=40, temperature=0.0, reasoning_effort="none")
    spec = speculative_generate(
        bundle,
        draft,
        msgs,
        max_tokens=40,
        temperature=0.0,
        reasoning_effort="none",
        block_size=8,
        enable_prompt_lookup=True,
    )
    assert spec.token_ids == ref.token_ids
    assert spec.spec_stats is not None
    assert spec.spec_stats["prompt_lookup_steps"] >= 1
