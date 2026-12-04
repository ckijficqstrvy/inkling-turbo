"""Phase 2 tests: multi-token SWA ring verify kernel, O(1) rollback, and lossless DFlash 2."""

from __future__ import annotations

import mlx.core as mx
import pytest

from inkling_turbo.cache import SinkRingKVCache
from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.dflash2 import load_dflash2_draft
from inkling_turbo.generate import generate
from inkling_turbo.kernels.attention import ring_verify_attention_gated
from inkling_turbo.kernels.moe import coalesced_qmv_3bit, group_experts_block
from inkling_turbo.loader import DEFAULT_MODEL_REPO, LOCAL_MODEL_DIR, load_bundle
from inkling_turbo.model import Inkling2LoopForCausalLM, banded_additive_mask
from inkling_turbo.speculative import speculative_generate
import mlx.nn as nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear


def test_ring_verify_attention_gated_parity() -> None:
    mx.random.seed(61)
    h, kv, d, d_rel, rel_ext = 24, 8, 128, 16, 1024
    nq, ng, nr, ns = h * d, h * d, h * d_rel, h
    o1, o3, os_ = nq, nq + ng + nr, nq + ng + nr + ns
    rel_proj = mx.random.normal((d_rel, rel_ext), dtype=mx.bfloat16)
    rel_t = mx.contiguous(rel_proj.T)

    for prefill_len in (25, 1100):
        for length in (4, 8):
            ring = SinkRingKVCache(1024)
            kp = mx.random.normal((1, kv, prefill_len, d), dtype=mx.bfloat16)
            vp = mx.random.normal((1, kv, prefill_len, d), dtype=mx.bfloat16)
            ring.update_and_fetch_chrono_with_sink(kp, vp)

            y_b = mx.random.normal((1, length, os_), dtype=mx.bfloat16)
            q_b = mx.random.normal((1, h, length, d), dtype=mx.bfloat16)
            k_b = mx.random.normal((1, kv, length, d), dtype=mx.bfloat16)
            v_b = mx.random.normal((1, kv, length, d), dtype=mx.bfloat16)
            r_b = mx.random.normal((1, length, h, d_rel), dtype=mx.bfloat16)
            sinks_b = y_b[..., o3:os_].transpose(0, 2, 1)

            ring_ref = SinkRingKVCache(1024)
            ring_ref.restore(ring.snapshot())
            kr_c, vr_c = ring_ref.update_and_fetch_chrono_with_sink(k_b, v_b)
            sz = kr_c.shape[2] - 1
            m_c = banded_additive_mask(
                r_b, rel_proj, sz - length, sz, 1024, rel_ext, shape_ref=kr_c[..., :sz, :]
            )
            m_c = mx.concatenate([m_c, sinks_b[..., None].astype(m_c.dtype)], axis=-1)
            out_c = mx.fast.scaled_dot_product_attention(q_b, kr_c, vr_c, scale=d**-0.5, mask=m_c)
            out_c = out_c.transpose(0, 2, 1, 3).reshape(1, length, -1)
            out_c = (out_c.astype(mx.float32) * mx.sigmoid(y_b[..., o1 : o1 + ng].astype(mx.float32))).astype(mx.bfloat16)

            k_buf, v_buf, oldest, n = ring.update_and_fetch_ring_block(k_b, v_b, record_backup=True)
            old_k, old_v, old_start = ring._last_overwritten
            out_k = ring_verify_attention_gated(
                q_b,
                k_buf,
                v_buf,
                n,
                oldest,
                1024,
                r_b,
                rel_t,
                y_b,
                o1,
                o_sink=o3,
                prev_keys=old_k,
                prev_values=old_v,
                prev_start=old_start,
            )
            mx.eval(out_c, out_k)
            diff = mx.max(mx.abs(out_k.astype(mx.float32) - out_c.astype(mx.float32))).item()
            assert diff < 3e-2, f"Verify ring mismatch for pre={prefill_len} L={length}: {diff}"


def test_inkling2_cache_verify_commit_rollback_parity() -> None:
    """Verify Inkling2Cache.begin_verify() + commit_verify(n_keep, L) matches incremental 1-token forward."""
    cfg = TextConfig(
        hidden_size=64,
        num_hidden_layers=4,
        vocab_size=128,
        unpadded_vocab_size=120,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        local_layer_ids=[0, 1, 2],
        d_rel=4,
        rel_extent=8,
        sconv_kernel_size=4,
        intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=2,
        log_scaling_n_floor=4,
        loop_config=LoopConfig(core_start=1, core_end=3, num_passes=2, gate_rank=8),
    )
    for prompt_len in (6, 14):  # below window=8 and wrapped beyond window=8
        for n_keep in (1, 4, 8):
            mx.random.seed(202 + prompt_len + n_keep)
            model = Inkling2LoopForCausalLM(cfg)
            model.eval()
            prompt = mx.array([[(i * 7 + 3) % 100 for i in range(prompt_len)]], dtype=mx.int32)
            verify_block = mx.array([[10, 21, 32, 43, 54, 65, 76, 87]], dtype=mx.int32)
            next_tok = mx.array([[99]], dtype=mx.int32)

            # Speculative verify + commit_verify(n_keep, 8)
            c_spec = model.make_cache()
            _ = model(prompt, cache=c_spec, last_only=True)
            c_spec.begin_verify()
            _ = model(verify_block, cache=c_spec, last_only=False)
            c_spec.commit_verify(n_keep, 8)
            logits_spec = model(next_tok, cache=c_spec, last_only=True)

            # Exact incremental 1-token reference for only the kept tokens
            c_ref = model.make_cache()
            _ = model(prompt, cache=c_ref, last_only=True)
            for k_idx in range(n_keep):
                _ = model(verify_block[:, k_idx : k_idx + 1], cache=c_ref, last_only=True)
            logits_ref = model(next_tok, cache=c_ref, last_only=True)

            mx.eval(logits_spec, logits_ref)
            diff = mx.max(mx.abs(logits_spec - logits_ref)).item()
            assert mx.argmax(logits_spec, axis=-1).item() == mx.argmax(logits_ref, axis=-1).item()
            assert diff < 3e-3, f"Rollback mismatch (p={prompt_len}, keep={n_keep}): {diff}"

            if n_keep == 8:
                c_blk = model.make_cache()
                _ = model(prompt, cache=c_blk, last_only=True)
                _ = model(verify_block, cache=c_blk, last_only=False)
                logits_blk = model(next_tok, cache=c_blk, last_only=True)
                mx.eval(logits_blk)
                assert mx.max(mx.abs(logits_spec - logits_blk)).item() < 1e-5


@pytest.mark.skipif(
    not (LOCAL_MODEL_DIR / "model-00003-of-00003.safetensors").exists(),
    reason="Local 3-bit weights required",
)
def test_dflash2_real_greedy_lossless_and_acceptance() -> None:
    """Verify real incoai/Inkling-2-Mini-DFlash2 produces exact greedy tokens and tau >= 2.5."""
    rt = RuntimeConfig(use_fused_kernels=True, dense_bits=4, head_bits=4)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=rt)
    draft, _, draft_gib = load_dflash2_draft(draft_bits=4)
    assert 0.1 < draft_gib < 1.0

    msgs = [
        {
            "role": "user",
            "content": "Write a clean Python function `merge_intervals(intervals)` using sorting. Provide only code.",
        }
    ]
    ref_res = generate(bundle, msgs, max_tokens=32, temperature=0.0, reasoning_effort="none")
    spec_res = speculative_generate(
        bundle, draft, msgs, max_tokens=32, temperature=0.0, reasoning_effort="none", block_size=8
    )

    assert spec_res.token_ids == ref_res.token_ids, (
        f"Greedy speculative parity failed!\nSpec: {spec_res.token_ids}\nRef : {ref_res.token_ids}"
    )
    assert spec_res.spec_stats is not None
    tau = spec_res.spec_stats["mean_accept_len"]
    assert tau >= 2.5, f"DFlash 2 mean acceptance length tau={tau:.2f} unexpectedly low"


def test_coalesced_moe_3bit_parity() -> None:
    """Verify group_experts_block + coalesced_qmv_3bit matches MLX 3-bit QuantizedSwitchLinear."""
    mx.random.seed(88)
    experts, top_k = 128, 8
    for in_dim, out_dim in ((2304, 2304), (1152, 2304)):
        base = SwitchLinear(in_dim, out_dim, experts, bias=False)
        qsw = base.to_quantized(group_size=64, bits=3, mode="affine")
        mx.eval(qsw.parameters())

        for length in (4, 8):
            x = mx.random.normal((length, in_dim), dtype=mx.bfloat16)
            # Construct routing with deliberate expert collisions across tokens
            raw = [[(t * 3 + k * 7) % 32 for k in range(top_k)] for t in range(length)]
            indices = mx.array(raw, dtype=mx.uint32)

            uniq_ids, n_uniq, counts, toks, slots = group_experts_block(indices, experts)
            total_slots = length * top_k
            out_k = coalesced_qmv_3bit(
                x, qsw.weight, qsw.scales, qsw.biases, uniq_ids, n_uniq, counts, toks, slots, total_slots
            )
            xe = mx.expand_dims(x, (1, 2))
            out_ref = qsw(xe, indices, sorted_indices=False).reshape(total_slots, out_dim)
            mx.eval(out_k, out_ref)

            diff = mx.abs(out_k.astype(mx.float32) - out_ref.astype(mx.float32))
            max_diff = mx.max(diff).item()
            mean_diff = mx.mean(diff).item()
            assert max_diff < 4e-2, f"coalesced_qmv_3bit max mismatch ({in_dim}->{out_dim}, L={length}): {max_diff}"
            assert mean_diff < 2e-3, f"coalesced_qmv_3bit mean mismatch ({in_dim}->{out_dim}, L={length}): {mean_diff}"
