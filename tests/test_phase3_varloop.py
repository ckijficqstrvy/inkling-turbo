"""Phase 3 tests: MoE pruning, Adaptive VarLoop, conditional verify rollback, and adaptive 1-tok fallback."""

from __future__ import annotations

import mlx.core as mx
from mlx.utils import tree_map
import pytest

from inkling_turbo.config import LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.dflash2 import load_dflash2_draft
from inkling_turbo.generate import generate
from inkling_turbo.loader import DEFAULT_MODEL_REPO, LOCAL_MODEL_DIR, load_bundle
from inkling_turbo.model import Inkling2LoopForCausalLM
from inkling_turbo.speculative import speculative_generate


def _tiny_cfg(fused_dims: bool = False) -> TextConfig:
    if fused_dims:
        return TextConfig(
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
    return TextConfig(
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
        num_experts_per_tok=4,
        n_layers_per_attn_res_block=2,
        log_scaling_n_floor=4,
        loop_config=LoopConfig(core_start=1, core_end=3, num_passes=3, gate_rank=8),
    )


def _check_verify_rollback(
    model: Inkling2LoopForCausalLM,
    prompt_len: int = 10,
    n_keep: int = 2,
    tol: float = 5e-3,
) -> None:
    prompt = mx.array([[(i * 7 + 3) % 100 for i in range(prompt_len)]], dtype=mx.int32)
    verify_block = mx.array([[10, 21, 32, 43, 54, 65]], dtype=mx.int32)
    next_tok = mx.array([[99]], dtype=mx.int32)

    c_spec = model.make_cache()
    _, caps_p = model(prompt, cache=c_spec, last_only=True, capture_layer_ids=(0, 3, 6, 8))
    assert len(caps_p) == 4
    c_spec.begin_verify()
    _, caps_v = model(verify_block, cache=c_spec, last_only=False, capture_layer_ids=(0, 3, 6, 8))
    assert len(caps_v) == 4
    c_spec.commit_verify(n_keep, 6)
    logits_spec = model(next_tok, cache=c_spec, last_only=True)

    c_ref = model.make_cache()
    _ = model(prompt, cache=c_ref, last_only=True)
    for k_idx in range(n_keep):
        _ = model(verify_block[:, k_idx : k_idx + 1], cache=c_ref, last_only=True)
    logits_ref = model(next_tok, cache=c_ref, last_only=True)

    mx.eval(logits_spec, logits_ref)
    diff = mx.max(mx.abs(logits_spec - logits_ref)).item()
    assert mx.argmax(logits_spec, axis=-1).item() == mx.argmax(logits_ref, axis=-1).item()
    assert diff < tol, f"Verify/rollback mismatch ({model.runtime}): {diff}"


def test_phase3_moe_pruning_and_varloop_rollback_parity() -> None:
    cfg = _tiny_cfg(fused_dims=False)
    cases = [
        RuntimeConfig(use_fused_kernels=False, moe_top_k=2),
        RuntimeConfig(use_fused_kernels=False, moe_top_k=3, moe_core_top_k=2),
        RuntimeConfig(
            use_fused_kernels=False,
            moe_top_k=3,
            moe_core_top_k=2,
            varloop_mode="moe_skip",
            varloop_cos_thresh=0.0,
            varloop_pass3_k=1,
        ),
        RuntimeConfig(
            use_fused_kernels=False,
            moe_top_k=3,
            moe_core_top_k=2,
            varloop_mode="moe_skip",
            varloop_cos_thresh=0.0,
            varloop_pass3_k=0,
        ),
        RuntimeConfig(
            use_fused_kernels=False,
            moe_top_k=3,
            varloop_mode="pass_exit",
            varloop_max_passes=2,
        ),
    ]
    for idx, rt in enumerate(cases):
        mx.random.seed(300 + idx)
        model = Inkling2LoopForCausalLM(cfg, runtime=rt)
        model.eval()
        _check_verify_rollback(model, prompt_len=10, n_keep=2)


def test_phase3_fused_decode_varloop_parity() -> None:
    cfg = _tiny_cfg(fused_dims=True)
    cases = [
        RuntimeConfig(use_fused_kernels=True, moe_top_k=3, moe_core_top_k=2),
        RuntimeConfig(
            use_fused_kernels=True,
            moe_top_k=3,
            moe_core_top_k=2,
            varloop_mode="moe_skip",
            varloop_cos_thresh=0.0,
            varloop_pass3_k=0,
        ),
        RuntimeConfig(
            use_fused_kernels=True,
            moe_top_k=3,
            moe_core_top_k=2,
            varloop_mode="moe_skip",
            varloop_cos_thresh=0.0,
            varloop_pass3_k=2,
        ),
        RuntimeConfig(
            use_fused_kernels=True,
            moe_top_k=3,
            varloop_mode="pass_exit",
            varloop_max_passes=2,
        ),
    ]
    for idx, rt in enumerate(cases):
        mx.random.seed(400 + idx)
        model = Inkling2LoopForCausalLM(cfg, runtime=rt)
        model.update(
            tree_map(
                lambda a: a.astype(mx.bfloat16) if a.dtype == mx.float32 else a,
                model.parameters(),
            )
        )
        model.fuse()
        model.eval()
        mx.eval(model.parameters())
        _check_verify_rollback(model, prompt_len=20, n_keep=3, tol=2e-2)


@pytest.mark.skipif(
    not (LOCAL_MODEL_DIR / "model-00003-of-00003.safetensors").exists(),
    reason="Local 3-bit weights required",
)
def test_phase3_adaptive_draft_fallback_real_model() -> None:
    rt = RuntimeConfig(use_fused_kernels=True, dense_bits=4, head_bits=4)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=rt)
    draft, _, _ = load_dflash2_draft(draft_bits=4)
    msgs = [
        {
            "role": "user",
            "content": "請簡潔說明 KV Cache 為何能降低大型語言模型推論延遲。",
        }
    ]
    ref = generate(bundle, msgs, max_tokens=28, temperature=0.0, reasoning_effort="none")
    spec = speculative_generate(
        bundle,
        draft,
        msgs,
        max_tokens=28,
        temperature=0.0,
        reasoning_effort="none",
        block_size=8,
        adaptive_draft=True,
        min_tau_threshold=99.0,
    )
    assert spec.token_ids == ref.token_ids
    assert spec.spec_stats is not None
    assert spec.spec_stats["dflash_steps"] == 3
    assert spec.spec_stats["fallback_1tok_tokens"] > 0
