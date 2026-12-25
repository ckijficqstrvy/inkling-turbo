"""Unit tests for ContinuousBatchingScheduler (multi_user, Single-Flight, anti-HoL, cancel, preemption, solo_turbo)."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx

from inkling_turbo.config import Inkling2Config, LoopConfig, RuntimeConfig, TextConfig
from inkling_turbo.loader import LoadedBundle
from inkling_turbo.model import Inkling2LoopForCausalLM
from inkling_turbo.scheduler import (
    ContinuousBatchingScheduler,
    PreparedPrompt,
    ScheduledRequest,
)


def _make_looped_model(seed: int = 404) -> Inkling2LoopForCausalLM:
    mx.random.seed(seed)
    cfg = TextConfig(
        hidden_size=256,
        num_hidden_layers=12,
        vocab_size=512,
        unpadded_vocab_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=128,
        sliding_window_size=128,
        d_rel=16,
        rel_extent=128,
        log_scaling_n_floor=64,
        log_scaling_alpha=0.1,
        sconv_kernel_size=4,
        intermediate_size=128,
        n_routed_experts=16,
        num_experts_per_tok=4,
        n_layers_per_attn_res_block=3,
        loop_config=LoopConfig(core_start=3, core_end=9, num_passes=3, gate_rank=32),
    )
    model = Inkling2LoopForCausalLM(cfg, runtime=RuntimeConfig(use_fused_kernels=True, global_kv_mode="k8v4"))

    def _init_tree(tree, scale=0.05):
        if isinstance(tree, dict):
            return {k: _init_tree(v, scale) for k, v in tree.items()}
        if isinstance(tree, list):
            return [_init_tree(v, scale) for v in tree]
        if isinstance(tree, mx.array):
            if tree.ndim == 1 and tree.shape[0] == cfg.hidden_size:
                return mx.ones(tree.shape, dtype=mx.bfloat16)
            return (mx.random.normal(tree.shape) * scale).astype(mx.bfloat16)
        return tree

    model.update(_init_tree(model.parameters()))
    model.fuse()
    mx.eval(model.parameters())
    return model


class _MockTokenizer:
    """Fast deterministic tokenizer mapping integers <-> ASCII strings."""

    def encode(self, text: str) -> Any:
        @dataclass
        class _Enc:
            ids: list[int]

        return _Enc([ord(c) % 400 + 10 for c in text])

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids if i >= 0)


def _make_mock_bundle(seed: int = 404) -> LoadedBundle:
    model = _make_looped_model(seed=seed)
    return LoadedBundle(
        model=model,
        tokenizer=_MockTokenizer(),
        chat_template="{% for m in messages %}{{ m.content }}{% endfor %}",
        config=Inkling2Config(text_config=model.config),
        model_dir=Path("/tmp"),
        weights_gb=0.2,
        load_time_s=0.1,
    )


def _drain_request(req: ScheduledRequest, timeout_s: float = 15.0) -> tuple[list[int], str, Any]:
    toks: list[int] = []
    pieces: list[str] = []
    final_ev = None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            kind, payload = req.out_queue.get(timeout=0.1)
        except queue.Empty:
            if req.finished:
                break
            continue
        if kind == "token":
            tid, piece = payload
            if tid >= 0:
                toks.append(tid)
            pieces.append(piece)
        elif kind in ("done", "cancelled", "error"):
            final_ev = (kind, payload)
            break
    return toks, "".join(pieces), final_ev


def test_scheduler_multi_user_single_flight_and_zero_leak():
    bundle = _make_mock_bundle(seed=501)
    sched = ContinuousBatchingScheduler(
        bundle,
        runtime=RuntimeConfig(use_fused_kernels=True, global_kv_mode="k8v4"),
        serving_mode="multi_user",
        max_batch_size=4,
        kv_pool_gib=0.5,
        coalesce_window_ms=60,
        prefill_token_budget=128,
        swa_kv_dtype="bf16",
    )
    try:
        shared_prefix = [(i * 7 + 13) % 450 + 10 for i in range(160)]
        reqs = []
        for idx in range(4):
            pids = shared_prefix + [50 + idx, 60 + idx, 70 + idx]
            prep = PreparedPrompt(
                prompt_ids=pids,
                block_hashes=sched.kv_pool and __import__(
                    "inkling_turbo.paged_cache", fromlist=["chain_hash_blocks"]
                ).chain_hash_blocks(pids[:-1]),
            )
            r = ScheduledRequest(
                req_id=f"sf_{idx}",
                tenant_id=f"user_{idx}",
                messages=[{"role": "user", "content": f"u{idx}"}],
                prepared=prep,
                max_tokens=10,
                temperature=0.0,
            )
            reqs.append(r)

        # Submit all 4 simultaneously -> coalesce window groups them, Single-Flight deduplicates!
        for r in reqs:
            sched.submit(r)

        results = [_drain_request(r) for r in reqs]
        for idx, (toks, txt, fin) in enumerate(results):
            assert fin is not None and fin[0] == "done", f"req {idx} failed: {fin}"
            assert len(toks) == 10
            assert len(txt) == 10

        tel = sched.telemetry()
        assert tel["single_flight_saves_total"] >= 2, f"Expected single-flight saves, got {tel}"
        assert sched.kv_pool is not None
        assert sched.kv_pool.active_slots == 0
        assert sched.kv_pool.pinned_pages() == 0
    finally:
        sched.shutdown()


def test_scheduler_anti_hol_and_instant_cancel():
    bundle = _make_mock_bundle(seed=502)
    sched = ContinuousBatchingScheduler(
        bundle,
        runtime=RuntimeConfig(use_fused_kernels=True, global_kv_mode="k8v4"),
        serving_mode="multi_user",
        max_batch_size=4,
        kv_pool_gib=0.5,
        coalesce_window_ms=30,
        prefill_token_budget=128,
        swa_kv_dtype="bf16",
    )
    try:
        from inkling_turbo.paged_cache import chain_hash_blocks

        # 1 long prompt (384 tokens -> 3 prefill chunks) + 2 short prompts (20 tokens each) + 1 cancelled prompt
        long_pids = [(i * 3 + 11) % 450 + 10 for i in range(384)]
        r_long = ScheduledRequest(
            req_id="hol_long",
            tenant_id="heavy",
            messages=[{"role": "user", "content": "long"}],
            prepared=PreparedPrompt(prompt_ids=long_pids, block_hashes=chain_hash_blocks(long_pids[:-1])),
            max_tokens=12,
        )
        short_reqs = []
        for idx in range(2):
            sp = [(i * 5 + 20 + idx) % 450 + 10 for i in range(20)]
            short_reqs.append(
                ScheduledRequest(
                    req_id=f"hol_short_{idx}",
                    tenant_id=f"short_{idx}",
                    messages=[{"role": "user", "content": f"s{idx}"}],
                    prepared=PreparedPrompt(prompt_ids=sp, block_hashes=[]),
                    max_tokens=8,
                )
            )
        cancel_pids = [(i * 11 + 7) % 450 + 10 for i in range(40)]
        r_cancel = ScheduledRequest(
            req_id="cancel_me",
            tenant_id="ghost",
            messages=[{"role": "user", "content": "ghost"}],
            prepared=PreparedPrompt(prompt_ids=cancel_pids, block_hashes=[]),
            max_tokens=50,
        )

        sched.submit(r_long)
        for sr in short_reqs:
            sched.submit(sr)
        sched.submit(r_cancel)
        # Immediately cancel ghost request
        assert sched.cancel("cancel_me") is True

        for sr in short_reqs:
            toks, _, fin = _drain_request(sr)
            assert fin is not None and fin[0] == "done" and len(toks) == 8

        toks_l, _, fin_l = _drain_request(r_long)
        assert fin_l is not None and fin_l[0] == "done" and len(toks_l) == 12

        _, _, fin_c = _drain_request(r_cancel)
        assert fin_c is not None and fin_c[0] in ("cancelled", "done")

        # Anti-HoL verification: short prompts MUST reach first token BEFORE long prompt finishes!
        for sr in short_reqs:
            assert sr.first_token_at <= r_long.first_token_at + 0.05

        tel = sched.telemetry()
        assert tel["cancelled_total"] >= 1
        assert sched.kv_pool is not None
        assert sched.kv_pool.active_slots == 0
        assert sched.kv_pool.pinned_pages() == 0
    finally:
        sched.shutdown()


def test_scheduler_solo_turbo_smoke():
    bundle = _make_mock_bundle(seed=503)
    sched = ContinuousBatchingScheduler(
        bundle,
        runtime=RuntimeConfig(use_fused_kernels=True, global_kv_mode="k8v4"),
        serving_mode="solo_turbo",
        draft=None,
        prefix_cache_enabled=True,
    )
    try:
        pids = [15, 25, 35, 45, 55, 65, 75, 85]
        r = ScheduledRequest(
            req_id="solo_1",
            tenant_id="solo",
            messages=[{"role": "user", "content": "hi"}],
            prepared=PreparedPrompt(prompt_ids=pids, block_hashes=[]),
            max_tokens=6,
        )
        sched.submit(r)
        toks, txt, fin = _drain_request(r)
        assert fin is not None and fin[0] == "done"
        assert len(toks) == 6
        assert len(txt) == 6
    finally:
        sched.shutdown()
