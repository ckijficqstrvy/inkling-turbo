# SPDX-License-Identifier: Apache-2.0
"""DFlash 2 speculative decoding engine with O(1) rollback for Inkling-2-Mini."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import mlx.core as mx

from .cache import Inkling2Cache
from .detokenizer import IncrementalDetokenizer
from .dflash2 import DFlash2DraftModel, trim_draft_cache
from .generate import (
    END_MESSAGE_ID,
    STOP_TOKEN_IDS,
    GenerationResult,
    _get_rss_gib,
    build_prefill_ranges,
    prepare_multimodal_prompt,
    render_chat_prompt,
    sample_next_token,
)
from .loader import LoadedBundle
from .prefix_cache import PrefixCacheManager, find_system_prefix_boundary
from .vision import build_chunk_inputs_embeds


_M5_DRAFT_MS = 6.16
_M5_LONG_DRAFT_MS = 7.68
# Empirically measured median Target verify(L) latency (ms) for L = 1..8 on Apple M5 (d4h4 + k5_core3)
_M5_VERIFY_MS = (23.56, 30.36, 35.58, 39.45, 45.40, 46.72, 50.89, 56.58)
# Long-context (>=4K, full W=1024 sliding + k8v4 sparse=4096, read-only ring verify) latency curve (ms)
_M5_LONG_VERIFY_MS = (30.90, 39.50, 45.90, 50.90, 57.90, 60.20, 65.10, 71.50)
_ROOFLINE_SHORT_CTX = 512
_ROOFLINE_LONG_CTX = 4096


def _choose_adaptive_verify_len(
    conf_probs: list[float],
    *,
    mode: str,
    min_p: float,
    conf_power: float,
    max_len: int,
    context_len: int = 0,
) -> int:
    """Select verify block length L in [1, max_len] from per-position draft probabilities."""
    n_draft = min(len(conf_probs), max_len - 1)
    if n_draft <= 0 or mode == "off":
        return max_len

    if mode == "min_p":
        keep = 0
        for p in conf_probs[:n_draft]:
            if p < min_p:
                break
            keep += 1
        return 1 + keep

    if mode == "roofline":
        if context_len <= _ROOFLINE_SHORT_CTX:
            alpha = 0.0
        elif context_len >= _ROOFLINE_LONG_CTX:
            alpha = 1.0
        else:
            alpha = (context_len - _ROOFLINE_SHORT_CTX) / (
                _ROOFLINE_LONG_CTX - _ROOFLINE_SHORT_CTX
            )
        draft_ms = _M5_DRAFT_MS + alpha * (_M5_LONG_DRAFT_MS - _M5_DRAFT_MS)

        def _v_ms(cand_l: int) -> float:
            if cand_l <= len(_M5_VERIFY_MS):
                short_v = _M5_VERIFY_MS[cand_l - 1]
                long_v = _M5_LONG_VERIFY_MS[cand_l - 1]
                return short_v + alpha * (long_v - short_v)
            slope = 4.7 + alpha * 1.1
            base = _M5_VERIFY_MS[-1] + alpha * (_M5_LONG_VERIFY_MS[-1] - _M5_VERIFY_MS[-1])
            return base + slope * (cand_l - len(_M5_VERIFY_MS))

        best_l = 1
        best_tps = 1.0 / (draft_ms + _v_ms(1))
        cum_p = 1.0
        exp_emitted = 1.0
        for idx in range(n_draft):
            p = max(0.0, min(1.0, conf_probs[idx]))
            p_cal = p**conf_power if conf_power != 1.0 else p
            cum_p *= p_cal
            exp_emitted += cum_p
            cand_l = idx + 2
            verify_ms = _v_ms(cand_l)
            tps = exp_emitted / (draft_ms + verify_ms)
            if tps > best_tps:
                best_tps = tps
                best_l = cand_l
        return best_l

    raise ValueError(f"Unknown adaptive_verify mode: {mode!r}")


@dataclass
class SpeculativeStats:
    block_size: int
    draft_steps: int = 0
    total_proposed: int = 0
    total_accepted: int = 0
    total_emitted_in_loop: int = 0
    fallback_1tok_tokens: int = 0
    dflash_steps: int = 0
    prompt_lookup_steps: int = 0
    prompt_lookup_accepted: int = 0
    total_verify_tokens: int = 0
    truncated_steps: int = 0
    saved_verify_tokens: int = 0
    tree_steps: int = 0
    tree_branch_hits: int = 0

    @property
    def mean_accept_len(self) -> float:
        return (
            self.total_emitted_in_loop / self.draft_steps
            if self.draft_steps > 0
            else 0.0
        )

    @property
    def mean_verify_len(self) -> float:
        return (
            self.total_verify_tokens / self.draft_steps
            if self.draft_steps > 0
            else 0.0
        )

    @property
    def accept_rate(self) -> float:
        return (
            self.total_accepted / self.total_proposed
            if self.total_proposed > 0
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "draft_steps": self.draft_steps,
            "total_proposed": self.total_proposed,
            "total_accepted": self.total_accepted,
            "mean_accept_len": round(self.mean_accept_len, 3),
            "mean_verify_len": round(self.mean_verify_len, 3),
            "accept_rate": round(self.accept_rate, 4),
            "fallback_1tok_tokens": self.fallback_1tok_tokens,
            "dflash_steps": self.dflash_steps,
            "prompt_lookup_steps": self.prompt_lookup_steps,
            "prompt_lookup_accepted": self.prompt_lookup_accepted,
            "truncated_steps": self.truncated_steps,
            "saved_verify_tokens": self.saved_verify_tokens,
            "tree_steps": self.tree_steps,
            "tree_branch_hits": self.tree_branch_hits,
        }


def _sampling_probs(
    logits: mx.array, temperature: float, top_p: float = 0.95
) -> mx.array:
    scores = logits.astype(mx.float32) / temperature
    probs = mx.softmax(scores, axis=-1)
    if 0.0 < top_p < 1.0:
        vocab = probs.shape[-1]
        if vocab > 512:
            k_p = 256
            top_idx = mx.argpartition(-probs, k_p - 1, axis=-1)[..., :k_p]
            top_vals = mx.take_along_axis(probs, top_idx, axis=-1)
            if bool(mx.all(mx.sum(top_vals, axis=-1) >= top_p).item()):
                order = mx.argsort(-top_vals, axis=-1)
                sorted_vals = mx.take_along_axis(top_vals, order, axis=-1)
                keep = mx.cumsum(sorted_vals, axis=-1) - sorted_vals < top_p
                sorted_vals = mx.where(keep, sorted_vals, 0)
                sorted_vals = sorted_vals / mx.maximum(
                    mx.sum(sorted_vals, axis=-1, keepdims=True), 1e-30
                )
                kept_idx = mx.take_along_axis(top_idx, order, axis=-1)
                return mx.put_along_axis(
                    mx.zeros_like(probs), kept_idx, sorted_vals, axis=-1
                )
        order = mx.argsort(-probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, order, axis=-1)
        keep = mx.cumsum(sorted_probs, axis=-1) - sorted_probs < top_p
        sorted_probs = mx.where(keep, sorted_probs, 0)
        probs = mx.put_along_axis(mx.zeros_like(probs), order, sorted_probs, axis=-1)
        probs = probs / mx.maximum(mx.sum(probs, axis=-1, keepdims=True), 1e-30)
    return probs


def _compact_topp_probs(
    logits: mx.array, temperature: float, top_p: float, k_p: int = 256
) -> Optional[tuple[mx.array, mx.array]]:
    """Return (kept_idx, norm_probs) of shape (..., k_p) when top_k covers top_p mass."""
    if not (0.0 < top_p < 1.0) or logits.shape[-1] <= 512:
        return None
    scores = logits.astype(mx.float32) / temperature
    lse = mx.logsumexp(scores, axis=-1, keepdims=True)
    top_idx = mx.argpartition(-scores, k_p - 1, axis=-1)[..., :k_p]
    top_vals = mx.exp(mx.take_along_axis(scores, top_idx, axis=-1) - lse)
    if not bool(mx.all(mx.sum(top_vals, axis=-1) >= top_p).item()):
        return None
    order = mx.argsort(-top_vals, axis=-1)
    sorted_vals = mx.take_along_axis(top_vals, order, axis=-1)
    keep = (mx.cumsum(sorted_vals, axis=-1) - sorted_vals) < top_p
    sorted_vals = mx.where(keep, sorted_vals, 0.0)
    norm_vals = sorted_vals / mx.maximum(
        mx.sum(sorted_vals, axis=-1, keepdims=True), 1e-30
    )
    kept_idx = mx.take_along_axis(top_idx, order, axis=-1)
    return kept_idx, norm_vals


def _compact_rejection_sample(
    v_logits: mx.array,
    draft_tokens: mx.array,
    draft_probs: mx.array,
    draft_indices: mx.array,
    temperature: float,
    top_p: float,
    extra_eval: Optional[mx.array] = None,
) -> tuple[int, int, list[int]]:
    """Top-k exact rejection sampler avoiding full-vocab probability scatter."""
    compact = _compact_topp_probs(v_logits, temperature, top_p)
    if compact is None:
        target_probs = _sampling_probs(v_logits, temperature, top_p)
        to_eval = [target_probs, draft_tokens, draft_probs, draft_indices]
        if extra_eval is not None:
            to_eval.append(extra_eval)
        mx.eval(*to_eval)
        d_list = draft_tokens[0].tolist()
        acc, bon = _rejection_sample(
            draft_tokens, target_probs, draft_probs, draft_indices
        )
        return acc, bon, d_list

    kept_idx, norm_vals = compact
    gamma = draft_tokens.shape[1]
    p = mx.sum(
        norm_vals[:, :gamma] * (kept_idx[:, :gamma] == draft_tokens[..., None]),
        axis=-1,
    )
    q = mx.sum(draft_probs * (draft_indices == draft_tokens[..., None]), axis=-1)
    acc_arr = mx.sum(
        mx.cumprod((mx.random.uniform(shape=q.shape) * q < p).astype(mx.int32), axis=-1),
        axis=-1,
    )[0]
    to_eval = [acc_arr, kept_idx, norm_vals, draft_tokens, draft_probs, draft_indices]
    if extra_eval is not None:
        to_eval.append(extra_eval)
    mx.eval(*to_eval)

    accepted = int(acc_arr.item())
    d_list = draft_tokens[0].tolist()
    if accepted == gamma:
        last_probs = norm_vals[0, gamma : gamma + 1]
        j = int(mx.random.categorical(mx.log(mx.maximum(last_probs, 1e-30)))[0].item())
        return accepted, int(kept_idx[0, gamma, j].item()), d_list

    t_idx = kept_idx[0, accepted]
    t_val = norm_vals[0, accepted]
    d_idx = draft_indices[0, accepted]
    d_val = draft_probs[0, accepted]
    q_on_t = mx.sum(
        mx.where(t_idx[:, None] == d_idx[None, :], d_val[None, :], 0.0), axis=-1
    )
    residual = mx.maximum(t_val - q_on_t, 0.0)
    total = mx.sum(residual)
    res_probs = mx.where(total > 0.0, residual / mx.maximum(total, 1e-30), t_val)
    j = int(
        mx.random.categorical(mx.log(mx.maximum(res_probs[None], 1e-30)))[0].item()
    )
    return accepted, int(t_idx[j].item()), d_list


def _rejection_sample(
    draft_tokens: mx.array,
    target_probs: mx.array,
    draft_probs: mx.array,
    draft_indices: mx.array,
) -> tuple[int, int]:
    gamma = draft_tokens.shape[1]
    p = mx.take_along_axis(
        target_probs[:, :gamma], draft_tokens[..., None], axis=-1
    )[..., 0]
    q = mx.sum(draft_probs * (draft_indices == draft_tokens[..., None]), axis=-1)
    accepted = int(
        mx.sum(
            mx.cumprod(
                (mx.random.uniform(shape=q.shape) * q < p).astype(mx.int32), axis=-1
            ),
            axis=-1,
        )[0].item()
    )
    if accepted == gamma:
        return accepted, int(mx.random.categorical(mx.log(mx.maximum(target_probs[:, -1], 1e-30)))[0].item())

    residual = target_probs[0, accepted]
    indices = draft_indices[0, accepted]
    values = mx.take(residual, indices) - draft_probs[0, accepted]
    residual = mx.put_along_axis(
        residual[None], indices[None], values[None], axis=-1
    )[0]
    residual = mx.maximum(residual, 0)
    total = mx.sum(residual)
    residual = mx.where(
        total > 0,
        residual / mx.maximum(total, 1e-30),
        target_probs[0, accepted],
    )
    bonus = int(
        mx.random.categorical(mx.log(mx.maximum(residual[None], 1e-30)))[0].item()
    )
    return accepted, bonus


def prefill_with_capture(
    bundle: LoadedBundle,
    prompt_ids: list[int],
    cache: Inkling2Cache,
    target_layer_ids: tuple[int, ...],
    hidden_limit: int = 2047,
    chunk_size: int = 2048,
    image_embeds: Optional[mx.array] = None,
    *,
    start_offset: int = 0,
    initial_hidden: Optional[mx.array] = None,
    checkpoint_at: Optional[int] = None,
    on_checkpoint: Optional[Callable[[int, Inkling2Cache, mx.array, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    on_prefill_progress: Optional[Callable[[int, int], bool]] = None,
) -> tuple[mx.array, mx.array, int]:
    """Chunked prefill capturing target features up to draft sliding window limit."""
    total = len(prompt_ids)
    if start_offset == 0:
        cache.reserve(total + 256)
    hidden_chunks: list[mx.array] = [initial_hidden] if initial_hidden is not None else []
    last_logits: Optional[mx.array] = None
    img_cursor = 0
    image_token_id = int(bundle.config.image_token_id)
    for start, end in build_prefill_ranges(start_offset, total, chunk_size, checkpoint_at):
        if cancel_event is not None and cancel_event.is_set():
            break
        chunk = prompt_ids[start:end]
        if image_embeds is not None and image_token_id in chunk:
            chunk_embeds, img_cursor = build_chunk_inputs_embeds(
                bundle.model.model.embed,
                chunk,
                image_embeds,
                img_cursor,
                image_token_id=image_token_id,
            )
            last_logits, caps = bundle.model(
                cache=cache,
                last_only=True,
                capture_layer_ids=target_layer_ids,
                inputs_embeds=chunk_embeds,
            )
        else:
            x = mx.array([chunk], dtype=mx.int32)
            last_logits, caps = bundle.model(
                x, cache=cache, last_only=True, capture_layer_ids=target_layer_ids
            )
        feat = mx.concatenate(caps, axis=-1)
        if hidden_chunks:
            feat = mx.concatenate([hidden_chunks[0], feat], axis=1)
        hidden_chunks = [feat[:, -hidden_limit:]]
        to_eval: list[mx.array] = [last_logits, hidden_chunks[0]]
        for v in cache.visits:
            to_eval.extend(v.kv.eval_arrays())
            for st in v.conv.states:
                if st is not None:
                    to_eval.append(st)
        mx.eval(*to_eval)
        if total > chunk_size or image_embeds is not None:
            mx.clear_cache()

        if checkpoint_at is not None and end == checkpoint_at and on_checkpoint is not None:
            on_checkpoint(end, cache, hidden_chunks[0], "system")

        if on_prefill_progress is not None and not on_prefill_progress(end, total):
            if cancel_event is not None:
                cancel_event.set()
            if end < total and on_checkpoint is not None:
                on_checkpoint(end, cache, hidden_chunks[0], "partial")
            break
        if cancel_event is not None and cancel_event.is_set():
            if end < total and on_checkpoint is not None:
                on_checkpoint(end, cache, hidden_chunks[0], "partial")
            break
    assert last_logits is not None and hidden_chunks
    hidden = hidden_chunks[0]
    return last_logits, hidden, total - hidden.shape[1]


def stream_speculative_generate(
    bundle: LoadedBundle,
    draft: DFlash2DraftModel,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    reasoning_effort: str | float = "none",
    block_size: Optional[int] = None,
    chunk_size: int = 2048,
    stop_on_end_message: bool = True,
    adaptive_draft: bool = False,
    min_tau_threshold: float = 2.3,
    adaptive_verify: str = "off",
    verify_min_p: float = 0.35,
    verify_conf_power: float = 1.0,
    enable_prompt_lookup: bool = True,
    draft_head_bits: Optional[int] = None,
    tools: Optional[list[dict[str, Any]]] = None,
    skip_special_tokens: bool = True,
    max_context: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    vision_max_side: int = 1280,
    allow_local_image_paths: bool = False,
    prefix_cache: Optional[PrefixCacheManager] = None,
    on_prefill_progress: Optional[Callable[[int, int], bool]] = None,
    precomputed_prompt: Optional[tuple[list[int], Optional[mx.array]]] = None,
    draft_max_ctx: int = 0,
    adaptive_tree: bool = False,
    tree_tau_thresh: float = 3.8,
) -> Iterator[tuple[int, str, Optional[GenerationResult]]]:
    """Yield (last_tok_id, text_piece, final_result_or_none) using DFlash 2 drafting."""
    orig_rt = bundle.model.runtime
    eff_rt = orig_rt.for_reasoning_effort(reasoning_effort)
    bundle.model.runtime = eff_rt
    try:
        yield from _stream_speculative_generate_impl(
            bundle,
            draft,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            block_size=block_size,
            chunk_size=chunk_size,
            stop_on_end_message=stop_on_end_message,
            adaptive_draft=adaptive_draft,
            min_tau_threshold=min_tau_threshold,
            adaptive_verify=adaptive_verify,
            verify_min_p=verify_min_p,
            verify_conf_power=verify_conf_power,
            enable_prompt_lookup=enable_prompt_lookup,
            draft_head_bits=draft_head_bits,
            tools=tools,
            skip_special_tokens=skip_special_tokens,
            max_context=max_context,
            cancel_event=cancel_event,
            vision_max_side=vision_max_side,
            allow_local_image_paths=allow_local_image_paths,
            prefix_cache=prefix_cache,
            on_prefill_progress=on_prefill_progress,
            precomputed_prompt=precomputed_prompt,
            draft_max_ctx=draft_max_ctx,
            adaptive_tree=adaptive_tree,
            tree_tau_thresh=tree_tau_thresh,
        )
    finally:
        bundle.model.runtime = orig_rt


def _stream_speculative_generate_impl(
    bundle: LoadedBundle,
    draft: DFlash2DraftModel,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    reasoning_effort: str | float = "none",
    block_size: Optional[int] = None,
    chunk_size: int = 2048,
    stop_on_end_message: bool = True,
    adaptive_draft: bool = False,
    min_tau_threshold: float = 2.3,
    adaptive_verify: str = "off",
    verify_min_p: float = 0.35,
    verify_conf_power: float = 1.0,
    enable_prompt_lookup: bool = True,
    draft_head_bits: Optional[int] = None,
    tools: Optional[list[dict[str, Any]]] = None,
    skip_special_tokens: bool = True,
    max_context: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    vision_max_side: int = 1280,
    allow_local_image_paths: bool = False,
    prefix_cache: Optional[PrefixCacheManager] = None,
    on_prefill_progress: Optional[Callable[[int, int], bool]] = None,
    precomputed_prompt: Optional[tuple[list[int], Optional[mx.array]]] = None,
    draft_max_ctx: int = 0,
    adaptive_tree: bool = False,
    tree_tau_thresh: float = 3.8,
) -> Iterator[tuple[int, str, Optional[GenerationResult]]]:
    """Internal implementation of `stream_speculative_generate`."""
    mx.clear_cache()
    mx.reset_peak_memory()
    if precomputed_prompt is not None:
        prompt_ids, image_embeds = precomputed_prompt
    else:
        prompt_ids, image_embeds = prepare_multimodal_prompt(
            bundle,
            messages,
            reasoning_effort=reasoning_effort,
            tools=tools,
            vision_max_side=vision_max_side,
            allow_local_image_paths=allow_local_image_paths,
        )
    prompt_len = len(prompt_ids)
    if max_context is not None:
        if prompt_len >= max_context:
            raise ValueError(
                f"context_length_exceeded: prompt has {prompt_len} tokens, limit is {max_context}"
            )
        max_tokens = min(max_tokens, max(1, max_context - prompt_len))

    draft.bind(bundle.model, draft_head_bits=draft_head_bits)
    eff_block_size = int(block_size or draft.config.block_size)
    mask_id = int(draft.config.mask_token_id)
    target_layer_ids = tuple(draft.config.target_layer_ids)
    hidden_limit = (
        (draft.config.sliding_window - 1)
        if draft.config.sliding_window is not None
        else 2047
    )

    target_cache = bundle.model.make_cache()
    draft_cache = draft.make_cache()
    image_token_id = int(bundle.config.image_token_id)

    cached_prompt_tokens = 0
    start_offset = 0
    initial_hidden: Optional[mx.array] = None
    logits: Optional[mx.array] = None
    hidden: Optional[mx.array] = None

    t_start = time.perf_counter()
    if prefix_cache is not None:
        hit = prefix_cache.match(
            prompt_ids, image_token_id=image_token_id, require_hidden=True
        )
        if hit is not None:
            hit_len = len(hit.token_ids)
            restored_hidden, cached_logits = prefix_cache.restore(
                hit, target_cache, target_len=prompt_len + min(max_tokens, 512) + eff_block_size + 16
            )
            if restored_hidden is not None:
                initial_hidden = restored_hidden[:, -hidden_limit:]
                cached_prompt_tokens = hit_len
                start_offset = hit_len
                if hit_len == prompt_len and cached_logits is not None:
                    logits = cached_logits
                    hidden = initial_hidden

    if logits is None or hidden is None:
        sys_boundary: Optional[int] = None
        if prefix_cache is not None:
            cand = find_system_prefix_boundary(
                prompt_ids,
                image_token_id=image_token_id,
                min_tokens=prefix_cache.min_cache_tokens,
            )
            if cand is not None and cand > start_offset:
                sys_boundary = cand

        def _on_ckpt(boundary: int, c: Inkling2Cache, h_tail: mx.array, kind: str) -> None:
            if prefix_cache is not None and boundary > start_offset:
                prefix_cache.store(
                    prompt_ids[:boundary],
                    c,
                    kind=kind,
                    hidden_tail=h_tail,
                    image_token_id=image_token_id,
                )

        logits, hidden, hidden_offset = prefill_with_capture(
            bundle,
            prompt_ids,
            target_cache,
            target_layer_ids,
            hidden_limit=hidden_limit,
            chunk_size=chunk_size,
            image_embeds=image_embeds,
            start_offset=start_offset,
            initial_hidden=initial_hidden,
            checkpoint_at=sys_boundary,
            on_checkpoint=_on_ckpt if prefix_cache is not None else None,
            cancel_event=cancel_event,
            on_prefill_progress=on_prefill_progress,
        )
        image_embeds = None
        if not (cancel_event is not None and cancel_event.is_set()):
            if prefix_cache is not None and target_cache.offset == prompt_len and image_token_id not in prompt_ids:
                prefix_cache.store(
                    prompt_ids,
                    target_cache,
                    kind="prompt",
                    hidden_tail=hidden,
                    last_logits=logits,
                    image_token_id=image_token_id,
                )
    else:
        image_embeds = None
        hidden_offset = prompt_len - hidden.shape[1]

    if (cancel_event is not None and cancel_event.is_set()) or (target_cache.offset < prompt_len):
        t_first = time.perf_counter()
        yield -1, "", GenerationResult(
            text="",
            token_ids=[],
            prompt_tokens=prompt_len,
            completion_tokens=0,
            prefill_time_s=t_first - t_start,
            decode_time_s=1e-9,
            ttft_s=t_first - t_start,
            prefill_tps=0.0,
            decode_tps=0.0,
            peak_metal_gib=mx.get_peak_memory() / (1024**3),
            active_metal_gib=mx.get_active_memory() / (1024**3),
            rss_gib=_get_rss_gib(),
            spec_stats=SpeculativeStats(block_size=eff_block_size).to_dict(),
            cached_prompt_tokens=cached_prompt_tokens,
        )
        return
    for c in draft_cache:
        c.offset = hidden_offset
    first_tok_arr = sample_next_token(logits, temperature=temperature, top_p=top_p)
    mx.eval(first_tok_arr, hidden)
    t_first = time.perf_counter()

    prefill_time = t_first - t_start
    decode_start = t_first
    first_tok = int(first_tok_arr.item())

    generated_ids: list[int] = []
    detok = IncrementalDetokenizer(
        bundle.tokenizer, skip_special_tokens=skip_special_tokens
    )
    stats = SpeculativeStats(block_size=eff_block_size)

    if first_tok not in STOP_TOKEN_IDS and not (
        stop_on_end_message and first_tok == END_MESSAGE_ID
    ):
        generated_ids.append(first_tok)
        yield first_tok, detok.add_token(first_tok), None

        ewma_tau = float(eff_block_size)
        ewma_step_ms = _M5_DRAFT_MS + _M5_VERIFY_MS[min(eff_block_size, len(_M5_VERIFY_MS)) - 1]
        dflash_emitted_total = 0
        dflash_ms_total = 0.0
        slow_streak = 0
        fallback_to_1tok = bool(draft_max_ctx > 0 and prompt_len > draft_max_ctx)

        use_plookup = enable_prompt_lookup and temperature <= 0.0
        allow_2gram = prompt_len >= 1024
        plookup_seq = list(prompt_ids) + [first_tok] if use_plookup else []
        ngram4_idx: dict[tuple[int, int, int, int], int] = {}
        ngram3_idx: dict[tuple[int, int, int], int] = {}
        ngram2_idx: dict[tuple[int, int], int] = {}
        idx4_end = 0
        idx3_end = 0
        idx2_end = 0

        def _sync_ngram() -> None:
            nonlocal idx4_end, idx3_end, idx2_end
            n_seq = len(plookup_seq)
            lim4 = n_seq - 4
            while idx4_end < lim4:
                ngram4_idx[
                    (
                        plookup_seq[idx4_end],
                        plookup_seq[idx4_end + 1],
                        plookup_seq[idx4_end + 2],
                        plookup_seq[idx4_end + 3],
                    )
                ] = idx4_end
                idx4_end += 1
            lim3 = n_seq - 3
            while idx3_end < lim3:
                ngram3_idx[
                    (
                        plookup_seq[idx3_end],
                        plookup_seq[idx3_end + 1],
                        plookup_seq[idx3_end + 2],
                    )
                ] = idx3_end
                idx3_end += 1
            if allow_2gram:
                lim2 = n_seq - 2
                while idx2_end < lim2:
                    ngram2_idx[(plookup_seq[idx2_end], plookup_seq[idx2_end + 1])] = idx2_end
                    idx2_end += 1

        if use_plookup:
            _sync_ngram()

        while not fallback_to_1tok and len(generated_ids) < max_tokens:
            if cancel_event is not None and cancel_event.is_set():
                break
            n_gen = len(generated_ids)
            bs = min(eff_block_size, max_tokens - n_gen + 1)
            if bs <= 1:
                break

            lookup_cand: Optional[list[int]] = None
            if use_plookup:
                n_seq = len(plookup_seq)
                # M=1..16 lossless verify ceiling: allow Prompt Lookup up to 15 tokens (L=16) on k8v4!
                pl_max_cand = min(15, max_tokens - n_gen) if bundle.model.runtime.global_kv_mode == "k8v4" else (bs - 1)
                if n_seq >= 7 and pl_max_cand >= 1:
                    pos = ngram4_idx.get(
                        (plookup_seq[-4], plookup_seq[-3], plookup_seq[-2], plookup_seq[-1])
                    )
                    if pos is not None and pos + 7 <= n_seq:
                        lookup_cand = plookup_seq[pos + 4 : min(n_seq, pos + 4 + pl_max_cand)]
                if lookup_cand is None and n_seq >= 6 and pl_max_cand >= 1:
                    pos = ngram3_idx.get(
                        (plookup_seq[-3], plookup_seq[-2], plookup_seq[-1])
                    )
                    if pos is not None and pos + 6 <= n_seq:
                        lookup_cand = plookup_seq[pos + 3 : min(n_seq, pos + 3 + min(pl_max_cand, bs - 1))]
                if lookup_cand is None and allow_2gram and n_seq >= 5:
                    pos = ngram2_idx.get((plookup_seq[-2], plookup_seq[-1]))
                    if pos is not None and pos + 5 <= n_seq:
                        lookup_cand = plookup_seq[pos + 2 : min(n_seq, pos + 2 + bs - 1)]

            if lookup_cand is not None:
                used_plookup = True
                eff_bs = 1 + len(lookup_cand)
                draft_tokens = mx.array([lookup_cand], dtype=mx.int32)
                draft_indices = draft_probs = None
            else:
                used_plookup = False
                eff_bs = bs
                want_tree_try = (
                    adaptive_tree
                    and eff_bs >= 4
                    and stats.dflash_steps >= 2
                    and ewma_tau < tree_tau_thresh
                )
                want_conf = want_tree_try or (
                    adaptive_verify != "off"
                    and not (stats.dflash_steps >= 1 and ewma_tau >= 6.5)
                )
                block = mx.array(
                    [[generated_ids[-1]] + [mask_id] * (eff_bs - 1)], dtype=mx.int32
                )
                draft_tokens, draft_indices, draft_probs = draft.propose(
                    block,
                    hidden,
                    draft_cache,
                    temperature,
                    logits_start=1,
                    return_greedy_probs=want_conf,
                )
                trim_n = draft_cache[0].offset - (prompt_len + n_gen - 1)
                if trim_n > 0:
                    trim_draft_cache(draft_cache, trim_n)

                active_tree = None
                if want_tree_try and draft_indices is not None and draft_probs is not None:
                    from .tree_spec import build_speculative_tree

                    cand_tree = build_speculative_tree(
                        generated_ids[-1],
                        draft_indices,
                        draft_probs,
                        max_nodes=eff_bs,
                    )
                    if cand_tree.is_branched:
                        active_tree = cand_tree
                        eff_bs = cand_tree.num_nodes

                if active_tree is None and want_conf and adaptive_verify != "off" and draft_probs is not None:
                    if temperature <= 0.0:
                        sel_conf = mx.max(draft_probs, axis=-1)[0]
                    else:
                        sel_conf = mx.sum(
                            draft_probs * (draft_indices == draft_tokens[..., None]),
                            axis=-1,
                        )[0]
                    mx.eval(draft_tokens, sel_conf)
                    conf_list = [float(x) for x in sel_conf.tolist()]
                    chosen_bs = _choose_adaptive_verify_len(
                        conf_list,
                        mode=adaptive_verify,
                        min_p=verify_min_p,
                        conf_power=verify_conf_power,
                        max_len=eff_bs,
                        context_len=int(target_cache.offset),
                    )
                    if chosen_bs < eff_bs:
                        stats.truncated_steps += 1
                        stats.saved_verify_tokens += eff_bs - chosen_bs
                        eff_bs = chosen_bs
                        keep_d = eff_bs - 1
                        draft_tokens = draft_tokens[:, :keep_d]
                        if draft_probs is not None:
                            draft_probs = draft_probs[:, :keep_d, :]
                        if draft_indices is not None:
                            draft_indices = draft_indices[:, :keep_d]
                elif active_tree is None:
                    mx.async_eval(draft_tokens)

            if used_plookup:
                active_tree = None

            target_cache.begin_verify()
            if active_tree is not None:
                verify_input = mx.array([active_tree.tokens], dtype=mx.int32)
                v_logits, caps = bundle.model(
                    verify_input,
                    cache=target_cache,
                    last_only=False,
                    capture_layer_ids=target_layer_ids,
                    tree_spec=active_tree,
                )
                step_hidden = mx.concatenate(caps, axis=-1)
                mx.eval(v_logits, step_hidden)
                if temperature <= 0.0:
                    from .tree_spec import verify_tree_greedy

                    accepted_nodes, accepted_toks, bonus = verify_tree_greedy(
                        active_tree, v_logits
                    )
                else:
                    from .tree_spec import verify_tree_rejection_sample

                    accepted_nodes, accepted_toks, bonus = verify_tree_rejection_sample(
                        active_tree,
                        v_logits,
                        temperature=temperature,
                        top_p=top_p,
                    )
                d_list = accepted_toks
                accepted = len(accepted_toks)
                stats.tree_steps += 1
                if accepted_nodes != list(range(len(accepted_nodes))):
                    stats.tree_branch_hits += 1
            else:
                accepted_nodes = None
                anchor = mx.array([[generated_ids[-1]]], dtype=mx.int32)
                verify_input = (
                    anchor
                    if eff_bs == 1
                    else mx.concatenate([anchor, draft_tokens], axis=1)
                )
                v_logits, caps = bundle.model(
                    verify_input,
                    cache=target_cache,
                    last_only=False,
                    capture_layer_ids=target_layer_ids,
                )
                step_hidden = mx.concatenate(caps, axis=-1)

                if eff_bs == 1:
                    if temperature <= 0.0:
                        bonus_arr = mx.argmax(v_logits[:, 0, :], axis=-1)
                    else:
                        bonus_arr = sample_next_token(
                            v_logits, temperature=temperature, top_p=top_p
                        )
                    mx.eval(bonus_arr, step_hidden)
                    d_list = []
                    accepted = 0
                    bonus = int(bonus_arr.item())
                elif temperature <= 0.0:
                    target_tokens = mx.argmax(v_logits, axis=-1)
                    mx.eval(target_tokens, draft_tokens, step_hidden)
                    d_list = draft_tokens[0].tolist()
                    t_list = target_tokens[0].tolist()
                    accepted = next(
                        (i for i in range(len(d_list)) if d_list[i] != t_list[i]),
                        len(d_list),
                    )
                    bonus = int(t_list[accepted])
                else:
                    assert draft_probs is not None
                    accepted, bonus, d_list = _compact_rejection_sample(
                        v_logits,
                        draft_tokens,
                        draft_probs,
                        draft_indices,
                        temperature,
                        top_p,
                        extra_eval=step_hidden,
                    )

            raw_new = d_list[:accepted] + [bonus]
            new_tokens = raw_new[: max_tokens - n_gen]
            stats.draft_steps += 1
            stats.total_verify_tokens += eff_bs
            stats.total_proposed += len(d_list)
            stats.total_accepted += accepted
            stats.total_emitted_in_loop += len(raw_new)
            if used_plookup:
                stats.prompt_lookup_steps += 1
                stats.prompt_lookup_accepted += accepted
            else:
                stats.dflash_steps += 1
                dflash_emitted_total += accepted + 1
                step_emitted = accepted + 1
                step_ms = _M5_DRAFT_MS + (
                    _M5_VERIFY_MS[eff_bs - 1]
                    if eff_bs <= len(_M5_VERIFY_MS)
                    else _M5_VERIFY_MS[-1] + 4.7 * (eff_bs - len(_M5_VERIFY_MS))
                )
                dflash_ms_total += step_ms
                ewma_tau = (
                    float(step_emitted)
                    if stats.dflash_steps == 1
                    else 0.70 * ewma_tau + 0.30 * step_emitted
                )
                ewma_step_ms = (
                    step_ms
                    if stats.dflash_steps == 1
                    else 0.70 * ewma_step_ms + 0.30 * step_ms
                )
                if (ewma_tau / max(ewma_step_ms, 1e-6)) < (1.0 / 29.0):
                    slow_streak += 1
                else:
                    slow_streak = 0

            eos_idx = next(
                (
                    i
                    for i, tid in enumerate(new_tokens)
                    if tid in STOP_TOKEN_IDS
                    or (stop_on_end_message and tid == END_MESSAGE_ID)
                ),
                None,
            )
            if eos_idx is not None:
                kept = new_tokens[:eos_idx]
                if kept:
                    generated_ids.extend(kept)
                    yield kept[-1], detok.add_tokens(kept), None
                if accepted_nodes is not None:
                    target_cache.commit_tree_verify(accepted_nodes)
                else:
                    target_cache.commit_verify(accepted + 1, eff_bs)
                break

            generated_ids.extend(new_tokens)
            yield new_tokens[-1], detok.add_tokens(new_tokens), None
            if use_plookup:
                plookup_seq.extend(new_tokens)
                _sync_ngram()

            n_keep = accepted + 1
            if accepted_nodes is not None:
                target_cache.commit_tree_verify(accepted_nodes)
                kept_hidden = step_hidden[:, mx.array(accepted_nodes, dtype=mx.int32), :]
            else:
                target_cache.commit_verify(n_keep, eff_bs)
                kept_hidden = step_hidden[:, :n_keep, :]
            if used_plookup:
                hidden = mx.concatenate([hidden, kept_hidden], axis=1)
                if hidden.shape[1] > hidden_limit:
                    drop = hidden.shape[1] - hidden_limit
                    hidden = hidden[:, -hidden_limit:]
                    for c in draft_cache:
                        c.offset += drop
            else:
                hidden = kept_hidden

            if adaptive_draft and not used_plookup:
                if adaptive_verify != "off":
                    # Sustained throughput-aware fallback: require 4 consecutive slow steps
                    # AND genuinely poor cumulative throughput so brief thought->answer
                    # transitions never trigger a permanent one-way 1-tok lockout.
                    if (
                        stats.dflash_steps >= 8
                        and slow_streak >= 4
                        and (dflash_emitted_total / max(dflash_ms_total, 1e-6)) < (1.0 / 26.5)
                    ):
                        fallback_to_1tok = True
                        break
                elif (
                    stats.dflash_steps >= 3
                    and ewma_tau < min_tau_threshold
                    and (dflash_emitted_total / stats.dflash_steps) < (min_tau_threshold + 0.6)
                ):
                    fallback_to_1tok = True
                    break

            if len(generated_ids) // 64 > n_gen // 64:
                mx.clear_cache()

        if fallback_to_1tok and len(generated_ids) < max_tokens:
            curr_in = mx.array([generated_ids[-1]], dtype=mx.int32)
            next_logits = bundle.model(curr_in[:, None], cache=target_cache, last_only=True)
            curr_tok = sample_next_token(
                next_logits, temperature=temperature, top_p=top_p
            )
            mx.async_eval(curr_tok)
            while len(generated_ids) < max_tokens:
                if cancel_event is not None and cancel_event.is_set():
                    break
                next_tok: Optional[mx.array] = None
                if len(generated_ids) + 1 < max_tokens:
                    next_logits = bundle.model(
                        curr_tok[:, None], cache=target_cache, last_only=True
                    )
                    next_tok = sample_next_token(
                        next_logits, temperature=temperature, top_p=top_p
                    )
                    mx.async_eval(next_tok)

                tok_id = int(curr_tok.item())
                if tok_id in STOP_TOKEN_IDS or (
                    stop_on_end_message and tok_id == END_MESSAGE_ID
                ):
                    break

                generated_ids.append(tok_id)
                stats.fallback_1tok_tokens += 1
                yield tok_id, detok.add_token(tok_id), None

                if len(generated_ids) % 64 == 0:
                    mx.clear_cache()

                if next_tok is None:
                    break
                curr_tok = next_tok

        tail_piece = detok.flush()
        if tail_piece:
            yield generated_ids[-1] if generated_ids else -1, tail_piece, None

    mx.synchronize()
    t_end = time.perf_counter()
    decode_time = max(t_end - decode_start, 1e-9)
    n_out = len(generated_ids)
    full_text = bundle.tokenizer.decode(
        generated_ids, skip_special_tokens=skip_special_tokens
    )

    computed_tokens = max(0, prompt_len - cached_prompt_tokens)
    result = GenerationResult(
        text=full_text,
        token_ids=generated_ids,
        prompt_tokens=prompt_len,
        completion_tokens=n_out,
        prefill_time_s=prefill_time,
        decode_time_s=decode_time,
        ttft_s=prefill_time,
        prefill_tps=(computed_tokens / max(prefill_time, 1e-9)) if computed_tokens > 0 else 0.0,
        decode_tps=n_out / decode_time,
        peak_metal_gib=mx.get_peak_memory() / (1024**3),
        active_metal_gib=mx.get_active_memory() / (1024**3),
        rss_gib=_get_rss_gib(),
        spec_stats=stats.to_dict(),
        cached_prompt_tokens=cached_prompt_tokens,
    )
    yield -1, "", result


def speculative_generate(
    bundle: LoadedBundle,
    draft: DFlash2DraftModel,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    reasoning_effort: str | float = "none",
    block_size: Optional[int] = None,
    chunk_size: int = 2048,
    adaptive_draft: bool = False,
    min_tau_threshold: float = 2.3,
    adaptive_verify: str = "off",
    verify_min_p: float = 0.35,
    verify_conf_power: float = 1.0,
    enable_prompt_lookup: bool = True,
    draft_head_bits: Optional[int] = None,
    adaptive_tree: bool = False,
    tree_tau_thresh: float = 3.8,
) -> GenerationResult:
    final: Optional[GenerationResult] = None
    for _, _, res in stream_speculative_generate(
        bundle,
        draft,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        reasoning_effort=reasoning_effort,
        block_size=block_size,
        chunk_size=chunk_size,
        adaptive_draft=adaptive_draft,
        min_tau_threshold=min_tau_threshold,
        adaptive_verify=adaptive_verify,
        verify_min_p=verify_min_p,
        verify_conf_power=verify_conf_power,
        enable_prompt_lookup=enable_prompt_lookup,
        draft_head_bits=draft_head_bits,
        adaptive_tree=adaptive_tree,
        tree_tau_thresh=tree_tau_thresh,
    ):
        if res is not None:
            final = res
    assert final is not None
    return final
