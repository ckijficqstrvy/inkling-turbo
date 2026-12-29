# SPDX-License-Identifier: Apache-2.0
"""Prompt rendering, chunked prefill, async-pipelined decode, and memory telemetry."""

from __future__ import annotations

import json
import re
import resource
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import jinja2
import mlx.core as mx

import numpy as np

from .cache import Inkling2Cache
from .detokenizer import IncrementalDetokenizer, render_chat_prompt_fast
from .dialect import extract_message_images
from .loader import LoadedBundle
from .prefix_cache import PrefixCacheManager, find_system_prefix_boundary
from .vision import (
    build_chunk_inputs_embeds,
    count_image_grid_tokens,
    decode_image_bytes,
    decode_image_uri,
    preprocess_images,
)


STOP_TOKEN_IDS = {200006, 199999}  # <|content_model_end_sampling|>, <|endoftext|>
END_MESSAGE_ID = 200010  # <|end_message|>
MODEL_ROLE_PREFIX = "<|message_model|><|content_text|>"
_GEN_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")


def _raise_template_error(msg: str) -> None:
    raise ValueError(msg)


@dataclass
class GenerationResult:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    completion_tokens: int
    prefill_time_s: float
    decode_time_s: float
    ttft_s: float
    prefill_tps: float
    decode_tps: float
    peak_metal_gib: float
    active_metal_gib: float
    rss_gib: float
    spec_stats: Optional[dict[str, Any]] = None
    cached_prompt_tokens: int = 0
    uncertainty_stats: Optional[dict[str, Any]] = None


def _get_rss_gib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024**3)
    return rss / (1024**2)


def render_chat_prompt(
    chat_template: str,
    messages: list[dict[str, Any]],
    reasoning_effort: str | float = "none",
    add_generation_prompt: bool = True,
    tools: Optional[list[dict[str, Any]]] = None,
) -> str:
    return render_chat_prompt_fast(
        chat_template,
        messages,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
    )


def sample_next_token(
    logits: mx.array,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> mx.array:
    """Sample next token ID from [B, 1, V] logits."""
    logits_2d = logits[:, -1, :]
    if temperature <= 0.0:
        return mx.argmax(logits_2d, axis=-1)

    scaled = logits_2d / temperature
    if 0.0 < top_p < 1.0:
        probs = mx.softmax(scaled, axis=-1)
        sorted_indices = mx.argsort(probs, axis=-1)
        sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
        cumulative_probs = mx.cumsum(sorted_probs, axis=-1)
        top_probs = mx.where(
            cumulative_probs > (1.0 - top_p),
            sorted_probs,
            mx.zeros_like(sorted_probs),
        )
        sorted_token = mx.random.categorical(mx.log(top_probs + 1e-30))
        return mx.take_along_axis(
            sorted_indices, sorted_token[..., None], axis=-1
        ).squeeze(-1)

    return mx.random.categorical(scaled)


def _expand_image_tokens(
    prompt_ids: list[int], image_grid_thw: np.ndarray, image_token_id: int
) -> list[int]:
    expanded: list[int] = []
    img_idx = 0
    n_imgs = int(image_grid_thw.shape[0])
    for tid in prompt_ids:
        if tid == image_token_id:
            if img_idx >= n_imgs:
                raise ValueError("Image placeholder count in template exceeds decoded image count")
            cnt = int(image_grid_thw[img_idx].prod())
            expanded.extend([image_token_id] * cnt)
            img_idx += 1
        else:
            expanded.append(tid)
    if img_idx != n_imgs:
        raise ValueError(
            f"Image placeholder count ({img_idx}) does not match decoded images ({n_imgs})"
        )
    return expanded


def count_expanded_prompt_tokens(
    bundle: LoadedBundle,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | float = "none",
    tools: Optional[list[dict[str, Any]]] = None,
    vision_max_side: int = 1280,
    allow_local_image_paths: bool = False,
) -> int:
    """Compute exact prompt token count including expanded visual token slots without running ViT."""
    prompt_text = render_chat_prompt(
        bundle.chat_template, messages, reasoning_effort=reasoning_effort, tools=tools
    )
    base_len = len(bundle.tokenizer.encode(prompt_text).ids)
    image_uris = extract_message_images(messages)
    if not image_uris:
        return base_len
    if bundle.vision is None or bundle.config.vision_config is None:
        return base_len
    vc = bundle.config.vision_config
    extra = 0
    for uri in image_uris:
        raw = decode_image_uri(uri, allow_local_paths=allow_local_image_paths)
        t, r, c = count_image_grid_tokens(
            raw,
            patch_size=vc.native_patch_size,
            merge_size=vc.adapter_merge_size,
            max_side=vision_max_side,
        )
        extra += (t * r * c) - 1
    return base_len + extra


def prepare_multimodal_prompt(
    bundle: LoadedBundle,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | float = "none",
    tools: Optional[list[dict[str, Any]]] = None,
    vision_max_side: int = 1280,
    allow_local_image_paths: bool = False,
) -> tuple[list[int], Optional[mx.array]]:
    """Render prompt, decode/encode images if present, and expand visual token slots."""
    prompt_text = render_chat_prompt(
        bundle.chat_template, messages, reasoning_effort=reasoning_effort, tools=tools
    )
    prompt_ids = bundle.tokenizer.encode(prompt_text).ids
    image_uris = extract_message_images(messages)
    if not image_uris:
        return prompt_ids, None

    if bundle.vision is None or bundle.config.vision_config is None:
        raise ValueError(
            "vision_disabled: 引擎目前未啟用視覺模組，請在控制台開啟「接入視覺模組」或加上 --vision 後重啟引擎。"
        )

    vc = bundle.config.vision_config
    decoded_imgs = [
        decode_image_bytes(decode_image_uri(uri, allow_local_paths=allow_local_image_paths))
        for uri in image_uris
    ]
    pixel_values, image_grid_thw = preprocess_images(
        decoded_imgs,
        patch_size=vc.native_patch_size,
        merge_size=vc.adapter_merge_size,
        max_side=vision_max_side,
    )
    del decoded_imgs

    expanded_ids = _expand_image_tokens(
        prompt_ids, image_grid_thw, int(bundle.config.image_token_id)
    )
    image_embeds = bundle.vision(pixel_values, image_grid_thw, use_cache=True)
    mx.eval(image_embeds)
    del pixel_values
    mx.clear_cache()
    return expanded_ids, image_embeds


def build_prefill_ranges(
    start_offset: int,
    total: int,
    chunk_size: int,
    checkpoint_at: Optional[int] = None,
) -> list[tuple[int, int]]:
    """Build `[start, end)` chunk ranges, splitting at `checkpoint_at` when inside `[start_offset, total)`."""
    ranges: list[tuple[int, int]] = []
    pos = start_offset
    while pos < total:
        end = min(total, pos + chunk_size)
        if checkpoint_at is not None and pos < checkpoint_at < end:
            end = checkpoint_at
        ranges.append((pos, end))
        pos = end
    return ranges


def prefill_prompt(
    bundle: LoadedBundle,
    prompt_ids: list[int],
    cache: Inkling2Cache,
    chunk_size: int = 2048,
    image_embeds: Optional[mx.array] = None,
    *,
    start_offset: int = 0,
    checkpoint_at: Optional[int] = None,
    on_checkpoint: Optional[Callable[[int, Inkling2Cache, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    on_prefill_progress: Optional[Callable[[int, int], bool]] = None,
) -> mx.array:
    """Chunked prefill returning logits of shape [1, 1, V] for the final prompt token."""
    total = len(prompt_ids)
    if start_offset == 0:
        cache.reserve(total + 256)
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
            last_logits = bundle.model(cache=cache, last_only=True, inputs_embeds=chunk_embeds)
        else:
            x = mx.array([chunk], dtype=mx.int32)
            last_logits = bundle.model(x, cache=cache, last_only=True)
        to_eval: list[mx.array] = [last_logits]
        for v in cache.visits:
            if v.kv.keys is not None:
                to_eval.append(v.kv.keys)
            if v.kv.values is not None:
                to_eval.append(v.kv.values)
            for st in v.conv.states:
                if st is not None:
                    to_eval.append(st)
        mx.eval(*to_eval)
        if total > chunk_size or image_embeds is not None:
            mx.clear_cache()

        if checkpoint_at is not None and end == checkpoint_at and on_checkpoint is not None:
            on_checkpoint(end, cache, "system")

        if on_prefill_progress is not None and not on_prefill_progress(end, total):
            if cancel_event is not None:
                cancel_event.set()
            if end < total and on_checkpoint is not None:
                on_checkpoint(end, cache, "partial")
            break
        if cancel_event is not None and cancel_event.is_set():
            if end < total and on_checkpoint is not None:
                on_checkpoint(end, cache, "partial")
            break
    assert last_logits is not None
    return last_logits


def stream_generate(
    bundle: LoadedBundle,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    reasoning_effort: str | float = "none",
    chunk_size: int = 2048,
    stop_on_end_message: bool = True,
    tools: Optional[list[dict[str, Any]]] = None,
    skip_special_tokens: bool = True,
    max_context: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    vision_max_side: int = 1280,
    allow_local_image_paths: bool = False,
    prefix_cache: Optional[PrefixCacheManager] = None,
    on_prefill_progress: Optional[Callable[[int, int], bool]] = None,
    precomputed_prompt: Optional[tuple[list[int], Optional[mx.array]]] = None,
) -> Iterator[tuple[int, str, Optional[GenerationResult]]]:
    """Yield (token_id, text_piece, final_result_or_none) with async-pipelined MLX decode."""
    orig_rt = bundle.model.runtime
    eff_rt = orig_rt.for_reasoning_effort(reasoning_effort)
    bundle.model.runtime = eff_rt
    try:
        yield from _stream_generate_impl(
            bundle,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            chunk_size=chunk_size,
            stop_on_end_message=stop_on_end_message,
            tools=tools,
            skip_special_tokens=skip_special_tokens,
            max_context=max_context,
            cancel_event=cancel_event,
            vision_max_side=vision_max_side,
            allow_local_image_paths=allow_local_image_paths,
            prefix_cache=prefix_cache,
            on_prefill_progress=on_prefill_progress,
            precomputed_prompt=precomputed_prompt,
        )
    finally:
        bundle.model.runtime = orig_rt


def _stream_generate_impl(
    bundle: LoadedBundle,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    reasoning_effort: str | float = "none",
    chunk_size: int = 2048,
    stop_on_end_message: bool = True,
    tools: Optional[list[dict[str, Any]]] = None,
    skip_special_tokens: bool = True,
    max_context: Optional[int] = None,
    cancel_event: Optional[threading.Event] = None,
    vision_max_side: int = 1280,
    allow_local_image_paths: bool = False,
    prefix_cache: Optional[PrefixCacheManager] = None,
    on_prefill_progress: Optional[Callable[[int, int], bool]] = None,
    precomputed_prompt: Optional[tuple[list[int], Optional[mx.array]]] = None,
) -> Iterator[tuple[int, str, Optional[GenerationResult]]]:
    """Internal implementation of `stream_generate`."""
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
    if max_context is not None:
        if len(prompt_ids) >= max_context:
            raise ValueError(
                f"context_length_exceeded: prompt has {len(prompt_ids)} tokens, limit is {max_context}"
            )
        max_tokens = min(max_tokens, max(1, max_context - len(prompt_ids)))

    cache = bundle.model.make_cache()
    image_token_id = int(bundle.config.image_token_id)
    cached_prompt_tokens = 0
    start_offset = 0
    logits: Optional[mx.array] = None

    t_start = time.perf_counter()
    if prefix_cache is not None:
        hit = prefix_cache.match(
            prompt_ids, image_token_id=image_token_id, require_hidden=False
        )
        if hit is not None:
            hit_len = len(hit.token_ids)
            _, cached_logits = prefix_cache.restore(
                hit, cache, target_len=len(prompt_ids) + max_tokens + 16
            )
            cached_prompt_tokens = hit_len
            start_offset = hit_len
            if hit_len == len(prompt_ids) and cached_logits is not None:
                logits = cached_logits

    if logits is None:
        sys_boundary: Optional[int] = None
        if prefix_cache is not None:
            cand = find_system_prefix_boundary(
                prompt_ids,
                image_token_id=image_token_id,
                min_tokens=prefix_cache.min_cache_tokens,
            )
            if cand is not None and cand > start_offset:
                sys_boundary = cand

        def _on_ckpt(boundary: int, c: Inkling2Cache, kind: str) -> None:
            if prefix_cache is not None and boundary > start_offset:
                prefix_cache.store(
                    prompt_ids[:boundary],
                    c,
                    kind=kind,
                    image_token_id=image_token_id,
                )

        logits = prefill_prompt(
            bundle,
            prompt_ids,
            cache,
            chunk_size=chunk_size,
            image_embeds=image_embeds,
            start_offset=start_offset,
            checkpoint_at=sys_boundary,
            on_checkpoint=_on_ckpt if prefix_cache is not None else None,
            cancel_event=cancel_event,
            on_prefill_progress=on_prefill_progress,
        )
        image_embeds = None
        if not (cancel_event is not None and cancel_event.is_set()):
            if prefix_cache is not None and cache.offset == len(prompt_ids) and image_token_id not in prompt_ids:
                prefix_cache.store(
                    prompt_ids,
                    cache,
                    kind="prompt",
                    last_logits=logits,
                    image_token_id=image_token_id,
                )
    else:
        image_embeds = None

    if (cancel_event is not None and cancel_event.is_set()) or (cache.offset < len(prompt_ids)):
        t_first = time.perf_counter()
        yield -1, "", GenerationResult(
            text="",
            token_ids=[],
            prompt_tokens=len(prompt_ids),
            completion_tokens=0,
            prefill_time_s=t_first - t_start,
            decode_time_s=1e-9,
            ttft_s=t_first - t_start,
            prefill_tps=0.0,
            decode_tps=0.0,
            peak_metal_gib=mx.get_peak_memory() / (1024**3),
            active_metal_gib=mx.get_active_memory() / (1024**3),
            rss_gib=_get_rss_gib(),
            cached_prompt_tokens=cached_prompt_tokens,
        )
        return

    first_tok = sample_next_token(logits, temperature=temperature, top_p=top_p)
    mx.eval(first_tok)
    t_first = time.perf_counter()

    prefill_time = t_first - t_start
    generated_ids: list[int] = []
    detok = IncrementalDetokenizer(
        bundle.tokenizer, skip_special_tokens=skip_special_tokens
    )
    decode_start = t_first

    curr_tok = first_tok
    for step in range(max_tokens):
        if cancel_event is not None and cancel_event.is_set():
            break
        # Launch next step asynchronously before Python detokenizes current token.
        next_tok: Optional[mx.array] = None
        if step + 1 < max_tokens:
            next_logits = bundle.model(curr_tok[:, None], cache=cache, last_only=True)
            next_tok = sample_next_token(
                next_logits, temperature=temperature, top_p=top_p
            )
            mx.async_eval(next_tok)

        tok_id = int(curr_tok.item())
        if tok_id in STOP_TOKEN_IDS or (stop_on_end_message and tok_id == END_MESSAGE_ID):
            break

        generated_ids.append(tok_id)
        piece = detok.add_token(tok_id)
        yield tok_id, piece, None

        if next_tok is None:
            break
        curr_tok = next_tok

    tail_piece = detok.flush()
    if tail_piece:
        yield generated_ids[-1] if generated_ids else -1, tail_piece, None

    mx.synchronize()
    t_end = time.perf_counter()
    decode_time = max(t_end - decode_start, 1e-9)
    n_gen = len(generated_ids)
    full_text = bundle.tokenizer.decode(
        generated_ids, skip_special_tokens=skip_special_tokens
    )

    computed_tokens = max(0, len(prompt_ids) - cached_prompt_tokens)
    result = GenerationResult(
        text=full_text,
        token_ids=generated_ids,
        prompt_tokens=len(prompt_ids),
        completion_tokens=n_gen,
        prefill_time_s=prefill_time,
        decode_time_s=decode_time,
        ttft_s=prefill_time,
        prefill_tps=(computed_tokens / max(prefill_time, 1e-9)) if computed_tokens > 0 else 0.0,
        decode_tps=n_gen / decode_time,
        peak_metal_gib=mx.get_peak_memory() / (1024**3),
        active_metal_gib=mx.get_active_memory() / (1024**3),
        rss_gib=_get_rss_gib(),
        cached_prompt_tokens=cached_prompt_tokens,
    )
    yield -1, "", result


def generate(
    bundle: LoadedBundle,
    messages: list[dict[str, Any]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    reasoning_effort: str | float = "none",
    chunk_size: int = 2048,
) -> GenerationResult:
    final: Optional[GenerationResult] = None
    for _, _, res in stream_generate(
        bundle,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        reasoning_effort=reasoning_effort,
        chunk_size=chunk_size,
    ):
        if res is not None:
            final = res
    assert final is not None
    return final
