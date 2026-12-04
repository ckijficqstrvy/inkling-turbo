"""Prompt rendering, chunked prefill, async-pipelined decode, and memory telemetry."""

from __future__ import annotations

import json
import re
import resource
import sys
import time
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import jinja2
import mlx.core as mx

from .cache import Inkling2Cache
from .loader import LoadedBundle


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
) -> str:
    env = jinja2.Environment(autoescape=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(
        v, ensure_ascii=False, **kw
    )
    env.globals["raise_exception"] = _raise_template_error
    cleaned_template = _GEN_TAG_RE.sub("", chat_template)
    tmpl = env.from_string(cleaned_template)
    rendered = tmpl.render(
        messages=messages,
        reasoning_effort=reasoning_effort,
        tools=None,
    )
    if add_generation_prompt:
        is_none = str(reasoning_effort).strip().lower() in ("none", "0", "0.0", "off", "false")
        rendered += MODEL_ROLE_PREFIX if is_none else "<|message_model|>"
    return rendered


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


def prefill_prompt(
    bundle: LoadedBundle,
    prompt_ids: list[int],
    cache: Inkling2Cache,
    chunk_size: int = 2048,
) -> mx.array:
    """Chunked prefill returning logits of shape [1, 1, V] for the final prompt token."""
    total = len(prompt_ids)
    last_logits: Optional[mx.array] = None
    for start in range(0, total, chunk_size):
        chunk = prompt_ids[start : start + chunk_size]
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
        if total > chunk_size:
            mx.clear_cache()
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
) -> Iterator[tuple[int, str, Optional[GenerationResult]]]:
    """Yield (token_id, text_piece, final_result_or_none) with async-pipelined MLX decode."""
    prompt_text = render_chat_prompt(
        bundle.chat_template, messages, reasoning_effort=reasoning_effort
    )
    prompt_ids = bundle.tokenizer.encode(prompt_text).ids

    mx.clear_cache()
    mx.reset_peak_memory()
    cache = bundle.model.make_cache()

    t_start = time.perf_counter()
    logits = prefill_prompt(bundle, prompt_ids, cache, chunk_size=chunk_size)
    first_tok = sample_next_token(logits, temperature=temperature, top_p=top_p)
    mx.eval(first_tok)
    t_first = time.perf_counter()

    prefill_time = t_first - t_start
    generated_ids: list[int] = []
    emitted_len = 0
    decode_start = t_first

    curr_tok = first_tok
    for step in range(max_tokens):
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
        decoded_so_far = bundle.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if "\ufffd" in decoded_so_far[emitted_len:]:
            piece = ""
        else:
            piece = decoded_so_far[emitted_len:]
            emitted_len = len(decoded_so_far)
        yield tok_id, piece, None

        if next_tok is None:
            break
        curr_tok = next_tok

    mx.synchronize()
    t_end = time.perf_counter()
    decode_time = max(t_end - decode_start, 1e-9)
    n_gen = len(generated_ids)
    full_text = bundle.tokenizer.decode(generated_ids, skip_special_tokens=True)

    result = GenerationResult(
        text=full_text,
        token_ids=generated_ids,
        prompt_tokens=len(prompt_ids),
        completion_tokens=n_gen,
        prefill_time_s=prefill_time,
        decode_time_s=decode_time,
        ttft_s=prefill_time,
        prefill_tps=len(prompt_ids) / max(prefill_time, 1e-9),
        decode_tps=n_gen / decode_time,
        peak_metal_gib=mx.get_peak_memory() / (1024**3),
        active_metal_gib=mx.get_active_memory() / (1024**3),
        rss_gib=_get_rss_gib(),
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
