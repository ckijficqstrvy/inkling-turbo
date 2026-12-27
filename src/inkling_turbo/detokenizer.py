# SPDX-License-Identifier: Apache-2.0
"""O(1) incremental streaming detokenizer and compiled Jinja2 chat template cache."""

from __future__ import annotations

import functools
import json
import re
from typing import Any, Optional

import jinja2

_GEN_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")
_MODEL_ROLE_PREFIX = "<|message_model|><|content_text|>"


@functools.lru_cache(maxsize=16)
def _compile_chat_template(chat_template: str) -> jinja2.Template:
    env = jinja2.Environment(autoescape=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)

    def _raise_template_error(msg: str) -> None:
        raise ValueError(msg)

    env.globals["raise_exception"] = _raise_template_error
    cleaned = _GEN_TAG_RE.sub("", chat_template)
    return env.from_string(cleaned)


def render_chat_prompt_fast(
    chat_template: str,
    messages: list[dict[str, Any]],
    reasoning_effort: str | float = "none",
    add_generation_prompt: bool = True,
    tools: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Cached Jinja2 chat template rendering (eliminates per-request template recompilation)."""
    tmpl = _compile_chat_template(chat_template)
    rendered = tmpl.render(
        messages=messages,
        reasoning_effort=reasoning_effort,
        tools=tools or None,
    )
    if add_generation_prompt:
        is_none = str(reasoning_effort).strip().lower() in (
            "none",
            "0",
            "0.0",
            "off",
            "false",
        )
        rendered += _MODEL_ROLE_PREFIX if (is_none and not tools) else "<|message_model|>"
    return rendered


class IncrementalDetokenizer:
    """O(1)-per-token streaming detokenizer matching full-sequence tokenizer.decode().

    Instead of re-decoding the entire `generated_ids` list on every step (O(N^2)),
    decodes only a tiny rolling window anchored at the last clean UTF-8 boundary.
    Handles multi-byte Traditional Chinese / emoji UTF-8 sequences and special tags
    without corruption or leading-space drift.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        skip_special_tokens: bool = True,
        anchor_tokens: int = 4,
    ) -> None:
        self._tokenizer = tokenizer
        self._skip_special = bool(skip_special_tokens)
        self._anchor_tokens = max(2, int(anchor_tokens))
        self._window_ids: list[int] = []
        self._emitted_in_window: int = 0
        self._stuck_steps: int = 0

    def _step(self) -> str:
        decoded = self._tokenizer.decode(
            self._window_ids, skip_special_tokens=self._skip_special
        )
        tail = decoded[self._emitted_in_window :]
        if not tail:
            return ""

        rep_idx = tail.find("\ufffd")
        if rep_idx >= 0:
            # Emit any valid text strictly BEFORE the incomplete UTF-8 character,
            # and hold back the incomplete bytes until continuation tokens arrive.
            if rep_idx > 0:
                piece = tail[:rep_idx]
                self._emitted_in_window += rep_idx
                self._stuck_steps = 1
                return piece
            self._stuck_steps += 1
            if self._stuck_steps < 12:
                return ""
            # Genuine invalid byte sequence after 12 tokens -> emit and move on
            self._emitted_in_window = len(decoded)
            self._stuck_steps = 0
            return tail

        piece = tail
        self._emitted_in_window = len(decoded)
        self._stuck_steps = 0

        # Slide window only at a clean boundary where the kept suffix decodes identically
        # to the trailing characters of `decoded` (guarantees zero context/UTF-8 drift).
        if len(self._window_ids) > self._anchor_tokens + 8:
            for k in range(self._anchor_tokens, min(len(self._window_ids), self._anchor_tokens + 5)):
                keep = self._window_ids[-k:]
                keep_text = self._tokenizer.decode(
                    keep, skip_special_tokens=self._skip_special
                )
                if "\ufffd" not in keep_text and decoded.endswith(keep_text):
                    self._window_ids = keep
                    self._emitted_in_window = len(keep_text)
                    break
        return piece

    def add_token(self, token_id: int) -> str:
        """Feed one token ID and return newly ready valid UTF-8 text (may be empty)."""
        self._window_ids.append(int(token_id))
        return self._step()

    def add_tokens(self, token_ids: list[int]) -> str:
        """Feed multiple tokens (e.g., speculative accepted chunk) in O(len(token_ids))."""
        if not token_ids:
            return ""
        self._window_ids.extend(int(t) for t in token_ids)
        return self._step()

    def flush(self) -> str:
        """Flush any trailing buffered characters at end of stream."""
        if not self._window_ids:
            return ""
        decoded = self._tokenizer.decode(
            self._window_ids, skip_special_tokens=self._skip_special
        )
        tail = decoded[self._emitted_in_window :]
        self._emitted_in_window = len(decoded)
        self._stuck_steps = 0
        return tail
