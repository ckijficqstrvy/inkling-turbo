# SPDX-License-Identifier: Apache-2.0
"""Inkling-2-Mini channel parser, tool dialect, thinking normalization, and SSRF sanitization."""

from __future__ import annotations

import copy
import json
import re
import uuid
from typing import Any, Optional


THINKING_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

SUPPORTED_REASONING_LEVELS: tuple[dict[str, str], ...] = (
    {"effort": "none", "description": "No thinking (fastest direct answer)"},
    {"effort": "minimal", "description": "Minimal thinking (0.1)"},
    {"effort": "low", "description": "Light thinking (0.2)"},
    {"effort": "medium", "description": "Balanced thinking (0.7)"},
    {"effort": "high", "description": "Deep thinking (0.9)"},
    {"effort": "xhigh", "description": "Extra deep thinking (0.99)"},
    {"effort": "max", "description": "Maximum thinking (0.99)"},
)

_THINKING_ALIASES: dict[str, str] = {
    "none": "none",
    "off": "none",
    "no_think": "none",
    "disabled": "none",
    "disable": "none",
    "false": "none",
    "0": "none",
    "0.0": "none",
    "minimal": "minimal",
    "min": "minimal",
    "low": "low",
    "medium": "medium",
    "med": "medium",
    "mid": "medium",
    "normal": "medium",
    "high": "high",
    "on": "high",
    "enabled": "high",
    "enable": "high",
    "true": "high",
    "auto": "auto",
    "default": "high",
    "adaptive": "auto",
    "xhigh": "xhigh",
    "very_high": "xhigh",
    "max": "max",
    "maximum": "max",
}

MSG_MODEL = "<|message_model|>"
CONTENT_THINK = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_XML = "<|content_xml|>"
END_MSG = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
ENDOFTEXT = "<|endoftext|>"

_OPEN_TAGS = (
    MSG_MODEL,
    CONTENT_THINK,
    CONTENT_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_TOOL_JSON,
    CONTENT_TOOL_TEXT,
    CONTENT_XML,
    END_MSG,
    END_SAMPLING,
    ENDOFTEXT,
)
_BODY_CLOSE_TAGS = (END_MSG, END_SAMPLING, ENDOFTEXT, MSG_MODEL)
_THINK_CLOSE_TAGS = (END_MSG, CONTENT_TEXT, CONTENT_TOOL_ERROR, END_SAMPLING, ENDOFTEXT, MSG_MODEL)
_MAX_TAG_LEN = max(len(t) for t in _OPEN_TAGS)
_INLINE_DATA_IMAGE_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.I)


def normalize_thinking_level(
    value: Any, default: str | float | None = None
) -> str | float | None:
    """Normalize client thinking_level / reasoning_effort values to Inkling-2-Mini scale."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return "high" if value else "none"
    if isinstance(value, (int, float)):
        v = float(value)
        if v <= 0.0:
            return "none"
        if v <= 1.0:
            return 0.99 if v > 0.99 else v
        return default
    key = str(value).strip().lower()
    if key in _THINKING_ALIASES:
        return _THINKING_ALIASES[key]
    try:
        v = float(key)
        if v <= 0.0:
            return "none"
        if v <= 1.0:
            return 0.99 if v > 0.99 else v
    except ValueError:
        pass
    return default


def normalize_config_effort(value: Any) -> str:
    norm = normalize_thinking_level(value, "none")
    if norm == "auto":
        return "auto"
    if isinstance(norm, float):
        if norm <= 0.0:
            return "none"
        if norm <= 0.15:
            return "minimal"
        if norm <= 0.45:
            return "low"
        if norm <= 0.8:
            return "medium"
        if norm <= 0.95:
            return "high"
        return "xhigh"
    return str(norm or "none")


def _budget_to_effort(tokens: Any) -> Optional[str]:
    if isinstance(tokens, bool) or tokens is None:
        return None
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return "none"
    if n < 2048:
        return "low"
    if n < 8192:
        return "medium"
    return "high"


def extract_request_thinking(
    req_obj: dict[str, Any], header_effort: Optional[str] = None
) -> tuple[str | float | None, Optional[int]]:
    """Extract (explicit_effort, explicit_budget_tokens) across OpenAI/Anthropic/Ollama-compatible clients (including Magpie)."""
    if not isinstance(req_obj, dict):
        eff = normalize_thinking_level(header_effort, None) if header_effort else None
        return eff, None

    extra = req_obj.get("extra_body") if isinstance(req_obj.get("extra_body"), dict) else {}
    sources = (req_obj, extra) if extra else (req_obj,)

    budget: Optional[int] = None
    for src in sources:
        for bkey in ("reasoning_budget_tokens", "thinking_budget_tokens", "thinking_token_budget", "thinking_budget"):
            bv = src.get(bkey)
            if isinstance(bv, int) and not isinstance(bv, bool) and bv >= 0:
                budget = bv
                break
        if budget is not None:
            break

    for src in sources:
        th = src.get("thinking")
        if isinstance(th, dict) and str(th.get("type") or "").strip().lower() != "disabled":
            bt = th.get("budget_tokens")
            if isinstance(bt, int) and not isinstance(bt, bool) and bt > 0 and budget is None:
                budget = bt
        rs = src.get("reasoning")
        if isinstance(rs, dict) and rs.get("enabled") is not False:
            mt = rs.get("max_tokens")
            if isinstance(mt, int) and not isinstance(mt, bool) and mt > 0 and budget is None:
                budget = mt

    for src in sources:
        th = src.get("thinking")
        if isinstance(th, dict) and str(th.get("type") or "").strip().lower() == "disabled":
            return "none", budget
        ctk = src.get("chat_template_kwargs")
        if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
            return "none", budget

        for key in ("reasoning_effort", "thinking_level", "thinking_mode"):
            if key in src and src[key] not in (None, ""):
                eff = normalize_thinking_level(src[key], None)
                if eff is not None:
                    return eff, budget

        oc = src.get("output_config")
        if isinstance(oc, dict) and oc.get("effort") not in (None, ""):
            eff = normalize_thinking_level(oc["effort"], None)
            if eff is not None:
                return eff, budget

        rs = src.get("reasoning")
        if isinstance(rs, dict):
            if rs.get("effort") not in (None, ""):
                eff = normalize_thinking_level(rs["effort"], None)
                if eff is not None:
                    return eff, budget
            if rs.get("enabled") is False:
                return "none", budget
            if isinstance(rs.get("max_tokens"), int) and not isinstance(rs.get("max_tokens"), bool):
                eff = _budget_to_effort(rs["max_tokens"])
                if eff is not None:
                    return eff, budget
            if rs.get("enabled") is True:
                return "high", budget
        elif rs not in (None, ""):
            eff = normalize_thinking_level(rs, None)
            if eff is not None:
                return eff, budget

        if isinstance(th, dict):
            if th.get("enabled") is False:
                return "none", budget
            for tk in ("effort", "level"):
                if th.get(tk) not in (None, ""):
                    eff = normalize_thinking_level(th[tk], None)
                    if eff is not None:
                        return eff, budget
            if isinstance(th.get("budget_tokens"), int) and not isinstance(th.get("budget_tokens"), bool):
                eff = _budget_to_effort(th["budget_tokens"])
                if eff is not None:
                    return eff, budget
            if str(th.get("type") or "").strip().lower() == "adaptive":
                return "auto", budget
            if str(th.get("type") or "").strip().lower() == "enabled" or th.get("enabled") is True:
                return "high", budget
        elif th not in (None, ""):
            eff = normalize_thinking_level(th, None)
            if eff is not None:
                return eff, budget

        if "think" in src and src["think"] not in (None, ""):
            eff = normalize_thinking_level(src["think"], None)
            if eff is not None:
                return eff, budget

        if isinstance(ctk, dict):
            for ck in ("reasoning_effort", "thinking_level", "thinking_mode"):
                if ctk.get(ck) not in (None, ""):
                    eff = normalize_thinking_level(ctk[ck], None)
                    if eff is not None:
                        return eff, budget
            if ctk.get("enable_thinking") is True:
                return "high", budget

        if "enable_thinking" in src and src["enable_thinking"] not in (None, ""):
            eff = normalize_thinking_level(src["enable_thinking"], None)
            if eff is not None:
                return eff, budget

        opts = src.get("options")
        if isinstance(opts, dict):
            for ok in ("reasoning_effort", "thinking_level", "thinking_mode", "think", "enable_thinking"):
                if ok in opts and opts[ok] not in (None, ""):
                    eff = normalize_thinking_level(opts[ok], None)
                    if eff is not None:
                        return eff, budget

    if budget is not None and budget > 0:
        return _budget_to_effort(budget), budget

    if header_effort:
        eff = normalize_thinking_level(header_effort, None)
        if eff is not None:
            return eff, budget

    return None, budget


def _assert_safe_inline_image_url(url: Any, *, allow_local_paths: bool = False) -> None:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Only inline base64 data:image/... URIs are allowed")
    cleaned = url.strip()
    if _INLINE_DATA_IMAGE_RE.match(cleaned):
        return
    if allow_local_paths and not cleaned.startswith(("http://", "https://")):
        return
    raise ValueError("Only inline base64 data:image/... URIs are allowed")


def _extract_part_image_uri(part: dict[str, Any]) -> Optional[str]:
    img_url = part.get("image_url")
    if isinstance(img_url, dict) and isinstance(img_url.get("url"), str):
        return img_url["url"]
    if isinstance(img_url, str):
        return img_url
    if isinstance(part.get("url"), str):
        return part["url"]
    if isinstance(part.get("image"), str):
        return part["image"]
    if isinstance(part.get("source"), dict):
        src = part["source"]
        if src.get("type") == "base64":
            mt = src.get("media_type") or "image/png"
            data = src.get("data") or ""
            return f"data:{mt};base64,{data}"
        if isinstance(src.get("url"), str):
            return src["url"]
    return None


def extract_message_images(messages: list[dict[str, Any]]) -> list[str]:
    """Extract all image URIs/paths in the exact order `chat_template.jinja` renders placeholders."""
    uris: list[str] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role not in ("user", "tool"):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = str(part.get("type") or "text")
            if ptype in ("image", "input_image", "image_url"):
                uri = _extract_part_image_uri(part)
                if uri is not None:
                    uris.append(uri)
    return uris


def sanitize_messages_for_template(
    messages: list[dict[str, Any]],
    *,
    allow_local_image_paths: bool = False,
) -> list[dict[str, Any]]:
    """Canonicalize messages for chat_template.jinja and block non-inline SSRF image URLs."""
    cleaned: list[dict[str, Any]] = []
    for raw_msg in messages:
        msg = copy.deepcopy(raw_msg)
        role = str(msg.get("role") or "user")
        if role == "developer":
            msg["role"] = "system"

        ollama_image_parts: list[dict[str, Any]] = []
        raw_imgs = msg.pop("images", None)
        if isinstance(raw_imgs, list) and raw_imgs:
            for item in raw_imgs:
                uri = (
                    f"data:image/png;base64,{item}"
                    if isinstance(item, str)
                    and not item.startswith(("http://", "https://", "file:", "data:", "/", "\\"))
                    else item
                )
                _assert_safe_inline_image_url(uri, allow_local_paths=allow_local_image_paths)
                ollama_image_parts.append({"type": "image_url", "image_url": {"url": uri}})

        content = msg.get("content")
        if isinstance(content, list):
            new_parts: list[Any] = list(ollama_image_parts)
            for part in content:
                if isinstance(part, str):
                    new_parts.append({"type": "text", "text": part})
                    continue
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "text")
                if ptype in ("image", "input_image", "image_url"):
                    uri = _extract_part_image_uri(part)
                    _assert_safe_inline_image_url(uri, allow_local_paths=allow_local_image_paths)
                new_parts.append(part)
            msg["content"] = new_parts
        elif ollama_image_parts:
            text_val = "" if content is None else str(content)
            parts: list[Any] = list(ollama_image_parts)
            if text_val:
                parts.append({"type": "text", "text": text_val})
            msg["content"] = parts
        elif content is None and role != "assistant":
            msg["content"] = ""

        if msg["role"] == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if isinstance(fn, dict):
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            parsed = json.loads(args) if args.strip() else {}
                        except ValueError:
                            parsed = {"raw": args}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    elif args is None:
                        fn["arguments"] = {}

        cleaned.append(msg)
    return cleaned


def _parse_tool_payload(header_name: str, body: str, kind: str) -> dict[str, Any]:
    raw = body.strip()
    fallback_name = header_name.strip()
    if kind == "tool_json":
        obj = None
        try:
            obj = json.loads(raw)
        except ValueError:
            m = re.search(r"\{.*\}", raw, re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except ValueError:
                    obj = None
        if isinstance(obj, dict):
            name = str(obj.get("name") or fallback_name).strip()
            args = obj.get("args") if "args" in obj else obj.get("arguments")
            if args is None:
                args = {k: v for k, v in obj.items() if k != "name"} if "name" in obj else {}
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    args = parsed if isinstance(parsed, dict) else {"value": parsed}
                except ValueError:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {"value": args}
            return {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name or fallback_name or "tool",
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }

    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                name = str(obj.get("name") or fallback_name).strip()
                args = obj.get("args") if "args" in obj else obj.get("arguments", {})
                if isinstance(args, dict):
                    return {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": name or fallback_name or "tool",
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
        except ValueError:
            pass

    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {
            "name": fallback_name or "tool",
            "arguments": json.dumps({"input": raw} if raw else {}, ensure_ascii=False),
        },
    }


class InklingChannelParser:
    """Streaming parser splitting Inkling-2-Mini raw special-token output into typed events."""

    def __init__(self, initial_state: str = "text") -> None:
        self.state = initial_state  # idle | header | think | text | tool_json | tool_text | done
        self.buf = ""
        self.header_acc = ""
        self.tool_acc = ""

    def _active_tags(self) -> tuple[str, ...]:
        if self.state in ("idle", "header"):
            return _OPEN_TAGS
        if self.state == "think":
            return _THINK_CLOSE_TAGS
        return _BODY_CLOSE_TAGS

    def _find_next_tag(self, tags: tuple[str, ...], final: bool) -> tuple[int, Optional[str], int]:
        best_idx = -1
        best_tag: Optional[str] = None
        for tag in tags:
            pos = self.buf.find(tag)
            if pos >= 0 and (best_idx < 0 or pos < best_idx):
                best_idx = pos
                best_tag = tag
        if best_tag is not None:
            return best_idx, best_tag, -1
        if final:
            return -1, None, -1

        scan_start = max(0, len(self.buf) - _MAX_TAG_LEN + 1)
        pos = self.buf.find("<", scan_start)
        while pos >= 0:
            tail = self.buf[pos:]
            if any(t.startswith(tail) for t in tags):
                return -1, None, pos
            pos = self.buf.find("<", pos + 1)
        return -1, None, -1

    def feed(self, text: str, final: bool = False) -> list[tuple[str, Any]]:
        """Consume a decoded chunk (with special tokens preserved) and emit typed events."""
        if text:
            self.buf += text
        events: list[tuple[str, Any]] = []

        while self.state != "done":
            tags = self._active_tags()
            idx, tag, hold = self._find_next_tag(tags, final=final)
            if tag is None:
                cut = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:cut], self.buf[cut:]
                if chunk:
                    self._handle_plain(chunk, events)
                break

            before = self.buf[:idx]
            self.buf = self.buf[idx + len(tag) :]
            if before:
                self._handle_plain(before, events)
            self._handle_tag(tag, events)

        if final:
            if self.state in ("tool_json", "tool_text") and self.tool_acc.strip():
                events.append(("tool_call", _parse_tool_payload(self.header_acc, self.tool_acc, self.state)))
            self.tool_acc = ""
            self.header_acc = ""
            self.buf = ""
        return events

    def finish(self) -> list[tuple[str, Any]]:
        return self.feed("", final=True)

    def _handle_plain(self, chunk: str, events: list[tuple[str, Any]]) -> None:
        if self.state == "idle":
            if chunk.strip():
                self.state = "header"
                self.header_acc += chunk
        elif self.state == "header":
            self.header_acc += chunk
        elif self.state == "think":
            events.append(("reasoning", chunk))
        elif self.state == "text":
            events.append(("content", chunk))
        elif self.state in ("tool_json", "tool_text"):
            self.tool_acc += chunk

    def _handle_tag(self, tag: str, events: list[tuple[str, Any]]) -> None:
        if tag in (END_SAMPLING, ENDOFTEXT):
            if self.state in ("tool_json", "tool_text"):
                events.append(("tool_call", _parse_tool_payload(self.header_acc, self.tool_acc, self.state)))
                self.tool_acc = ""
            self.header_acc = ""
            self.state = "done"
            return

        if tag == END_MSG:
            if self.state in ("tool_json", "tool_text"):
                events.append(("tool_call", _parse_tool_payload(self.header_acc, self.tool_acc, self.state)))
                self.tool_acc = ""
            self.header_acc = ""
            self.state = "idle"
            return

        if tag == MSG_MODEL:
            if self.state in ("tool_json", "tool_text"):
                events.append(("tool_call", _parse_tool_payload(self.header_acc, self.tool_acc, self.state)))
                self.tool_acc = ""
            self.header_acc = ""
            self.state = "header"
            return

        if tag == CONTENT_THINK:
            self.header_acc = ""
            self.state = "think"
            return

        if tag in (CONTENT_TEXT, CONTENT_TOOL_ERROR):
            self.header_acc = ""
            self.state = "text"
            return

        if tag == CONTENT_TOOL_JSON:
            self.tool_acc = ""
            self.state = "tool_json"
            return

        if tag in (CONTENT_TOOL_TEXT, CONTENT_XML):
            self.tool_acc = ""
            self.state = "tool_text"
