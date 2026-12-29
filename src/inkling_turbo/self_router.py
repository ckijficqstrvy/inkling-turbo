# SPDX-License-Identifier: Apache-2.0
"""1-Token Model Self-Routing (Route B) — zero extra weights, zero extra RAM.

Uses ONE stateless forward pass (`cache=None`, `last_only=True`, fast `K_core=4`) of the
already-loaded target model to read the exact 5-class logit distribution over digits
`0 / 1 / 2 / 3 / 4` (`none / low / medium / high / xhigh`) in ~40–65 ms on Apple Silicon.

Because it leverages the model's own full multilingual & cross-domain semantic understanding:
- Catches novel unseen domains (physics, chemistry, medicine, law, finance, game theory)
- Catches sneaky cognitive-reflection / intuition traps (e.g. bat-and-ball, Monty Hall)
- Rejects buzzword false-positive traps (e.g. "how do you spell calculus?", "what does SQL stand for?")
- Preserves all Route A safety invariants: tool-mode `low` floor, monotonic `sticky_effort`
  for Prefix KV Cache reuse, explicit user overrides, and instant fallback when offline/busy.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Optional

import mlx.core as mx

from .cache import ConvStateCache, Inkling2Cache, SinkKVCache, SinkRingKVCache, VisitCache
from .config import RuntimeConfig
from .detokenizer import render_chat_prompt_fast
from .effort_router import (
    EFFORT_ORDER,
    _DEEP_OVERRIDE_RE,
    _QUICK_OVERRIDE_RE,
    _SHORT_FOLLOWUP_RE,
    _XHIGH_OVERRIDE_RE,
    _effort_rank,
    _extract_latest_user_payload,
    escalate_effort,
)
from .loader import LoadedBundle

SELF_ROUTE_TIERS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh")

_ROUTER_SYSTEM_PROMPT = (
    "You are a strict reasoning-difficulty classifier. "
    "Output ONLY ONE digit (0, 1, 2, 3, or 4) for how much thinking the user's request truly requires:\n"
    "0 = greeting, chit-chat, spelling, abbreviation, single-fact lookup, or short translation/polishing (even if it mentions technical words).\n"
    "1 = straightforward explanation, basic coding utility, or simple how-to with an obvious answer.\n"
    "2 = multi-step reasoning, word/math/logic puzzle, cognitive intuition trap, troubleshooting/debugging, or cross-domain analysis (law, medicine, finance, science, engineering).\n"
    "3 = hard multi-step proof, game theory, combinatorics, physics/chemistry paradox, complex concurrency/system design, or subtle risk/audit reasoning.\n"
    "4 = extreme formal proof, cryptography/number-theory/consensus invariant proof, or ultra-complex multi-part synthesis requiring maximum rigor.\n"
    "Respond with a single digit 0, 1, 2, 3, or 4 and nothing else."
)

_TRIVIAL_GREETING_RE = re.compile(
    r"(?i)^\s*(?:hi|hello|hey|thanks?|thx|ok|okay|bye|good\s*(?:morning|night)|"
    r"你好|您好|早安|午安|晚安|謝謝|感谢|好的|掰掰|哈囉|嗨)\s*[!！。.~～?？]*\s*$"
)


@dataclass(frozen=True)
class SelfRouteResult:
    effort: str
    reason: str
    probs: tuple[float, ...]
    expected_score: float
    latency_ms: float
    source: str  # "self_model" | "cache" | "override" | "sticky" | "heuristic_fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "effort": self.effort,
            "reason": self.reason,
            "probs": {tier: round(p, 4) for tier, p in zip(SELF_ROUTE_TIERS, self.probs)},
            "expected_score": round(self.expected_score, 3),
            "latency_ms": round(self.latency_ms, 2),
            "source": self.source,
        }


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    try:
        out = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        out = tokenizer.encode(text)
    if hasattr(out, "ids"):
        return [int(x) for x in out.ids]
    return [int(x) for x in out]


def _resolve_digit_token_ids(tokenizer: Any) -> list[int]:
    ids: list[int] = []
    for d in ("0", "1", "2", "3", "4"):
        toks = _encode_ids(tokenizer, d)
        if not toks:
            raise ValueError(f"Tokenizer failed to encode digit {d!r}")
        ids.append(int(toks[-1]))
    return ids


def _softmax5(vals: list[float]) -> tuple[float, ...]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps) or 1.0
    return tuple(e / s for e in exps)


def _score_to_tier(probs: tuple[float, ...]) -> tuple[str, float]:
    """Map calibrated 5-class probabilities to `(tier, expected_score)`.

    Uses expected tier value `E = sum(i * p_i)` with balanced boundaries so borderline
    tricky problems aren't under-routed when probability mass splits between adjacent tiers.
    """
    exp_score = sum(i * p for i, p in enumerate(probs))
    if exp_score < 0.60:
        return "none", exp_score
    if exp_score < 1.35:
        return "low", exp_score
    if exp_score < 2.25:
        return "medium", exp_score
    if exp_score < 3.25:
        return "high", exp_score
    return "xhigh", exp_score


class ModelSelfRouter:
    """Stateless 1-token difficulty classifier running on the already-loaded model."""

    def __init__(
        self,
        bundle: LoadedBundle,
        *,
        max_prompt_chars: int = 560,
        cache_size: int = 256,
    ) -> None:
        self.bundle = bundle
        self.max_prompt_chars = max(120, int(max_prompt_chars))
        self.digit_ids = _resolve_digit_token_ids(bundle.tokenizer)
        self._digit_ids_mx = mx.array(self.digit_ids, dtype=mx.int32)
        self._cache_size = max(16, int(cache_size))
        self._cache: OrderedDict[str, tuple[str, tuple[float, ...], float]] = OrderedDict()
        self._lock = threading.Lock()
        self._prefix_ids: Optional[list[int]] = None
        self._prefix_snap: Optional[list[dict[str, Any]]] = None
        self._prefix_init_attempted: bool = False

        # Fast stateless runtime override for the 1-pass classification prefill (K_core=4)
        base_rt = getattr(bundle.model, "runtime", None)
        if isinstance(base_rt, RuntimeConfig):
            self._fast_rt: Optional[RuntimeConfig] = replace(
                base_rt,
                moe_core_top_k=min(int(base_rt.moe_top_k), int(base_rt.moe_core_top_k or 4)),
                dynamic_moe_core_k=False,
            )
        else:
            self._fast_rt = None

    def _build_classifier_ids(self, user_text: str, *, has_image: bool, has_file: bool) -> list[int]:
        clipped = user_text.strip()
        if len(clipped) > self.max_prompt_chars:
            half = self.max_prompt_chars // 2
            clipped = clipped[:half] + "\n...\n" + clipped[-half:]
        meta_tags: list[str] = []
        if has_image:
            meta_tags.append("[contains image attachment]")
        if has_file:
            meta_tags.append("[contains file attachment]")
        prefix = (" ".join(meta_tags) + "\n") if meta_tags else ""
        msgs = [
            {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": f"{prefix}Request:\n{clipped}\n\nDifficulty digit (0-4):"},
        ]
        prompt_str = render_chat_prompt_fast(
            self.bundle.chat_template,
            msgs,
            reasoning_effort="none",
            add_generation_prompt=True,
            tools=None,
        )
        return _encode_ids(self.bundle.tokenizer, prompt_str)

    def _make_compact_fp16_cache(self) -> Inkling2Cache:
        """Build an exact FP16-global + compact W=512 SWA cache for short classification (<45 MiB)."""
        cfg = self.bundle.model.config
        visits: list[VisitCache] = []
        for idx in cfg.layer_indices:
            kv = (
                SinkRingKVCache(min(int(cfg.sliding_window_size), 512))
                if cfg.layer_is_sliding(idx)
                else SinkKVCache()
            )
            visits.append(VisitCache(kv=kv, conv=ConvStateCache(4)))
        return Inkling2Cache(visits)

    def _ensure_prefix_cache(self) -> Optional[tuple[list[int], list[dict[str, Any]]]]:
        """Prefill and snapshot the static classifier system prompt once in exact FP16 (~42 MiB)."""
        if self._prefix_snap is not None and self._prefix_ids is not None:
            return self._prefix_ids, self._prefix_snap
        if self._prefix_init_attempted or not hasattr(self.bundle.model, "make_cache"):
            return None
        self._prefix_init_attempted = True
        try:
            ids_a = self._build_classifier_ids("alpha_probe_1", has_image=False, has_file=False)
            ids_b = self._build_classifier_ids("omega_probe_2", has_image=False, has_file=False)
            cp = 0
            limit = min(len(ids_a), len(ids_b))
            while cp < limit and ids_a[cp] == ids_b[cp]:
                cp += 1
            if cp < 16 or cp >= 480:
                return None
            prefix_ids = ids_a[:cp]
            cache = self._make_compact_fp16_cache()
            in_arr = mx.array([prefix_ids], dtype=mx.int32)
            out = self.bundle.model(
                in_arr,
                cache=cache,
                last_only=True,
                runtime_override=self._fast_rt,
            )
            if isinstance(out, tuple):
                out = out[0]
            mx.eval(out)
            # Compact exact snapshot: slice only valid [:cp] tokens (no unused ring padding!)
            snap: list[dict[str, Any]] = []
            to_eval: list[mx.array] = []
            for visit in cache.visits:
                kv = visit.kv
                if isinstance(kv, SinkRingKVCache):
                    rk = mx.contiguous(kv.keys[..., :cp, :]) if kv.keys is not None else None
                    rv = mx.contiguous(kv.values[..., :cp, :]) if kv.values is not None else None
                    if rk is not None:
                        to_eval.append(rk)
                    if rv is not None:
                        to_eval.append(rv)
                    kv_snap = {"ring": True, "k": rk, "v": rv, "offset": kv.offset, "max_size": kv.max_size}
                else:
                    gk = mx.contiguous(kv.keys[..., :cp, :]) if kv.keys is not None else None
                    gv = mx.contiguous(kv.values[..., :cp, :]) if kv.values is not None else None
                    if gk is not None:
                        to_eval.append(gk)
                    if gv is not None:
                        to_eval.append(gv)
                    kv_snap = {"ring": False, "k": gk, "v": gv, "offset": kv.offset}
                cs = [None if s is None else mx.contiguous(s) for s in visit.conv.states]
                to_eval.extend(s for s in cs if s is not None)
                snap.append({"kv": kv_snap, "conv": cs, "conv_offset": visit.conv.offset})
            if to_eval:
                mx.eval(*to_eval)
            self._prefix_ids = prefix_ids
            self._prefix_snap = snap
            return prefix_ids, snap
        except Exception:
            return None

    def _restore_compact_cache(self, snap: list[dict[str, Any]], total_len: int) -> Inkling2Cache:
        """Fast copy-on-write restore of the compact FP16 classifier prefix cache."""
        visits: list[VisitCache] = []
        for item in snap:
            ks = item["kv"]
            if ks["ring"]:
                w = int(ks["max_size"])
                kv = SinkRingKVCache(w)
                rk, rv = ks["k"], ks["v"]
                if rk is not None and rv is not None:
                    b, h, l_pf, dk = rk.shape
                    dv = rv.shape[3]
                    pad = w + 1 - l_pf
                    kv.keys = mx.concatenate([rk, mx.zeros((b, h, pad, dk), rk.dtype)], axis=2)
                    kv.values = mx.concatenate([rv, mx.zeros((b, h, pad, dv), rv.dtype)], axis=2)
                    kv.offset = int(ks["offset"])
                    kv._idx = l_pf % w
            else:
                kv = SinkKVCache()
                gk, gv = ks["k"], ks["v"]
                if gk is not None and gv is not None:
                    b, h, l_pf, dk = gk.shape
                    dv = gv.shape[3]
                    pad = max(16, total_len - l_pf + 4)
                    kv.keys = mx.concatenate([gk, mx.zeros((b, h, pad, dk), gk.dtype)], axis=2)
                    kv.values = mx.concatenate([gv, mx.zeros((b, h, pad, dv), gv.dtype)], axis=2)
                    kv.offset = int(ks["offset"])
            conv = ConvStateCache(4)
            conv.states = [None if s is None else mx.array(s) for s in item["conv"]]
            conv.offset = int(item["conv_offset"])
            visits.append(VisitCache(kv=kv, conv=conv))
        return Inkling2Cache(visits)

    def _forward_classifier_logits(self, ids: list[int]) -> mx.array:
        """Run 1-pass classification using compact exact FP16 system-prompt KV prefix."""
        cached_pf = self._ensure_prefix_cache()
        if (
            cached_pf is not None
            and len(ids) > len(cached_pf[0])
            and len(ids) <= 500
            and ids[: len(cached_pf[0])] == cached_pf[0]
        ):
            prefix_ids, snap = cached_pf
            suffix_ids = ids[len(prefix_ids) :]
            cache = self._restore_compact_cache(snap, total_len=len(ids))
            in_arr = mx.array([suffix_ids], dtype=mx.int32)
            logits = self.bundle.model(
                in_arr,
                cache=cache,
                last_only=True,
                runtime_override=self._fast_rt,
            )
        else:
            in_arr = mx.array([ids], dtype=mx.int32)
            logits = self.bundle.model(
                in_arr,
                cache=None,
                last_only=True,
                runtime_override=self._fast_rt,
            )
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits

    def _finalize(
        self,
        chosen: str,
        reason: str,
        probs: tuple[float, ...],
        exp_score: float,
        *,
        t0: float,
        source: str,
        text: str,
        tool_mode: bool,
        sticky_effort: Optional[str],
        failure_count: int,
    ) -> SelfRouteResult:
        floor = "low" if tool_mode else "none"
        reasons = [reason] if reason else []

        if _effort_rank(chosen) < _effort_rank(floor):
            chosen = floor
            reasons.append("工具模式保底 low")

        if failure_count >= 4:
            if _effort_rank(chosen) < _effort_rank("high"):
                chosen = "high"
                reasons.append(f"連續失敗 {failure_count} 次升級 high")
        elif failure_count >= 2:
            chosen = escalate_effort(chosen, steps=1)
            reasons.append(f"連續失敗 {failure_count} 次升級")

        if sticky_effort:
            sticky_norm = str(sticky_effort).strip().lower()
            sticky_rank = _effort_rank(sticky_norm)
            chosen_rank = _effort_rank(chosen)
            if sticky_rank > chosen_rank:
                chosen = sticky_norm
                reasons = [f"沿用會話 sticky={chosen}（保留 KV 快取）"]
            elif (
                chosen_rank > sticky_rank
                and sticky_rank >= _effort_rank("low")
                and failure_count < 2
                and not _DEEP_OVERRIDE_RE.search(text)
                and not _XHIGH_OVERRIDE_RE.search(text)
                and _SHORT_FOLLOWUP_RE.match(text)
            ):
                chosen = sticky_norm
                reasons = [f"短追問維持 sticky={chosen}（免重算 Prefill）"]

        return SelfRouteResult(
            effort=chosen,
            reason="、".join(reasons[:3]),
            probs=probs,
            expected_score=exp_score,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source=source,
        )

    def classify(
        self,
        messages: list[dict[str, Any]] | None,
        *,
        has_tools: bool = False,
        mode: str = "plain",
        sticky_effort: Optional[str] = None,
        failure_count: int = 0,
    ) -> SelfRouteResult:
        """Run 1-token model self-routing (MUST be called on the GPU scheduler thread)."""
        t0 = time.perf_counter()
        text, has_image, has_file = _extract_latest_user_payload(messages)
        tool_mode = bool(has_tools or str(mode).strip().lower() == "agent")

        # 1. Instant 0 ms fast-paths: explicit user overrides or trivial greetings
        if _XHIGH_OVERRIDE_RE.search(text):
            return self._finalize(
                "xhigh",
                "極致精度／無損推理（自動滿編 K=6）",
                (0.0, 0.0, 0.0, 0.0, 1.0),
                4.0,
                t0=t0,
                source="override",
                text=text,
                tool_mode=tool_mode,
                sticky_effort=sticky_effort,
                failure_count=failure_count,
            )
        if _DEEP_OVERRIDE_RE.search(text):
            return self._finalize(
                "high",
                "明確要求深度思考",
                (0.0, 0.0, 0.0, 1.0, 0.0),
                3.0,
                t0=t0,
                source="override",
                text=text,
                tool_mode=tool_mode,
                sticky_effort=sticky_effort,
                failure_count=failure_count,
            )
        if _QUICK_OVERRIDE_RE.search(text):
            return self._finalize(
                "none",
                "明確要求精簡快答",
                (1.0, 0.0, 0.0, 0.0, 0.0),
                0.0,
                t0=t0,
                source="override",
                text=text,
                tool_mode=tool_mode,
                sticky_effort=sticky_effort,
                failure_count=failure_count,
            )
        if not text or (not has_image and not has_file and _TRIVIAL_GREETING_RE.match(text)):
            return self._finalize(
                "none",
                "一般短寒暄直答",
                (1.0, 0.0, 0.0, 0.0, 0.0),
                0.0,
                t0=t0,
                source="override",
                text=text,
                tool_mode=tool_mode,
                sticky_effort=sticky_effort,
                failure_count=failure_count,
            )
        if sticky_effort and str(sticky_effort).strip().lower() in ("xhigh", "max"):
            return self._finalize(
                str(sticky_effort).strip().lower(),
                f"沿用會話 sticky={sticky_effort}（保留 KV 快取）",
                (0.0, 0.0, 0.0, 0.0, 1.0),
                4.0,
                t0=t0,
                source="sticky",
                text=text,
                tool_mode=tool_mode,
                sticky_effort=sticky_effort,
                failure_count=failure_count,
            )

        # 2. Digest LRU cache hit (0.01 ms)
        key = hashlib.sha256(
            f"i={int(has_image)}:f={int(has_file)}:{text}".encode("utf-8", errors="replace")
        ).hexdigest()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                c_tier, c_probs, c_exp = cached
                return self._finalize(
                    c_tier,
                    f"模型自評快取 E={c_exp:.2f}",
                    c_probs,
                    c_exp,
                    t0=t0,
                    source="cache",
                    text=text,
                    tool_mode=tool_mode,
                    sticky_effort=sticky_effort,
                    failure_count=failure_count,
                )

        # 3. Single 1-token forward pass using cached system-prompt KV prefix (< 2 MiB)
        ids = self._build_classifier_ids(text, has_image=has_image, has_file=has_file)
        logits = self._forward_classifier_logits(ids)
        digit_logits = logits[0, -1, self._digit_ids_mx].astype(mx.float32)
        mx.eval(digit_logits)
        raw_vals = [float(x) for x in digit_logits.tolist()]
        probs = _softmax5(raw_vals)
        tier, exp_score = _score_to_tier(probs)

        with self._lock:
            self._cache[key] = (tier, probs, exp_score)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

        return self._finalize(
            tier,
            f"模型 1-Token 自評 E={exp_score:.2f}",
            probs,
            exp_score,
            t0=t0,
            source="self_model",
            text=text,
            tool_mode=tool_mode,
            sticky_effort=sticky_effort,
            failure_count=failure_count,
        )
