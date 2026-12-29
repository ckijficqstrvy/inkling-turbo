# SPDX-License-Identifier: Apache-2.0
"""Keyword-free, language-agnostic live MoE core-K escalation driven by target-logit uncertainty.

Changing `moe_core_top_k` mid-generation (e.g. `4 -> 5 -> 6`) does NOT alter the prompt
template or KV cache layout — the MoE FFN is stateless per token — so escalating inside
an active request incurs zero KV recomputation, zero memory growth, and zero restarts.

Overhead: one `max` and one `logsumexp` over the target logit vector (~0.03 ms on Apple Silicon).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import mlx.core as mx

from .config import RuntimeConfig


def logits_top1_probs(logits: mx.array) -> mx.array:
    """Compute exact target top-1 probability `p1 = exp(max(z) - logsumexp(z))` in float32.

    Supports shape `[..., V]` (returns shape `[...]`).
    """
    z = logits.astype(mx.float32)
    z_max = mx.max(z, axis=-1)
    lse = mx.logsumexp(z, axis=-1)
    return mx.exp(z_max - lse)


@dataclass
class UncertaintyEscalator:
    """Per-request monotonic MoE `moe_core_top_k` escalator based on real token uncertainty.

    Starts at the router-chosen `base_k` and automatically steps up (`base_k -> base_k+1 -> top_k`)
    when the target model itself exhibits genuine uncertainty (`u = 1 - p1`) over sustained tokens.
    """

    top_k: int
    base_k: int
    current_k: int
    enabled: bool = True
    warmup_tokens: int = 16
    alpha: float = 0.18
    # Thresholds calibrated directly on Apple M5 Inkling-2-Mini (mix18 + Draft v4) logit telemetry:
    # - Short direct answers (<16 tok) never falsely escalate on surface synonym variance.
    # - Fluent prose / standard CoT sits at ewma_u ~ 0.11..0.43.
    # - Genuine sustained hesitation (puzzles / subtle bugs / paradoxes) crosses >= 0.46 (K5) / >= 0.56 (K6).
    step1_ewma_thresh: float = 0.46
    step1_low_conf_p: float = 0.50
    step1_min_low_tokens: int = 6
    step2_ewma_thresh: float = 0.56
    step2_very_low_conf_p: float = 0.35
    step2_min_very_low_tokens: int = 6

    tokens_seen: int = 0
    ewma_uncertainty: float = 0.0
    peak_uncertainty: float = 0.0
    low_conf_tokens: int = 0
    very_low_conf_tokens: int = 0
    escalations: int = 0

    @classmethod
    def from_runtime(
        cls,
        runtime: RuntimeConfig,
        reasoning_effort: str | float | None = None,
    ) -> "UncertaintyEscalator":
        eff_rt = runtime.for_reasoning_effort(reasoning_effort)
        top_k = int(eff_rt.moe_top_k)
        base_k = int(eff_rt.moe_core_top_k) if eff_rt.moe_core_top_k is not None else top_k
        enabled = bool(eff_rt.dynamic_moe_core_k) and (eff_rt.moe_core_top_k is not None) and (base_k < top_k)
        return cls(
            top_k=top_k,
            base_k=base_k,
            current_k=base_k,
            enabled=enabled,
        )

    def effective_runtime(self, base_runtime: RuntimeConfig) -> RuntimeConfig:
        """Return `base_runtime` adapted to `self.current_k`."""
        if not self.enabled or base_runtime.moe_core_top_k is None:
            return base_runtime
        if int(base_runtime.moe_core_top_k) == self.current_k:
            return base_runtime
        return replace(base_runtime, moe_core_top_k=self.current_k)

    def observe_probs(self, probs: list[float], *, draft_tau: Optional[float] = None) -> int:
        """Feed one or more target top-1 probabilities `p1 in [0, 1]` and return active `current_k`."""
        if not probs:
            return self.current_k
        for raw_p in probs:
            p = max(0.0, min(1.0, float(raw_p)))
            u = 1.0 - p
            self.tokens_seen += 1
            if self.tokens_seen == 1:
                self.ewma_uncertainty = u
            else:
                self.ewma_uncertainty = self.alpha * u + (1.0 - self.alpha) * self.ewma_uncertainty
            if self.tokens_seen >= self.warmup_tokens:
                if self.ewma_uncertainty > self.peak_uncertainty:
                    self.peak_uncertainty = self.ewma_uncertainty
            if p < self.step1_low_conf_p:
                self.low_conf_tokens += 1
            if p < self.step2_very_low_conf_p:
                self.very_low_conf_tokens += 1

        if not self.enabled or self.current_k >= self.top_k or self.tokens_seen < self.warmup_tokens:
            return self.current_k

        mid_k = min(self.top_k, self.base_k + 1)
        low_ratio = self.low_conf_tokens / max(1, self.tokens_seen)

        # Stage 1 escalation: base_k -> base_k + 1 (e.g. K=4 -> K=5)
        if self.current_k < mid_k:
            tau_drop = draft_tau is not None and self.tokens_seen >= 8 and float(draft_tau) <= 2.15
            if (
                self.ewma_uncertainty >= self.step1_ewma_thresh
                or (self.low_conf_tokens >= self.step1_min_low_tokens and low_ratio >= 0.42)
                or (tau_drop and self.ewma_uncertainty >= self.step1_ewma_thresh * 0.85)
            ):
                self.current_k = mid_k
                self.escalations += 1

        # Stage 2 escalation: mid_k -> top_k (e.g. K=5 -> K=6 native lossless)
        if self.current_k < self.top_k and self.tokens_seen >= self.warmup_tokens + 4:
            if (
                self.ewma_uncertainty >= self.step2_ewma_thresh
                or (
                    self.very_low_conf_tokens >= self.step2_min_very_low_tokens
                    and self.ewma_uncertainty >= self.step1_ewma_thresh
                )
            ):
                self.current_k = self.top_k
                self.escalations += 1

        return self.current_k

    def to_dict(self) -> dict[str, object]:
        return {
            "base_k": self.base_k,
            "final_k": self.current_k,
            "top_k": self.top_k,
            "escalations": self.escalations,
            "tokens_seen": self.tokens_seen,
            "ewma_uncertainty": round(self.ewma_uncertainty, 4),
            "peak_uncertainty": round(self.peak_uncertainty, 4),
        }
