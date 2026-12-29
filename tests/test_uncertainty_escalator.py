# SPDX-License-Identifier: Apache-2.0
"""Unit tests for keyword-free live UncertaintyEscalator and zero-magic-word blind routing."""

from __future__ import annotations

import mlx.core as mx

from inkling_turbo.config import RuntimeConfig
from inkling_turbo.uncertainty import UncertaintyEscalator, logits_top1_probs


def test_logits_top1_probs_exactness() -> None:
    # Confident logit vector: [10, 0, 0, 0] -> p1 ~ 0.9999
    z_conf = mx.array([[10.0, 0.0, 0.0, 0.0]])
    p_conf = float(logits_top1_probs(z_conf)[0].item())
    assert p_conf > 0.999

    # Uniform logit vector: [0, 0, 0, 0] -> p1 = 0.25
    z_unif = mx.array([[0.0, 0.0, 0.0, 0.0]])
    p_unif = float(logits_top1_probs(z_unif)[0].item())
    assert abs(p_unif - 0.25) < 1e-5


def test_uncertainty_escalator_confident_stays_fast_k4() -> None:
    rt = RuntimeConfig(moe_top_k=6, moe_core_top_k=4, dynamic_moe_core_k=True)
    esc = UncertaintyEscalator.from_runtime(rt, "none")
    assert esc.base_k == 4 and esc.current_k == 4
    # Confident easy answer (p1 ~ 0.85..0.95) must stay at K=4
    for _ in range(20):
        k = esc.observe_probs([0.90])
        assert k == 4
    assert esc.escalations == 0
    assert esc.effective_runtime(rt).moe_core_top_k == 4


def test_uncertainty_escalator_hesitant_steps_4_to_5_to_6_monotonically() -> None:
    rt = RuntimeConfig(moe_top_k=6, moe_core_top_k=4, dynamic_moe_core_k=True)
    esc = UncertaintyEscalator.from_runtime(rt, "none")
    # Short direct answers (< warmup_tokens=16) stay fast at K=4
    assert esc.observe_probs([0.48] * 12) == 4
    # Sustained moderate hesitation past warmup -> escalates K=4 -> K=5
    k1 = esc.observe_probs([0.48] * 6)
    assert k1 == 5
    assert esc.effective_runtime(rt).moe_core_top_k == 5
    # Even if confidence recovers later, never downgrades mid-request (monotonic)
    assert esc.observe_probs([0.95, 0.95]) == 5
    # Severe sustained uncertainty -> escalates K=5 -> K=6 (native lossless)
    k2 = esc.observe_probs([0.28] * 10)
    assert k2 == 6
    assert esc.effective_runtime(rt).moe_core_top_k == 6
    assert esc.escalations == 2


def test_uncertainty_escalator_respects_disabled_flag() -> None:
    rt = RuntimeConfig(moe_top_k=6, moe_core_top_k=4, dynamic_moe_core_k=False)
    esc = UncertaintyEscalator.from_runtime(rt, "none")
    assert not esc.enabled
    for _ in range(15):
        assert esc.observe_probs([0.20]) == 4
