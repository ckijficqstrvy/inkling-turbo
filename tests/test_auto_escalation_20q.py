# SPDX-License-Identifier: Apache-2.0
"""20-question multi-difficulty suite verifying automatic effort routing and k4->k5->k6 MoE escalation."""

from __future__ import annotations

import pytest

from inkling_turbo.config import RuntimeConfig
from inkling_turbo.effort_router import route_reasoning_effort

# 20 diverse questions across 5 difficulty bands:
#   Q01-Q04: Trivial / direct chat / translation / extraction -> none (K_core=4)
#   Q05-Q08: Simple single-step coding / light math / analysis -> low (K_core=4)
#   Q09-Q12: Multi-step coding / debugging / trade-off + constraints -> medium (K_core=4)
#   Q13-Q16: Hard proofs / deep debugging / multi-constraint architecture -> high (K_core=5)
#   Q17-Q20: Extreme multi-dimensional / lossless precision tasks -> xhigh (K_core=6, native lossless)
TWENTY_DIFFICULTY_QUESTIONS: list[tuple[str, str, set[str], int]] = [
    # --- Tier 1: Direct / Fast (none -> k4) ---
    ("Q01", "早安！請問今天適合寫什麼程式？", {"none"}, 4),
    ("Q02", "請把這句翻成英文：這台 Mac 的推理速度非常快。", {"none"}, 4),
    ("Q03", "請幫我潤飾這段開會通知：明天下午三點開會，請大家準時到。", {"none"}, 4),
    ("Q04", "快速回答：Python 的 list 跟 tuple 最大差別是什麼？", {"none"}, 4),
    # --- Tier 2: Everyday Light Reasoning (low -> k4) ---
    ("Q05", "寫一個 Python 函式反轉字串並移除前後空白。", {"low"}, 4),
    ("Q06", "5 名男生和 3 名女生排成一列，女生互不相鄰，共有幾種排法？", {"low"}, 4),
    ("Q07", "比較 REST API 與 GraphQL 的主要差異與適用情境。", {"low"}, 4),
    ("Q08", "甲、乙、丙、丁四人賽跑，乙比丙快、甲不是第一，列出可能名次。", {"low"}, 4),
    # --- Tier 3: Solid Multi-Step Engineering (medium -> k4) ---
    (
        "Q09",
        "實作一個執行緒安全的 LRU Cache，要求 get 與 put 皆為 O(1) 時間複雜度。\n```python\nclass LRUCache:\n    pass\n```",
        {"medium"},
        4,
    ),
    (
        "Q10",
        "請幫我除錯以下程式碼為何會出現 KeyError，並補上單元測試：\n```python\ndef merge_counts(a, b):\n    for k, v in b.items():\n        a[k] += v\n    return a\n```",
        {"medium"},
        4,
    ),
    (
        "Q11",
        "寫一個 SQL 查詢找出過去 30 天每位客戶消費最高的前三筆訂單，並分析索引設計與時間複雜度。",
        {"medium"},
        4,
    ),
    (
        "Q12",
        "設計一個高併發秒殺系統的限流架構方案，比較 Token Bucket 與 Sliding Window 的權衡，且輸出必須包含風險評估。",
        {"medium"},
        4,
    ),
    # --- Tier 4: Deep Reasoning / Proofs (high -> auto-escalate to k5) ---
    (
        "Q13",
        "請嚴格證明：12 顆球中恰有 1 顆重量不同，用沒有砝碼的天平最少需要稱幾次才能保證找出它並判斷輕重？",
        {"high"},
        5,
    ),
    (
        "Q14",
        "請深入思考並完整推導：為什麼在分散式共識系統中，FLP 不可能性定理在非同步網路下成立？",
        {"high"},
        5,
    ),
    (
        "Q15",
        "請分析以下多執行緒死鎖的根因，提出系統設計重構方案與優缺點權衡，並實作無鎖版本的演算法：\n```python\ndef transfer(a, b, amt):\n    with a.lock:\n        with b.lock:\n            a.bal -= amt; b.bal += amt\n```",
        {"high"},
        5,
    ),
    (
        "Q16",
        "請一步一步分析這個微服務系統的根因：1) 為什麼 P99 延遲突增？ 2) 如何設計回壓與熔斷策略？ 3) 必須包含量化壓測指標。",
        {"high"},
        5,
    ),
    # --- Tier 5: Extreme / Lossless Precision (xhigh -> auto-escalate to native K=6) ---
    (
        "Q17",
        "請用最高精度進行分析：證明在有限體 F_p 上橢圓曲線群運算的結合律，並給出所有邊界情況。",
        {"xhigh"},
        6,
    ),
    (
        "Q18",
        "Formal proof: prove that every planar graph is 5-colorable and explain where Kempe's original 4-color proof fails.",
        {"xhigh"},
        6,
    ),
    (
        "Q19",
        "請以無損推理審查以下共識演算法實作的競態漏洞，給出修復後的完整實作與不變量證明。",
        {"xhigh"},
        6,
    ),
    (
        "Q20",
        "設計分散式多節點 KV Cache 排程器架構並進行深入分析與風險評估，同時：\n"
        "1) 證明動態批次排程在排隊論下的最佳化期望值下界（含同餘與極值推導）\n"
        "2) 實作 Python 拓撲排序與動態規劃最佳化演算法，嚴格要求時間複雜度 O(n log n) 且不可包含全域鎖\n"
        "3) 必須輸出有效 JSON Schema 驗證規格與完整單元測試\n"
        "```python\ndef schedule(tasks: list[dict]) -> list[int]:\n    pass\n```",
        {"xhigh"},
        6,
    ),
]


@pytest.mark.parametrize("qid,prompt,expected_efforts,expected_core_k", TWENTY_DIFFICULTY_QUESTIONS)
def test_20q_auto_effort_and_dynamic_moe_k(
    qid: str,
    prompt: str,
    expected_efforts: set[str],
    expected_core_k: int,
) -> None:
    base_rt = RuntimeConfig(moe_top_k=6, moe_core_top_k=4, dynamic_moe_core_k=True)
    eff, reason = route_reasoning_effort([{"role": "user", "content": prompt}], mode="plain")
    eff_rt = base_rt.for_reasoning_effort(eff)
    assert eff in expected_efforts, f"{qid}: expected {expected_efforts}, got {eff!r} (reason={reason})"
    assert eff_rt.moe_core_top_k == expected_core_k, (
        f"{qid}: effort={eff!r} should adapt moe_core_top_k to {expected_core_k}, got {eff_rt.moe_core_top_k}"
    )


def test_dynamic_moe_k_float_and_disabled_flags() -> None:
    rt = RuntimeConfig(moe_top_k=6, moe_core_top_k=4, dynamic_moe_core_k=True)
    assert rt.for_reasoning_effort("none").moe_core_top_k == 4
    assert rt.for_reasoning_effort("low").moe_core_top_k == 4
    assert rt.for_reasoning_effort("medium").moe_core_top_k == 4
    assert rt.for_reasoning_effort("high").moe_core_top_k == 5
    assert rt.for_reasoning_effort("xhigh").moe_core_top_k == 6
    assert rt.for_reasoning_effort("max").moe_core_top_k == 6
    assert rt.for_reasoning_effort(0.50).moe_core_top_k == 4
    assert rt.for_reasoning_effort(0.80).moe_core_top_k == 5
    assert rt.for_reasoning_effort(0.99).moe_core_top_k == 6

    disabled = RuntimeConfig(moe_top_k=6, moe_core_top_k=4, dynamic_moe_core_k=False)
    assert disabled.for_reasoning_effort("high").moe_core_top_k == 4
    assert disabled.for_reasoning_effort("xhigh").moe_core_top_k == 4
