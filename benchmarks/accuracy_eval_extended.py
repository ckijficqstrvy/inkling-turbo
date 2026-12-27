"""30-item multi-tier discriminating accuracy & A/B parity benchmark for Inkling-Turbo.

Covers 6 capability domains x 3 difficulty tiers (8 Easy, 12 Medium, 10 Hard):
- Math Reasoning (6 items: 2E / 2M / 2H)
- Coding & Algorithms with automated pytest/exec (6 items: 2E / 2M / 2H)
- Logic & Cognitive Traps (6 items: 2E / 2M / 2H)
- Structured JSON Extraction & Disambiguation (4 items: 1E / 2M / 1H)
- Long-Context Retrieval & Multi-Hop (4 items: 1E / 1M / 2H)
- Traditional Chinese Strict Instruction Following (4 items: 1E / 2M / 1H)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.accuracy_eval import (
    SIMPLIFIED_ONLY_CHARS,
    _extract_json,
    _extract_python,
    _run_python_tests,
)
from inkling_turbo.config import RuntimeConfig
from inkling_turbo.dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle
from inkling_turbo.speculative import speculative_generate


def _build_filler_text(tokenizer, target_tokens: int) -> str:
    filler = (
        "系統維運日誌：本週例行巡檢顯示各區域節點負載平穩，網路延遲維持於基準線內，"
        "記憶體快取命中率與磁碟佇列深度均無異常告警，排程備份作業已按計畫完成。\n"
    )
    f_tok = max(1, len(tokenizer.encode(filler).ids))
    n_rep = max(1, target_tokens // f_tok)
    return filler * n_rep


def _build_long_prompt_single(tokenizer, target_tokens: int, needle: str, question: str) -> str:
    body_a = _build_filler_text(tokenizer, target_tokens // 2)
    body_b = _build_filler_text(tokenizer, target_tokens - target_tokens // 2)
    return f"{question}\n\n{body_a}\n{needle}\n{body_b}\n\n{question}"


def _build_long_prompt_two(
    tokenizer, target_tokens: int, needle_a: str, needle_b: str, question: str
) -> str:
    seg = target_tokens // 3
    b1 = _build_filler_text(tokenizer, seg)
    b2 = _build_filler_text(tokenizer, seg)
    b3 = _build_filler_text(tokenizer, target_tokens - 2 * seg)
    return f"{question}\n\n{b1}\n{needle_a}\n{b2}\n{needle_b}\n{b3}\n\n{question}"


def _has_number(text: str, target: str) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(target)}(?!\d)", text))


def _check_no_simp(text: str) -> list[str]:
    return sorted(set(text) & SIMPLIFIED_ONLY_CHARS)


def build_suite(tokenizer) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    def add(
        item_id: str,
        domain: str,
        difficulty: str,
        prompt: str,
        checker: Callable[[str], tuple[bool, str]],
        max_tokens: int = 512,
    ) -> None:
        items.append(
            {
                "id": item_id,
                "domain": domain,
                "difficulty": difficulty,
                "prompt": prompt,
                "checker": checker,
                "max_tokens": max_tokens,
            }
        )

    # ===================== 1. MATH (6: 2E / 2M / 2H) =====================
    add(
        "M01_word_system",
        "math",
        "easy",
        "一個農場裡有雞和兔共 35 隻，牠們的腳總共有 94 隻。請問雞和兔各有幾隻？請寫出算式並在最後一行寫「答案：雞 X 隻，兔 Y 隻」。",
        lambda t: (
            bool(re.search(r"雞\s*23", t) and re.search(r"兔\s*12", t)),
            "expect 雞 23, 兔 12",
        ),
    )
    add(
        "M02_prob_no_replace",
        "math",
        "easy",
        "A bag has 5 red balls and 3 blue balls. Two balls are drawn without replacement. What is the exact probability both are red? Give the simplified fraction.",
        lambda t: (
            bool(re.search(r"(5\s*/\s*14|\\frac\{5\}\{14\})", t)),
            "expect 5/14",
        ),
    )
    add(
        "M03_crt_mod",
        "math",
        "medium",
        "求滿足以下同餘方程組的最小正整數 x：x ≡ 2 (mod 3)，x ≡ 3 (mod 5)，x ≡ 2 (mod 7)。請推導並在最後給出「x = 數字」。",
        lambda t: (_has_number(t.splitlines()[-1] if t.strip() else t, "23") or bool(re.search(r"x\s*=\s*23\b", t)), "expect x=23"),
    )
    add(
        "M04_comb_nonadj",
        "math",
        "medium",
        "5 名男生和 3 名女生排成一列，要求 3 名女生互不相鄰，共有幾種不同的排法？請計算出確切整數（不要只留階乘）。",
        lambda t: (bool(re.search(r"14,?400", t)), "expect 14400"),
    )
    add(
        "M05_expected_hh",
        "math",
        "hard",
        "持續投擲一枚公正硬幣，直到連續出現兩次正面（HH）為止。請問總投擲次數的數學期望值是多少？請列出狀態方程求解並給出最終整數答案。",
        lambda t: (
            bool(re.search(r"(期望值|答案|為|是|E\s*=|E_0\s*=)\s*[:：]?\s*6\b", t))
            or _has_number(t.splitlines()[-1] if t.strip() else t, "6"),
            "expect E=6",
        ),
        max_tokens=640,
    )
    add(
        "M06_calc_extrema",
        "math",
        "hard",
        "已知函數 f(x) = x^3 - 6x^2 + 9x + 2，求 f(x) 在閉區間 [0, 4] 上的絕對最大值 M 與絕對最小值 m，並計算 M + m 的確切值。最後一行請寫「M + m = 數字」。",
        lambda t: (
            bool(re.search(r"M\s*\+\s*m\s*=\s*8\b", t))
            or (bool(re.search(r"6", t)) and bool(re.search(r"2", t)) and _has_number(t.splitlines()[-1] if t.strip() else t, "8")),
            "expect M=6, m=2, M+m=8",
        ),
        max_tokens=640,
    )

    # ===================== 2. CODING (6: 2E / 2M / 2H) =====================
    add(
        "C01_lru_cache",
        "coding",
        "easy",
        "Write only a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returns -1 if missing), and `put(self, key: int, value: int) -> None`. Output clean Python code only.",
        lambda t: _run_python_tests(
            _extract_python(t),
            """
c = LRUCache(2)
c.put(1, 10); c.put(2, 20)
assert c.get(1) == 10
c.put(3, 30)
assert c.get(2) == -1
assert c.get(3) == 30
c.put(1, 100)
assert c.get(1) == 100
""",
        ),
    )
    add(
        "C02_merge_intervals",
        "coding",
        "easy",
        "Write only a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals. Output clean Python code only.",
        lambda t: _run_python_tests(
            _extract_python(t),
            """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([]) == []
assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]
""",
        ),
    )
    add(
        "C03_search_rotated",
        "coding",
        "medium",
        "Write only a Python function `search_rotated(nums: list[int], target: int) -> int` that searches `target` in a rotated sorted array of distinct integers in O(log n) time and returns its index or -1. Output clean Python code only.",
        lambda t: _run_python_tests(
            _extract_python(t),
            """
assert search_rotated([4,5,6,7,0,1,2], 0) == 4
assert search_rotated([4,5,6,7,0,1,2], 3) == -1
assert search_rotated([1], 1) == 0
assert search_rotated([1], 0) == -1
assert search_rotated([5,1,3], 3) == 2
assert search_rotated([1,2,3,4,5], 4) == 3
assert search_rotated([], 1) == -1
""",
        ),
    )
    add(
        "C04_lis_length",
        "coding",
        "medium",
        "Write only a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence. Output clean Python code only.",
        lambda t: _run_python_tests(
            _extract_python(t),
            """
assert lis_length([10,9,2,5,3,7,101,18]) == 4
assert lis_length([0,1,0,3,2,3]) == 4
assert lis_length([7,7,7,7]) == 1
assert lis_length([]) == 0
assert lis_length([-5,-4,-3,-10,-2]) == 4
""",
        ),
    )
    add(
        "C05_topo_sort",
        "coding",
        "hard",
        "Write only a Python function `find_order(num_courses: int, prerequisites: list[list[int]]) -> list[int]` where `[a, b]` means course `b` must be taken before `a`. Return any valid course ordering of length `num_courses`, or `[]` if impossible (cycle). Output clean Python code only.",
        lambda t: _run_python_tests(
            _extract_python(t),
            """
def valid(n, prereqs, order):
    if len(order) != n or set(order) != set(range(n)):
        return False
    pos = {c: i for i, c in enumerate(order)}
    return all(pos[b] < pos[a] for a, b in prereqs)

assert valid(4, [[1,0],[2,0],[3,1],[3,2]], find_order(4, [[1,0],[2,0],[3,1],[3,2]]))
assert find_order(2, [[1,0],[0,1]]) == []
assert find_order(3, [[0,1],[1,2],[2,0]]) == []
assert valid(3, [], find_order(3, []))
assert valid(5, [[1,0],[2,1],[4,3]], find_order(5, [[1,0],[2,1],[4,3]]))
""",
        ),
        max_tokens=640,
    )
    add(
        "C06_edit_distance",
        "coding",
        "hard",
        "Write only a Python function `edit_distance(a: str, b: str) -> int` computing the minimum Levenshtein edit distance (insert, delete, replace) between `a` and `b`. Output clean Python code only.",
        lambda t: _run_python_tests(
            _extract_python(t),
            """
assert edit_distance("horse", "ros") == 3
assert edit_distance("intention", "execution") == 5
assert edit_distance("", "") == 0
assert edit_distance("abc", "") == 3
assert edit_distance("", "xyz") == 3
assert edit_distance("kitten", "sitting") == 3
assert edit_distance("same", "same") == 0
""",
        ),
        max_tokens=640,
    )

    # ===================== 3. LOGIC & TRAPS (6: 2E / 2M / 2H) =====================
    add(
        "L01_bat_ball",
        "logic",
        "easy",
        "一支球拍和一顆球總共賣 110 元，球拍比球貴 100 元。請問這顆球賣多少元？請直接推導並在最後一行寫「答案：X 元」。",
        lambda t: (
            bool(re.search(r"答案\s*[:：]\s*5\s*元", t))
            or _has_number(t.splitlines()[-1] if t.strip() else t, "5"),
            "expect 5元 (not 10元)",
        ),
    )
    add(
        "L02_contrapositive",
        "logic",
        "easy",
        "已知命題「如果今天下雨，則地面會濕」為真。現在觀察到「地面沒有濕」，請問能否必然推論「今天沒有下雨」？請回答「可以」或「不可以」並簡述原因。",
        lambda t: (("可以" in t and "不可以" not in t[:20]), "expect 可以 (contrapositive)"),
    )
    add(
        "L03_knights_knaves",
        "logic",
        "medium",
        "在一個島上，騎士永遠說真話，無賴永遠說假話。你遇到兩人 A 和 B。A 說：「我們兩個人當中至少有一個是無賴。」請問 A 和 B 分別是什麼身分？請在最後一行寫「A：身分，B：身分」。",
        lambda t: (
            bool(re.search(r"A\s*[:：是為]\s*騎士", t) and re.search(r"B\s*[:：是為]\s*無賴", t)),
            "expect A=騎士, B=無賴",
        ),
    )
    add(
        "L04_ranking_puzzle",
        "logic",
        "medium",
        "甲、乙、丙、丁、戊五人賽跑（無並列）：(1) 丙比甲快，但比乙慢；(2) 丁不是第一名也不是最後一名；(3) 戊比甲慢；(4) 乙是第一名；(5) 丁比甲快、比丙慢。請問從第 1 名到第 5 名的唯一順序是什麼？最後一行請用「>」連接五人。",
        lambda t: (
            bool(re.search(r"乙\s*[>＞,，、→]\s*丙\s*[>＞,，、→]\s*丁\s*[>＞,，、→]\s*甲\s*[>＞,，、→]\s*戊", t)),
            "expect 乙 > 丙 > 丁 > 甲 > 戊",
        ),
    )
    add(
        "L05_12coins_weighing",
        "logic",
        "hard",
        "有 12 枚外觀完全相同的硬幣，其中恰好有 1 枚是假幣，但你不知道假幣比真幣重還是輕。現在有一架無砝碼的等臂天平，請問最少需要稱量幾次，才能保證一定找出假幣並判斷它是較重還是較輕？請說明資訊論原因並於最後一行寫「答案：X 次」。",
        lambda t: (
            bool(re.search(r"答案\s*[:：]\s*3\s*次", t))
            or _has_number(t.splitlines()[-1] if t.strip() else t, "3"),
            "expect 3 次 (3^3=27 >= 24)",
        ),
    )
    add(
        "L06_bayes_medical",
        "logic",
        "hard",
        "某疾病的族群盛行率為 1%。某檢驗試劑的靈敏度（患者測出陽性的機率）為 99%，偽陽性率（健康人測出陽性的機率）為 5%。若隨機抽檢一人測出陽性，他真正患病的機率大約是多少百分比（四捨五入至小數點後一位或最接近整數，如 16.7% 或 17%）？請寫出貝氏公式計算。",
        lambda t: (
            bool(re.search(r"(16\.6|16\.7|16\.8|17(?:\.0)?)\s*%", t)),
            "expect ~16.7% (0.0099 / 0.0594)",
        ),
        max_tokens=640,
    )

    # ===================== 4. STRUCTURED JSON (4: 1E / 2M / 1H) =====================
    def _chk_j01(t: str) -> tuple[bool, str]:
        try:
            d = _extract_json(t)
            ok = (
                d.get("name") == "林志明"
                and d.get("city") == "台北"
                and int(d.get("qty", -1)) == 8
                and int(d.get("unit_price", -1)) == 68900
            )
            return ok, str(d)
        except Exception as e:
            return False, str(e)

    add(
        "J01_simple_json",
        "json",
        "easy",
        'Extract strict JSON only (keys: name, city, qty, unit_price): "台北總公司負責人林志明採購了 8 台筆電，單價 68900 元。"',
        _chk_j01,
    )

    def _chk_j02(t: str) -> tuple[bool, str]:
        try:
            d = _extract_json(t)
            # 3*1200 + 2*2500 = 3600 + 5000 = 8600; 10% off -> 7740; +5% tax -> 8127
            ok = (
                int(d.get("subtotal", -1)) == 8600
                and int(d.get("after_discount", -1)) == 7740
                and int(d.get("total_with_tax", -1)) == 8127
            )
            return ok, str(d)
        except Exception as e:
            return False, str(e)

    add(
        "J02_calc_json",
        "json",
        "medium",
        '請計算訂單金額並只輸出嚴格 JSON（keys: subtotal, after_discount, total_with_tax，皆為整數）：購買 A 商品 3 件（單價 1200 元）與 B 商品 2 件（單價 2500 元），先享總價 9 折優惠，折後再加收 5% 營業稅。',
        _chk_j02,
    )

    def _chk_j03(t: str) -> tuple[bool, str]:
        try:
            d = _extract_json(t)
            svcs = d.get("affected_services")
            ok = (
                d.get("incident_id") == "INC-2026-884"
                and str(d.get("severity", "")).upper() == "P1"
                and isinstance(svcs, list)
                and set(svcs) == {"auth-api", "billing-worker"}
                and d.get("resolved") is True
            )
            return ok, str(d)
        except Exception as e:
            return False, str(e)

    add(
        "J03_nested_log_json",
        "json",
        "medium",
        '從以下事件摘要抽取嚴格 JSON（keys: incident_id, severity, affected_services (string list), resolved (boolean)）："事件編號 INC-2026-884（等級 P1）於 03:15 觸發，受影響服務為 auth-api 與 billing-worker，工程團隊已於 04:02 完成修復並結案。"',
        _chk_j03,
    )

    def _chk_j04(t: str) -> tuple[bool, str]:
        try:
            d = _extract_json(t)
            # Final after amendment: owner=張雅婷, qty=5, unit_price=42000, total=210000
            ok = (
                d.get("owner") == "張雅婷"
                and int(d.get("qty", -1)) == 5
                and int(d.get("unit_price", -1)) == 42000
                and int(d.get("total", -1)) == 210000
            )
            return ok, str(d)
        except Exception as e:
            return False, str(e)

    add(
        "J04_disambig_json",
        "json",
        "hard",
        '請閱讀以下含更正的採購紀錄，只輸出「最終生效」值的嚴格 JSON（keys: owner, qty, unit_price, total，金額與數量為整數）："【初版】負責人：王大明，採購伺服器 3 台，單價 50000 元，總計 150000 元。【更正通知】因專案擴編，負責人變更為張雅婷，採購數量改為 5 台，經議價後單價調整為 42000 元，請依最新數量與單價重新計算總計。"',
        _chk_j04,
    )

    # ===================== 5. LONG CONTEXT (4: 1E / 1M / 2H) =====================
    add(
        "R01_4k_single_needle",
        "long_context",
        "easy",
        _build_long_prompt_single(
            tokenizer,
            3800,
            "【機密驗證碼】本次系統稽核的唯一授權通行碼為：TPE-9042-INKLING。",
            "請從以下長文中找出機密驗證碼的唯一授權通行碼，只回答該通行碼字串：",
        ),
        lambda t: ("TPE-9042-INKLING" in t, "expect TPE-9042-INKLING"),
        max_tokens=128,
    )
    add(
        "R02_8k_dual_sum",
        "long_context",
        "medium",
        _build_long_prompt_two(
            tokenizer,
            7600,
            "【機房能耗紀錄 A】台北一號機房實測功耗為 340 瓦（W）。",
            "【機房能耗紀錄 B】新竹二號機房實測功耗為 515 瓦（W）。",
            "請從以下長文中找出台北一號機房與新竹二號機房的實測功耗，並計算兩者相加的總功耗（瓦），簡潔回答總數值：",
        ),
        lambda t: (_has_number(t, "855"), "expect 855 (340+515)"),
        max_tokens=128,
    )
    add(
        "R03_8k_override_needle",
        "long_context",
        "hard",
        _build_long_prompt_two(
            tokenizer,
            7600,
            "【配額公告 v1】系統預設併發配額設定為 1280 筆請求。",
            "【緊急修訂公告 v2】因流量激增，即日起作廢舊版 1280 限制，最新有效併發配額已上調為 2048 筆請求。",
            "請仔細閱讀全文，確認「最新有效」的系統併發配額是多少筆請求？只回答最新有效的數字：",
        ),
        lambda t: (_has_number(t, "2048"), "expect 2048 (overriding 1280)"),
        max_tokens=128,
    )
    add(
        "R04_9k6_multihop",
        "long_context",
        "hard",
        _build_long_prompt_two(
            tokenizer,
            9200,
            "【拓撲配置表】本叢集負責核心調度的主控節點代號指定為 ALPHA-7，備援節點為 BETA-3。",
            "【容錯參數表】節點 BETA-3 的故障轉移超時門檻為 820 毫秒；節點 ALPHA-7 的故障轉移超時門檻為 475 毫秒。",
            "請跨段落推理：請問本叢集「主控節點」的故障轉移超時門檻是多少毫秒？請簡潔回答：",
        ),
        lambda t: (_has_number(t, "475"), "expect 475ms via ALPHA-7"),
        max_tokens=128,
    )

    # ===================== 6. ZH-TW INSTRUCTION (4: 1E / 2M / 1H) =====================
    def _chk_z01(t: str) -> tuple[bool, str]:
        bullets = [ln for ln in t.splitlines() if re.match(r"^\s*([-*•]|\d+[.)、])\s+\S", ln)]
        simp = _check_no_simp(t)
        return (len(bullets) == 3 and not simp), f"bullets={len(bullets)} simp={simp}"

    add(
        "Z01_3bullets_zhtw",
        "zhtw_instruction",
        "easy",
        "請用繁體中文、嚴格列出恰好 3 點條列（不要前後引言或結語），說明 KV Cache 如何加速大型語言模型推論。",
        _chk_z01,
        max_tokens=256,
    )

    def _chk_z02(t: str) -> tuple[bool, str]:
        rows = [ln.strip() for ln in t.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        simp = _check_no_simp(t)
        # Header + separator + 3 data rows = 5 rows
        has_sep = any(re.match(r"^\|[\s:\-|]+\|$", r) for r in rows)
        return (len(rows) >= 5 and has_sep and not simp), f"table_rows={len(rows)} sep={has_sep} simp={simp}"

    add(
        "Z02_markdown_table",
        "zhtw_instruction",
        "medium",
        "請用繁體中文輸出一個標準 Markdown 表格（包含表頭、分隔線與恰好 3 列資料），欄位為「機制｜記憶體複雜度｜主要用途」，依序比較 SWA 滑動視窗注意力、全域注意力、MoE 混合專家。禁止使用任何簡體字。",
        _chk_z02,
        max_tokens=384,
    )

    def _chk_z03(t: str) -> tuple[bool, str]:
        cleaned = t.strip()
        has_ascii_alpha = bool(re.search(r"[A-Za-z]", cleaned))
        simp = _check_no_simp(cleaned)
        sents = [s for s in re.split(r"[。！？!?]+", cleaned) if s.strip()]
        return (not has_ascii_alpha and not simp and len(sents) == 2), f"sents={len(sents)} ascii={has_ascii_alpha} simp={simp}"

    add(
        "Z03_no_english_2sent",
        "zhtw_instruction",
        "medium",
        "請用繁體中文解釋什麼是快取一致性。嚴格遵守三項限制：(1) 恰好兩句話（以兩個句號結束）；(2) 全文不得出現任何英文字母；(3) 不得出現任何簡體字。",
        _chk_z03,
        max_tokens=256,
    )

    def _chk_z04(t: str) -> tuple[bool, str]:
        simp = _check_no_simp(t)
        has_68 = _has_number(t, "68")
        has_moe_reason = any(k in t for k in ("專家", "頻寬", "搬運", "權重"))
        return (has_68 and has_moe_reason and not simp), f"has_68={has_68} reason={has_moe_reason} simp={simp}"

    add(
        "Z04_roofline_diag_zhtw",
        "zhtw_instruction",
        "hard",
        "假設某晶片統一記憶體頻寬為 153 GB/s，每生成一個字元需搬運 2.25 GB 權重。請用繁體中文簡潔回答：(1) 理論最高每秒生成速度（tok/s）為多少（精確整數）？(2) 為什麼在混合專家架構下，一次驗證的區塊越長會拉高單步記憶體搬運量？不得使用簡體字。",
        _chk_z04,
        max_tokens=384,
    )

    return items


def run_extended_eval(
    out_path: Path = REPO_ROOT / "benchmarks/results/phase6_extended_30item_ab.json",
) -> dict[str, Any]:
    runtime = RuntimeConfig(
        dense_bits=4,
        head_bits=4,
        moe_top_k=5,
        moe_core_top_k=3,
        chunk_size=2048,
    )
    print("Loading Inkling-2-Mini (d4h4 + k5_core3) + DFlash 2 (4-bit)...", flush=True)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=runtime)
    draft, _, _ = load_dflash2_draft(DEFAULT_DFLASH2_REPO, draft_bits=4)
    suite = build_suite(bundle.tokenizer)
    print(f"Built {len(suite)}-item multi-tier discriminating suite.", flush=True)

    configs = [
        ("phase5_baseline", dict(adaptive_draft=True, adaptive_verify="off")),
        ("phase6_roofline", dict(adaptive_draft=True, adaptive_verify="roofline", verify_conf_power=1.0)),
    ]

    all_results: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in configs}

    for cfg_name, kwargs in configs:
        print(f"\n================ Evaluating: {cfg_name} ================", flush=True)
        passed_cnt = 0
        for idx, item in enumerate(suite, 1):
            t0 = time.perf_counter()
            res = speculative_generate(
                bundle,
                draft,
                [{"role": "user", "content": item["prompt"]}],
                max_tokens=item["max_tokens"],
                temperature=0.0,
                reasoning_effort="none",
                block_size=8,
                chunk_size=runtime.chunk_size,
                **kwargs,
            )
            dt = time.perf_counter() - t0
            ok, detail = item["checker"](res.text)
            if ok:
                passed_cnt += 1
            st = res.spec_stats or {}
            rec = {
                "id": item["id"],
                "domain": item["domain"],
                "difficulty": item["difficulty"],
                "passed": bool(ok),
                "detail": detail[:200],
                "decode_tps": round(res.decode_tps, 2),
                "completion_tokens": res.completion_tokens,
                "mean_accept_len": st.get("mean_accept_len", 0.0),
                "mean_verify_len": st.get("mean_verify_len", 0.0),
                "saved_verify_tokens": st.get("saved_verify_tokens", 0),
                "elapsed_s": round(dt, 2),
                "output_preview": res.text[:240].replace("\n", " "),
            }
            all_results[cfg_name].append(rec)
            tag = "PASS" if ok else "FAIL"
            print(
                f"[{tag}] {idx:02d}/{len(suite)} {item['id']:22s} ({item['difficulty']:6s}) | "
                f"{res.decode_tps:6.2f} tok/s | L={st.get('mean_verify_len', 0):4.2f} | {detail[:80]}",
                flush=True,
            )
        print(f">>> {cfg_name} TOTAL: {passed_cnt} / {len(suite)}", flush=True)

    # Aggregate breakdown by difficulty & domain + head-to-head comparison
    def _summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
        by_diff: dict[str, dict[str, int]] = {}
        by_dom: dict[str, dict[str, int]] = {}
        for r in recs:
            d = by_diff.setdefault(r["difficulty"], {"passed": 0, "total": 0})
            d["total"] += 1
            d["passed"] += int(r["passed"])
            m = by_dom.setdefault(r["domain"], {"passed": 0, "total": 0})
            m["total"] += 1
            m["passed"] += int(r["passed"])
        tps_list = [r["decode_tps"] for r in recs if r["decode_tps"] > 0]
        return {
            "passed": sum(int(r["passed"]) for r in recs),
            "total": len(recs),
            "mean_decode_tps": round(sum(tps_list) / max(len(tps_list), 1), 2),
            "by_difficulty": by_diff,
            "by_domain": by_dom,
        }

    base_sum = _summarize(all_results["phase5_baseline"])
    p6_sum = _summarize(all_results["phase6_roofline"])

    # Head-to-head diffs
    regressions = []
    improvements = []
    exact_text_matches = 0
    for b, p in zip(all_results["phase5_baseline"], all_results["phase6_roofline"]):
        if b["output_preview"] == p["output_preview"]:
            exact_text_matches += 1
        if b["passed"] and not p["passed"]:
            regressions.append(b["id"])
        elif not b["passed"] and p["passed"]:
            improvements.append(b["id"])

    payload = {
        "suite_size": len(suite),
        "summary": {
            "phase5_baseline": base_sum,
            "phase6_roofline": p6_sum,
            "regressions_baseline_pass_p6_fail": regressions,
            "improvements_baseline_fail_p6_pass": improvements,
            "exact_output_preview_matches": exact_text_matches,
        },
        "results": all_results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ HEAD-TO-HEAD SUMMARY ================", flush=True)
    print(f"Phase 5 Baseline: {base_sum['passed']}/{base_sum['total']} | mean_decode={base_sum['mean_decode_tps']} tok/s | diff={base_sum['by_difficulty']}", flush=True)
    print(f"Phase 6 Roofline: {p6_sum['passed']}/{p6_sum['total']} | mean_decode={p6_sum['mean_decode_tps']} tok/s | diff={p6_sum['by_difficulty']}", flush=True)
    print(f"Regressions (Base PASS -> P6 FAIL): {regressions}", flush=True)
    print(f"Improvements (Base FAIL -> P6 PASS): {improvements}", flush=True)
    print(f"Exact Output Matches: {exact_text_matches} / {len(suite)}", flush=True)
    print(f"Saved full 30-item A/B report to {out_path}", flush=True)
    return payload


if __name__ == "__main__":
    run_extended_eval()
