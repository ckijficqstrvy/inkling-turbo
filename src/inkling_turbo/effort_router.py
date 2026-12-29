# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency, difficulty-aware reasoning-effort router (Route A).

Selects the lowest sufficient Inkling-2-Mini reasoning effort tier
(`none` / `low` / `medium` / `high`) using fast deterministic prompt signals,
with two engine-specific safety invariants:

1. **Tool-mode floor (`low`)**: prevents Inkling-2-Mini's `effort=none + tools`
   degeneration trap whenever `has_tools=True` or `mode == "agent"`.
2. **Monotonic sticky floor**: because `chat_template.jinja` places
   `Thinking effort level: X` right after the system/tools block, downgrading
   effort mid-session would invalidate the entire conversation Prefix KV Cache.
   Pass `sticky_effort` to only escalate when a task genuinely gets harder.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from typing import Any

EFFORT_ORDER: dict[str, int] = {
    "none": 0,
    "minimal": 1,
    "low": 2,
    "medium": 3,
    "high": 4,
    "xhigh": 5,
    "max": 6,
}

_ESCALATION_CHAIN: tuple[str, ...] = ("none", "low", "medium", "high")

_SPATIOTEMPORAL_PREFIX_RE = re.compile(r"^\[目前時間[^\n]*\]\s*")
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```|```")
_CODE_SYNTAX_RE = re.compile(
    r"(?im)(?:^\s*(?:def|class|async\s+def|function|const|let|var|import|from|export|SELECT|INSERT|UPDATE|DELETE)\b"
    r"|->\s*(?:int|str|bool|float|list|dict|set|tuple|none|any)\b"
    r"|traceback\s*\(most recent call last\)|syntaxerror|typeerror|valueerror|assertionerror|exception:"
    r"|nullpointer|segfault|stack\s*trace)"
)
_CODING_VERB_RE = re.compile(
    r"(?i)(?:實作|寫一個|撰寫程式|演算法|動態規劃|拓撲排序|編輯距離|時間複雜度|空間複雜度|重構|除錯|修復\s*bug|單元測試"
    r"|实现|写一个|编写程序|算法|动态规划|拓扑排序|编辑距离|时间复杂度|空间复杂度|重构|调试|修复\s*bug|单元测试"
    r"|write\s+(?:only\s+)?(?:a\s+)?(?:python|typescript|javascript|rust|go|swift|c\+\+|java|sql|bash|shell)\b"
    r"|implement|refactor|debug|algorithm|dynamic\s+programming|topological|edit\s+distance|lru\s*cache|unit\s*test|regex|sql|optimize)"
)
_MATH_LOGIC_RE = re.compile(
    r"(?i)(?:證明|推導|求解|聯立方程式|方程式|不等式|機率|貝氏|期望值|排列組合|排列|組合|排法|排成一列|互不相鄰|幾種.*(?:方法|排法|可能|取法)|極值|最大值|最小值|微積分|微分|積分"
    r"|同餘|餘數|中國剩餘|質數|天平|稱重|秤重|至少需要幾次|最少幾次|邏輯謎題|推理題|真假話|排行|順序推理|謎題|甲.{0,40}乙.{0,40}丙"
    r"|证明|推导|联立方程|方程|概率|贝叶斯|贝氏|排列组合|组合|几种.*(?:方法|排法|可能|取法)|极值|微积分|积分"
    r"|同余|余数|中国剩余|质数|称重|至少需要几次|最少几次|逻辑谜题|真假话|顺序推理|谜题"
    r"|prove|theorem|bayes|expected\s+value|combinator|permutation|extrema|calculus|derivative|integral|modular|congruence"
    r"|chinese\s+remainder|probability|puzzle|deduce|contradiction)"
)
_MATH_EXPR_RE = re.compile(r"(?:[∑∫√∞≠≤≥≡∈∀∃^]|mod\s+\d|\b\d+\s*[=<>≤≥]\s*[a-zA-Z0-9(]|O\([nmk]\s*(?:log|\*|\^|\)))")
_DESIGN_ANALYSIS_RE = re.compile(
    r"(?i)(?:架構|系統設計|索引設計|權衡|優缺點|深入分析|根因|為什麼|規劃|策略|設計方案|比較.*差異|評比|風險評估"
    r"|架构|系统设计|索引设计|权衡|优缺点|深入分析|根因|为什么|规划|策略|设计方案|比较.*差异|评比|风险评估"
    r"|architecture|system\s+design|index\s+design|trade-?off|root\s+cause|strategy|benchmark|comprehensive\s+analysis)"
)
_STRICT_CONSTRAINT_RE = re.compile(
    r"(?i)(?:嚴格|只能|不可包含|不得包含|必須包含|必須使用|恰好|不要超過|限\s*\d+\s*字|輸出\s*json|valid\s+json|json\s*schema|strictly|严格|必须包含|必须使用|不要超过|输出\s*json)"
)
_SIMPLE_EXTRACT_RE = re.compile(
    r"(?i)(?:找出|找到|擷取|抽出|只回答|只需要回答|摘要|總結|翻譯|翻成|潤飾|改寫|校對|錯字"
    r"|提取|总结|翻译|润色|改写|校对|错字"
    r"|extract|find\s+the|only\s+answer|only\s+output|summarize|summary|translate|proofread|rewrite|polish)"
)
_SIMPLE_LOOKUP_RE = re.compile(
    r"(?i)(?:是什麼的縮寫|是什么的缩写|英文怎麼拼|英文怎么拼|怎麼念|怎么念|白話講就好|白话讲就好"
    r"|what\s+does\s+.{1,24}\s+stand\s+for|how\s+do\s+you\s+spell|in\s+plain\s+(?:english|words))"
)
_COLLOQ_PUZZLE_RE = re.compile(
    r"(?i)(?:怎麼精準|怎么精准|精準量出|精准量出|精準計時|精准计时|不能連續|不能连续|不在兩端|不在两端"
    r"|緊鄰|紧邻|正中間|正中间|去哪了|幾種不同的|几种不同的|合法排列|不均勻|不均匀|兩根|两根|無限供水|无限供水"
    r"|how\s+can\s+you\s+measure|how\s+many\s+ways|valid\s+arrangements|missing\s+dollar|burn.*rope)"
)
_INCIDENT_DIAG_RE = re.compile(
    r"(?i)(?:偶爾|偶尔|卡住|飆滿|飙满|飆升|飙升|不會降|不会降|不會釋放|不会释放|鎖死|锁死"
    r"|扣款兩次|扣款两次|重複扣款|重复扣款|時間戳|时间戳|時鐘差|时钟差|不停機|不停机|遷移|迁移|排查|定位|故障|連線數|连接数"
    r"|怎麼查|怎么查|怎麼修|怎么修|怎麼避免|怎么避免|最可能是什麼問題|最可能是什么问题|會出什麼災難|会出什么灾难"
    r"|memory\s+leak|double\s+charge|clock\s+skew|zero[- ]downtime|connection\s+pool|outage)"
)
_CROSS_DOMAIN_RE = re.compile(
    r"(?i)(?:合約|合同|條款|条款|漏洞|驗收|验收|智慧財產權|知识产权|賠償責任|赔偿责任|違約|违约|合規|合规"
    r"|患者|臨床|临床|機轉|机转|處置|处置|抽血|肌酸酐|血鉀|血钾|副作用|交互作用|禁忌"
    r"|買權|买权|賣權|卖权|避險|避险|波動率|波动率|跳空|毛利率|流失率|回收期|財務|财务|病灶|估值|套利|\bARR\b|\bCAC\b"
    r"|轉成訂閱|转成订阅|祖父條款|祖父条款|轉換率|转换率|長期風險|长期风险|收斂策略|收敛策略|獲客|获客|留存"
    r"|contract\s+clause|liability\s+cap|indemnity|pathophysiology|clinical\s+management|delta\s+hedg|implied\s+volatility|churn\s+rate|unit\s+economics)"
)
_QUANT_NUM_RE = re.compile(r"(?:\d+(?:\.\d+)?|[兩三四五六七八九十百千萬億])")
_QUICK_OVERRIDE_RE = re.compile(
    r"(?i)(?:快速回答|直接回答|不用思考|免思考|不要思考|簡單答|簡短回答|一句話回答|一言以蔽之"
    r"|简单答|简短回答|一句话回答"
    r"|quick\s+answer|just\s+answer|no\s+thinking|without\s+thinking|briefly|tl;?dr)"
)
_DEEP_OVERRIDE_RE = re.compile(
    r"(?i)(?:仔細想|仔細思考|深入思考|深度思考|慢慢想|一步一步|一步步|詳細推導|完整推導|嚴格證明"
    r"|仔细想|仔细思考|详细推导|完整推导|严格证明"
    r"|think\s+hard|think\s+carefully|step\s+by\s+step|deep\s+dive|prove\s+rigorously|thoroughly\s+analyze)"
)
_XHIGH_OVERRIDE_RE = re.compile(
    r"(?i)(?:極致精度|最高精度|無損推理|全力推理|極限思考|极致精度|无损推理|极限思考"
    r"|xhigh|max\s+precision|maximum\s+rigor|lossless\s+reasoning|formal\s+proof)"
)
_MULTI_PART_RE = re.compile(r"(?m)^\s*(?:[1-9][.、）)]|\(\s*[1-9]\s*\))")
_SHORT_FOLLOWUP_RE = re.compile(
    r"(?i)^\s*(?:再詳細一點|再多說一點|舉個例子|舉例說明|為什麼呢?|怎麼說|然後呢?|繼續|展開說說"
    r"|再详细一点|举个例子|举例说明|为什么呢?|继续|展开说说"
    r"|why\??|explain\s+more|give\s+(?:an\s+)?example|go\s+on|continue|elaborate)\s*[?？!！。.]*\s*$"
)


def _extract_latest_user_payload(messages: list[dict[str, Any]] | None) -> tuple[str, bool, bool]:
    """Return `(text, has_image, has_file_attachment)` for the latest user message."""
    if not messages:
        return "", False, False
    for msg in reversed(messages):
        if not isinstance(msg, dict) or str(msg.get("role") or "") != "user":
            continue
        content = msg.get("content")
        has_image = False
        has_file = False
        parts: list[str] = []
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                t = str(item.get("type") or "")
                if t == "image_url" or "image_url" in item:
                    has_image = True
                elif t == "text" and item.get("text"):
                    parts.append(str(item["text"]))
        raw = "\n".join(parts).strip()
        raw = _SPATIOTEMPORAL_PREFIX_RE.sub("", raw)
        if "[附件檔案:" in raw:
            has_file = True
        if "[附件圖片:" in raw:
            has_image = True
        return raw, has_image, has_file
    return "", False, False


def _effort_rank(effort: str | None) -> int:
    if not effort:
        return 0
    return EFFORT_ORDER.get(str(effort).strip().lower(), 0)


def _max_effort(a: str, b: str | None) -> str:
    if not b:
        return a
    b_norm = str(b).strip().lower()
    if b_norm not in EFFORT_ORDER:
        return a
    return b_norm if EFFORT_ORDER[b_norm] > EFFORT_ORDER.get(a, 0) else a


def escalate_effort(current: str, steps: int = 1) -> str:
    """Step effort monotonically up the routing chain (`none -> low -> medium -> high`)."""
    cur = str(current or "low").strip().lower()
    if cur in ("xhigh", "max"):
        return cur
    if cur == "minimal":
        cur = "low"
    try:
        idx = _ESCALATION_CHAIN.index(cur)
    except ValueError:
        idx = 1  # default to low
    return _ESCALATION_CHAIN[min(len(_ESCALATION_CHAIN) - 1, idx + max(1, steps))]


def route_reasoning_effort(
    messages: list[dict[str, Any]] | None,
    *,
    has_tools: bool = False,
    mode: str = "plain",
    sticky_effort: str | None = None,
    failure_count: int = 0,
) -> tuple[str, str]:
    """Deterministically choose `(effort, reason)` for a request or session turn."""
    text, has_image, has_file = _extract_latest_user_payload(messages)
    tool_mode = bool(has_tools or str(mode).strip().lower() == "agent")
    floor = "low" if tool_mode else "none"

    reasons: list[str] = []
    chosen: str

    if _XHIGH_OVERRIDE_RE.search(text):
        chosen = "xhigh"
        reasons.append("極致精度／無損推理（自動滿編 K=6）")
    elif _DEEP_OVERRIDE_RE.search(text):
        chosen = "high"
        reasons.append("明確要求深度思考")
    elif _QUICK_OVERRIDE_RE.search(text):
        chosen = floor
        reasons.append("明確要求精簡快答" + ("（工具模式保底 low）" if tool_mode else ""))
    else:
        # Strip large fenced attachment bodies when scoring length-only heuristics?
        # Keep full syntax detection, separate long-doc extraction from hard reasoning.
        score = 0
        has_code = bool(_CODE_BLOCK_RE.search(text) or _CODE_SYNTAX_RE.search(text))
        coding_hits = len(_CODING_VERB_RE.findall(text))
        math_hits = len(_MATH_LOGIC_RE.findall(text))
        math_expr = bool(_MATH_EXPR_RE.search(text))
        design_hits = len(_DESIGN_ANALYSIS_RE.findall(text))
        constraint_hits = len(_STRICT_CONSTRAINT_RE.findall(text))
        simple_extract = bool(_SIMPLE_EXTRACT_RE.search(text))
        simple_lookup = bool(_SIMPLE_LOOKUP_RE.search(text))
        puzzle_hits = len(_COLLOQ_PUZZLE_RE.findall(text))
        incident_hits = len(_INCIDENT_DIAG_RE.findall(text))
        domain_hits = len(_CROSS_DOMAIN_RE.findall(text))
        quant_count = len(_QUANT_NUM_RE.findall(text))
        q_count = text.count("?") + text.count("？")
        multi_part = len(_MULTI_PART_RE.findall(text)) >= 2

        # Short pure lookup / spelling / abbreviation / polish-only / comment-translation requests
        # must NOT be inflated by technical nouns appearing inside the text to translate/define.
        is_short_polish_or_translate = (
            simple_extract
            and len(text) <= 180
            and not (incident_hits or domain_hits or puzzle_hits)
            and coding_hits == 0
            and math_hits == 0
            and constraint_hits == 0
        )
        is_pure_lookup = (
            simple_lookup
            and len(text) <= 80
            and not has_code
            and not (incident_hits or domain_hits or puzzle_hits)
        )

        if is_short_polish_or_translate and not has_code:
            reasons.append("翻譯/潤飾/摘要快答")
        elif is_short_polish_or_translate and has_code:
            score += 1
            reasons.append("短程式碼翻譯/潤飾")
        elif is_pure_lookup:
            if q_count >= 2 or coding_hits >= 2:
                score += 1
                reasons.append("白話名詞比較")
            else:
                reasons.append("詞彙/縮寫/拼寫快查")
        else:
            if has_code:
                score += 2
                reasons.append("含程式碼/錯誤堆疊")
            if coding_hits >= 1:
                score += 3 if coding_hits >= 3 else 2
                reasons.append("程式/演算法任務")
            if math_hits >= 1:
                score += 3 if math_hits >= 3 else 2
                reasons.append("數學/邏輯推理")
            elif math_expr and not simple_extract:
                score += 2
                reasons.append("含數學表達式")
            # Add at most one non-overlapping structural-domain bonus (prevents double/triple counting)
            extra_pts = 0
            extra_reason = ""
            if puzzle_hits >= 1:
                pts = 4 if (puzzle_hits >= 2 or quant_count >= 3) else 3
                if pts > extra_pts:
                    extra_pts, extra_reason = pts, "口語邏輯/條件推理"
            if incident_hits >= 1:
                pts = 4 if (incident_hits >= 2 or quant_count >= 2) else 3
                if pts > extra_pts:
                    extra_pts, extra_reason = pts, "線上故障/根因排查"
            if domain_hits >= 1:
                pts = 4 if (domain_hits >= 2 or quant_count >= 2) else 2
                if pts > extra_pts:
                    extra_pts, extra_reason = pts, "跨領域專業深度分析"
            if extra_pts > 0:
                score += extra_pts
                reasons.append(extra_reason)
            if design_hits >= 1:
                score += 3 if design_hits >= 3 else (2 if design_hits >= 2 else 1)
                reasons.append("分析/設計權衡")
            if constraint_hits >= 1:
                score += 2 if constraint_hits >= 2 else 1
                reasons.append("多項格式/限制條件")
            if multi_part or q_count >= 2:
                score += 1
                reasons.append("多子題要求")
            if has_image:
                score += 1
                reasons.append("含圖片附件")
            if has_file:
                score += 1
                reasons.append("含檔案附件")

            # Long pure-extraction (e.g. needle-in-haystack / translate / summary) stays fast.
            is_pure_extract = simple_extract and not (
                has_code or coding_hits or math_hits or design_hits or puzzle_hits or incident_hits or domain_hits
            )
            if not is_pure_extract:
                if len(text) >= 2500:
                    score += 2
                    reasons.append("長篇複雜輸入")
                elif len(text) >= 800:
                    score += 1
                    reasons.append("較長輸入")
            elif len(text) >= 1200 and not reasons:
                reasons.append("長文檢索/摘要")

        if score <= 0:
            chosen = "none"
            if not reasons:
                reasons.append("一般短對話/直答")
        elif score <= 3:
            chosen = "low"
        elif score <= 5:
            chosen = "medium"
        elif score <= 8:
            chosen = "high"
        else:
            chosen = "xhigh"

    # Enforce tool-mode safety floor (`none` + tools can degenerate).
    if _effort_rank(chosen) < _effort_rank(floor):
        chosen = floor
        reasons.append("工具模式保底 low")

    # Escalate on repeated failures in the current run.
    if failure_count >= 4:
        if _effort_rank(chosen) < _effort_rank("high"):
            chosen = "high"
            reasons.append(f"連續失敗 {failure_count} 次升級 high")
    elif failure_count >= 2:
        chosen = escalate_effort(chosen, steps=1)
        reasons.append(f"連續失敗 {failure_count} 次升級")

    # Keep Prefix KV Cache intact by never downgrading below sticky session effort,
    # and apply hysteresis on short conversational follow-ups so a 1-tier borderline bump
    # does not unnecessarily trigger a full-conversation Prefill recomputation.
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
            and _SHORT_FOLLOWUP_RE.match(text)
        ):
            chosen = sticky_norm
            reasons = [f"短追問維持 sticky={chosen}（免重算 Prefill）"]

    return chosen, "、".join(reasons[:3]) if reasons else "自動判定"


def _normalize_msg_for_key(msg: dict[str, Any]) -> tuple[str, str]:
    """Build a compact canonical digest `(role, content_sha256)` without retaining raw user text."""
    role = str(msg.get("role") or "").strip().lower()
    content = msg.get("content")
    h = hashlib.sha256()
    if isinstance(content, str):
        cleaned = _SPATIOTEMPORAL_PREFIX_RE.sub("", content).strip()
        h.update(cleaned.encode("utf-8", errors="replace"))
    elif isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                h.update(str(item).strip().encode("utf-8", errors="replace"))
                h.update(b"\x00")
                continue
            t = str(item.get("type") or "")
            if t == "text" and item.get("text"):
                cleaned = _SPATIOTEMPORAL_PREFIX_RE.sub("", str(item["text"])).strip()
                h.update(b"T:")
                h.update(cleaned.encode("utf-8", errors="replace"))
            elif t == "image_url" or "image_url" in item:
                img = item.get("image_url")
                url = img.get("url") if isinstance(img, dict) else img
                h.update(b"I:")
                h.update(str(url or "").encode("utf-8", errors="replace"))
            else:
                h.update(repr(item).encode("utf-8", errors="replace"))
            h.update(b"\x00")
    elif content is not None:
        h.update(str(content).strip().encode("utf-8", errors="replace"))
    return role, h.hexdigest()


class StickyEffortCache:
    """Thread-safe bounded LRU mapping exact conversation history digests to sticky effort.

    Only hashes full prior conversation histories that contain at least one assistant turn,
    so brand-new Turn 1 requests never collide with or inherit effort from unrelated chats.
    Stores SHA-256 digests only (no raw prompt/response text retained in memory).
    """

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._data: OrderedDict[str, str] = OrderedDict()

    @staticmethod
    def _history_digest(messages: list[dict[str, Any]], *, has_tools: bool) -> str:
        h = hashlib.sha256()
        h.update(b"tools=1\n" if has_tools else b"tools=0\n")
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role, c_hex = _normalize_msg_for_key(msg)
            h.update(role.encode("utf-8"))
            h.update(b":")
            h.update(c_hex.encode("ascii"))
            h.update(b"\n")
        return h.hexdigest()

    def get_for_turn(self, messages: list[dict[str, Any]] | None, *, has_tools: bool) -> str | None:
        if not messages:
            return None
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], dict) and str(messages[i].get("role") or "") == "user":
                last_user_idx = i
                break
        if last_user_idx <= 0:
            return None
        prior = messages[:last_user_idx]
        if not any(isinstance(m, dict) and str(m.get("role") or "") == "assistant" for m in prior):
            return None
        key = self._history_digest(prior, has_tools=has_tools)
        with self._lock:
            eff = self._data.get(key)
            if eff is not None:
                self._data.move_to_end(key)
            return eff

    def record_turn(
        self,
        messages: list[dict[str, Any]] | None,
        assistant_content: str,
        *,
        has_tools: bool,
        effort: str,
        has_tool_calls: bool = False,
    ) -> None:
        eff = str(effort or "").strip().lower()
        if not messages or eff not in EFFORT_ORDER:
            return
        if not str(assistant_content or "").strip() and not has_tool_calls:
            return
        full = list(messages) + [{"role": "assistant", "content": str(assistant_content or "")}]
        key = self._history_digest(full, has_tools=has_tools)
        with self._lock:
            prev = self._data.get(key)
            if prev is not None and _effort_rank(prev) > _effort_rank(eff):
                eff = prev
            self._data[key] = eff
            self._data.move_to_end(key)
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)
