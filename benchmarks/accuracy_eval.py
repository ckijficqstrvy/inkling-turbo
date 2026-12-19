"""10-item automated accuracy regression suite aligned with Strata-inkling."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from inkling_turbo.config import RuntimeConfig
from inkling_turbo.dflash2 import DEFAULT_DFLASH2_REPO, load_dflash2_draft
from inkling_turbo.env import get_settings
from inkling_turbo.generate import generate
from inkling_turbo.loader import DEFAULT_MODEL_REPO, load_bundle
from inkling_turbo.speculative import speculative_generate


# Strictly genuine Simplified-only characters (excluding Taiwan Traditional & shared chars)
SIMPLIFIED_ONLY_CHARS = set(
    "体国学发为这说时么对开实动过还进种经现机点战话问声"
    "产长业东华电车马风门广专义乐书买乱亚亿仅从价众优传伤储"
    "儿党兰关兴养写军农决净准减击划则刚创删剂剑剧办劝务助励劳势"
    "汇区医协单卖卫厂厅历压厌双变叙启员听响团园围图圆场坏块坚墙"
    "处备复够头夹夺奖妇妈孙宝审宪宽宾寻导寿将尽层属岁岛币师带帮"
    "庄庆库应庙废异弃张弯弹归录彻径忆态怀怜总恋恳恶悬惊惨惯"
    "执扩扫扬扰拟拥拦拨择损换据挤挥捞捡摄摆摇摊撑担搁掷"
    "敌敛数斋断无旧显晋晓暂术杂权条来杨杰极构枪标栋栏树样档桥梦检欢"
    "残杀毁毕气汉汤沟泽浅测济浓涌涨涩润温湾湿溃满滤滥滨滩渐洁潜"
    "灭灯灵灾灿炉炼烂烦烧热爱爷牵牺状犹独狭狮狱猎献环琐画畅"
    "疗疯痒瘫监盖盘盗确码砖硕碍礼离积称稳穷窃窍窑窜竞笔笋筑筛简签筹"
    "类紧纠红纤约级纪纬纯纱纲纳纵纷纸纹纺纽线练组绅细织终绊绍结绕绘给络绝统继绩绪续维绵综绿缓编缘缩缴"
    "网罗罚罢习翘职联聪肃肠肤肾肿胀胁胆胜胶脉脏脑脱脸腊腾舆舰舱"
    "艰艺节芦范荣药获莹营萧萨蓝虑虚虫虽虾蚁蚀蛮补衬装裤"
    "见观规觅视览觉触计订认讨让训议讯记讲许论讼设访证评识诉词译试诗诚诞询该详语误诱请诸诺读课谁调谅谈谊谋谓谢谣谨谬"
    "贝贞负贡财责贤败账货质贩贪贫购贯贱贴贵贷贸费贺贼资赋赌赏赐赔赖赚赛赞赢"
    "赶赵趋跃践轨轩转轮软轻载较辅辆辈辉辑输辞辩边达迁迈运远违连迟适选逊递逻遗遥"
    "邓郑邻郁酿释鉴针钉钙钟钢钦钱钻铁铃铅银铸铺链销锁锅锋错锦键镇镜"
    "闪闭闲间闷闸闹闻阀阁阅阔队阳阴阵阶际陆陈险随隐隶难雏雾"
    "韦韧韩韵页顶项顺须顽顾顿颁颂预领颇颈频颗题额颜愿颠"
    "飘飞饮饭饰饱饲饶饼饿馆馏驱驳驶驻驾骂骄验骤鱼鲁鲜鸟鸡鸣鸭鸿鹅麦齐齿龄龙龟"
)


def _extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def _extract_json(text: str) -> Any:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text, flags=re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return json.loads(m.group(0) if m else cleaned)


def _run_python_tests(code: str, test_body: str) -> tuple[bool, str]:
    script = f"{code}\n\n{test_body}\nprint('ALL_TESTS_PASSED')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=10,
        )
        ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
        detail = proc.stdout.strip() if ok else f"rc={proc.returncode} err={proc.stderr.strip()[:240]}"
        return ok, detail
    except Exception as exc:
        return False, str(exc)


def _build_4k_needle_prompt(tokenizer) -> str:
    filler = (
        "會議紀錄摘要：系統效能觀測小組每週二定期檢查雲端叢集負載、快取命中率與磁碟延遲指標。"
        "一般情況下各節點CPU使用率維持在百分之三十五左右，並無異常波動。\n"
    )
    f_tok = max(1, len(tokenizer.encode(filler).ids))
    n_rep = max(1, 3900 // f_tok)
    half = n_rep // 2
    needle = "\n【機密驗證碼】本次系統稽核的唯一授權通行碼為：TPE-9042-INKLING。\n"
    text = (filler * half) + needle + (filler * (n_rep - half))
    return f"請從以下長文中找出機密驗證碼的唯一授權通行碼，只回答該通行碼字串：\n\n{text}"


def run_accuracy_eval(
    model_id: str = DEFAULT_MODEL_REPO,
    out_path: Optional[Path] = get_settings().results_dir / "phase0_accuracy.json",
    runtime: Optional[RuntimeConfig] = None,
    draft_mode: str = "off",
    draft_model_id: str = DEFAULT_DFLASH2_REPO,
    draft_bits: Optional[int] = 4,
    draft_head_bits: Optional[int] = None,
    block_size: int = 8,
    adaptive_draft: bool = False,
    min_tau_threshold: float = 2.3,
    adaptive_verify: str = "off",
    verify_min_p: float = 0.35,
    verify_conf_power: float = 1.0,
    bundle=None,
    draft=None,
) -> dict[str, Any]:
    runtime = bundle.model.runtime if bundle is not None else (runtime or RuntimeConfig())
    if bundle is None:
        bundle = load_bundle(model_id, runtime=runtime)
    if draft is None and draft_mode == "dflash2":
        draft, _, _ = load_dflash2_draft(draft_model_id, draft_bits=draft_bits)
    results: list[dict[str, Any]] = []

    def ask(prompt: str, max_tokens: int = 384) -> str:
        if draft is not None:
            return speculative_generate(
                bundle,
                draft,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                reasoning_effort="none",
                block_size=block_size,
                adaptive_draft=adaptive_draft,
                min_tau_threshold=min_tau_threshold,
                adaptive_verify=adaptive_verify,
                verify_min_p=verify_min_p,
                verify_conf_power=verify_conf_power,
                draft_head_bits=draft_head_bits,
                chunk_size=runtime.chunk_size,
            ).text
        return generate(
            bundle,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.0,
            reasoning_effort="none",
            chunk_size=runtime.chunk_size,
        ).text

    # 1. Math: word problem
    out1 = ask("小明買了 3 本筆記本和 2 枝筆共花 170 元；小華買了 1 本筆記本和 4 枝筆共花 140 元。請問一本筆記本多少元？請在最後明確寫出數字答案。")
    ok1 = "40" in out1
    results.append({"id": 1, "category": "math_word", "passed": ok1, "detail": out1[-120:]})

    # 2. Math: probability
    out2 = ask("A box contains 5 red marbles and 3 blue marbles. Two marbles are drawn without replacement. What is the exact probability both are red? Give a simplified fraction p/q.")
    ok2 = ("5/14" in out2) or ("5 / 14" in out2) or (r"\frac{5}{14}" in out2)
    results.append({"id": 2, "category": "math_prob", "passed": ok2, "detail": out2[-120:]})

    # 3. Math: algebra
    out3 = ask("Solve for x and y: 2x + 3y = 19 and 5x - y = 5. State the exact integer values of x and y.")
    ok3 = bool(re.search(r"\bx\s*=\s*2\b", out3)) and bool(re.search(r"\by\s*=\s*5\b", out3))
    results.append({"id": 3, "category": "math_algebra", "passed": ok3, "detail": out3[-120:]})

    # 4. Python: LRUCache
    out4 = ask("Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (return -1 if missing), and `put(self, key: int, value: int) -> None`. Provide only Python code.")
    code4 = _extract_python(out4)
    ok4, det4 = _run_python_tests(
        code4,
        """
c = LRUCache(2)
c.put(1, 1)
c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1
assert c.get(3) == 3
assert c.get(4) == 4
""",
    )
    results.append({"id": 4, "category": "python_lru", "passed": ok4, "detail": det4})

    # 5. Python: merge intervals
    out5 = ask("Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns sorted non-overlapping intervals. Provide only Python code.")
    code5 = _extract_python(out5)
    ok5, det5 = _run_python_tests(
        code5,
        """
assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[4,7],[1,4]]) == [[1,7]]
assert merge_intervals([]) == []
""",
    )
    results.append({"id": 5, "category": "python_intervals", "passed": ok5, "detail": det5})

    # 6. Python: binary search range
    out6 = ask("Write a Python function `search_range(nums: list[int], target: int) -> list[int]` returning `[first_idx, last_idx]` of `target` in sorted `nums`, or `[-1, -1]` if not found, in O(log n) time. Provide only Python code.")
    code6 = _extract_python(out6)
    ok6, det6 = _run_python_tests(
        code6,
        """
assert search_range([5,7,7,8,8,10], 8) == [3, 4]
assert search_range([5,7,7,8,8,10], 6) == [-1, -1]
assert search_range([], 0) == [-1, -1]
assert search_range([2,2,2], 2) == [0, 2]
""",
    )
    results.append({"id": 6, "category": "python_bsearch", "passed": ok6, "detail": det6})

    # 7. Python: coin change DP
    out7 = ask("Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning the fewest number of coins to make `amount`, or `-1` if impossible. Provide only Python code.")
    code7 = _extract_python(out7)
    ok7, det7 = _run_python_tests(
        code7,
        """
assert coin_change([1, 2, 5], 11) == 3
assert coin_change([2], 3) == -1
assert coin_change([1], 0) == 0
assert coin_change([1, 3, 4], 6) == 2
""",
    )
    results.append({"id": 7, "category": "python_dp", "passed": ok7, "detail": det7})

    # 8. Traditional Chinese JSON extraction
    out8 = ask('請從以下句子擷取資訊並只輸出合法 JSON，鍵名必須是 name、city、count、price_twd：「工程師陳柏宇在新竹購買了 3 張顯示卡，每張價格為 24500 元。」')
    try:
        parsed8 = _extract_json(out8)
        ok8 = (
            parsed8.get("name") == "陳柏宇"
            and parsed8.get("city") == "新竹"
            and int(parsed8.get("count")) == 3
            and int(parsed8.get("price_twd")) == 24500
        )
        det8 = json.dumps(parsed8, ensure_ascii=False)
    except Exception as exc:
        ok8 = False
        det8 = f"JSON parse error: {exc} | raw={out8[:160]}"
    results.append({"id": 8, "category": "zh_json", "passed": ok8, "detail": det8})

    # 9. 4K Needle-in-a-haystack
    prompt9 = _build_4k_needle_prompt(bundle.tokenizer)
    out9 = ask(prompt9, max_tokens=64)
    ok9 = "TPE-9042-INKLING" in out9
    results.append({"id": 9, "category": "zh_4k_needle", "passed": ok9, "detail": out9.strip()[:120]})

    # 10. Traditional Chinese strict bullet list with zero Simplified Chinese
    out10 = ask("請嚴格使用繁體中文（台灣用語，不可出現任何簡體字），以剛好 3 點條列式（開頭用 1. / 2. / 3.）說明為何 KV Cache 能加速大型語言模型推論。")
    bullets = re.findall(r"(?m)^\s*[123]\.", out10)
    simp_hits = sorted(set(out10) & SIMPLIFIED_ONLY_CHARS)
    ok10 = len(bullets) == 3 and len(simp_hits) == 0
    results.append({
        "id": 10,
        "category": "zh_strict_bullets",
        "passed": ok10,
        "detail": f"bullets={len(bullets)} simp_hits={simp_hits} | text={out10[:120]}",
    })

    passed = sum(1 for r in results if r["passed"])
    payload = {
        "model_id": model_id,
        "score": f"{passed}/10",
        "passed": passed,
        "total": 10,
        "runtime": {
            "dense_bits": runtime.dense_bits,
            "head_bits": runtime.head_bits,
            "moe_top_k": runtime.moe_top_k,
            "moe_core_top_k": runtime.moe_core_top_k,
            "moe_pass3_top_k": runtime.moe_pass3_top_k,
            "moe_top_p": runtime.moe_top_p,
            "moe_min_k": runtime.moe_min_k,
            "varloop_mode": runtime.varloop_mode,
            "varloop_cos_thresh": runtime.varloop_cos_thresh,
            "varloop_pass3_k": runtime.varloop_pass3_k,
            "varloop_max_passes": runtime.varloop_max_passes,
            "draft_mode": draft_mode,
            "draft_head_bits": draft_head_bits if draft is not None else None,
            "block_size": block_size if draft is not None else None,
            "adaptive_draft": adaptive_draft if draft is not None else False,
        },
        "items": results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] #{r['id']:02d} {r['category']:18s} | {r['detail'][:100]}")
    print(f"\nAccuracy Score: {passed}/10" + (f" (saved to {out_path})" if out_path else ""))
    return payload


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL_REPO
    run_accuracy_eval(model_id=model)
