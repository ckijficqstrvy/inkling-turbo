# SPDX-License-Identifier: Apache-2.0
"""Download, clean, decontaminate, and build balanced zh-TW + replay prompt pools for DFlash 2 Colab fine-tuning."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import hf_hub_download  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "dflash2_zhtw"

# Genuinely Simplified-only CJK characters (matching benchmarks/accuracy_eval.py)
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

_SIMPLIFIED_MARKER_RE = re.compile(r"简体|簡體中文|simplified\s+chinese", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

# Benchmark & eval prompt signatures to exclude from both train & val splits
_BENCHMARK_SIGNATURES = (
    # Original 10-item eval & 5-scenario bench
    "mixture of experts（moe）模型在 apple silicon",
    "thread-safe lru cache using ordereddict",
    "a bag has 5 red balls and 3 blue balls",
    "台北總公司於2026年12月採購了8台搭載m5晶片",
    "ink-m5-90t",
    "小明買了 3 本筆記本和 2 枝筆共花 170 元",
    "5 red marbles and 3 blue marbles",
    "2x + 3y = 19 and 5x - y = 5",
    "write a python class `lrucache`",
    "merge_intervals(intervals",
    "search_range(nums: list[int], target: int)",
    "coin_change(coins: list[int], amount: int)",
    "工程師陳柏宇在新竹購買了 3 張顯示卡",
    "tpe-9042-inkling",
    "為何 kv cache 能加速大型語言模型推論",
    # Extended 30-item multi-tier accuracy suite (benchmarks/accuracy_eval_extended.py)
    "一個農場裡有雞和兔共 35 隻",
    "求滿足以下同餘方程組的最小正整數",
    "5 名男生和 3 名女生排成一列",
    "持續投擲一枚公正硬幣，直到連續出現兩次正面",
    "x^3 - 6x^2 + 9x + 2",
    "search_rotated(nums: list[int], target: int)",
    "lis_length(nums: list[int])",
    "find_order(num_courses: int, prerequisites",
    "edit_distance(a: str, b: str)",
    "一支球拍和一顆球總共賣 110 元",
    "我們兩個人當中至少有一個是無賴",
    "12 枚外觀完全相同的硬幣，其中恰好有 1 枚是假幣",
    "某疾病的族群盛行率為 1%",
    "台北總公司負責人林志明採購了 8 台筆電",
    "inc-2026-884",
    "alpha-7",
    "153 gb/s",
)

VALID_REASONING_EFFORTS = ("none", "low", "medium")
DEFAULT_THINKING_MIX = "none:0.40,low:0.40,medium:0.20"


def parse_thinking_mix(spec: str) -> list[tuple[str, float]]:
    """Parse e.g. 'none:0.40,low:0.40,medium:0.20' into normalized (effort, weight) pairs."""
    pairs: list[tuple[str, float]] = []
    for raw in spec.split(","):
        part = raw.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid --thinking-mix entry {part!r}; expected '<effort>:<weight>'")
        effort, w_str = part.split(":", 1)
        effort = effort.strip().lower()
        if effort not in VALID_REASONING_EFFORTS:
            raise ValueError(f"Unsupported reasoning_effort {effort!r}; expected one of {VALID_REASONING_EFFORTS}")
        w = float(w_str.strip())
        if w < 0.0:
            raise ValueError(f"Negative weight for {effort!r}: {w}")
        if w > 0.0:
            pairs.append((effort, w))
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        raise ValueError(f"--thinking-mix must have positive total weight, got {spec!r}")
    return [(e, w / total) for e, w in pairs]


def _assign_reasoning_efforts(
    records: list[dict[str, Any]],
    mix: list[tuple[str, float]],
    rng: random.Random,
) -> None:
    """Assign stratified reasoning_effort labels matching `mix` across `records` in-place."""
    n = len(records)
    if n == 0:
        return
    if len(mix) == 1:
        only = mix[0][0]
        for rec in records:
            rec["reasoning_effort"] = only
        return

    counts: list[tuple[str, int]] = []
    assigned = 0
    for idx, (effort, weight) in enumerate(mix):
        if idx == len(mix) - 1:
            cnt = max(0, n - assigned)
        else:
            cnt = int(round(n * weight))
            cnt = min(cnt, n - assigned)
        counts.append((effort, cnt))
        assigned += cnt

    labels: list[str] = []
    for effort, cnt in counts:
        labels.extend([effort] * cnt)
    rng.shuffle(labels)
    for rec, effort in zip(records, labels):
        rec["reasoning_effort"] = effort


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def text_fingerprint(text: str) -> str:
    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(text)


def has_simplified_only(text: str) -> bool:
    return any(ch in SIMPLIFIED_ONLY_CHARS for ch in text)


def is_contaminated(text: str) -> bool:
    norm = normalize_text(text)
    return any(sig in norm for sig in _BENCHMARK_SIGNATURES)


def is_valid_prompt(text: str, domain: str, *, min_chars: int = 12, max_chars: int = 4200) -> bool:
    if not isinstance(text, str):
        return False
    s = text.strip()
    if len(s) < min_chars or len(s) > max_chars:
        return False
    if is_contaminated(s):
        return False
    if domain.startswith("zh_tw"):
        if cjk_ratio(s) < 0.25:
            return False
        if has_simplified_only(s) or _SIMPLIFIED_MARKER_RE.search(s):
            return False
    return True


def _extract_first_user_turn(convs: Any) -> Optional[str]:
    if not isinstance(convs, list) or not convs:
        return None
    first = convs[0]
    if not isinstance(first, dict):
        return None
    role = str(first.get("role") or first.get("from") or "").lower()
    if role == "system" and len(convs) > 1 and isinstance(convs[1], dict):
        first = convs[1]
        role = str(first.get("role") or first.get("from") or "").lower()
    if role not in ("user", "human", ""):
        return None
    val = first.get("content") if "content" in first else first.get("value")
    return val.strip() if isinstance(val, str) else None


def _read_parquet_rows(repo_id: str, filename: str, columns: list[str]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    path = hf_hub_download(repo_id, filename, repo_type="dataset")
    table = pq.read_table(path, columns=columns)
    return table.to_pylist()


def _sample_jsonl_or_json_lines(
    repo_id: str, filename: str, n_keep: int, rng: random.Random, extract_fn
) -> list[str]:
    path = Path(hf_hub_download(repo_id, filename, repo_type="dataset"))
    if filename.endswith(".json") and not filename.endswith(".jsonl"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        rng.shuffle(raw)
        out: list[str] = []
        for row in raw:
            p = extract_fn(row)
            if p:
                out.append(p)
                if len(out) >= n_keep:
                    break
        return out

    # Reservoir sample JSONL stream to keep memory tiny even on 500k+ line files
    reservoir: list[str] = []
    seen = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            p = extract_fn(row)
            if not p:
                continue
            seen += 1
            if len(reservoir) < n_keep:
                reservoir.append(p)
            else:
                j = rng.randint(0, seen - 1)
                if j < n_keep:
                    reservoir[j] = p
    rng.shuffle(reservoir)
    return reservoir


def _build_synthetic_zhtw_json_prompts(count: int, seed: int = 2026) -> list[str]:
    """Generate diverse Taiwan zh-TW structured JSON extraction prompts strictly disjoint from benchmarks."""
    rng = random.Random(seed)
    cities = ["新北市", "桃園市", "臺中市", "臺南市", "高雄市", "基隆市", "嘉義市", "彰化縣", "花蓮縣", "宜蘭縣"]
    names = ["張家豪", "陳怡君", "林宗憲", "黃雅婷", "吳承翰", "蔡佩珊", "劉冠宇", "鄭婉如", "許哲瑋", "楊舒涵"]
    roles = [
        ("logistics", ["carrier", "tracking_no", "origin", "destination", "weight_kg"], "{name}透過{org}寄出編號 {code} 包裹，從{c1}運往{c2}，實測重量 {num1}.{num2} 公斤。"),
        ("clinic", ["hospital", "physician", "department", "copay_twd", "visit_month"], "{name}醫師{month}月於{c1}市立聯合診所{org}門診值班，病患部分負擔為新台幣 {price} 元。"),
        ("cloud", ["service", "region", "vcpu", "memory_gb", "uptime_pct"], "微服務 {code} 部署於 {org} 之 {c1} 機房，配置 {num1} 核心與 {num2} GB 記憶體，本月可用率為 99.{dec}%。"),
        ("order", ["buyer", "branch", "item", "units", "total_twd"], "{c1}門市採購員{name}向{org}訂購 {num1} 組{code}工業感測器，含稅總額新台幣 {price} 元。"),
    ]
    orgs = ["黑貓宅急便", "嘉里大榮", "新竹物流", "心臟內科", "骨科復健", "雲端邊緣節點", "亞太電信機房", "研華智能系統", "台達工業自動化"]
    prompts: list[str] = []
    for i in range(count):
        _, keys, tmpl = roles[i % len(roles)]
        text = tmpl.format(
            name=rng.choice(names),
            org=rng.choice(orgs),
            code=f"TW-{1000 + i * 7}-{chr(65 + (i % 26))}",
            c1=rng.choice(cities),
            c2=rng.choice(cities),
            num1=rng.randint(2, 64),
            num2=rng.randint(8, 128),
            month=rng.randint(1, 12),
            price=rng.randint(350, 95000),
            dec=rng.randint(80, 99),
        )
        key_str = ", ".join(keys)
        prompts.append(
            f'Extract the fields into strict JSON only (no markdown fences). Keys: {key_str}. Text: "{text}"'
        )
    return prompts


def _add_unique(
    candidates: Iterable[str],
    *,
    target_n: int,
    domain: str,
    source: str,
    seen_fps: set[str],
    dest: list[dict[str, Any]],
    rng: random.Random,
) -> int:
    added = 0
    for p in candidates:
        if added >= target_n:
            break
        if not is_valid_prompt(p, domain):
            continue
        fp = text_fingerprint(p)
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        if domain == "zh_tw":
            temp = 1.0 if rng.random() < 0.5 else 0.6
        elif domain == "code":
            temp = 0.2
        else:
            temp = 0.0
        dest.append(
            {
                "id": -1,
                "domain": domain,
                "source": source,
                "prompt": p.strip(),
                "temperature": temp,
            }
        )
        added += 1
    return added


def prepare_dataset(
    out_dir: Path = DEFAULT_OUT_DIR,
    train_target: int = 25000,
    val_target: int = 500,
    seed: int = 20261205,
    thinking_mix: str = DEFAULT_THINKING_MIX,
) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    mix = parse_thinking_mix(thinking_mix)
    rng = random.Random(seed)
    scale = train_target / 25000.0
    vscale = val_target / 500.0

    def _sc(n: int) -> int:
        return max(1, int(round(n * scale)))

    def _vc(n: int) -> int:
        return max(1, int(round(n * vscale)))

    print("Loading & cleaning open-source datasets from Hugging Face...", flush=True)

    # 1. CohereLabs/aya_dataset (Traditional Chinese) -> prioritize for clean human val split
    aya_prompts: list[str] = []
    for split_file in ("data/test-00000-of-00001.parquet", "data/train-00000-of-00001.parquet"):
        for r in _read_parquet_rows("CohereLabs/aya_dataset", split_file, ["inputs", "language"]):
            if r.get("language") == "Traditional Chinese" and r.get("inputs"):
                aya_prompts.append(r["inputs"].strip())
    rng.shuffle(aya_prompts)

    # 2. yentinglin/twllm-data
    twllm_rows = _read_parquet_rows(
        "yentinglin/twllm-data",
        "20250216/train-00000-of-00001-5fcf805680823132.parquet",
        ["conversations"],
    )
    twllm_prompts = [p for r in twllm_rows if (p := _extract_first_user_turn(r.get("conversations")))]
    rng.shuffle(twllm_prompts)

    # 3. twinkle-ai/tw-reasoning-instruct-50k (prompts only, avoid leaking long CoT tags)
    twr_rows = _read_parquet_rows(
        "twinkle-ai/tw-reasoning-instruct-50k", "data/datasets.parquet", ["input"]
    )
    twr_prompts = [r["input"].strip() for r in twr_rows if isinstance(r.get("input"), str)]
    rng.shuffle(twr_prompts)

    # 4. MediaTek-Research/T-RAG
    trag_rows = _read_parquet_rows(
        "MediaTek-Research/T-RAG", "test-00000-of-00001.parquet", ["context", "question"]
    )
    trag_prompts = [
        f"請根據以下文件內容，簡潔準確地以繁體中文回答問題。\n\n{r['context'].strip()[:3200]}\n\n問題：{r['question'].strip()}"
        for r in trag_rows
        if isinstance(r.get("context"), str) and isinstance(r.get("question"), str)
    ]
    rng.shuffle(trag_prompts)

    # 5. lianghsun/tw-instruct-500k (stream reservoir sample with comfortable headroom after zh-TW filtering)
    def _extract_twinst(row: dict[str, Any]) -> Optional[str]:
        p = _extract_first_user_turn(row.get("conversations"))
        if p:
            return p
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        if inst and inp:
            return f"{inst}\n\n{inp}"
        return inst or inp or None

    tw500_prompts = _sample_jsonl_or_json_lines(
        "lianghsun/tw-instruct-500k",
        "sample_500k.jsonl",
        max(1000, _sc(18000)),
        rng,
        _extract_twinst,
    )

    # 6. ise-uiuc/Magicoder-Evol-Instruct-110K (Code replay)
    code_prompts = _sample_jsonl_or_json_lines(
        "ise-uiuc/Magicoder-Evol-Instruct-110K",
        "data-evol_instruct-decontaminated.jsonl",
        max(300, _sc(5500)),
        rng,
        lambda r: str(r.get("instruction") or "").strip() or None,
    )

    # 7. meta-math/MetaMathQA (Math replay)
    math_prompts = _sample_jsonl_or_json_lines(
        "meta-math/MetaMathQA",
        "MetaMathQA-395K.json",
        max(300, _sc(3500)),
        rng,
        lambda r: str(r.get("query") or "").strip() or None,
    )

    # 8. Synthetic zh-TW structured JSON extraction
    json_prompts = _build_synthetic_zhtw_json_prompts(max(50, _sc(700) + _vc(40)), seed=seed)
    rng.shuffle(json_prompts)

    seen_fps: set[str] = set()
    val_records: list[dict[str, Any]] = []
    train_records: list[dict[str, Any]] = []

    # Populate disjoint validation split FIRST
    aya_val_target = min(len(aya_prompts), _vc(120))
    _add_unique(aya_prompts[:aya_val_target], target_n=aya_val_target, domain="zh_tw", source="CohereLabs/aya_dataset", seen_fps=seen_fps, dest=val_records, rng=rng)
    _add_unique(twllm_prompts[:250], target_n=_vc(100), domain="zh_tw", source="yentinglin/twllm-data", seen_fps=seen_fps, dest=val_records, rng=rng)
    _add_unique(tw500_prompts[:300], target_n=_vc(100), domain="zh_tw", source="lianghsun/tw-instruct-500k", seen_fps=seen_fps, dest=val_records, rng=rng)
    _add_unique(twr_prompts[:150], target_n=_vc(50), domain="zh_tw", source="twinkle-ai/tw-reasoning-instruct-50k", seen_fps=seen_fps, dest=val_records, rng=rng)
    _add_unique(trag_prompts[:100], target_n=_vc(30), domain="zh_tw_rag", source="MediaTek-Research/T-RAG", seen_fps=seen_fps, dest=val_records, rng=rng)
    _add_unique(code_prompts[:200], target_n=_vc(60), domain="code", source="ise-uiuc/Magicoder-Evol-Instruct-110K", seen_fps=seen_fps, dest=val_records, rng=rng)
    _add_unique(math_prompts[:150], target_n=_vc(30), domain="math", source="meta-math/MetaMathQA", seen_fps=seen_fps, dest=val_records, rng=rng)
    _add_unique(json_prompts[:50], target_n=_vc(20), domain="json", source="synthetic_zhtw_json", seen_fps=seen_fps, dest=val_records, rng=rng)
    if len(val_records) > val_target:
        rng.shuffle(val_records)
        val_records = val_records[:val_target]

    # Populate train split (~70% zh-TW, ~30% code/math/json replay)
    _add_unique(aya_prompts[aya_val_target:], target_n=len(aya_prompts), domain="zh_tw", source="CohereLabs/aya_dataset", seen_fps=seen_fps, dest=train_records, rng=rng)
    _add_unique(twllm_prompts[250:], target_n=_sc(6500), domain="zh_tw", source="yentinglin/twllm-data", seen_fps=seen_fps, dest=train_records, rng=rng)
    _add_unique(twr_prompts[150:], target_n=_sc(3000), domain="zh_tw", source="twinkle-ai/tw-reasoning-instruct-50k", seen_fps=seen_fps, dest=train_records, rng=rng)
    _add_unique(trag_prompts[100:], target_n=_sc(500), domain="zh_tw_rag", source="MediaTek-Research/T-RAG", seen_fps=seen_fps, dest=train_records, rng=rng)
    _add_unique(code_prompts[200:], target_n=_sc(4500), domain="code", source="ise-uiuc/Magicoder-Evol-Instruct-110K", seen_fps=seen_fps, dest=train_records, rng=rng)
    _add_unique(math_prompts[150:], target_n=_sc(2500), domain="math", source="meta-math/MetaMathQA", seen_fps=seen_fps, dest=train_records, rng=rng)
    _add_unique(json_prompts[50:], target_n=_sc(500), domain="json", source="synthetic_zhtw_json", seen_fps=seen_fps, dest=train_records, rng=rng)

    # Top up remaining train quota cleanly with lianghsun/tw-instruct-500k
    need_tw = max(0, train_target - len(train_records))
    _add_unique(tw500_prompts[300:], target_n=need_tw, domain="zh_tw", source="lianghsun/tw-instruct-500k", seen_fps=seen_fps, dest=train_records, rng=rng)

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    _assign_reasoning_efforts(train_records, mix, rng)
    _assign_reasoning_efforts(val_records, mix, rng)
    for i, rec in enumerate(train_records):
        rec["id"] = i
    for i, rec in enumerate(val_records):
        rec["id"] = i

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_prompts.jsonl"
    val_path = out_dir / "val_prompts.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for rec in val_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "train_count": len(train_records),
        "val_count": len(val_records),
        "thinking_mix": thinking_mix,
        "train_domains": dict(Counter(r["domain"] for r in train_records)),
        "train_reasoning_efforts": dict(Counter(r["reasoning_effort"] for r in train_records)),
        "train_sources": dict(Counter(r["source"] for r in train_records)),
        "val_domains": dict(Counter(r["domain"] for r in val_records)),
        "val_reasoning_efforts": dict(Counter(r["reasoning_effort"] for r in val_records)),
        "val_sources": dict(Counter(r["source"] for r in val_records)),
        "disjoint_check": len({text_fingerprint(r["prompt"]) for r in train_records} & {text_fingerprint(r["prompt"]) for r in val_records}) == 0,
    }
    stats_path = out_dir / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved dataset to {out_dir}:\n{json.dumps(stats, ensure_ascii=False, indent=2)}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean 25K zh-TW + replay prompts for Colab DFlash 2 fine-tuning")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-target", type=int, default=25000)
    parser.add_argument("--val-target", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument(
        "--thinking-mix",
        type=str,
        default=DEFAULT_THINKING_MIX,
        help="Stratified reasoning_effort ratios, e.g. 'none:0.40,low:0.40,medium:0.20' or 'none:1.0'",
    )
    args = parser.parse_args()
    prepare_dataset(
        out_dir=args.out_dir,
        train_target=args.train_target,
        val_target=args.val_target,
        seed=args.seed,
        thinking_mix=args.thinking_mix,
    )


if __name__ == "__main__":
    main()
