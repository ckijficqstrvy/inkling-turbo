# SPDX-License-Identifier: Apache-2.0
"""Build strictly decontaminated Stage 2 Draft v4 bilingual + thinking + agent trajectories on Colab.

Produces ``trajectories_train.jsonl`` (and optional ``trajectories_val.jsonl``) with exact
``thinkingmachines/Inkling-2-Mini`` chat template token IDs, ready for Stage 2 ``--stage extract``
and Stage 3 ``--stage train`` (4-bit QAT + Scheduled Sampling + Dense Multi-Anchor).

Strictly excludes all 10-item & 30-item benchmark signatures and Simplified-only CJK characters
on zh-TW samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import jinja2  # noqa: E402
from datasets import load_dataset  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from prepare_dflash2_dataset import (  # noqa: E402
    SIMPLIFIED_ONLY_CHARS,
    _BENCHMARK_SIGNATURES,
    _SIMPLIFIED_MARKER_RE,
)

MODEL_ROLE_PREFIX = "<|message_model|><|content_text|>"
MODEL_ROLE_OPEN = "<|message_model|>"
END_MSG = "<|end_message|>"
CONTENT_THINK = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
_GEN_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")
_THINK_RE = re.compile(r"<think>(.*?)</think>\s*(.*)", flags=re.DOTALL)

ZHTW_SYSTEM_PROMPT = (
    "你是專業、精準且高效率的繁體中文 AI 助理。"
    "請一律使用道地的台灣繁體中文（正體中文）與台灣常用技術術語回覆，絕不使用簡體字。"
)


def _is_contaminated(text: str) -> bool:
    low = text.lower()
    return any(sig in low for sig in _BENCHMARK_SIGNATURES)


def _has_simplified(text: str) -> bool:
    if _SIMPLIFIED_MARKER_RE.search(text):
        return True
    return any(ch in SIMPLIFIED_ONLY_CHARS for ch in text)


def _compile_template(chat_template: str) -> jinja2.Template:
    env = jinja2.Environment(autoescape=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    return env.from_string(_GEN_TAG_RE.sub("", chat_template))


def _render_pair(
    tmpl: jinja2.Template,
    tokenizer: Tokenizer,
    *,
    prompt: str,
    answer: str,
    thinking: str = "",
    reasoning_effort: str = "none",
    system_prompt: Optional[str] = None,
    max_prompt_tokens: int = 512,
    max_comp_tokens: int = 640,
) -> Optional[tuple[list[int], list[int], bool]]:
    msgs: list[dict[str, Any]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})

    eff = reasoning_effort.strip().lower()
    rendered = tmpl.render(messages=msgs, reasoning_effort=eff, tools=None)
    if eff == "none":
        p_txt = rendered + MODEL_ROLE_PREFIX
        c_txt = answer.strip() + END_MSG
        has_think = False
    else:
        p_txt = rendered + MODEL_ROLE_OPEN
        if thinking.strip():
            c_txt = f"{CONTENT_THINK}{thinking.strip()}{END_MSG}{MODEL_ROLE_OPEN}{CONTENT_TEXT}{answer.strip()}{END_MSG}"
            has_think = True
        else:
            c_txt = f"{CONTENT_TEXT}{answer.strip()}{END_MSG}"
            has_think = False

    p_ids = tokenizer.encode(p_txt, add_special_tokens=False).ids
    c_ids = tokenizer.encode(c_txt, add_special_tokens=False).ids
    if len(p_ids) < 12 or len(p_ids) > max_prompt_tokens:
        return None
    if len(c_ids) < 24:
        return None
    if len(c_ids) > max_comp_tokens:
        c_ids = c_ids[:max_comp_tokens]
    return p_ids, c_ids, has_think


def _build_synthetic_zhtw_agent_json(rng: random.Random, count: int) -> list[dict[str, Any]]:
    """Create diverse Taiwan zh-TW structured JSON & Agent analysis trajectories."""
    services = ["閘道排程器", "快取管理員", "資料庫連線池", "推論引擎", "權重載入器", "權限驗證模組", "串流代理伺服器"]
    cities = ["台北", "新竹", "台中", "台南", "高雄", "桃園", "板橋", "內湖"]
    names = ["陳冠宇", "林怡君", "張哲瑋", "黃詩涵", "吳宗翰", "劉雅婷", "蔡承恩", "楊佩珊"]
    statuses = ["正常", "警告", "高負載", "已恢復", "待檢修"]
    out: list[dict[str, Any]] = []
    for i in range(count):
        svc = rng.choice(services)
        city = rng.choice(cities)
        owner = rng.choice(names)
        st = rng.choice(statuses)
        lat = rng.randint(12, 480)
        qps = rng.randint(15, 320)
        err = round(rng.uniform(0.0, 1.8), 2)
        req_id = f"OPS-{2026}-{1000 + i}"
        if i % 2 == 0:
            prompt = (
                f"請將以下系統觀測紀錄整理成合法 JSON（鍵名包含 ticket_id、region、owner、service、status、"
                f"latency_ms、qps、error_rate_pct、summary），只輸出 JSON：\n"
                f"工單 {req_id}，{city}機房由{owner}負責的{svc}目前狀態為「{st}」，"
                f"平均延遲 {lat} ms，每秒請求數 {qps}，錯誤率 {err}%。"
            )
            obj = {
                "ticket_id": req_id,
                "region": city,
                "owner": owner,
                "service": svc,
                "status": st,
                "latency_ms": lat,
                "qps": qps,
                "error_rate_pct": err,
                "summary": f"{city}機房{svc}狀態為{st}，延遲 {lat} ms、錯誤率 {err}%。",
            }
            answer = json.dumps(obj, ensure_ascii=False, indent=2)
            thinking = ""
            eff = "none"
        else:
            prompt = (
                f"你是資深 SRE 代理。工單 {req_id} 回報：{city}機房的{svc}（負責人：{owner}）目前狀態為「{st}」，"
                f"p95 延遲 {lat} ms、吞吐 {qps} req/s、錯誤率 {err}%。"
                f"請先簡短評估風險，再給出 3 個具體排查步驟。"
            )
            thinking = (
                f"先核對關鍵指標：服務為{svc}（{city}機房，負責人{owner}），狀態為{st}，"
                f"延遲 {lat} ms、QPS {qps}、錯誤率 {err}%。需依延遲與錯誤率高低決定優先排查連線池、快取命中率與日誌。"
            )
            answer = (
                f"風險評估：工單 {req_id}（{city}機房／{svc}）目前狀態為「{st}」，"
                f"延遲 {lat} ms 且錯誤率 {err}%，建議立即由 {owner} 追蹤。\n\n"
                f"1. 檢查 {svc} 最近 15 分鐘的錯誤日誌與逾時堆疊，確認是否集中在特定上游節點。\n"
                f"2. 觀測目前 {qps} req/s 負載下的記憶體與排隊深度，確認快取命中率是否下滑。\n"
                f"3. 若錯誤率持續高於 1.0%，先啟動降載限流並保留現場快照供後續根因分析。"
            )
            eff = "low"
        out.append({
            "domain": "zh_tw_json",
            "source": "synthetic_zhtw_agent",
            "prompt": prompt,
            "answer": answer,
            "thinking": thinking,
            "reasoning_effort": eff,
            "temperature": 0.0 if eff == "none" else 0.7,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 2 Draft v4 bilingual + thinking trajectories")
    parser.add_argument("--teacher-repo", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-train", type=int, default=1600)
    parser.add_argument("--target-val", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    tmpl_path = Path(hf_hub_download(args.teacher_repo, "chat_template.jinja"))
    tok_path = Path(hf_hub_download(args.teacher_repo, "tokenizer.json"))
    tmpl = _compile_template(tmpl_path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(tok_path))

    # Balanced target mix:
    # ~35% zh-TW Thinking (tw-reasoning-instruct-50k)
    # ~30% zh-TW General/Tech (tw-instruct-500k + twllm-data)
    # ~10% zh-TW Agent/JSON (synthetic structured + reasoning)
    # ~15% Code (Magicoder-Evol-Instruct-110K)
    # ~10% Math (MetaMathQA)
    tot = args.target_train + args.target_val
    quotas = {
        "zh_think": int(tot * 0.35),
        "zh_general": int(tot * 0.30),
        "zh_agent": int(tot * 0.10),
        "code": int(tot * 0.15),
        "math": tot - int(tot * 0.35) - int(tot * 0.30) - int(tot * 0.10) - int(tot * 0.15),
    }
    print(f"[prepare_v4] Target total={tot} | quotas={quotas}", flush=True)

    seen_hashes: set[str] = set()
    raw_items: list[dict[str, Any]] = []

    def _add(item: dict[str, Any]) -> bool:
        p = item["prompt"].strip()
        a = item["answer"].strip()
        th = item.get("thinking", "").strip()
        if len(p) < 8 or len(a) < 20:
            return False
        full = p + "\n" + th + "\n" + a
        if _is_contaminated(full):
            return False
        if item["domain"].startswith("zh_tw") and _has_simplified(full):
            return False
        h = hashlib.blake2b(p[:256].encode("utf-8"), digest_size=12).hexdigest()
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        raw_items.append(item)
        return True

    # 1. Taiwan Reasoning (Thinking mode!)
    print("[prepare_v4] Loading twinkle-ai/tw-reasoning-instruct-50k ...", flush=True)
    added = 0
    try:
        ds = load_dataset("twinkle-ai/tw-reasoning-instruct-50k", split="train", streaming=True)
        for row in ds:
            if added >= quotas["zh_think"]:
                break
            convs = row.get("conversations") or row.get("messages")
            if isinstance(convs, list) and len(convs) >= 2:
                u_msg = next((m for m in convs if str(m.get("from") or m.get("role") or "").lower() in ("human", "user")), convs[0])
                a_msg = next((m for m in convs if str(m.get("from") or m.get("role") or "").lower() in ("gpt", "assistant", "model")), convs[-1])
                p = str(u_msg.get("value") or u_msg.get("content") or "").strip()
                resp = str(a_msg.get("value") or a_msg.get("content") or "").strip()
            else:
                p = str(row.get("instruction") or row.get("prompt") or row.get("question") or "").strip()
                inp = str(row.get("input") or "").strip()
                if inp:
                    p = f"{p}\n{inp}" if p else inp
                resp = str(row.get("output") or row.get("response") or row.get("answer") or "").strip()
            think = str(row.get("think") or row.get("reasoning") or row.get("thought") or row.get("thinking") or "").strip()
            m = _THINK_RE.match(resp)
            if m:
                think = m.group(1).strip()
                resp = m.group(2).strip()
            if not think or len(think) < 30 or len(resp) < 20:
                continue
            eff = "low" if len(think) < 320 else "medium"
            if _add({
                "domain": "zh_tw_think",
                "source": "tw-reasoning-instruct-50k",
                "prompt": p,
                "answer": resp,
                "thinking": think,
                "reasoning_effort": eff,
                "temperature": 0.7,
            }):
                added += 1
    except Exception as exc:
        print(f"  [warn] tw-reasoning-instruct-50k failed: {exc}", flush=True)
    print(f"  -> zh_think collected: {added}", flush=True)

    # 2. Taiwan General Instruct (tw-instruct-500k)
    print("[prepare_v4] Loading lianghsun/tw-instruct-500k ...", flush=True)
    added_g = 0
    try:
        ds = load_dataset("lianghsun/tw-instruct-500k", split="train", streaming=True)
        for row in ds:
            if added_g >= quotas["zh_general"]:
                break
            convs = row.get("conversations") or row.get("messages")
            if isinstance(convs, list) and len(convs) >= 2:
                p = str(convs[0].get("value") or convs[0].get("content") or "").strip()
                a = str(convs[1].get("value") or convs[1].get("content") or "").strip()
            else:
                p = str(row.get("instruction") or row.get("prompt") or "").strip()
                a = str(row.get("output") or row.get("response") or "").strip()
            if _add({
                "domain": "zh_tw",
                "source": "tw-instruct-500k",
                "prompt": p,
                "answer": a,
                "thinking": "",
                "reasoning_effort": "none",
                "temperature": 0.7 if (added_g % 2 == 0) else 0.0,
            }):
                added_g += 1
    except Exception as exc:
        print(f"  [warn] tw-instruct-500k failed: {exc}", flush=True)
    print(f"  -> zh_general collected: {added_g}", flush=True)

    # 3. Synthetic zh-TW Agent / JSON
    added_a = 0
    for item in _build_synthetic_zhtw_agent_json(rng, quotas["zh_agent"] * 2):
        if added_a >= quotas["zh_agent"]:
            break
        if _add(item):
            added_a += 1
    print(f"  -> zh_agent collected: {added_a}", flush=True)

    # 4. Code (Magicoder)
    print("[prepare_v4] Loading ise-uiuc/Magicoder-Evol-Instruct-110K ...", flush=True)
    added_c = 0
    try:
        ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train", streaming=True)
        for row in ds:
            if added_c >= quotas["code"]:
                break
            p = str(row.get("instruction") or "").strip()
            a = str(row.get("response") or "").strip()
            if _add({
                "domain": "code",
                "source": "Magicoder-Evol-Instruct-110K",
                "prompt": p,
                "answer": a,
                "thinking": "",
                "reasoning_effort": "none",
                "temperature": 0.0,
            }):
                added_c += 1
    except Exception as exc:
        print(f"  [warn] Magicoder failed: {exc}", flush=True)
    print(f"  -> code collected: {added_c}", flush=True)

    # 5. Math (MetaMathQA)
    print("[prepare_v4] Loading meta-math/MetaMathQA ...", flush=True)
    added_m = 0
    try:
        ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        for row in ds:
            if added_m >= quotas["math"]:
                break
            p = str(row.get("query") or "").strip()
            a = str(row.get("response") or "").strip()
            if _add({
                "domain": "math",
                "source": "MetaMathQA",
                "prompt": p,
                "answer": a,
                "thinking": "",
                "reasoning_effort": "none",
                "temperature": 0.0,
            }):
                added_m += 1
    except Exception as exc:
        print(f"  [warn] MetaMathQA failed: {exc}", flush=True)
    print(f"  -> math collected: {added_m}", flush=True)

    rng.shuffle(raw_items)
    encoded: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        sys_p = ZHTW_SYSTEM_PROMPT if (item["domain"].startswith("zh_tw") and rng.random() < 0.45) else None
        pair = _render_pair(
            tmpl,
            tokenizer,
            prompt=item["prompt"],
            answer=item["answer"],
            thinking=item.get("thinking", ""),
            reasoning_effort=item["reasoning_effort"],
            system_prompt=sys_p,
        )
        if pair is None:
            continue
        p_ids, c_ids, has_think = pair
        encoded.append({
            "id": idx,
            "domain": item["domain"],
            "source": item["source"],
            "temperature": item["temperature"],
            "reasoning_effort": item["reasoning_effort"],
            "has_thought": has_think,
            "prompt_ids": p_ids,
            "completion_ids": c_ids,
        })

    val_n = min(args.target_val, max(20, len(encoded) // 12))
    val_rows = encoded[:val_n]
    train_rows = encoded[val_n:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("trajectories_train.jsonl", train_rows), ("trajectories_val.jsonl", val_rows)):
        p = args.out_dir / name
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot_toks = sum(len(r["prompt_ids"]) + len(r["completion_ids"]) for r in train_rows)
    print(
        f"[prepare_v4] DONE -> train={len(train_rows)} ({tot_toks/1e6:.2f}M toks), "
        f"val={len(val_rows)} saved to {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
