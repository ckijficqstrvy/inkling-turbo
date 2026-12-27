# SPDX-License-Identifier: Apache-2.0
"""Phase 3B Traditional Chinese + Bilingual DFlash 2 self-distillation (LoRA + BF16 merge)."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

from inkling_turbo.config import Inkling2Config, RuntimeConfig  # noqa: E402
from inkling_turbo.dflash2 import (  # noqa: E402
    DEFAULT_DFLASH2_REPO,
    DFlash2Config,
    DFlash2DraftModel,
    load_dflash2_draft,
    resolve_dflash2_dir,
)
from inkling_turbo.env import get_settings  # noqa: E402
from inkling_turbo.generate import generate, render_chat_prompt  # noqa: E402
from inkling_turbo.loader import (  # noqa: E402
    DEFAULT_MODEL_REPO,
    _apply_quantization_from_config,
    load_bundle,
    resolve_model_dir,
)
from inkling_turbo.speculative import speculative_generate  # noqa: E402


_SETTINGS = get_settings()
CACHE_DIR = REPO_ROOT / _SETTINGS.distill_cache_dir
DEFAULT_OUT_DIR = REPO_ROOT / _SETTINGS.distill_out_dir

# Strictly disjoint prompt bank (NO overlap with benchmarks/speed_bench.py or benchmarks/accuracy_eval.py).
ZHTW_PROMPTS: list[str] = [
    "請用繁體中文詳細說明 CoWoS 先進封裝與 HBM3E 高頻寬記憶體如何協同提升 AI 加速卡的推論吞吐量。",
    "請用繁體中文條列解析作業系統中虛擬記憶體分頁（Paging）、TLB 快取未命中與 Page Fault 的處理流程。",
    "請以繁體中文比較資料庫系統中 B+ Tree 與 LSM-Tree 兩種儲存引擎在隨機讀取與高併發寫入時的權衡。",
    "請用繁體中文詳述 Raft 分散式共識演算法中 Leader 選舉、Log Replication 與網路分區時的安全性保證。",
    "請以繁體中文分析 Apple Silicon 統一記憶體架構下 CPU 與 GPU 零拷貝傳輸對本地大語言模型部署的意義。",
    "請用繁體中文解釋 Transformer 架構中 Grouped-Query Attention 與 Rotary Position Embedding 的數學設計原理。",
    "請用繁體中文說明現代編譯器如何透過 SSA 形式進行死碼消除與迴圈不變式外提優化。",
    "請以繁體中文詳細介紹 TCP 擁塞控制中 Cubic 與 BBR 演算法的核心差異及適用網路環境。",
    "請用繁體中文解析金融風控系統如何設計低延遲特徵儲存架構與即時異常交易偵測管線。",
    "請以繁體中文說明半導體微影製程中 EUV 極紫外光光源產生原理與光罩缺陷檢測的技術挑戰。",
    "請用繁體中文詳細闡述生物化學中酵素別構調節機制與米氏動力學常數 Km 的生理意義。",
    "請以繁體中文介紹現代免疫療法中 CAR-T 細胞療法的製備流程、適應症與細胞激素釋放症候群處置。",
    "請用繁體中文分析台灣再生能源電網併網時儲能系統（BESS）在頻率調節與削峰填谷中的角色。",
    "請以繁體中文說明台北捷運無人駕駛通訊式列車控制系統（CBTC）如何確保安全車距與高準點率。",
    "請用繁體中文解釋量化投資中多因子選股模型的因子正交化、換手率懲罰與交易成本模型。",
    "請以繁體中文比較 Kafka 與 Pulsar 在訊息佇列儲存計算分離、分區重平衡與保留策略上的差異。",
    "請用繁體中文詳細解析 HTTPS/TLS 1.3 握手協議如何將往返延遲縮減至 1-RTT 並支援 0-RTT 會話恢復。",
    "請以繁體中文說明 Metal 與 Vulkan 圖形算子 API 中顯式命令緩衝區、資源屏障與非同步計算佇列的設計。",
    "請用繁體中文解析大型軟體團隊實施持續整合與金絲雀發布（Canary Release）時的自動化回滾指標設計。",
    "請以繁體中文介紹密碼學中零知識證明（ZK-SNARKs）的可信設置、多項式承諾與隱私驗證應用。",
    "請用繁體中文詳細說明鋰離子電池固態電解質相較於傳統液態電解液在安全性與能量密度上的突破。",
    "請以繁體中文分析氣象數值預報中資料同化（Data Assimilation）與系集預報對颱風路徑預測的影響。",
    "請用繁體中文解釋 Speculative Decoding（推測解碼）為何能在不改變目標模型輸出分佈的前提下加速生成。",
    "請以繁體中文說明微服務架構下斷路器模式、指數退避重試與冪等性鍵在防止雪崩效應中的配合。",
    "請用繁體中文詳細描述台灣中央山脈地形對東北季風降雨分佈與西南氣流豪雨形成的交互作用。",
    "請以繁體中文分析 ETF 指數化投資中追蹤誤差來源、配息再投入與資產配置再平衡的長期複利效應。",
    "請用繁體中文說明關聯式資料庫隔離級別（Read Committed 至 Serializable）與 MVCC 多版本併發控制的關係。",
    "請以繁體中文詳述光通訊矽光子共同封裝光學元件（CPO）如何解決資料中心機櫃間銅纜高速互連損耗。",
    "請以繁體中文介紹音響工程中空間聲學駐波成因、低頻陷阱配置與數位房間等化器校準流程。",
    "請用繁體中文解析冷鏈物流中溫溼度物聯網感測器佈建、異常預警與生鮮食品保鮮期預測模型。",
    "請以繁體中文說明航太複合材料碳纖維環氧樹脂層合板在抗疲勞強度與非破壞性超音波檢測的要點。",
    "請以繁體中文詳細解析現代瀏覽器排版引擎從 DOM 解析、CSSOM 建構、Render Tree 到合成層繪製的管線。",
    "請以繁體中文撰寫一份雲端服務重大事故復盤報告範本，包含時間軸、根因分析、五個為什麼與改善追蹤項。",
    "請以繁體中文撰寫給軟體新人的系統設計指南，聚焦容量估算、快取穿透防護與讀寫分離策略。",
    "請以繁體中文擬定一封正式商業合作提案信，介紹企業私有化知識庫檢索系統的資安與 ROI 優勢。",
    "請以繁體中文分析台灣中小企業導入數位轉型與 ERP 上雲時常見的組織阻力與分階段推動策略。",
    "請用繁體中文說明音訊編碼中心理聲學遮蔽效應與 MDCT 變換如何實現高壓縮比無感失真。",
    "請用繁體中文解析農業智慧溫室如何整合日照感測、滴灌控制與病蟲害影像辨識降低水肥浪費。",
    "請以繁體中文比較 PostgreSQL 與 DuckDB 在 OLTP 交易處理與 OLAP 欄式分析工作負載下的架構差異。",
    "請用繁體中文詳細解釋量化感知訓練（QAT）與訓練後量化（PTQ）在低位元神經網路中的誤差來源。",
    "請以繁體中文說明台灣高速鐵路防震預警系統如何利用早期 P 波感測在強震波抵達前啟動煞車。",
    "請用繁體中文介紹建築工程中隔震墊與阻尼器在高層結構耐震設計中的能量耗散原理。",
    "請以繁體中文詳細比較 Rust 所有權借用檢查器與 Go 垃圾回收器在系統延遲尾端分佈上的影響。",
    "請用繁體中文說明醫院急診檢傷分類系統五級標準的臨床評估指標與醫療資源調度原則。",
    "請以繁體中文閱讀並摘要重點：隨著生成式 AI 走向邊緣裝置，企業愈發重視資料不出內網的隱私保證與可控推論成本。透過量化壓縮與快取重用，消費級工作站已能流暢運行百億級參數專家模型，協助研發團隊即時完成程式碼審查、法務條文比對與製造良率根因檢索。請用三點歸納邊緣部署的核心商業價值。",
    "請以繁體中文整理以下產品規格成結構化條列：型號 Aurora-X9 工業閘道器支援雙埠 10GbE 光纖、寬溫操作範圍攝氏負二十至七十度、內建 TPM 2.0 硬體安全模組、支援 MQTT 與 OPC-UA 工業協定，並提供看門狗自動復位功能。",
    "請以繁體中文改寫下列工程公告，使其語氣清晰專業且易於非技術部門主管理解：因資料庫主節點磁碟陣列韌體升級並執行同步備援切換，今晚深夜十一點至翌日凌晨一點預計有約十五分鐘的唯讀維護視窗，期間報表匯出作業將自動排程延後。",
    "請以繁體中文比較台灣常見的三種電子發票串接架構，從簽章驗籤、斷線離線開立補傳與稽核日誌保存三面向說明。",
]

REPLAY_PROMPTS: list[str] = [
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with type annotations.",
    "Write a clean Python Trie class supporting insert, search, and starts_with methods.",
    "Write a Python function to detect cycles in a directed graph using three-color DFS.",
    "Write a Python generator that performs external k-way merge on multiple sorted iterables.",
    "Implement a Python fixed-window rate limiter class using collections.deque.",
    "Write a Python function computing Levenshtein edit distance between two strings with O(min(m, n)) space.",
    "Implement a union-find (Disjoint Set Union) class in Python with path compression and union by rank.",
    "Write a Python topological sort function using Kahn's BFS algorithm, raising ValueError on cycles.",
    "Write a TypeScript generic Result<T, E> utility with map, flatMap, and unwrapOr helpers.",
    "Write a Rust function that parses simple key=value lines into a HashMap while skipping comments.",
    "Solve step by step: How many distinct 5-card hands from a standard 52-card deck contain exactly three aces?",
    "Solve step by step: Find the determinant and inverse of the 2x2 matrix [[4, 7], [2, 6]].",
    "Solve step by step: Evaluate the definite integral of (3x^2 - 4x + 5) dx from x = 1 to x = 4.",
    "Solve step by step: A fair die is rolled 3 times. What is the exact probability that the sum equals 10?",
    "Solve step by step: Solve the recurrence a_n = 5*a_{n-1} - 6*a_{n-2} with a_0 = 2 and a_1 = 5.",
    "Solve step by step: Two trains 300 km apart travel toward each other at 65 km/h and 85 km/h. When do they meet and how far does the faster train travel?",
    'Extract strict JSON with keys carrier, tracking_no, weight_kg, destination, express: "黑貓宅急便於週三收件，託運單號 TN-884120，包裹重量 4.5 公斤，寄往高雄市左營區，急件配送。"',
    'Extract strict JSON with keys hospital, doctor, department, fee_twd, date: "林佳穎醫師於 2026-08-19 在台大醫院心臟內科門診看診，掛號與診察費共 480 元。"',
    'Extract strict JSON with keys warehouse, sku, stock, reorder_point, active: "桃園中壢倉目前在庫 SKU-9921-A 共 142 箱，低於安全庫存門檻 160 箱，狀態維持啟用中。"',
    'Extract strict JSON with keys server, region, cpu_cores, ram_gb, uptime_pct: "主機 api-prod-04 部署於 asia-east1 區域，配備 32 核心與 128 GB 記憶體，本月可用率為 99.98%。"',
    "Write a concise technical explanation of why FlashAttention reduces HBM bandwidth bottlenecks via SRAM tiling.",
    "Explain the difference between covariance and Pearson correlation with concrete numerical intuition.",
    "Write a Python class `RingBuffer` with fixed capacity supporting `append`, `to_list`, and `__len__`.",
    "Write a Python function `kth_largest(nums, k)` using quickselect or a min-heap in O(n log k) time.",
]


class LoRALinear(nn.Module):
    """Lightweight BF16 LoRA wrapper around a frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        out_dims, in_dims = base.weight.shape
        self.weight = base.weight.astype(mx.bfloat16)
        if "bias" in base:
            self.bias = base.bias.astype(mx.bfloat16)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        init_scale = 1.0 / math.sqrt(rank)
        self.lora_a = (
            mx.random.normal((in_dims, rank), dtype=mx.bfloat16) * init_scale
        )
        self.lora_b = mx.zeros((rank, out_dims), dtype=mx.bfloat16)
        self.freeze(keys=["weight", "bias"], recurse=False)

    def __call__(self, x: mx.array) -> mx.array:
        base_out = x @ self.weight.T
        if "bias" in self:
            base_out = base_out + self.bias
        lora_out = (x.astype(self.lora_a.dtype) @ self.lora_a) @ self.lora_b
        return base_out + (lora_out * self.scale).astype(base_out.dtype)

    def merge(self) -> nn.Linear:
        has_bias = "bias" in self
        out_dims, in_dims = self.weight.shape
        merged = nn.Linear(in_dims, out_dims, bias=has_bias)
        delta = (self.lora_a.astype(mx.float32) @ self.lora_b.astype(mx.float32)).T * self.scale
        merged.weight = (self.weight.astype(mx.float32) + delta).astype(mx.bfloat16)
        if has_bias:
            merged.bias = self.bias.astype(mx.bfloat16)
        return merged


def _build_split() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_items: list[dict[str, Any]] = []
    # Keep deterministic interleaved ordering so train/val both cover zh-TW and replay
    for i, p in enumerate(ZHTW_PROMPTS):
        all_items.append(
            {
                "id": len(all_items),
                "domain": "zh_tw",
                "prompt": p,
                "temperature": 0.7 if i % 2 == 1 else 0.0,
                "is_val": i >= len(ZHTW_PROMPTS) - 8,
            }
        )
    for i, p in enumerate(REPLAY_PROMPTS):
        all_items.append(
            {
                "id": len(all_items),
                "domain": "replay",
                "prompt": p,
                "temperature": 0.2 if i < 10 else 0.0,
                "is_val": i >= len(REPLAY_PROMPTS) - 4,
            }
        )
    train_items = [x for x in all_items if not x["is_val"]]
    val_items = [x for x in all_items if x["is_val"]]
    return train_items, val_items


def collect_trajectories(
    cache_dir: Path = CACHE_DIR,
    max_tokens: int = 160,
    top_k_teacher: int = 16,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_items, val_items = _build_split()
    all_items = train_items + val_items
    pending = [it for it in all_items if not (cache_dir / f"sample_{it['id']:03d}.safetensors").exists()]
    if not pending:
        print(f"All {len(all_items)} trajectories already cached in {cache_dir}.")
        return

    print(f"Stage 1 (--collect): gathering {len(pending)}/{len(all_items)} teacher trajectories...", flush=True)
    rt = RuntimeConfig(use_fused_kernels=True, dense_bits=4, head_bits=4, moe_top_k=5, moe_core_top_k=3)
    bundle = load_bundle(DEFAULT_MODEL_REPO, runtime=rt)
    draft, _, _ = load_dflash2_draft(DEFAULT_DFLASH2_REPO, draft_bits=4)
    target_layers = tuple(draft.config.target_layer_ids)

    t0 = time.perf_counter()
    for idx_pos, it in enumerate(all_items):
        out_file = cache_dir / f"sample_{it['id']:03d}.safetensors"
        if out_file.exists():
            continue
        mx.random.seed(2026 + it["id"])
        msgs = [{"role": "user", "content": it["prompt"]}]
        if it["domain"] == "replay" or it["temperature"] == 0.0:
            res = speculative_generate(
                bundle,
                draft,
                msgs,
                max_tokens=max_tokens,
                temperature=it["temperature"],
                reasoning_effort="none",
                block_size=8,
                adaptive_draft=True,
            )
        else:
            res = generate(
                bundle,
                msgs,
                max_tokens=max_tokens,
                temperature=it["temperature"],
                reasoning_effort="none",
            )

        prompt_text = render_chat_prompt(bundle.chat_template, msgs, reasoning_effort="none")
        prompt_ids = bundle.tokenizer.encode(prompt_text).ids
        full_ids = prompt_ids + res.token_ids
        if len(full_ids) < len(prompt_ids) + 12:
            continue

        # Capture full target_hidden & teacher top-16 logits along the generated suffix
        cap_cache = bundle.model.make_cache()
        x_full = mx.array([full_ids], dtype=mx.int32)
        normed, caps = bundle.model.model(
            x_full,
            cache=cap_cache,
            capture_layer_ids=target_layers,
            use_fused=bundle.model.runtime.use_fused_kernels,
            runtime=bundle.model.runtime,
        )
        p_len = len(prompt_ids)
        target_hidden = mx.concatenate(caps, axis=-1)[0].astype(mx.bfloat16)  # (T, 4*H)
        # Teacher logits predicting full_ids[p_len .. T-1] come from normalized states [p_len-1 .. T-2]
        gen_norm = normed[:, p_len - 1 : -1, :]
        gen_logits = bundle.model._logits_from_norm(gen_norm)[0]  # (G, V_unpad) fp32
        top_idx = mx.argpartition(-gen_logits, top_k_teacher - 1, axis=-1)[..., :top_k_teacher]
        top_val = mx.take_along_axis(gen_logits, top_idx, axis=-1)
        order = mx.argsort(-top_val, axis=-1)
        top_idx = mx.take_along_axis(top_idx, order, axis=-1).astype(mx.int32)
        top_val = mx.take_along_axis(top_val, order, axis=-1).astype(mx.float16)

        token_arr = mx.array(full_ids, dtype=mx.int32)
        meta_arr = mx.array([p_len, 1 if it["is_val"] else 0, 1 if it["domain"] == "zh_tw" else 0], dtype=mx.int32)
        mx.eval(token_arr, target_hidden, top_idx, top_val, meta_arr)
        mx.save_safetensors(
            str(out_file),
            {
                "token_ids": token_arr,
                "target_hidden": target_hidden,
                "top16_ids": top_idx,
                "top16_logits": top_val,
                "meta": meta_arr,
            },
        )
        del cap_cache, normed, caps, gen_logits
        if (idx_pos + 1) % 8 == 0:
            mx.clear_cache()
        print(
            f"  [collect {it['id']:02d}/{len(all_items)-1}] {it['domain']:6s} "
            f"p={p_len} g={len(res.token_ids)} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    del bundle, draft
    mx.clear_cache()


def _load_frozen_embed_and_head() -> tuple[Any, nn.RMSNorm, nn.Module, int]:
    """Load ONLY embed_tokens, embed_norm, and lm_head from target checkpoint (~1.4 GiB total)."""
    model_dir = resolve_model_dir(DEFAULT_MODEL_REPO)
    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = Inkling2Config.from_dict(raw_cfg)
    tc = cfg.text_config

    index_path = model_dir / "model.safetensors.index.json"
    want_prefixes = (
        "language_model.model.embed_tokens.",
        "language_model.model.embed_norm.",
        "language_model.lm_head.",
    )
    loaded: dict[str, mx.array] = {}
    if index_path.exists():
        wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({s for k, s in wmap.items() if k.startswith(want_prefixes)})
        for s in shards:
            for k, v in mx.load(str(model_dir / s)).items():
                if k.startswith(want_prefixes):
                    loaded[k] = v
    else:
        for f in sorted(model_dir.glob("model*.safetensors")):
            for k, v in mx.load(str(f)).items():
                if k.startswith(want_prefixes):
                    loaded[k] = v

    class _MiniHost(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(tc.vocab_size, tc.hidden_size)
            self.model.embed_norm = nn.RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)
            self.lm_head = nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)

    host = _MiniHost()
    q_cfg = cfg.quantization or cfg.quantization_config
    if q_cfg:
        _apply_quantization_from_config(host, q_cfg, set(loaded.keys()))
    clean = {k[len("language_model.") :]: v for k, v in loaded.items()}
    host.load_weights(list(clean.items()), strict=True)
    host.freeze()
    embed_scale = math.sqrt(tc.hidden_size)
    mx.eval(host.parameters())

    def embed_fn(ids: mx.array) -> mx.array:
        x = host.model.embed_tokens(ids) * embed_scale
        return host.model.embed_norm(x).astype(x.dtype)

    unpadded = int(tc.unpadded_vocab_size or tc.vocab_size)
    return embed_fn, host.model.embed_norm, host.lm_head, unpadded


def _attach_lora(draft: DFlash2DraftModel, rank: int = 16, alpha: float = 32.0) -> list[str]:
    draft.freeze()
    draft.fc = LoRALinear(draft.fc, rank=rank, alpha=alpha)
    for layer in draft.layers:
        attn = layer.self_attn
        attn.q_proj = LoRALinear(attn.q_proj, rank=rank, alpha=alpha)
        attn.k_proj = LoRALinear(attn.k_proj, rank=rank, alpha=alpha)
        attn.v_proj = LoRALinear(attn.v_proj, rank=rank, alpha=alpha)
        attn.o_proj = LoRALinear(attn.o_proj, rank=rank, alpha=alpha)
        mlp = layer.mlp
        mlp.gate_proj = LoRALinear(mlp.gate_proj, rank=rank, alpha=alpha)
        mlp.up_proj = LoRALinear(mlp.up_proj, rank=rank, alpha=alpha)
        mlp.down_proj = LoRALinear(mlp.down_proj, rank=rank, alpha=alpha)
    draft.candidate_selector.hidden_projection = LoRALinear(
        draft.candidate_selector.hidden_projection, rank=rank, alpha=alpha
    )
    trainable = [k for k, _ in tree_flatten(draft.trainable_parameters())]
    return trainable


def _merge_lora_and_save(
    draft: DFlash2DraftModel, base_dir: Path, out_dir: Path
) -> None:
    draft.fc = draft.fc.merge()
    for layer in draft.layers:
        attn = layer.self_attn
        attn.q_proj = attn.q_proj.merge()
        attn.k_proj = attn.k_proj.merge()
        attn.v_proj = attn.v_proj.merge()
        attn.o_proj = attn.o_proj.merge()
        mlp = layer.mlp
        mlp.gate_proj = mlp.gate_proj.merge()
        mlp.up_proj = mlp.up_proj.merge()
        mlp.down_proj = mlp.down_proj.merge()
    draft.candidate_selector.hidden_projection = draft.candidate_selector.hidden_projection.merge()

    orig_weights = mx.load(str(base_dir / "model.safetensors"))
    model_prefix = any(k.startswith("model.") for k in orig_weights)
    has_raw_cb = "candidate_selector.predecessor_codebook" in orig_weights or "model.candidate_selector.predecessor_codebook" in orig_weights
    draft.lm_head = None
    flat = dict(tree_flatten(draft.parameters()))
    out_weights: dict[str, mx.array] = {}
    for k, v in flat.items():
        if k.startswith("lm_head."):
            continue
        save_k = k
        if has_raw_cb and save_k.endswith(
            ("candidate_selector.predecessor_codebook.weight", "candidate_selector.successor_codebook.weight")
        ):
            save_k = save_k[: -len(".weight")]
        if model_prefix:
            save_k = f"model.{save_k}"
        out_weights[save_k] = v.astype(mx.bfloat16)

    mx.eval(*out_weights.values())
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "model.safetensors"), out_weights)
    shutil.copy2(base_dir / "config.json", out_dir / "config.json")
    print(f"Saved merged BF16 distilled DFlash 2 checkpoint to {out_dir}")


def train_dflash2(
    cache_dir: Path = CACHE_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    steps: int = 300,
    grad_accum: int = 4,
    lr: float = 8e-5,
    rank: int = 16,
    alpha: float = 32.0,
    max_ctx: int = 384,
) -> None:
    files = sorted(cache_dir.glob("sample_*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No cached trajectories in {cache_dir}; run --collect first.")

    train_data: list[dict[str, Any]] = []
    val_data: list[dict[str, Any]] = []
    for f in files:
        d = mx.load(str(f))
        meta = d["meta"].tolist()
        p_len, is_val, is_zh = int(meta[0]), bool(meta[1]), bool(meta[2])
        toks = d["token_ids"]
        if toks.shape[0] < p_len + 10:
            continue
        rec = {
            "token_ids": toks,
            "target_hidden": d["target_hidden"],
            "top16_ids": d["top16_ids"],
            "top16_logits": d["top16_logits"],
            "p_len": p_len,
            "is_zh": is_zh,
            "name": f.stem,
        }
        (val_data if is_val else train_data).append(rec)

    print(
        f"Stage 2 (--train): loaded {len(train_data)} train + {len(val_data)} val trajectories",
        flush=True,
    )

    base_dir = resolve_dflash2_dir(DEFAULT_DFLASH2_REPO)
    draft, _, _ = load_dflash2_draft(base_dir, draft_bits=None, fuse=False)
    embed_fn, embed_norm, lm_head, unpadded_vocab = _load_frozen_embed_and_head()
    draft.embed_fn = embed_fn
    draft.head_dtype = embed_norm.weight.dtype
    draft.lm_head = lm_head
    draft.valid_vocab_size = min(draft.candidate_selector.vocab_size, unpadded_vocab)

    trainable_keys = _attach_lora(draft, rank=rank, alpha=alpha)
    n_trainable = sum(v.size for _, v in tree_flatten(draft.trainable_parameters()))
    print(f"LoRA attached (rank={rank}, alpha={alpha}): {n_trainable / 1e6:.2f}M trainable params ({len(trainable_keys)} tensors)", flush=True)
    draft.train()

    bs = int(draft.config.block_size)  # 8
    mask_id = int(draft.config.mask_token_id)
    gamma = bs - 1
    pos_weights = mx.array([math.exp(-0.15 * k) for k in range(gamma)], dtype=mx.float32)
    pos_weights = pos_weights / mx.sum(pos_weights)
    valid_vocab = int(draft.valid_vocab_size)
    head_dtype = draft.head_dtype
    is_qhead = isinstance(lm_head, nn.QuantizedLinear)

    def _compute_loss(rec: dict[str, Any], anchor_pos: int) -> tuple[mx.array, mx.array]:
        p_len = rec["p_len"]
        gen_off = anchor_pos - p_len
        ctx_start = max(0, anchor_pos - max_ctx)
        ctx_hidden = rec["target_hidden"][ctx_start:anchor_pos][None]  # (1, C, 4*H)

        tok_seq = rec["token_ids"][anchor_pos : anchor_pos + bs].tolist()
        query = mx.array([[tok_seq[0]] + [mask_id] * gamma], dtype=mx.int32)
        h_pred = draft.hidden_states(query, ctx_hidden, cache=None, logits_start=1, ctx_offset=0)
        h_in = h_pred.astype(head_dtype) if is_qhead else h_pred.astype(head_dtype).astype(mx.float32)
        raw_logits = lm_head(h_in)
        if draft.config.output_multiplier != 1.0:
            raw_logits = raw_logits * draft.config.output_multiplier
        unary_logits = raw_logits[0, :, :valid_vocab].astype(mx.float32)  # (gamma, V)

        # Target distributions & labels for positions gen_off+1 .. gen_off+gamma
        t_ids = rec["top16_ids"][gen_off + 1 : gen_off + bs]  # (gamma, 16)
        t_log = rec["top16_logits"][gen_off + 1 : gen_off + bs].astype(mx.float32)
        t_probs = mx.softmax(t_log, axis=-1)
        targets = rec["token_ids"][anchor_pos + 1 : anchor_pos + bs]  # (gamma,)

        cap = float(draft.config.final_logit_softcapping or 30.0)
        capped_unary = mx.tanh(unary_logits / cap) * cap
        lse = mx.logsumexp(capped_unary, axis=-1, keepdims=True)
        draft_top_lp = mx.take_along_axis(capped_unary, t_ids, axis=-1) - lse
        kl_loss = mx.sum(
            pos_weights * mx.sum(t_probs * (mx.log(mx.maximum(t_probs, 1e-12)) - draft_top_lp), axis=-1)
        )
        target_lp = mx.take_along_axis(capped_unary, targets[:, None], axis=-1)[:, 0] - lse[:, 0]
        ce_loss = -mx.sum(pos_weights * target_lp)

        # CandidateSelector transition calibration along true prefix trajectory
        preds = rec["token_ids"][anchor_pos : anchor_pos + gamma]  # (gamma,)
        sel = draft.candidate_selector
        h_proj = sel.hidden_projection(h_pred)[0].astype(mx.float32)  # (gamma, rank)
        p_emb = mx.stop_gradient(sel.predecessor_codebook(preds).astype(mx.float32))[:, None, :]
        s_emb = mx.stop_gradient(sel.successor_codebook(t_ids).astype(mx.float32))
        edges = mx.sum(p_emb * h_proj[:, None, :] * s_emb, axis=-1)  # (gamma, 16)
        u_cand = mx.take_along_axis(unary_logits, t_ids, axis=-1)
        sel_scores = mx.tanh((u_cand + edges) / cap) * cap
        sel_lp = sel_scores - mx.logsumexp(sel_scores, axis=-1, keepdims=True)
        sel_kl = mx.sum(
            pos_weights * mx.sum(t_probs * (mx.log(mx.maximum(t_probs, 1e-12)) - sel_lp), axis=-1)
        )

        total_loss = kl_loss + 0.3 * ce_loss + 0.5 * sel_kl
        pos1_acc = (mx.argmax(unary_logits[:1], axis=-1)[0] == targets[0]).astype(mx.float32)
        return total_loss, pos1_acc

    loss_and_grad = nn.value_and_grad(draft, lambda r, a: _compute_loss(r, a))

    schedule = optim.cosine_decay(lr, steps, lr * 0.1)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.05)

    zh_train = [r for r in train_data if r["is_zh"]]
    rep_train = [r for r in train_data if not r["is_zh"]]
    rng = random.Random(42)

    def _sample_example() -> tuple[dict[str, Any], int]:
        pool = zh_train if (zh_train and (not rep_train or rng.random() < 0.60)) else rep_train
        rec = rng.choice(pool)
        lo = rec["p_len"]
        hi = int(rec["token_ids"].shape[0]) - bs - 1
        return rec, rng.randint(lo, max(lo, hi))

    def _run_val() -> tuple[float, float, float]:
        draft.eval()
        v_losses: list[float] = []
        zh_taus: list[float] = []
        rep_taus: list[float] = []
        vrng = random.Random(999)
        cap = float(draft.config.final_logit_softcapping or 30.0)
        for rec in val_data:
            lo = rec["p_len"]
            hi = int(rec["token_ids"].shape[0]) - bs - 1
            if hi <= lo:
                continue
            for _ in range(3):
                a = vrng.randint(lo, hi)
                l_val, _ = _compute_loss(rec, a)
                ctx_hidden = rec["target_hidden"][max(0, a - max_ctx) : a][None]
                tok_seq = rec["token_ids"][a : a + bs].tolist()
                query = mx.array([[tok_seq[0]] + [mask_id] * gamma], dtype=mx.int32)
                h_p = draft.hidden_states(query, ctx_hidden, cache=None, logits_start=1, ctx_offset=0)
                h_in = h_p.astype(head_dtype) if is_qhead else h_p.astype(head_dtype).astype(mx.float32)
                raw_l = lm_head(h_in)
                if draft.config.output_multiplier != 1.0:
                    raw_l = raw_l * draft.config.output_multiplier
                pred_s, _, _ = draft.candidate_selector.select(
                    h_p, raw_l, query[:, 0], 0.0, cap, draft.config.selector_softcap_mode, valid_vocab
                )
                mx.eval(l_val, pred_s)
                p_list = pred_s[0].tolist()
                t_list = tok_seq[1:]
                matched = next((k for k in range(gamma) if p_list[k] != t_list[k]), gamma)
                tau_w = float(matched + 1)
                v_losses.append(float(l_val.item()))
                (zh_taus if rec["is_zh"] else rep_taus).append(tau_w)
        draft.train()
        return (
            sum(v_losses) / max(len(v_losses), 1),
            sum(zh_taus) / max(len(zh_taus), 1),
            sum(rep_taus) / max(len(rep_taus), 1),
        )

    v0_loss, v0_zh, v0_rep = _run_val()
    best_score = v0_zh + 0.5 * v0_rep
    print(
        f"[step   0/{steps}] val_loss={v0_loss:.4f} | val_tau_zh={v0_zh:.3f} "
        f"| val_tau_rep={v0_rep:.3f} | score={best_score:.3f}",
        flush=True,
    )

    t_start = time.perf_counter()
    best_trainable: list[tuple[str, mx.array]] = [
        (k, mx.array(v)) for k, v in tree_flatten(draft.trainable_parameters())
    ]
    mx.eval(*[v for _, v in best_trainable])

    for step in range(1, steps + 1):
        acc_grads = None
        step_loss = 0.0
        step_p1 = 0.0
        for _ in range(grad_accum):
            rec, anchor = _sample_example()
            (loss_val, p1_val), grads = loss_and_grad(rec, anchor)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = tree_unflatten(
                    [(k, g1 + g2) for (k, g1), (_, g2) in zip(tree_flatten(acc_grads), tree_flatten(grads))]
                )
            mx.eval(loss_val, p1_val, acc_grads)
            step_loss += float(loss_val.item()) / grad_accum
            step_p1 += float(p1_val.item()) / grad_accum

        inv_accum = 1.0 / grad_accum
        scaled_grads = tree_unflatten(
            [(k, g * inv_accum) for k, g in tree_flatten(acc_grads)]
        )
        clipped_grads, _ = optim.clip_grad_norm(scaled_grads, max_norm=1.0)
        optimizer.update(draft, clipped_grads)
        mx.eval(draft.trainable_parameters(), optimizer.state)

        if step % 50 == 0 or step == 1:
            print(
                f"[step {step:3d}/{steps}] train_loss={step_loss:.4f} | pos1={step_p1:.2f} "
                f"| elapsed={time.perf_counter() - t_start:.1f}s",
                flush=True,
            )

        if step % 75 == 0 or step == steps:
            vl, vzh, vrep = _run_val()
            score = vzh + 0.5 * vrep
            print(
                f"  >> VAL step {step}: val_loss={vl:.4f} | val_tau_zh={vzh:.3f} "
                f"| val_tau_rep={vrep:.3f} | score={score:.3f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_trainable = [(k, mx.array(v)) for k, v in tree_flatten(draft.trainable_parameters())]
                mx.eval(*[v for _, v in best_trainable])
            mx.clear_cache()

    draft.update(tree_unflatten(best_trainable))
    draft.eval()
    _merge_lora_and_save(draft, base_dir, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill DFlash 2 for zh-TW + bilingual speedups")
    parser.add_argument("--collect", action="store_true", help="Collect on-policy target trajectories")
    parser.add_argument("--train", action="store_true", help="Train LoRA adapter & merge BF16 checkpoint")
    parser.add_argument("--all", action="store_true", help="Run both collect and train")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.all or args.collect:
        collect_trajectories(cache_dir=args.cache_dir)
    if args.all or args.train:
        train_dflash2(cache_dir=args.cache_dir, out_dir=args.out_dir, steps=args.steps, lr=args.lr)
    if not (args.all or args.collect or args.train):
        parser.print_help()


if __name__ == "__main__":
    main()
