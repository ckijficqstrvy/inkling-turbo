# SPDX-License-Identifier: Apache-2.0
"""Clean-room deterministic bilingual shortlist builder for lossless DFlash 2 acceleration.

Slices the draft model's `lm_head` (201K -> 48K/64K rows = 3-4x smaller) using the local
Apache-2.0 tokenizer vocabulary (properly decoding GPT-2 byte-level BPE pieces so space-prefixed
`Ġ...` English/code words and multi-byte UTF-8 Traditional Chinese tokens are accurately ranked)
plus optional empirical token-frequency counts from local prompt/rollout corpora. Target
verification ALWAYS scores the full 200,058 vocabulary, keeping output 100% lossless.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]")


def _build_gpt2_char_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_CHAR_TO_BYTE = _build_gpt2_char_to_byte()


def _decode_bpe_piece(piece: str) -> str:
    """Decode a GPT-2 byte-level BPE vocab key (`Ġthe`, `ĊĊ`, `åı°`) to real UTF-8 text."""
    if not piece:
        return ""
    try:
        return bytes(_CHAR_TO_BYTE[ch] for ch in piece).decode("utf-8", errors="ignore")
    except KeyError:
        return piece


def _is_ascii_text(text: str) -> bool:
    return bool(text) and all(ord(ch) < 128 for ch in text)


def _load_empirical_counts(
    tokenizer: Any,
    vocab_limit: int,
    corpus_paths: Optional[list[Path]] = None,
) -> collections.Counter[int]:
    counts: collections.Counter[int] = collections.Counter()
    paths = corpus_paths
    if paths is None:
        repo_root = Path(__file__).resolve().parents[2]
        cand = repo_root / "data" / "dflash2_zhtw" / "train_prompts.jsonl"
        paths = [cand] if cand.exists() else []
    for path in paths:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if path.suffix == ".jsonl":
                        obj = json.loads(line)
                        txt = obj.get("prompt") or obj.get("text") or ""
                    else:
                        txt = line
                    if txt:
                        ids = tokenizer.encode(txt, add_special_tokens=False).ids
                        for tid in ids:
                            if 0 <= tid < vocab_limit:
                                counts[tid] += 1
        except Exception:
            continue
    return counts


def build_bilingual_shortlist(
    tokenizer: Any,
    vocab_limit: int,
    target_size: int = 49152,
    *,
    corpus_paths: Optional[list[Path]] = None,
) -> np.ndarray:
    """Build a sorted, deterministic int32 array of `target_size` token IDs covering:
      1) All special / control tokens (Inkling dialect tags, EOS, mask) & base single-byte tokens
      2) ALL ASCII tokens with decoded length <= 3 (digits 0..999, newlines, operators, short words)
      3) High-frequency empirical bilingual tokens from local corpus (if available)
      4) Balanced Traditional Chinese / CJK + space-prefixed (`Ġ`) English/code + non-space tokens
    """
    vocab_limit = int(vocab_limit)
    target = min(vocab_limit, max(1024, (int(target_size) // 64) * 64))
    if target >= vocab_limit:
        return np.arange(vocab_limit, dtype=np.int32)

    selected: set[int] = set()

    # 1. Always keep special / control tokens (Inkling channel tags, EOS, PAD, mask)
    try:
        added = tokenizer.get_added_tokens_decoder()
        for tid in added.keys():
            if 0 <= int(tid) < vocab_limit:
                selected.add(int(tid))
    except Exception:
        pass
    for tid in range(max(0, vocab_limit - 128), vocab_limit):
        selected.add(tid)

    vocab_dict: dict[str, int] = {}
    try:
        vocab_dict = tokenizer.get_vocab()
    except Exception:
        pass

    if not vocab_dict:
        for tid in range(vocab_limit):
            if len(selected) >= target:
                break
            selected.add(tid)
        return np.array(sorted(selected), dtype=np.int32)

    id_to_piece: list[tuple[int, str]] = sorted(
        ((int(tid), piece) for piece, tid in vocab_dict.items() if 0 <= int(tid) < vocab_limit),
        key=lambda x: x[0],
    )

    # 2. Keep base single-byte / core prefix tokens (0..511)
    base_quota = min(512, max(0, target - len(selected)))
    for tid, _ in id_to_piece:
        if base_quota <= 0:
            break
        if tid not in selected:
            selected.add(tid)
            base_quota -= 1

    # 3. Classify remaining tokens using properly decoded byte-level BPE UTF-8 text
    ascii_short: list[int] = []
    cjk_ids: list[int] = []
    g_ascii_words: list[int] = []
    raw_ascii_words: list[int] = []
    other_ids: list[int] = []

    for tid, piece in id_to_piece:
        if tid in selected:
            continue
        decoded = _decode_bpe_piece(piece)
        if _CJK_RE.search(decoded):
            cjk_ids.append(tid)
        elif _is_ascii_text(decoded):
            if len(decoded) <= 3:
                ascii_short.append(tid)
            elif piece.startswith("Ġ"):
                g_ascii_words.append(tid)
            else:
                raw_ascii_words.append(tid)
        else:
            other_ids.append(tid)

    # 4. Always keep ALL short ASCII tokens (len <= 3: digits, whitespace, JSON/Python operators)
    for tid in ascii_short:
        if len(selected) >= target:
            break
        selected.add(tid)

    # 5. Add high-frequency empirical bilingual tokens if local corpus exists (seen >= 2x)
    emp_counts = _load_empirical_counts(tokenizer, vocab_limit, corpus_paths=corpus_paths)
    if emp_counts:
        for tid, cnt in emp_counts.most_common():
            if len(selected) >= target:
                break
            if cnt >= 2:
                selected.add(tid)

    # 6. Guarantee strong Traditional Chinese coverage (up to 12K CJK first), then balance Ġ-words / raw words / remaining CJK
    cjk_core_cap = min(len(cjk_ids), max(0, int((target - len(selected)) * 0.45)), 12000)
    for tid in cjk_ids[:cjk_core_cap]:
        if len(selected) >= target:
            break
        selected.add(tid)

    rem = max(0, target - len(selected))
    g_quota = int(rem * 0.60)
    r_quota = int(rem * 0.30)
    for tid in g_ascii_words:
        if g_quota <= 0 or len(selected) >= target:
            break
        if tid not in selected:
            selected.add(tid)
            g_quota -= 1
    for tid in raw_ascii_words:
        if r_quota <= 0 or len(selected) >= target:
            break
        if tid not in selected:
            selected.add(tid)
            r_quota -= 1

    # 7. Fill remaining slots with leftover CJK, Ġ-words, raw ASCII, and general multilingual tokens
    for pool in (cjk_ids[cjk_core_cap:], g_ascii_words, raw_ascii_words, other_ids):
        if len(selected) >= target:
            break
        for tid in pool:
            if len(selected) >= target:
                break
            selected.add(tid)

    return np.array(sorted(selected)[:target], dtype=np.int32)


def slice_lm_head_for_shortlist(lm_head: nn.Module, shortlist_ids: mx.array) -> nn.Module:
    """Create a sliced Linear or QuantizedLinear containing only `shortlist_ids` rows."""
    n_rows = int(shortlist_ids.shape[0])
    if isinstance(lm_head, nn.QuantizedLinear):
        in_dim = int(lm_head.scales.shape[-1] * lm_head.group_size)
        sliced = nn.QuantizedLinear(
            in_dim,
            n_rows,
            bias=False,
            group_size=lm_head.group_size,
            bits=lm_head.bits,
            mode=lm_head.mode,
        )
        sliced.weight = mx.contiguous(lm_head.weight[shortlist_ids])
        sliced.scales = mx.contiguous(lm_head.scales[shortlist_ids])
        if lm_head.get("biases") is not None:
            sliced.biases = mx.contiguous(lm_head.biases[shortlist_ids])
        mx.eval(sliced.parameters())
        return sliced

    in_dim = int(lm_head.weight.shape[1])
    sliced_lin = nn.Linear(in_dim, n_rows, bias=False)
    sliced_lin.weight = mx.contiguous(lm_head.weight[shortlist_ids])
    mx.eval(sliced_lin.parameters())
    return sliced_lin
