# SPDX-License-Identifier: Apache-2.0
"""Lossless L<=8 Tree Speculative Decoding (Top-2 branching, exact tree ShortConv, SpecInfer verification)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import mlx.core as mx


@dataclass(frozen=True)
class SpeculativeTree:
    """Compact token tree (`len(tokens) <= max_nodes`, root at index 0 with `parents[0] == -1`)."""

    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    depths: tuple[int, ...]
    # Map parent_idx -> ordered tuple of child node indices (primary child first)
    children: tuple[tuple[int, ...], ...]
    # Per-node draft probability distribution over its candidate set (at parent's next-token position)
    draft_pos_indices: Optional[mx.array] = None  # (gamma, K)
    draft_pos_probs: Optional[mx.array] = None    # (gamma, K)
    is_branched: bool = False

    @property
    def num_nodes(self) -> int:
        return len(self.tokens)

    def path_to(self, node_idx: int) -> list[int]:
        """Return node indices from root (0) to `node_idx` inclusive."""
        path: list[int] = []
        cur = int(node_idx)
        while cur >= 0:
            path.append(cur)
            cur = self.parents[cur]
        path.reverse()
        return path


def build_speculative_tree(
    anchor_token: int,
    draft_indices: mx.array,
    draft_probs: mx.array,
    *,
    max_nodes: int = 8,
    branch_conf_thresh: float = 0.72,
    min_alt_prob: float = 0.15,
) -> SpeculativeTree:
    """Build a compact Top-2 branching speculative tree of at most `max_nodes` tokens.

    `draft_indices` and `draft_probs` have shape `(gamma, K)` or `(1, gamma, K)`, sorted
    descending by probability per position `0..gamma-1`.

    When top-1 confidence is high everywhere (`>= branch_conf_thresh`), emits a pure linear
    chain of length `min(max_nodes, 1 + gamma)` with zero wasted nodes. When position 0 or 1
    is uncertain (`top1 < branch_conf_thresh` and `top2 >= min_alt_prob`), allocates a
    secondary branch node from the runner-up candidate while keeping total nodes `<= max_nodes`.
    """
    if draft_indices.ndim == 3:
        idx_2d = draft_indices[0]
        prb_2d = draft_probs[0]
    else:
        idx_2d = draft_indices
        prb_2d = draft_probs
    mx.eval(idx_2d, prb_2d)

    gamma = int(idx_2d.shape[0])
    k_dim = int(idx_2d.shape[1])
    idx_rows = idx_2d.tolist()
    prb_rows = prb_2d.tolist()

    # Check if we should allocate Top-2 secondary branch nodes at low-confidence early positions (pos 0, 1)
    branch_positions: list[tuple[int, int]] = []  # (depth_pos, alt_tok_id)
    if k_dim >= 2 and max_nodes >= 4:
        for pos in range(min(2, gamma)):
            p1 = float(prb_rows[pos][0])
            p2 = float(prb_rows[pos][1])
            t1 = int(idx_rows[pos][0])
            t2 = int(idx_rows[pos][1])
            if p1 < branch_conf_thresh and p2 >= min_alt_prob and t2 != t1:
                branch_positions.append((pos, t2))

    # Reserve slots for primary linear spine + secondary branch leaves within `max_nodes`
    n_branches = min(len(branch_positions), max(0, max_nodes - 2))
    spine_gamma = min(gamma, max(1, max_nodes - 1 - n_branches))

    tokens: list[int] = [int(anchor_token)]
    parents: list[int] = [-1]
    depths: list[int] = [0]

    # Build primary spine: nodes 1 .. spine_gamma
    for pos in range(spine_gamma):
        tokens.append(int(idx_rows[pos][0]))
        parents.append(pos)
        depths.append(pos + 1)

    # Attach secondary branch children to their exact parent on the spine
    is_branched = False
    for pos, alt_tok in branch_positions[:n_branches]:
        if len(tokens) >= max_nodes:
            break
        if pos <= spine_gamma:
            parent_node = pos  # pos=0 -> root (0), pos=1 -> spine node 1
            tokens.append(alt_tok)
            parents.append(parent_node)
            depths.append(pos + 1)
            is_branched = True

    children_lists: list[list[int]] = [[] for _ in range(len(tokens))]
    for node_id in range(1, len(tokens)):
        children_lists[parents[node_id]].append(node_id)

    return SpeculativeTree(
        tokens=tuple(tokens),
        parents=tuple(parents),
        depths=tuple(depths),
        children=tuple(tuple(ch) for ch in children_lists),
        draft_pos_indices=idx_2d,
        draft_pos_probs=prb_2d,
        is_branched=is_branched,
    )


def build_tree_attention_mask(
    parents: tuple[int, ...],
    depths: tuple[int, ...],
    prev_len: int,
    *,
    sliding_window: Optional[int] = None,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Build `(1, 1, L, prev_len + L)` additive attention mask (`0.0` allow, `-inf` block)."""
    n = len(parents)
    total = prev_len + n
    # Ancestor closure inside the tree
    ancestors: list[set[int]] = []
    for i in range(n):
        anc = {i}
        p = parents[i]
        while p >= 0:
            anc.add(p)
            p = parents[p]
        ancestors.append(anc)

    neg_inf = float("-inf")
    rows: list[list[float]] = []
    for i in range(n):
        q_pos = prev_len + depths[i]
        row = [neg_inf] * total
        # Attend to previous KV prefix respecting optional sliding window
        start_k = 0 if sliding_window is None else max(0, q_pos - sliding_window + 1)
        for k in range(start_k, prev_len):
            row[k] = 0.0
        # Attend only to exact ancestors in the tree
        for a in ancestors[i]:
            a_pos = prev_len + depths[a]
            if sliding_window is None or (q_pos - a_pos) < sliding_window:
                row[prev_len + a] = 0.0
        rows.append(row)
    return mx.array(rows, dtype=dtype)[None, None, :, :]


def tree_short_conv(
    x: mx.array,
    prev_state: mx.array,
    weight: mx.array,
    parents: tuple[int, ...],
    *,
    residual: Optional[mx.array] = None,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Exact 4-tap tree-causal ShortConv matching linear `short_conv` on every root-to-leaf path.

    - `x`: `(1, L, C)`
    - `prev_state`: `(1, 3, C)` holding `[h_{-3}, h_{-2}, h_{-1}]` right before root node 0
    - `weight`: `(C, 4)` or `(C, 4, 1)` conv taps `[w0, w1, w2, w3]`
    """
    _, n_nodes, channels = x.shape
    w = weight.reshape(channels, 4).astype(mx.float32)
    x_f32 = x.astype(mx.float32)
    st_f32 = prev_state.astype(mx.float32)
    # Concatenate `[prev_0, prev_1, prev_2, x_0, ..., x_{L-1}]` so negative parent walks map to 0..2
    buf = mx.concatenate([st_f32, x_f32], axis=1)  # (1, 3 + L, C)

    idx0: list[int] = []
    idx1: list[int] = []
    idx2: list[int] = []
    idx3: list[int] = []
    for node in range(n_nodes):
        # Walk 3 steps up the tree; step past root (-1) walks backward into prev_state (2 -> 1 -> 0)
        chain: list[int] = [node]
        cur = node
        for _ in range(3):
            if cur >= 0:
                cur = parents[cur]
            else:
                cur -= 1
            chain.append(cur)
        # Map logical index `v` to buffer index `v + 3` (clamped at 0 for safety)
        idx3.append(max(0, chain[0] + 3))
        idx2.append(max(0, chain[1] + 3))
        idx1.append(max(0, chain[2] + 3))
        idx0.append(max(0, chain[3] + 3))

    t0 = buf[:, mx.array(idx0, dtype=mx.int32), :]
    t1 = buf[:, mx.array(idx1, dtype=mx.int32), :]
    t2 = buf[:, mx.array(idx2, dtype=mx.int32), :]
    t3 = buf[:, mx.array(idx3, dtype=mx.int32), :]

    acc = (
        t0 * w[:, 0][None, None, :]
        + t1 * w[:, 1][None, None, :]
        + t2 * w[:, 2][None, None, :]
        + t3 * w[:, 3][None, None, :]
    )
    conv_scale = math.sqrt(5.0)
    y = (acc + t3) / conv_scale
    if residual is not None:
        y = y.astype(x.dtype).astype(mx.float32) + residual.astype(mx.float32)
    return y.astype(out_dtype or x.dtype)


def verify_tree_greedy(
    tree: SpeculativeTree, target_logits: mx.array
) -> tuple[list[int], list[int], int]:
    """Exact greedy tree verification.

    Returns `(accepted_node_indices, accepted_tokens, bonus_token)`:
    - `accepted_node_indices`: committed nodes starting with `[0]` (root) plus matched descendants
    - `accepted_tokens`: newly accepted draft tokens (excludes root anchor, excludes bonus)
    - `bonus_token`: target's greedy next token at the last accepted node
    """
    logits_2d = target_logits[0] if target_logits.ndim == 3 else target_logits
    preds_arr = mx.argmax(logits_2d, axis=-1)
    mx.eval(preds_arr)
    preds = [int(t) for t in preds_arr.tolist()]

    cur = 0
    accepted_nodes = [0]
    accepted_tokens: list[int] = []
    while True:
        pred_tok = preds[cur]
        matched_child: Optional[int] = None
        for ch in tree.children[cur]:
            if tree.tokens[ch] == pred_tok:
                matched_child = ch
                break
        if matched_child is None:
            return accepted_nodes, accepted_tokens, pred_tok
        accepted_nodes.append(matched_child)
        accepted_tokens.append(pred_tok)
        cur = matched_child


def verify_tree_rejection_sample(
    tree: SpeculativeTree,
    target_logits: mx.array,
    *,
    temperature: float,
    top_p: float = 0.95,
) -> tuple[list[int], list[int], int]:
    """Exact lossless multi-branch rejection sampling (SpecInfer sequential residual verification).

    Guarantees that the joint distribution of emitted tokens is mathematically identical
    to sampling directly from `target_logits` with `(temperature, top_p)`.
    """
    if temperature <= 0.0:
        return verify_tree_greedy(tree, target_logits)

    from .speculative import _sampling_probs

    logits_3d = target_logits[None] if target_logits.ndim == 2 else target_logits
    target_probs_all = _sampling_probs(logits_3d, temperature=temperature, top_p=top_p)[0]
    mx.eval(target_probs_all)

    cur = 0
    accepted_nodes = [0]
    accepted_tokens: list[int] = []

    while True:
        children = tree.children[cur]
        p_vec = target_probs_all[cur]
        if not children:
            bonus = int(mx.random.categorical(mx.log(mx.maximum(p_vec[None], 1e-30)))[0].item())
            return accepted_nodes, accepted_tokens, bonus

        # Exact lossless sequential acceptance for deterministic distinct tree children:
        #   - Accept child t_k with prob p_rem(t_k)
        #   - On reject, zero out t_k and renormalize p_rem
        # Total probability of emitting t_1 is p(t_1), t_2 is p(t_2), any other x is p(x),
        # achieving the theoretical optimum acceptance rate sum_k p(t_k) with 0.0 distribution bias!
        p_rem = p_vec
        matched_child: Optional[int] = None
        vocab_arange = mx.arange(p_rem.shape[0])

        for ch in children:
            tok = tree.tokens[ch]
            p_tok = float(p_rem[tok].item())
            u = float(mx.random.uniform(shape=()).item())
            if u < p_tok:
                matched_child = ch
                break
            p_rem = mx.where(vocab_arange == tok, mx.array(0.0, dtype=p_rem.dtype), p_rem)
            tot = float(mx.sum(p_rem).item())
            if tot > 1e-12:
                p_rem = p_rem / tot
            else:
                p_rem = p_vec
                break

        if matched_child is None:
            bonus = int(mx.random.categorical(mx.log(mx.maximum(p_rem[None], 1e-30)))[0].item())
            return accepted_nodes, accepted_tokens, bonus

        accepted_nodes.append(matched_child)
        accepted_tokens.append(tree.tokens[matched_child])
        cur = matched_child
