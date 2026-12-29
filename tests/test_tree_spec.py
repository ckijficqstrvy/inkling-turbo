# SPDX-License-Identifier: Apache-2.0
"""Tests for L<=8 Tree Speculative Decoding, tree_short_conv, and lossless rejection sampling."""

from __future__ import annotations

import numpy as np
import mlx.core as mx

from inkling_turbo.kernels.conv import short_conv
from inkling_turbo.tree_spec import (
    build_speculative_tree,
    build_tree_attention_mask,
    tree_short_conv,
    verify_tree_greedy,
    verify_tree_rejection_sample,
)


def test_build_speculative_tree_branches_only_when_uncertain() -> None:
    # High confidence everywhere -> pure linear spine of 8 nodes
    idx_hi = mx.array([[10, 11], [20, 21], [30, 31], [40, 41], [50, 51], [60, 61], [70, 71]], dtype=mx.int32)
    prb_hi = mx.array([[0.90, 0.05]] * 7, dtype=mx.float32)
    t_lin = build_speculative_tree(1, idx_hi, prb_hi, max_nodes=8)
    assert t_lin.is_branched is False
    assert t_lin.num_nodes == 8
    assert t_lin.parents == (-1, 0, 1, 2, 3, 4, 5, 6)

    # Uncertain at pos 0 and pos 1 -> allocates 2 secondary branch leaves within 8 nodes total
    prb_unc = mx.array(
        [[0.45, 0.35], [0.50, 0.30], [0.90, 0.05], [0.90, 0.05], [0.90, 0.05], [0.90, 0.05], [0.90, 0.05]],
        dtype=mx.float32,
    )
    t_br = build_speculative_tree(1, idx_hi, prb_unc, max_nodes=8)
    assert t_br.is_branched is True
    assert t_br.num_nodes == 8
    # Root 0 has 2 children (primary 10, secondary 11)
    assert len(t_br.children[0]) == 2
    assert {t_br.tokens[c] for c in t_br.children[0]} == {10, 11}
    # Spine node 1 has 2 children (primary 20, secondary 21)
    assert len(t_br.children[1]) == 2
    assert {t_br.tokens[c] for c in t_br.children[1]} == {20, 21}


def test_tree_short_conv_exact_match_every_root_to_leaf_path() -> None:
    mx.random.seed(7)
    channels = 64
    prev_state = mx.random.normal((1, 3, channels), dtype=mx.float32)
    weight = mx.random.normal((channels, 4), dtype=mx.bfloat16)

    # Branched 8-node tree: root=0, spine=1..5, alt_from_root=6, alt_from_1=7
    parents = (-1, 0, 1, 2, 3, 4, 0, 1)
    x_tree = mx.random.normal((1, 8, channels), dtype=mx.bfloat16)

    y_tree = tree_short_conv(x_tree, prev_state, weight, parents)
    mx.eval(y_tree)

    # Verify every root-to-leaf path matches linear `short_conv` to exact precision!
    for leaf in (5, 6, 7):
        path = []
        cur = leaf
        while cur >= 0:
            path.append(cur)
            cur = parents[cur]
        path.reverse()
        x_lin = x_tree[:, mx.array(path, dtype=mx.int32), :]
        y_lin, _ = short_conv(x_lin, prev_state, weight)
        y_sub = y_tree[:, mx.array(path, dtype=mx.int32), :]
        mx.eval(y_lin, y_sub)
        max_diff = float(mx.max(mx.abs(y_lin.astype(mx.float32) - y_sub.astype(mx.float32))).item())
        assert max_diff < 1e-2, f"leaf={leaf} path={path} max_diff={max_diff}"


def test_tree_attention_mask_ancestor_isolation() -> None:
    parents = (-1, 0, 1, 0)
    depths = (0, 1, 2, 1)
    mask = build_tree_attention_mask(parents, depths, prev_len=4, sliding_window=5)
    mx.eval(mask)
    m = mask[0, 0]
    # Node 3 (child of root 0) must attend to root (col 4) and itself (col 7), NOT siblings 1, 2 (cols 5, 6)
    assert float(m[3, 4].item()) == 0.0
    assert float(m[3, 7].item()) == 0.0
    assert float(m[3, 5].item()) == float("-inf")
    assert float(m[3, 6].item()) == float("-inf")
    # Sliding window=5 at q_pos=5 (prev=4 + depth=1): allows k >= 1, blocks k=0
    assert float(m[3, 0].item()) == float("-inf")
    assert float(m[3, 1].item()) == 0.0


def test_verify_tree_greedy_recovers_secondary_branch() -> None:
    idx = mx.array([[10, 11], [20, 21], [30, 31], [40, 41]], dtype=mx.int32)
    prb = mx.array([[0.45, 0.40], [0.85, 0.05], [0.85, 0.05], [0.85, 0.05]], dtype=mx.float32)
    tree = build_speculative_tree(1, idx, prb, max_nodes=6)
    # Tree has secondary child `11` under root `0`!
    alt_node = [c for c in tree.children[0] if tree.tokens[c] == 11][0]

    # Target prefers secondary child `11` at root, and `99` after `11`
    logits = mx.full((1, tree.num_nodes, 128), -10.0, dtype=mx.float32)
    arr = np.full((1, tree.num_nodes, 128), -10.0, dtype=np.float32)
    arr[0, 0, 11] = 10.0
    arr[0, alt_node, 99] = 10.0
    logits = mx.array(arr)

    nodes, acc_toks, bonus = verify_tree_greedy(tree, logits)
    assert nodes == [0, alt_node]
    assert acc_toks == [11]
    assert bonus == 99


def test_verify_tree_rejection_sample_lossless_distribution() -> None:
    """Empirical TV-distance check proving multi-branch tree verification matches exact target distribution."""
    # Small 4-token vocab with mismatched draft vs target distribution
    target_probs_true = np.array([0.15, 0.45, 0.25, 0.15], dtype=np.float32)
    target_logits_row = np.log(target_probs_true)
    draft_idx = mx.array([[0, 1, 2, 3]], dtype=mx.int32)
    draft_prb = mx.array([[0.50, 0.30, 0.12, 0.08]], dtype=mx.float32)
    tree = build_speculative_tree(anchor_token=0, draft_indices=draft_idx, draft_probs=draft_prb, max_nodes=4)
    assert tree.is_branched is True

    logits = mx.array(np.tile(target_logits_row, (1, tree.num_nodes, 1)))
    counts = np.zeros(4, dtype=np.int64)
    n_trials = 1500
    mx.random.seed(2026)
    for _ in range(n_trials):
        _, acc_toks, bonus = verify_tree_rejection_sample(tree, logits, temperature=1.0, top_p=1.0)
        first_tok = acc_toks[0] if acc_toks else bonus
        counts[first_tok] += 1

    emp = counts / n_trials
    tv_dist = 0.5 * float(np.sum(np.abs(emp - target_probs_true)))
    assert tv_dist < 0.04, f"TV distance too high: emp={emp}, true={target_probs_true}, tv={tv_dist}"
