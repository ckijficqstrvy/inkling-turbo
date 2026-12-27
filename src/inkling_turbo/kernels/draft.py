# SPDX-License-Identifier: Apache-2.0
"""Custom Metal 4 kernels for DFlash 2 top-K logit selection and bilinear path decoding."""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx

_KERNELS: dict[Any, mx.fast.metal_kernel] = {}

_VOCAB_TOP16_STAGE1_SRC = r"""
    uint chunk = threadgroup_position_in_grid.x;
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr int NSG = 8;
    constexpr int CHUNK_SZ = (V_LIM + 63) / 64;
    constexpr int STEPS = (CHUNK_SZ + 255) / 256;

    int c_start = int(chunk) * CHUNK_SZ;
    int c_end = min(V_LIM, c_start + CHUNK_SZ);
    int64_t row_off = int64_t(row) * V_STRIDE;

    float my_v[STEPS];
    int my_i[STEPS];
    for (int s = 0; s < STEPS; ++s) {
        int idx = c_start + int(tid) + s * 256;
        if (idx < c_end) {
            my_v[s] = float(logits[row_off + idx]);
            my_i[s] = idx;
        } else {
            my_v[s] = -INFINITY;
            my_i[s] = V_LIM;
        }
    }

    threadgroup float red_v[NSG];
    threadgroup int red_i[NSG];

    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int bi = V_LIM;
        int best_s = 0;
        for (int s = 0; s < STEPS; ++s) {
            float v = my_v[s];
            int idx = my_i[s];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
                best_s = s;
            }
        }
        float sm = simd_max(bv);
        int cand = (bv == sm) ? bi : V_LIM;
        int si = simd_min(cand);
        if (lane == 0) {
            red_v[sg] = sm;
            red_i[sg] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = red_v[0];
        int best_i = red_i[0];
        for (int g = 1; g < NSG; ++g) {
            if (red_v[g] > bm || (red_v[g] == bm && red_i[g] < best_i)) {
                bm = red_v[g];
                best_i = red_i[g];
            }
        }
        if (tid == 0) {
            int64_t out_i = (int64_t(row) * 64 + int64_t(chunk)) * 16 + k;
            out_vals[out_i] = bm;
            out_idxs[out_i] = best_i;
        }
        if (best_i < V_LIM && my_i[best_s] == best_i) {
            my_v[best_s] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_VOCAB_TOP16_STAGE2_SRC = r"""
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr int NSG = 8;
    int64_t base = int64_t(row) * 1024;

    float my_v[4];
    int my_i[4];
    for (int s = 0; s < 4; ++s) {
        int pos = int(tid) + s * 256;
        my_v[s] = s1_vals[base + pos];
        my_i[s] = s1_idxs[base + pos];
    }

    threadgroup float red_v[NSG];
    threadgroup int red_i[NSG];

    for (int k = 0; k < 16; ++k) {
        float bv = -INFINITY;
        int bi = V_LIM;
        int best_s = 0;
        for (int s = 0; s < 4; ++s) {
            float v = my_v[s];
            int idx = my_i[s];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
                best_s = s;
            }
        }
        float sm = simd_max(bv);
        int cand = (bv == sm) ? bi : V_LIM;
        int si = simd_min(cand);
        if (lane == 0) {
            red_v[sg] = sm;
            red_i[sg] = si;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = red_v[0];
        int best_i = red_i[0];
        for (int g = 1; g < NSG; ++g) {
            if (red_v[g] > bm || (red_v[g] == bm && red_i[g] < best_i)) {
                bm = red_v[g];
                best_i = red_i[g];
            }
        }
        if (tid == 0) {
            int64_t out_i = int64_t(row) * 16 + k;
            top_vals[out_i] = bm;
            top_idxs[out_i] = best_i;
        }
        if (best_i < V_LIM && my_i[best_s] == best_i) {
            my_v[best_s] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_CANDIDATE_SELECT_SRC = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr int NSG = 8;

    threadgroup float red[NSG];
    threadgroup float scores[16];
    threadgroup int shared_pred;

    if (tid == 0) {
        shared_pred = int(anchor_id[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_temp = float(inv_temp_buf[0]);

    for (int pos = 0; pos < GAMMA; ++pos) {
        int pred = shared_pred;
        float ph = float(pred_cb[int64_t(pred) * 256 + int(tid)]) * float(h_proj[pos * 256 + int(tid)]);
        for (int c = 0; c < 16; ++c) {
            int cand = int(candidates[pos * 16 + c]);
            float partial = ph * float(succ_cb[int64_t(cand) * 256 + int(tid)]);
            float s_sum = simd_sum(partial);
            if (lane == 0) {
                red[sg] = s_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
                float s = float(unary[pos * 16 + c]) + tot;
                if (SOFTCAP) {
                    s = metal::precise::tanh(s / CAP_VAL) * CAP_VAL;
                }
                scores[c] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            int sel = 0;
            if (DO_SAMPLE) {
                float mx_s = scores[0];
                for (int c = 1; c < 16; ++c) {
                    if (scores[c] > mx_s) mx_s = scores[c];
                }
                float exps[16];
                float sum_e = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    float e = metal::exp((scores[c] - mx_s) * inv_temp);
                    exps[c] = e;
                    sum_e += e;
                }
                float inv_sum = 1.0f / metal::max(sum_e, 1e-30f);
                float u = float(rand_u[pos]);
                float cum = 0.0f;
                bool picked = false;
                sel = 15;
                for (int c = 0; c < 16; ++c) {
                    float p = exps[c] * inv_sum;
                    q_out[pos * 16 + c] = p;
                    cum += p;
                    if (!picked && cum > u) {
                        sel = c;
                        picked = true;
                    }
                }
            } else {
                float best_s = scores[0];
                for (int c = 1; c < 16; ++c) {
                    if (scores[c] > best_s) {
                        best_s = scores[c];
                        sel = c;
                    }
                }
                float exps[16];
                float sum_e = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    float e = metal::exp(scores[c] - best_s);
                    exps[c] = e;
                    sum_e += e;
                }
                float inv_sum = 1.0f / metal::max(sum_e, 1e-30f);
                for (int c = 0; c < 16; ++c) {
                    q_out[pos * 16 + c] = exps[c] * inv_sum;
                }
            }
            int win = int(candidates[pos * 16 + sel]);
            path[pos] = win;
            shared_pred = win;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def vocab_top16_fused(logits: mx.array, valid_vocab: int) -> tuple[mx.array, mx.array]:
    """Return exact descending (top_values, top_indices) of shape (B, gamma, 16)."""
    b, gamma, v_stride = logits.shape
    if b != 1:
        raise ValueError(f"vocab_top16_fused expects batch size 1, got {b}")

    if "top16_s1" not in _KERNELS:
        _KERNELS["top16_s1"] = mx.fast.metal_kernel(
            name="inkling_turbo_vocab_top16_s1",
            input_names=["logits"],
            output_names=["out_vals", "out_idxs"],
            source=_VOCAB_TOP16_STAGE1_SRC,
        )
    if "top16_s2" not in _KERNELS:
        _KERNELS["top16_s2"] = mx.fast.metal_kernel(
            name="inkling_turbo_vocab_top16_s2",
            input_names=["s1_vals", "s1_idxs"],
            output_names=["top_vals", "top_idxs"],
            source=_VOCAB_TOP16_STAGE2_SRC,
        )

    flat_logits = logits.reshape(gamma, v_stride)
    s1_vals, s1_idxs = _KERNELS["top16_s1"](
        inputs=[flat_logits],
        template=[
            ("T", logits.dtype),
            ("V_LIM", int(valid_vocab)),
            ("V_STRIDE", int(v_stride)),
        ],
        grid=(64 * 256, gamma, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(gamma, 64, 16), (gamma, 64, 16)],
        output_dtypes=[mx.float32, mx.int32],
    )
    top_vals, top_idxs = _KERNELS["top16_s2"](
        inputs=[s1_vals, s1_idxs],
        template=[("V_LIM", int(valid_vocab))],
        grid=(256, gamma, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, gamma, 16), (1, gamma, 16)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return top_vals, top_idxs


def candidate_select_path_fused(
    candidates: mx.array,
    unary: mx.array,
    h_proj: mx.array,
    pred_cb: mx.array,
    succ_cb: mx.array,
    anchor_ids: mx.array,
    temperature: float,
    softcap: Optional[float] = 30.0,
    softcap_after: bool = True,
    return_greedy_probs: bool = False,
) -> tuple[mx.array, Optional[mx.array]]:
    """Run all gamma sequential bilinear CandidateSelector steps in a single Metal launch."""
    gamma = candidates.shape[1]
    cap_val = float(softcap or 30.0)
    use_cap = bool(softcap_after and softcap)
    do_sample = temperature > 0.0
    inv_temp_buf = mx.array([1.0 / temperature if do_sample else 1.0], dtype=mx.float32)
    rand_u = (
        mx.random.uniform(shape=(gamma,), dtype=mx.float32)
        if do_sample
        else mx.zeros((gamma,), dtype=mx.float32)
    )

    key = ("cand_select", cap_val)
    if key not in _KERNELS:
        _KERNELS[key] = mx.fast.metal_kernel(
            name="inkling_turbo_candidate_select",
            input_names=[
                "candidates",
                "unary",
                "h_proj",
                "pred_cb",
                "succ_cb",
                "anchor_id",
                "inv_temp_buf",
                "rand_u",
            ],
            output_names=["path", "q_out"],
            source=_CANDIDATE_SELECT_SRC.replace("CAP_VAL", f"{cap_val:.9e}f"),
        )

    path, q_out = _KERNELS[key](
        inputs=[
            candidates[0].astype(mx.int32),
            unary[0].astype(mx.float32),
            h_proj[0].astype(mx.float32),
            pred_cb,
            succ_cb,
            anchor_ids[:1].astype(mx.int32),
            inv_temp_buf,
            rand_u,
        ],
        template=[
            ("CB", pred_cb.dtype),
            ("GAMMA", int(gamma)),
            ("SOFTCAP", int(use_cap)),
            ("DO_SAMPLE", int(do_sample)),
        ],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, gamma), (1, gamma, 16)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return path, (q_out if (do_sample or return_greedy_probs) else None)
