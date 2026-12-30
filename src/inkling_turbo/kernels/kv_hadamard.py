# SPDX-License-Identifier: Apache-2.0
"""Metal 4 kernels for Walsh-Hadamard (FWHT-128) rotated k8v4 Global KV Cache.

Inspired by Strata's rotated KV quantization (FWHT-128 + k8v4):
- Keys (K): FWHT-128 rotated -> symmetric INT8 per-head (128 B + 2 B fp16 scale = 130 B/tok/head)
- Values (V): FWHT-128 rotated -> symmetric 4-bit [-7..+7] packed 2/byte (64 B + 2 B fp16 scale = 66 B/tok/head)
- Total: 196 B/tok/head vs 512 B FP16 (61.7% memory & DRAM bandwidth reduction, 2.61x compression)

Decode attention exploits orthogonality of H_128 (H^T = H, H^2 = I):
- Rotate Q once in registers before the KV loop: (H q)^T (H k) = q^T k (zero per-token K inverse FWHT!)
- Accumulate V directly in Hadamard space, then apply one single FWHT-128 to the final output in Pass 2!
"""

from __future__ import annotations

from typing import Any, Optional

import mlx.core as mx

_KERNELS: dict[Any, mx.fast.metal_kernel] = {}
_DUMMY_SINK: dict[mx.Dtype, mx.array] = {}


def _dummy_sink(dtype: mx.Dtype) -> mx.array:
    arr = _DUMMY_SINK.get(dtype)
    if arr is None:
        arr = mx.zeros((1,), dtype=mx.float32)
        _DUMMY_SINK[dtype] = arr
    return arr


# 7-stage orthonormal FWHT-128 over 32 SIMD lanes x 4 floats (v[0..3]) in registers.
# Requires `lane` = thread_index_in_simdgroup in 0..31.
_FWHT128_INLINE = r"""
    {
        float a0 = V[0] + V[1], a1 = V[0] - V[1];
        float a2 = V[2] + V[3], a3 = V[2] - V[3];
        V[0] = a0 + a2; V[1] = a1 + a3; V[2] = a0 - a2; V[3] = a1 - a3;
        #pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            bool hi = (LANE & mask) != 0;
            #pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                float peer = simd_shuffle_xor(V[ii], mask);
                V[ii] = hi ? (peer - V[ii]) : (V[ii] + peer);
            }
        }
        constexpr float INV_SQRT128 = 0.08838834764831845f;
        #pragma unroll
        for (int ii = 0; ii < 4; ++ii) V[ii] *= INV_SQRT128;
    }
"""


def _fwht(vec_name: str, lane_name: str = "lane") -> str:
    return _FWHT128_INLINE.replace("V", vec_name).replace("LANE", lane_name)


_QUANTIZE_K8V4_SRC = (
    r"""
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int64_t base128 = int64_t(row) * 128 + lane * 4;

    float kv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] = float(k_in[base128 + i]);
"""
    + _fwht("kv", "lane")
    + r"""
    float km = max(max(metal::abs(kv[0]), metal::abs(kv[1])),
                   max(metal::abs(kv[2]), metal::abs(kv[3])));
    km = simd_max(km);
    float ks = max(km / 127.0f, 1e-8f);
    float inv_ks = 1.0f / ks;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = int(metal::rint(kv[i] * inv_ks));
        k_q[base128 + i] = static_cast<int8_t>(clamp(q, -127, 127));
    }
    if (lane == 0) k_s[row] = static_cast<half>(ks);

    float vv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) vv[i] = float(v_in[base128 + i]);
"""
    + _fwht("vv", "lane")
    + r"""
    float vm = max(max(metal::abs(vv[0]), metal::abs(vv[1])),
                   max(metal::abs(vv[2]), metal::abs(vv[3])));
    vm = simd_max(vm);
    float vs = max(vm / 7.0f, 1e-8f);
    float inv_vs = 1.0f / vs;
    int qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = int(metal::rint(vv[i] * inv_vs));
        qv[i] = clamp(q, -7, 7) + 8;
    }
    const int64_t base64 = int64_t(row) * 64 + lane * 2;
    v_q[base64 + 0] = static_cast<uint8_t>((qv[0] & 0xF) | ((qv[1] & 0xF) << 4));
    v_q[base64 + 1] = static_cast<uint8_t>((qv[2] & 0xF) | ((qv[3] & 0xF) << 4));
    if (lane == 0) v_s[row] = static_cast<half>(vs);
"""
)


_DEQUANTIZE_K8V4_SRC = (
    r"""
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int64_t base128 = int64_t(row) * 128 + lane * 4;
    const int64_t base64 = int64_t(row) * 64 + lane * 2;

    float ks = float(k_s[row]);
    float kv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] = float(k_q[base128 + i]) * ks;
"""
    + _fwht("kv", "lane")
    + r"""
    #pragma unroll
    for (int i = 0; i < 4; ++i) k_out[base128 + i] = static_cast<T>(kv[i]);

    float vs = float(v_s[row]);
    uint8_t b0 = v_q[base64 + 0];
    uint8_t b1 = v_q[base64 + 1];
    float vv[4];
    vv[0] = float(int(b0 & 0xF) - 8) * vs;
    vv[1] = float(int(b0 >> 4) - 8) * vs;
    vv[2] = float(int(b1 & 0xF) - 8) * vs;
    vv[3] = float(int(b1 >> 4) - 8) * vs;
"""
    + _fwht("vv", "lane")
    + r"""
    #pragma unroll
    for (int i = 0; i < 4; ++i) v_out[base128 + i] = static_cast<T>(vv[i]);
"""
)


_FULL_K8V4_PASS1_SRC = (
    r"""
    const int N = meta[0], L = meta[2];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int simd_lid = thread_index_in_simdgroup;
    const int g_tot = simdgroup_index_in_threadgroup;
    const int c = g_tot % G, l = g_tot / G;
    const int kv_head = tid.x, batch = tid.y, block = tid.z, blocks = tpg.z;
    const int num_q = tpg.x * G;
    const int base_head = batch * num_q + kv_head * G;
    const int qpos = N - L + l;
    const int chunk = (N + blocks - 1) / blocks;
    const int kstart = block * chunk, kend = min(qpos + 1, min(N, kstart + chunk));
    const int sub = (chunk + G - 1) / G;
    const int s0 = kstart + c * sub, s1 = min(kend, s0 + sub);

    const int64_t kq_s2 = k_q_strides[2];
    const int64_t ks_s2 = k_s_strides[2];
    const int64_t vq_s2 = v_q_strides[2];
    const int64_t vs_s2 = v_s_strides[2];

    const device int8_t* kqp = k_q + int64_t(batch) * k_q_strides[0] + kv_head * k_q_strides[1] + int64_t(s0) * kq_s2 + simd_lid * 4;
    const device half* ksp = k_s + int64_t(batch) * k_s_strides[0] + kv_head * k_s_strides[1] + int64_t(s0) * ks_s2;
    const device uint8_t* vqp = v_q + int64_t(batch) * v_q_strides[0] + kv_head * v_q_strides[1] + int64_t(s0) * vq_s2 + simd_lid * 2;
    const device half* vsp = v_s + int64_t(batch) * v_s_strides[0] + kv_head * v_s_strides[1] + int64_t(s0) * vs_s2;

    float q[G][4];
    for (int j = 0; j < G; j++) {
        float qv[4];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            qv[i] = SCALE * float(queries[((base_head + j) * L + l) * 128 + simd_lid * 4 + i]);
"""
    + _fwht("qv", "simd_lid")
    + r"""
        #pragma unroll
        for (int i = 0; i < 4; i++) q[j][i] = qv[i];
    }
    float rq[G];
    for (int j = 0; j < G; j++)
        rq[j] = simd_lid < D_REL ? float(r[(int64_t(l) * num_q + base_head + j) * D_REL + simd_lid]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; j++) {
        mx_[j] = -INFINITY; se[j] = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) o[j][i] = 0;
    }

    for (int t = s0; t < s1; t++) {
        float ks = float(*ksp);
        float vs = float(*vsp);
        float kr[4], vr[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) kr[i] = float(kqp[i]) * ks;
        uint8_t b0 = vqp[0], b1 = vqp[1];
        vr[0] = float(int(b0 & 0xF) - 8) * vs;
        vr[1] = float(int(b0 >> 4) - 8) * vs;
        vr[2] = float(int(b1 & 0xF) - 8) * vs;
        vr[3] = float(int(b1 >> 4) - 8) * vs;
        kqp += kq_s2; ksp += ks_s2;
        vqp += vq_s2; vsp += vs_s2;

        const int dist = qpos - t;
        for (int j = 0; j < G; j++) {
            float score = 0;
            #pragma unroll
            for (int i = 0; i < 4; i++) score += q[j][i] * kr[i];
            score = simd_sum(score);
            if (dist < REL) {
                float b = simd_sum(simd_lid < D_REL ? rq[j] * float(rel_table[dist * D_REL + simd_lid]) : 0.0f);
                score += float(static_cast<T>(b));
            }
            float new_max = max(mx_[j], score);
            float factor = fast::exp(mx_[j] - new_max);
            float e = fast::exp(score - new_max);
            mx_[j] = new_max;
            se[j] = se[j] * factor + e;
            #pragma unroll
            for (int i = 0; i < 4; i++) o[j][i] = o[j][i] * factor + e * vr[i];
        }
    }
    const int parts = blocks * G, part = block * G + c;
    for (int j = 0; j < G; j++) {
        const int row = (base_head + j) * L + l;
        device float* op = partials + (int64_t(row) * parts + part) * 128 + simd_lid * 4;
        #pragma unroll
        for (int i = 0; i < 4; i++) op[i] = o[j][i];
        if (simd_lid == 0) { sums[row * parts + part] = se[j]; maxs[row * parts + part] = mx_[j]; }
    }
"""
)


_FULL_K8V4_PASS1_SHARED_SRC = (
    r"""
    const int N = meta[0], L = meta[2];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int lane = thread_index_in_simdgroup;
    const int l = simdgroup_index_in_threadgroup;
    const int kv_head = tid.x, batch = tid.y, block = tid.z, blocks = tpg.z;
    const int num_q = tpg.x * G;
    const int base_head = batch * num_q + kv_head * G;
    const int qpos = N - L + l;
    const int chunk = (N + blocks - 1) / blocks;
    const int kstart = block * chunk;
    const int kend_max = min(N, kstart + chunk);

    const int64_t kq_s2 = k_q_strides[2];
    const int64_t ks_s2 = k_s_strides[2];
    const int64_t vq_s2 = v_q_strides[2];
    const int64_t vs_s2 = v_s_strides[2];

    const device int8_t* kq_base = k_q + int64_t(batch) * k_q_strides[0] + kv_head * k_q_strides[1] + lane * 4;
    const device half* ks_base = k_s + int64_t(batch) * k_s_strides[0] + kv_head * k_s_strides[1];
    const device uint8_t* vq_base = v_q + int64_t(batch) * v_q_strides[0] + kv_head * v_q_strides[1] + lane * 2;
    const device half* vs_base = v_s + int64_t(batch) * v_s_strides[0] + kv_head * v_s_strides[1];

    float q[G][4];
    for (int j = 0; j < G; ++j) {
        float qv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            qv[i] = SCALE * float(queries[((base_head + j) * L + l) * 128 + lane * 4 + i]);
"""
    + _fwht("qv", "lane")
    + r"""
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[j][i] = qv[i];
    }
    float rq[G];
    for (int j = 0; j < G; ++j)
        rq[j] = lane < D_REL ? float(r[(int64_t(l) * num_q + base_head + j) * D_REL + lane]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; ++j) {
        mx_[j] = -INFINITY; se[j] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    }

    threadgroup half k_tile[16][128];
    threadgroup half v_tile[16][128];

    for (int t_base = kstart; t_base < kend_max; t_base += 16) {
        // All L SIMD groups cooperatively load 16 KV tokens ONCE into SRAM (L x DRAM reuse!)
        for (int u = l; u < 16; u += L) {
            int t = t_base + u;
            if (t < kend_max) {
                const device int8_t* kqp = kq_base + int64_t(t) * kq_s2;
                const device uint8_t* vqp = vq_base + int64_t(t) * vq_s2;
                float ks = float(ks_base[int64_t(t) * ks_s2]);
                float vs = float(vs_base[int64_t(t) * vs_s2]);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    k_tile[u][lane * 4 + i] = static_cast<half>(float(kqp[i]) * ks);
                uint8_t b0 = vqp[0], b1 = vqp[1];
                v_tile[u][lane * 4 + 0] = static_cast<half>(float(int(b0 & 0xF) - 8) * vs);
                v_tile[u][lane * 4 + 1] = static_cast<half>(float(int(b0 >> 4) - 8) * vs);
                v_tile[u][lane * 4 + 2] = static_cast<half>(float(int(b1 & 0xF) - 8) * vs);
                v_tile[u][lane * 4 + 3] = static_cast<half>(float(int(b1 >> 4) - 8) * vs);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int u_end = min(16, min(kend_max, qpos + 1) - t_base);
        for (int u = 0; u < u_end; ++u) {
            int t = t_base + u;
            float kr[4], vr[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                kr[i] = float(k_tile[u][lane * 4 + i]);
                vr[i] = float(v_tile[u][lane * 4 + i]);
            }
            const int dist = qpos - t;
            for (int j = 0; j < G; ++j) {
                float score = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) score += q[j][i] * kr[i];
                score = simd_sum(score);
                if (dist < REL) {
                    float b = simd_sum(lane < D_REL ? rq[j] * float(rel_table[dist * D_REL + lane]) : 0.0f);
                    score += float(static_cast<T>(b));
                }
                float new_max = max(mx_[j], score);
                float factor = fast::exp(mx_[j] - new_max);
                float e = fast::exp(score - new_max);
                mx_[j] = new_max;
                se[j] = se[j] * factor + e;
                #pragma unroll
                for (int i = 0; i < 4; ++i) o[j][i] = o[j][i] * factor + e * vr[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int j = 0; j < G; ++j) {
        const int row = (base_head + j) * L + l;
        device float* op = partials + (int64_t(row) * blocks + block) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = o[j][i];
        if (lane == 0) { sums[row * blocks + block] = se[j]; maxs[row * blocks + block] = mx_[j]; }
    }
"""
)


_FULL_K8V4_PASS2_SRC = (
    r"""
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int parts = meta[1], L = meta[2];
    const int l = row % L, h = (row / L) % NH, b = row / (L * NH);
    const device T* yr = y + (int64_t(b) * L + l) * YW;
    const device float* m = maxs + row * parts;
    const device float* s = sums + row * parts;
    float sink = (O_SINK >= 0) ? float(yr[O_SINK + h]) : sinks[row];
    float M = sink;
    for (int k = 0; k < parts; k++) M = max(M, m[k]);
    float denom = fast::exp(sink - M);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = 0; k < parts; k++) {
        float w = (m[k] == -INFINITY) ? 0.0f : fast::exp(m[k] - M);
        denom += w * s[k];
        const device float* pp = partials + (int64_t(row) * parts + k) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] += w * pp[i];
    }
    float inv_denom = 1.0f / denom;
    float a[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) a[i] = acc[i] * inv_denom;
"""
    + _fwht("a", "lane")
    + r"""
    int64_t out_base = ((int64_t(b) * L + l) * NH + h) * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float av = float(static_cast<T>(a[i]));
        float g = float(yr[O_GATE + h * 128 + lane * 4 + i]);
        float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
        float sg = g < 0 ? 1.0f - sy : sy;
        out[out_base + i] = static_cast<T>(av * sg);
    }
"""
)


_PREFILL_K8V4_GATED_SRC = (
    r"""
    const int N = meta[0], L = meta[1];
    const int kv_head = threadgroup_position_in_grid.x;
    const int q_blk = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int sg = simdgroup_index_in_threadgroup;
    const int l_base = q_blk * 4;
    const int l = l_base + sg;
    const bool valid_l = (l < L);
    const int num_q = threadgroups_per_grid.x * G;
    const int base_head = kv_head * G;
    const int qpos = (N - L) + l;
    const int qpos_max = min(N - 1, (N - L) + l_base + 3);

    const int64_t kq_s2 = k_q_strides[2];
    const int64_t ks_s2 = k_s_strides[2];
    const int64_t vq_s2 = v_q_strides[2];
    const int64_t vs_s2 = v_s_strides[2];
    const device int8_t* kq_base = k_q + int64_t(kv_head) * k_q_strides[1] + lane * 4;
    const device half* ks_base = k_s + int64_t(kv_head) * k_s_strides[1];
    const device uint8_t* vq_base = v_q + int64_t(kv_head) * v_q_strides[1] + lane * 2;
    const device half* vs_base = v_s + int64_t(kv_head) * v_s_strides[1];

    float q[G][4];
    float rq[G];
    if (valid_l) {
        for (int j = 0; j < G; ++j) {
            float qv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                qv[i] = SCALE * float(queries[((base_head + j) * L + l) * 128 + lane * 4 + i]);
"""
    + _fwht("qv", "lane")
    + r"""
            #pragma unroll
            for (int i = 0; i < 4; ++i) q[j][i] = qv[i];
            rq[j] = lane < D_REL ? float(r[(int64_t(l) * num_q + base_head + j) * D_REL + lane]) : 0.0f;
        }
    }

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; ++j) {
        mx_[j] = -INFINITY; se[j] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    }

    threadgroup half k_tile[16][128];
    threadgroup half v_tile[16][128];

    for (int t_base = 0; t_base <= qpos_max; t_base += 16) {
        // 4 SIMD groups cooperatively load 16 KV tokens (4 tokens per SIMD group)
        for (int u = sg; u < 16; u += 4) {
            int t = t_base + u;
            if (t <= qpos_max) {
                const device int8_t* kqp = kq_base + int64_t(t) * kq_s2;
                const device uint8_t* vqp = vq_base + int64_t(t) * vq_s2;
                float ks = float(ks_base[int64_t(t) * ks_s2]);
                float vs = float(vs_base[int64_t(t) * vs_s2]);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    k_tile[u][lane * 4 + i] = static_cast<half>(float(kqp[i]) * ks);
                uint8_t b0 = vqp[0], b1 = vqp[1];
                v_tile[u][lane * 4 + 0] = static_cast<half>(float(int(b0 & 0xF) - 8) * vs);
                v_tile[u][lane * 4 + 1] = static_cast<half>(float(int(b0 >> 4) - 8) * vs);
                v_tile[u][lane * 4 + 2] = static_cast<half>(float(int(b1 & 0xF) - 8) * vs);
                v_tile[u][lane * 4 + 3] = static_cast<half>(float(int(b1 >> 4) - 8) * vs);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_l) {
            int u_end = min(16, qpos - t_base + 1);
            for (int u = 0; u < u_end; ++u) {
                int t = t_base + u;
                float kr[4], vr[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kr[i] = float(k_tile[u][lane * 4 + i]);
                    vr[i] = float(v_tile[u][lane * 4 + i]);
                }
                int dist = qpos - t;
                for (int j = 0; j < G; ++j) {
                    float score = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) score += q[j][i] * kr[i];
                    score = simd_sum(score);
                    if (dist < REL) {
                        float b = simd_sum(lane < D_REL ? rq[j] * float(rel_table[dist * D_REL + lane]) : 0.0f);
                        score += float(static_cast<T>(b));
                    }
                    float new_max = max(mx_[j], score);
                    float factor = fast::exp(mx_[j] - new_max);
                    float e = fast::exp(score - new_max);
                    mx_[j] = new_max;
                    se[j] = se[j] * factor + e;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) o[j][i] = o[j][i] * factor + e * vr[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_l) {
        const device T* yr = y + int64_t(l) * YW;
        for (int j = 0; j < G; ++j) {
            int h = base_head + j;
            float sink = float(yr[O_SINK + h]);
            float M = max(mx_[j], sink);
            float w_kv = (mx_[j] == -INFINITY) ? 0.0f : fast::exp(mx_[j] - M);
            float denom = fast::exp(sink - M) + w_kv * se[j];
            float inv_denom = w_kv / denom;
            float a[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = o[j][i] * inv_denom;
"""
    + _fwht("a", "lane")
    + r"""
            int64_t out_base = (int64_t(l) * num_q + h) * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float av = float(static_cast<T>(a[i]));
                float g = float(yr[O_GATE + h * 128 + lane * 4 + i]);
                float sy = 1.0f / (1.0f + metal::exp(-metal::abs(g)));
                float sg = g < 0 ? 1.0f - sy : sy;
                out[out_base + i] = static_cast<T>(av * sg);
            }
        }
    }
"""
)


def _get_kernels():
    if "quant" not in _KERNELS:
        scale_str = f"{128 ** -0.5:.9e}f"
        _KERNELS["quant"] = mx.fast.metal_kernel(
            name="inkling_turbo_hadamard_k8v4_quant",
            input_names=["k_in", "v_in"],
            output_names=["k_q", "k_s", "v_q", "v_s"],
            source=_QUANTIZE_K8V4_SRC,
        )
        _KERNELS["dequant"] = mx.fast.metal_kernel(
            name="inkling_turbo_hadamard_k8v4_dequant",
            input_names=["k_q", "k_s", "v_q", "v_s"],
            output_names=["k_out", "v_out"],
            source=_DEQUANTIZE_K8V4_SRC,
        )
        _KERNELS["full_p1"] = mx.fast.metal_kernel(
            name="inkling_turbo_full_k8v4_p1",
            input_names=["queries", "k_q", "k_s", "v_q", "v_s", "r", "rel_table", "meta"],
            output_names=["partials", "sums", "maxs"],
            source=_FULL_K8V4_PASS1_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
        _KERNELS["full_p1_shared"] = mx.fast.metal_kernel(
            name="inkling_turbo_full_k8v4_p1_shared",
            input_names=["queries", "k_q", "k_s", "v_q", "v_s", "r", "rel_table", "meta"],
            output_names=["partials", "sums", "maxs"],
            source=_FULL_K8V4_PASS1_SHARED_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
        _KERNELS["full_p2"] = mx.fast.metal_kernel(
            name="inkling_turbo_full_k8v4_p2",
            input_names=["partials", "sums", "maxs", "sinks", "y", "meta"],
            output_names=["out"],
            source=_FULL_K8V4_PASS2_SRC,
        )
        _KERNELS["prefill"] = mx.fast.metal_kernel(
            name="inkling_turbo_prefill_k8v4_gated",
            input_names=["queries", "k_q", "k_s", "v_q", "v_s", "r", "rel_table", "y", "meta"],
            output_names=["out"],
            source=_PREFILL_K8V4_GATED_SRC.replace("SCALE", scale_str),
            ensure_row_contiguous=False,
        )
    return (
        _KERNELS["quant"],
        _KERNELS["dequant"],
        _KERNELS["full_p1"],
        _KERNELS["full_p1_shared"],
        _KERNELS["full_p2"],
        _KERNELS["prefill"],
    )


def hadamard_k8v4_quantize(
    k: mx.array, v: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Rotate (B, KV, L, 128) K and V with FWHT-128 and quantize to INT8 K + 4-bit packed V."""
    b, kv, length, d = k.shape
    if d != 128:
        raise ValueError(f"hadamard_k8v4_quantize requires head_dim=128, got {d}")
    quant_k, _, _, _, _, _ = _get_kernels()
    rows = b * kv * length
    k_q, k_s, v_q, v_s = quant_k(
        inputs=[mx.contiguous(k), mx.contiguous(v)],
        template=[("T", k.dtype)],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (b, kv, length, 128),
            (b, kv, length, 1),
            (b, kv, length, 64),
            (b, kv, length, 1),
        ],
        output_dtypes=[mx.int8, mx.float16, mx.uint8, mx.float16],
    )
    return k_q, k_s, v_q, v_s


def hadamard_k8v4_dequantize(
    k_q: mx.array,
    k_s: mx.array,
    v_q: mx.array,
    v_s: mx.array,
    out_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Dequantize and inverse-FWHT-128 (B, KV, N, *) k8v4 cache back to FP16/BF16."""
    b, kv, n, _ = k_q.shape
    _, dequant_k, _, _, _, _ = _get_kernels()
    rows = b * kv * n
    k_out, v_out = dequant_k(
        inputs=[mx.contiguous(k_q), mx.contiguous(k_s), mx.contiguous(v_q), mx.contiguous(v_s)],
        template=[("T", out_dtype)],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, kv, n, 128), (b, kv, n, 128)],
        output_dtypes=[out_dtype, out_dtype],
    )
    return k_out, v_out


def full_decode_attention_k8v4_gated(
    q: mx.array,
    k_q: mx.array,
    k_s: mx.array,
    v_q: mx.array,
    v_s: mx.array,
    n: int,
    r: mx.array,
    rel_table: mx.array,
    sinks: Optional[mx.array],
    y: mx.array,
    o_gate: int,
    o_sink: Optional[int] = None,
    meta: Optional[mx.array] = None,
) -> mx.array:
    """Split-K flash decode / verify (L <= 16) over FWHT-128 rotated k8v4 Global KV Cache."""
    b, h, length, d = q.shape
    kv = k_q.shape[1]
    g = h // kv
    _, _, full_p1, full_p1_shared, full_p2, _ = _get_kernels()
    if length > 8 or (length > 1 and n >= 4096):
        # Batch-Shared KV Load: supports L=1..16 (<=512 threads/TG) and 1 KV DRAM read shared via SRAM tile!
        blocks = max(1, min(128, (n + 511) // 512))
        parts = blocks
        meta_run = mx.array([n, parts, length], mx.int32)
        partials, sums, maxs = full_p1_shared(
            inputs=[
                mx.contiguous(q.reshape(b * h, length, d)),
                k_q,
                k_s,
                v_q,
                v_s,
                r,
                rel_table,
                meta_run,
            ],
            template=[
                ("T", q.dtype),
                ("G", g),
                ("REL", rel_table.shape[0]),
                ("D_REL", rel_table.shape[1]),
            ],
            grid=(kv * 32, b * length, blocks),
            threadgroup=(32, length, 1),
            output_shapes=[
                (b * h * length, parts, d),
                (b * h * length, parts),
                (b * h * length, parts),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        meta = meta_run
    else:
        blocks = max(1, min(128, (n + 511) // 512))
        parts = blocks * g
        if meta is None or blocks > 32:
            meta = mx.array([n, parts, length], mx.int32)
        partials, sums, maxs = full_p1(
            inputs=[
                mx.contiguous(q.reshape(b * h, length, d)),
                k_q,
                k_s,
                v_q,
                v_s,
                r,
                rel_table,
                meta,
            ],
            template=[
                ("T", q.dtype),
                ("G", g),
                ("REL", rel_table.shape[0]),
                ("D_REL", rel_table.shape[1]),
            ],
            grid=(kv * 32, b * g * length, blocks),
            threadgroup=(32, g * length, 1),
            output_shapes=[
                (b * h * length, parts, d),
                (b * h * length, parts),
                (b * h * length, parts),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    o_sink_val = -1 if o_sink is None else int(o_sink)
    sinks_in = (
        _dummy_sink(q.dtype)
        if o_sink_val >= 0 or sinks is None
        else mx.contiguous(sinks.reshape(b * h * length).astype(mx.float32))
    )
    return full_p2(
        inputs=[partials, sums, maxs, sinks_in, y, meta],
        template=[
            ("T", q.dtype),
            ("NH", h),
            ("YW", y.shape[-1]),
            ("O_GATE", o_gate),
            ("O_SINK", o_sink_val),
        ],
        grid=(32, b * h * length, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]


_PAGE_BOUNDS_K8V4_SRC = r"""
    const int start_page = meta[0], num_pages = meta[1], valid_len = meta[2];
    const int row = threadgroup_position_in_grid.y;
    const int kv_head = row / num_pages;
    const int local_p = row % num_pages;
    const int page = start_page + local_p;
    const int lane = thread_index_in_simdgroup;

    const int t0 = page * 64;
    const int t1 = min(valid_len, t0 + 64);
    const int64_t kq_s2 = k_q_strides[2];
    const int64_t ks_s2 = k_s_strides[2];
    const device int8_t* kq_base = k_q + int64_t(kv_head) * k_q_strides[1] + lane * 4;
    const device half* ks_base = k_s + int64_t(kv_head) * k_s_strides[1];

    float mn[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    float mx[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    for (int t = t0; t < t1; ++t) {
        float ks = float(ks_base[int64_t(t) * ks_s2]);
        const device int8_t* kp = kq_base + int64_t(t) * kq_s2;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = float(kp[i]) * ks;
            mn[i] = min(mn[i], v);
            mx[i] = max(mx[i], v);
        }
    }
    const int64_t out_base = int64_t(row) * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p_min[out_base + i] = static_cast<half>(t0 < t1 ? mn[i] : 0.0f);
        p_max[out_base + i] = static_cast<half>(t0 < t1 ? mx[i] : 0.0f);
    }
"""


_ROTATE_Q_SRC = (
    r"""
    const int row = threadgroup_position_in_grid.y;
    const int lane = thread_index_in_simdgroup;
    const int64_t base = int64_t(row) * 128 + lane * 4;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = SCALE * float(q_in[base + i]);
"""
    + _fwht("qv", "lane")
    + r"""
    #pragma unroll
    for (int i = 0; i < 4; ++i) q_out[base + i] = qv[i];
"""
)


_SCORE_PAGES_K8V4_SRC = r"""
    const int num_pages = meta[0], L = meta[1];
    const int row = threadgroup_position_in_grid.y;
    const int kv_head = row / num_pages;
    const int page = row % num_pages;
    const int lane = thread_index_in_simdgroup;

    // Always retain anchor pages (0..1) and local 1024-token window (last 16 pages)
    if (page < 2 || page >= num_pages - 16) {
        if (lane == 0) {
            scores_a[row] = 1e30f;
            scores_b[row] = -1e30f;
        }
        return;
    }

    const int64_t p_off = int64_t(kv_head) * p_min_strides[1] + int64_t(page) * p_min_strides[2] + lane * 4;
    float mn[4], mx[4], mid[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mn[i] = float(p_min[p_off + i]);
        mx[i] = float(p_max[p_off + i]);
        mid[i] = 0.5f * (mn[i] + mx[i]);
    }

    const int base_head = kv_head * G;
    float best_a = -INFINITY;
    float best_b = -INFINITY;
    for (int j = 0; j < G; ++j) {
        for (int l = 0; l < L; ++l) {
            const device float* qp = q_rot + int64_t((base_head + j) * L + l) * 128 + lane * 4;
            float sa = 0.0f;
            float sb = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float qv = qp[i];
                sa += max(qv * mn[i], qv * mx[i]);
                sb += qv * mid[i];
            }
            sa = simd_sum(sa);
            sb = simd_sum(sb);
            best_a = max(best_a, sa);
            best_b = max(best_b, sb);
        }
    }
    if (lane == 0) {
        scores_a[row] = best_a;
        scores_b[row] = best_b;
    }
"""


_FULL_K8V4_PASS1_SPARSE_SRC = (
    r"""
    const int N = meta[0], L = meta[2], K_PAGES = meta[3];
    const uint3 tid = threadgroup_position_in_grid;
    const uint3 tpg = threadgroups_per_grid;
    const int lane = thread_index_in_simdgroup;
    const int l = simdgroup_index_in_threadgroup;
    const int kv_head = tid.x, batch = tid.y, block = tid.z, blocks = tpg.z;
    const int num_q = tpg.x * G;
    const int base_head = batch * num_q + kv_head * G;
    const int qpos = N - L + l;

    const int p_chunk = (K_PAGES + blocks - 1) / blocks;
    const int p0 = block * p_chunk;
    const int p1 = min(K_PAGES, p0 + p_chunk);

    const int64_t kq_s2 = k_q_strides[2];
    const int64_t ks_s2 = k_s_strides[2];
    const int64_t vq_s2 = v_q_strides[2];
    const int64_t vs_s2 = v_s_strides[2];

    const device int8_t* kq_base = k_q + int64_t(batch) * k_q_strides[0] + kv_head * k_q_strides[1] + lane * 4;
    const device half* ks_base = k_s + int64_t(batch) * k_s_strides[0] + kv_head * k_s_strides[1];
    const device uint8_t* vq_base = v_q + int64_t(batch) * v_q_strides[0] + kv_head * v_q_strides[1] + lane * 2;
    const device half* vs_base = v_s + int64_t(batch) * v_s_strides[0] + kv_head * v_s_strides[1];

    float q[G][4];
    for (int j = 0; j < G; ++j) {
        const device float* qp = q_rot + int64_t((base_head + j) * L + l) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[j][i] = qp[i];
    }
    float rq[G];
    for (int j = 0; j < G; ++j)
        rq[j] = lane < D_REL ? float(r[(int64_t(l) * num_q + base_head + j) * D_REL + lane]) : 0.0f;

    float mx_[G], se[G], o[G][4];
    for (int j = 0; j < G; ++j) {
        mx_[j] = -INFINITY; se[j] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[j][i] = 0.0f;
    }

    threadgroup half k_tile[16][128];
    threadgroup half v_tile[16][128];

    for (int pi = p0; pi < p1; ++pi) {
        const int page = page_ids[kv_head * K_PAGES + pi];
        const int page_start = page * 64;
        const int page_end = min(N, page_start + 64);
        for (int t_base = page_start; t_base < page_end; t_base += 16) {
            for (int u = l; u < 16; u += L) {
                int t = t_base + u;
                if (t < page_end) {
                    const device int8_t* kqp = kq_base + int64_t(t) * kq_s2;
                    const device uint8_t* vqp = vq_base + int64_t(t) * vq_s2;
                    float ks = float(ks_base[int64_t(t) * ks_s2]);
                    float vs = float(vs_base[int64_t(t) * vs_s2]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        k_tile[u][lane * 4 + i] = static_cast<half>(float(kqp[i]) * ks);
                    uint8_t b0 = vqp[0], b1 = vqp[1];
                    v_tile[u][lane * 4 + 0] = static_cast<half>(float(int(b0 & 0xF) - 8) * vs);
                    v_tile[u][lane * 4 + 1] = static_cast<half>(float(int(b0 >> 4) - 8) * vs);
                    v_tile[u][lane * 4 + 2] = static_cast<half>(float(int(b1 & 0xF) - 8) * vs);
                    v_tile[u][lane * 4 + 3] = static_cast<half>(float(int(b1 >> 4) - 8) * vs);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int u_end = min(16, min(page_end, qpos + 1) - t_base);
            for (int u = 0; u < u_end; ++u) {
                int t = t_base + u;
                float kr[4], vr[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kr[i] = float(k_tile[u][lane * 4 + i]);
                    vr[i] = float(v_tile[u][lane * 4 + i]);
                }
                const int dist = qpos - t;
                for (int j = 0; j < G; ++j) {
                    float score = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) score += q[j][i] * kr[i];
                    score = simd_sum(score);
                    if (dist < REL) {
                        float b = simd_sum(lane < D_REL ? rq[j] * float(rel_table[dist * D_REL + lane]) : 0.0f);
                        score += float(static_cast<T>(b));
                    }
                    float new_max = max(mx_[j], score);
                    float factor = fast::exp(mx_[j] - new_max);
                    float e = fast::exp(score - new_max);
                    mx_[j] = new_max;
                    se[j] = se[j] * factor + e;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) o[j][i] = o[j][i] * factor + e * vr[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (int j = 0; j < G; ++j) {
        const int row = (base_head + j) * L + l;
        device float* op = partials + (int64_t(row) * blocks + block) * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = o[j][i];
        if (lane == 0) { sums[row * blocks + block] = se[j]; maxs[row * blocks + block] = mx_[j]; }
    }
"""
)


def _get_sparse_kernels():
    if "page_bounds" not in _KERNELS:
        scale_str = f"{128 ** -0.5:.9e}f"
        _KERNELS["page_bounds"] = mx.fast.metal_kernel(
            name="inkling_turbo_k8v4_page_bounds",
            input_names=["k_q", "k_s", "meta"],
            output_names=["p_min", "p_max"],
            source=_PAGE_BOUNDS_K8V4_SRC,
            ensure_row_contiguous=False,
        )
        _KERNELS["rotate_q"] = mx.fast.metal_kernel(
            name="inkling_turbo_fwht_rotate_q",
            input_names=["q_in"],
            output_names=["q_out"],
            source=_ROTATE_Q_SRC.replace("SCALE", scale_str),
        )
        _KERNELS["score_pages"] = mx.fast.metal_kernel(
            name="inkling_turbo_k8v4_score_pages_dual",
            input_names=["q_rot", "p_min", "p_max", "meta"],
            output_names=["scores_a", "scores_b"],
            source=_SCORE_PAGES_K8V4_SRC,
            ensure_row_contiguous=False,
        )
        _KERNELS["full_p1_sparse"] = mx.fast.metal_kernel(
            name="inkling_turbo_full_k8v4_p1_sparse",
            input_names=["q_rot", "k_q", "k_s", "v_q", "v_s", "page_ids", "r", "rel_table", "meta"],
            output_names=["partials", "sums", "maxs"],
            source=_FULL_K8V4_PASS1_SPARSE_SRC,
            ensure_row_contiguous=False,
        )
    return (
        _KERNELS["page_bounds"],
        _KERNELS["rotate_q"],
        _KERNELS["score_pages"],
        _KERNELS["full_p1_sparse"],
    )


def hadamard_k8v4_page_bounds(
    k_q: mx.array,
    k_s: mx.array,
    start_page: int,
    num_pages: int,
    valid_len: int,
) -> tuple[mx.array, mx.array]:
    """Compute per-64-token page (p_min, p_max) bounds in Hadamard space for [start_page..start_page+num_pages)."""
    b, kv = k_q.shape[0], k_q.shape[1]
    bounds_k, _, _, _ = _get_sparse_kernels()
    meta = mx.array([start_page, num_pages, valid_len], mx.int32)
    p_min, p_max = bounds_k(
        inputs=[k_q, k_s, meta],
        grid=(32, kv * num_pages, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, kv, num_pages, 128), (b, kv, num_pages, 128)],
        output_dtypes=[mx.float16, mx.float16],
    )
    return p_min, p_max


def full_decode_attention_k8v4_sparse_gated(
    q: mx.array,
    k_q: mx.array,
    k_s: mx.array,
    v_q: mx.array,
    v_s: mx.array,
    p_min: mx.array,
    p_max: mx.array,
    n: int,
    sparse_budget: int,
    r: mx.array,
    rel_table: mx.array,
    sinks: Optional[mx.array],
    y: mx.array,
    o_gate: int,
    o_sink: Optional[int] = None,
) -> mx.array:
    """Quest-style 64-token Page-Level Top-K Sparse Global Decode over FWHT-128 k8v4 KV Cache."""
    b, h, length, d = q.shape
    kv = k_q.shape[1]
    g = h // kv
    num_pages = (n + 63) // 64
    k_pages = max(20, min(num_pages, (sparse_budget + 63) // 64))
    if k_pages >= num_pages:
        return full_decode_attention_k8v4_gated(
            q, k_q, k_s, v_q, v_s, n, r, rel_table, sinks, y, o_gate, o_sink=o_sink
        )

    _, rotate_q_k, score_pages_k, full_p1_sparse = _get_sparse_kernels()
    _, _, _, _, full_p2, _ = _get_kernels()

    q_flat = mx.contiguous(q.reshape(b * h * length, d))
    q_rot = rotate_q_k(
        inputs=[q_flat],
        template=[("T", q.dtype)],
        grid=(32, b * h * length, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b * h * length, d)],
        output_dtypes=[mx.float32],
    )[0]

    score_meta = mx.array([num_pages, length], mx.int32)
    scores_a, scores_b = score_pages_k(
        inputs=[q_rot, p_min, p_max, score_meta],
        template=[("G", g)],
        grid=(32, kv * num_pages, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(kv, num_pages), (kv, num_pages)],
        output_dtypes=[mx.float32, mx.float32],
    )

    # Dual-Channel selection (zero extra KV bytes):
    # - Channel A (upper bound) captures isolated needles / passkeys + 18 fixed anchor/local pages
    # - Channel B (box midpoint centroid) captures multi-token semantic passages without noisy-box bias
    n_fixed = min(18, num_pages)
    cold_budget = max(0, k_pages - n_fixed)
    k_a = min(num_pages, n_fixed + cold_budget // 2)
    k_b = k_pages - k_a
    ids_a = mx.argpartition(-scores_a, k_a - 1, axis=-1)[:, :k_a].astype(mx.int32)
    if k_b > 0:
        rows = mx.arange(kv, dtype=mx.int32)[:, None]
        sel_mask = mx.zeros((kv, num_pages), dtype=mx.uint8)
        sel_mask = sel_mask.at[rows, ids_a].add(mx.array(1, dtype=mx.uint8))
        scores_b_masked = mx.where(sel_mask > 0, mx.array(-1e30, dtype=mx.float32), scores_b)
        ids_b = mx.argpartition(-scores_b_masked, k_b - 1, axis=-1)[:, :k_b].astype(mx.int32)
        page_ids = mx.concatenate([ids_a, ids_b], axis=-1)
    else:
        page_ids = ids_a
    blocks = max(1, min(16, k_pages))
    meta = mx.array([n, blocks, length, k_pages], mx.int32)

    partials, sums, maxs = full_p1_sparse(
        inputs=[
            q_rot,
            k_q,
            k_s,
            v_q,
            v_s,
            mx.contiguous(page_ids),
            r,
            rel_table,
            meta,
        ],
        template=[
            ("T", q.dtype),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("D_REL", rel_table.shape[1]),
        ],
        grid=(kv * 32, b * length, blocks),
        threadgroup=(32, length, 1),
        output_shapes=[
            (b * h * length, blocks, d),
            (b * h * length, blocks),
            (b * h * length, blocks),
        ],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    o_sink_val = -1 if o_sink is None else int(o_sink)
    sinks_in = (
        _dummy_sink(q.dtype)
        if o_sink_val >= 0 or sinks is None
        else mx.contiguous(sinks.reshape(b * h * length).astype(mx.float32))
    )
    return full_p2(
        inputs=[partials, sums, maxs, sinks_in, y, meta],
        template=[
            ("T", q.dtype),
            ("NH", h),
            ("YW", y.shape[-1]),
            ("O_GATE", o_gate),
            ("O_SINK", o_sink_val),
        ],
        grid=(32, b * h * length, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]


def prefill_attention_k8v4_gated(
    q: mx.array,
    k_q: mx.array,
    k_s: mx.array,
    v_q: mx.array,
    v_s: mx.array,
    n: int,
    r: mx.array,
    rel_table: mx.array,
    y: mx.array,
    o_gate: int,
    o_sink: int,
) -> mx.array:
    """Zero-dequant tiled chunked flash prefill directly over FWHT-128 k8v4 Global KV Cache."""
    b, h, length, d = q.shape
    if b != 1 or d != 128:
        raise ValueError(f"prefill_attention_k8v4_gated expects B=1, D=128, got B={b}, D={d}")
    kv = k_q.shape[1]
    g = h // kv
    _, _, _, _, _, prefill_k = _get_kernels()
    meta = mx.array([n, length], mx.int32)
    q_blocks = (length + 3) // 4
    return prefill_k(
        inputs=[
            mx.contiguous(q.reshape(h, length, d)),
            k_q,
            k_s,
            v_q,
            v_s,
            mx.contiguous(r),
            rel_table,
            y,
            meta,
        ],
        template=[
            ("T", q.dtype),
            ("G", g),
            ("REL", rel_table.shape[0]),
            ("D_REL", rel_table.shape[1]),
            ("YW", y.shape[-1]),
            ("O_GATE", o_gate),
            ("O_SINK", o_sink),
        ],
        grid=(kv * 32, q_blocks * 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, length, h * d)],
        output_dtypes=[q.dtype],
    )[0]
