# SPDX-License-Identifier: Apache-2.0
"""Verify-block L2-cache expert-ordered affine QMV kernel.

Adapted from oMLX (``omlx/patches/moe_verify_gather.py``, Apache-2.0).

A speculative verify block routes each token to its top-k experts, and
``mx.gather_qmm(..., sorted_indices=False)`` runs one quantized mat-vec per
``(row, expert)`` pair in routing order. Consecutive tokens often share experts,
so repeated expert weights are re-read from DRAM unless grouped by expert.

This kernel executes the exact same per-pair arithmetic as MLX's ``qmv_fast``
or ``qmv`` (chosen via ``qmv_fast_layout``), returning ``[P, N]`` directly in
unsorted pair order while scheduling threadgroups over ``order`` (sorted by
expert) before advancing to the next output tile so shared expert tiles stay
hot in L2 cache.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

MAX_PAIRS = 1024
_BITS = (2, 3, 4, 5, 6, 8)
_GROUP_SIZES = (32, 64, 128)

_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = __FAST__;
constant constexpr int PACK_FACTOR =
    (BITS == 3 || BITS == 5) ? 8 : (BITS == 6 ? 4 : 32 / BITS);
constant constexpr int BYTES_PER_PACK =
    ((BITS & (BITS - 1)) == 0) ? 4 : (BITS == 5 ? 5 : 3);
constant constexpr int PACKS_PER_THREAD = (FAST && BITS > 2) ? 2 : 1;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int BN = 8;

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}

template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  float sum = 0;
  if (BITS == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  } else if (BITS == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) +
          float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  for (int i = N; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = 0;
  }
  return sum;
}

inline float qdot_n(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum,
    int N) {
  float accum = 0;
  if (BITS == 2) {
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  } else if (BITS == 3) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  } else if (BITS == 5) {
    for (int i = 0; i < (N / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < (N / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * w[i];
    }
  }
  return scale * accum + sum * bias;
}
"""


def qmv_fast_layout(k: int, n: int, bits: int, *, gathered: bool = False) -> bool:
    """Mirror MLX's one-row affine ``qmv_fast`` vs ``qmv`` dispatch rule."""
    pack_factor = 8 if bits in (3, 5) else (4 if bits == 6 else 32 // bits)
    return (not gathered or n % 8 == 0) and k % (
        pack_factor * (1 if bits == 2 else 2) * 32
    ) == 0


_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int pair = int(order[threadgroup_position_in_grid.y]);
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    const int in_vec_size_g = K_SIZE / GS;
    const int out_row = int(threadgroup_position_in_grid.z) * BN +
        int(simd_gid) * RESULTS_PER_SIMDGROUP;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + size_t(out_row) * in_vec_size_w +
        int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
    const device T* sc = scales + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* bs = biases + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
    const device T* xp = x + size_t(pair / LHS_DIV) * K_SIZE +
        int(simd_lid) * VALUES_PER_THREAD;

    float x_thread[VALUES_PER_THREAD];
    float result[RESULTS_PER_SIMDGROUP] = {0};

    int k = 0;
    const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
    for (; k < full_limit; k += BLOCK_SIZE) {
      float sum = load_vector<T>(xp, x_thread);
      for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
        const device uint8_t* wl = ws + row * in_vec_size_w;
        float s = sc[row * in_vec_size_g];
        float b = bs[row * in_vec_size_g];
        result[row] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
      }
      ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
      sc += BLOCK_SIZE / GS;
      bs += BLOCK_SIZE / GS;
      xp += BLOCK_SIZE;
    }
    if (!FAST) {
      const int remaining = clamp(
          int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD),
          0,
          VALUES_PER_THREAD);
      if (remaining > 0) {
        float sum = load_vector_safe<T>(xp, x_thread, remaining);
        for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
          const device uint8_t* wl = ws + row * in_vec_size_w;
          float s = sc[row * in_vec_size_g];
          float b = bs[row * in_vec_size_g];
          result[row] += qdot_n(wl, x_thread, s, b, sum, remaining);
        }
      }
    }

    for (int row = 0; row < RESULTS_PER_SIMDGROUP; row++) {
      float v = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[size_t(pair) * N_SIZE + out_row + row] = static_cast<T>(v);
      }
    }
"""


_RANK_SOURCE = r"""
    const uint p = thread_position_in_grid.x;
    if (p >= N_PAIRS) return;
    const uint e = rhs[p];
    uint rank = 0;
    for (uint q = 0; q < N_PAIRS; ++q) {
      const uint f = rhs[q];
      rank += (f < e || (f == e && q < p)) ? 1u : 0u;
    }
    order[rank] = p;
"""


@cache
def _rank_kernel():
    return mx.fast.metal_kernel(
        name="inkling_turbo_moe_verify_pair_rank",
        input_names=["rhs"],
        output_names=["order"],
        source=_RANK_SOURCE,
    )


def pair_order(rhs: mx.array) -> mx.array:
    """Return pair indices sorted by ``(expert, pair_idx)`` for ``P <= 1024``."""
    pairs = int(rhs.shape[0])
    if pairs > MAX_PAIRS:
        raise ValueError(f"pair_order supports at most {MAX_PAIRS} pairs, got {pairs}")
    return _rank_kernel()(
        inputs=[rhs.astype(mx.uint32)],
        template=[("N_PAIRS", pairs)],
        grid=(((pairs + 31) // 32) * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(pairs,)],
        output_dtypes=[mx.uint32],
    )[0]


@cache
def _identity_inverse_cached(n: int) -> mx.array:
    arr = mx.arange(n, dtype=mx.uint32)
    mx.eval(arr)
    return arr


def identity_inverse(n: int) -> mx.array:
    """Cached ``mx.arange(n, dtype=mx.uint32)`` for unsorted verify outputs."""
    return _identity_inverse_cached(int(n))


_B2_GS64_VPT8_SOURCE = r"""
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int pair = int(order[threadgroup_position_in_grid.y]);
    const size_t expert = size_t(rhs[pair]);

    const int in_vec_size_w = K_SIZE / 4;
    const int in_vec_size_g = K_SIZE / 64;
    const int out_row = int(threadgroup_position_in_grid.z) * 8 + int(simd_gid) * 4;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + size_t(out_row) * in_vec_size_w +
        int(simd_lid) * 2;
    const device T* sc = scales + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + (int(simd_lid) >> 3);
    const device T* bs = biases + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + (int(simd_lid) >> 3);
    const device T* xp = x + size_t(pair / LHS_DIV) * K_SIZE + int(simd_lid) * 8;

    float result[4] = {0, 0, 0, 0};
    int k = 0;
    for (; k + 256 <= K_SIZE; k += 256) {
      float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
      float x4 = float(xp[4]), x5 = float(xp[5]), x6 = float(xp[6]), x7 = float(xp[7]);
      float sum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      x1 *= 0.25f; x2 *= 0.0625f; x3 *= 0.015625f;
      x5 *= 0.25f; x6 *= 0.0625f; x7 *= 0.015625f;
      for (int row = 0; row < 4; row++) {
        uint16_t packed = *(const device uint16_t*)(ws + row * in_vec_size_w);
        uint b0 = packed & 0xffu;
        uint b1 = packed >> 8u;
        float acc = (x0 * (b0 & 0x03u) + x1 * (b0 & 0x0cu) + x2 * (b0 & 0x30u) + x3 * (b0 & 0xc0u))
                  + (x4 * (b1 & 0x03u) + x5 * (b1 & 0x0cu) + x6 * (b1 & 0x30u) + x7 * (b1 & 0xc0u));
        result[row] += float(sc[row * in_vec_size_g]) * acc + sum * float(bs[row * in_vec_size_g]);
      }
      ws += 64; sc += 4; bs += 4; xp += 256;
    }
    if (k < K_SIZE && int(simd_lid) * 8 < (K_SIZE - k)) {
      float x0 = float(xp[0]), x1 = float(xp[1]), x2 = float(xp[2]), x3 = float(xp[3]);
      float x4 = float(xp[4]), x5 = float(xp[5]), x6 = float(xp[6]), x7 = float(xp[7]);
      float sum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      x1 *= 0.25f; x2 *= 0.0625f; x3 *= 0.015625f;
      x5 *= 0.25f; x6 *= 0.0625f; x7 *= 0.015625f;
      for (int row = 0; row < 4; row++) {
        uint16_t packed = *(const device uint16_t*)(ws + row * in_vec_size_w);
        uint b0 = packed & 0xffu;
        uint b1 = packed >> 8u;
        float acc = (x0 * (b0 & 0x03u) + x1 * (b0 & 0x0cu) + x2 * (b0 & 0x30u) + x3 * (b0 & 0xc0u))
                  + (x4 * (b1 & 0x03u) + x5 * (b1 & 0x0cu) + x6 * (b1 & 0x30u) + x7 * (b1 & 0xc0u));
        result[row] += float(sc[row * in_vec_size_g]) * acc + sum * float(bs[row * in_vec_size_g]);
      }
    }
    for (int row = 0; row < 4; row++) {
      float v = simd_sum(result[row]);
      if (simd_lid == 0) {
        y[size_t(pair) * N_SIZE + out_row + row] = static_cast<T>(v);
      }
    }
"""


@cache
def _b2_gs64_vpt8_kernel():
    return mx.fast.metal_kernel(
        name="inkling_turbo_moe_verify_gather_b2_gs64_vpt8",
        input_names=["x", "w", "scales", "biases", "rhs", "order"],
        output_names=["y"],
        source=_B2_GS64_VPT8_SOURCE,
    )


_RANK_AND_CHUNK_SOURCE = r"""
    const uint lid = thread_index_in_simdgroup;
    threadgroup uint32_t s_rhs[1024];
    threadgroup uint32_t s_ord[1024];

    for (uint p = lid; p < N_PAIRS; p += 32u) {
      s_rhs[p] = rhs[p];
      chunk_starts[p] = 0u;
      chunk_lens[p] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = lid; p < N_PAIRS; p += 32u) {
      const uint e = s_rhs[p];
      uint rank = 0u;
      for (uint q = 0u; q < N_PAIRS; ++q) {
        const uint f = s_rhs[q];
        rank += (f < e || (f == e && q < p)) ? 1u : 0u;
      }
      s_ord[rank] = p;
      order[rank] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
      uint c = 0u;
      uint i = 0u;
      while (i < N_PAIRS) {
        const uint e = s_rhs[s_ord[i]];
        uint j = i + 1u;
        const uint lim = min(uint(N_PAIRS), i + uint(MAX_GROUP));
        while (j < lim && s_rhs[s_ord[j]] == e) {
          ++j;
        }
        chunk_starts[c] = i;
        chunk_lens[c] = j - i;
        ++c;
        i = j;
      }
    }
"""


@cache
def _rank_and_chunk_kernel():
    return mx.fast.metal_kernel(
        name="inkling_turbo_moe_verify_rank_and_chunk",
        input_names=["rhs"],
        output_names=["order", "chunk_starts", "chunk_lens"],
        source=_RANK_AND_CHUNK_SOURCE,
    )


def pair_order_and_chunks(
    rhs: mx.array, max_group: int = 4
) -> tuple[mx.array, mx.array, mx.array]:
    """Return ``(order, chunk_starts, chunk_lens)`` grouping same-expert pairs up to ``max_group``."""
    pairs = int(rhs.shape[0])
    if pairs > MAX_PAIRS:
        raise ValueError(f"pair_order_and_chunks supports at most {MAX_PAIRS} pairs, got {pairs}")
    return _rank_and_chunk_kernel()(
        inputs=[rhs.astype(mx.uint32)],
        template=[("N_PAIRS", pairs), ("MAX_GROUP", int(max_group))],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(pairs,), (pairs,), (pairs,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )


_B2_GS64_VPT8_GROUPED_HEADER = r"""
using namespace metal;

template <typename T, int K_SIZE, int N_SIZE, int LHS_DIV, int M>
inline void run_grouped_b2(
    const device T* x,
    const device uint8_t* ws,
    const device T* sc,
    const device T* bs,
    device T* y,
    const thread uint* ps,
    const uint simd_lid,
    const int out_row) {
  constexpr int in_vec_size_w = K_SIZE / 4;
  constexpr int in_vec_size_g = K_SIZE / 64;
  const device T* xp[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    xp[m] = x + size_t(ps[m] / LHS_DIV) * K_SIZE + int(simd_lid) * 8;
  }
  float res[M][4];
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) res[m][r] = 0.0f;
  }

  int k = 0;
  for (; k + 256 <= K_SIZE; k += 256) {
    float4 xlo[M], xhi[M];
    float xsum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      const device T* xm = xp[m];
      float x0 = float(xm[0]), x1 = float(xm[1]), x2 = float(xm[2]), x3 = float(xm[3]);
      float x4 = float(xm[4]), x5 = float(xm[5]), x6 = float(xm[6]), x7 = float(xm[7]);
      xsum[m] = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      xlo[m] = float4(x0, x1 * 0.25f, x2 * 0.0625f, x3 * 0.015625f);
      xhi[m] = float4(x4, x5 * 0.25f, x6 * 0.0625f, x7 * 0.015625f);
      xp[m] = xm + 256;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint16_t pk = *(const device uint16_t*)(ws + r * in_vec_size_w);
      uint lo = pk & 0xffu, hi = pk >> 8u;
      float4 wlo = float4(lo & 0x03u, lo & 0x0cu, lo & 0x30u, lo & 0xc0u);
      float4 whi = float4(hi & 0x03u, hi & 0x0cu, hi & 0x30u, hi & 0xc0u);
      float s = float(sc[r * in_vec_size_g]);
      float b = float(bs[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        res[m][r] += s * acc + xsum[m] * b;
      }
    }
    ws += 64; sc += 4; bs += 4;
  }
  if (k < K_SIZE && int(simd_lid) * 8 < (K_SIZE - k)) {
    float4 xlo[M], xhi[M];
    float xsum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      const device T* xm = xp[m];
      float x0 = float(xm[0]), x1 = float(xm[1]), x2 = float(xm[2]), x3 = float(xm[3]);
      float x4 = float(xm[4]), x5 = float(xm[5]), x6 = float(xm[6]), x7 = float(xm[7]);
      xsum[m] = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      xlo[m] = float4(x0, x1 * 0.25f, x2 * 0.0625f, x3 * 0.015625f);
      xhi[m] = float4(x4, x5 * 0.25f, x6 * 0.0625f, x7 * 0.015625f);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint16_t pk = *(const device uint16_t*)(ws + r * in_vec_size_w);
      uint lo = pk & 0xffu, hi = pk >> 8u;
      float4 wlo = float4(lo & 0x03u, lo & 0x0cu, lo & 0x30u, lo & 0xc0u);
      float4 whi = float4(hi & 0x03u, hi & 0x0cu, hi & 0x30u, hi & 0xc0u);
      float s = float(sc[r * in_vec_size_g]);
      float b = float(bs[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        res[m][r] += s * acc + xsum[m] * b;
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      float v = simd_sum(res[m][r]);
      if (simd_lid == 0) {
        y[size_t(ps[m]) * N_SIZE + out_row + r] = static_cast<T>(v);
      }
    }
  }
}

template <typename T, int K_SIZE, int N_SIZE, int LHS_DIV, int M>
inline void run_grouped_b3(
    const device T* x,
    const device uint8_t* ws,
    const device T* sc,
    const device T* bs,
    device T* y,
    const thread uint* ps,
    const uint simd_lid,
    const int out_row) {
  constexpr int in_vec_size_w = (K_SIZE / 8) * 3;
  constexpr int in_vec_size_g = K_SIZE / 64;
  const device T* xp[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    xp[m] = x + size_t(ps[m] / LHS_DIV) * K_SIZE + int(simd_lid) * 8;
  }
  float res[M][4];
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) res[m][r] = 0.0f;
  }

  int k = 0;
  for (; k + 256 <= K_SIZE; k += 256) {
    float4 xlo[M], xhi[M];
    float xsum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      const device T* xm = xp[m];
      float x0 = float(xm[0]), x1 = float(xm[1]), x2 = float(xm[2]), x3 = float(xm[3]);
      float x4 = float(xm[4]), x5 = float(xm[5]), x6 = float(xm[6]), x7 = float(xm[7]);
      xsum[m] = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      xlo[m] = float4(x0, x1, x2, x3);
      xhi[m] = float4(x4, x5, x6, x7);
      xp[m] = xm + 256;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const device uint8_t* rw = ws + r * in_vec_size_w;
      uint pk = uint(rw[0]) | (uint(rw[1]) << 8u) | (uint(rw[2]) << 16u);
      float4 wlo = float4(pk & 7u, (pk >> 3u) & 7u, (pk >> 6u) & 7u, (pk >> 9u) & 7u);
      float4 whi = float4((pk >> 12u) & 7u, (pk >> 15u) & 7u, (pk >> 18u) & 7u, (pk >> 21u) & 7u);
      float s = float(sc[r * in_vec_size_g]);
      float b = float(bs[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        res[m][r] += s * acc + xsum[m] * b;
      }
    }
    ws += 96; sc += 4; bs += 4;
  }
  if (k < K_SIZE && int(simd_lid) * 8 < (K_SIZE - k)) {
    float4 xlo[M], xhi[M];
    float xsum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      const device T* xm = xp[m];
      float x0 = float(xm[0]), x1 = float(xm[1]), x2 = float(xm[2]), x3 = float(xm[3]);
      float x4 = float(xm[4]), x5 = float(xm[5]), x6 = float(xm[6]), x7 = float(xm[7]);
      xsum[m] = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      xlo[m] = float4(x0, x1, x2, x3);
      xhi[m] = float4(x4, x5, x6, x7);
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const device uint8_t* rw = ws + r * in_vec_size_w;
      uint pk = uint(rw[0]) | (uint(rw[1]) << 8u) | (uint(rw[2]) << 16u);
      float4 wlo = float4(pk & 7u, (pk >> 3u) & 7u, (pk >> 6u) & 7u, (pk >> 9u) & 7u);
      float4 whi = float4((pk >> 12u) & 7u, (pk >> 15u) & 7u, (pk >> 18u) & 7u, (pk >> 21u) & 7u);
      float s = float(sc[r * in_vec_size_g]);
      float b = float(bs[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        res[m][r] += s * acc + xsum[m] * b;
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      float v = simd_sum(res[m][r]);
      if (simd_lid == 0) {
        y[size_t(ps[m]) * N_SIZE + out_row + r] = static_cast<T>(v);
      }
    }
  }
}

template <typename T, int K_SIZE, int INTER, int LHS_DIV, int M>
inline void run_grouped_b2_swiglu(
    const device T* x,
    const device uint8_t* wg,
    const device uint8_t* wu,
    const device T* scg,
    const device T* scu,
    const device T* bsg,
    const device T* bsu,
    device T* y,
    const thread uint* ps,
    const uint simd_lid,
    const int out_col,
    const float gcap,
    const float ucap) {
  constexpr int in_vec_size_w = K_SIZE / 4;
  constexpr int in_vec_size_g = K_SIZE / 64;
  const device T* xp[M];
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    xp[m] = x + size_t(ps[m] / LHS_DIV) * K_SIZE + int(simd_lid) * 8;
  }
  float rg[M][2];
  float ru[M][2];
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    rg[m][0] = 0.0f; rg[m][1] = 0.0f;
    ru[m][0] = 0.0f; ru[m][1] = 0.0f;
  }

  int k = 0;
  for (; k + 256 <= K_SIZE; k += 256) {
    float4 xlo[M], xhi[M];
    float xsum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      const device T* xm = xp[m];
      float x0 = float(xm[0]), x1 = float(xm[1]), x2 = float(xm[2]), x3 = float(xm[3]);
      float x4 = float(xm[4]), x5 = float(xm[5]), x6 = float(xm[6]), x7 = float(xm[7]);
      xsum[m] = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      xlo[m] = float4(x0, x1 * 0.25f, x2 * 0.0625f, x3 * 0.015625f);
      xhi[m] = float4(x4, x5 * 0.25f, x6 * 0.0625f, x7 * 0.015625f);
      xp[m] = xm + 256;
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint16_t pg = *(const device uint16_t*)(wg + r * in_vec_size_w);
      uint lo = pg & 0xffu, hi = pg >> 8u;
      float4 wlo = float4(lo & 0x03u, lo & 0x0cu, lo & 0x30u, lo & 0xc0u);
      float4 whi = float4(hi & 0x03u, hi & 0x0cu, hi & 0x30u, hi & 0xc0u);
      float s = float(scg[r * in_vec_size_g]);
      float b = float(bsg[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        rg[m][r] += s * acc + xsum[m] * b;
      }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint16_t pu = *(const device uint16_t*)(wu + r * in_vec_size_w);
      uint lo = pu & 0xffu, hi = pu >> 8u;
      float4 wlo = float4(lo & 0x03u, lo & 0x0cu, lo & 0x30u, lo & 0xc0u);
      float4 whi = float4(hi & 0x03u, hi & 0x0cu, hi & 0x30u, hi & 0xc0u);
      float s = float(scu[r * in_vec_size_g]);
      float b = float(bsu[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        ru[m][r] += s * acc + xsum[m] * b;
      }
    }
    wg += 64; wu += 64; scg += 4; scu += 4; bsg += 4; bsu += 4;
  }
  if (k < K_SIZE && int(simd_lid) * 8 < (K_SIZE - k)) {
    float4 xlo[M], xhi[M];
    float xsum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
      const device T* xm = xp[m];
      float x0 = float(xm[0]), x1 = float(xm[1]), x2 = float(xm[2]), x3 = float(xm[3]);
      float x4 = float(xm[4]), x5 = float(xm[5]), x6 = float(xm[6]), x7 = float(xm[7]);
      xsum[m] = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
      xlo[m] = float4(x0, x1 * 0.25f, x2 * 0.0625f, x3 * 0.015625f);
      xhi[m] = float4(x4, x5 * 0.25f, x6 * 0.0625f, x7 * 0.015625f);
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint16_t pg = *(const device uint16_t*)(wg + r * in_vec_size_w);
      uint lo = pg & 0xffu, hi = pg >> 8u;
      float4 wlo = float4(lo & 0x03u, lo & 0x0cu, lo & 0x30u, lo & 0xc0u);
      float4 whi = float4(hi & 0x03u, hi & 0x0cu, hi & 0x30u, hi & 0xc0u);
      float s = float(scg[r * in_vec_size_g]);
      float b = float(bsg[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        rg[m][r] += s * acc + xsum[m] * b;
      }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      uint16_t pu = *(const device uint16_t*)(wu + r * in_vec_size_w);
      uint lo = pu & 0xffu, hi = pu >> 8u;
      float4 wlo = float4(lo & 0x03u, lo & 0x0cu, lo & 0x30u, lo & 0xc0u);
      float4 whi = float4(hi & 0x03u, hi & 0x0cu, hi & 0x30u, hi & 0xc0u);
      float s = float(scu[r * in_vec_size_g]);
      float b = float(bsu[r * in_vec_size_g]);
      #pragma unroll
      for (int m = 0; m < M; ++m) {
        float acc = (xlo[m].x * wlo.x + xlo[m].y * wlo.y + xlo[m].z * wlo.z + xlo[m].w * wlo.w)
                  + (xhi[m].x * whi.x + xhi[m].y * whi.y + xhi[m].z * whi.z + xhi[m].w * whi.w);
        ru[m][r] += s * acc + xsum[m] * b;
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < M; ++m) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      float g = simd_sum(rg[m][r]);
      float u = simd_sum(ru[m][r]);
      if (simd_lid == 0) {
        float gg = float(static_cast<T>(g));
        float uu = float(static_cast<T>(u));
        float sig = 1.0f / (1.0f + metal::exp(-metal::abs(gg)));
        sig = gg < 0.0f ? 1.0f - sig : sig;
        y[size_t(ps[m]) * INTER + out_col + r] = static_cast<T>(
            metal::precise::tanh(gg / gcap) * gcap * sig * metal::precise::tanh(uu / ucap) * ucap);
      }
    }
  }
}
"""

_B2_GS64_VPT8_GROUPED_SOURCE = r"""
    const uint c_idx = threadgroup_position_in_grid.y;
    const uint m_len = chunk_lens[c_idx];
    if (m_len == 0u) return;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint c_start = chunk_starts[c_idx];

    const uint p0 = order[c_start];
    const size_t expert = size_t(rhs[p0]);

    const int in_vec_size_w = K_SIZE / 4;
    const int in_vec_size_g = K_SIZE / 64;
    const int out_row = int(threadgroup_position_in_grid.z) * 8 + int(simd_gid) * 4;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + size_t(out_row) * in_vec_size_w +
        int(simd_lid) * 2;
    const device T* sc = scales + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + (int(simd_lid) >> 3);
    const device T* bs = biases + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + (int(simd_lid) >> 3);

    uint ps[4];
    ps[0] = p0;
    if (m_len == 1u) {
      run_grouped_b2<T, K_SIZE, N_SIZE, LHS_DIV, 1>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    } else if (m_len == 2u) {
      ps[1] = order[c_start + 1u];
      run_grouped_b2<T, K_SIZE, N_SIZE, LHS_DIV, 2>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    } else if (m_len == 3u) {
      ps[1] = order[c_start + 1u];
      ps[2] = order[c_start + 2u];
      run_grouped_b2<T, K_SIZE, N_SIZE, LHS_DIV, 3>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    } else {
      ps[1] = order[c_start + 1u];
      ps[2] = order[c_start + 2u];
      ps[3] = order[c_start + 3u];
      run_grouped_b2<T, K_SIZE, N_SIZE, LHS_DIV, 4>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    }
"""

_B3_GS64_VPT8_GROUPED_SOURCE = r"""
    const uint c_idx = threadgroup_position_in_grid.y;
    const uint m_len = chunk_lens[c_idx];
    if (m_len == 0u) return;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint c_start = chunk_starts[c_idx];

    const uint p0 = order[c_start];
    const size_t expert = size_t(rhs[p0]);

    const int in_vec_size_w = (K_SIZE / 8) * 3;
    const int in_vec_size_g = K_SIZE / 64;
    const int out_row = int(threadgroup_position_in_grid.z) * 8 + int(simd_gid) * 4;

    const device uint8_t* ws = (const device uint8_t*)w +
        expert * (size_t(N_SIZE) * in_vec_size_w) + size_t(out_row) * in_vec_size_w +
        int(simd_lid) * 3;
    const device T* sc = scales + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + (int(simd_lid) >> 3);
    const device T* bs = biases + expert * (size_t(N_SIZE) * in_vec_size_g) +
        size_t(out_row) * in_vec_size_g + (int(simd_lid) >> 3);

    uint ps[4];
    ps[0] = p0;
    if (m_len == 1u) {
      run_grouped_b3<T, K_SIZE, N_SIZE, LHS_DIV, 1>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    } else if (m_len == 2u) {
      ps[1] = order[c_start + 1u];
      run_grouped_b3<T, K_SIZE, N_SIZE, LHS_DIV, 2>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    } else if (m_len == 3u) {
      ps[1] = order[c_start + 1u];
      ps[2] = order[c_start + 2u];
      run_grouped_b3<T, K_SIZE, N_SIZE, LHS_DIV, 3>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    } else {
      ps[1] = order[c_start + 1u];
      ps[2] = order[c_start + 2u];
      ps[3] = order[c_start + 3u];
      run_grouped_b3<T, K_SIZE, N_SIZE, LHS_DIV, 4>(x, ws, sc, bs, y, ps, simd_lid, out_row);
    }
"""

_B2_GS64_VPT8_GROUPED_SWIGLU_SOURCE = r"""
    const uint c_idx = threadgroup_position_in_grid.y;
    const uint m_len = chunk_lens[c_idx];
    if (m_len == 0u) return;

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint c_start = chunk_starts[c_idx];

    const uint p0 = order[c_start];
    const size_t expert = size_t(rhs[p0]);

    const int in_vec_size_w = K_SIZE / 4;
    const int in_vec_size_g = K_SIZE / 64;
    const int out_col = int(threadgroup_position_in_grid.z) * 4 + int(simd_gid) * 2;
    const size_t exp_w = expert * (size_t(2 * INTER) * in_vec_size_w);
    const size_t exp_g = expert * (size_t(2 * INTER) * in_vec_size_g);

    const device uint8_t* wg = (const device uint8_t*)w + exp_w +
        size_t(out_col) * in_vec_size_w + int(simd_lid) * 2;
    const device uint8_t* wu = wg + size_t(INTER) * in_vec_size_w;
    const device T* scg = scales + exp_g + size_t(out_col) * in_vec_size_g + (int(simd_lid) >> 3);
    const device T* scu = scg + size_t(INTER) * in_vec_size_g;
    const device T* bsg = biases + exp_g + size_t(out_col) * in_vec_size_g + (int(simd_lid) >> 3);
    const device T* bsu = bsg + size_t(INTER) * in_vec_size_g;

    uint ps[4];
    ps[0] = p0;
    if (m_len == 1u) {
      run_grouped_b2_swiglu<T, K_SIZE, INTER, LHS_DIV, 1>(
          x, wg, wu, scg, scu, bsg, bsu, y, ps, simd_lid, out_col, GCAP, UCAP);
    } else if (m_len == 2u) {
      ps[1] = order[c_start + 1u];
      run_grouped_b2_swiglu<T, K_SIZE, INTER, LHS_DIV, 2>(
          x, wg, wu, scg, scu, bsg, bsu, y, ps, simd_lid, out_col, GCAP, UCAP);
    } else if (m_len == 3u) {
      ps[1] = order[c_start + 1u];
      ps[2] = order[c_start + 2u];
      run_grouped_b2_swiglu<T, K_SIZE, INTER, LHS_DIV, 3>(
          x, wg, wu, scg, scu, bsg, bsu, y, ps, simd_lid, out_col, GCAP, UCAP);
    } else {
      ps[1] = order[c_start + 1u];
      ps[2] = order[c_start + 2u];
      ps[3] = order[c_start + 3u];
      run_grouped_b2_swiglu<T, K_SIZE, INTER, LHS_DIV, 4>(
          x, wg, wu, scg, scu, bsg, bsu, y, ps, simd_lid, out_col, GCAP, UCAP);
    }
"""


@cache
def _b2_gs64_vpt8_grouped_kernel():
    return mx.fast.metal_kernel(
        name="inkling_turbo_moe_grouped_b2_gs64_vpt8",
        input_names=["x", "w", "scales", "biases", "rhs", "order", "chunk_starts", "chunk_lens"],
        output_names=["y"],
        header=_B2_GS64_VPT8_GROUPED_HEADER,
        source=_B2_GS64_VPT8_GROUPED_SOURCE,
    )


@cache
def _b3_gs64_vpt8_grouped_kernel():
    return mx.fast.metal_kernel(
        name="inkling_turbo_moe_grouped_b3_gs64_vpt8",
        input_names=["x", "w", "scales", "biases", "rhs", "order", "chunk_starts", "chunk_lens"],
        output_names=["y"],
        header=_B2_GS64_VPT8_GROUPED_HEADER,
        source=_B3_GS64_VPT8_GROUPED_SOURCE,
    )


@cache
def _b2_gs64_vpt8_grouped_swiglu_kernel(gate_cap: float, up_cap: float):
    src = _B2_GS64_VPT8_GROUPED_SWIGLU_SOURCE.replace("GCAP", f"{float(gate_cap):.9e}f").replace(
        "UCAP", f"{float(up_cap):.9e}f"
    )
    return mx.fast.metal_kernel(
        name="inkling_turbo_moe_grouped_b2_gs64_vpt8_swiglu",
        input_names=["x", "w", "scales", "biases", "rhs", "order", "chunk_starts", "chunk_lens"],
        output_names=["y"],
        header=_B2_GS64_VPT8_GROUPED_HEADER,
        source=src,
    )


def grouped_b2_supported(linear, dtype: mx.Dtype) -> bool:
    """True when ``linear`` is a 2-bit ``gs=64`` affine quantized switch linear for grouped VPT=8."""
    return (
        supported(linear, dtype)
        and int(getattr(linear, "bits", 0)) == 2
        and int(getattr(linear, "group_size", 0)) == 64
    )


def grouped_b3_supported(linear, dtype: mx.Dtype) -> bool:
    """True when ``linear`` is a 3-bit ``gs=64`` affine quantized switch linear for grouped VPT=8."""
    return (
        supported(linear, dtype)
        and int(getattr(linear, "bits", 0)) == 3
        and int(getattr(linear, "group_size", 0)) == 64
    )


def gather_qmm_grouped_b3(
    linear,
    x: mx.array,
    rhs: mx.array,
    pairs_per_row: int,
    order: mx.array,
    chunk_starts: mx.array,
    chunk_lens: mx.array,
) -> mx.array:
    """Multi-row (m<=4) expert-grouped 3-bit ``gs=64`` VPT=8 gather_qmm returning unsorted ``[P, N]``."""
    weight = linear["weight"]
    scales = linear["scales"]
    biases = linear["biases"]
    k = int(x.shape[-1])
    n = int(weight.shape[-2])
    pairs = int(rhs.shape[0])
    return _b3_gs64_vpt8_grouped_kernel()(
        inputs=[
            x,
            weight,
            scales,
            biases,
            rhs.astype(mx.uint32),
            order.astype(mx.uint32),
            chunk_starts.astype(mx.uint32),
            chunk_lens.astype(mx.uint32),
        ],
        template=[
            ("T", x.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("LHS_DIV", int(pairs_per_row)),
        ],
        grid=(32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)],
        output_dtypes=[x.dtype],
    )[0]


def gather_qmm_grouped_b2(
    linear,
    x: mx.array,
    rhs: mx.array,
    pairs_per_row: int,
    order: mx.array,
    chunk_starts: mx.array,
    chunk_lens: mx.array,
) -> mx.array:
    """Multi-row (m<=4) expert-grouped 2-bit ``gs=64`` VPT=8 gather_qmm returning unsorted ``[P, N]``."""
    weight = linear["weight"]
    scales = linear["scales"]
    biases = linear["biases"]
    k = int(x.shape[-1])
    n = int(weight.shape[-2])
    pairs = int(rhs.shape[0])
    return _b2_gs64_vpt8_grouped_kernel()(
        inputs=[
            x,
            weight,
            scales,
            biases,
            rhs.astype(mx.uint32),
            order.astype(mx.uint32),
            chunk_starts.astype(mx.uint32),
            chunk_lens.astype(mx.uint32),
        ],
        template=[
            ("T", x.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("LHS_DIV", int(pairs_per_row)),
        ],
        grid=(32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)],
        output_dtypes=[x.dtype],
    )[0]


def gather_qmm_grouped_softcapped_swiglu_b2(
    linear,
    x: mx.array,
    rhs: mx.array,
    pairs_per_row: int,
    order: mx.array,
    chunk_starts: mx.array,
    chunk_lens: mx.array,
    *,
    inter: int,
    gate_cap: float,
    up_cap: float,
) -> mx.array:
    """Fused multi-row (m<=4) 2-bit ``gs=64`` VPT=8 ``gate_up`` + softcapped SwiGLU -> ``[P, inter]``."""
    weight = linear["weight"]
    scales = linear["scales"]
    biases = linear["biases"]
    k = int(x.shape[-1])
    pairs = int(rhs.shape[0])
    assert int(weight.shape[-2]) == 2 * inter and inter % 4 == 0
    return _b2_gs64_vpt8_grouped_swiglu_kernel(float(gate_cap), float(up_cap))(
        inputs=[
            x,
            weight,
            scales,
            biases,
            rhs.astype(mx.uint32),
            order.astype(mx.uint32),
            chunk_starts.astype(mx.uint32),
            chunk_lens.astype(mx.uint32),
        ],
        template=[
            ("T", x.dtype),
            ("K_SIZE", k),
            ("INTER", int(inter)),
            ("LHS_DIV", int(pairs_per_row)),
        ],
        grid=(32, 2 * pairs, inter // 4),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, inter)],
        output_dtypes=[x.dtype],
    )[0]


@cache
def _kernel(bits: int, group_size: int, fast: bool):
    header = (
        _HEADER.replace("__BITS__", str(bits))
        .replace("__GS__", str(group_size))
        .replace("__FAST__", "1" if fast else "0")
    )
    return mx.fast.metal_kernel(
        name=f"inkling_turbo_moe_verify_gather_b{bits}_gs{group_size}_{int(fast)}",
        input_names=["x", "w", "scales", "biases", "rhs", "order"],
        output_names=["y"],
        header=header,
        source=_SOURCE,
    )


def supported(linear, dtype: mx.Dtype) -> bool:
    """True when ``linear`` is an affine quantized switch linear this kernel matches."""
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return False
    biases = linear.get("biases") if hasattr(linear, "get") else None
    weight = linear.get("weight") if hasattr(linear, "get") else None
    scales = linear.get("scales") if hasattr(linear, "get") else None
    if weight is None or scales is None or biases is None or "bias" in linear:
        return False
    if getattr(linear, "mode", "affine") != "affine":
        return False
    bits = getattr(linear, "bits", None)
    group_size = getattr(linear, "group_size", None)
    if bits not in _BITS or group_size not in _GROUP_SIZES:
        return False
    n = int(weight.shape[-2])
    k = int(scales.shape[-1]) * group_size
    values_per_thread = (8 if bits in (3, 5) else (4 if bits == 6 else 32 // bits)) * (
        2 if qmv_fast_layout(k, n, bits, gathered=True) else 1
    )
    return (
        weight.ndim == 3
        and n % 8 == 0
        and k % 8 == 0
        and group_size % values_per_thread == 0
        and scales.dtype == dtype
        and biases.dtype == dtype
        and dtype in (mx.bfloat16, mx.float16)
    )


def gather_qmv(
    linear, x: mx.array, rhs: mx.array, pairs_per_row: int, order: mx.array
) -> mx.array:
    """Evaluate ``gather_qmm`` over ``P`` pairs in expert order, outputting unsorted ``[P, N]``."""
    weight = linear["weight"]
    scales = linear["scales"]
    biases = linear["biases"]
    k = int(x.shape[-1])
    n = int(weight.shape[-2])
    pairs = int(rhs.shape[0])
    bits = int(linear.bits)
    gs = int(linear.group_size)
    if bits == 2 and gs == 64 and k % 8 == 0:
        kernel = _b2_gs64_vpt8_kernel()
    else:
        fast = qmv_fast_layout(k, n, bits, gathered=True)
        kernel = _kernel(bits, gs, fast)
    return kernel(
        inputs=[x, weight, scales, biases, rhs.astype(mx.uint32), order.astype(mx.uint32)],
        template=[
            ("T", x.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("LHS_DIV", int(pairs_per_row)),
        ],
        grid=(32, 2 * pairs, n // 8),
        threadgroup=(32, 2, 1),
        output_shapes=[(pairs, n)],
        output_dtypes=[x.dtype],
    )[0]
