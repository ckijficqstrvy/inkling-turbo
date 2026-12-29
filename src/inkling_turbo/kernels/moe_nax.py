# SPDX-License-Identifier: Apache-2.0
"""M5 NAX segmented sorted gather_qmm + row_map + Softcapped SwiGLU epilogue.

Adapted from oMLX (``omlx/patches/m5_gather_qmm_nax.py`` and
``omlx/patches/moe_routes.py``, Apache-2.0).

Designed for Apple M5 (Metal 4 NAX tensor units via MLX's ``steel/gemm/nax.h``)
during MoE prefill / large-batch execution:
- ``sort_routes``: Computes token-row index maps without eagerly copying
  replicated ``[T * k, 1, K]`` activation rows, and inverts short/long
  permutations cleanly.
- ``sorted_gather_qmm_nax``: Tile-scanned single-expert segmented/double-buffered
  NAX matmul for affine ``2/3/4/5/8``-bit weights with optional ``row_map``
  in-place activation reads.
- ``sorted_gather_qmm_softcapped_swiglu_nax``: Fused ``[gate; up]`` NAX gather
  applying Inkling-2-Mini's softcapped SwiGLU (``gate_cap``, ``up_cap``) directly
  in the NAX epilogue before storing ``[M, 1, inter]``, avoiding DRAM traffic for
  the ``[M, 2 * inter]`` intermediate tensor.
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any, NamedTuple, Optional

import mlx.core as mx

from .attention import nax_available

logger = logging.getLogger(__name__)

_BN = 64
_WN = 2
_MAX_EXPERTS = 2048
_GX = 32

_EPI_SOFTCAPPED_SWIGLU = 4

_SCHED_SEG = 0
_SCHED_DB = 1
_SCHED_NAMES = {_SCHED_SEG: "seg", _SCHED_DB: "db"}

_MLX_UTILS_HEADERS = (
    "mlx/backend/metal/kernels/utils.h",
    "mlx/backend/metal/kernels/bf16.h",
    "mlx/backend/metal/kernels/bf16_math.h",
    "mlx/backend/metal/kernels/complex.h",
    "mlx/backend/metal/kernels/defines.h",
    "mlx/backend/metal/kernels/logging.h",
)

_MLX_MM_HEADERS = ("mlx/backend/metal/kernels/steel/gemm/nax.h",)

_NAX_PROBE_LOCK = threading.Lock()
_NAX_PROBE_STATE: Optional[dict[str, Any]] = None


def probe_nax_headers() -> dict[str, Any]:
    """Check MLX internal NAX header presence and return structured diagnostics (cached)."""
    global _NAX_PROBE_STATE
    if _NAX_PROBE_STATE is not None:
        return dict(_NAX_PROBE_STATE)
    with _NAX_PROBE_LOCK:
        if _NAX_PROBE_STATE is not None:
            return dict(_NAX_PROBE_STATE)
        root = Path(mx.__file__).parent / "include"
        missing = [p for p in _MLX_MM_HEADERS if not (root / p).is_file()]
        ok = bool(root.is_dir() and not missing and nax_available())
        reason = "ok"
        if not root.is_dir():
            reason = f"MLX include dir missing ({root}); falling back to standard MLX kernels"
        elif missing:
            reason = f"MLX internal NAX headers missing ({missing}); falling back to standard MLX kernels"
        elif not nax_available():
            reason = "Metal 4 NAX tensor unit probe unavailable on this GPU/MLX version; falling back cleanly"
        if not ok:
            logger.warning("[moe_nax] %s (mlx=%s)", reason, getattr(mx, "__version__", "unknown"))
        _NAX_PROBE_STATE = {
            "ok": ok,
            "mlx_version": getattr(mx, "__version__", "unknown"),
            "missing_headers": missing,
            "reason": reason,
        }
        return dict(_NAX_PROBE_STATE)


def _read_mlx_headers(paths: tuple[str, ...]) -> Optional[str]:
    root = Path(mx.__file__).parent / "include"
    if not root.is_dir():
        return None
    seen = {root / p for p in _MLX_UTILS_HEADERS}

    def expand(rel: str) -> str:
        path = root / rel
        if path in seen:
            return ""
        seen.add(path)
        lines = []
        for line in path.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith('#include "mlx/') and stripped.endswith('"'):
                lines.append(expand(stripped[len('#include "') : -1]))
            elif stripped != "#pragma once":
                lines.append(line)
        return "\n".join(lines)

    try:
        return "\n".join(expand(p) for p in paths)
    except OSError:
        return None


_SCAN_HEADER = """
using namespace metal;

template <int BM>
METAL_FUNC void omlx_gqmm_tile_scan(
    const device uint32_t* idx,
    const constant int* params,
    device uint32_t* tiles,
    device uint32_t* tile_count,
    threadgroup uint32_t* run_start,
    threadgroup uint32_t* run_end,
    threadgroup uint32_t* simd_tot,
    const uint lid,
    const uint tg_size,
    const uint sg,
    const uint lane) {
  const int M = params[0];
  const int E = params[1];
  const uint32_t max_tiles = uint32_t(params[2]);
  for (int e = int(lid); e < E; e += int(tg_size)) {
    run_start[e] = 0;
    run_end[e] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int g0 = 4 * int(lid); g0 < M; g0 += 4 * int(tg_size)) {
    const int cnt = min(4, M - g0);
    uint32_t v[6];
    v[0] = g0 > 0 ? idx[g0 - 1] : 0xffffffffu;
    for (int j = 0; j < 4; j++) {
      v[j + 1] = j < cnt ? idx[g0 + j] : 0xffffffffu;
    }
    v[5] = g0 + 4 < M ? idx[g0 + 4] : 0xffffffffu;
    for (int j = 0; j < cnt; j++) {
      const uint32_t e = v[j + 1];
      if (e < uint32_t(E)) {
        if (v[j] != e) {
          run_start[e] = uint32_t(g0 + j);
        }
        if (v[j + 2] != e) {
          run_end[e] = uint32_t(g0 + j + 1);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_simd = (tg_size + 31) / 32;
  uint32_t running = 0;
  for (int base = 0; base < E; base += int(tg_size)) {
    const int e = base + int(lid);
    uint32_t start = 0;
    uint32_t cnt = 0;
    if (e < E) {
      start = run_start[e];
      const uint32_t end = run_end[e];
      cnt = end > start ? end - start : 0;
    }
    const uint32_t nt = (cnt + BM - 1) / BM;
    const uint32_t local = simd_prefix_exclusive_sum(nt);
    const uint32_t stot = simd_sum(nt);
    if (lane == 0) {
      simd_tot[sg] = stot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t prefix = 0;
    for (uint s = 0; s < sg; s++) {
      prefix += simd_tot[s];
    }
    uint32_t total = 0;
    for (uint s = 0; s < n_simd; s++) {
      const uint32_t v = simd_tot[s];
      total += v;
    }
    const uint32_t off = running + prefix + local;
    for (uint32_t j = 0; j < nt && off + j < max_tiles; j++) {
      const uint32_t r = start + j * BM;
      *((device uint4*)tiles + off + j) =
          uint4(r, uint32_t(e), min(uint32_t(BM), start + cnt - r), 0);
    }
    running += total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0) {
    tile_count[0] = min(running, max_tiles);
  }
}
"""

_SCAN_SOURCE = """
    threadgroup uint32_t run_start[MAXE];
    threadgroup uint32_t run_end[MAXE];
    threadgroup uint32_t simd_tot[32];
    omlx_gqmm_tile_scan<BM>(
        idx, params, tiles, tile_count, run_start, run_end, simd_tot,
        thread_index_in_threadgroup, threads_per_threadgroup.x,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

_MM_HEADER = """
using namespace metal;
using namespace mlx::steel;

namespace omlx_gqmm {

STEEL_CONST int kBN = 64;
STEEL_CONST int kWN = 2;
STEEL_CONST short kSM = 32;
STEEL_CONST short kSN = kBN / kWN;
STEEL_CONST short kSK = 32;
STEEL_CONST short kTM = kSM / 16;
STEEL_CONST short kTN = kSN / 16;
STEEL_CONST short kTK = kSK / 16;

template <int BM, int BK>
struct Geo {
  STEEL_CONST int kBM = BM;
  STEEL_CONST int kBK = BK;
  STEEL_CONST int kWM = BM / kSM;
  STEEL_CONST int kThreads = kWM * kWN * 32;
  STEEL_CONST int kLT = (kThreads & (kThreads - 1)) == 0
      ? kThreads
      : (kThreads > 256 ? 256 : (kThreads > 128 ? 128 : 64));
  STEEL_CONST int kVPT = kBN * BK / kLT;
  STEEL_CONST int kTPR = BK / kVPT;
  static_assert(BM % kSM == 0 && BK % kSK == 0, "tile geometry");
  static_assert(kTPR >= 1 && kTPR * kVPT == BK, "loader split");
};

template <typename T, int GS, int BITS>
struct AffineQ {
  using WT = T;
  STEEL_CONST int kBits = BITS;
  STEEL_CONST int kGroup = GS;
  const device T* scales;
  const device T* biases;

  struct P {
    float s;
    float b;
  };

  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
    biases += n;
  }
  METAL_FUNC P params(const int g) const thread {
    return P{float(scales[g]), float(biases[g])};
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    return static_cast<WT>(p.s * float(q) + p.b);
  }
};

METAL_FUNC int pair_row(const int r, const int half_n) {
  return ((r >> 4) & 1) * half_n + ((r >> 5) << 4) + (r & 15);
}

struct ActArgs {
  float gcap;
  float ucap;
};

template <typename T, int EPI, typename DTile>
METAL_FUNC void store_act(
    thread const DTile& D,
    device T* y,
    const int ld,
    const int rows,
    thread const ActArgs& args);

template <typename Q, typename G, bool PAIR = false>
struct TileLoader {
  using WT = typename Q::WT;
  using P = typename Q::P;
  STEEL_CONST int kBits = Q::kBits;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST bool kShort5 = (kBits == 5 && (kVPT * kBits) % 32 != 0);
  STEEL_CONST int kWords = kShort5 ? 1 : (kVPT * kBits / 32);
  STEEL_CONST int kShorts = kShort5 ? (kVPT * kBits / 16) : 1;
  STEEL_CONST int kPer = 32 / kBits;
  STEEL_CONST uint32_t kMask = (1u << kBits) - 1u;
  STEEL_CONST int kGV = kVPT < Q::kGroup ? kVPT : Q::kGroup;
  STEEL_CONST int kNG = kVPT / kGV;
  STEEL_CONST int kWPG = kShort5 ? 1 : (kGV * kBits / 32);
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kShort5 ? (kShorts * 16 == kVPT * kBits) : (kWords * 32 == kVPT * kBits), "whole words per thread");
  static_assert(kShort5 || (kWPG >= 1 && kNG * kWPG == kWords), "group split");

  const device uint32_t* src;
  const device uint16_t* src16;
  Q q;
  const short row;
  const short col;
  uint32_t raw[kWords];
  uint16_t raw16[kShorts];
  P p[kNG];

  METAL_FUNC TileLoader(
      const device uint8_t* w_tile,
      const int K,
      thread const Q& q_,
      const uint lid,
      const int half_n = 0) thread
      : q(q_),
        row(short(lid / G::kTPR)),
        col(short((lid % G::kTPR) * kVPT)) {
    const size_t w_off = PAIR ? size_t(pair_row(row, half_n)) : size_t(row);
    const device uint8_t* base = w_tile + w_off * (K * kBits / 8) + col * kBits / 8;
    src = (const device uint32_t*)base;
    src16 = (const device uint16_t*)base;
    q.advance(w_off * (K / Q::kGroup));
  }

  METAL_FUNC void fetch(const int kb) thread {
    if constexpr (kShort5) {
      const device uint16_t* ptr = src16 + kb * (G::kBK * kBits / 16);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kShorts; i++) {
        raw16[i] = ptr[i];
      }
    } else {
      const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kWords; i++) {
        raw[i] = ptr[i];
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
    }
  }

  METAL_FUNC void fetch_tail(const int kb, const int k_valid) thread {
    if constexpr (kShort5) {
      const device uint16_t* ptr = src16 + kb * (G::kBK * kBits / 16);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kShorts; i++) {
        if (col + (i * 16) / kBits < k_valid) {
          raw16[i] = ptr[i];
        }
      }
    } else {
      const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kWords; i++) {
        if constexpr (kBits == 3 || kBits == 5) {
          if (col + (i * 32) / kBits < k_valid) {
            raw[i] = ptr[i];
          }
        } else if (col + i * kPer < k_valid) {
          raw[i] = ptr[i];
        }
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      if (col + g * kGV < k_valid) {
        p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
      }
    }
  }

  METAL_FUNC void store_words(threadgroup WT* Ws, const int k_valid) const
      thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    if constexpr (kShort5) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kVPT; ++i) {
        if (col + i < k_valid) {
          const short bit = i * 5;
          const short word = bit / 16;
          const short shift = bit % 16;
          uint32_t code = uint32_t(raw16[word]) >> shift;
          if (shift > 11 && word + 1 < kShorts) {
            code |= uint32_t(raw16[word + 1]) << (16 - shift);
          }
          dst[i] = Q::dq(p[i / kGV], code & kMask);
        }
      }
    } else if constexpr (kBits == 3 || kBits == 5) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kVPT; ++i) {
        if (col + i < k_valid) {
          const short bit = i * kBits;
          const short word = bit / 32;
          const short shift = bit % 32;
          uint32_t code = raw[word] >> shift;
          if (shift > 32 - kBits && word + 1 < kWords) {
            code |= raw[word + 1] << (32 - shift);
          }
          dst[i] = Q::dq(p[i / kGV], code & kMask);
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kWords; i++) {
        if (col + i * kPer < k_valid) {
          vec<WT, kPer> v;
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kPer; j++) {
            v[j] = Q::dq(p[i / kWPG], (raw[i] >> (kBits * j)) & kMask);
          }
          *(threadgroup vec<WT, kPer>*)(dst + i * kPer) = v;
        }
      }
    }
  }

  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    store_words(Ws, G::kBK);
  }

  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kVPT; i++) {
      dst[i] = WT(0);
    }
  }
};

template <typename T, typename WT, int BKP, bool FULL>
METAL_FUNC void sub_step(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xn,
    const threadgroup WT* ws,
    const int K,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;
    volatile int compiler_barrier;
    Atile.load(xn, K);
    Btile.template load<WT, BKP, 1>(ws);
    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});
    (void)compiler_barrier;
  } else {
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        Arow.load_safe(xn + mm * 16 * K, K, short2(kSK, sgp_sm - mm * 16));
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

template <typename T, short R>
METAL_FUNC void load_a_map(
    thread NAXTile<T, R, kTK>& A,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const short i0) {
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < R; r++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const device T* xp = xk + a_off[i0 + r][h];
      STEEL_PRAGMA_UNROLL
      for (short kk = 0; kk < kTK; kk++) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(xp + kk * 16);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
          A.frag_at(r, kk)[h * 4 + c] = v[c];
        }
      }
    }
  }
}

template <typename T, typename WT, int BKP, bool FULL>
METAL_FUNC void sub_step_map(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const threadgroup WT* ws,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;
    volatile int compiler_barrier;
    load_a_map<T, kTM>(Atile, xk, a_off, 0);
    Btile.template load<WT, BKP, 1>(ws);
    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});
    (void)compiler_barrier;
  } else {
    const short2 sc = BaseNAXFrag::get_coord();
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        load_a_map<T, 1>(Arow, xk, a_off, mm);
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          if (mm * 16 + h * 8 + sc.y >= sgp_sm) {
            STEEL_PRAGMA_UNROLL
            for (short kk = 0; kk < kTK; kk++) {
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; c++) {
                Arow.frag_at(0, kk)[h * 4 + c] = T(0);
              }
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

METAL_FUNC void map_rows(
    thread uint (&a_off)[kTM][2],
    const device uint32_t* rmap,
    const int row_start,
    const int tile_rows,
    const int m0,
    const int K) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(m0 + i * 16 + h * 8 + int(sc.y), tile_rows - 1);
      a_off[i][h] = rmap[row_start + r] * uint(K) + uint(sc.x);
    }
  }
}

template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI = 0,
    bool MAP = false>
METAL_FUNC void gather_seg(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const ActArgs args = ActArgs{}) {
  using WT = typename Q::WT;
  constexpr bool kPair = EPI != 0;
  static_assert(!kPair || ALIGN_N, "paired gate/up tiles are full");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int k_remain = K - K_it * G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;
  const int ldy = kPair ? half_n : N;

  const size_t w_row = size_t(expert) * N + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  if constexpr (!MAP) {
    x += size_t(row_start) * K;
  }
  y += size_t(row_start) * ldy + w_col;

  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const short sgp_sn =
      ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
  const bool sg_active = sgp_sm > 0;
  uint a_off[kTM][2];
  if constexpr (MAP) {
    map_rows(a_off, rmap, row_start, rows, int(tm), K);
  }

  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  const device T* xn = MAP ? x : x + tm * K;
  const threadgroup WT* ws = Ws + tn * BKP;

  dispatch_bool(sgp_sm == kSM, [&](auto kAlignedM) {
    for (int k = 0; k < K_it; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch(k);
          loader.store(Ws);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
      xn += G::kBK;
    }

    if (!ALIGN_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch_tail(K_it, k_remain);
          loader.store_words(Ws, k_remain);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
    }

    if constexpr (kPair) {
      if (sg_active) {
        store_act<T, EPI>(
            Dtile, y + tm * ldy + tn / 2, ldy, int(sgp_sm), args);
      }
    } else if (kAlignedM.value && sgp_sn == kSN) {
      Dtile.store(y + tm * N + tn, N);
    } else if (sg_active) {
      Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
    }
  });
}

template <
    typename T,
    typename Q,
    typename G,
    int EPI = 0,
    bool MAP = false>
METAL_FUNC void gather_db(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const ActArgs args = ActArgs{}) {
  using WT = typename Q::WT;
  static_assert(G::kBK == 64, "db runs 64-deep K steps");
  constexpr bool kPair = EPI != 0;
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  constexpr int kTile = kBN * BKP;
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;

  const size_t w_row = size_t(expert) * N + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);

  const int m0 = kSM * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);
  const device T* xs = MAP
      ? x
      : x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * K;

  const short2 sc = BaseNAXFrag::get_coord();
  metal::conditional_t<MAP, uint, int> x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      if constexpr (MAP) {
        x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) +
            uint(sc.x);
      } else {
        x_off[i][h] = r * K + sc.x;
      }
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + (sgid % kWN) * kSN * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  if (loads) {
    loader.fetch(0);
    loader.store(Ws);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more && loads) {
      loader.fetch(kb + 1);
    }
    const threadgroup WT* wb = wsg + (kb & 1) * kTile;
    STEEL_PRAGMA_UNROLL
    for (short kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
      NAXTile<WT, kTN, 2> Btile;
      Btile.template load<WT, BKP, 1>(wb + kk1);
      const int k = kb * G::kBK + kk1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        if (i < m_frags) {
          NAXTile<T, 1, 2> Atile;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const device T* xp = xs + x_off[i][h] + k;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
              Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; kk++) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < kTN; j += 2) {
              BaseNAXFrag::mma(
                  D.frag_at(i, j),
                  D.frag_at(i, j + 1),
                  Atile.frag_at(0, kk),
                  metal::bool_constant<false>{},
                  Btile.frag_at(j, kk),
                  Btile.frag_at(j + 1, kk),
                  metal::bool_constant<true>{});
            }
          }
        }
      }
    }
    if (more && loads) {
      loader.store(Ws + ((kb + 1) & 1) * kTile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (kPair) {
    if (rows > 0) {
      store_act<T, EPI>(
          D,
          y + size_t(row_start + m0) * half_n + w_col + (kSN / 2) * (sgid % kWN),
          half_n,
          rows,
          args);
    }
  } else {
    device T* yb = y + size_t(row_start + m0) * N + y_col + kSN * (sgid % kWN);
    if (rows >= kSM) {
      D.store(yb, N);
    } else if (rows > 0) {
      D.store_safe(yb, N, short2(kSN, short(rows)));
    }
  }
}

template <int GX>
METAL_FUNC bool tile_of(
    const device uint32_t* tiles,
    const uint tile_count,
    const uint3 tid,
    const int N,
    thread uint4& desc,
    thread int& y_col) {
  uint t;
  uint c;
  if constexpr (GX > 0) {
    const uint n_cols = uint((N + kBN - 1) / kBN);
    t = (tid.y / n_cols) * GX + tid.x;
    c = tid.y % n_cols;
  } else {
    t = tid.y;
    c = tid.x;
  }
  if (t >= tile_count) {
    return false;
  }
  desc = *((const device uint4*)tiles + t);
  y_col = int(c) * kBN;
  return true;
}

} // namespace omlx_gqmm
"""

_MM_SOURCE_TMPL = """
    using Q = omlx_gqmm::AffineQ<T, GS, BITS>;
    using G = omlx_gqmm::Geo<BM, BK>;
    using WT = typename Q::WT;
    constexpr int BKP = BK + 16 / sizeof(WT);
    threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP +
                      PAD / sizeof(WT)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(
            tiles, tile_count[0], threadgroup_position_in_grid, params[0],
            desc, y_col)) {{
        return;
    }}
    Q q{{scales, biases}};
    if constexpr (SCHED == 1) {{
        omlx_gqmm::gather_db<T, Q, G, 0, {mapped}>(
            x, {rmap}, (const device uint8_t*)w, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
    }} else {{
        omlx_gqmm::gather_seg<T, Q, G, ALIGN_N, ALIGN_K, 0, {mapped}>(
            x, {rmap}, (const device uint8_t*)w, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
    }}
"""

_ACT_HEADER = """
namespace omlx_gqmm {

template <typename T, int EPI>
METAL_FUNC T act(T g, T u, thread const ActArgs& a) {
  const float fg = float(g);
  const float fu = float(u);
  float sig = 1.0f / (1.0f + metal::exp(-metal::abs(fg)));
  sig = fg < 0.0f ? 1.0f - sig : sig;
  return static_cast<T>(
      metal::precise::tanh(fg / a.gcap) * a.gcap * sig *
      metal::precise::tanh(fu / a.ucap) * a.ucap);
}

template <typename T, int EPI, typename DTile>
METAL_FUNC void store_act(
    thread const DTile& D,
    device T* y,
    const int ld,
    const int rows,
    thread const ActArgs& args) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < DTile::kTileRows; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < BaseNAXFrag::kElemRows; h++) {
      const int r = i * BaseNAXFrag::kFragRows +
          h * BaseNAXFrag::kElemRowsJump + sc.y;
      if (r < rows) {
        vec<T, BaseNAXFrag::kElemCols> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
          const short e = h * BaseNAXFrag::kElemCols + j;
          v[j] = act<T, EPI>(
              static_cast<T>(D.frag_at(i, 0)[e]),
              static_cast<T>(D.frag_at(i, 1)[e]),
              args);
        }
        *(device vec<T, BaseNAXFrag::kElemCols>*)(y + size_t(r) * ld + sc.x) =
            v;
      }
    }
  }
}

} // namespace omlx_gqmm
"""

_ACT_SOURCE_TMPL = """
    using Q = omlx_gqmm::AffineQ<T, GS, BITS>;
    using G = omlx_gqmm::Geo<BM, BK>;
    using WT = typename Q::WT;
    constexpr int BKP = BK + 16 / sizeof(WT);
    threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP +
                      PAD / sizeof(WT)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(
            tiles, tile_count[0], threadgroup_position_in_grid, params[0],
            desc, y_col)) {{
        return;
    }}
    Q q{{scales, biases}};
    const omlx_gqmm::ActArgs args{{caps[0], caps[1]}};
    if constexpr (SCHED == 1) {{
        omlx_gqmm::gather_db<T, Q, G, EPI, {mapped}>(
            x, {rmap}, (const device uint8_t*)w, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, args);
    }} else {{
        omlx_gqmm::gather_seg<T, Q, G, true, ALIGN_K, EPI, {mapped}>(
            x, {rmap}, (const device uint8_t*)w, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, args);
    }}
"""

_AFFINE_SOURCE = _MM_SOURCE_TMPL.format(mapped="false", rmap="tiles")
_AFFINE_MAP_SOURCE = _MM_SOURCE_TMPL.format(mapped="true", rmap="rmap")
_AFFINE_ACT_SOURCE = _ACT_SOURCE_TMPL.format(mapped="false", rmap="tiles")
_AFFINE_ACT_MAP_SOURCE = _ACT_SOURCE_TMPL.format(mapped="true", rmap="rmap")


class Plan(NamedTuple):
    sched: int
    bm: int
    bk: int
    gx: int
    pad: int

    def describe(self) -> str:
        s = f"{_SCHED_NAMES[self.sched]} {self.bm}x{_BN} bk{self.bk}"
        if self.gx:
            s += f" gx{self.gx}"
        if self.pad:
            s += f" pad{self.pad}"
        return s


_lock = threading.RLock()
_kernels: dict[str, object] = {}
_header_failed = False
_verified: dict[tuple, bool] = {}

_CANARY_COUNTS = (70, 0, 5, 33, 64, 17, 140, 11)


def _get_kernel(kind: str):
    global _header_failed
    kernel = _kernels.get(kind)
    if kernel is not None or _header_failed:
        return kernel
    with _lock:
        kernel = _kernels.get(kind)
        if kernel is not None:
            return kernel
        if kind == "scan":
            kernel = mx.fast.metal_kernel(
                name="inkling_turbo_gqmm_tile_scan",
                input_names=["idx", "params"],
                output_names=["tiles", "tile_count"],
                header=_SCAN_HEADER,
                source=_SCAN_SOURCE,
            )
            _kernels[kind] = kernel
            return kernel

        mlx_src = _read_mlx_headers(_MLX_MM_HEADERS)
        if mlx_src is None:
            _header_failed = True
            logger.warning(
                "mlx NAX headers not found under %s; NAX sorted gather_qmm disabled",
                Path(mx.__file__).parent / "include",
            )
            return None
        mapped = kind.endswith("_map")
        is_act = kind.removesuffix("_map") == "affine_act"
        inputs = ["x", "w", "scales", "biases", "tiles", "tile_count", "params"]
        if is_act:
            inputs.append("caps")
        if mapped:
            inputs.append("rmap")
        name, source = {
            "affine": ("inkling_turbo_gqmm_affine", _AFFINE_SOURCE),
            "affine_map": ("inkling_turbo_gqmm_affine_map", _AFFINE_MAP_SOURCE),
            "affine_act": ("inkling_turbo_gqmm_affine_softswiglu", _AFFINE_ACT_SOURCE),
            "affine_act_map": (
                "inkling_turbo_gqmm_affine_softswiglu_map",
                _AFFINE_ACT_MAP_SOURCE,
            ),
        }[kind]
        header = mlx_src + _MM_HEADER + (_ACT_HEADER if is_act else "")
        kernel = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=["y"],
            header=header,
            source=source,
        )
        _kernels[kind] = kernel
        return kernel


def _plan(rows: int, experts: int, K: int, N: int) -> Plan:
    if K % 64 or N % 64:
        return Plan(_SCHED_SEG, 64, 64, 0, 0)
    per_expert = rows / max(1, experts)
    if per_expert < 36 or (K < 1024 and per_expert < 120):
        return Plan(_SCHED_DB, 64, 64, 0, 0)
    if K < 1024:
        return Plan(_SCHED_SEG, 96, 128, _GX, 0)
    if per_expert < 48:
        return Plan(_SCHED_DB, 64, 64, _GX, 0)
    if per_expert < 96:
        return Plan(_SCHED_DB, 96, 64, _GX, 0)
    return Plan(_SCHED_SEG, 128, 128, _GX, 8192)


def supports(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: Optional[mx.array],
    indices: mx.array,
    group_size: int,
    bits: int,
    row_map: Optional[mx.array] = None,
) -> bool:
    if not nax_available() or not probe_nax_headers()["ok"]:
        return False
    if x.dtype not in (mx.bfloat16, mx.float16):
        return False
    if x.ndim != 3 or x.shape[1] != 1 or indices.ndim != 1:
        return False
    M, K = int(indices.shape[0]), int(x.shape[2])
    if row_map is None:
        if int(x.shape[0]) != M:
            return False
    elif (
        row_map.ndim != 1
        or int(row_map.shape[0]) != M
        or row_map.dtype != mx.uint32
        or int(x.shape[0]) * K >= 2**32
    ):
        return False
    if M < 8 or indices.dtype != mx.uint32:
        return False
    if w.ndim != 3 or w.dtype != mx.uint32:
        return False
    E, N = int(w.shape[0]), int(w.shape[1])
    if E == 0 or E > _MAX_EXPERTS or N == 0 or N % 32 or K % 32:
        return False
    if bits not in (2, 3, 4, 5, 8) or group_size not in (32, 64, 128):
        return False
    if bits in (2, 3) and (group_size != 64 or K % 64):
        return False
    if biases is None or K % group_size:
        return False
    if scales.dtype != x.dtype or biases.dtype != x.dtype or biases.shape != scales.shape:
        return False
    if w.shape[2] * 32 != K * bits:
        return False
    return scales.shape == (E, N, K // group_size)


def _launch(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    indices: mx.array,
    group_size: int,
    bits: int,
    plan: Plan,
    *,
    epi: int = 0,
    caps: Optional[tuple[float, float]] = None,
    row_map: Optional[mx.array] = None,
) -> Optional[mx.array]:
    scan = _get_kernel("scan")
    kind = "affine_act" if epi else "affine"
    if row_map is not None:
        kind += "_map"
    mm = _get_kernel(kind)
    if scan is None or mm is None:
        return None
    M, K = int(indices.shape[0]), int(x.shape[2])
    E, N = int(w.shape[0]), int(w.shape[1])
    bm = plan.bm
    max_tiles = (M + bm - 1) // bm + min(E, M)
    tiles, tile_count = scan(
        inputs=[indices, mx.array([M, E, max_tiles], dtype=mx.int32)],
        template=[("BM", bm), ("MAXE", _MAX_EXPERTS)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(max_tiles * 4,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    inputs: list[mx.array] = [
        x,
        w,
        scales,
        biases,
        tiles,
        tile_count,
        mx.array([N, K], dtype=mx.int32),
    ]
    template: list[tuple[str, object]] = [
        ("T", x.dtype),
        ("GS", group_size),
        ("BITS", bits),
        ("SCHED", int(plan.sched)),
    ]
    if epi:
        assert caps is not None
        inputs.append(mx.array([float(caps[0]), float(caps[1])], dtype=mx.float32))
        template.append(("EPI", int(epi)))
    else:
        template.append(("ALIGN_N", N % _BN == 0))
    if row_map is not None:
        inputs.append(row_map)
    template += [
        ("ALIGN_K", K % plan.bk == 0),
        ("BM", bm),
        ("BK", plan.bk),
        ("GX", plan.gx),
        ("PAD", plan.pad),
    ]
    n_cols = (N + _BN - 1) // _BN
    if plan.gx:
        tg_grid = (plan.gx, ((max_tiles + plan.gx - 1) // plan.gx) * n_cols)
    else:
        tg_grid = (n_cols, max_tiles)
    return mm(
        inputs=inputs,
        template=template,
        grid=(tg_grid[0] * 32, tg_grid[1] * _WN, bm // 32),
        threadgroup=(32, _WN, bm // 32),
        output_shapes=[(M, 1, N // 2 if epi else N)],
        output_dtypes=[x.dtype],
    )[0]


def _canary_k(plan: Plan, align_k: bool) -> int:
    return 256 if align_k else (320 if plan.bk == 128 else 160)


def _canary_problem(dtype, bits: int, group_size: int, N: int, K: int, x_scale=0.5):
    E = len(_CANARY_COUNTS)
    k_w, k_x = mx.random.split(mx.random.key(0x2267), 2)
    wf = (mx.random.normal((E, N, K), key=k_w) * 0.05).astype(dtype)
    wq, scales, biases = mx.quantize(wf, group_size=group_size, bits=bits)
    wd = mx.dequantize(wq, scales, biases, group_size=group_size, bits=bits)
    idx = mx.array(
        [e for e, n in enumerate(_CANARY_COUNTS) for _ in range(n)],
        dtype=mx.uint32,
    )
    M = int(idx.shape[0])
    x = (mx.random.normal((M, 1, K), key=k_x) * x_scale).astype(dtype)
    return wq, scales, biases, wd, x, idx


def _bits_equal(a: mx.array, b: mx.array) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return bool(mx.array_equal(a.view(view), b.view(view)).item())


def _self_test(key: tuple) -> Optional[bool]:
    dtype, bits, group_size, plan, align_n, align_k = key
    N = 128 if align_n else 96
    K = _canary_k(plan, align_k)
    try:
        wq, scales, biases, wd, x, idx = _canary_problem(
            dtype, bits, group_size, N, K
        )
        out = _launch(x, wq, scales, biases, idx, group_size, bits, plan)
        if out is None:
            return False
        if K % 64 == 0:
            ref = mx.gather_qmm(
                x,
                wq,
                scales,
                biases,
                rhs_indices=idx,
                transpose=True,
                group_size=group_size,
                bits=bits,
                sorted_indices=True,
            )
            ok = _bits_equal(out, ref)
        else:
            ref = x.astype(mx.float32) @ wd[idx].swapaxes(-1, -2).astype(mx.float32)
            err = float(mx.abs(out.astype(mx.float32) - ref).max().item())
            scale = float(mx.abs(ref).max().item())
            ok = err <= scale / 64.0
    except Exception as exc:  # noqa: BLE001
        if "transformation" in str(exc):
            return None
        logger.warning("NAX sorted gather_qmm self-test raised for %s: %s", key, exc)
        return False
    if not ok:
        logger.warning("NAX sorted gather_qmm canary mismatch for %s", key)
    return ok


def _self_test_map(key: tuple) -> Optional[bool]:
    dtype, bits, group_size, plan, align_n, align_k = key[:6]
    n = 128 if align_n else 96
    k = _canary_k(plan, align_k)
    try:
        m = sum(_CANARY_COUNTS)
        t = m // 3
        wq, scales, biases, _, _, idx = _canary_problem(
            dtype, bits, group_size, n, k
        )
        x_tok = mx.random.normal((t, 1, k), key=mx.random.key(0x70D)).astype(dtype)
        row_map = ((mx.arange(m, dtype=mx.uint32) * 7 + 3) % t).astype(mx.uint32)
        out = _launch(x_tok, wq, scales, biases, idx, group_size, bits, plan, row_map=row_map)
        ref = _launch(x_tok[row_map], wq, scales, biases, idx, group_size, bits, plan)
        if out is None or ref is None:
            return False
        ok = _bits_equal(out, ref)
    except Exception as exc:  # noqa: BLE001
        if "transformation" in str(exc):
            return None
        logger.warning("NAX row-map self-test raised for %s: %s", key, exc)
        return False
    return ok


def _self_test_act(key: tuple) -> Optional[bool]:
    from .moe import softcapped_swiglu_fused

    dtype, bits, group_size, plan, _, align_k, epi, caps = key
    K = _canary_k(plan, align_k)
    try:
        M = sum(_CANARY_COUNTS)
        row_scale = mx.power(10.0, mx.linspace(-1.0, 1.2, M)).reshape(M, 1, 1)
        wq, scales, biases, _, x, idx = _canary_problem(
            dtype, bits, group_size, 2 * _BN, K, x_scale=row_scale
        )
        out = _launch(
            x, wq, scales, biases, idx, group_size, bits, plan, epi=epi, caps=caps
        )
        gate_up = _launch(x, wq, scales, biases, idx, group_size, bits, plan)
        if out is None or gate_up is None:
            return False
        ref = softcapped_swiglu_fused(gate_up, _BN, caps[0], caps[1])
        ok = _bits_equal(out, ref)
    except Exception as exc:  # noqa: BLE001
        if "transformation" in str(exc):
            return None
        logger.warning("NAX softcapped SwiGLU self-test raised for %s: %s", key, exc)
        return False
    if not ok:
        logger.warning("NAX softcapped SwiGLU canary mismatch for %s", key)
    return ok


def _self_test_act_map(key: tuple) -> Optional[bool]:
    dtype, bits, group_size, plan, _, align_k, epi, caps, _ = key
    K = _canary_k(plan, align_k)
    try:
        M = sum(_CANARY_COUNTS)
        T = M // 3
        tok_scale = mx.power(10.0, mx.linspace(-1.0, 1.2, T)).reshape(T, 1, 1)
        wq, scales, biases, _, _, idx = _canary_problem(
            dtype, bits, group_size, 2 * _BN, K
        )
        x_tok = (
            mx.random.normal((T, 1, K), key=mx.random.key(0x70C)) * tok_scale
        ).astype(dtype)
        row_map = ((mx.arange(M, dtype=mx.uint32) * 7 + 3) % T).astype(mx.uint32)
        out = _launch(
            x_tok,
            wq,
            scales,
            biases,
            idx,
            group_size,
            bits,
            plan,
            epi=epi,
            caps=caps,
            row_map=row_map,
        )
        ref = _launch(
            x_tok[row_map],
            wq,
            scales,
            biases,
            idx,
            group_size,
            bits,
            plan,
            epi=epi,
            caps=caps,
        )
        if out is None or ref is None:
            return False
        ok = _bits_equal(out, ref)
    except Exception as exc:  # noqa: BLE001
        if "transformation" in str(exc):
            return None
        logger.warning("NAX softcapped SwiGLU row-map self-test raised for %s: %s", key, exc)
        return False
    return ok


def _checked(key: tuple, test) -> bool:
    ok = _verified.get(key)
    if ok is None:
        with _lock:
            ok = _verified.get(key)
            if ok is None:
                ok = test(key)
                if ok is not None:
                    _verified[key] = ok
    return bool(ok)


def sort_routes(
    x: mx.array, indices: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute sorted expert indices & inverse order without copying replicated ``x``."""
    *_, top_k = indices.shape
    flat = indices.reshape(-1).astype(mx.uint32)
    order = mx.argsort(flat).astype(mx.uint32)
    if order.size >= 4096:
        inv_order = mx.put_along_axis(
            mx.zeros_like(order),
            order,
            mx.arange(order.size, dtype=order.dtype),
            axis=0,
        )
    else:
        inv_order = mx.argsort(order).astype(mx.uint32)
    x_tok = x.reshape(-1, 1, x.shape[-1])
    row_map = (order // top_k).astype(mx.uint32)
    return x_tok, row_map, flat[order], inv_order


def sorted_gather_qmm_nax(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    indices: mx.array,
    *,
    group_size: int,
    bits: int,
    row_map: Optional[mx.array] = None,
    verify: bool = True,
) -> Optional[mx.array]:
    """Segmented/double-buffered NAX sorted ``gather_qmm`` for affine weights."""
    indices = indices.astype(mx.uint32)
    if not supports(x, w, scales, biases, indices, group_size, bits, row_map):
        return None
    M, K = int(indices.shape[0]), int(x.shape[2])
    E, N = int(w.shape[0]), int(w.shape[1])
    plan = _plan(M, E, K, N)
    if plan.sched == _SCHED_DB and (K % 64 or N % 64 or plan.bk != 64):
        plan = plan._replace(sched=_SCHED_SEG)
    if verify:
        key = (x.dtype, bits, group_size, plan, N % _BN == 0, K % plan.bk == 0)
        if not _checked(key, _self_test):
            return None
        if row_map is not None and not _checked(key + ("map",), _self_test_map):
            return None
    return _launch(x, w, scales, biases, indices, group_size, bits, plan, row_map=row_map)


def sorted_gather_qmm_softcapped_swiglu_nax(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    indices: mx.array,
    *,
    group_size: int,
    bits: int,
    gate_cap: float,
    up_cap: float,
    row_map: Optional[mx.array] = None,
    verify: bool = True,
) -> Optional[mx.array]:
    """Fused ``[gate; up]`` NAX sorted gather + softcapped SwiGLU epilogue (returns ``[M, 1, inter]``)."""
    indices = indices.astype(mx.uint32)
    if not supports(x, w, scales, biases, indices, group_size, bits, row_map):
        return None
    M, K = int(indices.shape[0]), int(x.shape[2])
    E, N = int(w.shape[0]), int(w.shape[1])
    if N % _BN:
        return None
    caps = (float(gate_cap), float(up_cap))
    if not all(math.isfinite(c) and c > 0.0 for c in caps):
        return None
    plan = _plan(M, E, K, N)
    if plan.sched == _SCHED_DB and (K % 64 or plan.bk != 64):
        plan = plan._replace(sched=_SCHED_SEG)
    if verify:
        key = (x.dtype, bits, group_size, plan, True, K % plan.bk == 0)
        if not _checked(key, _self_test) or not _checked(
            key + (_EPI_SOFTCAPPED_SWIGLU, caps), _self_test_act
        ):
            return None
        if row_map is not None and not _checked(
            key + (_EPI_SOFTCAPPED_SWIGLU, caps, "map"), _self_test_act_map
        ):
            return None
    return _launch(
        x,
        w,
        scales,
        biases,
        indices,
        group_size,
        bits,
        plan,
        epi=_EPI_SOFTCAPPED_SWIGLU,
        caps=caps,
        row_map=row_map,
    )
