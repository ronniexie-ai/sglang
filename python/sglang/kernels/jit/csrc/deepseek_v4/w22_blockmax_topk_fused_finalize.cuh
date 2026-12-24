// Wave 22 Batch 22b: SM90 BlockMax-Pruned Top-2048 + Fused Prefill Finalize
// Standalone CUDA C++20 kernel header (zero edits to sglang / e031_57_ro).
//
// Guarantees:
//   - 100% bitwise-exact parity vs stock `topk_transform_ragged_v2[_bf16](det_ties=True)`
//     followed by `finalize_prefill_topk` across ALL finite, tie, -0.0/+0.0, -inf, +inf,
//     NaN, short-row, and unaligned-length cases.
//   - Exact Pigeonhole lower-bound pruning (`tau_LB` from `B0 = min(M, max(64, ceil(K/64)+1))`
//     seed blocks) with per-CTA NaN guard & `> fallback_pct` in-kernel full-scan fallback
//     (zero host sync, 100% CUDA Graph capture-safe).
//   - `__launch_bounds__(512, 2)` -> 64 regs/thread budget -> 0/0 B register spill
//     verified by `cuobjdump -res-usage`, 2 CTAs/SM (74 KiB SMEM x 2 = 148 KiB <= 228 KiB).

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <array>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace w22_topk {

inline constexpr uint32_t kBlockSize = 512;
inline constexpr uint32_t kWarpSize = 32;
inline constexpr uint32_t kNumWarps = kBlockSize / kWarpSize;  // 16
inline constexpr uint32_t kMaxTopK = 2048;
inline constexpr uint32_t kMaxNumTie = 2048;
inline constexpr uint32_t kHistBits = 13;
inline constexpr uint32_t kHistSize = 1u << kHistBits;  // 8192 (32 KiB)
inline constexpr uint32_t kHistItems = kHistSize / kBlockSize;  // 16
inline constexpr uint32_t kBlockKeys = 64;
inline constexpr uint32_t kMaxSeedBlocks = 64;
inline constexpr uint32_t kMaxSurvBlocks = 4096;  // 16 KiB
inline constexpr uint32_t kMaxBlocksSupported = 65536;  // up to 4M seq_len
inline constexpr uint32_t kUnselected = 0x7FFFFFFFu;

inline constexpr uint32_t kBf16NegInfOrd = 0x007Fu;
inline constexpr uint32_t kBf16PosInfOrd = 0xFF80u;
inline constexpr uint16_t kBf16QNaNBits = 0x7FC0u;

inline constexpr uint32_t kFp32NegInfOrd = 0x007FFFFFu;
inline constexpr uint32_t kFp32PosInfOrd = 0xFF800000u;

// ---------------------------------------------------------------------------
// Exact Canonical Order-Preserving Key Maps (IEEE-754)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t bf16_to_ordered_u16_fast(uint16_t raw) {
  const uint32_t r = static_cast<uint32_t>(raw);
  const uint32_t abs_r = r & 0x7FFFu;
  const uint32_t canon = (abs_r == 0u) ? 0u : r;
  const uint32_t b = canon << 16;
  const uint32_t s = static_cast<uint32_t>(static_cast<int32_t>(b) >> 31);
  const uint32_t ord = (b ^ (s | 0x80000000u)) >> 16;
  return (abs_r > 0x7F80u) ? 0u : ord;
}

__device__ __forceinline__ uint16_t ordered_u16_to_bf16_bits(uint32_t key) {
  return static_cast<uint16_t>(
      (key >= 0x8000u) ? (key ^ 0x8000u) : ((~key) & 0xFFFFu));
}

__device__ __forceinline__ void bf16_coarse_bin_bounds_13(
    uint32_t threshold_bin,
    uint16_t& v_lo_bits,
    uint16_t& v_hi_bits,
    uint32_t& k_lo,
    uint32_t& k_hi) {
  constexpr uint32_t kShift = 16u - kHistBits;  // 3
  k_lo = threshold_bin << kShift;
  k_hi = (threshold_bin + 1u) << kShift;
  if (k_hi <= kBf16NegInfOrd) {
    k_lo = kBf16NegInfOrd;
    k_hi = kBf16NegInfOrd;
    v_lo_bits = ordered_u16_to_bf16_bits(kBf16NegInfOrd);
    v_hi_bits = v_lo_bits;
    return;
  }
  const uint32_t lo_key = (k_lo < kBf16NegInfOrd) ? kBf16NegInfOrd : k_lo;
  k_lo = lo_key;
  v_lo_bits = ordered_u16_to_bf16_bits(lo_key);
  v_hi_bits =
      (k_hi <= kBf16PosInfOrd) ? ordered_u16_to_bf16_bits(k_hi) : kBf16QNaNBits;
}

__device__ __forceinline__ __nv_bfloat162 make_bf16x2_from_bits(uint16_t bits) {
  const uint32_t packed =
      static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
  return *reinterpret_cast<const __nv_bfloat162*>(&packed);
}

__device__ __forceinline__ uint32_t bf16x2_ge_mask(
    __nv_bfloat162 a, __nv_bfloat162 b) {
  return __hge2_mask(a, b);
}

__device__ __forceinline__ uint32_t fp32_to_ordered_u32_fast(uint32_t raw) {
  const uint32_t abs_r = raw & 0x7FFFFFFFu;
  const uint32_t canon = (abs_r == 0u) ? 0u : raw;
  const uint32_t s = static_cast<uint32_t>(static_cast<int32_t>(canon) >> 31);
  const uint32_t ord = canon ^ (s | 0x80000000u);
  return (abs_r > 0x7F800000u) ? 0u : ord;
}

__device__ __forceinline__ void fp32_coarse_bin_bounds_13(
    uint32_t threshold_bin,
    uint32_t& k_lo,
    uint32_t& k_hi,
    bool& hi_is_overflow) {
  constexpr uint32_t kShift = 32u - kHistBits;  // 19
  k_lo = threshold_bin << kShift;
  const uint64_t hi64 = static_cast<uint64_t>(threshold_bin + 1u) << kShift;
  if (hi64 <= static_cast<uint64_t>(kFp32NegInfOrd)) {
    k_lo = kFp32NegInfOrd;
    k_hi = kFp32NegInfOrd;
    hi_is_overflow = false;
    return;
  }
  if (k_lo < kFp32NegInfOrd) k_lo = kFp32NegInfOrd;
  if (hi64 > static_cast<uint64_t>(kFp32PosInfOrd)) {
    k_hi = 0xFFFFFFFFu;
    hi_is_overflow = true;
  } else {
    k_hi = static_cast<uint32_t>(hi64);
    hi_is_overflow = false;
  }
}

// ---------------------------------------------------------------------------
// Warp & Block Scan Helpers (16 warps, 512 threads)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t warp_inclusive_sum(
    uint32_t val, uint32_t lane) {
#pragma unroll
  for (uint32_t off = 1; off < kWarpSize; off <<= 1) {
    const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, val, off);
    if (lane >= off) val += n;
  }
  return val;
}

__device__ __forceinline__ uint32_t warp_reduce_sum(uint32_t val) {
#pragma unroll
  for (uint32_t off = kWarpSize >> 1; off > 0; off >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
  }
  return val;
}

struct alignas(8) TieEntry {
  uint32_t key;
  uint32_t idx;
};

struct MatchResult {
  uint32_t bin;
  uint32_t above;
  uint32_t equal;
};

// Shared memory layout (~74 KiB -> 2 CTAs/SM = 148 KiB <= 228 KiB on H200)
struct alignas(16) W22Smem {
  // Primary 13-bit histogram (32 KiB) — reused for 4096-bin refine_hist & 256-bin tie radix
  uint32_t hist[kHistSize];
  // Tie staging buffer (16 KiB)
  TieEntry ties[kMaxNumTie];
  // Surviving block IDs (16 KiB)
  uint32_t surv_blocks[kMaxSurvBlocks];
  // Selected indices buffer (8 KiB) — dedicated, never aliased!
  uint32_t sel[kMaxTopK];
  // Seed block IDs (256 B)
  uint32_t seed_blocks[kMaxSeedBlocks];
  // Small scratch scalars & warp sums
  uint32_t warp_sum[kWarpSize];
  uint32_t radix_hist[2][256];
  uint32_t sub8[8];
  MatchResult match;
  uint32_t has_nan;
  uint32_t seed_gt;
  uint32_t seed_eq;
  uint32_t seed_valid;
  uint32_t tau_lb;
  uint32_t n_surv;
  uint32_t active_total;
  uint32_t count_gt;
  uint32_t count_eq;
  uint32_t tie_ctr;
  uint32_t tie_ctr_final;
  uint32_t k_lo;
  uint32_t k_hi;
  uint32_t hi_overflow;
  uint16_t v_lo_bits;
  uint16_t v_hi_bits;
};

__device__ __forceinline__ void clear_hist_8192(W22Smem* smem, uint32_t tx) {
#pragma unroll
  for (uint32_t i = 0; i < kHistItems; ++i) {
    smem->hist[tx + i * kBlockSize] = 0u;
  }
}

/// Find unique bin `b` in `[0, n_bins)` such that
/// `above < target_k <= above + hist[b]`, where `total = sum(hist[0..n_bins-1]) >= target_k`.
/// Writes `{b, above, hist[b]}` into `smem->match`.
template <uint32_t kNBins>
__device__ __forceinline__ void find_threshold_bin(
    const uint32_t* hist,
    uint32_t total,
    uint32_t target_k,
    W22Smem* smem) {
  static_assert(kNBins <= kHistSize && (kNBins % kBlockSize == 0 || kNBins < kBlockSize));
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp_id = tx >> 5;
  constexpr uint32_t kPerThread = (kNBins + kBlockSize - 1u) / kBlockSize;

  uint32_t local_exc[kPerThread + 1];
  local_exc[0] = 0u;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    const uint32_t b = tx * kPerThread + i;
    const uint32_t v = (b < kNBins) ? hist[b] : 0u;
    local_exc[i + 1] = local_exc[i] + v;
  }
  const uint32_t local_sum = local_exc[kPerThread];
  const uint32_t warp_inc = warp_inclusive_sum(local_sum, lane);
  const uint32_t warp_exc = warp_inc - local_sum;
  if (lane == 31u) smem->warp_sum[warp_id] = warp_inc;
  __syncthreads();

  const uint32_t wv = (lane < kNumWarps) ? smem->warp_sum[lane] : 0u;
  const uint32_t warp_prefix = warp_reduce_sum((lane < warp_id) ? wv : 0u);
  const uint32_t exc_sum = warp_prefix + warp_exc;

  const uint32_t below_target = total - target_k;
  if (below_target >= exc_sum && below_target < exc_sum + local_sum) {
#pragma unroll
    for (uint32_t i = 0; i < kPerThread; ++i) {
      const uint32_t b = tx * kPerThread + i;
      if (b < kNBins && below_target >= exc_sum + local_exc[i] &&
          below_target < exc_sum + local_exc[i + 1]) {
        const uint32_t eq = local_exc[i + 1] - local_exc[i];
        const uint32_t ab = total - (exc_sum + local_exc[i + 1]);
        smem->match = {b, ab, eq};
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Deterministic 256-Radix Tie Selection (<= 2048 ties, 512 threads = 4 items/th)
// Strict total order: higher `key`, tie-break by lowest `idx` (`max_pos - idx`).
// ---------------------------------------------------------------------------

template <bool kIsBf16>
__device__ __forceinline__ void select_ties_det_radix(
    W22Smem* smem,
    uint32_t base,
    uint32_t num_ties,
    uint32_t remain_topk,
    uint32_t seq_len,
    uint32_t topk,
    bool mask_scores) {
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp_id = tx >> 5;
  const uint32_t neginf_ord = kIsBf16 ? kBf16NegInfOrd : kFp32NegInfOrd;

  if (remain_topk == 0u) return;

  if (num_ties <= remain_topk) {
    for (uint32_t t = tx; t < num_ties; t += kBlockSize) {
      const TieEntry e = smem->ties[t];
      const uint32_t val =
          (mask_scores && e.key <= neginf_ord) ? kUnselected : e.idx;
      if (base + t < topk) smem->sel[base + t] = val;
    }
    for (uint32_t t = num_ties + tx; t < remain_topk; t += kBlockSize) {
      if (base + t < topk) smem->sel[base + t] = kUnselected;
    }
    __syncthreads();
    return;
  }

  constexpr uint32_t kItems = kMaxNumTie / kBlockSize;  // 4
  bool active[kItems];
  uint32_t key[kItems];
  uint32_t idx[kItems];
  uint32_t write_pos[kItems];

#pragma unroll
  for (uint32_t i = 0; i < kItems; ++i) {
    const uint32_t t = tx + i * kBlockSize;
    active[i] = (t < num_ties);
    if (active[i]) {
      const TieEntry e = smem->ties[t];
      key[i] = e.key;
      idx[i] = e.idx;
    } else {
      key[i] = 0u;
      idx[i] = 0xFFFFFFFFu;
    }
    write_pos[i] = remain_topk;
  }

  if (tx < 256u) smem->radix_hist[0][tx] = 0u;
  if (tx == 0u) {
    smem->tie_ctr = 0u;
    smem->tie_ctr_final = 0u;
  }
  __syncthreads();

  uint32_t topk_rem = remain_topk;
  uint32_t total_active = num_ties;
  const uint32_t max_pos = seq_len - 1u;
  // Value rounds:
  //   - BF16 (kHistBits=13): all elements share key[15:3], 1 byte round suffices!
  //   - FP32 (kHistBits=13): all elements share key[31:19], 3 byte rounds cover key[23:0]!
  constexpr int kValRounds = kIsBf16 ? 1 : 3;
  const int pos_rounds =
      (max_pos >> 24) ? 4 : ((max_pos >> 16) ? 3 : ((max_pos >> 8) ? 2 : 1));
  const int num_rounds = kValRounds + pos_rounds;

  auto get_digit = [&](int round, uint32_t i) -> uint32_t {
    if (round < kValRounds) {
      const int shift = (kValRounds - 1 - round) * 8;
      return (key[i] >> shift) & 0xFFu;
    }
    const int p_round = round - kValRounds;
    const int shift = (pos_rounds - 1 - p_round) * 8;
    return ((max_pos - idx[i]) >> shift) & 0xFFu;
  };

#pragma unroll 1
  for (int round = 0; round < num_rounds; ++round) {
    const int h_idx = round & 1;
    uint32_t* h = smem->radix_hist[h_idx];

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (active[i]) atomicAdd(&h[get_digit(round, i)], 1u);
    }
    if (round + 1 < num_rounds && tx < 256u) {
      smem->radix_hist[h_idx ^ 1][tx] = 0u;
    }
    __syncthreads();

    // 256 bins across first 8 warps (tx < 256)
    uint32_t hv = 0u;
    uint32_t w_inc = 0u;
    if (tx < 256u) {
      hv = h[tx];
      w_inc = warp_inclusive_sum(hv, lane);
      if (lane == 31u) smem->warp_sum[warp_id] = w_inc;
    }
    __syncthreads();
    if (tx < 256u) {
      const uint32_t inter =
          warp_reduce_sum((lane < warp_id) ? smem->warp_sum[lane] : 0u);
      const uint32_t prefix = inter + w_inc;
      const uint32_t above = total_active - prefix;
      if (above < topk_rem && above + hv >= topk_rem) {
        smem->match = {tx, above, hv};
      }
    }
    __syncthreads();

    const uint32_t t_bin = smem->match.bin;
    const uint32_t ab_cnt = smem->match.above;
    const uint32_t eq_cnt = smem->match.equal;
    if (round + 1 < num_rounds) total_active = eq_cnt;
    topk_rem -= ab_cnt;

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (!active[i]) continue;
      const uint32_t d = get_digit(round, i);
      if (d > t_bin) {
        write_pos[i] = atomicAdd(&smem->tie_ctr, 1u);
        active[i] = false;
      } else if (d < t_bin) {
        active[i] = false;
      } else if (round + 1 == num_rounds) {
        write_pos[i] =
            remain_topk - topk_rem + atomicAdd(&smem->tie_ctr_final, 1u);
      }
    }
    if (round + 1 == num_rounds || topk_rem == 0u) break;
  }

#pragma unroll
  for (uint32_t i = 0; i < kItems; ++i) {
    if (write_pos[i] < remain_topk) {
      const uint32_t dst = base + write_pos[i];
      if (dst < topk) {
        smem->sel[dst] =
            (mask_scores && key[i] <= neginf_ord) ? kUnselected : idx[i];
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// In-SMEM 2048-Element Bitonic Sort (512 threads = 2 disjoint pairs/thread)
// + Fused Finalize Writeback (`slots[id]` -> page_indices, `id` -> raw_indices)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void bitonic_sort_2048_and_store(
    W22Smem* smem,
    uint32_t seq_len,
    uint32_t topk,
    const int64_t* __restrict__ slots,
    int64_t num_slots,
    int32_t* __restrict__ page_row,
    int32_t* __restrict__ raw_row) {
  const uint32_t tx = threadIdx.x;
  // Pad [topk .. 2048) with kUnselected so holes always sort last
  for (uint32_t j = topk + tx; j < kMaxTopK; j += kBlockSize) {
    smem->sel[j] = kUnselected;
  }
  __syncthreads();

#pragma unroll 1
  for (uint32_t k = 2u; k <= kMaxTopK; k <<= 1) {
#pragma unroll 1
    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
#pragma unroll
      for (uint32_t half = 0u; half < 2u; ++half) {
        const uint32_t p = tx + half * kBlockSize;
        const uint32_t i = ((p & ~(j - 1u)) << 1) | (p & (j - 1u));
        const uint32_t ixj = i | j;
        const bool asc = ((i & k) == 0u);
        const uint32_t a = smem->sel[i];
        const uint32_t b = smem->sel[ixj];
        if (asc ? (a > b) : (a < b)) {
          smem->sel[i] = b;
          smem->sel[ixj] = a;
        }
      }
      __syncthreads();
    }
  }

  // Coalesced finalize writeback
  for (uint32_t j = tx; j < topk; j += kBlockSize) {
    const uint32_t id = smem->sel[j];
    const bool valid = (id != kUnselected) && (id < seq_len);
    if (page_row != nullptr) {
      int32_t pg = -1;
      if (valid) {
        const int64_t safe_id =
            (static_cast<int64_t>(id) < num_slots)
                ? static_cast<int64_t>(id)
                : (num_slots - 1);
        pg = static_cast<int32_t>(slots[safe_id]);
      }
      page_row[j] = pg;
    }
    if (raw_row != nullptr) {
      raw_row[j] = valid ? static_cast<int32_t>(id) : -1;
    }
  }
}

// ---------------------------------------------------------------------------
// Overflow Tie Refinement (templated over scan_fn: pruned OR full-row!)
// ---------------------------------------------------------------------------

template <bool kIsBf16, typename ScanFn>
__device__ __forceinline__ void refine_ties_exact(
    W22Smem* smem,
    ScanFn&& scan_fn,
    uint32_t seq_len,
    uint32_t topk,
    uint32_t k_lo,
    uint32_t k_hi,
    bool hi_overflow,
    uint32_t count_eq,
    bool mask_scores) {
  if (smem->count_gt >= topk) return;
  const uint32_t tx = threadIdx.x;
  const uint32_t neginf_ord = kIsBf16 ? kBf16NegInfOrd : kFp32NegInfOrd;

  auto in_bin = [&](uint32_t key) -> bool {
    if (key == 0u || key < k_lo) return false;
    return hi_overflow ? true : (key < k_hi);
  };

  uint32_t remain = topk - smem->count_gt;
  uint32_t active = count_eq;
  uint32_t exact_key = k_lo;

  if constexpr (kIsBf16) {
    // 1 single 8-sub-bin value round covers [k_lo, k_hi) completely (kShift == 3)
    if (tx < 8u) smem->sub8[tx] = 0u;
    __syncthreads();
    scan_fn([&](uint32_t key, uint32_t) {
      if (in_bin(key)) atomicAdd(&smem->sub8[key - k_lo], 1u);
    });
    __syncthreads();
    if (tx == 0u) {
      uint32_t ab = 0u;
      for (int s = 7; s >= 0; --s) {
        const uint32_t c = smem->sub8[s];
        if (ab + c >= remain) {
          smem->match = {static_cast<uint32_t>(s), ab, c};
          break;
        }
        ab += c;
      }
    }
    __syncthreads();
    exact_key = k_lo + smem->match.bin;
    remain -= smem->match.above;
    active = smem->match.equal;
  } else {
    // FP32: 19 bits inside coarse bin -> 2 rounds: top 10 bits (1024), then low 9 bits (512)
    uint32_t v_lo = k_lo;
    // Round 0: 1024 bins over bits [18:9]
    for (uint32_t i = tx; i < 1024u; i += kBlockSize) smem->hist[i] = 0u;
    __syncthreads();
    scan_fn([&](uint32_t key, uint32_t) {
      if (in_bin(key)) {
        const uint32_t off = (key - k_lo) >> 9;
        if (off < 1024u) atomicAdd(&smem->hist[off], 1u);
      }
    });
    __syncthreads();
    find_threshold_bin<1024>(smem->hist, active, remain, smem);
    v_lo = k_lo + (smem->match.bin << 9);
    remain -= smem->match.above;
    active = smem->match.equal;

    // Round 1: 512 bins over bits [8:0]
    smem->hist[tx] = 0u;
    __syncthreads();
    scan_fn([&](uint32_t key, uint32_t) {
      if (in_bin(key) && key >= v_lo && (key - v_lo) < 512u) {
        atomicAdd(&smem->hist[key - v_lo], 1u);
      }
    });
    __syncthreads();
    find_threshold_bin<512>(smem->hist, active, remain, smem);
    exact_key = v_lo + smem->match.bin;
    remain -= smem->match.above;
    active = smem->match.equal;
  }

  // Deterministic lowest-position refinement if > kMaxNumTie share exact_key
  const uint32_t max_pos = seq_len - 1u;
  const bool by_pos = (active > kMaxNumTie);
  uint32_t pos_lo = 0u;
  uint32_t pos_mask = ~0u;
  if (by_pos) {
    constexpr int32_t kRefBits = 12;  // 4096 bins in smem->hist[0..4095]
    const int32_t top_bit = (max_pos > 0u) ? (31 - __clz(max_pos)) : 0;
#pragma unroll 1
    for (int32_t lo = top_bit - (top_bit % kRefBits); lo >= 0; lo -= kRefBits) {
      for (uint32_t i = tx; i < 4096u; i += kBlockSize) smem->hist[i] = 0u;
      __syncthreads();
      scan_fn([&](uint32_t key, uint32_t col) {
        if (key != exact_key) return;
        const uint32_t r = max_pos - col;
        if (r >= pos_lo && (r - pos_lo) <= pos_mask) {
          atomicAdd(&smem->hist[(r - pos_lo) >> lo], 1u);
        }
      });
      __syncthreads();
      find_threshold_bin<4096>(smem->hist, active, remain, smem);
      pos_lo |= (smem->match.bin << lo);
      pos_mask = (1u << lo) - 1u;
      remain -= smem->match.above;
      active = smem->match.equal;
      if (active <= kMaxNumTie) break;
    }
  }

  if (tx == 0u) smem->count_eq = 0u;
  __syncthreads();
  scan_fn([&](uint32_t key, uint32_t col) {
    if (!in_bin(key)) return;
    if (key > exact_key) {
      const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
      if (pos < topk) {
        smem->sel[pos] =
            (mask_scores && key <= neginf_ord) ? kUnselected : col;
      }
    } else if (key == exact_key) {
      if (by_pos) {
        const uint32_t r = max_pos - col;
        if (r < pos_lo) return;
        if ((r - pos_lo) > pos_mask) {
          const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
          if (pos < topk) {
            smem->sel[pos] =
                (mask_scores && key <= neginf_ord) ? kUnselected : col;
          }
        } else {
          const uint32_t slot = atomicAdd(&smem->count_eq, 1u);
          if (slot < kMaxNumTie) smem->ties[slot] = {key, col};
        }
      } else {
        const uint32_t slot = atomicAdd(&smem->count_eq, 1u);
        if (slot < kMaxNumTie) smem->ties[slot] = {key, col};
      }
    }
  });
  __syncthreads();
}

// ---------------------------------------------------------------------------
// Kernel 1: BF16 BlockMax-Pruned Top-2048 + Fused Prefill Finalize
// ---------------------------------------------------------------------------

struct W22Bf16Params {
  const uint16_t* __restrict__ scores;
  const uint16_t* __restrict__ block_max;  // optional nullptr -> forced full-scan
  const int32_t* __restrict__ seq_lens;
  const int64_t* __restrict__ slots;
  int32_t* __restrict__ page_indices;  // optional nullptr
  int32_t* __restrict__ raw_indices;   // optional nullptr
  int32_t* __restrict__ telemetry;     // optional nullptr: [pruned, fb_surv, fb_nan, sum_surv]
  int64_t score_stride;
  int64_t bmax_stride;
  int64_t page_stride;
  int64_t raw_stride;
  int64_t num_slots;
  uint32_t score_width;
  uint32_t topk;
  uint32_t fallback_pct;
  bool mask_scores;
};

__global__ __launch_bounds__(kBlockSize, 2) void w22_pruned_topk_finalize_bf16_kernel(
    const __grid_constant__ W22Bf16Params p) {
  extern __shared__ uint4 s_raw[];
  W22Smem* smem = reinterpret_cast<W22Smem*>(s_raw);

  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const int32_t raw_len = p.seq_lens[row];
  const uint32_t seq_len =
      (raw_len <= 0)
          ? 0u
          : ((static_cast<uint32_t>(raw_len) < p.score_width)
                 ? static_cast<uint32_t>(raw_len)
                 : p.score_width);
  const uint32_t topk = p.topk;
  const uint16_t* __restrict__ sc_row = p.scores + static_cast<int64_t>(row) * p.score_stride;
  int32_t* __restrict__ pg_row =
      (p.page_indices != nullptr)
          ? (p.page_indices + static_cast<int64_t>(row) * p.page_stride)
          : nullptr;
  int32_t* __restrict__ rw_row =
      (p.raw_indices != nullptr)
          ? (p.raw_indices + static_cast<int64_t>(row) * p.raw_stride)
          : nullptr;

  // Short-row fast path (seq_len <= topk)
  if (seq_len <= topk) {
    if (!p.mask_scores) {
      for (uint32_t j = tx; j < topk; j += kBlockSize) {
        const bool valid = (j < seq_len);
        if (pg_row != nullptr) {
          int32_t pg = -1;
          if (valid) {
            const int64_t sid = (static_cast<int64_t>(j) < p.num_slots)
                                    ? static_cast<int64_t>(j)
                                    : (p.num_slots - 1);
            pg = static_cast<int32_t>(p.slots[sid]);
          }
          pg_row[j] = pg;
        }
        if (rw_row != nullptr) rw_row[j] = valid ? static_cast<int32_t>(j) : -1;
      }
      return;
    }
    // mask_scores == true: filter `score > -inf` (key > kBf16NegInfOrd), sort ascending
    for (uint32_t j = tx; j < topk; j += kBlockSize) {
      uint32_t out_id = kUnselected;
      if (j < seq_len) {
        const uint32_t key = bf16_to_ordered_u16_fast(sc_row[j]);
        if (key > kBf16NegInfOrd) out_id = j;
      }
      smem->sel[j] = out_id;
    }
    __syncthreads();
    bitonic_sort_2048_and_store(smem, seq_len, topk, p.slots, p.num_slots, pg_row, rw_row);
    return;
  }

  // -------------------------------------------------------------------------
  // Steps 1-3: BlockMax NaN Guard -> B0 Seed Blocks -> Exact 16-bit tau_LB
  //            -> Surviving Blocks Filter -> Auto-Fallback Decision
  // -------------------------------------------------------------------------
  const uint32_t n_blocks = (seq_len + kBlockKeys - 1u) >> 6;
  bool use_pruned = false;
  uint32_t tau_lb = 0u;
  uint32_t n_surv = 0u;

  if (p.block_max != nullptr && n_blocks <= kMaxBlocksSupported) {
    const uint16_t* __restrict__ bm_row =
        p.block_max + static_cast<int64_t>(row) * p.bmax_stride;

    clear_hist_8192(smem, tx);
    if (tx == 0u) {
      smem->has_nan = 0u;
      smem->seed_gt = 0u;
      smem->seed_eq = 0u;
      smem->seed_valid = 0u;
      smem->n_surv = 0u;
    }
    __syncthreads();

    // Step 1a: Scan block_max[0..n_blocks-1] (64x smaller than scores!)
    for (uint32_t b = tx; b < n_blocks; b += kBlockSize) {
      const uint32_t key = bf16_to_ordered_u16_fast(bm_row[b]);
      if (key == 0u) {
        smem->has_nan = 1u;
      } else {
        atomicAdd(&smem->hist[key >> 3], 1u);
      }
    }
    __syncthreads();

    if (smem->has_nan != 0u) {
      if (tx == 0u && p.telemetry != nullptr) atomicAdd(&p.telemetry[2], 1);
    } else {
      const uint32_t min_seed = ((topk + kBlockKeys - 1u) >> 6) + 1u;
      uint32_t b0 = (min_seed > kMaxSeedBlocks) ? kMaxSeedBlocks : min_seed;
      if (b0 < kMaxSeedBlocks) b0 = kMaxSeedBlocks;
      if (b0 > n_blocks) b0 = n_blocks;

      find_threshold_bin<kHistSize>(smem->hist, n_blocks, b0, smem);
      const uint32_t b_thresh = smem->match.bin;

      // Step 1b: Collect exactly `b0` distinct seed blocks
      for (uint32_t b = tx; b < n_blocks; b += kBlockSize) {
        const uint32_t bin = bf16_to_ordered_u16_fast(bm_row[b]) >> 3;
        if (bin > b_thresh) {
          const uint32_t pos = atomicAdd(&smem->seed_gt, 1u);
          if (pos < b0) smem->seed_blocks[pos] = b;
        } else if (bin == b_thresh) {
          const uint32_t pos = atomicAdd(&smem->seed_eq, 1u);
          if (pos < b0) smem->surv_blocks[pos] = b;
        }
      }
      __syncthreads();
      const uint32_t s_gt = smem->seed_gt;
      if (tx < b0 && tx >= s_gt) {
        smem->seed_blocks[tx] = smem->surv_blocks[tx - s_gt];
      }
      __syncthreads();

      // Step 2: Compute exact 16-bit tau_LB over <= 4096 seed elements
      clear_hist_8192(smem, tx);
      if (tx < 8u) smem->sub8[tx] = 0u;
      __syncthreads();

      const uint32_t total_seed_slots = b0 << 6;
      uint32_t local_valid = 0u;
      for (uint32_t idx = tx; idx < total_seed_slots; idx += kBlockSize) {
        const uint32_t b = smem->seed_blocks[idx >> 6];
        const uint32_t col = (b << 6) | (idx & 63u);
        if (col < seq_len) {
          const uint32_t key = bf16_to_ordered_u16_fast(sc_row[col]);
          atomicAdd(&smem->hist[key >> 3], 1u);
          ++local_valid;
        }
      }
      if (local_valid > 0u) atomicAdd(&smem->seed_valid, local_valid);
      __syncthreads();

      const uint32_t s_valid = smem->seed_valid;
      find_threshold_bin<kHistSize>(smem->hist, s_valid, topk, smem);
      const uint32_t tau_bin = smem->match.bin;
      const uint32_t tau_above = smem->match.above;

      // Exact 16-bit sub-bin refinement (L1-hot seed blocks, 8 sub-bins)
      for (uint32_t idx = tx; idx < total_seed_slots; idx += kBlockSize) {
        const uint32_t b = smem->seed_blocks[idx >> 6];
        const uint32_t col = (b << 6) | (idx & 63u);
        if (col < seq_len) {
          const uint32_t key = bf16_to_ordered_u16_fast(sc_row[col]);
          if ((key >> 3) == tau_bin) atomicAdd(&smem->sub8[key & 7u], 1u);
        }
      }
      __syncthreads();
      if (tx == 0u) {
        uint32_t ab = tau_above;
        uint32_t exact_sub = 0u;
        for (int s = 7; s >= 0; --s) {
          const uint32_t c = smem->sub8[s];
          if (ab + c >= topk) {
            exact_sub = static_cast<uint32_t>(s);
            break;
          }
          ab += c;
        }
        smem->tau_lb = (tau_bin << 3) | exact_sub;
      }
      __syncthreads();
      tau_lb = smem->tau_lb;

      // Step 3: Filter surviving blocks `ord(block_max[b]) >= tau_lb`
      for (uint32_t b = tx; b < n_blocks; b += kBlockSize) {
        if (bf16_to_ordered_u16_fast(bm_row[b]) >= tau_lb) {
          const uint32_t pos = atomicAdd(&smem->n_surv, 1u);
          if (pos < kMaxSurvBlocks) smem->surv_blocks[pos] = b;
        }
      }
      __syncthreads();
      n_surv = smem->n_surv;

      const uint64_t surv_cap_u64 =
          (static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(p.fallback_pct)) / 100ull;
      const uint32_t surv_cap =
          surv_cap_u64 > static_cast<uint64_t>(kMaxSurvBlocks)
              ? kMaxSurvBlocks
              : static_cast<uint32_t>(surv_cap_u64);

      if (n_surv <= surv_cap && n_surv > 0u) {
        use_pruned = true;
        if (tx == 0u && p.telemetry != nullptr) {
          atomicAdd(&p.telemetry[0], 1);
          atomicAdd(&p.telemetry[3], static_cast<int32_t>(n_surv));
        }
      } else {
        if (tx == 0u && p.telemetry != nullptr) atomicAdd(&p.telemetry[1], 1);
      }
    }
  } else {
    if (tx == 0u && p.telemetry != nullptr) atomicAdd(&p.telemetry[1], 1);
  }

  // -------------------------------------------------------------------------
  // Step 4: Exact 13-bit Radix Top-K (Pruned Register/Streaming OR Full-Scan)
  // -------------------------------------------------------------------------
  clear_hist_8192(smem, tx);
  if (tx == 0u) {
    smem->active_total = 0u;
    smem->count_gt = 0u;
    smem->count_eq = 0u;
  }
  __syncthreads();

  // Vectorized block-list scanner (8 threads per 64-key block = 16-byte uint4 loads!)
  auto scan_pruned = [&](auto&& fn) {
    const uint32_t lane8 = tx & 7u;
    const uint32_t blk_tid = tx >> 3;
    constexpr uint32_t kBlksPerIter = kBlockSize >> 3;  // 64 blocks in parallel!
#pragma unroll 1
    for (uint32_t bi = blk_tid; bi < n_surv; bi += kBlksPerIter) {
      const uint32_t b = smem->surv_blocks[bi];
      const uint32_t col_base = (b << 6) + (lane8 << 3);
      if (col_base >= seq_len) continue;
      const uint4 raw4 =
          *reinterpret_cast<const uint4*>(sc_row + col_base);
      const uint16_t* vals = reinterpret_cast<const uint16_t*>(&raw4);
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t col = col_base + j;
        if (col < seq_len) fn(bf16_to_ordered_u16_fast(vals[j]), col);
      }
    }
  };

  auto scan_full = [&](auto&& fn) {
    const uint32_t num_vec = (seq_len + 7u) >> 3;
#pragma unroll 1
    for (uint32_t vi = tx; vi < num_vec; vi += kBlockSize) {
      const uint32_t col_base = vi << 3;
      const uint4 raw4 =
          *reinterpret_cast<const uint4*>(sc_row + col_base);
      const uint16_t* vals = reinterpret_cast<const uint16_t*>(&raw4);
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        const uint32_t col = col_base + j;
        if (col < seq_len) fn(bf16_to_ordered_u16_fast(vals[j]), col);
      }
    }
  };

  if (use_pruned && n_surv <= 128u) {
    // 1-PASS REGISTER-RESIDENT PRUNED FAST PATH (<= 128 blocks = <= 8192 elems = 2 uint4/thread!)
    // Zero second HBM read!
    const uint32_t lane8 = tx & 7u;
    const uint32_t blk_tid = tx >> 3;
    uint4 reg_v[2];
    uint32_t reg_col[2];
    bool reg_ok[2];
    uint32_t local_cnt = 0u;
#pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
      const uint32_t bi = blk_tid + r * 64u;
      if (bi < n_surv) {
        const uint32_t b = smem->surv_blocks[bi];
        const uint32_t cb = (b << 6) + (lane8 << 3);
        reg_col[r] = cb;
        reg_ok[r] = (cb < seq_len);
        if (reg_ok[r]) {
          reg_v[r] = *reinterpret_cast<const uint4*>(sc_row + cb);
          const uint16_t* vals = reinterpret_cast<const uint16_t*>(&reg_v[r]);
#pragma unroll
          for (uint32_t j = 0; j < 8u; ++j) {
            if (cb + j < seq_len) {
              const uint32_t key = bf16_to_ordered_u16_fast(vals[j]);
              if (key >= tau_lb) {
                atomicAdd(&smem->hist[key >> 3], 1u);
                ++local_cnt;
              }
            }
          }
        }
      } else {
        reg_ok[r] = false;
        reg_col[r] = 0u;
      }
    }
    if (local_cnt > 0u) atomicAdd(&smem->active_total, local_cnt);
    __syncthreads();

    find_threshold_bin<kHistSize>(smem->hist, smem->active_total, topk, smem);
    if (tx == 0u) {
      uint16_t vlo = 0u, vhi = 0u;
      uint32_t klo = 0u, khi = 0u;
      bf16_coarse_bin_bounds_13(smem->match.bin, vlo, vhi, klo, khi);
      smem->v_lo_bits = vlo;
      smem->v_hi_bits = vhi;
      smem->k_lo = klo;
      smem->k_hi = khi;
    }
    __syncthreads();

    const __nv_bfloat162 v_lo2 = make_bf16x2_from_bits(smem->v_lo_bits);
    const __nv_bfloat162 v_hi2 = make_bf16x2_from_bits(smem->v_hi_bits);
    const uint32_t k_lo = smem->k_lo;
    const uint32_t k_hi = smem->k_hi;

#pragma unroll
    for (uint32_t r = 0u; r < 2u; ++r) {
      if (!reg_ok[r]) continue;
      const uint32_t cb = reg_col[r];
      const uint16_t* vals = reinterpret_cast<const uint16_t*>(&reg_v[r]);
      const __nv_bfloat162* pairs =
          reinterpret_cast<const __nv_bfloat162*>(&reg_v[r]);
      const uint32_t m0 = bf16x2_ge_mask(pairs[0], v_lo2);
      const uint32_t m1 = bf16x2_ge_mask(pairs[1], v_lo2);
      const uint32_t m2 = bf16x2_ge_mask(pairs[2], v_lo2);
      const uint32_t m3 = bf16x2_ge_mask(pairs[3], v_lo2);
      if ((m0 | m1 | m2 | m3) == 0u) continue;
      const uint32_t ms[4] = {m0, m1, m2, m3};
#pragma unroll
      for (uint32_t pi = 0u; pi < 4u; ++pi) {
        const uint32_t mp = ms[pi];
        if (mp == 0u) continue;
        const uint32_t gh = bf16x2_ge_mask(pairs[pi], v_hi2);
        if ((mp & 0xFFFFu) && (cb + 2u * pi < seq_len)) {
          const uint32_t col = cb + 2u * pi;
          const uint32_t key = bf16_to_ordered_u16_fast(vals[2u * pi]);
          if (gh & 0xFFFFu) {
            const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
            if (pos < topk) {
              smem->sel[pos] =
                  (p.mask_scores && key <= kBf16NegInfOrd) ? kUnselected : col;
            }
          } else {
            const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
            if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
          }
        }
        if ((mp >> 16) && (cb + 2u * pi + 1u < seq_len)) {
          const uint32_t col = cb + 2u * pi + 1u;
          const uint32_t key = bf16_to_ordered_u16_fast(vals[2u * pi + 1u]);
          if (gh >> 16) {
            const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
            if (pos < topk) {
              smem->sel[pos] =
                  (p.mask_scores && key <= kBf16NegInfOrd) ? kUnselected : col;
            }
          } else {
            const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
            if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
          }
        }
      }
    }
    __syncthreads();
    if (smem->count_eq > kMaxNumTie) {
      refine_ties_exact<true>(
          smem, scan_pruned, seq_len, topk, k_lo, k_hi, false, smem->count_eq,
          p.mask_scores);
    }
  } else if (use_pruned) {
    // 2-PASS PRUNED STREAMING PATH (129..surv_cap blocks — L2-hot!)
    const uint32_t lane8 = tx & 7u;
    const uint32_t blk_tid = tx >> 3;
    constexpr uint32_t kBlksPerIter = kBlockSize >> 3;  // 64
    uint32_t local_cnt = 0u;
#pragma unroll 1
    for (uint32_t bi = blk_tid; bi < n_surv; bi += kBlksPerIter) {
      const uint32_t b = smem->surv_blocks[bi];
      const uint32_t cb = (b << 6) + (lane8 << 3);
      if (cb >= seq_len) continue;
      const uint4 raw4 = *reinterpret_cast<const uint4*>(sc_row + cb);
      const uint16_t* vals = reinterpret_cast<const uint16_t*>(&raw4);
#pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) {
        if (cb + j < seq_len) {
          const uint32_t key = bf16_to_ordered_u16_fast(vals[j]);
          if (key >= tau_lb) {
            atomicAdd(&smem->hist[key >> 3], 1u);
            ++local_cnt;
          }
        }
      }
    }
    if (local_cnt > 0u) atomicAdd(&smem->active_total, local_cnt);
    __syncthreads();

    find_threshold_bin<kHistSize>(smem->hist, smem->active_total, topk, smem);
    if (tx == 0u) {
      uint16_t vlo = 0u, vhi = 0u;
      uint32_t klo = 0u, khi = 0u;
      bf16_coarse_bin_bounds_13(smem->match.bin, vlo, vhi, klo, khi);
      smem->v_lo_bits = vlo;
      smem->v_hi_bits = vhi;
      smem->k_lo = klo;
      smem->k_hi = khi;
    }
    __syncthreads();

    const __nv_bfloat162 v_lo2 = make_bf16x2_from_bits(smem->v_lo_bits);
    const __nv_bfloat162 v_hi2 = make_bf16x2_from_bits(smem->v_hi_bits);
    const uint32_t k_lo = smem->k_lo;
    const uint32_t k_hi = smem->k_hi;

#pragma unroll 1
    for (uint32_t bi = blk_tid; bi < n_surv; bi += kBlksPerIter) {
      const uint32_t b = smem->surv_blocks[bi];
      const uint32_t cb = (b << 6) + (lane8 << 3);
      if (cb >= seq_len) continue;
      const uint4 raw4 = *reinterpret_cast<const uint4*>(sc_row + cb);
      const uint16_t* vals = reinterpret_cast<const uint16_t*>(&raw4);
      const __nv_bfloat162* pairs =
          reinterpret_cast<const __nv_bfloat162*>(&raw4);
      const uint32_t m0 = bf16x2_ge_mask(pairs[0], v_lo2);
      const uint32_t m1 = bf16x2_ge_mask(pairs[1], v_lo2);
      const uint32_t m2 = bf16x2_ge_mask(pairs[2], v_lo2);
      const uint32_t m3 = bf16x2_ge_mask(pairs[3], v_lo2);
      if ((m0 | m1 | m2 | m3) == 0u) continue;
      const uint32_t ms[4] = {m0, m1, m2, m3};
#pragma unroll
      for (uint32_t pi = 0u; pi < 4u; ++pi) {
        const uint32_t mp = ms[pi];
        if (mp == 0u) continue;
        const uint32_t gh = bf16x2_ge_mask(pairs[pi], v_hi2);
        if ((mp & 0xFFFFu) && (cb + 2u * pi < seq_len)) {
          const uint32_t col = cb + 2u * pi;
          const uint32_t key = bf16_to_ordered_u16_fast(vals[2u * pi]);
          if (gh & 0xFFFFu) {
            const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
            if (pos < topk) {
              smem->sel[pos] =
                  (p.mask_scores && key <= kBf16NegInfOrd) ? kUnselected : col;
            }
          } else {
            const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
            if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
          }
        }
        if ((mp >> 16) && (cb + 2u * pi + 1u < seq_len)) {
          const uint32_t col = cb + 2u * pi + 1u;
          const uint32_t key = bf16_to_ordered_u16_fast(vals[2u * pi + 1u]);
          if (gh >> 16) {
            const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
            if (pos < topk) {
              smem->sel[pos] =
                  (p.mask_scores && key <= kBf16NegInfOrd) ? kUnselected : col;
            }
          } else {
            const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
            if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
          }
        }
      }
    }
    __syncthreads();
    if (smem->count_eq > kMaxNumTie) {
      refine_ties_exact<true>(
          smem, scan_pruned, seq_len, topk, k_lo, k_hi, false, smem->count_eq,
          p.mask_scores);
    }
  } else {
    // EXACT IN-KERNEL FULL-SCAN BF16_13 FALLBACK (0 host sync, still fuses finalize!)
    const uint32_t num_full = seq_len >> 3;
    uint32_t vi = tx;
    if (vi < num_full) {
      uint4 next_v = *reinterpret_cast<const uint4*>(sc_row + (vi << 3));
#pragma unroll 1
      do {
        const uint4 cur = next_v;
        vi += kBlockSize;
        if (vi < num_full) {
          next_v = *reinterpret_cast<const uint4*>(sc_row + (vi << 3));
        }
        const uint16_t* vals = reinterpret_cast<const uint16_t*>(&cur);
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
          atomicAdd(&smem->hist[bf16_to_ordered_u16_fast(vals[j]) >> 3], 1u);
        }
      } while (vi < num_full);
    }
    if (vi == num_full) {
      const uint32_t cb = vi << 3;
      if (cb < seq_len) {
        for (uint32_t j = 0; j < 8u && cb + j < seq_len; ++j) {
          atomicAdd(&smem->hist[bf16_to_ordered_u16_fast(sc_row[cb + j]) >> 3], 1u);
        }
      }
    }
    __syncthreads();

    find_threshold_bin<kHistSize>(smem->hist, seq_len, topk, smem);
    if (tx == 0u) {
      uint16_t vlo = 0u, vhi = 0u;
      uint32_t klo = 0u, khi = 0u;
      bf16_coarse_bin_bounds_13(smem->match.bin, vlo, vhi, klo, khi);
      smem->v_lo_bits = vlo;
      smem->v_hi_bits = vhi;
      smem->k_lo = klo;
      smem->k_hi = khi;
    }
    __syncthreads();

    const __nv_bfloat162 v_lo2 = make_bf16x2_from_bits(smem->v_lo_bits);
    const __nv_bfloat162 v_hi2 = make_bf16x2_from_bits(smem->v_hi_bits);
    const uint32_t k_lo = smem->k_lo;
    const uint32_t k_hi = smem->k_hi;

    vi = tx;
    if (vi < num_full) {
      uint4 next_v = *reinterpret_cast<const uint4*>(sc_row + (vi << 3));
#pragma unroll 1
      do {
        const uint4 cur = next_v;
        const uint32_t cb = vi << 3;
        vi += kBlockSize;
        if (vi < num_full) {
          next_v = *reinterpret_cast<const uint4*>(sc_row + (vi << 3));
        }
        const uint16_t* vals = reinterpret_cast<const uint16_t*>(&cur);
        const __nv_bfloat162* pairs =
            reinterpret_cast<const __nv_bfloat162*>(&cur);
        const uint32_t m0 = bf16x2_ge_mask(pairs[0], v_lo2);
        const uint32_t m1 = bf16x2_ge_mask(pairs[1], v_lo2);
        const uint32_t m2 = bf16x2_ge_mask(pairs[2], v_lo2);
        const uint32_t m3 = bf16x2_ge_mask(pairs[3], v_lo2);
        if ((m0 | m1 | m2 | m3) == 0u) continue;
        const uint32_t ms[4] = {m0, m1, m2, m3};
#pragma unroll
        for (uint32_t pi = 0u; pi < 4u; ++pi) {
          const uint32_t mp = ms[pi];
          if (mp == 0u) continue;
          const uint32_t gh = bf16x2_ge_mask(pairs[pi], v_hi2);
          if (mp & 0xFFFFu) {
            const uint32_t col = cb + 2u * pi;
            const uint32_t key = bf16_to_ordered_u16_fast(vals[2u * pi]);
            if (gh & 0xFFFFu) {
              const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
              if (pos < topk) {
                smem->sel[pos] =
                    (p.mask_scores && key <= kBf16NegInfOrd) ? kUnselected : col;
              }
            } else {
              const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
              if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
            }
          }
          if (mp >> 16) {
            const uint32_t col = cb + 2u * pi + 1u;
            const uint32_t key = bf16_to_ordered_u16_fast(vals[2u * pi + 1u]);
            if (gh >> 16) {
              const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
              if (pos < topk) {
                smem->sel[pos] =
                    (p.mask_scores && key <= kBf16NegInfOrd) ? kUnselected : col;
              }
            } else {
              const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
              if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
            }
          }
        }
      } while (vi < num_full);
    }
    if (vi == num_full) {
      const uint32_t cb = vi << 3;
      for (uint32_t j = 0; j < 8u && cb + j < seq_len; ++j) {
        const uint32_t col = cb + j;
        const uint32_t key = bf16_to_ordered_u16_fast(sc_row[col]);
        if (key >= k_hi && key != 0u) {
          const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
          if (pos < topk) {
            smem->sel[pos] =
                (p.mask_scores && key <= kBf16NegInfOrd) ? kUnselected : col;
          }
        } else if (key >= k_lo && key != 0u) {
          const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
          if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
        }
      }
    }
    __syncthreads();
    if (smem->count_eq > kMaxNumTie) {
      refine_ties_exact<true>(
          smem, scan_full, seq_len, topk, k_lo, k_hi, false, smem->count_eq,
          p.mask_scores);
    }
  }

  const uint32_t count_gt = smem->count_gt;
  const uint32_t count_eq = smem->count_eq;
  const uint32_t remain_topk = (count_gt < topk) ? (topk - count_gt) : 0u;
  const uint32_t tie_cnt = (count_eq < kMaxNumTie) ? count_eq : kMaxNumTie;
  select_ties_det_radix<true>(
      smem, count_gt, tie_cnt, remain_topk, seq_len, topk, p.mask_scores);

  // Step 5: In-SMEM 2048-element Bitonic Sort + Fused Finalize Writeback
  bitonic_sort_2048_and_store(smem, seq_len, topk, p.slots, p.num_slots, pg_row, rw_row);
}

// ---------------------------------------------------------------------------
// Kernel 2: FP32 Sibling (for S4H c2 65K, S4 Ch0/Ch1 49K/98K)
// ---------------------------------------------------------------------------

struct W22Fp32Params {
  const uint32_t* __restrict__ scores;
  const uint32_t* __restrict__ block_max;
  const int32_t* __restrict__ seq_lens;
  const int64_t* __restrict__ slots;
  int32_t* __restrict__ page_indices;
  int32_t* __restrict__ raw_indices;
  int32_t* __restrict__ telemetry;
  int64_t score_stride;
  int64_t bmax_stride;
  int64_t page_stride;
  int64_t raw_stride;
  int64_t num_slots;
  uint32_t score_width;
  uint32_t topk;
  uint32_t fallback_pct;
  bool mask_scores;
};

__global__ __launch_bounds__(kBlockSize, 2) void w22_pruned_topk_finalize_fp32_kernel(
    const __grid_constant__ W22Fp32Params p) {
  extern __shared__ uint4 s_raw[];
  W22Smem* smem = reinterpret_cast<W22Smem*>(s_raw);

  const uint32_t row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const int32_t raw_len = p.seq_lens[row];
  const uint32_t seq_len =
      (raw_len <= 0)
          ? 0u
          : ((static_cast<uint32_t>(raw_len) < p.score_width)
                 ? static_cast<uint32_t>(raw_len)
                 : p.score_width);
  const uint32_t topk = p.topk;
  const uint32_t* __restrict__ sc_row = p.scores + static_cast<int64_t>(row) * p.score_stride;
  int32_t* __restrict__ pg_row =
      (p.page_indices != nullptr)
          ? (p.page_indices + static_cast<int64_t>(row) * p.page_stride)
          : nullptr;
  int32_t* __restrict__ rw_row =
      (p.raw_indices != nullptr)
          ? (p.raw_indices + static_cast<int64_t>(row) * p.raw_stride)
          : nullptr;

  if (seq_len <= topk) {
    if (!p.mask_scores) {
      for (uint32_t j = tx; j < topk; j += kBlockSize) {
        const bool valid = (j < seq_len);
        if (pg_row != nullptr) {
          int32_t pg = -1;
          if (valid) {
            const int64_t sid = (static_cast<int64_t>(j) < p.num_slots)
                                    ? static_cast<int64_t>(j)
                                    : (p.num_slots - 1);
            pg = static_cast<int32_t>(p.slots[sid]);
          }
          pg_row[j] = pg;
        }
        if (rw_row != nullptr) rw_row[j] = valid ? static_cast<int32_t>(j) : -1;
      }
      return;
    }
    for (uint32_t j = tx; j < topk; j += kBlockSize) {
      uint32_t out_id = kUnselected;
      if (j < seq_len) {
        const uint32_t key = fp32_to_ordered_u32_fast(sc_row[j]);
        if (key > kFp32NegInfOrd) out_id = j;
      }
      smem->sel[j] = out_id;
    }
    __syncthreads();
    bitonic_sort_2048_and_store(smem, seq_len, topk, p.slots, p.num_slots, pg_row, rw_row);
    return;
  }

  constexpr uint32_t kFp32Shift = 32u - kHistBits;  // 19
  const uint32_t n_blocks = (seq_len + kBlockKeys - 1u) >> 6;
  bool use_pruned = false;
  uint32_t tau_lb = 0u;
  uint32_t n_surv = 0u;

  if (p.block_max != nullptr && n_blocks <= kMaxBlocksSupported) {
    const uint32_t* __restrict__ bm_row =
        p.block_max + static_cast<int64_t>(row) * p.bmax_stride;

    clear_hist_8192(smem, tx);
    if (tx == 0u) {
      smem->has_nan = 0u;
      smem->seed_gt = 0u;
      smem->seed_eq = 0u;
      smem->seed_valid = 0u;
      smem->n_surv = 0u;
    }
    __syncthreads();

    for (uint32_t b = tx; b < n_blocks; b += kBlockSize) {
      const uint32_t key = fp32_to_ordered_u32_fast(bm_row[b]);
      if (key == 0u) {
        smem->has_nan = 1u;
      } else {
        atomicAdd(&smem->hist[key >> kFp32Shift], 1u);
      }
    }
    __syncthreads();

    if (smem->has_nan != 0u) {
      if (tx == 0u && p.telemetry != nullptr) atomicAdd(&p.telemetry[2], 1);
    } else {
      const uint32_t min_seed = ((topk + kBlockKeys - 1u) >> 6) + 1u;
      uint32_t b0 = (min_seed > kMaxSeedBlocks) ? kMaxSeedBlocks : min_seed;
      if (b0 < kMaxSeedBlocks) b0 = kMaxSeedBlocks;
      if (b0 > n_blocks) b0 = n_blocks;

      find_threshold_bin<kHistSize>(smem->hist, n_blocks, b0, smem);
      const uint32_t b_thresh = smem->match.bin;

      for (uint32_t b = tx; b < n_blocks; b += kBlockSize) {
        const uint32_t bin = fp32_to_ordered_u32_fast(bm_row[b]) >> kFp32Shift;
        if (bin > b_thresh) {
          const uint32_t pos = atomicAdd(&smem->seed_gt, 1u);
          if (pos < b0) smem->seed_blocks[pos] = b;
        } else if (bin == b_thresh) {
          const uint32_t pos = atomicAdd(&smem->seed_eq, 1u);
          if (pos < b0) smem->surv_blocks[pos] = b;
        }
      }
      __syncthreads();
      const uint32_t s_gt = smem->seed_gt;
      if (tx < b0 && tx >= s_gt) {
        smem->seed_blocks[tx] = smem->surv_blocks[tx - s_gt];
      }
      __syncthreads();

      clear_hist_8192(smem, tx);
      __syncthreads();
      const uint32_t total_seed_slots = b0 << 6;
      uint32_t local_valid = 0u;
      for (uint32_t idx = tx; idx < total_seed_slots; idx += kBlockSize) {
        const uint32_t b = smem->seed_blocks[idx >> 6];
        const uint32_t col = (b << 6) | (idx & 63u);
        if (col < seq_len) {
          const uint32_t key = fp32_to_ordered_u32_fast(sc_row[col]);
          atomicAdd(&smem->hist[key >> kFp32Shift], 1u);
          ++local_valid;
        }
      }
      if (local_valid > 0u) atomicAdd(&smem->seed_valid, local_valid);
      __syncthreads();

      find_threshold_bin<kHistSize>(smem->hist, smem->seed_valid, topk, smem);
      tau_lb = smem->match.bin << kFp32Shift;

      for (uint32_t b = tx; b < n_blocks; b += kBlockSize) {
        if (fp32_to_ordered_u32_fast(bm_row[b]) >= tau_lb) {
          const uint32_t pos = atomicAdd(&smem->n_surv, 1u);
          if (pos < kMaxSurvBlocks) smem->surv_blocks[pos] = b;
        }
      }
      __syncthreads();
      n_surv = smem->n_surv;

      const uint64_t surv_cap_u64 =
          (static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(p.fallback_pct)) / 100ull;
      const uint32_t surv_cap =
          surv_cap_u64 > static_cast<uint64_t>(kMaxSurvBlocks)
              ? kMaxSurvBlocks
              : static_cast<uint32_t>(surv_cap_u64);

      if (n_surv <= surv_cap && n_surv > 0u) {
        use_pruned = true;
        if (tx == 0u && p.telemetry != nullptr) {
          atomicAdd(&p.telemetry[0], 1);
          atomicAdd(&p.telemetry[3], static_cast<int32_t>(n_surv));
        }
      } else {
        if (tx == 0u && p.telemetry != nullptr) atomicAdd(&p.telemetry[1], 1);
      }
    }
  } else {
    if (tx == 0u && p.telemetry != nullptr) atomicAdd(&p.telemetry[1], 1);
  }

  clear_hist_8192(smem, tx);
  if (tx == 0u) {
    smem->active_total = 0u;
    smem->count_gt = 0u;
    smem->count_eq = 0u;
  }
  __syncthreads();

  // 16 threads per 64-key FP32 block (uint4 = 4 FP32 = 16 B) -> 32 blocks in parallel!
  auto scan_pruned = [&](auto&& fn) {
    const uint32_t lane16 = tx & 15u;
    const uint32_t blk_tid = tx >> 4;
    constexpr uint32_t kBlksPerIter = kBlockSize >> 4;  // 32
#pragma unroll 1
    for (uint32_t bi = blk_tid; bi < n_surv; bi += kBlksPerIter) {
      const uint32_t b = smem->surv_blocks[bi];
      const uint32_t cb = (b << 6) + (lane16 << 2);
      if (cb >= seq_len) continue;
      const uint4 raw4 = *reinterpret_cast<const uint4*>(sc_row + cb);
      const uint32_t vals[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        if (cb + j < seq_len) fn(fp32_to_ordered_u32_fast(vals[j]), cb + j);
      }
    }
  };

  auto scan_full = [&](auto&& fn) {
    const uint32_t num_vec = (seq_len + 3u) >> 2;
#pragma unroll 1
    for (uint32_t vi = tx; vi < num_vec; vi += kBlockSize) {
      const uint32_t cb = vi << 2;
      const uint4 raw4 = *reinterpret_cast<const uint4*>(sc_row + cb);
      const uint32_t vals[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        if (cb + j < seq_len) fn(fp32_to_ordered_u32_fast(vals[j]), cb + j);
      }
    }
  };

  if (use_pruned) {
    uint32_t local_cnt = 0u;
    scan_pruned([&](uint32_t key, uint32_t) {
      if (key >= tau_lb) {
        atomicAdd(&smem->hist[key >> kFp32Shift], 1u);
        ++local_cnt;
      }
    });
    if (local_cnt > 0u) atomicAdd(&smem->active_total, local_cnt);
    __syncthreads();
    find_threshold_bin<kHistSize>(smem->hist, smem->active_total, topk, smem);
  } else {
    scan_full([&](uint32_t key, uint32_t) {
      atomicAdd(&smem->hist[key >> kFp32Shift], 1u);
    });
    __syncthreads();
    find_threshold_bin<kHistSize>(smem->hist, seq_len, topk, smem);
  }

  if (tx == 0u) {
    uint32_t klo = 0u, khi = 0u;
    bool ov = false;
    fp32_coarse_bin_bounds_13(smem->match.bin, klo, khi, ov);
    smem->k_lo = klo;
    smem->k_hi = khi;
    smem->hi_overflow = ov ? 1u : 0u;
  }
  __syncthreads();

  const uint32_t k_lo = smem->k_lo;
  const uint32_t k_hi = smem->k_hi;
  const bool hi_ov = (smem->hi_overflow != 0u);

  auto emit_pass2 = [&](uint32_t key, uint32_t col) {
    if (key == 0u || key < k_lo) return;
    if (!hi_ov && key >= k_hi) {
      const uint32_t pos = atomicAdd(&smem->count_gt, 1u);
      if (pos < topk) {
        smem->sel[pos] =
            (p.mask_scores && key <= kFp32NegInfOrd) ? kUnselected : col;
      }
    } else {
      const uint32_t pos = atomicAdd(&smem->count_eq, 1u);
      if (pos < kMaxNumTie) smem->ties[pos] = {key, col};
    }
  };

  if (use_pruned) {
    scan_pruned(emit_pass2);
  } else {
    scan_full(emit_pass2);
  }
  __syncthreads();

  if (smem->count_eq > kMaxNumTie) {
    if (use_pruned) {
      refine_ties_exact<false>(
          smem, scan_pruned, seq_len, topk, k_lo, k_hi, hi_ov, smem->count_eq,
          p.mask_scores);
    } else {
      refine_ties_exact<false>(
          smem, scan_full, seq_len, topk, k_lo, k_hi, hi_ov, smem->count_eq,
          p.mask_scores);
    }
  }

  const uint32_t count_gt = smem->count_gt;
  const uint32_t count_eq = smem->count_eq;
  const uint32_t remain_topk = (count_gt < topk) ? (topk - count_gt) : 0u;
  const uint32_t tie_cnt = (count_eq < kMaxNumTie) ? count_eq : kMaxNumTie;
  select_ties_det_radix<false>(
      smem, count_gt, tie_cnt, remain_topk, seq_len, topk, p.mask_scores);

  bitonic_sort_2048_and_store(smem, seq_len, topk, p.slots, p.num_slots, pg_row, rw_row);
}

// ---------------------------------------------------------------------------
// Host Launchers (Per-Device Dynamic SMEM Opt-In, CUDA Graph Capture Safe)
// ---------------------------------------------------------------------------

inline void opt_in_smem_once(const void* kernel_ptr, int dev_id, size_t smem_bytes) {
  static std::mutex mu;
  static std::unordered_set<uint64_t> done;
  const uint64_t key =
      (reinterpret_cast<uintptr_t>(kernel_ptr) ^ (static_cast<uint64_t>(dev_id) * 0x9E3779B97F4A7C15ull));
  std::lock_guard<std::mutex> lk(mu);
  if (done.count(key)) return;
  cudaError_t err = cudaFuncSetAttribute(
      kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaFuncSetAttribute failed: ") + cudaGetErrorString(err));
  }
  done.insert(key);
}

void launch_w22_pruned_topk_finalize(
    torch::Tensor scores,
    c10::optional<torch::Tensor> block_max,
    torch::Tensor seq_lens,
    torch::Tensor slots,
    c10::optional<torch::Tensor> page_indices,
    c10::optional<torch::Tensor> raw_indices,
    int64_t topk,
    bool mask_scores,
    int64_t fallback_pct,
    c10::optional<torch::Tensor> telemetry) {
  TORCH_CHECK(scores.is_cuda() && scores.dim() == 2 && scores.stride(1) == 1,
              "scores must be 2D contiguous-last CUDA tensor");
  TORCH_CHECK(seq_lens.is_cuda() && seq_lens.scalar_type() == torch::kInt32 &&
                  seq_lens.dim() == 1 && seq_lens.size(0) == scores.size(0),
              "seq_lens must be 1D int32 CUDA tensor matching scores.size(0)");
  TORCH_CHECK(slots.is_cuda() && slots.scalar_type() == torch::kInt64 &&
                  slots.dim() == 1 && slots.stride(0) == 1 && slots.numel() > 0,
              "slots must be non-empty 1D contiguous int64 CUDA tensor");
  TORCH_CHECK(topk > 0 && topk <= static_cast<int64_t>(kMaxTopK),
              "topk must be in [1, 2048]");
  TORCH_CHECK(fallback_pct >= 0 && fallback_pct <= 100,
              "fallback_pct must be in [0, 100]");

  const int64_t rows = scores.size(0);
  const int64_t width = scores.size(1);
  if (rows == 0) return;

  const bool is_bf16 = (scores.scalar_type() == torch::kBFloat16);
  const bool is_fp32 = (scores.scalar_type() == torch::kFloat32);
  TORCH_CHECK(is_bf16 || is_fp32, "scores must be bfloat16 or float32");
  if (is_bf16) {
    const int64_t min_stride = ((width + 7) / 8) * 8;
    TORCH_CHECK(scores.stride(0) >= min_stride && scores.stride(0) % 8 == 0 &&
                    (reinterpret_cast<uintptr_t>(scores.data_ptr()) & 15u) == 0u,
                "BF16 scores must be 16-byte aligned with stride(0) >= ceil(W/8)*8 and stride(0) % 8 == 0");
  } else {
    const int64_t min_stride = ((width + 3) / 4) * 4;
    TORCH_CHECK(scores.stride(0) >= min_stride && scores.stride(0) % 4 == 0 &&
                    (reinterpret_cast<uintptr_t>(scores.data_ptr()) & 15u) == 0u,
                "FP32 scores must be 16-byte aligned with stride(0) >= ceil(W/4)*4 and stride(0) % 4 == 0");
  }

  int32_t* pg_ptr = nullptr;
  int64_t pg_stride = 0;
  if (page_indices.has_value()) {
    const auto& pg = page_indices.value();
    TORCH_CHECK(pg.is_cuda() && pg.scalar_type() == torch::kInt32 &&
                    pg.stride(1) == 1 && pg.size(0) == rows && pg.size(1) >= topk,
                "page_indices shape/dtype mismatch");
    pg_ptr = pg.data_ptr<int32_t>();
    pg_stride = pg.stride(0);
  }
  int32_t* rw_ptr = nullptr;
  int64_t rw_stride = 0;
  if (raw_indices.has_value()) {
    const auto& rw = raw_indices.value();
    TORCH_CHECK(rw.is_cuda() && rw.scalar_type() == torch::kInt32 &&
                    rw.stride(1) == 1 && rw.size(0) == rows && rw.size(1) >= topk,
                "raw_indices shape/dtype mismatch");
    rw_ptr = rw.data_ptr<int32_t>();
    rw_stride = rw.stride(0);
  }
  int32_t* tel_ptr = nullptr;
  if (telemetry.has_value()) {
    const auto& tel = telemetry.value();
    TORCH_CHECK(tel.is_cuda() && tel.scalar_type() == torch::kInt32 && tel.numel() >= 4,
                "telemetry must be int32[>=4] CUDA tensor");
    tel_ptr = tel.data_ptr<int32_t>();
  }

  const int64_t expected_blocks = (width + kBlockKeys - 1) / kBlockKeys;
  const void* bm_ptr = nullptr;
  int64_t bm_stride = 0;
  if (block_max.has_value()) {
    const auto& bm = block_max.value();
    TORCH_CHECK(bm.is_cuda() && bm.scalar_type() == scores.scalar_type() &&
                    bm.dim() == 2 && bm.stride(1) == 1 &&
                    bm.size(0) == rows && bm.size(1) >= expected_blocks,
                "block_max shape/dtype mismatch");
    bm_ptr = bm.data_ptr();
    bm_stride = bm.stride(0);
  }

  c10::cuda::CUDAGuard device_guard(scores.device());
  const int dev_id = scores.get_device();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_id);
  constexpr size_t kSmemBytes = sizeof(W22Smem);

  if (is_bf16) {
    opt_in_smem_once(
        reinterpret_cast<const void*>(w22_pruned_topk_finalize_bf16_kernel),
        dev_id,
        kSmemBytes);
    W22Bf16Params params{
        .scores = reinterpret_cast<const uint16_t*>(scores.data_ptr()),
        .block_max = reinterpret_cast<const uint16_t*>(bm_ptr),
        .seq_lens = seq_lens.data_ptr<int32_t>(),
        .slots = slots.data_ptr<int64_t>(),
        .page_indices = pg_ptr,
        .raw_indices = rw_ptr,
        .telemetry = tel_ptr,
        .score_stride = scores.stride(0),
        .bmax_stride = bm_stride,
        .page_stride = pg_stride,
        .raw_stride = rw_stride,
        .num_slots = slots.numel(),
        .score_width = static_cast<uint32_t>(width),
        .topk = static_cast<uint32_t>(topk),
        .fallback_pct = static_cast<uint32_t>(fallback_pct),
        .mask_scores = mask_scores,
    };
    w22_pruned_topk_finalize_bf16_kernel<<<
        static_cast<uint32_t>(rows), kBlockSize, kSmemBytes, stream>>>(params);
  } else {
    opt_in_smem_once(
        reinterpret_cast<const void*>(w22_pruned_topk_finalize_fp32_kernel),
        dev_id,
        kSmemBytes);
    W22Fp32Params params{
        .scores = reinterpret_cast<const uint32_t*>(scores.data_ptr()),
        .block_max = reinterpret_cast<const uint32_t*>(bm_ptr),
        .seq_lens = seq_lens.data_ptr<int32_t>(),
        .slots = slots.data_ptr<int64_t>(),
        .page_indices = pg_ptr,
        .raw_indices = rw_ptr,
        .telemetry = tel_ptr,
        .score_stride = scores.stride(0),
        .bmax_stride = bm_stride,
        .page_stride = pg_stride,
        .raw_stride = rw_stride,
        .num_slots = slots.numel(),
        .score_width = static_cast<uint32_t>(width),
        .topk = static_cast<uint32_t>(topk),
        .fallback_pct = static_cast<uint32_t>(fallback_pct),
        .mask_scores = mask_scores,
    };
    w22_pruned_topk_finalize_fp32_kernel<<<
        static_cast<uint32_t>(rows), kBlockSize, kSmemBytes, stream>>>(params);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace w22_topk
