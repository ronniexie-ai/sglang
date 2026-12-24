/**
 * \file topk_v2_bf16.cuh
 * \brief Wave 7.2 native BF16 ragged Top-K v2 kernel for H200 SM90 (13/14-bit radix).
 *
 * Standalone sibling module to `topk_v2.cuh` — stock FP32 `topk_v2.cuh` and
 * `topk_impl.cuh` remain 100% unmodified so all precompiled `dsv41_sm90.json`
 * entries stay intact.
 *
 * Fixes both root causes of the prior C3-v2 BF16 regression (-32% vs FP32):
 *  1. Widens the coarse BF16 histogram from 12-bit (3 mantissa bits, 16 BF16
 *     values/bin -> 8x atomic collisions & kMaxNumTie=2048 overflow) to 13-bit
 *     (8192 bins, 4 mantissa bits, 8 vals/bin, 32 KiB SMEM) or 14-bit (16384
 *     bins, 5 mantissa bits, 4 vals/bin, 64 KiB dynamic SMEM, kOccupancy=2 on
 *     H200's 228 KiB/SM).
 *  2. Uses a 5-op branchless canonical BF16->u16 key map in Pass 1 and native
 *     Hopper `__hge2_mask` (`HSET2.BF16.GE`) in Pass 2 so >99.6% of elements
 *     skip all key conversions and SMEM atomics completely.
 *
 * Exactness & IEEE-754 Contract (P1-04 / P2-01):
 *  - Every score produced by `_keys_major_scores_kernel` is already rounded to
 *    BF16 (`acc.to(gl.bfloat16).to(gl.float32)`), so BF16 storage is 100%
 *    bitwise bijective on finite scores.
 *  - `-0.0` is canonicalized to `+0.0` (strict IEEE-754 numeric equality
 *    `-0.0 == +0.0`; under `det_ties=1`, `-0.0` and `+0.0` break ties strictly
 *    by lowest column index, fixing stock `topk_impl.cuh`'s bit-order split).
 *  - `+inf` upper bound uses `qNaN` when `k_hi > 0xFF80` so `+inf` ties are
 *    resolved cleanly without upper-bin overflow.
 *  - All NaNs map to key 0 (bin 0, strictly below `-inf = 0x007F`) and never
 *    pass ordered comparisons (`x >= -inf`). When a row (`seq_len > topk`) has
 *    fewer than `topk` valid non-NaN elements, every valid non-NaN element is
 *    emitted at most once and all remaining slots receive literal sentinel `-1`
 *    (bypassing `out_offset`/`bias`) — zero duplicate valid keys.
 *  - With `-DSGL_TOPK_DET_TIES=1`, exact-score ties break deterministically by
 *    lowest column index (`a.idx < b.idx`), including in overflow `refine_ties`.
 */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/topk_impl.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <array>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_set>

namespace sglang {

namespace device::topk_bf16 {

namespace topk_base = device::topk;
using topk_base::broadcast;
using topk_base::kDetTies;
using topk_base::TopKConfig;
using topk_base::warp_sum_bool;

/// Negative NaN sentinel for head/tail padding (orders below -inf; every
/// ordered BF16 comparison against it returns false).
inline constexpr uint16_t kBf16PadBits = 0xFFFFu;
inline constexpr uint16_t kBf16QNaNBits = 0x7FC0u;

/// Branchless order-preserving mapping from IEEE-754 BF16 uint16 bits to a
/// 16-bit unsigned sortable key:
///   - All NaNs ((raw & 0x7FFF) > 0x7F80) -> 0u (bin 0, strictly below -inf = 0x007F)
///   - -0.0 (0x8000) canonicalized to +0.0 -> 0x8000u
///   - Negative non-zero -> (~raw) & 0xFFFFu (0x007F..-0x7FFE)
///   - Non-negative (+0.0 .. +inf) -> raw ^ 0x8000u (0x8000..0xFF80)
SGL_DEVICE uint32_t bf16_to_ordered_u16_fast(uint16_t raw) {
  const uint32_t r = static_cast<uint32_t>(raw);
  const uint32_t abs_r = r & 0x7FFFu;
  const uint32_t canon = (abs_r == 0u) ? 0u : r;
  const uint32_t b = canon << 16;
  const uint32_t s = static_cast<uint32_t>(static_cast<int32_t>(b) >> 31);
  const uint32_t ord = (b ^ (s | 0x80000000u)) >> 16;
  return (abs_r > 0x7F80u) ? 0u : ord;
}

SGL_DEVICE uint16_t ordered_u16_to_bf16_bits(uint32_t key) {
  return static_cast<uint16_t>((key >= 0x8000u) ? (key ^ 0x8000u) : ((~key) & 0xFFFFu));
}

/// Exact BF16 thresholds {v_lo_bits, v_hi_bits} for coarse bin `threshold_bin`:
///   - bin(x) >  threshold_bin  <==>  x >= bf16(v_hi_bits)
///   - bin(x) == threshold_bin  <==>  x >= bf16(v_lo_bits) && !(x >= bf16(v_hi_bits))
///   - bin(x) <  threshold_bin  <==>  !(x >= bf16(v_lo_bits))
///   - NaN fails both ordered comparisons.
template <uint32_t kHistBits>
SGL_DEVICE void bf16_coarse_bin_bounds(
    uint32_t threshold_bin,
    uint16_t& v_lo_bits,
    uint16_t& v_hi_bits,
    uint32_t& k_lo,
    uint32_t& k_hi) {
  constexpr uint32_t kShift = 16u - kHistBits;
  k_lo = threshold_bin << kShift;
  k_hi = (threshold_bin + 1u) << kShift;
  if (k_hi <= 0x007Fu) {
    // Valid non-NaN elements < topk (only possible when threshold_bin == 0,
    // because keys 0x0001..0x007E do not exist in BF16 and -inf is 0x007F).
    // Route every non-NaN element (>= -inf) directly into count_gt so each
    // valid index is emitted once, count_eq remains 0, and handle_tie_bf16
    // fills the remaining slots with literal sentinel -1.
    k_lo = 0x007Fu;
    k_hi = 0x007Fu;
    v_lo_bits = ordered_u16_to_bf16_bits(0x007Fu);
    v_hi_bits = v_lo_bits;
    return;
  }
  // Clamp lower bound to -inf (0x007F) so the -inf bin never yields a NaN threshold.
  const uint32_t lo_key = (k_lo < 0x007Fu) ? 0x007Fu : k_lo;
  k_lo = lo_key;
  v_lo_bits = ordered_u16_to_bf16_bits(lo_key);
  // If k_hi exceeds +inf (0xFF80), no non-NaN element lies above this bin;
  // quiet NaN guarantees (x >= v_hi) is always false.
  v_hi_bits = (k_hi <= 0xFF80u) ? ordered_u16_to_bf16_bits(k_hi) : kBf16QNaNBits;
}

SGL_DEVICE bf16x2_t make_bf16x2_from_bits(uint16_t bits) {
  const uint32_t packed = static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
  return *reinterpret_cast<const bf16x2_t*>(&packed);
}

SGL_DEVICE uint32_t bf16x2_ge_mask(bf16x2_t a, bf16x2_t b) {
#if !defined(USE_ROCM)
  return __hge2_mask(a, b);
#else
  const uint32_t lo = (__bfloat162float(a.x) >= __bfloat162float(b.x)) ? 0x0000FFFFu : 0u;
  const uint32_t hi = (__bfloat162float(a.y) >= __bfloat162float(b.y)) ? 0xFFFF0000u : 0u;
  return lo | hi;
#endif
}

struct alignas(8) TieValueBF16 {
  uint32_t key;  // canonical 16-bit ordered BF16 key (0u only for invalid/NaN)
  uint32_t idx;
  inline static constexpr TieValueBF16 invalid() {
    return TieValueBF16{0u, 0xFFFFFFFFu};
  }
};
static_assert(sizeof(TieValueBF16) == 8);

struct TopKProblemBF16 {
  const uint16_t* __restrict__ in;
  int32_t* __restrict__ out;
  uint32_t topk;
  uint32_t seq_len;
  int32_t bias = 0;
  uint32_t input_start = 0;

  SGL_DEVICE void emit(uint32_t pos, uint32_t raw_idx) const {
    out[pos] = static_cast<int32_t>(raw_idx) + bias;
  }

  /// Write literal -1 sentinel, bypassing `out_offset` / `bias`, so missing
  /// slots (e.g. NaN shortage) never alias valid positions after offseting.
  SGL_DEVICE void emit_sentinel(uint32_t pos) const {
    out[pos] = -1;
  }
};

struct TopKConfigBF16 : TopKConfig {
  static_assert(
      kRefineSize * sizeof(uint32_t) <= kMaxNumTie * sizeof(TieValueBF16),
      "refinement histogram must fit tie staging buffer");

  /// Exact 1-byte value radix (all ties in one >=8-bit coarse bin share the top
  /// byte of `key`) followed by `kDetTies` position rounds over `max_pos - idx`.
  template <uint32_t kItems>
  SGL_DEVICE static void radix_tie_select_bf16(
      const TieValueBF16* tie_buffer,
      const TopKProblemBF16& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);

    bool active[kItems];
    uint32_t key[kItems];
    uint32_t idx[kItems];
    uint32_t write_pos[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      const auto t = tx + i * kBlockSize;
      active[i] = t < num_ties;
      const auto tie = active[i] ? tie_buffer[t] : TieValueBF16::invalid();
      key[i] = tie.key;
      idx[i] = tie.idx;
      write_pos[i] = topk;
    }

    uint32_t topk_remain = topk;
    if (tx < kRadixSize) smem->histogram[0][tx] = 0;
    if (tx == kRadixSize) smem->counter = smem->counter_final = 0;
    __syncthreads();

    uint32_t total_active = num_ties;
    const uint32_t max_pos = problem.seq_len - 1;
    // Round 0 resolves the exact 16-bit BF16 value (low 8 bits suffice since
    // kHistBits >= 12 -> every element in the bin shares key[15:8]).
    const int pos_rounds = (max_pos >> 24) ? 4 : (max_pos >> 16) ? 3 : (max_pos >> 8) ? 2 : 1;
    const int num_rounds = kDetTies ? (1 + pos_rounds) : 1;
    const auto digit = [&](const int round, const uint32_t i) -> uint32_t {
      if (round == 0) return key[i] & 0xFFu;
      return ((max_pos - idx[i]) >> ((num_rounds - 1 - round) * 8)) & 0xFFu;
    };

#pragma unroll 1
    for (int round = 0; round < num_rounds; ++round) {
      const auto hist_idx = round % 2;
      const auto histogram = smem->histogram[hist_idx];

#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (active[i]) atomicAdd(&histogram[digit(round, i)], 1);
      }
      if (round < num_rounds - 1 && tx < kRadixSize) {
        smem->histogram[hist_idx ^ 1][tx] = 0;
      }
      __syncthreads();

      uint32_t hist_val = 0;
      uint32_t warp_inc = 0;
      if (tx < kRadixSize) {
        hist_val = histogram[tx];
        warp_inc = warp::inclusive_sum(hist_val, lane_id);
        if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
      }
      __syncthreads();
      if (tx < kRadixSize) {
        const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
        const auto prefix = inter + warp_inc;
        const auto above = total_active - prefix;
        if (above < topk_remain && above + hist_val >= topk_remain) {
          smem->match = {tx, above, hist_val};
        }
      }
      __syncthreads();

      const auto [threshold_bin, above_count, equal_count] = smem->match;
      if (round < num_rounds - 1) total_active = equal_count;
      topk_remain -= above_count;

#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (!active[i]) continue;
        const uint32_t bin = digit(round, i);
        if (bin > threshold_bin) {
          write_pos[i] = atomicAdd(&smem->counter, 1);
          active[i] = false;
        } else if (bin < threshold_bin) {
          active[i] = false;
        } else if (round == num_rounds - 1) {
          write_pos[i] = topk - topk_remain + atomicAdd(&smem->counter_final, 1);
        }
      }

      if (round == num_rounds - 1 || topk_remain == 0) break;
    }

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (write_pos[i] < topk) problem.emit(base + write_pos[i], idx[i]);
    }
  }

  SGL_DEVICE static void handle_tie_bf16(
      const TieValueBF16* tie_buffer,
      const TopKProblemBF16& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    constexpr auto is_greater = [](const TieValueBF16& a, const TieValueBF16& b) {
      return (a.key > b.key) || (a.key == b.key && a.idx < b.idx);
    };
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    static_assert(kNumWarps == kWarpSize);

    if (num_ties <= topk) {
      for (uint32_t t = tx; t < num_ties; t += kBlockSize) {
        problem.emit(base + t, tie_buffer[t].idx);
      }
      for (uint32_t t = num_ties + tx; t < topk; t += kBlockSize) {
        // Explicit -1 sentinel (bypassing bias/out_offset); never emit slot
        // numbers `base + t` which can duplicate an already-selected valid key.
        problem.emit_sentinel(base + t);
      }
    } else if (num_ties <= kWarpSize) {
      if (lane_id >= num_ties || warp_id >= num_ties) return;
      const uint32_t mask = static_cast<uint32_t>((1ull << num_ties) - 1u);
      const auto tie = tie_buffer[lane_id];
      const auto target = tie_buffer[warp_id];
      const auto rank = warp_sum_bool(is_greater(tie, target), mask);
      if (lane_id == 0 && rank < topk) problem.emit(base + rank, target.idx);
    } else if (num_ties <= kWarpSize * 2) {
      const auto warp_id_0 = warp_id;
      const auto warp_id_1 = warp_id + kWarpSize;
      const auto lane_id_1 = lane_id + kWarpSize;
      const auto invalid = TieValueBF16::invalid();
      const auto tie_0 = tie_buffer[lane_id];
      const auto tie_1 = lane_id_1 < num_ties ? tie_buffer[lane_id_1] : invalid;
      const auto target_0 = tie_buffer[warp_id_0];
      const auto target_1 = tie_buffer[warp_id_1];
      {
        const auto rank = warp_sum_bool(is_greater(tie_0, target_0)) + warp_sum_bool(is_greater(tie_1, target_0));
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_0.idx);
      }
      if (warp_id_1 < num_ties) {
        const auto rank = warp_sum_bool(is_greater(tie_0, target_1)) + warp_sum_bool(is_greater(tie_1, target_1));
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_1.idx);
      }
    } else if (num_ties <= kWarpSize * 4) {
      const auto invalid = TieValueBF16::invalid();
      const TieValueBF16 tie[] = {
          tie_buffer[lane_id + 0 * kWarpSize],
          tie_buffer[lane_id + 1 * kWarpSize],
          lane_id + 2 * kWarpSize < num_ties ? tie_buffer[lane_id + 2 * kWarpSize] : invalid,
          lane_id + 3 * kWarpSize < num_ties ? tie_buffer[lane_id + 3 * kWarpSize] : invalid,
      };
      const TieValueBF16 target[] = {
          tie_buffer[warp_id + 0 * kWarpSize],
          tie_buffer[warp_id + 1 * kWarpSize],
          tie_buffer[warp_id + 2 * kWarpSize],
          tie_buffer[warp_id + 3 * kWarpSize],
      };
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= 2 && warp_id + i * kWarpSize >= num_ties) break;
        uint32_t rank = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          rank += warp_sum_bool(is_greater(tie[j], target[i]));
        }
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target[i].idx);
      }
    } else if (num_ties <= kBlockSize) {
      return radix_tie_select_bf16<1>(tie_buffer, problem, base, num_ties, topk, smem);
    } else {
      static_assert(kTieItems == 2);
      return radix_tie_select_bf16<2>(tie_buffer, problem, base, num_ties, topk, smem);
    }
  }
};

template <uint32_t kHistBits_>
struct TopKRadixBaseBF16 : TopKConfigBF16 {
  static_assert(kHistBits_ >= 12 && kHistBits_ <= 14, "supported BF16 coarse radix widths are 12..14");
  static constexpr uint32_t kVecSize = 8;  // 8 x bf16 = 16 B (LDG.E.128)
  static constexpr uint32_t kHistBits = kHistBits_;
  static constexpr uint32_t kHistShift = 16u - kHistBits;
  static constexpr uint32_t kHistSize = 1u << kHistBits;
  static constexpr uint32_t kItems = kHistSize / kBlockSize;
  static constexpr uint32_t kChunkElems = 4;  // 4 x uint32 = 16 B (<= SM90 kMaxVecBytes)
  static constexpr uint32_t kChunks = kItems / kChunkElems;
  static_assert(kHistSize % kBlockSize == 0 && kItems % kChunkElems == 0);
  using vec_t = AlignedVector<uint16_t, kVecSize>;

  struct alignas(16) Smem {
    uint32_t count_eq;
    uint32_t count_gt;
    uint32_t k_lo;
    uint32_t k_hi;
    uint16_t v_lo_bits;
    uint16_t v_hi_bits;
    uint32_t warp_sum[kNumWarps];
    union {
      alignas(16) uint32_t histogram[kHistSize];
      struct {
        union {
          TieValueBF16 tie_values[kMaxNumTie];
          uint32_t refine_hist[kRefineSize];
        };
        TieHandleSmem tie_handle;
      };
    };
  };

 protected:
  SGL_DEVICE static void init_histogram(uint32_t (&histogram)[kHistSize], uint32_t tx) {
    AlignedVector<uint32_t, kChunkElems> zero_vec;
    zero_vec.fill(0);
#pragma unroll
    for (uint32_t c = 0; c < kChunks; ++c) {
      zero_vec.store(histogram, tx * kChunks + c);
    }
  }

  template <typename Fn>
  SGL_DEVICE static void find_threshold(const uint32_t topk, const uint32_t seq_len, Smem* smem, Fn fn) {
    const auto tx = threadIdx.x;
    uint32_t local_exc_sum[kItems + 1];
    local_exc_sum[0] = 0;
#pragma unroll
    for (uint32_t c = 0; c < kChunks; ++c) {
      AlignedVector<uint32_t, kChunkElems> hist_vec;
      hist_vec.load(smem->histogram, tx * kChunks + c);
#pragma unroll
      for (uint32_t j = 0; j < kChunkElems; ++j) {
        const uint32_t idx = c * kChunkElems + j;
        local_exc_sum[idx + 1] = hist_vec[j] + local_exc_sum[idx];
      }
    }

    const auto local_sum = local_exc_sum[kItems];
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    const auto warp_inc_sum = warp::inclusive_sum(local_sum, lane_id);
    const auto warp_exc_sum = warp_inc_sum - local_sum;
    if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc_sum;
    __syncthreads();

    const auto tmp = smem->warp_sum[lane_id];
    const auto warp_prefix_sum = warp::reduce_sum(lane_id < warp_id ? tmp : 0);
    const auto exc_sum = static_cast<int32_t>(warp_prefix_sum + warp_exc_sum);
    const auto remained = static_cast<int32_t>(seq_len - topk - exc_sum);
    if (remained >= 0 && remained < static_cast<int32_t>(local_sum)) [[unlikely]] {
      uint32_t target = 0;
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        const auto prev = static_cast<int32_t>(local_exc_sum[i]);
        const auto next = static_cast<int32_t>(local_exc_sum[i + 1]);
        if (remained >= prev && remained < next) target = tx * kItems + i;
      }
      fn(target);
    }
    __syncthreads();
  }

  /// Vectorized Pass 2 helper on one 8-element (16 B) BF16 vector using native
  /// `__hge2_mask`: >99.6% of vectors exit after 4x HSET2 + 2x LOP3 + 1 branch.
  SGL_DEVICE static void process_vec_pass2(
      const vec_t& cur,
      const uint32_t base,
      const bf16x2_t v_lo2,
      const bf16x2_t v_hi2,
      const uint32_t topk,
      const TopKProblemBF16& problem,
      Smem* smem) {
    const auto* pairs = reinterpret_cast<const bf16x2_t*>(cur.data());
    const uint32_t m0 = bf16x2_ge_mask(pairs[0], v_lo2);
    const uint32_t m1 = bf16x2_ge_mask(pairs[1], v_lo2);
    const uint32_t m2 = bf16x2_ge_mask(pairs[2], v_lo2);
    const uint32_t m3 = bf16x2_ge_mask(pairs[3], v_lo2);
    if ((m0 | m1 | m2 | m3) == 0u) [[likely]] {
      return;
    }
    const uint32_t masks[4] = {m0, m1, m2, m3};
#pragma unroll
    for (uint32_t p = 0; p < 4; ++p) {
      const uint32_t mp = masks[p];
      if (mp == 0u) continue;
      const uint32_t gh = bf16x2_ge_mask(pairs[p], v_hi2);
      if (mp & 0xFFFFu) {
        const uint32_t idx0 = base + 2u * p;
        if (gh & 0xFFFFu) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] problem.emit(pos, idx0);
        } else {
          const auto pos = atomicAdd(&smem->count_eq, 1);
          if (pos < kMaxNumTie) [[likely]] {
            smem->tie_values[pos] = {bf16_to_ordered_u16_fast(cur[2u * p]), idx0};
          }
        }
      }
      if (mp >> 16) {
        const uint32_t idx1 = base + 2u * p + 1u;
        if (gh >> 16) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] problem.emit(pos, idx1);
        } else {
          const auto pos = atomicAdd(&smem->count_eq, 1);
          if (pos < kMaxNumTie) [[likely]] {
            smem->tie_values[pos] = {bf16_to_ordered_u16_fast(cur[2u * p + 1u]), idx1};
          }
        }
      }
    }
  }

  /// Exact overflow refinement when `count_eq > kMaxNumTie`:
  ///  - 1 single value round over `1 << kHistShift` (<= 16) sub-bins finds the
  ///    exact 16-bit BF16 boundary key `exact_key`;
  ///  - if `kDetTies && active > kMaxNumTie`, 12-bit radix rounds over
  ///    `max_pos - idx` preserve deterministic lowest-position selection.
  SGL_DEVICE static void refine_ties_bf16(
      const TopKProblemBF16& problem,
      Smem* smem,
      const uint32_t k_lo,
      const uint32_t k_hi,
      const uint32_t count_eq) {
    const auto topk = problem.topk;
    if (smem->count_gt >= topk) [[unlikely]] return;
    const auto tx = threadIdx.x;
    const auto handle = &smem->tie_handle;
    const auto hist = smem->refine_hist;

    const auto scan = [&](auto&& fn) {
      const auto seq_len = problem.seq_len;
      const auto num_vec = (seq_len + kVecSize - 1u) / kVecSize;
      uint32_t vi = kBlockSize - 1u - tx;
      vec_t cur;
      if (vi < num_vec) cur.load(problem.in, vi);
#pragma unroll 1
      while (vi < num_vec) {
        const auto next_vi = vi + kBlockSize;
        vec_t next;
        if (next_vi < num_vec) next.load(problem.in, next_vi);
        const auto base = vi * kVecSize;
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          if (base + j < seq_len) fn(cur[j], base + j);
        }
        cur = next;
        vi = next_vi;
      }
    };

    uint32_t remain = topk - smem->count_gt;
    uint32_t active = count_eq;

    // 1 exact value round across the 2^(16-kHistBits) distinct keys in [k_lo, k_hi).
#pragma unroll
    for (uint32_t i = 0; i < kRefineItems; ++i) {
      hist[tx * kRefineItems + i] = 0;
    }
    __syncthreads();
    scan([&](uint16_t raw, uint32_t) {
      const uint32_t key = bf16_to_ordered_u16_fast(raw);
      if (key >= k_lo && key < k_hi && key != 0u) {
        atomicAdd(&hist[key - k_lo], 1);
      }
    });
    __syncthreads();
    refine_find_threshold(hist, active, remain, handle);
    const auto val_match = handle->match;
    const uint32_t exact_key = k_lo + val_match.bin;
    remain -= val_match.above_count;
    active = val_match.equal_count;

    // If > kMaxNumTie elements share the exact same 16-bit BF16 value, narrow
    // by `r = max_pos - idx` so lowest positions win deterministically.
    const uint32_t max_pos = problem.seq_len - 1u;
    const bool by_pos = kDetTies && active > kMaxNumTie;
    uint32_t pos_lo = 0;
    uint32_t pos_mask = ~0u;
    if (by_pos) {
      constexpr int32_t kBits = kRefineBits;
      const int32_t top_bit = 31 - __clz(max_pos);
#pragma unroll 1
      for (int32_t lo = top_bit - top_bit % kBits; lo >= 0; lo -= kBits) {
#pragma unroll
        for (uint32_t i = 0; i < kRefineItems; ++i) {
          hist[tx * kRefineItems + i] = 0;
        }
        __syncthreads();
        scan([&](uint16_t raw, uint32_t idx) {
          if (bf16_to_ordered_u16_fast(raw) != exact_key) return;
          const uint32_t r = max_pos - idx;
          if (r >= pos_lo && r - pos_lo <= pos_mask) {
            atomicAdd(&hist[(r - pos_lo) >> lo], 1);
          }
        });
        __syncthreads();
        refine_find_threshold(hist, active, remain, handle);
        const auto pos_match = handle->match;
        pos_lo |= pos_match.bin << lo;
        pos_mask = (1u << lo) - 1u;
        remain -= pos_match.above_count;
        active = pos_match.equal_count;
        if (active <= kMaxNumTie) break;
      }
    }

    if (tx == 0) smem->count_eq = 0;
    __syncthreads();
    scan([&](uint16_t raw, uint32_t idx) {
      const uint32_t key = bf16_to_ordered_u16_fast(raw);
      if (key < k_lo || key >= k_hi || key == 0u) return;
      if (key > exact_key) {
        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]] problem.emit(pos, idx);
      } else if (key == exact_key) {
        if (by_pos) {
          const uint32_t r = max_pos - idx;
          if (r < pos_lo) return;
          if (r - pos_lo > pos_mask) {
            const auto pos = atomicAdd(&smem->count_gt, 1);
            if (pos < topk) [[likely]] problem.emit(pos, idx);
          } else {
            const auto slot = atomicAdd(&smem->count_eq, 1);
            if (slot < kMaxNumTie) smem->tie_values[slot] = {key, idx};
          }
        } else {
          const auto slot = atomicAdd(&smem->count_eq, 1);
          if (slot < kMaxNumTie) smem->tie_values[slot] = {key, idx};
        }
      }
    });
    __syncthreads();
  }
};

/// Register-resident BF16 path (1 HBM read): covers up to 16384 (kLocalVecs=2)
/// or 32768 (kLocalVecs=4) BF16 scores per row.
template <uint32_t kLocalVecs_, uint32_t kHistBits_>
struct TopKRegisterBF16 : TopKRadixBaseBF16<kHistBits_> {
  using Base = TopKRadixBaseBF16<kHistBits_>;
  using typename Base::Smem;
  using typename Base::vec_t;
  using Base::kBlockSize;
  using Base::kHistBits;
  using Base::kHistShift;
  using Base::kMaxNumTie;
  using Base::kVecSize;

  static constexpr uint32_t kLocalVecs = kLocalVecs_;
  static constexpr uint32_t kMaxSeqLen = kBlockSize * kVecSize * kLocalVecs;

  template <bool kUsePDL>
  SGL_DEVICE static void forward(const TopKProblemBF16& problem, void* _smem) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    Base::init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    __syncthreads();
    PDLWaitPrimary<kUsePDL>();

    const uint32_t num_full = div_ceil(problem.seq_len, kVecSize);
    vec_t local_vecs[kLocalVecs];
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi < num_full) local_vecs[i].load(problem.in, vi);
    }

    const auto tail_start = (problem.seq_len - 1u) % kVecSize + 1u;
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
      if (vi == num_full - 1u) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          if (j >= tail_start) local_vecs[i][j] = kBf16PadBits;
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const uint32_t bin = bf16_to_ordered_u16_fast(local_vecs[i][j]) >> kHistShift;
        atomicAdd(&smem->histogram[bin], 1);
      }
    }
    __syncthreads();

    Base::find_threshold(problem.topk, num_full * kVecSize, smem, [&](uint32_t threshold_bin) {
      uint16_t v_lo_bits = 0, v_hi_bits = 0;
      uint32_t k_lo = 0, k_hi = 0;
      bf16_coarse_bin_bounds<kHistBits>(threshold_bin, v_lo_bits, v_hi_bits, k_lo, k_hi);
      smem->v_lo_bits = v_lo_bits;
      smem->v_hi_bits = v_hi_bits;
      smem->k_lo = k_lo;
      smem->k_hi = k_hi;
    });

    const auto topk = problem.topk;
    const auto v_lo2 = make_bf16x2_from_bits(smem->v_lo_bits);
    const auto v_hi2 = make_bf16x2_from_bits(smem->v_hi_bits);

#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
      Base::process_vec_pass2(local_vecs[i], vi * kVecSize, v_lo2, v_hi2, topk, problem, smem);
    }

    __syncthreads();
    if (smem->count_eq > kMaxNumTie) [[unlikely]] {
      Base::refine_ties_bf16(problem, smem, smem->k_lo, smem->k_hi, smem->count_eq);
    }
    const auto count_gt = smem->count_gt;
    const auto count_eq = smem->count_eq;
    const auto remain_topk = count_gt < topk ? topk - count_gt : 0u;
    const auto tie_count = min(count_eq, kMaxNumTie);
    Base::handle_tie_bf16(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle);
  }
};

/// Streaming BF16 path (`seq_len > 32768`): two 16-byte vectorized HBM passes
/// with 13/14-bit coarse radix histogram and native `__hge2_mask` Pass 2.
template <uint32_t kHistBits_>
struct TopKStreamingBF16 : TopKRadixBaseBF16<kHistBits_> {
  using Base = TopKRadixBaseBF16<kHistBits_>;
  using typename Base::Smem;
  using typename Base::vec_t;
  using Base::kBlockSize;
  using Base::kHistBits;
  using Base::kHistShift;
  using Base::kMaxNumTie;
  using Base::kVecSize;

  static constexpr uint32_t kMaxSeqLen = std::numeric_limits<uint32_t>::max();

  template <bool kUsePDL>
  SGL_DEVICE static void forward(TopKProblemBF16 problem, void* _smem) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    Base::init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    __syncthreads();
    PDLWaitPrimary<kUsePDL>();

    const auto seq_len = problem.seq_len;
    const auto num_full = seq_len / kVecSize;

    // Pass 1: software-pipelined 16-byte loads + branchless 13/14-bit histogram.
    {
      uint32_t vi = tx;
      if (vi < num_full) {
        vec_t next_vec;
        next_vec.load(problem.in, vi);
#pragma unroll 1
        do {
          const auto cur = next_vec;
          vi += kBlockSize;
          if (vi < num_full) next_vec.load(problem.in, vi);
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) {
            const uint32_t bin = bf16_to_ordered_u16_fast(cur[j]) >> kHistShift;
            atomicAdd(&smem->histogram[bin], 1);
          }
        } while (vi < num_full);
      }
      if (vi == num_full) {
        const auto base = vi * kVecSize;
        if (base < seq_len) {
          vec_t cur;
          cur.load(problem.in, vi);
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) {
            if (base + j < seq_len) {
              const uint32_t bin = bf16_to_ordered_u16_fast(cur[j]) >> kHistShift;
              atomicAdd(&smem->histogram[bin], 1);
            }
          }
        }
      }
    }
    __syncthreads();

    Base::find_threshold(problem.topk, seq_len, smem, [&](uint32_t threshold_bin) {
      uint16_t v_lo_bits = 0, v_hi_bits = 0;
      uint32_t k_lo = 0, k_hi = 0;
      bf16_coarse_bin_bounds<kHistBits>(threshold_bin, v_lo_bits, v_hi_bits, k_lo, k_hi);
      smem->v_lo_bits = v_lo_bits;
      smem->v_hi_bits = v_hi_bits;
      smem->k_lo = k_lo;
      smem->k_hi = k_hi;
    });

    const auto topk = problem.topk;
    const auto k_lo = smem->k_lo;
    const auto k_hi = smem->k_hi;
    const auto v_lo2 = make_bf16x2_from_bits(smem->v_lo_bits);
    const auto v_hi2 = make_bf16x2_from_bits(smem->v_hi_bits);

    // Pass 2: native `__hge2_mask` filter — >99.6% of vectors skip all
    // key conversions and shared-memory atomics completely.
    {
      uint32_t vi = tx;
      if (vi < num_full) {
        vec_t next_vec;
        next_vec.load(problem.in, vi);
#pragma unroll 1
        do {
          const auto cur = next_vec;
          const auto cur_vi = vi;
          vi += kBlockSize;
          if (vi < num_full) next_vec.load(problem.in, vi);
          Base::process_vec_pass2(cur, cur_vi * kVecSize, v_lo2, v_hi2, topk, problem, smem);
        } while (vi < num_full);
      }
      if (vi == num_full) {
        const auto base = vi * kVecSize;
        if (base < seq_len) {
          vec_t cur;
          cur.load(problem.in, vi);
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) {
            if (base + j < seq_len) {
              const uint32_t key = bf16_to_ordered_u16_fast(cur[j]);
              if (key >= k_hi) {
                const auto pos = atomicAdd(&smem->count_gt, 1);
                if (pos < topk) [[likely]] problem.emit(pos, base + j);
              } else if (key >= k_lo && key != 0u) {
                const auto pos = atomicAdd(&smem->count_eq, 1);
                if (pos < kMaxNumTie) [[likely]] smem->tie_values[pos] = {key, base + j};
              }
            }
          }
        }
      }
    }

    __syncthreads();
    if (smem->count_eq > kMaxNumTie) [[unlikely]] {
      Base::refine_ties_bf16(problem, smem, k_lo, k_hi, smem->count_eq);
    }
    const auto count_gt = smem->count_gt;
    const auto count_eq = smem->count_eq;
    const auto remain_topk = count_gt < topk ? topk - count_gt : 0u;
    const auto tie_count = min(count_eq, kMaxNumTie);
    Base::handle_tie_bf16(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle);
  }
};

}  // namespace device::topk_bf16

namespace bf16_impl = device::topk_bf16;

constexpr uint32_t kBf16BlockSize = device::topk::TopKConfig::kBlockSize;
constexpr uint32_t kBf16Occupancy = device::topk::TopKConfig::kOccupancy;
constexpr uint32_t kBf16MaxTopK = device::topk::TopKConfig::kMaxTopK;

#ifdef USE_ROCM
inline constexpr uint32_t kBf16SimdsPerCu = 4;
inline constexpr uint32_t kBf16WavefrontSize = 64;
inline constexpr uint32_t kBf16MinWavesPerSimd = (kBf16BlockSize / kBf16WavefrontSize) / kBf16SimdsPerCu;
#define TOPK_BF16_KERNEL __global__ __launch_bounds__(kBf16BlockSize, kBf16MinWavesPerSimd)
#else
#define TOPK_BF16_KERNEL __global__ __launch_bounds__(kBf16BlockSize, kBf16Occupancy)
#endif

struct TopKRaggedBF16Params {
  uint16_t* __restrict__ scores;  // NOTE: may write <= 7 leading pad elems when row_start % 8 != 0
  const int32_t* __restrict__ seq_lens;
  const int32_t* __restrict__ row_starts;
  const int32_t* __restrict__ out_offsets;
  int32_t* __restrict__ topk_indices;
  int64_t score_stride;
  uint32_t topk;
};

template <bool kPDL, uint32_t kHistBits>
TOPK_BF16_KERNEL void topk_ragged_bf16_kernel(const __grid_constant__ TopKRaggedBF16Params params) {
  using Reg2 = bf16_impl::TopKRegisterBF16<2, kHistBits>;
  using Reg4 = bf16_impl::TopKRegisterBF16<4, kHistBits>;
  using Stream = bf16_impl::TopKStreamingBF16<kHistBits>;
  constexpr uint32_t kVecSize = Stream::kVecSize;

  const auto bx = blockIdx.x;
  const auto seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  const auto offset = params.out_offsets[bx];
  const auto row_start = params.row_starts == nullptr ? 0u : static_cast<uint32_t>(params.row_starts[bx]);
  const auto topk = params.topk;
  const auto out = params.topk_indices + bx * static_cast<int64_t>(topk);

  if (seq_len <= topk) {
    device::PDLWaitPrimary<kPDL>();
    constexpr uint32_t kNumElems = kBf16MaxTopK / kBf16BlockSize;
#pragma unroll
    for (uint32_t i = 0; i < kNumElems; ++i) {
      if (const auto tx = i * kBf16BlockSize + threadIdx.x; tx < topk) {
        out[tx] = tx < seq_len ? static_cast<int32_t>(tx) + offset : -1;
      }
    }
    return;
  }

  const auto rem = row_start % kVecSize;
  auto* const score = params.scores + bx * params.score_stride;
  if (rem != 0u) {
    device::PDLWaitPrimary<kPDL>();
    if (const auto tx = threadIdx.x; tx < rem) {
      score[row_start - rem + tx] = bf16_impl::kBf16PadBits;
    }
  }

  const auto problem = bf16_impl::TopKProblemBF16{
      .in = score + (row_start - rem),
      .out = out,
      .topk = topk,
      .seq_len = seq_len + rem,
      .bias = bf16_impl::broadcast(offset - static_cast<int32_t>(rem)),
      .input_start = bf16_impl::broadcast(rem),
  };

  extern __shared__ uint4 s_bf16_dyn_smem[];
  static_assert(alignof(typename bf16_impl::TopKRadixBaseBF16<kHistBits>::Smem) <= alignof(uint4));
  if (problem.seq_len <= Reg2::kMaxSeqLen) {
    Reg2::template forward<kPDL>(problem, s_bf16_dyn_smem);
  } else if (problem.seq_len <= Reg4::kMaxSeqLen) {
    Reg4::template forward<kPDL>(problem, s_bf16_dyn_smem);
  } else {
    Stream::template forward<kPDL>(problem, s_bf16_dyn_smem);
  }
}

#if !defined(USE_ROCM)
namespace {

/// RAII CUDA device switcher ensuring cudaFuncSetAttribute targets `target_dev`
/// and restores the previous device even if CHECK_CUDA throws.
struct ScopedCudaDeviceGuard {
  int prev_dev = -1;
  bool switched = false;

  explicit ScopedCudaDeviceGuard(int target_dev) {
    CHECK_CUDA(::cudaGetDevice(&prev_dev));
    if (prev_dev != target_dev) {
      CHECK_CUDA(::cudaSetDevice(target_dev));
      switched = true;
    }
  }

  ~ScopedCudaDeviceGuard() {
    if (switched) {
      (void)::cudaSetDevice(prev_dev);
    }
  }

  ScopedCudaDeviceGuard(const ScopedCudaDeviceGuard&) = delete;
  ScopedCudaDeviceGuard& operator=(const ScopedCudaDeviceGuard&) = delete;
};

/// Module-local (anonymous namespace -> strict internal linkage, ELF STB_LOCAL,
/// never exported to .dynsym and immune to STB_GNU_UNIQUE merging across
/// separate JIT .so modules such as det_ties=False vs det_ties=True) per-device
/// dynamic shared memory opt-in.
template <bool kUsePDL, uint32_t kHistBits, bool kDetTiesFlag = bf16_impl::kDetTies>
void opt_in_max_dynamic_smem_once(
    const void* kernel_ptr, const int dev_id, const std::size_t smem_bytes) {
  host::RuntimeCheck(dev_id >= 0, "CUDA device_id must be non-negative");
  const auto do_opt_in = [kernel_ptr, dev_id, smem_bytes]() {
    ScopedCudaDeviceGuard dev_guard(dev_id);
    CHECK_CUDA(::cudaFuncSetAttribute(
        kernel_ptr,
        ::cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
  };
  constexpr int kStaticMaxDevices = 64;
  if (dev_id < kStaticMaxDevices) {
    static std::array<std::once_flag, kStaticMaxDevices> s_once_flags{};
    std::call_once(s_once_flags[static_cast<std::size_t>(dev_id)], do_opt_in);
  } else {
    static std::mutex s_overflow_mu;
    static std::unordered_set<int> s_overflow_done;
    std::lock_guard<std::mutex> lock(s_overflow_mu);
    if (s_overflow_done.find(dev_id) == s_overflow_done.end()) {
      do_opt_in();
      s_overflow_done.insert(dev_id);
    }
  }
}

}  // namespace
#endif

template <bool kUsePDL>
struct TopKBF16RaggedKernel {
 private:
  template <uint32_t kHistBits>
  static void launch_hist(
      const TopKRaggedBF16Params& params, const uint32_t batch_size, const DLDevice device) {
    using namespace host;
    constexpr std::size_t kSmemBytes = sizeof(typename bf16_impl::TopKRadixBaseBF16<kHistBits>::Smem);
    const auto kernel = topk_ragged_bf16_kernel<kUsePDL, kHistBits>;
#if !defined(USE_ROCM)
    if constexpr (kSmemBytes > 48u * 1024u) {
      opt_in_max_dynamic_smem_once<kUsePDL, kHistBits>(
          reinterpret_cast<const void*>(kernel), device.device_id, kSmemBytes);
    }
#endif
    LaunchKernel(batch_size, kBf16BlockSize, device, kSmemBytes)
        .config({.use_pdl = kUsePDL})
        .launch(kernel, params);
  }

 public:
  static void transform_ragged_bf16(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView out_offsets,
      const tvm::ffi::TensorView topk_indices,
      const int64_t hist_bits) {
    using namespace host;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({B, L})
        .with_strides({S, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(device_)
        .verify(scores);
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device<kDLCUDA>(device_)
        .verify(seq_lens);
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device<kDLCUDA>(device_)
        .verify(out_offsets);
    TensorMatcher({B, K})
        .with_dtype<int32_t>()
        .with_device<kDLCUDA>(device_)
        .verify(topk_indices);

    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})
          .with_dtype<int32_t>()
          .with_device<kDLCUDA>(device_)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }

    RuntimeCheck(S.unwrap() % 8 == 0, "BF16 score_stride must be a multiple of 8 (16-byte vectorized load)");
    const auto topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(topk > 0 && topk <= kBf16MaxTopK, "topk must be in (0, 2048]");
    RuntimeCheck(hist_bits == 13 || hist_bits == 14, "hist_bits must be 13 or 14");

    const auto batch_size = static_cast<uint32_t>(B.unwrap());
    if (batch_size == 0) return;
    if (L.unwrap() > 0) {
      RuntimeCheck(
          scores.data_ptr() != nullptr &&
              (reinterpret_cast<uintptr_t>(scores.data_ptr()) & 15u) == 0u,
          "BF16 scores base pointer must be 16-byte aligned for 128-bit vectorized loads");
    }

    const auto params = TopKRaggedBF16Params{
        .scores = static_cast<uint16_t*>(scores.data_ptr()),
        .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .row_starts = row_starts_ptr,
        .out_offsets = static_cast<const int32_t*>(out_offsets.data_ptr()),
        .topk_indices = static_cast<int32_t*>(topk_indices.data_ptr()),
        .score_stride = S.unwrap(),
        .topk = topk,
    };
    if (hist_bits == 13) {
      launch_hist<13>(params, batch_size, device_.unwrap());
    } else {
      launch_hist<14>(params, batch_size, device_.unwrap());
    }
  }
};

}  // namespace sglang
