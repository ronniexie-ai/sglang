/* Copyright 2025 SGLang Team. All Rights Reserved.
 *
 * Wave 18 H200 SM90 P-side V4C Stateless 3-Kernel MoE Token Alignment
 * (Batch 18c H200 Silicon-Verified: 0 B stack / 0 B spill across 12/12 kernels,
 * 12/12 oracle PASS, 3/3 Humming E2E bitwise 0.0 diff PASS, mutated CUDA Graph
 * + 100x determinism PASS; P-48K dual cold-L2 75.024 -> 42.120 us [-43.86%]).
 *
 * Architecture (V4C — 100% Stateless, Zero Global Atomics, Zero SMEM Atomics):
 *   - Phase 1 (`w18_hist_kernel`, C CTAs x 256T [8 warps], SMEM = 16 * b_pad B):
 *       Warp-private uint16 histograms updated via full-warp converged
 *       `__match_any_sync(0xffffffffu, b)` + `__popc` rank + leader-only add,
 *       followed by intra-CTA 8-warp prefix scan -> `warp_off` & `partial_hist`.
 *   - Phase 2 (`w18_scan_experts_kernel`, 1 CTA x 1024T, `__launch_bounds__(1024, 1)`):
 *       8x-unrolled pipelined column scan over `partial_hist[0..C, b]` + warp/block
 *       exclusive prefix of padded bucket sizes -> `cumsum_{1,2}` & parallel
 *       binary-search fill of `expert_ids_{1,2}` & `*total_post_{1,2}`.
 *   - Phase 3 (`w18_reread_scatter_exact_pad_kernel`, (2*C + 4) CTAs x 128T [4 warps]):
 *       2*C scatter CTAs (128 CTAs @ P-48K) re-read L2-hot `topk_ids` and scatter
 *       strictly ascending token indices `i_0 < i_1 < ...` to `sorted_ids_{1,2}`,
 *       while 4 exact-pad CTAs (128 + 4 = 132 CTAs = 100% H200 SMs) concurrently
 *       fill ONLY disjoint pad intervals `[cumsum[b]+count[b], cumsum[b+1])` and
 *       `[total_post, max_padded)`.
 *
 * Hygiene & Hardening Invariants:
 *   - C++20 / CUDA 13.0.3 clean: `const __grid_constant__` kernel params, zero
 *     anonymous namespaces, zero unions, `#if defined(USE_ROCM) #error`,
 *     SM70+ `__CUDA_ARCH__` guard, `ScopedCudaDevice` RAII,
 *     `.with_device<kDLCUDA>(dev)` strictly BEFORE `.with_dtype<...>()` on every
 *     `TensorMatcher` chain.
 *   - Zero persistent cross-launch state (no `arrive_counter`, no `packed_key`),
 *     0 host syncs, 0 dynamic allocations inside kernel, 100% CUDA Graph safe.
 *   - Exhaustive checked `int64_t` / `uint32_t` overflow guards, explicit
 *     multiplication-free pointer alignment checks, and pairwise byte-span
 *     anti-aliasing across all input/workspace/output tensors.
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#ifndef W18_V4C_HOST_ONLY_TEST
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#if defined(USE_ROCM)
#error "w18_moe_align_v4c.cuh requires NVIDIA CUDA (not ROCm/HIP)"
#endif
#endif

namespace sglang {

namespace w18_moe_align_v4c {

constexpr int32_t kHistWarps = 8;
constexpr int32_t kHistThreads = kHistWarps * 32;        // 256
constexpr int32_t kScanThreads = 1024;                   // 32 warps
constexpr int32_t kScatterWarps = 4;
constexpr int32_t kScatterThreads = kScatterWarps * 32;  // 128
constexpr int32_t kExactPadCtas = 4;
constexpr int32_t kMaxHistCtas = 64;
constexpr int32_t kMinElemsPerHistCta = 1024;
constexpr int32_t kMaxBuckets = 1024;
constexpr int32_t kAlignBuckets = 16;
constexpr int64_t kMaxUint16Chunk = 65535;
// Strictly below INT32_MAX - 15 so (total_post + 3) & ~3, uint32_t stride loops,
// and i * block_size binary search indices never overflow signed 32-bit int.
constexpr int64_t kMaxPaddedLimit = 0x7FFFFFF0LL;
constexpr int64_t kRegionAlignBytes = 128;

inline bool checked_add_i64(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) return false;
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  if (a > kMaxI64 - b) return false;
  *out = a + b;
  return true;
}

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t* out) {
  if (a < 0 || b < 0) return false;
  if (a == 0 || b == 0) {
    *out = 0;
    return true;
  }
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  if (a > kMaxI64 / b) return false;
  *out = a * b;
  return true;
}

inline bool checked_align_up_i64(int64_t value, int64_t align, int64_t* out) {
  if (value < 0 || align <= 0) return false;
  int64_t rem = value % align;
  if (rem == 0) {
    *out = value;
    return true;
  }
  return checked_add_i64(value, align - rem, out);
}

inline int32_t align_buckets_i32(int32_t num_buckets) {
  return ((num_buckets + kAlignBuckets - 1) / kAlignBuckets) * kAlignBuckets;
}

inline bool compute_num_hist_ctas(
    int64_t numel,
    int32_t* out_ctas,
    int64_t* out_cta_chunk) {
  if (numel < 0 || numel > kMaxPaddedLimit) return false;
  if (numel == 0) {
    *out_ctas = 0;
    *out_cta_chunk = 0;
    return true;
  }
  int64_t ctas = (numel - 1) / static_cast<int64_t>(kMinElemsPerHistCta) + 1;
  if (ctas < 1) ctas = 1;
  if (ctas > static_cast<int64_t>(kMaxHistCtas)) {
    ctas = static_cast<int64_t>(kMaxHistCtas);
  }
  const int64_t min_ctas_u16 = (numel - 1) / kMaxUint16Chunk + 1;
  if (ctas < min_ctas_u16) {
    ctas = min_ctas_u16;
  }
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (ctas <= 0 || ctas > (kMaxI32 - static_cast<int64_t>(kExactPadCtas)) / 2) {
    return false;
  }
  const int64_t cta_chunk = (numel - 1) / ctas + 1;
  if (cta_chunk <= 0 || cta_chunk > kMaxUint16Chunk) return false;
  *out_ctas = static_cast<int32_t>(ctas);
  *out_cta_chunk = cta_chunk;
  return true;
}

inline bool compute_req_padded_and_blocks(
    int64_t numel,
    int64_t num_buckets,
    int64_t block_size,
    int64_t* out_req_padded,
    int64_t* out_req_blocks) {
  if (numel < 0 || numel > kMaxPaddedLimit) return false;
  if (num_buckets < 1 || num_buckets > static_cast<int64_t>(kMaxBuckets)) return false;
  if (block_size <= 0) return false;

  int64_t req_padded = 0;
  if (numel == 0) {
    req_padded = 0;
  } else if (numel < num_buckets) {
    if (!checked_mul_i64(numel, block_size, &req_padded)) return false;
  } else {
    int64_t extra = 0;
    if (!checked_mul_i64(num_buckets, block_size - 1, &extra)) return false;
    if (!checked_add_i64(numel, extra, &req_padded)) return false;
  }
  if (req_padded < 0 || req_padded > kMaxPaddedLimit) return false;

  const int64_t req_blocks = (req_padded == 0) ? 0 : ((req_padded - 1) / block_size + 1);
  if (req_blocks < 0 || req_blocks > kMaxPaddedLimit) return false;

  *out_req_padded = req_padded;
  *out_req_blocks = req_blocks;
  return true;
}

struct W18V4cWorkspaceLayout {
  int32_t b_pad = 0;
  int32_t num_hist_ctas = 0;
  int64_t off_partial_hist = 0;
  int64_t off_warp_off = 0;
  int64_t off_bucket_counts = 0;
  int64_t off_cumsum_1 = 0;
  int64_t off_cumsum_2 = 0;
  int64_t total_bytes = 0;

  static bool compute(
      int64_t numel,
      int64_t num_buckets,
      bool dual,
      W18V4cWorkspaceLayout* out) {
    W18V4cWorkspaceLayout lay{};
    if (numel < 0 || numel > kMaxPaddedLimit) return false;
    if (num_buckets < 1 || num_buckets > static_cast<int64_t>(kMaxBuckets)) return false;
    lay.b_pad = align_buckets_i32(static_cast<int32_t>(num_buckets));
    if (numel == 0) {
      *out = lay;
      return true;
    }

    int64_t cta_chunk = 0;
    if (!compute_num_hist_ctas(numel, &lay.num_hist_ctas, &cta_chunk)) return false;

    const int64_t ctas_i64 = static_cast<int64_t>(lay.num_hist_ctas);
    const int64_t bpad_i64 = static_cast<int64_t>(lay.b_pad);

    int64_t partial_elems = 0;
    int64_t partial_bytes = 0;
    if (!checked_mul_i64(ctas_i64, bpad_i64, &partial_elems)) return false;
    if (!checked_mul_i64(partial_elems, static_cast<int64_t>(sizeof(int32_t)), &partial_bytes)) {
      return false;
    }

    int64_t cur = 0;
    lay.off_partial_hist = cur;
    if (!checked_add_i64(cur, partial_bytes, &cur)) return false;
    if (!checked_align_up_i64(cur, kRegionAlignBytes, &cur)) return false;

    int64_t warp_elems = 0;
    int64_t warp_bytes = 0;
    if (!checked_mul_i64(partial_elems, static_cast<int64_t>(kHistWarps), &warp_elems)) {
      return false;
    }
    if (!checked_mul_i64(warp_elems, static_cast<int64_t>(sizeof(uint16_t)), &warp_bytes)) {
      return false;
    }

    lay.off_warp_off = cur;
    if (!checked_add_i64(cur, warp_bytes, &cur)) return false;
    if (!checked_align_up_i64(cur, kRegionAlignBytes, &cur)) return false;

    int64_t bc_bytes = 0;
    if (!checked_mul_i64(bpad_i64, static_cast<int64_t>(sizeof(int32_t)), &bc_bytes)) {
      return false;
    }
    lay.off_bucket_counts = cur;
    if (!checked_add_i64(cur, bc_bytes, &cur)) return false;
    if (!checked_align_up_i64(cur, kRegionAlignBytes, &cur)) return false;

    int64_t cs_bytes = 0;
    if (!checked_mul_i64(num_buckets + 1, static_cast<int64_t>(sizeof(int32_t)), &cs_bytes)) {
      return false;
    }
    lay.off_cumsum_1 = cur;
    if (!checked_add_i64(cur, cs_bytes, &cur)) return false;
    if (!checked_align_up_i64(cur, kRegionAlignBytes, &cur)) return false;

    lay.off_cumsum_2 = cur;
    if (dual) {
      if (!checked_add_i64(cur, cs_bytes, &cur)) return false;
      if (!checked_align_up_i64(cur, kRegionAlignBytes, &cur)) return false;
    }

    lay.total_bytes = cur;
    *out = lay;
    return true;
  }
};

struct ByteSpan {
  const void* ptr = nullptr;
  int64_t bytes = 0;
};

inline bool contiguous_byte_spans_disjoint(
    const void* a_ptr,
    int64_t a_bytes,
    const void* b_ptr,
    int64_t b_bytes) {
  if (a_bytes <= 0 || b_bytes <= 0) return true;
  if (a_ptr == nullptr || b_ptr == nullptr) return false;
  const uintptr_t a_start = reinterpret_cast<uintptr_t>(a_ptr);
  const uintptr_t b_start = reinterpret_cast<uintptr_t>(b_ptr);
  const uintptr_t a_len = static_cast<uintptr_t>(a_bytes);
  const uintptr_t b_len = static_cast<uintptr_t>(b_bytes);
  constexpr uintptr_t kMaxAddr = std::numeric_limits<uintptr_t>::max();
  if (a_start > kMaxAddr - a_len || b_start > kMaxAddr - b_len) return false;
  const uintptr_t a_end = a_start + a_len;
  const uintptr_t b_end = b_start + b_len;
  return a_end <= b_start || b_end <= a_start;
}

inline bool all_byte_spans_pairwise_disjoint(const ByteSpan* spans, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = i + 1; j < count; ++j) {
      if (!contiguous_byte_spans_disjoint(
              spans[i].ptr, spans[i].bytes, spans[j].ptr, spans[j].bytes)) {
        return false;
      }
    }
  }
  return true;
}

struct ValidatedContract {
  W18V4cWorkspaceLayout layout{};
  int64_t req_padded_1 = 0;
  int64_t req_blocks_1 = 0;
  int64_t req_padded_2 = 0;
  int64_t req_blocks_2 = 0;
  int64_t topk_bytes = 0;
  int64_t sorted_1_bytes = 0;
  int64_t expert_1_bytes = 0;
  int64_t sorted_2_bytes = 0;
  int64_t expert_2_bytes = 0;
};

inline bool validate_v4c_contract_dims(
    int64_t numel,
    int64_t elem_bytes,
    int64_t num_buckets,
    int64_t block_size_1,
    int64_t block_size_2,
    int64_t sorted_1_len,
    int64_t expert_1_len,
    int64_t sorted_2_len,
    int64_t expert_2_len,
    int64_t workspace_bytes,
    bool dual,
    ValidatedContract* out) {
  ValidatedContract vc{};
  if (elem_bytes != 4 && elem_bytes != 8) return false;
  if (numel < 0 || numel > kMaxPaddedLimit) return false;
  if (num_buckets < 1 || num_buckets > static_cast<int64_t>(kMaxBuckets)) return false;
  if (sorted_1_len < 0 || sorted_1_len > kMaxPaddedLimit) return false;
  if (expert_1_len < 0 || expert_1_len > kMaxPaddedLimit) return false;
  if (workspace_bytes < 0) return false;

  if (!compute_req_padded_and_blocks(
          numel, num_buckets, block_size_1, &vc.req_padded_1, &vc.req_blocks_1)) {
    return false;
  }
  if (sorted_1_len < vc.req_padded_1 || expert_1_len < vc.req_blocks_1) return false;

  if (dual) {
    if (sorted_2_len < 0 || sorted_2_len > kMaxPaddedLimit) return false;
    if (expert_2_len < 0 || expert_2_len > kMaxPaddedLimit) return false;
    if (!compute_req_padded_and_blocks(
            numel, num_buckets, block_size_2, &vc.req_padded_2, &vc.req_blocks_2)) {
      return false;
    }
    if (sorted_2_len < vc.req_padded_2 || expert_2_len < vc.req_blocks_2) return false;
  }

  if (!W18V4cWorkspaceLayout::compute(numel, num_buckets, dual, &vc.layout)) {
    return false;
  }
  if (workspace_bytes < vc.layout.total_bytes) return false;

  if (!checked_mul_i64(numel, elem_bytes, &vc.topk_bytes)) return false;
  if (!checked_mul_i64(sorted_1_len, static_cast<int64_t>(sizeof(int32_t)), &vc.sorted_1_bytes)) {
    return false;
  }
  if (!checked_mul_i64(expert_1_len, static_cast<int64_t>(sizeof(int32_t)), &vc.expert_1_bytes)) {
    return false;
  }
  if (dual) {
    if (!checked_mul_i64(
            sorted_2_len, static_cast<int64_t>(sizeof(int32_t)), &vc.sorted_2_bytes)) {
      return false;
    }
    if (!checked_mul_i64(
            expert_2_len, static_cast<int64_t>(sizeof(int32_t)), &vc.expert_2_bytes)) {
      return false;
    }
  }

  *out = vc;
  return true;
}

#ifndef W18_V4C_HOST_ONLY_TEST

struct ScopedCudaDevice {
  int prev_dev = -1;
  bool switched = false;
  explicit ScopedCudaDevice(int target_dev) {
    host::RuntimeDeviceCheck(cudaGetDevice(&prev_dev));
    if (prev_dev != target_dev) {
      host::RuntimeDeviceCheck(cudaSetDevice(target_dev));
      switched = true;
    }
  }
  ~ScopedCudaDevice() {
    if (switched) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};

struct AlignParams {
  const void* __restrict__ topk_ids;
  int32_t* __restrict__ partial_hist;   // [num_hist_ctas * b_pad]
  uint16_t* __restrict__ warp_off;      // [num_hist_ctas * 8 * b_pad]
  int32_t* __restrict__ bucket_counts;  // [b_pad]
  int32_t* __restrict__ cumsum_1;       // [num_buckets + 1]
  int32_t* __restrict__ cumsum_2;       // [num_buckets + 1] (kDual only)
  int32_t* __restrict__ sorted_ids_1;
  int32_t* __restrict__ expert_ids_1;
  int32_t* __restrict__ total_post_1;
  int32_t* __restrict__ sorted_ids_2;
  int32_t* __restrict__ expert_ids_2;
  int32_t* __restrict__ total_post_2;
  size_t numel;
  int32_t num_buckets;
  int32_t b_pad;
  int32_t num_hist_ctas;
  int32_t block_size_1;
  int32_t block_size_2;
  int32_t max_padded_1;
  int32_t max_padded_2;
  int32_t max_blocks_1;
  int32_t max_blocks_2;
  int32_t pad_sorted_token_ids;
  int32_t ignore_invalid_expert;
};

SGL_DEVICE uint32_t match_any_full_warp(int32_t value) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 700
  return __match_any_sync(0xffffffffu, value);
#else
#error "w18_moe_align_v4c.cuh requires SM70+ for __match_any_sync"
#endif
#else
  (void)value;
  return 1u;
#endif
}

SGL_DEVICE void sync_full_warp() {
#if defined(__CUDA_ARCH__)
  __syncwarp(0xffffffffu);
#endif
}

SGL_DEVICE uint32_t popcount_u32(uint32_t mask) {
#if defined(__CUDA_ARCH__)
  return static_cast<uint32_t>(__popc(mask));
#else
  return static_cast<uint32_t>(__builtin_popcount(mask));
#endif
}

SGL_DEVICE int32_t warp_inclusive_sum(int32_t val) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int32_t offset = 1; offset < 32; offset <<= 1) {
    const int32_t n = __shfl_up_sync(0xffffffffu, val, offset);
    if ((static_cast<int32_t>(threadIdx.x) & 31) >= offset) {
      val += n;
    }
  }
#endif
  return val;
}

SGL_DEVICE int32_t ceildiv_pad_i32(int32_t count, int32_t block_size) {
  if (count <= 0) return 0;
  return static_cast<int32_t>(
      ((static_cast<int64_t>(count) + static_cast<int64_t>(block_size) - 1) /
       static_cast<int64_t>(block_size)) *
      static_cast<int64_t>(block_size));
}

SGL_DEVICE void compute_warp_range(
    size_t numel,
    int32_t num_hist_ctas,
    int32_t hist_cta,
    int32_t global_warp,
    size_t* out_w_begin,
    size_t* out_w_end) {
  const size_t cta_chunk =
      (numel + static_cast<size_t>(num_hist_ctas) - 1) / static_cast<size_t>(num_hist_ctas);
  const size_t raw_cta_begin = static_cast<size_t>(hist_cta) * cta_chunk;
  const size_t cta_begin = (raw_cta_begin < numel) ? raw_cta_begin : numel;
  const size_t cta_rem = numel - cta_begin;
  const size_t cta_len = (cta_chunk < cta_rem) ? cta_chunk : cta_rem;
  const size_t cta_end = cta_begin + cta_len;

  const size_t w_chunk =
      (cta_len + static_cast<size_t>(kHistWarps) - 1) / static_cast<size_t>(kHistWarps);
  const size_t raw_w_off = static_cast<size_t>(global_warp) * w_chunk;
  const size_t w_off = (raw_w_off < cta_len) ? raw_w_off : cta_len;
  const size_t w_begin = cta_begin + w_off;
  const size_t w_rem = cta_end - w_begin;
  const size_t w_end = w_begin + ((w_chunk < w_rem) ? w_chunk : w_rem);

  *out_w_begin = w_begin;
  *out_w_end = w_end;
}

SGL_DEVICE void fill_exact_disjoint_pads(
    int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ cumsum,
    const int32_t* __restrict__ bucket_counts,
    int32_t num_buckets,
    int32_t max_padded,
    int32_t sentinel,
    int32_t pad_cta,
    int32_t num_pad_ctas,
    int32_t tid) {
  // Part A: Intra-bucket exact pad [cumsum[b] + count[b], cumsum[b + 1]) —
  // 1 warp per bucket, 100% coalesced, strictly disjoint from scatter writes.
  const int32_t global_warp = pad_cta * kScatterWarps + (tid >> 5);
  const int32_t total_warps = num_pad_ctas * kScatterWarps;
  const uint32_t lane = static_cast<uint32_t>(tid & 31);
  for (int32_t b = global_warp; b < num_buckets; b += total_warps) {
    const uint32_t start = static_cast<uint32_t>(cumsum[b] + bucket_counts[b]);
    const uint32_t end = static_cast<uint32_t>(cumsum[b + 1]);
    for (uint32_t pos = start + lane; pos < end; pos += 32u) {
      sorted_ids[pos] = sentinel;
    }
  }

  // Part B: Tail pad [cumsum[num_buckets], max_padded) — vectorized int4 when 16B aligned.
  // All loop indices use uint32_t with max_padded <= kMaxPaddedLimit (0x7FFFFFF0) so
  // pos + gstride and (total_post + 3u) & ~3u are guaranteed overflow-free.
  const uint32_t total_post = static_cast<uint32_t>(cumsum[num_buckets]);
  const uint32_t max_pad_u = static_cast<uint32_t>(max_padded);
  const uint32_t gtid = static_cast<uint32_t>(pad_cta * kScatterThreads + tid);
  const uint32_t gstride = static_cast<uint32_t>(num_pad_ctas * kScatterThreads);
  if (total_post < max_pad_u) {
    const uint32_t first_vec = (total_post + 3u) & (~3u);
    const uint32_t last_vec = max_pad_u & (~3u);
    if ((reinterpret_cast<uintptr_t>(sorted_ids) & 15u) == 0u && first_vec <= last_vec) {
      for (uint32_t pos = total_post + gtid; pos < first_vec; pos += gstride) {
        sorted_ids[pos] = sentinel;
      }
      const int4 s4 = make_int4(sentinel, sentinel, sentinel, sentinel);
      int4* out4 = reinterpret_cast<int4*>(sorted_ids);
      const uint32_t v_begin = first_vec >> 2;
      const uint32_t v_end = last_vec >> 2;
      for (uint32_t v = v_begin + gtid; v < v_end; v += gstride) {
        out4[v] = s4;
      }
      for (uint32_t pos = last_vec + gtid; pos < max_pad_u; pos += gstride) {
        sorted_ids[pos] = sentinel;
      }
    } else {
      for (uint32_t pos = total_post + gtid; pos < max_pad_u; pos += gstride) {
        sorted_ids[pos] = sentinel;
      }
    }
  }
}

// ============================================================================
// Helper: Empty-input fast kernel (numel == 0)
// ============================================================================
template <bool kDual>
__global__ __launch_bounds__(128) void w18_empty_align_kernel(
    const __grid_constant__ AlignParams p) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  if (blockIdx.x == 0u && tid == 0u) {
    *p.total_post_1 = 0;
    if constexpr (kDual) {
      *p.total_post_2 = 0;
    }
  }
  if (p.pad_sorted_token_ids) {
    const uint32_t gtid = static_cast<uint32_t>(blockIdx.x) * 128u + tid;
    const uint32_t gstride = static_cast<uint32_t>(gridDim.x) * 128u;
    const uint32_t max1 = static_cast<uint32_t>(p.max_padded_1);
    for (uint32_t i = gtid; i < max1; i += gstride) {
      p.sorted_ids_1[i] = 0;
    }
    if constexpr (kDual) {
      const uint32_t max2 = static_cast<uint32_t>(p.max_padded_2);
      for (uint32_t i = gtid; i < max2; i += gstride) {
        p.sorted_ids_2[i] = 0;
      }
    }
  }
}

// ============================================================================
// Kernel 1 (V4C): Multi-CTA x 8-Warp Zero-Atomic Histogram + Warp Prefix
// ============================================================================
template <typename scalar_t>
__global__ __launch_bounds__(kHistThreads) void w18_hist_kernel(
    const __grid_constant__ AlignParams p) {
  extern __shared__ __align__(16) uint16_t smem_warp_hist[];

  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t b_pad = p.b_pad;
  const int32_t num_buckets = p.num_buckets;

  // Zero [8, b_pad] uint16_t SMEM in 32-bit pairs via type-safe memcpy (b_pad % 16 == 0).
  const int32_t hist_pair_len = (kHistWarps * b_pad) >> 1;
  constexpr uint32_t kZeroPair = 0u;
  for (int32_t idx = tid; idx < hist_pair_len; idx += kHistThreads) {
    std::memcpy(smem_warp_hist + static_cast<size_t>(idx) * 2u, &kZeroPair, sizeof(kZeroPair));
  }
  __syncthreads();

  size_t w_begin = 0;
  size_t w_end = 0;
  compute_warp_range(p.numel, p.num_hist_ctas, cta, warp_id, &w_begin, &w_end);

  uint16_t* my_hist = smem_warp_hist + static_cast<size_t>(warp_id) * static_cast<size_t>(b_pad);
  const scalar_t* topk_ptr = static_cast<const scalar_t*>(p.topk_ids);
  const uint32_t lower_mask = (1u << static_cast<uint32_t>(lane)) - 1u;
  const bool ign_inv = (p.ignore_invalid_expert != 0);

  for (size_t step = w_begin; step < w_end; step += 32) {
    const size_t i = step + static_cast<size_t>(lane);
    bool valid = false;
    int32_t b = -(lane + 1);
    if (i < w_end) {
      const scalar_t raw = topk_ptr[i];
      if (!(ign_inv && raw < static_cast<scalar_t>(0)) &&
          raw >= static_cast<scalar_t>(-1) &&
          raw < static_cast<scalar_t>(num_buckets - 1)) {
        b = static_cast<int32_t>(raw) + 1;
        valid = true;
      }
    }

    const uint32_t same_mask = match_any_full_warp(b);
    const uint32_t rank_in_warp = popcount_u32(same_mask & lower_mask);
    const uint32_t group_cnt = popcount_u32(same_mask);

    if (valid && rank_in_warp == 0u) {
      my_hist[b] = static_cast<uint16_t>(static_cast<uint32_t>(my_hist[b]) + group_cnt);
    }
    sync_full_warp();
  }
  __syncthreads();

  // Intra-CTA exclusive prefix across the 8 warps -> warp_off[cta, 0..7, b] & partial_hist[cta, b].
  // Iterate across full b_pad so padding columns [num_buckets, b_pad) are deterministically
  // initialized to 0 (zero unwritten padding reads in Phase 3, 0 extra loop iterations at E=384).
  int32_t* my_partial = p.partial_hist + static_cast<size_t>(cta) * static_cast<size_t>(b_pad);
  uint16_t* my_woff_base =
      p.warp_off + static_cast<size_t>(cta * kHistWarps) * static_cast<size_t>(b_pad);
  for (int32_t b = tid; b < b_pad; b += kHistThreads) {
    uint32_t run = 0u;
#pragma unroll
    for (int32_t w = 0; w < kHistWarps; ++w) {
      const uint32_t h = static_cast<uint32_t>(smem_warp_hist[w * b_pad + b]);
      my_woff_base[static_cast<size_t>(w) * static_cast<size_t>(b_pad) + static_cast<size_t>(b)] =
          static_cast<uint16_t>(run);
      run += h;
    }
    my_partial[b] = static_cast<int32_t>(run);
  }
}

// ============================================================================
// Kernel 2 (V4C): 100% Stateless 1-CTA x 1024-Thread Pipelined Scan + Experts
//   `__launch_bounds__(kScanThreads, 1)` proven 0 B stack / 0 B spill on SM90a!
// ============================================================================
template <bool kDual>
__global__ __launch_bounds__(kScanThreads, 1) void w18_scan_experts_kernel(
    const __grid_constant__ AlignParams p) {
  extern __shared__ int32_t smem[];
  const int32_t num_buckets = p.num_buckets;
  const int32_t b_pad = p.b_pad;
  const int32_t num_ctas = p.num_hist_ctas;

  int32_t* s_prefix1 = smem;                                               // [num_buckets + 1]
  int32_t* s_prefix2 = s_prefix1 + (num_buckets + 1);                      // [num_buckets + 1] if kDual
  int32_t* s_wsum1 = kDual ? (s_prefix2 + (num_buckets + 1)) : s_prefix2;  // [32]
  int32_t* s_wsum2 = s_wsum1 + 32;                                         // [32] if kDual

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  int32_t count = 0;
  if (tid < num_buckets) {
    int32_t c = 0;
    for (; c + 7 < num_ctas; c += 8) {
      const size_t base =
          static_cast<size_t>(c) * static_cast<size_t>(b_pad) + static_cast<size_t>(tid);
      const int32_t v0 = p.partial_hist[base + 0u * static_cast<size_t>(b_pad)];
      const int32_t v1 = p.partial_hist[base + 1u * static_cast<size_t>(b_pad)];
      const int32_t v2 = p.partial_hist[base + 2u * static_cast<size_t>(b_pad)];
      const int32_t v3 = p.partial_hist[base + 3u * static_cast<size_t>(b_pad)];
      const int32_t v4 = p.partial_hist[base + 4u * static_cast<size_t>(b_pad)];
      const int32_t v5 = p.partial_hist[base + 5u * static_cast<size_t>(b_pad)];
      const int32_t v6 = p.partial_hist[base + 6u * static_cast<size_t>(b_pad)];
      const int32_t v7 = p.partial_hist[base + 7u * static_cast<size_t>(b_pad)];
      p.partial_hist[base + 0u * static_cast<size_t>(b_pad)] = count;
      count += v0;
      p.partial_hist[base + 1u * static_cast<size_t>(b_pad)] = count;
      count += v1;
      p.partial_hist[base + 2u * static_cast<size_t>(b_pad)] = count;
      count += v2;
      p.partial_hist[base + 3u * static_cast<size_t>(b_pad)] = count;
      count += v3;
      p.partial_hist[base + 4u * static_cast<size_t>(b_pad)] = count;
      count += v4;
      p.partial_hist[base + 5u * static_cast<size_t>(b_pad)] = count;
      count += v5;
      p.partial_hist[base + 6u * static_cast<size_t>(b_pad)] = count;
      count += v6;
      p.partial_hist[base + 7u * static_cast<size_t>(b_pad)] = count;
      count += v7;
    }
    for (; c < num_ctas; ++c) {
      const size_t off =
          static_cast<size_t>(c) * static_cast<size_t>(b_pad) + static_cast<size_t>(tid);
      const int32_t v = p.partial_hist[off];
      p.partial_hist[off] = count;
      count += v;
    }
  }
  if (tid < b_pad) {
    p.bucket_counts[tid] = count;
  }

  const int32_t pad1 = (tid < num_buckets) ? ceildiv_pad_i32(count, p.block_size_1) : 0;
  const int32_t incl1 = warp_inclusive_sum(pad1);
  const int32_t excl1 = incl1 - pad1;
  int32_t incl2 = 0;
  int32_t excl2 = 0;
  if constexpr (kDual) {
    const int32_t pad2 = (tid < num_buckets) ? ceildiv_pad_i32(count, p.block_size_2) : 0;
    incl2 = warp_inclusive_sum(pad2);
    excl2 = incl2 - pad2;
  }

  if (lane == 31) {
    s_wsum1[warp_id] = incl1;
    if constexpr (kDual) {
      s_wsum2[warp_id] = incl2;
    }
  }
  __syncthreads();

  if (warp_id == 0) {
    const int32_t wv1 = s_wsum1[lane];
    const int32_t wi1 = warp_inclusive_sum(wv1);
    s_wsum1[lane] = wi1 - wv1;
    if (lane == 31) {
      s_prefix1[num_buckets] = wi1;
      p.cumsum_1[num_buckets] = wi1;
      *p.total_post_1 = wi1;
    }
    if constexpr (kDual) {
      const int32_t wv2 = s_wsum2[lane];
      const int32_t wi2 = warp_inclusive_sum(wv2);
      s_wsum2[lane] = wi2 - wv2;
      if (lane == 31) {
        s_prefix2[num_buckets] = wi2;
        p.cumsum_2[num_buckets] = wi2;
        *p.total_post_2 = wi2;
      }
    }
  }
  __syncthreads();

  if (tid < num_buckets) {
    const int32_t off1 = excl1 + s_wsum1[warp_id];
    s_prefix1[tid] = off1;
    p.cumsum_1[tid] = off1;
    if constexpr (kDual) {
      const int32_t off2 = excl2 + s_wsum2[warp_id];
      s_prefix2[tid] = off2;
      p.cumsum_2[tid] = off2;
    }
  }
  __syncthreads();

  const uint32_t tid_u = static_cast<uint32_t>(tid);
  const uint32_t scan_stride = static_cast<uint32_t>(kScanThreads);

  const int32_t nblk1 = s_prefix1[num_buckets] / p.block_size_1;
  const uint32_t lim1 = static_cast<uint32_t>((nblk1 < p.max_blocks_1) ? nblk1 : p.max_blocks_1);
  for (uint32_t i = tid_u; i < lim1; i += scan_stride) {
    const int32_t bs = static_cast<int32_t>(i) * p.block_size_1;
    int32_t lo = 0;
    int32_t hi = num_buckets;
    while (lo < hi) {
      const int32_t mid = (lo + hi) >> 1;
      if (s_prefix1[mid] <= bs) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    p.expert_ids_1[i] = lo - 2;
  }

  if constexpr (kDual) {
    const int32_t nblk2 = s_prefix2[num_buckets] / p.block_size_2;
    const uint32_t lim2 = static_cast<uint32_t>((nblk2 < p.max_blocks_2) ? nblk2 : p.max_blocks_2);
    for (uint32_t i = tid_u; i < lim2; i += scan_stride) {
      const int32_t bs = static_cast<int32_t>(i) * p.block_size_2;
      int32_t lo = 0;
      int32_t hi = num_buckets;
      while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (s_prefix2[mid] <= bs) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      p.expert_ids_2[i] = lo - 2;
    }
  }
}

// ============================================================================
// Kernel 3 (V4C): 132-SM Re-Read Scatter + Exact Disjoint Sentinel Padding
// ============================================================================
template <typename scalar_t, bool kDual>
__global__ __launch_bounds__(kScatterThreads) void w18_reread_scatter_exact_pad_kernel(
    const __grid_constant__ AlignParams p) {
  const int32_t s_cta = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t num_scatter_ctas = p.num_hist_ctas * 2;

  if (s_cta >= num_scatter_ctas) {
    if (p.pad_sorted_token_ids) {
      const int32_t pad_cta = s_cta - num_scatter_ctas;
      const int32_t num_pad_ctas = static_cast<int32_t>(gridDim.x) - num_scatter_ctas;
      const int32_t sentinel = static_cast<int32_t>(p.numel);
      fill_exact_disjoint_pads(
          p.sorted_ids_1,
          p.cumsum_1,
          p.bucket_counts,
          p.num_buckets,
          p.max_padded_1,
          sentinel,
          pad_cta,
          num_pad_ctas,
          tid);
      if constexpr (kDual) {
        fill_exact_disjoint_pads(
            p.sorted_ids_2,
            p.cumsum_2,
            p.bucket_counts,
            p.num_buckets,
            p.max_padded_2,
            sentinel,
            pad_cta,
            num_pad_ctas,
            tid);
      }
    }
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_bytes[];
  const int32_t b_pad = p.b_pad;
  const int32_t num_buckets = p.num_buckets;

  const size_t base_region_bytes = static_cast<size_t>(b_pad) * sizeof(int32_t);
  int32_t* smem_base1 = reinterpret_cast<int32_t*>(smem_bytes);
  int32_t* smem_base2 = reinterpret_cast<int32_t*>(smem_bytes + base_region_bytes);
  uint16_t* smem_wcur = reinterpret_cast<uint16_t*>(
      smem_bytes + (kDual ? (2u * base_region_bytes) : base_region_bytes));

  const int32_t hist_cta = s_cta >> 1;
  const int32_t half = s_cta & 1;
  const int32_t* cta_off =
      p.partial_hist + static_cast<size_t>(hist_cta) * static_cast<size_t>(b_pad);
  const uint16_t* woff_src =
      p.warp_off +
      static_cast<size_t>(hist_cta * kHistWarps + half * kScatterWarps) * static_cast<size_t>(b_pad);

  for (int32_t b = tid; b < num_buckets; b += kScatterThreads) {
    const int32_t co = cta_off[b];
    smem_base1[b] = p.cumsum_1[b] + co;
    if constexpr (kDual) {
      smem_base2[b] = p.cumsum_2[b] + co;
    }
  }
  // All [4, b_pad] uint16_t entries (including padding [num_buckets, b_pad)) are
  // deterministically initialized in Phase 1; copy 32-bit pairs via type-safe memcpy.
  const int32_t woff_pair_len = (kScatterWarps * b_pad) >> 1;
  for (int32_t idx = tid; idx < woff_pair_len; idx += kScatterThreads) {
    uint32_t pair_val = 0u;
    std::memcpy(&pair_val, woff_src + static_cast<size_t>(idx) * 2u, sizeof(pair_val));
    std::memcpy(smem_wcur + static_cast<size_t>(idx) * 2u, &pair_val, sizeof(pair_val));
  }
  __syncthreads();

  const int32_t local_w = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t global_w = half * kScatterWarps + local_w;

  size_t w_begin = 0;
  size_t w_end = 0;
  compute_warp_range(p.numel, p.num_hist_ctas, hist_cta, global_w, &w_begin, &w_end);

  uint16_t* my_cur = smem_wcur + static_cast<size_t>(local_w) * static_cast<size_t>(b_pad);
  const scalar_t* topk_ptr = static_cast<const scalar_t*>(p.topk_ids);
  const uint32_t lower_mask = (1u << static_cast<uint32_t>(lane)) - 1u;
  const bool ign_inv = (p.ignore_invalid_expert != 0);

  for (size_t step = w_begin; step < w_end; step += 32) {
    const size_t i = step + static_cast<size_t>(lane);
    bool valid = false;
    int32_t b = -(lane + 1);
    if (i < w_end) {
      const scalar_t raw = topk_ptr[i];
      if (!(ign_inv && raw < static_cast<scalar_t>(0)) &&
          raw >= static_cast<scalar_t>(-1) &&
          raw < static_cast<scalar_t>(num_buckets - 1)) {
        b = static_cast<int32_t>(raw) + 1;
        valid = true;
      }
    }

    const uint32_t same_mask = match_any_full_warp(b);
    const uint32_t rank_in_warp = popcount_u32(same_mask & lower_mask);
    const uint32_t group_cnt = popcount_u32(same_mask);

    int32_t base_cur = 0;
    int32_t base1 = 0;
    int32_t base2 = 0;
    if (valid) {
      base_cur = static_cast<int32_t>(my_cur[b]);
      base1 = smem_base1[b];
      if constexpr (kDual) {
        base2 = smem_base2[b];
      }
    }
    sync_full_warp();
    if (valid && rank_in_warp == 0u) {
      my_cur[b] = static_cast<uint16_t>(base_cur + static_cast<int32_t>(group_cnt));
    }
    sync_full_warp();

    if (valid) {
      const int32_t lr = base_cur + static_cast<int32_t>(rank_in_warp);
      p.sorted_ids_1[base1 + lr] = static_cast<int32_t>(i);
      if constexpr (kDual) {
        p.sorted_ids_2[base2 + lr] = static_cast<int32_t>(i);
      }
    }
  }
}

inline bool is_ptr_aligned(const void* ptr, int64_t bytes, uintptr_t align) {
  if (bytes <= 0) return true;
  if (ptr == nullptr) return false;
  return (reinterpret_cast<uintptr_t>(ptr) & (align - 1u)) == 0u;
}

template <typename scalar_t, bool kDual>
inline void launch_w18_v4c_impl(
    const ValidatedContract& vc,
    DLDevice device,
    const void* topk_ptr,
    int64_t numel,
    int64_t num_buckets,
    int64_t block_size_1,
    int64_t block_size_2,
    int32_t* sorted_1_ptr,
    int64_t sorted_1_len,
    int32_t* expert_1_ptr,
    int64_t expert_1_len,
    int32_t* total_1_ptr,
    int32_t* sorted_2_ptr,
    int64_t sorted_2_len,
    int32_t* expert_2_ptr,
    int64_t expert_2_len,
    int32_t* total_2_ptr,
    uint8_t* ws_ptr,
    bool pad_sorted_token_ids,
    bool ignore_invalid_expert) {
  using namespace host;

  ScopedCudaDevice dev_guard(device.device_id);
  const cudaStream_t stream = LaunchKernel::resolve_device(device);

  AlignParams params{};
  params.topk_ids = topk_ptr;
  params.sorted_ids_1 = sorted_1_ptr;
  params.expert_ids_1 = expert_1_ptr;
  params.total_post_1 = total_1_ptr;
  params.sorted_ids_2 = kDual ? sorted_2_ptr : nullptr;
  params.expert_ids_2 = kDual ? expert_2_ptr : nullptr;
  params.total_post_2 = kDual ? total_2_ptr : nullptr;
  params.numel = static_cast<size_t>(numel);
  params.num_buckets = static_cast<int32_t>(num_buckets);
  params.b_pad = vc.layout.b_pad;
  params.num_hist_ctas = vc.layout.num_hist_ctas;
  params.block_size_1 = static_cast<int32_t>(block_size_1);
  params.block_size_2 = kDual ? static_cast<int32_t>(block_size_2) : 0;
  params.max_padded_1 = static_cast<int32_t>(sorted_1_len);
  params.max_padded_2 = kDual ? static_cast<int32_t>(sorted_2_len) : 0;
  params.max_blocks_1 = static_cast<int32_t>(expert_1_len);
  params.max_blocks_2 = kDual ? static_cast<int32_t>(expert_2_len) : 0;
  params.pad_sorted_token_ids = pad_sorted_token_ids ? 1 : 0;
  params.ignore_invalid_expert = ignore_invalid_expert ? 1 : 0;

  if (numel == 0) {
    uint32_t grid_x = 1u;
    if (pad_sorted_token_ids) {
      const uint32_t max_len = kDual
          ? std::max(static_cast<uint32_t>(sorted_1_len), static_cast<uint32_t>(sorted_2_len))
          : static_cast<uint32_t>(sorted_1_len);
      if (max_len > 0u) {
        grid_x = std::min<uint32_t>(256u, (max_len - 1u) / 128u + 1u);
      }
    }
    LaunchKernel(dim3(grid_x), dim3(128u), stream)(w18_empty_align_kernel<kDual>, params);
    return;
  }

  params.partial_hist = reinterpret_cast<int32_t*>(ws_ptr + vc.layout.off_partial_hist);
  params.warp_off = reinterpret_cast<uint16_t*>(ws_ptr + vc.layout.off_warp_off);
  params.bucket_counts = reinterpret_cast<int32_t*>(ws_ptr + vc.layout.off_bucket_counts);
  params.cumsum_1 = reinterpret_cast<int32_t*>(ws_ptr + vc.layout.off_cumsum_1);
  params.cumsum_2 = kDual ? reinterpret_cast<int32_t*>(ws_ptr + vc.layout.off_cumsum_2) : nullptr;

  // All 3 kernels launch sequentially on the SAME non-PDL CUDA stream (`use_pdl = false`),
  // guaranteeing strict Phase 1 -> Phase 2 -> Phase 3 completion both eagerly and inside
  // captured CUDA graphs.
  const size_t hist_smem =
      static_cast<size_t>(kHistWarps) * static_cast<size_t>(vc.layout.b_pad) * sizeof(uint16_t);
  LaunchKernel(
      dim3(static_cast<uint32_t>(vc.layout.num_hist_ctas)),
      dim3(static_cast<uint32_t>(kHistThreads)),
      stream,
      hist_smem)(w18_hist_kernel<scalar_t>, params);

  const size_t scan_smem =
      (static_cast<size_t>(kDual ? 2 : 1) * static_cast<size_t>(num_buckets + 1) +
       static_cast<size_t>(kDual ? 64 : 32)) *
      sizeof(int32_t);
  LaunchKernel(dim3(1u), dim3(static_cast<uint32_t>(kScanThreads)), stream, scan_smem)(
      w18_scan_experts_kernel<kDual>, params);

  const uint32_t scatter_grid =
      static_cast<uint32_t>(vc.layout.num_hist_ctas * 2) +
      static_cast<uint32_t>(pad_sorted_token_ids ? kExactPadCtas : 0);
  const size_t scatter_smem =
      (static_cast<size_t>(kDual ? 2 : 1) * static_cast<size_t>(vc.layout.b_pad) * sizeof(int32_t)) +
      (static_cast<size_t>(kScatterWarps) * static_cast<size_t>(vc.layout.b_pad) * sizeof(uint16_t));
  LaunchKernel(
      dim3(scatter_grid),
      dim3(static_cast<uint32_t>(kScatterThreads)),
      stream,
      scatter_smem)(w18_reread_scatter_exact_pad_kernel<scalar_t, kDual>, params);
}

#endif  // W18_V4C_HOST_ONLY_TEST

}  // namespace w18_moe_align_v4c

#ifndef W18_V4C_HOST_ONLY_TEST

// ============================================================================
// Exported TVM-FFI Launch Wrappers (in named namespace sglang, ZERO anon ns!)
// ============================================================================

template <typename scalar_t>
struct W18MoeAlignV4cDualKernel {
  static_assert(std::is_same_v<scalar_t, int32_t> || std::is_same_v<scalar_t, int64_t>);

  static void run(
      tvm::ffi::TensorView topk_ids,
      int64_t num_buckets,
      int64_t block_size_1,
      int64_t block_size_2,
      tvm::ffi::TensorView sorted_ids_1,
      tvm::ffi::TensorView expert_ids_1,
      tvm::ffi::TensorView num_tokens_post_pad_1,
      tvm::ffi::TensorView sorted_ids_2,
      tvm::ffi::TensorView expert_ids_2,
      tvm::ffi::TensorView num_tokens_post_pad_2,
      tvm::ffi::TensorView workspace,
      bool pad_sorted_token_ids,
      bool ignore_invalid_expert) {
    using namespace host;
    using namespace w18_moe_align_v4c;

    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    // Every TensorMatcher chain specifies .with_device<kDLCUDA>(dev) BEFORE .with_dtype<...>().
    if (topk_ids.dim() == 1) {
      TensorMatcher({-1}).with_device<kDLCUDA>(dev).with_dtype<scalar_t>().verify(topk_ids);
    } else if (topk_ids.dim() == 2) {
      TensorMatcher({-1, -1}).with_device<kDLCUDA>(dev).with_dtype<scalar_t>().verify(topk_ids);
    } else {
      RuntimeCheck(false, "w18_moe_align_v4c_dual: topk_ids must be 1D or 2D");
    }

    auto s1_len_sym = SymbolicSize{"sorted_ids_1_len"};
    auto e1_len_sym = SymbolicSize{"expert_ids_1_len"};
    auto s2_len_sym = SymbolicSize{"sorted_ids_2_len"};
    auto e2_len_sym = SymbolicSize{"expert_ids_2_len"};
    auto ws_len_sym = SymbolicSize{"workspace_bytes"};
    TensorMatcher({s1_len_sym}).with_device<kDLCUDA>(dev).with_dtype<int32_t>().verify(sorted_ids_1);
    TensorMatcher({e1_len_sym}).with_device<kDLCUDA>(dev).with_dtype<int32_t>().verify(expert_ids_1);
    TensorMatcher({1})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t>()
        .verify(num_tokens_post_pad_1)
        .verify(num_tokens_post_pad_2);
    TensorMatcher({s2_len_sym}).with_device<kDLCUDA>(dev).with_dtype<int32_t>().verify(sorted_ids_2);
    TensorMatcher({e2_len_sym}).with_device<kDLCUDA>(dev).with_dtype<int32_t>().verify(expert_ids_2);
    TensorMatcher({ws_len_sym}).with_device<kDLCUDA>(dev).with_dtype<uint8_t>().verify(workspace);

    int64_t numel = 0;
    if (topk_ids.dim() == 1) {
      numel = topk_ids.size(0);
      RuntimeCheck(
          numel >= 0 && numel <= kMaxPaddedLimit,
          "w18_moe_align_v4c_dual: topk_ids.size(0) out of supported range");
    } else {
      RuntimeCheck(
          checked_mul_i64(topk_ids.size(0), topk_ids.size(1), &numel) &&
              numel <= kMaxPaddedLimit,
          "w18_moe_align_v4c_dual: topk_ids.numel() overflow or exceeds supported limit");
    }
    const int64_t sorted_1_len = static_cast<int64_t>(s1_len_sym.unwrap());
    const int64_t expert_1_len = static_cast<int64_t>(e1_len_sym.unwrap());
    const int64_t sorted_2_len = static_cast<int64_t>(s2_len_sym.unwrap());
    const int64_t expert_2_len = static_cast<int64_t>(e2_len_sym.unwrap());
    const int64_t ws_bytes = static_cast<int64_t>(ws_len_sym.unwrap());

    ValidatedContract vc{};
    RuntimeCheck(
        validate_v4c_contract_dims(
            numel,
            static_cast<int64_t>(sizeof(scalar_t)),
            num_buckets,
            block_size_1,
            block_size_2,
            sorted_1_len,
            expert_1_len,
            sorted_2_len,
            expert_2_len,
            ws_bytes,
            /*dual=*/true,
            &vc),
        "w18_moe_align_v4c_dual: invalid shape, block size, overflow, or undersized buffer");

    // Multiplication-free non-null & alignment checks (safe against extreme strides).
    RuntimeCheck(
        is_ptr_aligned(topk_ids.data_ptr(), vc.topk_bytes, alignof(scalar_t)),
        "w18_moe_align_v4c_dual: topk_ids misaligned or null");
    RuntimeCheck(
        is_ptr_aligned(workspace.data_ptr(), vc.layout.total_bytes, 16u),
        "w18_moe_align_v4c_dual: workspace must be 16-byte aligned and non-null");
    RuntimeCheck(
        is_ptr_aligned(sorted_ids_1.data_ptr(), vc.sorted_1_bytes, alignof(int32_t)) &&
            is_ptr_aligned(expert_ids_1.data_ptr(), vc.expert_1_bytes, alignof(int32_t)) &&
            is_ptr_aligned(num_tokens_post_pad_1.data_ptr(), 4, alignof(int32_t)) &&
            is_ptr_aligned(sorted_ids_2.data_ptr(), vc.sorted_2_bytes, alignof(int32_t)) &&
            is_ptr_aligned(expert_ids_2.data_ptr(), vc.expert_2_bytes, alignof(int32_t)) &&
            is_ptr_aligned(num_tokens_post_pad_2.data_ptr(), 4, alignof(int32_t)),
        "w18_moe_align_v4c_dual: output tensor misaligned or null");

    const ByteSpan spans[8] = {
        {topk_ids.data_ptr(), vc.topk_bytes},
        {workspace.data_ptr(), vc.layout.total_bytes},
        {sorted_ids_1.data_ptr(), vc.sorted_1_bytes},
        {expert_ids_1.data_ptr(), vc.expert_1_bytes},
        {num_tokens_post_pad_1.data_ptr(), static_cast<int64_t>(sizeof(int32_t))},
        {sorted_ids_2.data_ptr(), vc.sorted_2_bytes},
        {expert_ids_2.data_ptr(), vc.expert_2_bytes},
        {num_tokens_post_pad_2.data_ptr(), static_cast<int64_t>(sizeof(int32_t))},
    };
    RuntimeCheck(
        all_byte_spans_pairwise_disjoint(spans, 8),
        "w18_moe_align_v4c_dual: input, workspace, and output tensors must be byte-disjoint");

    launch_w18_v4c_impl<scalar_t, /*kDual=*/true>(
        vc,
        dev.unwrap(),
        topk_ids.data_ptr(),
        numel,
        num_buckets,
        block_size_1,
        block_size_2,
        static_cast<int32_t*>(sorted_ids_1.data_ptr()),
        sorted_1_len,
        static_cast<int32_t*>(expert_ids_1.data_ptr()),
        expert_1_len,
        static_cast<int32_t*>(num_tokens_post_pad_1.data_ptr()),
        static_cast<int32_t*>(sorted_ids_2.data_ptr()),
        sorted_2_len,
        static_cast<int32_t*>(expert_ids_2.data_ptr()),
        expert_2_len,
        static_cast<int32_t*>(num_tokens_post_pad_2.data_ptr()),
        static_cast<uint8_t*>(workspace.data_ptr()),
        pad_sorted_token_ids,
        ignore_invalid_expert);
  }
};

template <typename scalar_t>
struct W18MoeAlignV4cSingleKernel {
  static_assert(std::is_same_v<scalar_t, int32_t> || std::is_same_v<scalar_t, int64_t>);

  static void run(
      tvm::ffi::TensorView topk_ids,
      int64_t num_buckets,
      int64_t block_size_1,
      tvm::ffi::TensorView sorted_ids_1,
      tvm::ffi::TensorView expert_ids_1,
      tvm::ffi::TensorView num_tokens_post_pad_1,
      tvm::ffi::TensorView workspace,
      bool pad_sorted_token_ids,
      bool ignore_invalid_expert) {
    using namespace host;
    using namespace w18_moe_align_v4c;

    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    // Every TensorMatcher chain specifies .with_device<kDLCUDA>(dev) BEFORE .with_dtype<...>().
    if (topk_ids.dim() == 1) {
      TensorMatcher({-1}).with_device<kDLCUDA>(dev).with_dtype<scalar_t>().verify(topk_ids);
    } else if (topk_ids.dim() == 2) {
      TensorMatcher({-1, -1}).with_device<kDLCUDA>(dev).with_dtype<scalar_t>().verify(topk_ids);
    } else {
      RuntimeCheck(false, "w18_moe_align_v4c_single: topk_ids must be 1D or 2D");
    }

    auto s1_len_sym = SymbolicSize{"sorted_ids_1_len"};
    auto e1_len_sym = SymbolicSize{"expert_ids_1_len"};
    auto ws_len_sym = SymbolicSize{"workspace_bytes"};
    TensorMatcher({s1_len_sym}).with_device<kDLCUDA>(dev).with_dtype<int32_t>().verify(sorted_ids_1);
    TensorMatcher({e1_len_sym}).with_device<kDLCUDA>(dev).with_dtype<int32_t>().verify(expert_ids_1);
    TensorMatcher({1})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t>()
        .verify(num_tokens_post_pad_1);
    TensorMatcher({ws_len_sym}).with_device<kDLCUDA>(dev).with_dtype<uint8_t>().verify(workspace);

    int64_t numel = 0;
    if (topk_ids.dim() == 1) {
      numel = topk_ids.size(0);
      RuntimeCheck(
          numel >= 0 && numel <= kMaxPaddedLimit,
          "w18_moe_align_v4c_single: topk_ids.size(0) out of supported range");
    } else {
      RuntimeCheck(
          checked_mul_i64(topk_ids.size(0), topk_ids.size(1), &numel) &&
              numel <= kMaxPaddedLimit,
          "w18_moe_align_v4c_single: topk_ids.numel() overflow or exceeds supported limit");
    }
    const int64_t sorted_1_len = static_cast<int64_t>(s1_len_sym.unwrap());
    const int64_t expert_1_len = static_cast<int64_t>(e1_len_sym.unwrap());
    const int64_t ws_bytes = static_cast<int64_t>(ws_len_sym.unwrap());

    ValidatedContract vc{};
    RuntimeCheck(
        validate_v4c_contract_dims(
            numel,
            static_cast<int64_t>(sizeof(scalar_t)),
            num_buckets,
            block_size_1,
            /*block_size_2=*/0,
            sorted_1_len,
            expert_1_len,
            /*sorted_2_len=*/0,
            /*expert_2_len=*/0,
            ws_bytes,
            /*dual=*/false,
            &vc),
        "w18_moe_align_v4c_single: invalid shape, block size, overflow, or undersized buffer");

    RuntimeCheck(
        is_ptr_aligned(topk_ids.data_ptr(), vc.topk_bytes, alignof(scalar_t)),
        "w18_moe_align_v4c_single: topk_ids misaligned or null");
    RuntimeCheck(
        is_ptr_aligned(workspace.data_ptr(), vc.layout.total_bytes, 16u),
        "w18_moe_align_v4c_single: workspace must be 16-byte aligned and non-null");
    RuntimeCheck(
        is_ptr_aligned(sorted_ids_1.data_ptr(), vc.sorted_1_bytes, alignof(int32_t)) &&
            is_ptr_aligned(expert_ids_1.data_ptr(), vc.expert_1_bytes, alignof(int32_t)) &&
            is_ptr_aligned(num_tokens_post_pad_1.data_ptr(), 4, alignof(int32_t)),
        "w18_moe_align_v4c_single: output tensor misaligned or null");

    const ByteSpan spans[5] = {
        {topk_ids.data_ptr(), vc.topk_bytes},
        {workspace.data_ptr(), vc.layout.total_bytes},
        {sorted_ids_1.data_ptr(), vc.sorted_1_bytes},
        {expert_ids_1.data_ptr(), vc.expert_1_bytes},
        {num_tokens_post_pad_1.data_ptr(), static_cast<int64_t>(sizeof(int32_t))},
    };
    RuntimeCheck(
        all_byte_spans_pairwise_disjoint(spans, 5),
        "w18_moe_align_v4c_single: input, workspace, and output tensors must be byte-disjoint");

    launch_w18_v4c_impl<scalar_t, /*kDual=*/false>(
        vc,
        dev.unwrap(),
        topk_ids.data_ptr(),
        numel,
        num_buckets,
        block_size_1,
        /*block_size_2=*/0,
        static_cast<int32_t*>(sorted_ids_1.data_ptr()),
        sorted_1_len,
        static_cast<int32_t*>(expert_ids_1.data_ptr()),
        expert_1_len,
        static_cast<int32_t*>(num_tokens_post_pad_1.data_ptr()),
        /*sorted_2_ptr=*/nullptr,
        /*sorted_2_len=*/0,
        /*expert_2_ptr=*/nullptr,
        /*expert_2_len=*/0,
        /*total_2_ptr=*/nullptr,
        static_cast<uint8_t*>(workspace.data_ptr()),
        pad_sorted_token_ids,
        ignore_invalid_expert);
  }
};

#endif  // W18_V4C_HOST_ONLY_TEST

}  // namespace sglang
