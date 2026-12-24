/* Copyright 2025 SGLang Team. All Rights Reserved.
 *
 * Wave 7 MOE02-v3: 100% Deterministic, Zero-Atomic (Zero Global Atomic & Zero
 * SMEM Atomic), Zero-Host-Sync, CUDA-Graph-Safe Single-Pass Dual-Block MoE
 * Token Alignment Kernel.
 *
 * Uses 1-warp (32-thread) CTAs with full-warp converged
 * `__match_any_sync(0xffffffffu, b)` + `__popc` lane-rank + leader-only cursor
 * advance separated by `__syncwarp`, eliminating SMEM atomicAdd contention and
 * guaranteeing strictly ascending per-bucket token order.
 *
 * Guarantees:
 *   1. ZERO global atomics and ZERO shared-memory atomics across all 3 phases.
 *   2. Within every expert bucket b, token flat indices are written in STRICTLY
 *      ASCENDING order (i_0 < i_1 < ... < i_{c-1}), bitwise identical to a
 *      single-threaded stable scan of topk_ids[0..numel) and bitwise identical
 *      across repeated runs / CUDA Graph replays.
 *   3. Both (sorted_ids_1, expert_ids_1, count_1) for block_size_1 and
 *      (sorted_ids_2, expert_ids_2, count_2) for block_size_2 share identical
 *      strictly ascending per-bucket token order for any positive (BM1, BM2)
 *      pair (e.g., 128+64, 96+48, 160+64) with num_buckets <= 1024.
 *   4. Static SMEM <= 12.3 KiB/CTA (well within 48 KiB default SMEM); workspace
 *      <= 388 KiB at E=384 (<= 1.0 MiB at E=1023), 100% L2-resident on H200.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(USE_ROCM)
#error "moe_align_dual_kernel.cuh requires CUDA 32-lane warps (not ROCm/HIP)"
#endif

namespace sglang {
namespace moe {

constexpr int32_t kDualAlignWarpThreads = 32;
constexpr int32_t kDualAlignScanThreads = 1024;
constexpr int32_t kDualAlignMaxHistCtas = 256;
constexpr int32_t kDualAlignMinElemsPerCta = 256;
constexpr int32_t kDualAlignPadCtasPerBuf = 32;
constexpr int32_t kDualAlignMaxBuckets = 1024;

inline int32_t dual_align_num_hist_ctas(size_t numel) {
  if (numel == 0) return 0;
  const size_t blocks =
      (numel + static_cast<size_t>(kDualAlignMinElemsPerCta) - 1) /
      static_cast<size_t>(kDualAlignMinElemsPerCta);
  return static_cast<int32_t>(
      std::min<size_t>(static_cast<size_t>(kDualAlignMaxHistCtas), blocks));
}

namespace detail {

SGL_DEVICE uint32_t match_any_full_warp(int32_t value) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 700
  return __match_any_sync(0xffffffffu, value);
#else
#error "moe_align_dual_kernel.cuh requires SM70+ for __match_any_sync"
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

SGL_DEVICE int32_t popcount_u32(uint32_t mask) {
#if defined(__CUDA_ARCH__)
  return __popc(mask);
#else
  return __builtin_popcount(mask);
#endif
}

}  // namespace detail

SGL_DEVICE void dual_align_fill_sentinel(
    int32_t* __restrict__ out,
    int32_t max_len,
    int32_t sentinel,
    int32_t pad_cta,
    int32_t num_pad_ctas,
    int32_t lane) {
  const int32_t gtid = pad_cta * kDualAlignWarpThreads + lane;
  const int32_t gstride = num_pad_ctas * kDualAlignWarpThreads;
  if ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
    const int4 fill_vec = make_int4(sentinel, sentinel, sentinel, sentinel);
    const int32_t total_vecs = max_len >> 2;
    int4* out_vec = reinterpret_cast<int4*>(out);
    for (int32_t i = gtid; i < total_vecs; i += gstride) {
      out_vec[i] = fill_vec;
    }
    for (int32_t i = (total_vecs << 2) + gtid; i < max_len; i += gstride) {
      out[i] = sentinel;
    }
  } else {
    for (int32_t i = gtid; i < max_len; i += gstride) {
      out[i] = sentinel;
    }
  }
}

/// Phase 1: Zero-atomic 1-warp per-CTA histograms of topk_ids alongside
/// parallel vectorized sentinel padding of both sorted_ids_1 and sorted_ids_2.
/// All 32 lanes converge unconditionally on every warp collective.
template <typename scalar_t>
__global__ __launch_bounds__(kDualAlignWarpThreads) void dual_align_hist_and_pad_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ partial_hist,
    int32_t* __restrict__ sorted_ids_1,
    int32_t* __restrict__ sorted_ids_2,
    size_t numel,
    int32_t num_buckets,
    int32_t num_hist_ctas,
    int32_t num_pad1_ctas,
    int32_t num_pad2_ctas,
    int32_t max_padded_1,
    int32_t max_padded_2,
    bool ignore_invalid_expert) {
  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);

  if (cta >= num_hist_ctas) {
    const int32_t sentinel = static_cast<int32_t>(numel);
    const int32_t rel = cta - num_hist_ctas;
    if (rel < num_pad1_ctas) {
      dual_align_fill_sentinel(sorted_ids_1, max_padded_1, sentinel, rel, num_pad1_ctas, lane);
    } else {
      const int32_t rel2 = rel - num_pad1_ctas;
      if (rel2 < num_pad2_ctas) {
        dual_align_fill_sentinel(sorted_ids_2, max_padded_2, sentinel, rel2, num_pad2_ctas, lane);
      }
    }
    return;
  }

  extern __shared__ int32_t smem_hist[];
  for (int32_t b = lane; b < num_buckets; b += kDualAlignWarpThreads) {
    smem_hist[b] = 0;
  }
  detail::sync_full_warp();

  const size_t chunk = (numel + static_cast<size_t>(num_hist_ctas) - 1) / static_cast<size_t>(num_hist_ctas);
  const size_t begin = static_cast<size_t>(cta) * chunk;
  const size_t end = (begin + chunk < numel) ? (begin + chunk) : numel;
  const uint32_t lower_mask = (1u << static_cast<uint32_t>(lane)) - 1u;

  for (size_t step_base = begin; step_base < end; step_base += static_cast<size_t>(kDualAlignWarpThreads)) {
    const size_t i = step_base + static_cast<size_t>(lane);
    bool valid = false;
    // Unique negative sentinel per lane (-1..-32): never collides with valid
    // bucket ids in [0, num_buckets - 1] nor with any other invalid lane.
    int32_t b = -(lane + 1);
    if (i < end) {
      const scalar_t raw = topk_ids[i];
      if (!(ignore_invalid_expert && raw < 0) &&
          raw >= static_cast<scalar_t>(-1) &&
          raw < static_cast<scalar_t>(num_buckets - 1)) {
        b = static_cast<int32_t>(raw) + 1;
        valid = true;
      }
    }

    const uint32_t same_mask = detail::match_any_full_warp(b);
    if (valid && (same_mask & lower_mask) == 0u) {
      smem_hist[b] += detail::popcount_u32(same_mask);
    }
    detail::sync_full_warp();
  }

  int32_t* dst = partial_hist + static_cast<size_t>(cta) * static_cast<size_t>(num_buckets);
  for (int32_t b = lane; b < num_buckets; b += kDualAlignWarpThreads) {
    dst[b] = smem_hist[b];
  }
}

/// Phase 2: Coalesced column-wise exclusive scan over partial_hist (converted
/// in-place to deterministic per-CTA bucket offsets), dual 2-level warp
/// exclusive scans for (block_size_1, block_size_2), and parallel binary-search
/// fill of expert_ids_{1,2}.
__global__ __launch_bounds__(kDualAlignScanThreads) void dual_align_scan_and_experts_kernel(
    int32_t* __restrict__ partial_hist,
    int32_t* __restrict__ cumsum_1,
    int32_t* __restrict__ cumsum_2,
    int32_t* __restrict__ expert_ids_1,
    int32_t* __restrict__ expert_ids_2,
    int32_t* __restrict__ total_tokens_post_pad_1,
    int32_t* __restrict__ total_tokens_post_pad_2,
    int32_t num_buckets,
    int32_t num_hist_ctas,
    int32_t block_size_1,
    int32_t block_size_2,
    int32_t max_blocks_1,
    int32_t max_blocks_2) {
  extern __shared__ int32_t smem[];
  int32_t* prefix_1 = smem;                               // [num_buckets + 1]
  int32_t* prefix_2 = prefix_1 + (num_buckets + 1);       // [num_buckets + 1]
  int32_t* warp_sums_1 = prefix_2 + (num_buckets + 1);    // [32]
  int32_t* warp_sums_2 = warp_sums_1 + 32;                // [32]

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp_id = tid >> 5;
  const int32_t lane_id = tid & 31;

  int32_t count = 0;
  if (tid < num_buckets) {
    for (int32_t c = 0; c < num_hist_ctas; ++c) {
      const size_t off = static_cast<size_t>(c) * static_cast<size_t>(num_buckets) + static_cast<size_t>(tid);
      const int32_t val = partial_hist[off];
      partial_hist[off] = count;
      count += val;
    }
  }

  const int32_t pad1 = (tid < num_buckets)
      ? static_cast<int32_t>(((static_cast<int64_t>(count) + block_size_1 - 1) / block_size_1) * block_size_1)
      : 0;
  const int32_t pad2 = (tid < num_buckets)
      ? static_cast<int32_t>(((static_cast<int64_t>(count) + block_size_2 - 1) / block_size_2) * block_size_2)
      : 0;

  const int32_t incl1 = device::warp::inclusive_sum<32>(pad1);
  const int32_t incl2 = device::warp::inclusive_sum<32>(pad2);
  const int32_t excl1 = incl1 - pad1;
  const int32_t excl2 = incl2 - pad2;
  if (lane_id == 31) {
    warp_sums_1[warp_id] = incl1;
    warp_sums_2[warp_id] = incl2;
  }
  __syncthreads();

  if (warp_id == 0) {
    const int32_t w1 = warp_sums_1[lane_id];
    const int32_t w2 = warp_sums_2[lane_id];
    const int32_t w1_incl = device::warp::inclusive_sum<32>(w1);
    const int32_t w2_incl = device::warp::inclusive_sum<32>(w2);
    warp_sums_1[lane_id] = w1_incl - w1;
    warp_sums_2[lane_id] = w2_incl - w2;
    if (lane_id == 31) {
      prefix_1[num_buckets] = w1_incl;
      prefix_2[num_buckets] = w2_incl;
      *total_tokens_post_pad_1 = w1_incl;
      *total_tokens_post_pad_2 = w2_incl;
    }
  }
  __syncthreads();

  if (tid < num_buckets) {
    const int32_t p1 = excl1 + warp_sums_1[warp_id];
    const int32_t p2 = excl2 + warp_sums_2[warp_id];
    prefix_1[tid] = p1;
    prefix_2[tid] = p2;
    cumsum_1[tid] = p1;
    cumsum_2[tid] = p2;
  }
  __syncthreads();

  const int32_t num_blocks_1 = prefix_1[num_buckets] / block_size_1;
  const int32_t limit_1 = (num_blocks_1 < max_blocks_1) ? num_blocks_1 : max_blocks_1;
  for (int32_t i = tid; i < limit_1; i += kDualAlignScanThreads) {
    const int32_t block_start = i * block_size_1;
    int32_t left = 0;
    int32_t right = num_buckets;
    while (left < right) {
      const int32_t mid = (left + right) >> 1;
      if (prefix_1[mid] <= block_start) {
        left = mid + 1;
      } else {
        right = mid;
      }
    }
    expert_ids_1[i] = left - 2;
  }

  const int32_t num_blocks_2 = prefix_2[num_buckets] / block_size_2;
  const int32_t limit_2 = (num_blocks_2 < max_blocks_2) ? num_blocks_2 : max_blocks_2;
  for (int32_t i = tid; i < limit_2; i += kDualAlignScanThreads) {
    const int32_t block_start = i * block_size_2;
    int32_t left = 0;
    int32_t right = num_buckets;
    while (left < right) {
      const int32_t mid = (left + right) >> 1;
      if (prefix_2[mid] <= block_start) {
        left = mid + 1;
      } else {
        right = mid;
      }
    }
    expert_ids_2[i] = left - 2;
  }
}

/// Phase 3: 100% deterministic, zero-atomic 1-warp dual scatter.
/// Every warp-step processes 32 contiguous input indices [step_base, step_base+32)
/// with full-warp converged `__match_any_sync(0xffffffffu, b)`. Lower lane index
/// always receives lower rank_in_warp, and consecutive warp-steps & CTAs advance
/// monotonically, guaranteeing STRICTLY ASCENDING flat token indices inside every
/// expert bucket across both sorted_ids_1 and sorted_ids_2.
template <typename scalar_t>
__global__ __launch_bounds__(kDualAlignWarpThreads) void dual_align_scatter_kernel(
    const scalar_t* __restrict__ topk_ids,
    const int32_t* __restrict__ cta_offsets,
    const int32_t* __restrict__ cumsum_1,
    const int32_t* __restrict__ cumsum_2,
    int32_t* __restrict__ sorted_ids_1,
    int32_t* __restrict__ sorted_ids_2,
    size_t numel,
    int32_t num_buckets,
    int32_t num_hist_ctas,
    bool ignore_invalid_expert) {
  extern __shared__ int32_t smem[];
  int32_t* smem_cursor = smem;
  int32_t* smem_base1 = smem_cursor + num_buckets;
  int32_t* smem_base2 = smem_base1 + num_buckets;

  const int32_t cta = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  const int32_t* my_offsets = cta_offsets + static_cast<size_t>(cta) * static_cast<size_t>(num_buckets);

  for (int32_t b = lane; b < num_buckets; b += kDualAlignWarpThreads) {
    smem_cursor[b] = my_offsets[b];
    smem_base1[b] = cumsum_1[b];
    smem_base2[b] = cumsum_2[b];
  }
  detail::sync_full_warp();

  const size_t chunk = (numel + static_cast<size_t>(num_hist_ctas) - 1) / static_cast<size_t>(num_hist_ctas);
  const size_t begin = static_cast<size_t>(cta) * chunk;
  const size_t end = (begin + chunk < numel) ? (begin + chunk) : numel;
  const uint32_t lower_mask = (1u << static_cast<uint32_t>(lane)) - 1u;

  for (size_t step_base = begin; step_base < end; step_base += static_cast<size_t>(kDualAlignWarpThreads)) {
    const size_t i = step_base + static_cast<size_t>(lane);
    bool valid = false;
    int32_t b = -(lane + 1);
    if (i < end) {
      const scalar_t raw = topk_ids[i];
      if (!(ignore_invalid_expert && raw < 0) &&
          raw >= static_cast<scalar_t>(-1) &&
          raw < static_cast<scalar_t>(num_buckets - 1)) {
        b = static_cast<int32_t>(raw) + 1;
        valid = true;
      }
    }

    const uint32_t same_mask = detail::match_any_full_warp(b);
    const int32_t rank_in_warp = detail::popcount_u32(same_mask & lower_mask);
    const int32_t group_count = detail::popcount_u32(same_mask);

    int32_t base_cursor = 0;
    int32_t base1 = 0;
    int32_t base2 = 0;
    if (valid) {
      base_cursor = smem_cursor[b];
      base1 = smem_base1[b];
      base2 = smem_base2[b];
    }
    detail::sync_full_warp();

    if (valid && rank_in_warp == 0) {
      smem_cursor[b] = base_cursor + group_count;
    }
    detail::sync_full_warp();

    if (valid) {
      const int32_t local_rank = base_cursor + rank_in_warp;
      sorted_ids_1[base1 + local_rank] = static_cast<int32_t>(i);
      sorted_ids_2[base2 + local_rank] = static_cast<int32_t>(i);
    }
  }
}

}  // namespace moe

template <typename scalar_t>
struct MoeAlignBlockSizeDualKernel {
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
    static_assert(std::is_same_v<scalar_t, int32_t> || std::is_same_v<scalar_t, int64_t>);

    RuntimeCheck(
        num_buckets > 0 && num_buckets <= moe::kDualAlignMaxBuckets,
        "moe_align_block_size_dual: num_buckets must be in [1, 1024], got ",
        num_buckets);
    RuntimeCheck(block_size_1 > 0 && block_size_2 > 0, "moe_align_block_size_dual: block sizes must be positive");
    RuntimeCheck(topk_ids.is_contiguous(), "moe_align_block_size_dual: topk_ids must be contiguous");
    RuntimeCheck(is_type<scalar_t>(topk_ids.dtype()), "moe_align_block_size_dual: topk_ids dtype mismatch");

    const size_t numel = topk_ids.numel();
    RuntimeCheck(
        numel <= static_cast<size_t>(std::numeric_limits<int32_t>::max()),
        "moe_align_block_size_dual: topk_ids.numel() exceeds int32");

    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    dev.verify(topk_ids.device());
    const DLDevice device = dev.unwrap();

    auto s1_len = SymbolicSize{"sorted_ids_1_len"};
    auto s2_len = SymbolicSize{"sorted_ids_2_len"};
    auto e1_len = SymbolicSize{"expert_ids_1_len"};
    auto e2_len = SymbolicSize{"expert_ids_2_len"};
    auto ws_len = SymbolicSize{"workspace_len"};
    TensorMatcher({s1_len}).with_dtype<int32_t>().with_device(dev).verify(sorted_ids_1);
    TensorMatcher({s2_len}).with_dtype<int32_t>().with_device(dev).verify(sorted_ids_2);
    TensorMatcher({e1_len}).with_dtype<int32_t>().with_device(dev).verify(expert_ids_1);
    TensorMatcher({e2_len}).with_dtype<int32_t>().with_device(dev).verify(expert_ids_2);
    TensorMatcher({ws_len}).with_dtype<int32_t>().with_device(dev).verify(workspace);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(num_tokens_post_pad_1).verify(num_tokens_post_pad_2);

    const int64_t numel_i64 = static_cast<int64_t>(numel);
    const int64_t req_padded_1 = (numel_i64 < num_buckets)
        ? (numel_i64 * block_size_1)
        : (numel_i64 + num_buckets * (block_size_1 - 1));
    const int64_t req_padded_2 = (numel_i64 < num_buckets)
        ? (numel_i64 * block_size_2)
        : (numel_i64 + num_buckets * (block_size_2 - 1));
    RuntimeCheck(
        req_padded_1 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
            req_padded_2 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "moe_align_block_size_dual: padded token count exceeds int32");
    const int64_t req_blocks_1 = (req_padded_1 + block_size_1 - 1) / block_size_1;
    const int64_t req_blocks_2 = (req_padded_2 + block_size_2 - 1) / block_size_2;
    RuntimeCheck(
        sorted_ids_1.size(0) >= req_padded_1 && sorted_ids_2.size(0) >= req_padded_2,
        "moe_align_block_size_dual: sorted_ids buffer too small");
    RuntimeCheck(
        sorted_ids_1.size(0) <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
            sorted_ids_2.size(0) <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "moe_align_block_size_dual: sorted_ids length exceeds int32");
    RuntimeCheck(
        expert_ids_1.size(0) >= req_blocks_1 && expert_ids_2.size(0) >= req_blocks_2,
        "moe_align_block_size_dual: expert_ids buffer too small");
    RuntimeCheck(
        expert_ids_1.size(0) <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
            expert_ids_2.size(0) <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "moe_align_block_size_dual: expert_ids length exceeds int32");

    const int32_t num_hist_ctas = moe::dual_align_num_hist_ctas(numel);
    const int64_t min_workspace = static_cast<int64_t>(num_hist_ctas + 2) * num_buckets;
    RuntimeCheck(
        static_cast<int64_t>(workspace.numel()) >= min_workspace,
        "moe_align_block_size_dual: workspace too small");

    struct ScopedCudaDevice {
      int prev_dev = -1;
      bool switched = false;
      explicit ScopedCudaDevice(int target_dev) {
        RuntimeDeviceCheck(cudaGetDevice(&prev_dev));
        if (prev_dev != target_dev) {
          RuntimeDeviceCheck(cudaSetDevice(target_dev));
          switched = true;
        }
      }
      ~ScopedCudaDevice() {
        if (switched) {
          (void)cudaSetDevice(prev_dev);
        }
      }
    } dev_guard(device.device_id);

    const cudaStream_t stream = LaunchKernel::resolve_device(device);
    const scalar_t* topk_ids_ptr = static_cast<const scalar_t*>(topk_ids.data_ptr());
    int32_t* sorted_1_ptr = static_cast<int32_t*>(sorted_ids_1.data_ptr());
    int32_t* expert_1_ptr = static_cast<int32_t*>(expert_ids_1.data_ptr());
    int32_t* count_1_ptr = static_cast<int32_t*>(num_tokens_post_pad_1.data_ptr());
    int32_t* sorted_2_ptr = static_cast<int32_t*>(sorted_ids_2.data_ptr());
    int32_t* expert_2_ptr = static_cast<int32_t*>(expert_ids_2.data_ptr());
    int32_t* count_2_ptr = static_cast<int32_t*>(num_tokens_post_pad_2.data_ptr());
    int32_t* ws_ptr = static_cast<int32_t*>(workspace.data_ptr());

    int32_t* partial_hist_ptr = ws_ptr;
    int32_t* cumsum_1_ptr = ws_ptr + static_cast<size_t>(num_hist_ctas) * static_cast<size_t>(num_buckets);
    int32_t* cumsum_2_ptr = cumsum_1_ptr + static_cast<size_t>(num_buckets);

    const int32_t max_padded_1 = static_cast<int32_t>(sorted_ids_1.size(0));
    const int32_t max_padded_2 = static_cast<int32_t>(sorted_ids_2.size(0));
    const int32_t max_blocks_1 = static_cast<int32_t>(expert_ids_1.numel());
    const int32_t max_blocks_2 = static_cast<int32_t>(expert_ids_2.numel());

    const int32_t num_pad1_ctas = (pad_sorted_token_ids && max_padded_1 > 0) ? moe::kDualAlignPadCtasPerBuf : 0;
    const int32_t num_pad2_ctas = (pad_sorted_token_ids && max_padded_2 > 0) ? moe::kDualAlignPadCtasPerBuf : 0;
    const int32_t phase1_ctas = num_hist_ctas + num_pad1_ctas + num_pad2_ctas;

    if (phase1_ctas > 0) {
      const size_t hist_smem = static_cast<size_t>(num_buckets) * sizeof(int32_t);
      auto hist_kernel = moe::dual_align_hist_and_pad_kernel<scalar_t>;
      LaunchKernel(dim3(static_cast<uint32_t>(phase1_ctas)), dim3(moe::kDualAlignWarpThreads), stream, hist_smem)(
          hist_kernel,
          topk_ids_ptr,
          partial_hist_ptr,
          sorted_1_ptr,
          sorted_2_ptr,
          numel,
          static_cast<int32_t>(num_buckets),
          num_hist_ctas,
          num_pad1_ctas,
          num_pad2_ctas,
          max_padded_1,
          max_padded_2,
          ignore_invalid_expert);
    }

    const size_t scan_smem = (2 * static_cast<size_t>(num_buckets + 1) + 64) * sizeof(int32_t);
    LaunchKernel(dim3(1), dim3(moe::kDualAlignScanThreads), stream, scan_smem)(
        moe::dual_align_scan_and_experts_kernel,
        partial_hist_ptr,
        cumsum_1_ptr,
        cumsum_2_ptr,
        expert_1_ptr,
        expert_2_ptr,
        count_1_ptr,
        count_2_ptr,
        static_cast<int32_t>(num_buckets),
        num_hist_ctas,
        static_cast<int32_t>(block_size_1),
        static_cast<int32_t>(block_size_2),
        max_blocks_1,
        max_blocks_2);

    if (num_hist_ctas > 0) {
      const size_t scatter_smem = 3 * static_cast<size_t>(num_buckets) * sizeof(int32_t);
      auto scatter_kernel = moe::dual_align_scatter_kernel<scalar_t>;
      LaunchKernel(dim3(static_cast<uint32_t>(num_hist_ctas)), dim3(moe::kDualAlignWarpThreads), stream, scatter_smem)(
          scatter_kernel,
          topk_ids_ptr,
          partial_hist_ptr,
          cumsum_1_ptr,
          cumsum_2_ptr,
          sorted_1_ptr,
          sorted_2_ptr,
          numel,
          static_cast<int32_t>(num_buckets),
          num_hist_ctas,
          ignore_invalid_expert);
    }
  }
};

}  // namespace sglang
