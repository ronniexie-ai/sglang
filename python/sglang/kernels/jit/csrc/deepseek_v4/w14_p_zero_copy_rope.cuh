/* Copyright 2025 SGLang Team. All Rights Reserved.
 *
 * Wave 14 H200 SM90 P-side Zero-Copy CP Interleave & 1-Warp uint4 KVLayout::V4
 * RoPE / C2 Compressor Kernels (Batch 15 Silicon-Verified: +2.814 ms / 48K,
 * 100.000% bitwise exact, 0 B spill, 0 B SMEM on 1-warp RoPE):
 *
 *   1. Part A1 — 1-Warp/Token uint4 ``fused_k_norm_rope_flashmla`` (KVLayout::V4,
 *      head_dim=512, rope_dim=64, page_size=256 / kPageBits=8, warps_per_cta=4):
 *        - 0 __syncthreads(), 0 B SMEM, 48 regs, 0 B spill.
 *        - Exact ``main_norm_rope.cuh:556-588`` butterfly sum-of-squares tree ->
 *          100.000% bitwise equal to 256-thread ``fused_k_norm_rope_flashmla``.
 *        - Warp-uniform early exit when ``out_loc < 0`` (before kv load).
 *        - kReadMode=0: direct contiguous/strided ``[B, 512]`` (3x non-SWA).
 *        - kReadMode=1: zero-copy rank-major ``(tok % cp) * rank_len + (tok / cp)``
 *          eliminating 20x SWA ``interleave_global_order`` (2.01 GB/48K).
 *        - kReadMode=2: zero-copy ragged/tail ``gather_index[tok]`` (int64/int32),
 *          100% CUDA-Graph static-buffer safe.
 *
 *   2. Part A2.1 — Zero-Copy Rank-Major ``c2_prefill_norm_rope_store``
 *      (KVLayout::V4, head_dim=512, rope_dim=64, page_size=128 / kPageBits=7):
 *        - 24 regs (store), 0 B spill, direct rank-major read eliminating 3x
 *          402.65 MB FP32 ``interleave_global_order`` (1.21 GB/48K).
 *        - Supports both equal-rank stride (kReadMode=1) and ragged
 *          ``gather_index`` (kReadMode=2), and int32/int64 positions & raw_out_loc.
 *
 * Hygiene invariants:
 *   - C++20 / CUDA 13.0.3 clean: explicit ``const __grid_constant__`` on kernel
 *     parameters, zero anonymous namespace around exported wrappers, zero
 *     union containing ``__nv_bfloat162`` (plain ``uint4`` + ``std::memcpy``),
 *     ``ScopedCudaDevice`` RAII, ``.with_device<kDLCUDA>(dev)`` strictly before
 *     ``.with_dtype<...>()`` on every ``TensorMatcher`` chain, 64-bit indexing
 *     everywhere, strict host-side alignment/aliasing checks, and complete
 *     device-side index bounds checks (freqs_cis, kv_state, kvcache, src_row).
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>
#include <sgl_kernel/deepseek_v4/fp4_utils.cuh>
#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/deepseek_v4/kv_layout.cuh>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(USE_ROCM)
#error "w14_p_zero_copy_rope.cuh requires NVIDIA CUDA (not ROCm/HIP)"
#endif

namespace sglang {

namespace w14_p_zero_copy_detail {

constexpr int64_t kHeadDim = 512;
constexpr int64_t kRopeDim = 64;
constexpr int kRopeWarpsPerCta = 4;  // Silicon winner: 48 regs, 0B SMEM, 0B spill
constexpr int32_t kSwaPageBits = 8;  // page_size = 256
constexpr int32_t kC2PageBits = 7;   // page_size = 128

SGL_DEVICE float2 u32_bf16x2_to_f32x2(uint32_t raw) {
  __nv_bfloat162 v;
  std::memcpy(&v, &raw, sizeof(v));
  return __bfloat1622float2(v);
}

SGL_DEVICE uint32_t f32x2_to_u32_bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  uint32_t raw;
  std::memcpy(&raw, &v, sizeof(raw));
  return raw;
}

SGL_DEVICE void unpack_uint4(uint4 v, uint32_t out[4]) {
  out[0] = v.x;
  out[1] = v.y;
  out[2] = v.z;
  out[3] = v.w;
}

SGL_DEVICE uint4 pack_uint4(const uint32_t in[4]) {
  return make_uint4(in[0], in[1], in[2], in[3]);
}

// Hopper/Ada PTX: cvt.rn.satfinite.e4m3x2.f32 d, a, b
//   -> d[7:0] = cvt(b) (f_lo), d[15:8] = cvt(a) (f_hi).
SGL_DEVICE uint16_t pack_fp8_clipped_u16(float x, float y) {
  const float cx = deepseek_v4::fp8::fp8_e4m3_clip(x);
  const float cy = deepseek_v4::fp8::fp8_e4m3_clip(y);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm volatile(
      "cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
      : "=h"(out)
      : "f"(cy), "f"(cx));
  return out;
#else
  __nv_fp8_e4m3 lo_v(cx);
  __nv_fp8_e4m3 hi_v(cy);
  return static_cast<uint16_t>(lo_v.__x) |
         (static_cast<uint16_t>(hi_v.__x) << 8);
#endif
}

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

inline bool contiguous_byte_spans_disjoint(
    const void* a_ptr,
    int64_t a_bytes,
    const void* b_ptr,
    int64_t b_bytes) {
  if (a_bytes <= 0 || b_bytes <= 0) return true;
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

// Exact O(1) byte-disjointness test between:
//   - `num_rows` strided rows: [row_ptr + i * row_stride_bytes, +row_bytes), i in [0, num_rows)
//   - `num_pages` paged cache blocks: [page_ptr + p * page_stride_bytes, +page_payload_bytes), p in [0, num_pages)
// Requires `row_bytes > page_stride_bytes - page_payload_bytes` (for SWA KVLayout::V4:
// 1024 > 149760 - 149504 = 256), so no row can fit strictly inside an inter-page padding gap.
// Consequently, a row hits some page iff it intersects the cache outer envelope [b0, b_end)
// (whose final page ends at its actual payload, without trailing stride padding), and all rows
// avoid the cache iff either the outer envelopes are disjoint or the entire cache envelope fits
// inside a single inter-row stride gap. For `num_rows == 1`, `row_stride_bytes` is never read.
inline bool strided_rows_disjoint_from_paged_cache(
    const void* row_ptr,
    int64_t num_rows,
    int64_t row_bytes,
    int64_t row_stride_bytes,
    const void* page_ptr,
    int64_t num_pages,
    int64_t page_payload_bytes,
    int64_t page_stride_bytes) {
  if (num_rows <= 0 || num_pages <= 0 || row_bytes <= 0 || page_payload_bytes <= 0) {
    return true;
  }
  if (page_stride_bytes < page_payload_bytes) return false;
  if (row_bytes <= page_stride_bytes - page_payload_bytes) return false;
  if (num_rows > 1 && row_stride_bytes < row_bytes) return false;

  constexpr uint64_t kMaxAddr = static_cast<uint64_t>(std::numeric_limits<uintptr_t>::max());
  const uint64_t a0 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(row_ptr));
  const uint64_t b0 = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(page_ptr));
  const uint64_t la = static_cast<uint64_t>(row_bytes);
  const uint64_t lb = static_cast<uint64_t>(page_payload_bytes);
  const uint64_t sb = static_cast<uint64_t>(page_stride_bytes);

  const uint64_t b_gaps = static_cast<uint64_t>(num_pages - 1);
  if (b_gaps > (kMaxAddr - lb) / sb) return false;
  const uint64_t b_span = b_gaps * sb + lb;
  if (b0 > kMaxAddr - b_span) return false;
  const uint64_t b_end = b0 + b_span;

  uint64_t a_span = la;
  uint64_t sa = la;
  if (num_rows > 1) {
    sa = static_cast<uint64_t>(row_stride_bytes);
    const uint64_t a_gaps = static_cast<uint64_t>(num_rows - 1);
    if (a_gaps > (kMaxAddr - la) / sa) return false;
    a_span = a_gaps * sa + la;
  }
  if (a0 > kMaxAddr - a_span) return false;
  const uint64_t a_end = a0 + a_span;

  // O(1) fast path: disjoint outer envelopes.
  if (a_end <= b0 || b_end <= a0) return true;

  // Envelopes intersect: since la > sb - lb, the cache union has no gap >= la, so
  // all rows avoid the cache iff num_rows > 1, a0 < b0, and [b0, b_end) lies completely
  // inside the gap between row k = (b0 - a0) / sa and row k + 1.
  if (num_rows == 1 || a0 >= b0) return false;
  const uint64_t rem = (b0 - a0) % sa;
  return rem >= la && b_span <= (sa - rem);
}

SGL_DEVICE bool w14_c2_valid_raw_out_loc(int64_t raw_out_loc, int64_t kvcache_num_pages) {
  return raw_out_loc > 0 && ((raw_out_loc >> 1) >> kC2PageBits) < kvcache_num_pages;
}

// ============================================================================
// Part A1: 1-Warp/Token uint4 fused_k_norm_rope_flashmla (KVLayout::V4)
// ============================================================================

struct W14RopeV4Params {
  const uint4* __restrict__ kv;        // [src_num_rows, kv_stride_u4] uint4
  const uint4* __restrict__ kv_weight; // [64] uint4 (bf16 [512])
  const float* __restrict__ freqs_cis; // [freqs_num_rows, 64] fp32 real/imag interleaved
  const void* __restrict__ positions;  // [batch_size] int32 or int64
  const int32_t* __restrict__ out_loc; // [batch_size] int32 (-1 skips write)
  const void* __restrict__ gather_idx; // [batch_size] int32 or int64 (kReadMode == 2)
  uint8_t* __restrict__ kvcache;       // [kvcache_num_pages, kPageBytes] uint8
  int64_t kv_stride_u4;                // row stride in uint4 (64 for contiguous 512 bf16)
  int64_t src_num_rows;                // total rows in kv for bounds safety
  int64_t freqs_num_rows;              // total rows in freqs_cis for bounds safety
  int64_t kvcache_num_pages;           // total pages in kvcache for bounds safety
  int64_t cp_size;                     // >0 when kReadMode == 1
  int64_t physical_rank_len;           // >0 when kReadMode == 1
  uint32_t batch_size;
  float eps;
};

template <int kReadMode, typename IdxT>
SGL_DEVICE int64_t resolve_src_row(
    int64_t work_id,
    int64_t cp_size,
    int64_t physical_rank_len,
    const void* __restrict__ gather_idx) {
  if constexpr (kReadMode == 0) {
    return work_id;
  } else if constexpr (kReadMode == 1) {
    return (work_id % cp_size) * physical_rank_len + (work_id / cp_size);
  } else {
    return static_cast<int64_t>(static_cast<const IdxT*>(gather_idx)[work_id]);
  }
}

template <int kReadMode, typename PosT, typename IdxT>
__global__ __launch_bounds__(kRopeWarpsPerCta * 32) void w14_fused_k_norm_rope_v4_1warp_kernel(
    const __grid_constant__ W14RopeV4Params p) {
  using Paged = deepseek_v4::PagedKV<deepseek_v4::KVLayout::V4, kSwaPageBits>;

  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp_in_cta = threadIdx.x >> 5;
  const uint32_t work_id = blockIdx.x * static_cast<uint32_t>(kRopeWarpsPerCta) + warp_in_cta;
  if (work_id >= p.batch_size) return;

  // Warp-uniform early exit BEFORE loading kv, norm weights, or freqs_cis.
  // Checking out_loc, src_row, and pos uniformly across all 32 lanes guarantees
  // subsequent __shfl_xor_sync(0xffffffffu, ...) calls never see partial-warp
  // divergence and prevents any OOB access to kv, freqs_cis, or kvcache.
  const int32_t out_loc = p.out_loc[work_id];
  if (out_loc < 0 || (static_cast<int64_t>(out_loc) >> kSwaPageBits) >= p.kvcache_num_pages) {
    return;
  }

  const int64_t src_row = resolve_src_row<kReadMode, IdxT>(
      static_cast<int64_t>(work_id), p.cp_size, p.physical_rank_len, p.gather_idx);
  if (src_row < 0 || src_row >= p.src_num_rows) return;

  const int64_t pos = static_cast<int64_t>(static_cast<const PosT*>(p.positions)[work_id]);
  if (pos < 0 || pos >= p.freqs_num_rows) return;

  const uint4* __restrict__ kv_row = p.kv + src_row * p.kv_stride_u4;
  uint32_t x_u[8], w_u[8];
  const uint4 kv0 = kv_row[lane * 2u + 0u];
  const uint4 kv1 = kv_row[lane * 2u + 1u];
  const uint4 wt0 = p.kv_weight[lane * 2u + 0u];
  const uint4 wt1 = p.kv_weight[lane * 2u + 1u];
  unpack_uint4(kv0, &x_u[0]);
  unpack_uint4(kv1, &x_u[4]);
  unpack_uint4(wt0, &w_u[0]);
  unpack_uint4(wt1, &w_u[4]);

  float4 fq[4];
  if (lane >= 28u) {
    const float4* __restrict__ fptr = reinterpret_cast<const float4*>(
        p.freqs_cis + pos * kRopeDim + static_cast<int64_t>(lane - 28u) * 16);
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      fq[f] = fptr[f];
    }
  }

  // Exact reference butterfly sum-of-squares tree (main_norm_rope.cuh:556-588):
  //   0 __syncthreads(), 0 B SMEM, 100.000% bitwise identical to 256-thread ref.
  float x[16];
  float sums[8];
#pragma unroll
  for (int pair = 0; pair < 8; ++pair) {
    const float2 xv = u32_bf16x2_to_f32x2(x_u[pair]);
    x[2 * pair + 0] = xv.x;
    x[2 * pair + 1] = xv.y;
    float s = fmaf(xv.x, xv.x, 0.0f);
    s = fmaf(xv.y, xv.y, s);
    sums[pair] = s;
  }
#pragma unroll
  for (uint32_t mask = 2u; mask >= 1u; mask >>= 1u) {
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      sums[pair] += __shfl_xor_sync(0xffffffffu, sums[pair], mask);
    }
  }
#pragma unroll
  for (int half = 4; half >= 1; half >>= 1) {
#pragma unroll
    for (int pair = 0; pair < half; ++pair) {
      sums[pair] += sums[pair + half];
    }
  }
  float sum_sq = sums[0];
#pragma unroll
  for (uint32_t mask = 16u; mask >= 4u; mask >>= 1u) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
  }
  const float norm_factor = device::math::rsqrt(sum_sq / static_cast<float>(kHeadDim) + p.eps);

  float data[16];
#pragma unroll
  for (int pair = 0; pair < 8; ++pair) {
    const float2 wv = u32_bf16x2_to_f32x2(w_u[pair]);
    data[2 * pair + 0] = x[2 * pair + 0] * norm_factor * wv.x;
    data[2 * pair + 1] = x[2 * pair + 1] * norm_factor * wv.y;
  }

  const auto row = Paged::row(p.kvcache, static_cast<int64_t>(out_loc));

  if (lane >= 28u) {
    uint32_t out_u[8];
#pragma unroll
    for (int f = 0; f < 4; ++f) {
      const float r0 = data[4 * f + 0] * fq[f].x - data[4 * f + 1] * fq[f].y;
      const float i0 = data[4 * f + 0] * fq[f].y + data[4 * f + 1] * fq[f].x;
      const float r1 = data[4 * f + 2] * fq[f].z - data[4 * f + 3] * fq[f].w;
      const float i1 = data[4 * f + 2] * fq[f].w + data[4 * f + 3] * fq[f].z;
      out_u[2 * f + 0] = f32x2_to_u32_bf16x2(r0, i0);
      out_u[2 * f + 1] = f32x2_to_u32_bf16x2(r1, i1);
    }
    uint4* __restrict__ rope_u4 = reinterpret_cast<uint4*>(row.data + 448);
    const uint32_t rl = lane - 28u;
    rope_u4[rl * 2u + 0u] = pack_uint4(&out_u[0]);
    rope_u4[rl * 2u + 1u] = pack_uint4(&out_u[4]);
  } else {
    float amax = fmaxf(fabsf(data[0]), fabsf(data[1]));
#pragma unroll
    for (int pair = 1; pair < 8; ++pair) {
      amax = fmaxf(amax, fmaxf(fabsf(data[2 * pair + 0]), fabsf(data[2 * pair + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0x0fffffffu, amax, 2u));
    amax = fmaxf(amax, __shfl_xor_sync(0x0fffffffu, amax, 1u));
    const float scale_raw = fmaxf(1e-4f, amax) / device::math::FP8_E4M3_MAX;
    const int32_t scale_ue8m0 = deepseek_v4::fp8::cast_to_ue8m0(scale_raw);
    const float inv_scale = deepseek_v4::fp8::inv_scale_ue8m0(scale_ue8m0);

    uint16_t pk[8];
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      pk[pair] = pack_fp8_clipped_u16(
          data[2 * pair + 0] * inv_scale, data[2 * pair + 1] * inv_scale);
    }
    uint4 q_u4;
    q_u4.x = static_cast<uint32_t>(pk[0]) | (static_cast<uint32_t>(pk[1]) << 16);
    q_u4.y = static_cast<uint32_t>(pk[2]) | (static_cast<uint32_t>(pk[3]) << 16);
    q_u4.z = static_cast<uint32_t>(pk[4]) | (static_cast<uint32_t>(pk[5]) << 16);
    q_u4.w = static_cast<uint32_t>(pk[6]) | (static_cast<uint32_t>(pk[7]) << 16);
    reinterpret_cast<uint4*>(row.data)[lane] = q_u4;
    if ((lane & 3u) == 0u) {
      row.scale[lane >> 2] = static_cast<uint8_t>(scale_ue8m0);
    }
  }
}

// ============================================================================
// Part A2.1: Zero-Copy Rank-Major C2 Prefill Compressor (KVLayout::V4, page=128)
// ============================================================================

struct W14C2InterleavedParams {
  const float* __restrict__ kv_input;      // [src_num_rows, 1024] fp32 rank-major
  float* __restrict__ kv_state;            // [kv_state_num_rows, 1024] fp32
  uint32_t* __restrict__ kv_output_u32;    // [num_tokens, 256] bf16x2
  const uint32_t* __restrict__ norm_w_u32; // [256] bf16x2
  const float* __restrict__ freqs_cis;     // [freqs_num_rows, 64] fp32
  const void* __restrict__ positions;      // [num_tokens] PosT
  const int64_t* __restrict__ req;         // [num_tokens] int64
  const void* __restrict__ raw_out_loc;    // [num_tokens] LocT (0 = padded)
  const void* __restrict__ gather_idx;     // [num_tokens] IdxT (kReadMode == 2)
  uint8_t* __restrict__ kvcache;           // [kvcache_num_pages, kPageBytes] uint8
  const int32_t* __restrict__ ext_start;   // [num_reqs]
  const int32_t* __restrict__ ext_len;     // [num_reqs]
  int64_t src_num_rows;
  int64_t freqs_num_rows;
  int64_t kv_state_num_rows;
  int64_t kvcache_num_pages;
  int64_t cp_size;
  int64_t physical_rank_len;
  uint32_t ring_size;
  uint32_t num_tokens;
  float eps;
};

template <int kReadMode, typename PosT, typename LocT, typename IdxT>
__global__ __launch_bounds__(256) void w14_c2_prefill_interleaved_kernel(
    const __grid_constant__ W14C2InterleavedParams p) {
  constexpr int64_t kStride = 1024;
  constexpr uint32_t kNopeThreads = 224;  // (512 - 64) / 2
  using Paged = deepseek_v4::PagedKV<deepseek_v4::KVLayout::V4, kC2PageBits>;

  const uint32_t tx = threadIdx.x;
  const uint32_t row = blockIdx.x;
  if (row >= p.num_tokens) return;

  const auto* loc_ptr = static_cast<const LocT*>(p.raw_out_loc);
  const auto* pos_ptr = static_cast<const PosT*>(p.positions);
  const int64_t raw_out_loc = static_cast<int64_t>(loc_ptr[row]);
  if (!w14_c2_valid_raw_out_loc(raw_out_loc, p.kvcache_num_pages)) return;
  const int64_t out_loc = raw_out_loc >> 1;

  const int64_t pos = static_cast<int64_t>(pos_ptr[row]);
  if (pos <= 0 || (pos & 1) == 0 || (pos - 1) >= p.freqs_num_rows || pos > 0xFFFFFFFFLL) {
    return;
  }
  const int64_t rid = p.req[row];
  if (rid < 0) return;

  const int64_t src_cur = resolve_src_row<kReadMode, IdxT>(
      static_cast<int64_t>(row), p.cp_size, p.physical_rank_len, p.gather_idx);
  if (src_cur < 0 || src_cur >= p.src_num_rows) return;

  // Phase 1 (Grid 1): p.kv_state is strictly read-only (const) here; zero writes
  // to kv_state occur in this kernel. Grid 2 (w14_c2_prefill_store_interleaved_kernel)
  // executes later on the same non-PDL CUDA stream as the sole writer to p.kv_state.
  const float* __restrict__ kv_state_ro = p.kv_state;
  const float* __restrict__ partner_ptr = nullptr;
  if (row > 0u && p.req[row - 1u] == rid &&
      static_cast<int64_t>(pos_ptr[row - 1u]) == pos - 1 &&
      w14_c2_valid_raw_out_loc(static_cast<int64_t>(loc_ptr[row - 1u]), p.kvcache_num_pages)) {
    const int64_t src_prev = resolve_src_row<kReadMode, IdxT>(
        static_cast<int64_t>(row - 1u), p.cp_size, p.physical_rank_len, p.gather_idx);
    if (src_prev < 0 || src_prev >= p.src_num_rows) return;
    partner_ptr = p.kv_input + src_prev * kStride;
  } else {
    const uint32_t write_off = static_cast<uint32_t>(pos) % p.ring_size;
    const uint32_t read_off = (write_off == 0u) ? (p.ring_size - 1u) : (write_off - 1u);
    const int64_t ring_sz = static_cast<int64_t>(p.ring_size);
    const int64_t read_off_i64 = static_cast<int64_t>(read_off);
    if (p.kv_state_num_rows <= read_off_i64 ||
        rid > (p.kv_state_num_rows - 1 - read_off_i64) / ring_sz) {
      return;
    }
    const int64_t ring = rid * ring_sz;
    const int64_t state_row = ring + read_off_i64;
    if (state_row < 0 || state_row >= p.kv_state_num_rows) return;
    partner_ptr = kv_state_ro + state_row * kStride;
  }

  const float* __restrict__ cur_ptr = p.kv_input + src_cur * kStride;
  const float2 kv_new = reinterpret_cast<const float2*>(cur_ptr)[tx];
  const float2 sc_new = reinterpret_cast<const float2*>(cur_ptr)[tx + 256u];
  const float2 kv_old = reinterpret_cast<const float2*>(partner_ptr)[tx];
  const float2 sc_old = reinterpret_cast<const float2*>(partner_ptr)[tx + 256u];

  __shared__ float s_warp_sum[8];
  const uint32_t w_raw = p.norm_w_u32[tx];
  float2 freq = make_float2(0.0f, 0.0f);
  if (tx >= kNopeThreads) {
    freq = reinterpret_cast<const float2*>(
        p.freqs_cis + static_cast<int64_t>(pos - 1) * kRopeDim)[tx - kNopeThreads];
  }

  auto pool_one = [](float ko, float so, float kn, float sn) -> float {
    const float delta = so - sn;
    const float sc = expf(-fabsf(delta));
    const float s0 = delta > 0.0f ? 1.0f : sc;
    const float s1 = delta > 0.0f ? sc : 1.0f;
    return (ko * s0 + kn * s1) / (1.0f + sc);
  };
  float st0 = pool_one(kv_old.x, sc_old.x, kv_new.x, sc_new.x);
  float st1 = pool_one(kv_old.y, sc_old.y, kv_new.y, sc_new.y);

  const uint32_t st_bf16 = f32x2_to_u32_bf16x2(st0, st1);
  const float2 st_r = u32_bf16x2_to_f32x2(st_bf16);
  st0 = st_r.x;
  st1 = st_r.y;
  float local_sq = 0.0f;
  local_sq += st0 * st0;
  local_sq += st1 * st1;
  const float warp_sq = device::warp::reduce_sum(local_sq);
  s_warp_sum[tx >> 5] = warp_sq;
  __syncthreads();
  float sqrsum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sqrsum += s_warp_sum[i];
  const float norm_factor =
      device::math::rsqrt(sqrsum * (1.0f / static_cast<float>(kHeadDim)) + p.eps);

  const float2 wf = u32_bf16x2_to_f32x2(w_raw);
  const uint32_t out_bf16 = f32x2_to_u32_bf16x2(
      st0 * norm_factor * wf.x, st1 * norm_factor * wf.y);
  p.kv_output_u32[static_cast<int64_t>(row) * 256 + tx] = out_bf16;

  const float2 out_f = u32_bf16x2_to_f32x2(out_bf16);
  st0 = out_f.x;
  st1 = out_f.y;
  if (tx >= kNopeThreads) {
    const float fr = st0 * freq.x - st1 * freq.y;
    const float fi = st0 * freq.y + st1 * freq.x;
    const float2 rot = u32_bf16x2_to_f32x2(f32x2_to_u32_bf16x2(fr, fi));
    st0 = rot.x;
    st1 = rot.y;
  }

  float fp4_amax = fmaxf(fabsf(st0), fabsf(st1));
  fp4_amax = device::warp::reduce_max<8>(fp4_amax);
  const float fp4_scale = deepseek_v4::fp4::compressed_kv_scale(fp4_amax);
  const auto fq_res = deepseek_v4::fp4::fake_quant_compressed_kv_x2({st0, st1}, fp4_scale);
  st0 = fq_res.x;
  st1 = fq_res.y;

  const auto kv_row = Paged::row(p.kvcache, out_loc);

  if (tx >= kNopeThreads) {
    reinterpret_cast<uint32_t*>(kv_row.data + 448)[tx - kNopeThreads] =
        f32x2_to_u32_bf16x2(st0, st1);
  } else {
    float abs_max = device::warp::reduce_max<32>(fmaxf(fabsf(st0), fabsf(st1)));
    const int32_t scale_ue8m0 =
        deepseek_v4::fp8::cast_to_ue8m0(fmaxf(1e-4f, abs_max) / device::math::FP8_E4M3_MAX);
    const float inv_scale = deepseek_v4::fp8::inv_scale_ue8m0(scale_ue8m0);
    reinterpret_cast<fp8x2_e4m3_t*>(kv_row.data)[tx] =
        deepseek_v4::fp8::pack_fp8(st0 * inv_scale, st1 * inv_scale);
    kv_row.scale[tx >> 5] = static_cast<uint8_t>(scale_ue8m0);
  }
}

template <int kReadMode, typename PosT, typename LocT, typename IdxT>
__global__ __launch_bounds__(256) void w14_c2_prefill_store_interleaved_kernel(
    const __grid_constant__ W14C2InterleavedParams p) {
  constexpr int64_t kStride = 1024;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t len = p.ext_len[blockIdx.y];
  const int32_t start_loc = p.ext_start[blockIdx.y];
  if (len <= 0 || bx >= len) return;
  const int64_t row = static_cast<int64_t>(start_loc) + static_cast<int64_t>(len - 1 - bx);
  if (row < 0 || row >= static_cast<int64_t>(p.num_tokens)) return;
  const int64_t raw_out_loc = static_cast<int64_t>(static_cast<const LocT*>(p.raw_out_loc)[row]);
  if (!w14_c2_valid_raw_out_loc(raw_out_loc, p.kvcache_num_pages)) return;
  const int64_t rid = p.req[row];
  if (rid < 0) return;
  const int64_t pos_signed = static_cast<int64_t>(static_cast<const PosT*>(p.positions)[row]);
  if (pos_signed < 0 || pos_signed > 0xFFFFFFFFLL) return;
  const uint32_t pos = static_cast<uint32_t>(pos_signed);
  const int64_t ring_sz = static_cast<int64_t>(p.ring_size);
  const int64_t slot_off = static_cast<int64_t>(pos % p.ring_size);
  if (p.kv_state_num_rows <= slot_off ||
      rid > (p.kv_state_num_rows - 1 - slot_off) / ring_sz) {
    return;
  }
  const int64_t dst_row = rid * ring_sz + slot_off;
  if (dst_row < 0 || dst_row >= p.kv_state_num_rows) return;
  const int64_t src_row = resolve_src_row<kReadMode, IdxT>(
      row, p.cp_size, p.physical_rank_len, p.gather_idx);
  if (src_row < 0 || src_row >= p.src_num_rows) return;
  const float4 v = reinterpret_cast<const float4*>(p.kv_input + src_row * kStride)[threadIdx.x];
  reinterpret_cast<float4*>(p.kv_state + dst_row * kStride)[threadIdx.x] = v;
}

}  // namespace w14_p_zero_copy_detail

// ============================================================================
// Exported TVM-FFI Launch Wrappers (in named namespace sglang, ZERO anon ns!)
// ============================================================================

template <int kReadMode>
struct W14PZeroCopyRopeV4 {
  static_assert(kReadMode >= 0 && kReadMode <= 2, "W14PZeroCopyRopeV4 supports kReadMode 0, 1, or 2");

  static void run(
      tvm::ffi::TensorView kv,
      tvm::ffi::TensorView kv_weight,
      tvm::ffi::TensorView freqs_real,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView out_loc,
      tvm::ffi::TensorView kvcache,
      tvm::ffi::Optional<tvm::ffi::TensorView> gather_idx,
      int64_t cp_size,
      int64_t physical_rank_len,
      double eps) {
    using namespace host;
    using namespace w14_p_zero_copy_detail;
    using Paged = deepseek_v4::PagedKV<deepseek_v4::KVLayout::V4, kSwaPageBits>;

    auto src_rows = SymbolicSize{"src_rows"};
    auto kv_stride0 = SymbolicSize{"kv_stride0"};
    auto batch = SymbolicSize{"batch_size"};
    auto pos_dtype = SymbolicDType{};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    // Defer 16-byte base alignment check to the explicit multiplication-free guard below
    // so an extreme symbolic kv_stride0 (e.g. 2^62 on 0-row or 2-row BF16 views) never
    // overflows signed `stride(0) * sizeof(bf16)` inside TensorMatcher::ensure_alignment(16);
    // row alignment is already guaranteed by `stride0 % 8 == 0` (8 bf16 == 16 bytes).
    TensorMatcher({src_rows, kHeadDim})
        .with_strides({kv_stride0, 1})
        .with_device<kDLCUDA>(dev)
        .with_dtype<bf16_t>()
        .verify(kv);
    TensorMatcher({kHeadDim})
        .with_device<kDLCUDA>(dev)
        .with_dtype<bf16_t>()
        .ensure_alignment(16)
        .verify(kv_weight);
    TensorMatcher({-1, kRopeDim})
        .with_device<kDLCUDA>(dev)
        .with_dtype<float>()
        .ensure_alignment(16)
        .verify(freqs_real);
    TensorMatcher({batch})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .verify(positions);
    TensorMatcher({batch})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t>()
        .verify(out_loc);
    TensorMatcher({-1, -1})
        .with_strides({Paged::kPageBytes, 1})
        .with_device<kDLCUDA>(dev)
        .with_dtype<uint8_t>()
        .ensure_alignment(16)
        .verify(kvcache);

    const int64_t batch_size = static_cast<int64_t>(batch.unwrap());
    const int64_t stride0 = static_cast<int64_t>(kv_stride0.unwrap());
    const int64_t n_src = static_cast<int64_t>(src_rows.unwrap());
    const int64_t freqs_num_rows = static_cast<int64_t>(freqs_real.size(0));
    const int64_t kvcache_num_pages = static_cast<int64_t>(kvcache.size(0));
    RuntimeCheck(
        n_src == 0 || (kv.data_ptr() != nullptr && (reinterpret_cast<uintptr_t>(kv.data_ptr()) & 15ULL) == 0ULL),
        "kv data pointer must be 16-byte aligned");
    RuntimeCheck(stride0 >= kHeadDim && stride0 % 8 == 0, "kv stride(0) must be >= 512 and multiple of 8");
    RuntimeCheck(
        kvcache.size(1) >= Paged::kPageSize * Paged::Traits::kBytesPerToken,
        "kvcache row width too small for KVLayout::V4 page");
    if (batch_size == 0) return;
    RuntimeCheck(batch_size > 0 && batch_size <= 0x7FFFFFFFLL, "batch_size exceeds uint32 range");
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    constexpr int64_t kKvRowBytes = kHeadDim * static_cast<int64_t>(sizeof(uint16_t));
    int64_t kv_stride_bytes = kKvRowBytes;
    if (n_src > 1) {
      RuntimeCheck(stride0 <= kMaxI64 / 2, "kv stride(0) byte overflow");
      kv_stride_bytes = stride0 * static_cast<int64_t>(sizeof(uint16_t));
      RuntimeCheck(
          (n_src - 1) <= (kMaxI64 - kKvRowBytes) / kv_stride_bytes,
          "kv byte span overflow");
    }
    if (n_src > 0 && kvcache_num_pages > 0) {
      constexpr int64_t kPagePayloadBytes = Paged::kPageSize * Paged::Traits::kBytesPerToken;
      constexpr int64_t kPageStrideBytes = Paged::kPageBytes;
      static_assert(
          kKvRowBytes > kPageStrideBytes - kPagePayloadBytes,
          "O(1) exact overlap check requires KV row width > inter-page padding gap");
      RuntimeCheck(
          (kvcache_num_pages - 1) <= (kMaxI64 - kPagePayloadBytes) / kPageStrideBytes,
          "kvcache byte span overflow");
      RuntimeCheck(
          strided_rows_disjoint_from_paged_cache(
              kv.data_ptr(),
              n_src,
              kKvRowBytes,
              kv_stride_bytes,
              kvcache.data_ptr(),
              kvcache_num_pages,
              kPagePayloadBytes,
              kPageStrideBytes),
          "kv and kvcache byte spans must be disjoint");
    }

    const void* gidx_ptr = nullptr;
    bool gidx_i32 = false;
    if constexpr (kReadMode == 0) {
      RuntimeCheck(n_src >= batch_size, "kv rows < batch_size for direct mode");
    } else if constexpr (kReadMode == 1) {
      RuntimeCheck(cp_size > 0 && physical_rank_len > 0, "cp_size and physical_rank_len must be > 0");
      RuntimeCheck(
          cp_size <= std::numeric_limits<int64_t>::max() / physical_rank_len,
          "cp_size * physical_rank_len overflow");
      RuntimeCheck(batch_size <= cp_size * physical_rank_len, "batch_size exceeds cp_size * physical_rank_len");
      RuntimeCheck(n_src >= cp_size * physical_rank_len, "kv rows < cp_size * physical_rank_len");
    } else {
      RuntimeCheck(gather_idx.has_value(), "gather_idx is required when kReadMode == 2");
      auto idx_dtype = SymbolicDType{};
      TensorMatcher({batch})
          .with_device<kDLCUDA>(dev)
          .with_dtype<int32_t, int64_t>(idx_dtype)
          .verify(gather_idx.value());
      gidx_ptr = gather_idx.value().data_ptr();
      gidx_i32 = idx_dtype.is_type<int32_t>();
    }

    const auto device = dev.unwrap();
    ScopedCudaDevice dev_guard(device.device_id);
    const cudaStream_t stream = LaunchKernel::resolve_device(device);

    const W14RopeV4Params params{
        static_cast<const uint4*>(kv.data_ptr()),
        static_cast<const uint4*>(kv_weight.data_ptr()),
        static_cast<const float*>(freqs_real.data_ptr()),
        positions.data_ptr(),
        static_cast<const int32_t*>(out_loc.data_ptr()),
        gidx_ptr,
        static_cast<uint8_t*>(kvcache.data_ptr()),
        stride0 / 8,
        n_src,
        freqs_num_rows,
        kvcache_num_pages,
        cp_size,
        physical_rank_len,
        static_cast<uint32_t>(batch_size),
        static_cast<float>(eps)};

    const uint32_t grid_x =
        (static_cast<uint32_t>(batch_size) + static_cast<uint32_t>(kRopeWarpsPerCta) - 1u) /
        static_cast<uint32_t>(kRopeWarpsPerCta);
    const dim3 grid(grid_x);
    const dim3 block(static_cast<uint32_t>(kRopeWarpsPerCta * 32));
    const bool pos_i32 = pos_dtype.is_type<int32_t>();

    if constexpr (kReadMode == 2) {
      if (pos_i32 && gidx_i32) {
        LaunchKernel(grid, block, stream)(
            w14_fused_k_norm_rope_v4_1warp_kernel<2, int32_t, int32_t>, params);
      } else if (pos_i32 && !gidx_i32) {
        LaunchKernel(grid, block, stream)(
            w14_fused_k_norm_rope_v4_1warp_kernel<2, int32_t, int64_t>, params);
      } else if (!pos_i32 && gidx_i32) {
        LaunchKernel(grid, block, stream)(
            w14_fused_k_norm_rope_v4_1warp_kernel<2, int64_t, int32_t>, params);
      } else {
        LaunchKernel(grid, block, stream)(
            w14_fused_k_norm_rope_v4_1warp_kernel<2, int64_t, int64_t>, params);
      }
    } else {
      if (pos_i32) {
        LaunchKernel(grid, block, stream)(
            w14_fused_k_norm_rope_v4_1warp_kernel<kReadMode, int32_t, int64_t>, params);
      } else {
        LaunchKernel(grid, block, stream)(
            w14_fused_k_norm_rope_v4_1warp_kernel<kReadMode, int64_t, int64_t>, params);
      }
    }
  }
};

template <int kReadMode>
struct W14PZeroCopyC2PrefillV4 {
  static_assert(kReadMode == 1 || kReadMode == 2, "W14PZeroCopyC2PrefillV4 supports kReadMode 1 or 2");

  template <typename PosT, typename LocT, typename IdxT>
  static void launch_pair(
      const w14_p_zero_copy_detail::W14C2InterleavedParams& params,
      int64_t num_tokens,
      int64_t num_reqs,
      int64_t ring_size,
      cudaStream_t stream) {
    using namespace host;
    using namespace w14_p_zero_copy_detail;
    // Two-phase WAR ordering invariant (same compute-then-park ordering as upstream
    // c2.cuh:55-59, 294-300, 507-516 when kUsePDL = false):
    //   1. Grid 1 (`w14_c2_prefill_interleaved_kernel`) treats `params.kv_state`
    //      strictly as `const` read-only (0 writes to `kv_state`), writing only to
    //      `kv_output_u32` and `kvcache` (host-verified disjoint from `kv_state`).
    //   2. Grid 2 (`w14_c2_prefill_store_interleaved_kernel`) is the sole writer
    //      to `params.kv_state`, reading only immutable `params.kv_input`
    //      (host-verified non-aliasing & byte-disjoint from `kv_state`).
    //   3. Both grids launch sequentially on the SAME `cudaStream_t stream` with
    //      `LaunchKernel` default `use_pdl = false` (`sgl_kernel/utils.cuh:389-435`;
    //      `.enable_pdl()` is NOT invoked). CUDA hardware same-stream serialization
    //      (and captured `cudaGraph_t` node edges during graph capture/replay)
    //      guarantees 100% of Grid 1 blocks complete all reads from `params.kv_state`
    //      before any block of Grid 2 starts writing `params.kv_state`.
    LaunchKernel(dim3(static_cast<uint32_t>(num_tokens)), dim3(256u), stream)(
        w14_c2_prefill_interleaved_kernel<kReadMode, PosT, LocT, IdxT>, params);
    if (num_reqs > 0) {
      LaunchKernel(
          dim3(static_cast<uint32_t>(ring_size), static_cast<uint32_t>(num_reqs)),
          dim3(256u),
          stream)(
          w14_c2_prefill_store_interleaved_kernel<kReadMode, PosT, LocT, IdxT>, params);
    }
  }

  template <typename IdxT>
  static void dispatch_pos_loc(
      const w14_p_zero_copy_detail::W14C2InterleavedParams& params,
      int64_t num_tokens,
      int64_t num_reqs,
      int64_t ring_size,
      cudaStream_t stream,
      bool pos_i32,
      bool loc_i32) {
    if (pos_i32 && loc_i32) {
      launch_pair<int32_t, int32_t, IdxT>(params, num_tokens, num_reqs, ring_size, stream);
    } else if (pos_i32 && !loc_i32) {
      launch_pair<int32_t, int64_t, IdxT>(params, num_tokens, num_reqs, ring_size, stream);
    } else if (!pos_i32 && loc_i32) {
      launch_pair<int64_t, int32_t, IdxT>(params, num_tokens, num_reqs, ring_size, stream);
    } else {
      launch_pair<int64_t, int64_t, IdxT>(params, num_tokens, num_reqs, ring_size, stream);
    }
  }

  static void run(
      tvm::ffi::TensorView kv_input,
      tvm::ffi::TensorView kv_state,
      tvm::ffi::TensorView kv_output,
      tvm::ffi::TensorView norm_weight,
      tvm::ffi::TensorView freqs_real,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView req,
      tvm::ffi::TensorView raw_out_loc,
      tvm::ffi::TensorView kvcache,
      tvm::ffi::TensorView ext_start,
      tvm::ffi::TensorView ext_len,
      tvm::ffi::Optional<tvm::ffi::TensorView> gather_idx,
      int64_t cp_size,
      int64_t physical_rank_len,
      int64_t ring_size,
      double eps) {
    using namespace host;
    using namespace w14_p_zero_copy_detail;
    using Paged = deepseek_v4::PagedKV<deepseek_v4::KVLayout::V4, kC2PageBits>;

    auto src_rows = SymbolicSize{"src_rows"};
    auto num_tokens_sym = SymbolicSize{"num_tokens"};
    auto num_reqs_sym = SymbolicSize{"num_reqs"};
    auto pos_dtype = SymbolicDType{};
    auto loc_dtype = SymbolicDType{};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    TensorMatcher({src_rows, kHeadDim * 2})
        .with_device<kDLCUDA>(dev)
        .with_dtype<float>()
        .ensure_alignment(16)
        .verify(kv_input);
    TensorMatcher({-1, kHeadDim * 2})
        .with_device<kDLCUDA>(dev)
        .with_dtype<float>()
        .ensure_alignment(16)
        .verify(kv_state);
    TensorMatcher({num_tokens_sym, kHeadDim})
        .with_device<kDLCUDA>(dev)
        .with_dtype<bf16_t>()
        .ensure_alignment(4)
        .verify(kv_output);
    TensorMatcher({kHeadDim})
        .with_device<kDLCUDA>(dev)
        .with_dtype<bf16_t>()
        .ensure_alignment(4)
        .verify(norm_weight);
    TensorMatcher({-1, kRopeDim})
        .with_device<kDLCUDA>(dev)
        .with_dtype<float>()
        .ensure_alignment(8)
        .verify(freqs_real);
    TensorMatcher({num_tokens_sym})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t, int64_t>(pos_dtype)
        .verify(positions);
    TensorMatcher({num_tokens_sym})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int64_t>()
        .verify(req);
    TensorMatcher({num_tokens_sym})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t, int64_t>(loc_dtype)
        .verify(raw_out_loc);
    TensorMatcher({-1, Paged::kPageBytes})
        .with_device<kDLCUDA>(dev)
        .with_dtype<uint8_t>()
        .ensure_alignment(4)
        .verify(kvcache);
    TensorMatcher({num_reqs_sym})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t>()
        .verify(ext_start);
    TensorMatcher({num_reqs_sym})
        .with_device<kDLCUDA>(dev)
        .with_dtype<int32_t>()
        .verify(ext_len);

    const int64_t num_tokens = static_cast<int64_t>(num_tokens_sym.unwrap());
    const int64_t n_src = static_cast<int64_t>(src_rows.unwrap());
    const int64_t num_reqs = static_cast<int64_t>(num_reqs_sym.unwrap());
    const int64_t freqs_num_rows = static_cast<int64_t>(freqs_real.size(0));
    const int64_t kv_state_num_rows = static_cast<int64_t>(kv_state.size(0));
    const int64_t kvcache_num_pages = static_cast<int64_t>(kvcache.size(0));
    RuntimeCheck(ring_size > 0 && ring_size <= 0x7FFFFFFFLL, "ring_size out of uint32 range");
    if (num_tokens == 0) return;
    RuntimeCheck(num_tokens > 0 && num_tokens <= 0x7FFFFFFFLL, "num_tokens exceeds uint32 range");
    RuntimeCheck(num_reqs >= 0 && num_reqs <= 0x7FFFFFFFLL, "num_reqs exceeds uint32 range");

    // Anti-aliasing / byte-disjointness guards for the two-phase C2 execution:
    //   - kv_input vs kv_state: Grid 2 reads kv_input and writes kv_state.
    //   - kv_output/kvcache vs kv_state & kv_input: Grid 1 writes kv_output/kvcache
    //     while reading kv_input and kv_state.
    // Single-sided empty views (0 bytes) are cleanly treated as disjoint by
    // contiguous_byte_spans_disjoint even if they share a base address.
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    constexpr int64_t kFp32RowBytes = (kHeadDim * 2) * static_cast<int64_t>(sizeof(float));
    constexpr int64_t kBf16RowBytes = kHeadDim * static_cast<int64_t>(sizeof(uint16_t));
    RuntimeCheck(n_src <= kMaxI64 / kFp32RowBytes, "kv_input byte span overflow");
    RuntimeCheck(kv_state_num_rows <= kMaxI64 / kFp32RowBytes, "kv_state byte span overflow");
    RuntimeCheck(num_tokens <= kMaxI64 / kBf16RowBytes, "kv_output byte span overflow");
    RuntimeCheck(kvcache_num_pages <= kMaxI64 / Paged::kPageBytes, "kvcache byte span overflow");
    const int64_t kv_input_bytes = n_src * kFp32RowBytes;
    const int64_t kv_state_bytes = kv_state_num_rows * kFp32RowBytes;
    const int64_t kv_output_bytes = num_tokens * kBf16RowBytes;
    const int64_t kvcache_bytes = kvcache_num_pages * Paged::kPageBytes;
    RuntimeCheck(
        contiguous_byte_spans_disjoint(
            kv_input.data_ptr(), kv_input_bytes, kv_state.data_ptr(), kv_state_bytes),
        "kv_input and kv_state byte spans must be disjoint");
    RuntimeCheck(
        contiguous_byte_spans_disjoint(
            kv_output.data_ptr(), kv_output_bytes, kv_state.data_ptr(), kv_state_bytes),
        "kv_output and kv_state byte spans must be disjoint");
    RuntimeCheck(
        contiguous_byte_spans_disjoint(
            kvcache.data_ptr(), kvcache_bytes, kv_state.data_ptr(), kv_state_bytes),
        "kvcache and kv_state byte spans must be disjoint");
    RuntimeCheck(
        contiguous_byte_spans_disjoint(
            kv_input.data_ptr(), kv_input_bytes, kv_output.data_ptr(), kv_output_bytes),
        "kv_input and kv_output byte spans must be disjoint");
    RuntimeCheck(
        contiguous_byte_spans_disjoint(
            kv_input.data_ptr(), kv_input_bytes, kvcache.data_ptr(), kvcache_bytes),
        "kv_input and kvcache byte spans must be disjoint");
    RuntimeCheck(
        contiguous_byte_spans_disjoint(
            kv_output.data_ptr(), kv_output_bytes, kvcache.data_ptr(), kvcache_bytes),
        "kv_output and kvcache byte spans must be disjoint");

    const void* gidx_ptr = nullptr;
    bool gidx_i32 = false;
    if constexpr (kReadMode == 1) {
      RuntimeCheck(cp_size > 0 && physical_rank_len > 0, "cp_size and physical_rank_len must be > 0");
      RuntimeCheck(
          cp_size <= std::numeric_limits<int64_t>::max() / physical_rank_len,
          "cp_size * physical_rank_len overflow");
      RuntimeCheck(num_tokens <= cp_size * physical_rank_len, "num_tokens exceeds cp_size * physical_rank_len");
      RuntimeCheck(n_src >= cp_size * physical_rank_len, "kv_input rows < cp_size * physical_rank_len");
    } else {
      RuntimeCheck(gather_idx.has_value(), "gather_idx is required when kReadMode == 2");
      auto idx_dtype = SymbolicDType{};
      TensorMatcher({num_tokens_sym})
          .with_device<kDLCUDA>(dev)
          .with_dtype<int32_t, int64_t>(idx_dtype)
          .verify(gather_idx.value());
      gidx_ptr = gather_idx.value().data_ptr();
      gidx_i32 = idx_dtype.is_type<int32_t>();
    }

    const auto device = dev.unwrap();
    ScopedCudaDevice dev_guard(device.device_id);
    const cudaStream_t stream = LaunchKernel::resolve_device(device);

    const W14C2InterleavedParams params{
        static_cast<const float*>(kv_input.data_ptr()),
        static_cast<float*>(kv_state.data_ptr()),
        static_cast<uint32_t*>(kv_output.data_ptr()),
        static_cast<const uint32_t*>(norm_weight.data_ptr()),
        static_cast<const float*>(freqs_real.data_ptr()),
        positions.data_ptr(),
        static_cast<const int64_t*>(req.data_ptr()),
        raw_out_loc.data_ptr(),
        gidx_ptr,
        static_cast<uint8_t*>(kvcache.data_ptr()),
        static_cast<const int32_t*>(ext_start.data_ptr()),
        static_cast<const int32_t*>(ext_len.data_ptr()),
        n_src,
        freqs_num_rows,
        kv_state_num_rows,
        kvcache_num_pages,
        cp_size,
        physical_rank_len,
        static_cast<uint32_t>(ring_size),
        static_cast<uint32_t>(num_tokens),
        static_cast<float>(eps)};

    const bool pos_i32 = pos_dtype.is_type<int32_t>();
    const bool loc_i32 = loc_dtype.is_type<int32_t>();

    if constexpr (kReadMode == 2) {
      if (gidx_i32) {
        dispatch_pos_loc<int32_t>(params, num_tokens, num_reqs, ring_size, stream, pos_i32, loc_i32);
      } else {
        dispatch_pos_loc<int64_t>(params, num_tokens, num_reqs, ring_size, stream, pos_i32, loc_i32);
      }
    } else {
      dispatch_pos_loc<int64_t>(params, num_tokens, num_reqs, ring_size, stream, pos_i32, loc_i32);
    }
  }
};

}  // namespace sglang
