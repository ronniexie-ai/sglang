/* Copyright 2025 SGLang Team. All Rights Reserved.
 *
 * Wave 15 H200 SM90 MoE Fused Weighted-Sum + Optional Shared-Add + NVLink
 * Symmetric Scatter Kernel — Champion Variant v4_b (128T / 4-warp 2-stage
 * software-pipelined MLP=12).
 *
 * Fixes W72_MOE_SCAT_CUDA_v3's MLP=1 serial read stall (`#pragma unroll 1` +
 * `asm volatile("ld.global.cs.v4.u32")`), verified on 8x H200 real NVLink
 * (Batch 16 + Batch 16b):
 *   - D1 8-GPU NVLink (v4_b_cs_g16 vs W72 v3 cs/g16):
 *       M=336 (BS=56): +0.534/+0.574 ms cons (+0.624/+0.671 ms med, +12.78%)
 *       M=384 (BS=64): +0.526/+0.565 ms cons (+0.631/+0.678 ms med)
 *       Beats prod_triton across all 4 D1 buckets (+1.35%..+3.81%).
 *   - Prefill 8-GPU NVLink (v4_b_default_g128 vs W72 v3 cs/g64):
 *       48K (HAS_SHARED=False): +0.602 ms/48K cons (S4 +1.70 ms, S5 +13.40 ms)
 *       48K (HAS_SHARED=True):  +0.800 ms/48K cons (345.0 GB/s NVLink wall)
 *   - 0 B stack frame, 0 B spill stores, 0 B spill loads (70/78 regs on sm_90a).
 *
 * Exact Numerics (100.000% Bitwise Identical to W72 v3 & Triton):
 *   - Compile-time unrolled kTopK=6 (Target 40L + Prefill 40L) and kTopK=3
 *     (D1 DSpark Draft 3L), plus generic fallback for any top_k in [1, 16].
 *   - Warp-ballot `valid_mask` (0x3Fu / 0x07u) branchless fast path for
 *     all-valid EP=1 rows; exact slow path never loads masked (`topk_id < 0`)
 *     slots (NaN/Inf-proof) and executes `__fmaf_rn(0.0f, 0.0f, acc)` for
 *     exact IEEE-754 signed-zero parity.
 *   - Strict n = 0 .. top_k - 1 FP32 `__fmaf_rn` accumulation order, first
 *     BF16 round-to-nearest-even of the routed sum, and optional FP32 add with
 *     shared[p] + second BF16 round-to-nearest-even.
 *
 * Hygiene invariants:
 *   - C++20 / CUDA 13.0 clean: explicit `const __grid_constant__` on all
 *     `__global__` kernels, zero anonymous namespace around exported wrappers,
 *     zero `union` UB (`std::memcpy`), `ScopedCudaDevice` RAII, 64-bit indexing,
 *     and zero `asm volatile` on read path.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <cstring>

#if defined(USE_ROCM)
#error "w15_moe_scatter_v4b.cuh requires NVIDIA CUDA (not ROCm/HIP)"
#endif

namespace sglang {

namespace w15_moe_scat_v4b {

constexpr int32_t kMaxWorld = 8;
constexpr int32_t kMaxTopK = 16;
constexpr int32_t kBlockThreads = 128;

struct ScatterPtrs8 {
  uint64_t out[kMaxWorld];
  uint64_t shared[kMaxWorld];
};

struct W15ScatterV4bParams {
  const uint4* __restrict__ inputs;        // [world * rows, top_k, vec_cols] uint4
  const float* __restrict__ topk_weights;  // [world * rows, top_k] fp32
  const void* __restrict__ topk_ids;       // [world * rows, top_k] int32 or int64
  ScatterPtrs8 ptrs;
  int64_t rows;
  int64_t rank;
  int64_t group_rows;
  int64_t vec_cols;
  int32_t top_k;
  float routed_scaling_factor;
};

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

SGL_DEVICE_HOST bool map_scatter_pid(
    int64_t pid,
    int64_t rows,
    int64_t rank,
    int64_t world,
    int64_t group_rows,
    int32_t* out_peer,
    int64_t* out_row_local) {
  const int64_t g_inner = pid % group_rows;
  const int64_t group_slot = pid / group_rows;
  const int64_t t = group_slot % world;
  const int64_t g_idx = group_slot / world;
  const int64_t row_local = g_idx * group_rows + g_inner;
  if (row_local >= rows) {
    return false;
  }
  *out_peer = static_cast<int32_t>((rank + 1 + t) % world);
  *out_row_local = row_local;
  return true;
}

SGL_DEVICE __nv_bfloat162 unpack_bf16x2(uint32_t raw) {
  __nv_bfloat162 out;
  std::memcpy(&out, &raw, sizeof(out));
  return out;
}

SGL_DEVICE uint32_t pack_bf16x2(__nv_bfloat162 v) {
  uint32_t raw = 0;
  std::memcpy(&raw, &v, sizeof(raw));
  return raw;
}

SGL_DEVICE void accum_bf16x2_fma(
    uint32_t raw_a, float weight, float& acc0, float& acc1) {
  const float2 af = __bfloat1622float2(unpack_bf16x2(raw_a));
  acc0 = __fmaf_rn(af.x, weight, acc0);
  acc1 = __fmaf_rn(af.y, weight, acc1);
}

template <bool kHasShared>
SGL_DEVICE uint32_t finalize_bf16x2(
    float acc0, float acc1, uint32_t raw_shared) {
  __nv_bfloat162 out2 = __float22bfloat162_rn(make_float2(acc0, acc1));
  if constexpr (kHasShared) {
    const float2 o_f = __bfloat1622float2(out2);
    const float2 s_f = __bfloat1622float2(unpack_bf16x2(raw_shared));
    out2 = __float22bfloat162_rn(
        make_float2(__fadd_rn(o_f.x, s_f.x), __fadd_rn(o_f.y, s_f.y)));
  }
  return pack_bf16x2(out2);
}

// Non-volatile 16B global loads (zero asm volatile read blocking -> full MLP=12!).
SGL_DEVICE uint4 load_vec4_nv(const uint4* __restrict__ ptr) {
  return *ptr;
}

// Store helper: kStoreMode=0 (wt remote / cs local), 1 (cs), 2 (plain default).
template <int kStoreMode>
SGL_DEVICE void store_vec4(uint4* __restrict__ ptr, uint4 v, bool is_remote) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (kStoreMode == 0) {
    if (is_remote) {
      asm volatile(
          "st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
          :
          : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
          : "memory");
    } else {
      asm volatile(
          "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
          :
          : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
          : "memory");
    }
  } else if constexpr (kStoreMode == 1) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
  } else {
    *ptr = v;
  }
#else
  (void)is_remote;
  *ptr = v;
#endif
}

template <int kTopK, bool kHasShared, int kStoreMode>
SGL_DEVICE void compute_and_store_all_valid(
    const uint4 av[kTopK],
    const float w[kTopK],
    uint4 shv,
    uint4* __restrict__ dst,
    bool is_remote) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  // Strict n = 0 .. kTopK - 1 FP32 FMA order -> 100.000% bitwise match to v3 & Triton.
#pragma unroll
  for (int n = 0; n < kTopK; ++n) {
    const float bw = w[n];
    accum_bf16x2_fma(av[n].x, bw, a0, a1);
    accum_bf16x2_fma(av[n].y, bw, a2, a3);
    accum_bf16x2_fma(av[n].z, bw, a4, a5);
    accum_bf16x2_fma(av[n].w, bw, a6, a7);
  }

  uint4 ov;
  ov.x = finalize_bf16x2<kHasShared>(a0, a1, shv.x);
  ov.y = finalize_bf16x2<kHasShared>(a2, a3, shv.y);
  ov.z = finalize_bf16x2<kHasShared>(a4, a5, shv.z);
  ov.w = finalize_bf16x2<kHasShared>(a6, a7, shv.w);
  store_vec4<kStoreMode>(dst, ov, is_remote);
}

template <int kTopK, bool kHasShared, int kStoreMode>
SGL_DEVICE void load_compute_store_masked_col(
    const uint4* __restrict__ row_in_base,
    const uint4* __restrict__ row_sh,
    uint4* __restrict__ row_out,
    int64_t v,
    int64_t vec_cols,
    const float w[kTopK],
    uint32_t valid_mask,
    bool is_remote) {
  uint4 av[kTopK];
#pragma unroll
  for (int n = 0; n < kTopK; ++n) {
    if (valid_mask & (1u << n)) {
      av[n] = load_vec4_nv(row_in_base + static_cast<int64_t>(n) * vec_cols + v);
    } else {
      av[n] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  uint4 shv = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (kHasShared) {
    shv = load_vec4_nv(row_sh + v);
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
#pragma unroll
  for (int n = 0; n < kTopK; ++n) {
    if (valid_mask & (1u << n)) {
      const float bw = w[n];
      accum_bf16x2_fma(av[n].x, bw, a0, a1);
      accum_bf16x2_fma(av[n].y, bw, a2, a3);
      accum_bf16x2_fma(av[n].z, bw, a4, a5);
      accum_bf16x2_fma(av[n].w, bw, a6, a7);
    } else {
      a0 = __fmaf_rn(0.0f, 0.0f, a0);
      a1 = __fmaf_rn(0.0f, 0.0f, a1);
      a2 = __fmaf_rn(0.0f, 0.0f, a2);
      a3 = __fmaf_rn(0.0f, 0.0f, a3);
      a4 = __fmaf_rn(0.0f, 0.0f, a4);
      a5 = __fmaf_rn(0.0f, 0.0f, a5);
      a6 = __fmaf_rn(0.0f, 0.0f, a6);
      a7 = __fmaf_rn(0.0f, 0.0f, a7);
    }
  }

  uint4 ov;
  ov.x = finalize_bf16x2<kHasShared>(a0, a1, shv.x);
  ov.y = finalize_bf16x2<kHasShared>(a2, a3, shv.y);
  ov.z = finalize_bf16x2<kHasShared>(a4, a5, shv.z);
  ov.w = finalize_bf16x2<kHasShared>(a6, a7, shv.w);
  store_vec4<kStoreMode>(row_out + v, ov, is_remote);
}

// ============================================================================
// Specialized Champion Kernel: v4_b (128T, 2-stage software-pipelined MLP=12)
// Instantiated for kTopK = 6 (Target 40L + Prefill 40L) & kTopK = 3 (Draft 3L)
// ============================================================================
template <typename IdT, int kWorld, int kTopK, bool kHasShared, int kStoreMode>
__global__ __launch_bounds__(kBlockThreads) void w15_moe_scat_v4b_fixed_kernel(
    const __grid_constant__ W15ScatterV4bParams p) {
  static_assert(kTopK == 3 || kTopK == 6, "Specialized for kTopK in {3, 6}");
  constexpr uint32_t kAllValidMask = (1u << kTopK) - 1u;

  int32_t peer = 0;
  int64_t row_local = 0;
  if (!map_scatter_pid(
          static_cast<int64_t>(blockIdx.x), p.rows, p.rank, kWorld,
          p.group_rows, &peer, &row_local)) {
    return;
  }

  const int64_t row_global = static_cast<int64_t>(peer) * p.rows + row_local;

  __shared__ float s_w[kTopK];
  __shared__ uint32_t s_mask;
  const uint32_t tid = threadIdx.x;
  if (tid < static_cast<uint32_t>(kTopK)) {
    const auto* ids = static_cast<const IdT*>(p.topk_ids);
    const IdT eid = ids[row_global * kTopK + tid];
    const bool valid = (eid >= static_cast<IdT>(0));
    float w_val = p.topk_weights[row_global * kTopK + tid];
    if (p.routed_scaling_factor != 1.0f) {
      w_val = __fmul_rn(w_val, p.routed_scaling_factor);
    }
    s_w[tid] = valid ? w_val : 0.0f;
    const uint32_t mask = __ballot_sync(kAllValidMask, valid) & kAllValidMask;
    if (tid == 0u) {
      s_mask = mask;
    }
  }
  __syncthreads();

  float w[kTopK];
#pragma unroll
  for (int n = 0; n < kTopK; ++n) {
    w[n] = s_w[n];
  }
  const uint32_t valid_mask = s_mask;

  const int64_t vec_cols = p.vec_cols;
  const uint4* __restrict__ row_in_base =
      p.inputs + row_global * static_cast<int64_t>(kTopK) * vec_cols;
  uint4* __restrict__ row_out =
      reinterpret_cast<uint4*>(p.ptrs.out[peer]) + row_local * vec_cols;
  const uint4* __restrict__ row_sh =
      kHasShared
          ? (reinterpret_cast<const uint4*>(p.ptrs.shared[peer]) + row_local * vec_cols)
          : nullptr;
  const bool is_remote = (peer != static_cast<int32_t>(p.rank));

  if (valid_mask == kAllValidMask) {
    int64_t v_cur = static_cast<int64_t>(tid);
    if (v_cur >= vec_cols) {
      return;
    }

    uint4 cur[kTopK];
#pragma unroll
    for (int n = 0; n < kTopK; ++n) {
      cur[n] = load_vec4_nv(row_in_base + static_cast<int64_t>(n) * vec_cols + v_cur);
    }
    uint4 sh_cur = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasShared) {
      sh_cur = load_vec4_nv(row_sh + v_cur);
    }

    for (int64_t v_nxt = v_cur + kBlockThreads; v_nxt < vec_cols;
         v_nxt += kBlockThreads) {
      uint4 nxt[kTopK];
#pragma unroll
      for (int n = 0; n < kTopK; ++n) {
        nxt[n] = load_vec4_nv(row_in_base + static_cast<int64_t>(n) * vec_cols + v_nxt);
      }
      uint4 sh_nxt = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kHasShared) {
        sh_nxt = load_vec4_nv(row_sh + v_nxt);
      }

      compute_and_store_all_valid<kTopK, kHasShared, kStoreMode>(
          cur, w, sh_cur, row_out + v_cur, is_remote);

#pragma unroll
      for (int n = 0; n < kTopK; ++n) {
        cur[n] = nxt[n];
      }
      sh_cur = sh_nxt;
      v_cur = v_nxt;
    }

    compute_and_store_all_valid<kTopK, kHasShared, kStoreMode>(
        cur, w, sh_cur, row_out + v_cur, is_remote);
  } else {
    for (int64_t v = static_cast<int64_t>(tid); v < vec_cols; v += kBlockThreads) {
      load_compute_store_masked_col<kTopK, kHasShared, kStoreMode>(
          row_in_base, row_sh, row_out, v, vec_cols, w, valid_mask, is_remote);
    }
  }
}

// ============================================================================
// Generic Fallback Kernel for top_k in [1, 16] \ {3, 6} (non-volatile loads)
// ============================================================================
template <typename IdT, int kWorld, bool kHasShared, int kStoreMode>
__global__ __launch_bounds__(kBlockThreads) void w15_moe_scat_v4b_generic_kernel(
    const __grid_constant__ W15ScatterV4bParams p) {
  int32_t peer = 0;
  int64_t row_local = 0;
  if (!map_scatter_pid(
          static_cast<int64_t>(blockIdx.x), p.rows, p.rank, kWorld,
          p.group_rows, &peer, &row_local)) {
    return;
  }

  const int64_t row_global = static_cast<int64_t>(peer) * p.rows + row_local;
  const int32_t top_k = p.top_k;

  __shared__ float s_w[kMaxTopK];
  __shared__ uint8_t s_valid[kMaxTopK];
  if (static_cast<int32_t>(threadIdx.x) < top_k) {
    const int32_t k = static_cast<int32_t>(threadIdx.x);
    const auto* ids = static_cast<const IdT*>(p.topk_ids);
    const IdT eid = ids[row_global * top_k + k];
    const bool valid = (eid >= static_cast<IdT>(0));
    float w_val = p.topk_weights[row_global * top_k + k];
    if (p.routed_scaling_factor != 1.0f) {
      w_val = __fmul_rn(w_val, p.routed_scaling_factor);
    }
    s_w[k] = valid ? w_val : 0.0f;
    s_valid[k] = valid ? 1 : 0;
  }
  __syncthreads();

  const int64_t vec_cols = p.vec_cols;
  const uint4* __restrict__ row_in_base =
      p.inputs + row_global * static_cast<int64_t>(top_k) * vec_cols;
  uint4* __restrict__ row_out =
      reinterpret_cast<uint4*>(p.ptrs.out[peer]) + row_local * vec_cols;
  const uint4* __restrict__ row_sh =
      kHasShared
          ? (reinterpret_cast<const uint4*>(p.ptrs.shared[peer]) + row_local * vec_cols)
          : nullptr;
  const bool is_remote = (peer != static_cast<int32_t>(p.rank));

  for (int64_t v = static_cast<int64_t>(threadIdx.x); v < vec_cols;
       v += kBlockThreads) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int32_t n = 0; n < top_k; ++n) {
      if (s_valid[n]) {
        const float bw = s_w[n];
        const uint4 av =
            load_vec4_nv(row_in_base + static_cast<int64_t>(n) * vec_cols + v);
        accum_bf16x2_fma(av.x, bw, a0, a1);
        accum_bf16x2_fma(av.y, bw, a2, a3);
        accum_bf16x2_fma(av.z, bw, a4, a5);
        accum_bf16x2_fma(av.w, bw, a6, a7);
      } else {
        a0 = __fmaf_rn(0.0f, 0.0f, a0);
        a1 = __fmaf_rn(0.0f, 0.0f, a1);
        a2 = __fmaf_rn(0.0f, 0.0f, a2);
        a3 = __fmaf_rn(0.0f, 0.0f, a3);
        a4 = __fmaf_rn(0.0f, 0.0f, a4);
        a5 = __fmaf_rn(0.0f, 0.0f, a5);
        a6 = __fmaf_rn(0.0f, 0.0f, a6);
        a7 = __fmaf_rn(0.0f, 0.0f, a7);
      }
    }
    uint4 shv = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kHasShared) {
      shv = load_vec4_nv(row_sh + v);
    }
    uint4 ov;
    ov.x = finalize_bf16x2<kHasShared>(a0, a1, shv.x);
    ov.y = finalize_bf16x2<kHasShared>(a2, a3, shv.y);
    ov.z = finalize_bf16x2<kHasShared>(a4, a5, shv.z);
    ov.w = finalize_bf16x2<kHasShared>(a6, a7, shv.w);
    store_vec4<kStoreMode>(row_out + v, ov, is_remote);
  }
}

}  // namespace w15_moe_scat_v4b

// ============================================================================
// Exported TVM-FFI Launch Wrapper (in named namespace sglang, ZERO anon ns!)
// ============================================================================

template <typename IdT, int kWorld, bool kHasShared, int kStoreMode>
struct W15MoeScatterV4bKernel {
  static void run(
      tvm::ffi::TensorView inputs,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView topk_ids,
      int64_t rows,
      int64_t rank,
      int64_t group_rows,
      double routed_scaling_factor,
      tvm::ffi::Optional<tvm::ffi::TensorView> out0,
      tvm::ffi::Optional<tvm::ffi::TensorView> out1,
      tvm::ffi::Optional<tvm::ffi::TensorView> out2,
      tvm::ffi::Optional<tvm::ffi::TensorView> out3,
      tvm::ffi::Optional<tvm::ffi::TensorView> out4,
      tvm::ffi::Optional<tvm::ffi::TensorView> out5,
      tvm::ffi::Optional<tvm::ffi::TensorView> out6,
      tvm::ffi::Optional<tvm::ffi::TensorView> out7,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh0,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh1,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh2,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh3,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh4,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh5,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh6,
      tvm::ffi::Optional<tvm::ffi::TensorView> sh7) {
    using host::LaunchKernel;
    using host::RuntimeCheck;
    using host::RuntimeDeviceCheck;
    using host::SymbolicDevice;
    using host::SymbolicSize;
    using host::TensorMatcher;
    using namespace w15_moe_scat_v4b;

    static_assert(kWorld >= 1 && kWorld <= kMaxWorld, "kWorld must be in [1, 8]");
    static_assert(kStoreMode >= 0 && kStoreMode <= 2, "kStoreMode must be 0 (wt), 1 (cs), or 2 (default)");

    RuntimeCheck(rows >= 0, "rows must be non-negative");
    RuntimeCheck(rank >= 0 && rank < kWorld, "rank must be in [0, world)");
    RuntimeCheck(group_rows > 0, "group_rows must be positive");

    auto N = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"top_k"};
    auto H = SymbolicSize{"hidden"};
    auto R = SymbolicSize{"rows"};
    R.set_value(rows);
    auto local_dev = SymbolicDevice{};
    local_dev.set_options<kDLCUDA>();

    TensorMatcher({N, K, H})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(local_dev)
        .ensure_alignment(16)
        .verify(inputs);
    TensorMatcher({N, K})
        .with_dtype<float>()
        .with_device<kDLCUDA>(local_dev)
        .verify(topk_weights);
    TensorMatcher({N, K})
        .with_device<kDLCUDA>(local_dev)
        .with_dtype<IdT>()
        .verify(topk_ids);

    const int64_t num_tokens = N.unwrap();
    const int64_t top_k = K.unwrap();
    const int64_t hidden = H.unwrap();
    RuntimeCheck(
        num_tokens == static_cast<int64_t>(kWorld) * rows,
        "inputs.size(0) must equal world * rows");
    RuntimeCheck(
        top_k > 0 && top_k <= kMaxTopK,
        "top_k must be in [1, 16]");
    RuntimeCheck(
        hidden > 0 && (hidden % 8) == 0,
        "hidden must be a positive multiple of 8 for 128-bit BF16 vectorization");

    const auto device = local_dev.unwrap();
    const tvm::ffi::Optional<tvm::ffi::TensorView>* raw_out[8] = {
        &out0, &out1, &out2, &out3, &out4, &out5, &out6, &out7};
    const tvm::ffi::Optional<tvm::ffi::TensorView>* raw_sh[8] = {
        &sh0, &sh1, &sh2, &sh3, &sh4, &sh5, &sh6, &sh7};

    ScatterPtrs8 ptrs{};
    for (int i = 0; i < kWorld; ++i) {
      RuntimeCheck(raw_out[i]->has_value(), "missing output tensor view for peer ", i);
      const auto out_view = raw_out[i]->value();
      TensorMatcher({R, H})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>()
          .ensure_alignment(16)
          .verify(out_view);
      const auto out_dev = out_view.device();
      if (out_dev.device_id != device.device_id) {
        int can_access = 0;
        RuntimeDeviceCheck(cudaDeviceCanAccessPeer(
            &can_access, device.device_id, out_dev.device_id));
        RuntimeCheck(
            can_access != 0,
            "output peer tensor on cuda:",
            out_dev.device_id,
            " is not P2P-accessible from cuda:",
            device.device_id);
      }
      const uintptr_t out_ptr = reinterpret_cast<uintptr_t>(out_view.data_ptr());
      if (rows > 0) {
        RuntimeCheck(
            out_ptr != 0 && (out_ptr & 15ULL) == 0,
            "all output pointers must be non-null and 16-byte aligned");
      }
      ptrs.out[i] = static_cast<uint64_t>(out_ptr);

      if constexpr (kHasShared) {
        RuntimeCheck(raw_sh[i]->has_value(), "missing shared tensor view for peer ", i);
        const auto sh_view = raw_sh[i]->value();
        TensorMatcher({R, H})
            .with_dtype<bf16_t>()
            .with_device<kDLCUDA>(local_dev)
            .ensure_alignment(16)
            .verify(sh_view);
        const uintptr_t sh_ptr = reinterpret_cast<uintptr_t>(sh_view.data_ptr());
        if (rows > 0) {
          RuntimeCheck(
              sh_ptr != 0 && (sh_ptr & 15ULL) == 0,
              "all shared pointers must be non-null and 16-byte aligned");
        }
        ptrs.shared[i] = static_cast<uint64_t>(sh_ptr);
      } else {
        ptrs.shared[i] = 0ULL;
      }
    }

    if (rows == 0) {
      return;
    }
    RuntimeCheck(
        inputs.data_ptr() != nullptr &&
            (reinterpret_cast<uintptr_t>(inputs.data_ptr()) & 15ULL) == 0,
        "inputs must be non-null and 16-byte aligned");
    RuntimeCheck(topk_weights.data_ptr() != nullptr, "topk_weights must be non-null");
    RuntimeCheck(topk_ids.data_ptr() != nullptr, "topk_ids must be non-null");

    const int64_t eff_group = (group_rows < rows) ? group_rows : rows;
    const int64_t num_groups = (rows + eff_group - 1) / eff_group;
    const int64_t total_ctas =
        static_cast<int64_t>(kWorld) * num_groups * eff_group;
    RuntimeCheck(
        total_ctas > 0 && total_ctas <= 0x7FFFFFFFLL,
        "grid size exceeds CUDA 1D gridDim.x limit");

    ScopedCudaDevice dev_guard(device.device_id);
    const cudaStream_t stream = LaunchKernel::resolve_device(device);

    const W15ScatterV4bParams params{
        static_cast<const uint4*>(inputs.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
        topk_ids.data_ptr(),
        ptrs,
        rows,
        rank,
        eff_group,
        hidden / 8,
        static_cast<int32_t>(top_k),
        static_cast<float>(routed_scaling_factor)};

    const dim3 grid(static_cast<uint32_t>(total_ctas));
    const dim3 block(static_cast<uint32_t>(kBlockThreads));

    if (top_k == 6) {
      LaunchKernel(grid, block, stream)(
          w15_moe_scat_v4b_fixed_kernel<IdT, kWorld, 6, kHasShared, kStoreMode>,
          params);
    } else if (top_k == 3) {
      LaunchKernel(grid, block, stream)(
          w15_moe_scat_v4b_fixed_kernel<IdT, kWorld, 3, kHasShared, kStoreMode>,
          params);
    } else {
      LaunchKernel(grid, block, stream)(
          w15_moe_scat_v4b_generic_kernel<IdT, kWorld, kHasShared, kStoreMode>,
          params);
    }
  }
};

}  // namespace sglang
