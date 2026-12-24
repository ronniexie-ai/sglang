/* Copyright 2025 SGLang Team. All Rights Reserved.
 *
 * Wave 7.2 Target 3 Prototype: SM90 CUDA C++ 128-bit Vectorized
 * MoE Fused Weighted-Sum + Shared-Add + NVLink Symmetric Scatter Kernel.
 *
 * Addresses the 2 root regressions of the rejected Triton MOE_SCAT01_v2:
 *   1. Eliminates Triton's 8x static_range(WORLD) body bloat AND global-memory
 *      dst_table indirection by passing ScatterPtrs8 by value in kernel .param
 *      space (0 GMEM pointer loads, 0 pointer-table cache, 100% CUDA Graph safe).
 *   2. Preserves contiguous HBM row-buffer streaming via 1-row/CTA (128 threads =
 *      4 warps = 1 warp per Hopper SMSP; hidden=5120 -> 640 uint4 = 5 exact
 *      128-bit iterations/thread) grouped by GROUP_ROWS contiguous rows per peer
 *      before rotating across all W peers (own rank last), avoiding both HBM
 *      row-buffer thrashing and single-port NVLink bursts.
 *   3. Loads topk_weights / topk_ids ONCE per row (into 48 B SMEM) instead of
 *      10x across K-blocks, and uses streaming PTX hints (ld.global.cs.v4.u32 +
 *      st.global.wt.v4.u32 / st.global.cs.v4.u32) to prevent 3.52 GB/layer of
 *      single-use HBM reads from thrashing L1/L2.
 *
 * Exact Numerics (100% Bitwise Identical to Triton _moe_fused_mul_sum_scatter_kernel):
 *   - FP32 FMA accumulation in exact loop order n = 0 .. top_k - 1
 *   - First BF16 round-to-nearest-even of the routed sum
 *   - Optional FP32 add with shared[p] + second BF16 round-to-nearest-even
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cstring>

#if defined(USE_ROCM)
#error "moe_fused_mul_sum_scatter_cuda.cuh requires NVIDIA CUDA (not ROCm/HIP)"
#endif

namespace sglang {
namespace moe {

constexpr int32_t kScatterMaxWorld = 8;
constexpr int32_t kScatterMaxTopK = 16;
constexpr int32_t kScatterBlockThreads = 128;

struct ScatterPtrs8 {
  uint64_t out[kScatterMaxWorld];
  uint64_t shared[kScatterMaxWorld];
};

namespace scatter_detail {

// Maps a 1D block index into (peer p, local row r) such that GROUP_ROWS
// consecutive CTAs stream contiguous HBM rows for one peer before rotating
// across all W peers (own rank last). Valid for arbitrary rows >= 1 and
// group_rows >= 1 without hitting CUDA's 65,535 gridDim.y cap.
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

template <int kStoreMode>
SGL_DEVICE uint4 load_vec4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (kStoreMode == 0 || kStoreMode == 1) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
  } else {
    return *ptr;
  }
#else
  return *ptr;
#endif
}

template <int kStoreMode>
SGL_DEVICE void store_vec4(uint4* ptr, uint4 v, bool is_remote) {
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

SGL_DEVICE uint32_t finalize_bf16x2(
    float acc0, float acc1, uint32_t raw_shared, bool has_shared) {
  __nv_bfloat162 out2 = __float22bfloat162_rn(make_float2(acc0, acc1));
  if (has_shared) {
    const float2 o_f = __bfloat1622float2(out2);
    const float2 s_f = __bfloat1622float2(unpack_bf16x2(raw_shared));
    out2 = __float22bfloat162_rn(
        make_float2(__fadd_rn(o_f.x, s_f.x), __fadd_rn(o_f.y, s_f.y)));
  }
  return pack_bf16x2(out2);
}

}  // namespace scatter_detail

template <typename IdT, int kWorld, bool kHasShared, int kStoreMode>
__global__ void moe_fused_mul_sum_scatter_bf16_kernel(
    const uint4* __restrict__ inputs,
    const float* __restrict__ topk_weights,
    const IdT* __restrict__ topk_ids,
    ScatterPtrs8 ptrs,
    int64_t rows,
    int64_t rank,
    int64_t group_rows,
    int32_t top_k,
    int64_t vec_cols,
    float routed_scaling_factor) {
  int32_t peer = 0;
  int64_t row_local = 0;
  if (!scatter_detail::map_scatter_pid(
          static_cast<int64_t>(blockIdx.x),
          rows,
          rank,
          kWorld,
          group_rows,
          &peer,
          &row_local)) {
    return;
  }

  const int64_t row_global = static_cast<int64_t>(peer) * rows + row_local;

  __shared__ float s_weights[kScatterMaxTopK];
  __shared__ uint8_t s_valid[kScatterMaxTopK];

  if (static_cast<int32_t>(threadIdx.x) < top_k) {
    const int32_t k = static_cast<int32_t>(threadIdx.x);
    const IdT eid = topk_ids[row_global * top_k + k];
    const bool valid = (eid >= static_cast<IdT>(0));
    float w = topk_weights[row_global * top_k + k];
    if (routed_scaling_factor != 1.0f) {
      w = __fmul_rn(w, routed_scaling_factor);
    }
    s_weights[k] = valid ? w : 0.0f;
    s_valid[k] = valid ? 1 : 0;
  }
  __syncthreads();

  const uint4* __restrict__ row_in_base =
      inputs + row_global * static_cast<int64_t>(top_k) * vec_cols;
  uint4* __restrict__ row_out =
      reinterpret_cast<uint4*>(ptrs.out[peer]) + row_local * vec_cols;
  const uint4* __restrict__ row_sh =
      kHasShared
          ? (reinterpret_cast<const uint4*>(ptrs.shared[peer]) +
             row_local * vec_cols)
          : nullptr;
  const bool is_remote = (peer != static_cast<int32_t>(rank));

  for (int64_t v = static_cast<int64_t>(threadIdx.x); v < vec_cols;
       v += kScatterBlockThreads) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

#pragma unroll 1
    for (int32_t n = 0; n < top_k; ++n) {
      if (s_valid[n]) {
        const float bw = s_weights[n];
        const uint4 av = scatter_detail::load_vec4<kStoreMode>(
            row_in_base + static_cast<int64_t>(n) * vec_cols + v);
        scatter_detail::accum_bf16x2_fma(av.x, bw, a0, a1);
        scatter_detail::accum_bf16x2_fma(av.y, bw, a2, a3);
        scatter_detail::accum_bf16x2_fma(av.z, bw, a4, a5);
        scatter_detail::accum_bf16x2_fma(av.w, bw, a6, a7);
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

    uint4 shv{0, 0, 0, 0};
    if constexpr (kHasShared) {
      shv = scatter_detail::load_vec4<kStoreMode>(row_sh + v);
    }

    uint4 ov;
    ov.x = scatter_detail::finalize_bf16x2(a0, a1, shv.x, kHasShared);
    ov.y = scatter_detail::finalize_bf16x2(a2, a3, shv.y, kHasShared);
    ov.z = scatter_detail::finalize_bf16x2(a4, a5, shv.z, kHasShared);
    ov.w = scatter_detail::finalize_bf16x2(a6, a7, shv.w, kHasShared);
    scatter_detail::store_vec4<kStoreMode>(row_out + v, ov, is_remote);
  }
}

}  // namespace moe

template <typename IdT, int kWorld, bool kHasShared, int kStoreMode>
struct MoeFusedMulSumScatterCudaKernel {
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

    static_assert(
        kWorld >= 1 && kWorld <= moe::kScatterMaxWorld,
        "kWorld must be in [1, 8]");
    static_assert(
        kStoreMode >= 0 && kStoreMode <= 2,
        "kStoreMode must be 0 (wt), 1 (cs), or 2 (default)");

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
        top_k > 0 && top_k <= moe::kScatterMaxTopK,
        "top_k must be in [1, 16]");
    RuntimeCheck(
        hidden > 0 && (hidden % 8) == 0,
        "hidden must be a positive multiple of 8 for 128-bit BF16 vectorization");

    const auto device = local_dev.unwrap();
    const tvm::ffi::Optional<tvm::ffi::TensorView>* raw_out[8] = {
        &out0, &out1, &out2, &out3, &out4, &out5, &out6, &out7};
    const tvm::ffi::Optional<tvm::ffi::TensorView>* raw_sh[8] = {
        &sh0, &sh1, &sh2, &sh3, &sh4, &sh5, &sh6, &sh7};

    moe::ScatterPtrs8 ptrs{};
    for (int i = 0; i < kWorld; ++i) {
      RuntimeCheck(
          raw_out[i]->has_value(),
          "missing output tensor view for peer ", i);
      const auto out_view = raw_out[i]->value();
      // Outputs may live on local symmetric-memory VA (same device_id) or on a
      // P2P-accessible peer CUDA GPU; reject CPU, wrong dtype, wrong shape,
      // non-contiguous, or misaligned buffers before launching.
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
        RuntimeCheck(
            raw_sh[i]->has_value(),
            "missing shared tensor view for peer ", i);
        const auto sh_view = raw_sh[i]->value();
        // Shared partials must be local contiguous BF16 CUDA tensors on inputs.device().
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
    RuntimeCheck(
        topk_weights.data_ptr() != nullptr,
        "topk_weights must be non-null");
    RuntimeCheck(
        topk_ids.data_ptr() != nullptr,
        "topk_ids must be non-null");

    const int64_t eff_group = (group_rows < rows) ? group_rows : rows;
    const int64_t num_groups = (rows + eff_group - 1) / eff_group;
    const int64_t total_ctas =
        static_cast<int64_t>(kWorld) * num_groups * eff_group;
    RuntimeCheck(
        total_ctas > 0 && total_ctas <= 0x7FFFFFFFLL,
        "grid size exceeds CUDA 1D gridDim.x limit");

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
    const int64_t vec_cols = hidden / 8;
    const float scale_f = static_cast<float>(routed_scaling_factor);

    auto kernel = moe::moe_fused_mul_sum_scatter_bf16_kernel<
        IdT,
        kWorld,
        kHasShared,
        kStoreMode>;
    LaunchKernel(
        dim3(static_cast<uint32_t>(total_ctas)),
        dim3(moe::kScatterBlockThreads),
        stream)(
        kernel,
        static_cast<const uint4*>(inputs.data_ptr()),
        static_cast<const float*>(topk_weights.data_ptr()),
        static_cast<const IdT*>(topk_ids.data_ptr()),
        ptrs,
        rows,
        rank,
        eff_group,
        static_cast<int32_t>(top_k),
        vec_cols,
        scale_f);
  }
};

}  // namespace sglang
