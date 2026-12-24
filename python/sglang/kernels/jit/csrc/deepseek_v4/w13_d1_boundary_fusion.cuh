/* Copyright 2025 SGLang Team. All Rights Reserved.
 *
 * Wave 13 H200 SM90 D1 Decode 1-Pass CUDA uint4 Boundary Fusion Kernels (H=5120, HC=4):
 *
 *   1. FFN Boundary 3->1 (kWithW10Sum=true, 39 seams/step: 37 Target + 2 Draft):
 *      Fuses W10 deterministic rank 0..7 FP32 slot sum + local shared add +
 *      dynamic valid_n predicated pad0 (+0.0, NaN/Inf-immune) +
 *      mhc_post_combine (HC=4, H=5120) +
 *      RMSNorm (H=5120, emit BF16) +
 *      optional block-32 ue8m0 MN-major FP8 quantization (kEmitBlock32).
 *
 *   2. Attn Boundary 2->1 (kWithW10Sum=false, 43 seams/step: 40 Target + 3 Draft;
 *      also serves plain-tensor FFN->Attn fallback when W9 Hybrid runs small-M TP8):
 *      Fuses mhc_post_combine (HC=4, H=5120) +
 *      RMSNorm (H=5120, emit BF16) +
 *      optional block-32 ue8m0 MN-major FP8 quantization (kEmitBlock32).
 *
 * Architecture & Hardware Fit (NVIDIA H200 SM90, 132 SMs):
 *   - 1 CTA per token row, 128 threads/CTA (4 warps = 1 warp/SMSP), __launch_bounds__(128, 4).
 *   - Each thread owns 8 contiguous BF16 elements (1 x uint4 = 16 B) per iteration
 *     across 5 iterations -> 128 * 8 * 5 = 5120 exact (zero tail masking).
 *   - 4 consecutive lanes own 4 * 8 = 32 contiguous elements = 1 EXACT block-32
 *     quantization group -> within-group amax takes 2 warp shuffles (xor 1, xor 2),
 *     0 extra syncthreads, and only 16 bytes of shared memory (float warp_sums[4]).
 *   - Zero GEMM, zero union copy-assignment UB (plain uint4 + std::memcpy helpers
 *     for C++20 nvcc cleanliness), zero anonymous namespace around exports,
 *     64-bit byte/element indexing everywhere, and CUDA-Graph capture/replay safe.
 *
 * Exact Numerics (Batch 14 H200 GPU 3 L2-Hot Verified: 0 / 1,966,080 FP8 diffs):
 *   - r_out: 100.000% bitwise identical to w10_sum_slots_add_pad0 + mhc_post_combine
 *     (exact FMA order, BF16 round per stream before pre-collapse, +0.0 pad0).
 *   - scale_mn (ue8m0) & q_fp8 (e4m3fn) & downstream DeepGEMM: 100.000% bitwise
 *     identical to #50 fused_rmsnorm_block32_act_quant_ue8m0 (1e-10 amax floor,
 *     unsigned uint32_t exponent shift, NaN-propagating amax/clamp, Hopper
 *     cvt.rn.satfinite.e4m3x2.f32 PTX).
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(USE_ROCM)
#error "w13_d1_boundary_fusion.cuh requires NVIDIA CUDA (not ROCm/HIP)"
#endif

namespace sglang {

namespace w13_boundary_detail {

constexpr int kHidden = 5120;
constexpr int kHcMult = 4;
constexpr int kWorld = 8;
constexpr int kThreads = 128;
constexpr int kIters = 5;  // 128 threads * 8 bf16/uint4 * 5 iters = 5120 exact
constexpr int kNumBlock32Groups = kHidden / 32;  // 160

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

SGL_DEVICE float nan_maxf(float a, float b) {
  if (isnan(a)) return a;
  if (isnan(b)) return b;
  return a > b ? a : b;
}

SGL_DEVICE float clamp_448_nan(float v) {
  if (isnan(v)) return v;
  return fminf(fmaxf(v, -448.0f), 448.0f);
}

// Hopper/Ada PTX: cvt.rn.satfinite.e4m3x2.f32 d, a, b
//   -> d[7:0] = cvt(b) (f_lo), d[15:8] = cvt(a) (f_hi).
SGL_DEVICE uint16_t f32x2_to_e4m3x2(float f_lo, float f_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm volatile(
      "cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
      : "=h"(out)
      : "f"(f_hi), "f"(f_lo));
  return out;
#else
  __nv_fp8_e4m3 lo_v(f_lo);
  __nv_fp8_e4m3 hi_v(f_hi);
  return static_cast<uint16_t>(lo_v.__x) |
         (static_cast<uint16_t>(hi_v.__x) << 8);
#endif
}

struct W13BoundaryParams {
  const uint4* __restrict__ slots;      // [8, M, 640] uint4 when kWithW10Sum
  const uint4* __restrict__ shared;     // [M, 640] uint4 when kWithW10Sum
  const int32_t* __restrict__ vn_i32;   // [1] when kValidNMode == 1
  const int64_t* __restrict__ vn_i64;   // [1] when kValidNMode == 2
  const uint4* __restrict__ x;          // [M, 640] uint4 when !kWithW10Sum
  const uint4* __restrict__ residual;   // [M, 4, 640] uint4
  const float* __restrict__ post;       // [M, 4]
  const float* __restrict__ comb;       // [M, 4, 4]
  const float* __restrict__ pre;        // [M, 4], strided
  const uint4* __restrict__ norm_w;     // [640] uint4
  uint4* __restrict__ r_out;            // [M, 4, 640] uint4
  uint4* __restrict__ y_out;            // [M, 640] uint4 when kEmitBf16
  uint2* __restrict__ q_b32;            // [M, 640] uint2 (8B) when kEmitBlock32
  float* __restrict__ s_b32;            // [160, s_stride_g] when kEmitBlock32
  int64_t pre_stride_m;
  int64_t pre_stride_k;
  int64_t s_stride_g;
  int64_t num_rows;
  float eps;
};

// kValidNMode: 0 = no valid_n, 1 = int32 valid_n, 2 = int64 valid_n
template <bool kWithW10Sum, int kValidNMode, bool kEmitBf16, bool kEmitBlock32>
__global__ __launch_bounds__(kThreads, 4) void w13_d1_boundary_fused_h5120_kernel(
    const W13BoundaryParams __grid_constant__ p) {
  constexpr int64_t kVecPerRow = kHidden / 8;  // 640 uint4 per row

  __shared__ float warp_sums[4];

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= p.num_rows) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  bool row_live = true;
  if constexpr (kWithW10Sum && kValidNMode == 1) {
    row_live = (row < static_cast<int64_t>(p.vn_i32[0]));
  } else if constexpr (kWithW10Sum && kValidNMode == 2) {
    row_live = (row < p.vn_i64[0]);
  }

  float post_v[4], pre_v[4], comb_v[4][4];
#pragma unroll
  for (int o = 0; o < 4; ++o) {
    post_v[o] = p.post[row * 4 + o];
    pre_v[o] = p.pre[row * p.pre_stride_m + o * p.pre_stride_k];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      comb_v[i][o] = p.comb[row * 16 + i * 4 + o];
    }
  }

  const int64_t slot_vec_stride = p.num_rows * kVecPerRow;
  const int64_t row_vec_base = row * kVecPerRow;
  const uint4* __restrict__ r_row = p.residual + row * (4 * kVecPerRow);
  uint4* __restrict__ r_out_row = p.r_out + row * (4 * kVecPerRow);

  uint4 collapsed[kIters];
  float sq_sum = 0.0f;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int64_t vid = static_cast<int64_t>(it * kThreads + tid);  // 0..639
    uint32_t xv_u[4];
    if constexpr (kWithW10Sum) {
      if (!row_live) {
        // Bitwise +0.0 (0x0000) for pad rows without touching poisoned slots/shared.
        xv_u[0] = 0u;
        xv_u[1] = 0u;
        xv_u[2] = 0u;
        xv_u[3] = 0u;
      } else {
        float acc_lo[4], acc_hi[4];
        uint32_t s0_u[4];
        unpack_uint4(p.slots[row_vec_base + vid], s0_u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = u32_bf16x2_to_f32x2(s0_u[k]);
          acc_lo[k] = f.x;
          acc_hi[k] = f.y;
        }
        // Strict deterministic rank 0..7 FP32 accumulation (ZERO atomicAdd).
#pragma unroll
        for (int s = 1; s < kWorld; ++s) {
          uint32_t ss_u[4];
          unpack_uint4(
              p.slots[static_cast<int64_t>(s) * slot_vec_stride + row_vec_base + vid],
              ss_u);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float2 f = u32_bf16x2_to_f32x2(ss_u[k]);
            acc_lo[k] = __fadd_rn(acc_lo[k], f.x);
            acc_hi[k] = __fadd_rn(acc_hi[k], f.y);
          }
        }
        uint32_t sh_u[4];
        unpack_uint4(p.shared[row_vec_base + vid], sh_u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = u32_bf16x2_to_f32x2(sh_u[k]);
          xv_u[k] = f32x2_to_u32_bf16x2(
              __fadd_rn(acc_lo[k], f.x), __fadd_rn(acc_hi[k], f.y));
        }
      }
    } else {
      unpack_uint4(p.x[row_vec_base + vid], xv_u);
    }

    uint32_t rv_u[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unpack_uint4(r_row[static_cast<int64_t>(i) * kVecPerRow + vid], rv_u[i]);
    }

    float acc_y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      uint32_t st_u[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 xx = u32_bf16x2_to_f32x2(xv_u[k]);
        float2 r0 = u32_bf16x2_to_f32x2(rv_u[0][k]);
        float2 r1 = u32_bf16x2_to_f32x2(rv_u[1][k]);
        float2 r2 = u32_bf16x2_to_f32x2(rv_u[2][k]);
        float2 r3 = u32_bf16x2_to_f32x2(rv_u[3][k]);
        float a = __fmaf_rn(post_v[o], xx.x, __fmul_rn(comb_v[0][o], r0.x));
        float b = __fmaf_rn(post_v[o], xx.y, __fmul_rn(comb_v[0][o], r0.y));
        a = __fmaf_rn(comb_v[1][o], r1.x, a);
        b = __fmaf_rn(comb_v[1][o], r1.y, b);
        a = __fmaf_rn(comb_v[2][o], r2.x, a);
        b = __fmaf_rn(comb_v[2][o], r2.y, b);
        a = __fmaf_rn(comb_v[3][o], r3.x, a);
        b = __fmaf_rn(comb_v[3][o], r3.y, b);
        st_u[k] = f32x2_to_u32_bf16x2(a, b);
      }
      r_out_row[static_cast<int64_t>(o) * kVecPerRow + vid] = pack_uint4(st_u);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 sf = u32_bf16x2_to_f32x2(st_u[k]);
        acc_y[2 * k] = __fmaf_rn(pre_v[o], sf.x, acc_y[2 * k]);
        acc_y[2 * k + 1] = __fmaf_rn(pre_v[o], sf.y, acc_y[2 * k + 1]);
      }
    }

    uint32_t col_u[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      col_u[k] = f32x2_to_u32_bf16x2(acc_y[2 * k], acc_y[2 * k + 1]);
      float2 cf = u32_bf16x2_to_f32x2(col_u[k]);
      sq_sum = __fmaf_rn(cf.x, cf.x, sq_sum);
      sq_sum = __fmaf_rn(cf.y, cf.y, sq_sum);
    }
    collapsed[it] = pack_uint4(col_u);
  }

  // Row RMSNorm reduction across 4 warps (16 bytes SMEM).
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    sq_sum = __fadd_rn(sq_sum, __shfl_xor_sync(0xffffffffu, sq_sum, off));
  }
  if (lane == 0) warp_sums[warp] = sq_sum;
  __syncthreads();
  const float total_sq = __fadd_rn(
      __fadd_rn(warp_sums[0], warp_sums[1]),
      __fadd_rn(warp_sums[2], warp_sums[3]));
  float inv_rms;
  asm("rsqrt.approx.ftz.f32 %0, %1;"
      : "=f"(inv_rms)
      : "f"(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(kHidden)), p.eps)));

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int64_t vid = static_cast<int64_t>(it * kThreads + tid);
    uint32_t col_u[4], w_u[4], y_u[4];
    unpack_uint4(collapsed[it], col_u);
    unpack_uint4(p.norm_w[vid], w_u);
    [[maybe_unused]] float yf[8];
    [[maybe_unused]] float g_amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 cf = u32_bf16x2_to_f32x2(col_u[k]);
      float2 wf = u32_bf16x2_to_f32x2(w_u[k]);
      y_u[k] = f32x2_to_u32_bf16x2(
          __fmul_rn(__fmul_rn(cf.x, inv_rms), wf.x),
          __fmul_rn(__fmul_rn(cf.y, inv_rms), wf.y));
      if constexpr (kEmitBlock32) {
        float2 yn = u32_bf16x2_to_f32x2(y_u[k]);
        yf[2 * k] = yn.x;
        yf[2 * k + 1] = yn.y;
        g_amax = nan_maxf(g_amax, fabsf(yn.x));
        g_amax = nan_maxf(g_amax, fabsf(yn.y));
      }
    }
    if constexpr (kEmitBf16) {
      p.y_out[row_vec_base + vid] = pack_uint4(y_u);
    }
    if constexpr (kEmitBlock32) {
      // 4 consecutive lanes = 32 contiguous elements = 1 exact block32 group.
      g_amax = nan_maxf(g_amax, __shfl_xor_sync(0xffffffffu, g_amax, 1));
      g_amax = nan_maxf(g_amax, __shfl_xor_sync(0xffffffffu, g_amax, 2));
      float scale_v, scale_inv_v;
      if (isnan(g_amax)) {
        scale_v = g_amax;
        scale_inv_v = g_amax;
      } else {
        float am = g_amax > 1e-10f ? g_amax : 1e-10f;
        int32_t bits = __float_as_int(am * (1.0f / 448.0f));
        int32_t e = ((bits >> 23) & 255) - 127 + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
        uint32_t s_bits = static_cast<uint32_t>(127 - e) << 23;
        uint32_t si_bits = static_cast<uint32_t>(e + 127) << 23;
        scale_v = __int_as_float(static_cast<int32_t>(s_bits));
        scale_inv_v = __int_as_float(static_cast<int32_t>(si_bits));
      }
      uint16_t packed[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        packed[k] = f32x2_to_e4m3x2(
            clamp_448_nan(yf[2 * k] * scale_v),
            clamp_448_nan(yf[2 * k + 1] * scale_v));
      }
      uint2 qv;
      qv.x = static_cast<uint32_t>(packed[0]) |
             (static_cast<uint32_t>(packed[1]) << 16);
      qv.y = static_cast<uint32_t>(packed[2]) |
             (static_cast<uint32_t>(packed[3]) << 16);
      p.q_b32[row_vec_base + vid] = qv;
      if ((lane & 3) == 0) {
        const int64_t group_id = vid >> 2;  // 0..159
        p.s_b32[group_id * p.s_stride_g + row] = scale_inv_v;
      }
    }
  }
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

inline void check_disjoint_range(
    const void* a,
    int64_t a_bytes,
    const void* b,
    int64_t b_bytes,
    const char* msg) {
  if (a_bytes <= 0 || b_bytes <= 0) return;
  const uintptr_t a_lo = reinterpret_cast<uintptr_t>(a);
  const uintptr_t a_hi = a_lo + static_cast<uintptr_t>(a_bytes);
  const uintptr_t b_lo = reinterpret_cast<uintptr_t>(b);
  const uintptr_t b_hi = b_lo + static_cast<uintptr_t>(b_bytes);
  host::RuntimeCheck(!(a_lo < b_hi && b_lo < a_hi), msg);
}

}  // namespace w13_boundary_detail

template <int kValidNMode, bool kEmitBlock32>
struct W13D1FfnBoundary3In1 {
  static void run(
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView shared,
      tvm::ffi::Optional<tvm::ffi::TensorView> valid_n,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView r_out,
      tvm::ffi::TensorView y_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> q_b32_u8,
      tvm::ffi::Optional<tvm::ffi::TensorView> s_b32_base,
      double eps) {
    using namespace host;
    using namespace w13_boundary_detail;

    auto m = SymbolicSize{"num_tokens"};
    auto pre_stride_m = SymbolicSize{"pre_stride_m"};
    auto pre_stride_k = SymbolicSize{"pre_stride_k"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    TensorMatcher({kWorld, m, kHidden})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(slots);
    TensorMatcher({m, kHidden})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(shared)
        .verify(y_out);
    TensorMatcher({m, kHcMult, kHidden})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(residual)
        .verify(r_out);
    TensorMatcher({m, kHcMult})
        .with_dtype<float>()
        .with_device<kDLCUDA>(dev)
        .verify(post);
    TensorMatcher({m, kHcMult, kHcMult})
        .with_dtype<float>()
        .with_device<kDLCUDA>(dev)
        .verify(comb);
    TensorMatcher({m, kHcMult})
        .with_strides({pre_stride_m, pre_stride_k})
        .with_dtype<float>()
        .with_device<kDLCUDA>(dev)
        .verify(pre);
    TensorMatcher({kHidden})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(norm_w);

    const int64_t num_rows = static_cast<int64_t>(m.unwrap());
    const int32_t* vn_i32_ptr = nullptr;
    const int64_t* vn_i64_ptr = nullptr;
    if constexpr (kValidNMode == 1) {
      RuntimeCheck(valid_n.has_value(), "valid_n (int32) is required");
      const auto vn_view = valid_n.value();
      TensorMatcher({1})
          .with_dtype<int32_t>()
          .with_device<kDLCUDA>(dev)
          .verify(vn_view);
      vn_i32_ptr = static_cast<const int32_t*>(vn_view.data_ptr());
    } else if constexpr (kValidNMode == 2) {
      RuntimeCheck(valid_n.has_value(), "valid_n (int64) is required");
      const auto vn_view = valid_n.value();
      TensorMatcher({1})
          .with_dtype<int64_t>()
          .with_device<kDLCUDA>(dev)
          .verify(vn_view);
      vn_i64_ptr = static_cast<const int64_t*>(vn_view.data_ptr());
    }

    uint2* q_ptr = nullptr;
    float* s_ptr = nullptr;
    int64_t s_stride_g = 0;
    if constexpr (kEmitBlock32) {
      RuntimeCheck(
          q_b32_u8.has_value() && s_b32_base.has_value(),
          "q_b32_u8 and s_b32_base are required when kEmitBlock32=true");
      auto aligned_m = SymbolicSize{"aligned_m"};
      const auto q_view = q_b32_u8.value();
      const auto s_view = s_b32_base.value();
      TensorMatcher({m, kHidden})
          .with_dtype<uint8_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(16)
          .verify(q_view);
      TensorMatcher({kNumBlock32Groups, aligned_m})
          .with_dtype<float>()
          .with_device<kDLCUDA>(dev)
          .verify(s_view);
      s_stride_g = static_cast<int64_t>(aligned_m.unwrap());
      RuntimeCheck(s_stride_g >= num_rows, "s_b32_base second dim must be >= M");
      q_ptr = static_cast<uint2*>(q_view.data_ptr());
      s_ptr = static_cast<float*>(s_view.data_ptr());
    }

    if (num_rows == 0) {
      return;
    }
    const int64_t r_bytes = num_rows * kHcMult * kHidden * 2;
    const int64_t y_bytes = num_rows * kHidden * 2;
    const int64_t slots_bytes = num_rows * kWorld * kHidden * 2;
    check_disjoint_range(
        r_out.data_ptr(), r_bytes, residual.data_ptr(), r_bytes,
        "r_out must not overlap residual");
    check_disjoint_range(
        r_out.data_ptr(), r_bytes, slots.data_ptr(), slots_bytes,
        "r_out must not overlap slots");
    check_disjoint_range(
        r_out.data_ptr(), r_bytes, shared.data_ptr(), y_bytes,
        "r_out must not overlap shared");
    check_disjoint_range(
        y_out.data_ptr(), y_bytes, r_out.data_ptr(), r_bytes,
        "y_out must not overlap r_out");
    check_disjoint_range(
        y_out.data_ptr(), y_bytes, residual.data_ptr(), r_bytes,
        "y_out must not overlap residual");
    RuntimeCheck(
        num_rows > 0 && num_rows <= 0x7FFFFFFFLL,
        "num_rows exceeds CUDA 1D gridDim.x limit");

    const auto device = dev.unwrap();
    ScopedCudaDevice dev_guard(device.device_id);
    const cudaStream_t stream = LaunchKernel::resolve_device(device);

    const W13BoundaryParams params{
        static_cast<const uint4*>(slots.data_ptr()),
        static_cast<const uint4*>(shared.data_ptr()),
        vn_i32_ptr,
        vn_i64_ptr,
        nullptr,
        static_cast<const uint4*>(residual.data_ptr()),
        static_cast<const float*>(post.data_ptr()),
        static_cast<const float*>(comb.data_ptr()),
        static_cast<const float*>(pre.data_ptr()),
        static_cast<const uint4*>(norm_w.data_ptr()),
        static_cast<uint4*>(r_out.data_ptr()),
        static_cast<uint4*>(y_out.data_ptr()),
        q_ptr,
        s_ptr,
        static_cast<int64_t>(pre_stride_m.unwrap()),
        static_cast<int64_t>(pre_stride_k.unwrap()),
        s_stride_g,
        num_rows,
        static_cast<float>(eps)};

    auto kernel =
        w13_d1_boundary_fused_h5120_kernel<true, kValidNMode, true, kEmitBlock32>;
    LaunchKernel(dim3(static_cast<uint32_t>(num_rows)), dim3(kThreads), stream)(
        kernel, params);
  }
};

template <bool kEmitBlock32>
struct W13D1AttnBoundary2In1 {
  static void run(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView r_out,
      tvm::ffi::TensorView y_out,
      tvm::ffi::Optional<tvm::ffi::TensorView> q_b32_u8,
      tvm::ffi::Optional<tvm::ffi::TensorView> s_b32_base,
      double eps) {
    using namespace host;
    using namespace w13_boundary_detail;

    auto m = SymbolicSize{"num_tokens"};
    auto pre_stride_m = SymbolicSize{"pre_stride_m"};
    auto pre_stride_k = SymbolicSize{"pre_stride_k"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();

    TensorMatcher({m, kHidden})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(x)
        .verify(y_out);
    TensorMatcher({m, kHcMult, kHidden})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(residual)
        .verify(r_out);
    TensorMatcher({m, kHcMult})
        .with_dtype<float>()
        .with_device<kDLCUDA>(dev)
        .verify(post);
    TensorMatcher({m, kHcMult, kHcMult})
        .with_dtype<float>()
        .with_device<kDLCUDA>(dev)
        .verify(comb);
    TensorMatcher({m, kHcMult})
        .with_strides({pre_stride_m, pre_stride_k})
        .with_dtype<float>()
        .with_device<kDLCUDA>(dev)
        .verify(pre);
    TensorMatcher({kHidden})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(norm_w);

    const int64_t num_rows = static_cast<int64_t>(m.unwrap());
    uint2* q_ptr = nullptr;
    float* s_ptr = nullptr;
    int64_t s_stride_g = 0;
    if constexpr (kEmitBlock32) {
      RuntimeCheck(
          q_b32_u8.has_value() && s_b32_base.has_value(),
          "q_b32_u8 and s_b32_base are required when kEmitBlock32=true");
      auto aligned_m = SymbolicSize{"aligned_m"};
      const auto q_view = q_b32_u8.value();
      const auto s_view = s_b32_base.value();
      TensorMatcher({m, kHidden})
          .with_dtype<uint8_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(16)
          .verify(q_view);
      TensorMatcher({kNumBlock32Groups, aligned_m})
          .with_dtype<float>()
          .with_device<kDLCUDA>(dev)
          .verify(s_view);
      s_stride_g = static_cast<int64_t>(aligned_m.unwrap());
      RuntimeCheck(s_stride_g >= num_rows, "s_b32_base second dim must be >= M");
      q_ptr = static_cast<uint2*>(q_view.data_ptr());
      s_ptr = static_cast<float*>(s_view.data_ptr());
    }

    if (num_rows == 0) {
      return;
    }
    const int64_t r_bytes = num_rows * kHcMult * kHidden * 2;
    const int64_t y_bytes = num_rows * kHidden * 2;
    check_disjoint_range(
        r_out.data_ptr(), r_bytes, residual.data_ptr(), r_bytes,
        "r_out must not overlap residual");
    check_disjoint_range(
        r_out.data_ptr(), r_bytes, x.data_ptr(), y_bytes,
        "r_out must not overlap x");
    check_disjoint_range(
        y_out.data_ptr(), y_bytes, r_out.data_ptr(), r_bytes,
        "y_out must not overlap r_out");
    check_disjoint_range(
        y_out.data_ptr(), y_bytes, residual.data_ptr(), r_bytes,
        "y_out must not overlap residual");
    RuntimeCheck(
        num_rows > 0 && num_rows <= 0x7FFFFFFFLL,
        "num_rows exceeds CUDA 1D gridDim.x limit");

    const auto device = dev.unwrap();
    ScopedCudaDevice dev_guard(device.device_id);
    const cudaStream_t stream = LaunchKernel::resolve_device(device);

    const W13BoundaryParams params{
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        static_cast<const uint4*>(x.data_ptr()),
        static_cast<const uint4*>(residual.data_ptr()),
        static_cast<const float*>(post.data_ptr()),
        static_cast<const float*>(comb.data_ptr()),
        static_cast<const float*>(pre.data_ptr()),
        static_cast<const uint4*>(norm_w.data_ptr()),
        static_cast<uint4*>(r_out.data_ptr()),
        static_cast<uint4*>(y_out.data_ptr()),
        q_ptr,
        s_ptr,
        static_cast<int64_t>(pre_stride_m.unwrap()),
        static_cast<int64_t>(pre_stride_k.unwrap()),
        s_stride_g,
        num_rows,
        static_cast<float>(eps)};

    auto kernel =
        w13_d1_boundary_fused_h5120_kernel<false, 0, true, kEmitBlock32>;
    LaunchKernel(dim3(static_cast<uint32_t>(num_rows)), dim3(kThreads), stream)(
        kernel, params);
  }
};

}  // namespace sglang
