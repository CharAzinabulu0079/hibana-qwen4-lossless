// Small-M per-tensor-scale FP8 GEMV for SM120/SM121 decode & speculative verify.
//
// Derived from SGLang's csrc/gemm/sm120_fp8_gemv.cuh (Apache-2.0, Copyright
// 2025-2026 SGLang Team), extended for v1.0.0:
//   - M = 1..9 activation rows (eliminates the M=4->5 _scaled_mm + quant_fp8_small cliff)
//   - Dynamic shared memory (fits M=9, K=8192 = 72 KB inside SM12.1's 99 KB budget)
//   - Small-N occupancy tuning (kNumWarps=2 for N<=512, e.g. hc_down [256, 8192] -> 128 blocks)
//   - Dual-scale fused projection (fp8_gemv_quant_dual: bit-exact in_qkv + in_z in 1 launch)
//   - Dedicated K=256 half-warp kernel with optional fused SiLU (hc_up [8192, 256])

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

namespace {

constexpr uint32_t kVec = 16;   // fp8 values per 16-byte load
constexpr uint32_t kMaxM = 9;
constexpr uint32_t kMaxK = 8192;

__device__ __forceinline__ float dot16(const float4 wv, const float4 xv) {
  const __nv_fp8x2_e4m3* w2 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&wv);
  const __nv_fp8x2_e4m3* x2 = reinterpret_cast<const __nv_fp8x2_e4m3*>(&xv);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 w01 = static_cast<float2>(w2[i]);
    const float2 x01 = static_cast<float2>(x2[i]);
    acc = fmaf(w01.x, x01.x, acc);
    acc = fmaf(w01.y, x01.y, acc);
  }
  return acc;
}

__device__ __forceinline__ float silu_f(float x) {
  const float y = x / (1.0f + expf(-x));
  return __bfloat162float(__float2bfloat16(y));
}

template <uint32_t kNumWarps, bool kSilu = false>
__device__ __forceinline__ float block_amax(const __nv_bfloat16* __restrict__ x, uint32_t n) {
  __shared__ float red[kNumWarps];
  float m = 0.0f;
  for (uint32_t i = threadIdx.x * 8; i < n; i += kNumWarps * 32 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(x + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h[j]);
      if constexpr (kSilu) {
        f.x = silu_f(f.x);
        f.y = silu_f(f.y);
      }
      m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (uint32_t off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
  if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
  __syncthreads();
  m = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kNumWarps; ++i) m = fmaxf(m, red[i]);
  return m;
}

__device__ __forceinline__ uint8_t quant_e4m3(float x, float scale) {
  const float q = fminf(fmaxf(__fdiv_rn(x, scale), -448.0f), 448.0f);
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3));
}

template <uint32_t kRows, uint32_t kNumWarps, uint32_t M, bool kQuant, bool kDual = false>
__global__ void __launch_bounds__(kNumWarps * 32) fp8_gemv_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ alpha,
    const float* __restrict__ alpha2,
    const uint32_t split_row,
    const uint32_t N,
    const uint32_t K,
    float* __restrict__ scale_out) {
  extern __shared__ __align__(16) uint8_t sx[];
  __shared__ float s_alpha0;
  __shared__ float s_alpha1;

  const uint32_t tid = threadIdx.x;
  if constexpr (kQuant) {
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    const float scale = fmaxf(block_amax<kNumWarps>(xb, M * K) * (1.0f / 448.0f), 1e-12f);
    for (uint32_t i = tid * 8; i < M * K; i += kNumWarps * 32 * 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(xb + i);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
      uint2 packed;
      uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        pb[2 * j] = quant_e4m3(f.x, scale);
        pb[2 * j + 1] = quant_e4m3(f.y, scale);
      }
      *reinterpret_cast<uint2*>(sx + i) = packed;
    }
    if (tid == 0) {
      s_alpha0 = scale * *alpha;
      if constexpr (kDual) s_alpha1 = scale * *alpha2;
      if (blockIdx.x == 0 && scale_out != nullptr) scale_out[0] = scale;
    }
  } else {
    for (uint32_t i = tid * kVec; i < M * K; i += kNumWarps * 32 * kVec) {
      *reinterpret_cast<float4*>(sx + i) = *reinterpret_cast<const float4*>(x + i);
    }
  }
  __syncthreads();

  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t r0 = (blockIdx.x * kNumWarps + warp) * kRows;
  if (r0 >= N) return;

  float acc[kRows][M];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) acc[r][m] = 0.0f;
  }

  for (uint32_t k = lane * kVec; k < K; k += 32 * kVec) {
    float4 xv[M];
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) {
      xv[m] = *reinterpret_cast<const float4*>(sx + m * K + k);
    }
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      if (r0 + r < N) {
        const float4 wv = __ldcs(reinterpret_cast<const float4*>(w + static_cast<size_t>(r0 + r) * K + k));
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) acc[r][m] += dot16(wv, xv[m]);
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) {
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        acc[r][m] += __shfl_down_sync(0xffffffff, acc[r][m], off);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      const uint32_t row = r0 + r;
      if (row < N) {
        if constexpr (kDual) {
          const bool first = (row < split_row);
          const float a = first ? s_alpha0 : s_alpha1;
          const size_t base = first ? 0 : static_cast<size_t>(M) * split_row;
          const size_t stride = first ? split_row : (N - split_row);
          const size_t col = first ? row : (row - split_row);
#pragma unroll
          for (uint32_t m = 0; m < M; ++m) {
            out[base + static_cast<size_t>(m) * stride + col] = __float2bfloat16(acc[r][m] * a);
          }
        } else {
          const float a = kQuant ? s_alpha0 : *alpha;
#pragma unroll
          for (uint32_t m = 0; m < M; ++m) {
            out[static_cast<size_t>(m) * N + row] = __float2bfloat16(acc[r][m] * a);
          }
        }
      }
    }
  }
}

template <uint32_t kRows, uint32_t kNumWarps, uint32_t M, bool kSilu>
__global__ void __launch_bounds__(kNumWarps * 32) fp8_gemv_k256_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ wscale,
    const uint32_t N) {
  constexpr uint32_t K = 256;
  __shared__ __align__(16) uint8_t sx[M * K];
  __shared__ float s_alpha;

  const uint32_t tid = threadIdx.x;
  const float scale = fmaxf(block_amax<kNumWarps, kSilu>(x, M * K) * (1.0f / 448.0f), 1e-12f);
  for (uint32_t i = tid * 8; i < M * K; i += kNumWarps * 32 * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(x + i);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint2 packed;
    uint8_t* pb = reinterpret_cast<uint8_t*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(h[j]);
      if constexpr (kSilu) {
        f.x = silu_f(f.x);
        f.y = silu_f(f.y);
      }
      pb[2 * j] = quant_e4m3(f.x, scale);
      pb[2 * j + 1] = quant_e4m3(f.y, scale);
    }
    *reinterpret_cast<uint2*>(sx + i) = packed;
  }
  if (tid == 0) s_alpha = scale * *wscale;
  __syncthreads();

  const uint32_t hw = tid >> 4;
  const uint32_t lane16 = tid & 15;
  const uint32_t r0 = (blockIdx.x * (kNumWarps * 2) + hw) * kRows;
  if (r0 >= N) return;

  float4 xv[M];
#pragma unroll
  for (uint32_t m = 0; m < M; ++m) {
    xv[m] = *reinterpret_cast<const float4*>(sx + m * K + lane16 * kVec);
  }
  const float a = s_alpha;
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    const uint32_t row = r0 + r;
    if (row < N) {
      const float4 wv = __ldcs(reinterpret_cast<const float4*>(w + static_cast<size_t>(row) * K + lane16 * kVec));
      float acc[M];
#pragma unroll
      for (uint32_t m = 0; m < M; ++m) acc[m] = dot16(wv, xv[m]);
#pragma unroll
      for (uint32_t m = 0; m < M; ++m) {
#pragma unroll
        for (uint32_t off = 8; off > 0; off >>= 1) {
          acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
        }
      }
      if (lane16 == 0) {
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
          out[static_cast<size_t>(m) * N + row] = __float2bfloat16(acc[m] * a);
        }
      }
    }
  }
}

template <uint32_t kRows, uint32_t kNumWarps, uint32_t M, bool kQuant, bool kDual = false>
void launch(torch::Tensor out, torch::Tensor x, torch::Tensor w,
            const float* alpha, const float* alpha2, uint32_t split_row,
            uint32_t N, uint32_t K, float* scale_out) {
  constexpr uint32_t rows_per_block = kRows * kNumWarps;
  const uint32_t blocks = (N + rows_per_block - 1) / rows_per_block;
  const size_t smem = static_cast<size_t>(M) * K;
  if (smem > 44 * 1024) {
    static size_t configured = 0;
    if (smem > configured) {
      cudaFuncSetAttribute(
          fp8_gemv_kernel<kRows, kNumWarps, M, kQuant, kDual>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem));
      configured = smem;
    }
  }
  fp8_gemv_kernel<kRows, kNumWarps, M, kQuant, kDual><<<blocks, kNumWarps * 32, smem, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<const uint8_t*>(x.data_ptr()),
      static_cast<const uint8_t*>(w.data_ptr()),
      alpha, alpha2, split_row, N, K, scale_out);
}

template <uint32_t M, bool kSilu>
void launch_k256(torch::Tensor out, torch::Tensor x, torch::Tensor w, const float* wscale, uint32_t N) {
  constexpr uint32_t kNumWarps = 8;
  constexpr uint32_t kRows = (M <= 4) ? 2 : 1;
  constexpr uint32_t rows_per_block = kRows * (kNumWarps * 2);
  const uint32_t blocks = (N + rows_per_block - 1) / rows_per_block;
  fp8_gemv_k256_kernel<kRows, kNumWarps, M, kSilu><<<blocks, kNumWarps * 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      static_cast<const uint8_t*>(w.data_ptr()),
      wscale, N);
}

}  // namespace

torch::Tensor fp8_gemv_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor alpha) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && alpha.is_cuda());
  TORCH_CHECK(x.dtype() == at::kFloat8_e4m3fn && w.dtype() == at::kFloat8_e4m3fn);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && alpha.dtype() == at::kFloat);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be 1..9");
  TORCH_CHECK(K % (32 * kVec) == 0 && K <= kMaxK, "K must be a multiple of 512 and <= 8192");
  TORCH_CHECK(w.size(1) == K);
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const float* ap = alpha.data_ptr<float>();
    const bool wide = N >= 8192;
#define DISPATCH_M_LOW(MM)                                                                   \
  if (M == MM) {                                                                             \
    if (wide) launch<2, 8, MM, false>(out, x, w, ap, nullptr, 0, N, K, nullptr);        \
    else launch<1, 8, MM, false>(out, x, w, ap, nullptr, 0, N, K, nullptr);                  \
  }
#define DISPATCH_M_HI(MM)                                                                    \
  if (M == MM) {                                                                             \
    launch<1, 8, MM, false>(out, x, w, ap, nullptr, 0, N, K, nullptr);                  \
  }
  DISPATCH_M_LOW(1) DISPATCH_M_LOW(2) DISPATCH_M_LOW(3) DISPATCH_M_LOW(4)
  DISPATCH_M_HI(5) DISPATCH_M_HI(6) DISPATCH_M_HI(7) DISPATCH_M_HI(8) DISPATCH_M_HI(9)
#undef DISPATCH_M_LOW
#undef DISPATCH_M_HI
  return out;
}

torch::Tensor fp8_gemv_quant(torch::Tensor x, torch::Tensor w, torch::Tensor wscale, c10::optional<torch::Tensor> scale_out) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && wscale.is_cuda());
  TORCH_CHECK(x.dtype() == at::kBFloat16 && w.dtype() == at::kFloat8_e4m3fn && wscale.dtype() == at::kFloat);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && wscale.numel() == 1);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be 1..9");
  TORCH_CHECK(K % (32 * kVec) == 0 && K <= kMaxK, "K must be a multiple of 512 and <= 8192");
  TORCH_CHECK(w.size(1) == K);
  float* sp = nullptr;
  if (scale_out.has_value()) {
    TORCH_CHECK(scale_out->is_cuda() && scale_out->dtype() == at::kFloat && scale_out->numel() >= 1);
    sp = scale_out->data_ptr<float>();
  }
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const float* ap = wscale.data_ptr<float>();
    const bool wide = N >= 8192;
#define DISPATCH_M_LOW(MM)                                                                   \
  if (M == MM) {                                                                             \
    if (wide && MM <= 2) launch<2, 8, MM, true>(out, x, w, ap, nullptr, 0, N, K, sp);        \
    else launch<1, 8, MM, true>(out, x, w, ap, nullptr, 0, N, K, sp);                        \
  }
#define DISPATCH_M_HI(MM)                                                                    \
  if (M == MM) {                                                                             \
    launch<1, 8, MM, true>(out, x, w, ap, nullptr, 0, N, K, sp);                        \
  }
  DISPATCH_M_LOW(1) DISPATCH_M_LOW(2) DISPATCH_M_LOW(3) DISPATCH_M_LOW(4)
  DISPATCH_M_HI(5) DISPATCH_M_HI(6) DISPATCH_M_HI(7) DISPATCH_M_HI(8) DISPATCH_M_HI(9)
#undef DISPATCH_M_LOW
#undef DISPATCH_M_HI
  return out;
}

torch::Tensor fp8_gemv_quant_dual(torch::Tensor x, torch::Tensor w, torch::Tensor wscale1, torch::Tensor wscale2, int64_t split_row) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && wscale1.is_cuda() && wscale2.is_cuda());
  TORCH_CHECK(x.dtype() == at::kBFloat16 && w.dtype() == at::kFloat8_e4m3fn);
  TORCH_CHECK(wscale1.dtype() == at::kFloat && wscale2.dtype() == at::kFloat);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && wscale1.numel() == 1 && wscale2.numel() == 1);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= kMaxM, "M must be 1..9");
  TORCH_CHECK(K % (32 * kVec) == 0 && K <= kMaxK, "K must be a multiple of 512 and <= 8192");
  TORCH_CHECK(w.size(1) == K && split_row > 0 && split_row < static_cast<int64_t>(N));
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const float* a1 = wscale1.data_ptr<float>();
  const float* a2 = wscale2.data_ptr<float>();
  const uint32_t sr = static_cast<uint32_t>(split_row);
#define DISPATCH_D_LOW(MM) if (M == MM) launch<1, 8, MM, true, true>(out, x, w, a1, a2, sr, N, K, nullptr);
#define DISPATCH_D_HI(MM)  if (M == MM) launch<1, 8, MM, true, true>(out, x, w, a1, a2, sr, N, K, nullptr);
  DISPATCH_D_LOW(1) DISPATCH_D_LOW(2) DISPATCH_D_LOW(3) DISPATCH_D_LOW(4)
  DISPATCH_D_HI(5) DISPATCH_D_HI(6) DISPATCH_D_HI(7) DISPATCH_D_HI(8) DISPATCH_D_HI(9)
#undef DISPATCH_D_LOW
#undef DISPATCH_D_HI
  return out;
}

torch::Tensor fp8_gemv_quant_k256(torch::Tensor x, torch::Tensor w, torch::Tensor wscale, bool silu) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && wscale.is_cuda());
  TORCH_CHECK(x.dtype() == at::kBFloat16 && w.dtype() == at::kFloat8_e4m3fn && wscale.dtype() == at::kFloat);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && wscale.numel() == 1);
  const uint32_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M >= 1 && M <= 17, "M must be 1..17");
  TORCH_CHECK(K == 256 && w.size(1) == 256, "K must be 256");
  auto out = torch::empty({M, N}, x.options().dtype(at::kBFloat16));
  const float* ap = wscale.data_ptr<float>();
#define DISPATCH_K256(MM)                                \
  if (M == MM) {                                         \
    if (silu) launch_k256<MM, true>(out, x, w, ap, N);   \
    else launch_k256<MM, false>(out, x, w, ap, N);       \
  }
  DISPATCH_K256(1) DISPATCH_K256(2) DISPATCH_K256(3) DISPATCH_K256(4)
  DISPATCH_K256(5) DISPATCH_K256(6) DISPATCH_K256(7) DISPATCH_K256(8) DISPATCH_K256(9)
  DISPATCH_K256(10) DISPATCH_K256(11) DISPATCH_K256(12) DISPATCH_K256(13)
  DISPATCH_K256(14) DISPATCH_K256(15) DISPATCH_K256(16) DISPATCH_K256(17)
#undef DISPATCH_K256
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fp8_gemv", &fp8_gemv_cuda, "FP8 GEMV (SM120/SM121, M=1..9)");
  m.def("fp8_gemv_quant", &fp8_gemv_quant, "FP8 GEMV with fused dynamic E4M3 quantization (M=1..9)");
  m.def("fp8_gemv_quant_dual", &fp8_gemv_quant_dual, "Dual-scale fused FP8 GEMV with dynamic E4M3 quantization (M=1..9)");
  m.def("fp8_gemv_quant_k256", &fp8_gemv_quant_k256, "Half-warp K=256 FP8 GEMV with optional fused SiLU (M=1..9)");
}
