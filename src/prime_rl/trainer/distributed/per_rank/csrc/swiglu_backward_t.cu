#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

namespace prime_swiglu_t {

constexpr int kRows = 128;
constexpr int kCols = 64;
constexpr int kThreads = 256;
constexpr float kFp8Max = 448.0f;
constexpr float kAmaxFloor = 1e-30f;
constexpr int kGradStride = kCols + 2;
constexpr int kGradSmem = 2 * kRows * 2 * kGradStride * sizeof(__nv_bfloat16);
constexpr int kActSmem = kRows * kGradStride * sizeof(float);
constexpr int kAmaxSmem = 2 * kRows * sizeof(float);

__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float fp8_to_float(uint8_t v) {
  __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(v), __NV_E4M3);
  return __half2float(__half(h));
}

__device__ __forceinline__ uint16_t quant2(float a, float b, float inv) {
  return static_cast<uint16_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(__fmul_rn(a, inv), __fmul_rn(b, inv)), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float nan_max(float a, float b) {
  float y;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ int swizzle(int row, int col) { return col ^ (((row >> 4) & 7) << 2); }

__device__ __forceinline__ float scale_of(float amax) { return __fdiv_rn(nan_max(amax, kAmaxFloor), kFp8Max); }

__device__ __forceinline__ float pow2_ceil(float scale) {
  const uint32_t bits = __float_as_uint(scale);
  return (bits & 0x7fffffu) && !isnan(scale) ? __uint_as_float((bits & 0x7f800000u) + 0x800000u) : scale;
}

struct TransposedLayout {
  int64_t base, stride, pos;

  __device__ __forceinline__ TransposedLayout(int64_t global_rows, int start, int64_t k, int first, int64_t cols)
      : base(global_rows ? 0 : static_cast<int64_t>(start) * cols),
        stride(global_rows ? global_rows : k),
        pos(global_rows ? first : first - start) {}

  __device__ __forceinline__ int64_t at(int64_t channel) const { return base + channel * stride + pos; }
};

__global__ void __launch_bounds__(kThreads, 2) swiglu_backward_t_kernel(
    const uint8_t* __restrict__ preact_q, const float* __restrict__ preact_scale,
    const __nv_bfloat16* __restrict__ grad_act, const float* __restrict__ row_scores,
    const int* __restrict__ expert_of_row, const int* __restrict__ cu, uint8_t* __restrict__ grad_q,
    float* __restrict__ grad_scale, uint8_t* __restrict__ grad_t, float* __restrict__ grad_t_scale,
    uint8_t* __restrict__ act_t, float* __restrict__ act_t_scale, float* __restrict__ dots_part, int row0,
    int width, int64_t scale_stride, int64_t total_rows, int64_t global_rows) {
  extern __shared__ __align__(16) uint8_t smem[];
  auto s_grads = reinterpret_cast<__nv_bfloat16(*)[kGradStride]>(smem);
  auto s_act = reinterpret_cast<float(*)[kGradStride]>(smem + kGradSmem);
  auto s_amax = reinterpret_cast<float(*)[kRows]>(smem + kGradSmem + kActSmem);

  constexpr int kRowsPerThread = 4;
  const int t = threadIdx.x;
  const int first = row0 + blockIdx.x * kRows;
  const int piece = t & 7;
  auto row_of = [&](int i) { return 16 * (t >> 5) + kRowsPerThread * i + ((t >> 3) & 3); };
  float score[kRowsPerThread];
#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) score[i] = row_scores[first + row_of(i)];
  const int expert = expert_of_row[first];
  const int start = cu[expert];
  const int64_t k = cu[expert + 1] - start;
  const TransposedLayout grad_layout(global_rows, start, k, first, 2 * width);
  const TransposedLayout act_layout(global_rows, start, k, first, width);
  const int64_t block = first / kRows;
  const int chunks = width / kCols;
  constexpr int kChunksPerSplit = 2;
  const int splits = chunks / kChunksPerSplit;
  const int chunk_begin = kChunksPerSplit * (blockIdx.y * splits / gridDim.y);
  const int chunk_end = kChunksPerSplit * ((blockIdx.y + 1) * splits / gridDim.y);
  auto gate_offset = [&](int chunk) { return 4 * kCols * (chunk / 2) + kCols * (chunk % 2); };
  uint2 gq_next[kRowsPerThread], uq_next[kRowsPerThread];
  uint4 ga_next[kRowsPerThread];
  float g_scale_next[kRowsPerThread], u_scale_next[kRowsPerThread];
  auto prefetch = [&](int chunk) {
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      const int64_t row = first + row_of(i);
      const uint8_t* gate_q = preact_q + row * 2 * width + gate_offset(chunk);
      gq_next[i] = reinterpret_cast<const uint2*>(gate_q)[piece];
      uq_next[i] = reinterpret_cast<const uint2*>(gate_q + 2 * kCols)[piece];
      ga_next[i] = reinterpret_cast<const uint4*>(grad_act + (row - row0) * width + chunk * kCols)[piece];
      g_scale_next[i] = preact_scale[row * chunks + (chunk & ~1)];
      u_scale_next[i] = preact_scale[row * chunks + (chunk | 1)];
    }
  };
  prefetch(chunk_begin);
  const int segment = t & 7;
  auto column_scale = [&](const float (&v)[16]) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = nan_max(amax, fabsf(v[i]));
    amax = nan_max(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = nan_max(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = nan_max(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    return scale_of(amax);
  };
  auto quantize = [&](const float (&v)[16], float scale) {
    const float inv = __fdiv_rn(1.0f, scale);
    uint4 out;
    uint16_t* out16 = reinterpret_cast<uint16_t*>(&out);
#pragma unroll
    for (int i = 0; i < 8; ++i) out16[i] = quant2(v[2 * i], v[2 * i + 1], inv);
    return out;
  };
  auto quantize_row = [&](const __nv_bfloat16* row_vals, int r, float inv) {
    uint2 out;
    uint16_t* out16 = reinterpret_cast<uint16_t*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(row_vals + swizzle(r, 8 * piece + 2 * j));
      out16[j] = quant2(__low2float(pair), __high2float(pair), inv);
    }
    return out;
  };
  for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
    uint2 gq[kRowsPerThread], uq[kRowsPerThread];
    uint4 ga[kRowsPerThread];
    float g_scale[kRowsPerThread], u_scale[kRowsPerThread];
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      gq[i] = gq_next[i];
      uq[i] = uq_next[i];
      ga[i] = ga_next[i];
      g_scale[i] = g_scale_next[i];
      u_scale[i] = u_scale_next[i];
    }
    if (chunk + 1 < chunk_end) prefetch(chunk + 1);
    const int parity = chunk & 1;
    auto s_gate = s_grads + parity * 2 * kRows;
    auto s_up = s_gate + kRows;
#pragma unroll
    for (int i = 0; i < kRowsPerThread; ++i) {
      const int r = row_of(i);
      const uint8_t* gate_bytes = reinterpret_cast<const uint8_t*>(&gq[i]);
      const uint8_t* up_bytes = reinterpret_cast<const uint8_t*>(&uq[i]);
      const __nv_bfloat16* ga_vals = reinterpret_cast<const __nv_bfloat16*>(&ga[i]);
      float dots = 0.0f, g_amax = 0.0f, u_amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float gate = __fmul_rn(fp8_to_float(gate_bytes[j]), g_scale[i]);
        const float up = __fmul_rn(fp8_to_float(up_bytes[j]), u_scale[i]);
        const float g = __bfloat162float(ga_vals[j]);
        const float sigmoid =
            div_full(1.0f, __fadd_rn(ex2_approx(__fmul_rn(gate, __int_as_float(0xBFB8AA3B))), 1.0f));
        const float silu = __fmul_rn(gate, sigmoid);
        const float act = __fmul_rn(silu, up);
        dots = __fadd_rn(dots, __fmul_rn(g, act));
        const int col = 8 * piece + j;
        s_act[r][swizzle(r, col)] = __fmul_rn(act, score[i]);
        const float gs = __fmul_rn(g, score[i]);
        const float dgate = __fmul_rn(__fmul_rn(__fmul_rn(gs, up), sigmoid),
                                      __fadd_rn(1.0f, __fmul_rn(gate, __fsub_rn(1.0f, sigmoid))));
        const __nv_bfloat16 dgate16 = __float2bfloat16_rn(dgate);
        const __nv_bfloat16 dup16 = __float2bfloat16_rn(__fmul_rn(gs, silu));
        s_gate[r][swizzle(r, col)] = dgate16;
        s_up[r][swizzle(r, col)] = dup16;
        g_amax = nan_max(g_amax, fabsf(__bfloat162float(dgate16)));
        u_amax = nan_max(u_amax, fabsf(__bfloat162float(dup16)));
      }
#pragma unroll
      for (int lane_mask = 1; lane_mask < 8; lane_mask <<= 1) {
        g_amax = nan_max(g_amax, __shfl_xor_sync(0xffffffff, g_amax, lane_mask));
        u_amax = nan_max(u_amax, __shfl_xor_sync(0xffffffff, u_amax, lane_mask));
        dots = __fadd_rn(dots, __shfl_xor_sync(0xffffffff, dots, lane_mask));
      }
      if (piece == 0) {
        s_amax[0][r] = parity ? nan_max(s_amax[0][r], g_amax) : g_amax;
        s_amax[1][r] = parity ? nan_max(s_amax[1][r], u_amax) : u_amax;
        dots_part[chunk * total_rows + first + r - row0] = dots;
      }
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int c = (t >> 3) + 32 * (pass & 1);
      float v[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int r = 16 * segment + i;
        const int sc = swizzle(r, c);
        v[i] = __bfloat162float(pass < 2 ? s_gate[r][sc] : s_up[r][sc]);
      }
      const float scale = column_scale(v);
      const int64_t ch = (pass < 2 ? 0 : width) + chunk * kCols + c;
      *reinterpret_cast<uint4*>(grad_t + grad_layout.at(ch) + 16 * segment) = quantize(v, scale);
      if (segment == 0) grad_t_scale[block * 2 * width + ch] = scale;
    }
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int c = (t >> 3) + 32 * pass;
      float v[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int r = 16 * segment + i;
        v[i] = s_act[r][swizzle(r, c)];
      }
      const int64_t channel = chunk * kCols + c;
      const float scale = column_scale(v);
      *reinterpret_cast<uint4*>(act_t + act_layout.at(channel) + 16 * segment) = quantize(v, scale);
      if (segment == 0) act_t_scale[block * width + channel] = scale;
    }
    if (parity == 1) {
#pragma unroll
      for (int i = 0; i < kRowsPerThread; ++i) {
        const int r = row_of(i);
        const int64_t row = first + r;
        const float gate_scale = scale_of(s_amax[0][r]), up_scale = scale_of(s_amax[1][r]);
        const float gate_inv = __fdiv_rn(1.0f, gate_scale), up_inv = __fdiv_rn(1.0f, up_scale);
        uint8_t* out = grad_q + row * 2 * width + gate_offset(chunk - 1);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const auto s_half = s_grads + half * 2 * kRows;
          reinterpret_cast<uint2*>(out + half * kCols)[piece] = quantize_row(s_half[r], r, gate_inv);
          reinterpret_cast<uint2*>(out + 2 * kCols + half * kCols)[piece] = quantize_row(s_half[kRows + r], r, up_inv);
        }
        if (piece == 0) {
          grad_scale[(chunk - 1) * scale_stride + row] = gate_scale;
          grad_scale[chunk * scale_stride + row] = up_scale;
        }
      }
    }
    __syncthreads();
  }
}


constexpr int kGatherCols = 128;
constexpr int kGatherStride = kGatherCols + 8;

__device__ __forceinline__ int gather_swizzle(int row, int col) { return col ^ (((row >> 4) & 7) << 3); }

__global__ void __launch_bounds__(kThreads, 2) gather_quant_t_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ token_of_row, const int* __restrict__ expert_of_row,
    const int* __restrict__ cu, uint8_t* __restrict__ out_t, float* __restrict__ out_t_scale, int row0, int cols,
    int64_t global_rows) {
  constexpr int kRowsPerLoad = 2, kLoads = kRows / (kRowsPerLoad * kThreads / 32);
  __shared__ __align__(16) __nv_bfloat16 tile[kRows][kGatherStride];
  const int t = threadIdx.x;
  const int first = row0 + blockIdx.x * kRows;
  const int col_block = blockIdx.y;
  {
    const int warp = t >> 5, lane = t & 31, piece = lane & 15;
    auto row_of = [&](int i) { return kRowsPerLoad * (kLoads * warp + i) + (lane >> 4); };
    uint4 v[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int64_t token = token_of_row[first + row_of(i)];
      const int64_t read = max(token, int64_t{0});
      const uint4 loaded = reinterpret_cast<const uint4*>(x + read * cols + col_block * kGatherCols)[piece];
      v[i] = token < 0 ? make_uint4(0, 0, 0, 0) : loaded;
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int r = row_of(i);
      *reinterpret_cast<uint4*>(&tile[r][gather_swizzle(r, 8 * piece)]) = v[i];
    }
  }
  __syncthreads();
  const int expert = expert_of_row[first];
  const int start = cu[expert];
  const TransposedLayout layout(global_rows, start, cu[expert + 1] - start, first, cols);
  const int64_t block = first / kRows;
  const int segment = t & 7;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int c = (t >> 3) + 32 * pass;
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int r = 16 * segment + i;
      v[i] = __bfloat162float(tile[r][gather_swizzle(r, c)]);
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = nan_max(amax, fabsf(v[i]));
    amax = nan_max(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = nan_max(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = nan_max(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    const float scale = scale_of(amax);
    const float inv = __fdiv_rn(1.0f, scale);
    uint4 q;
    uint16_t* q16 = reinterpret_cast<uint16_t*>(&q);
#pragma unroll
    for (int i = 0; i < 8; ++i) q16[i] = quant2(v[2 * i], v[2 * i + 1], inv);
    const int64_t channel = col_block * kGatherCols + c;
    *reinterpret_cast<uint4*>(out_t + layout.at(channel) + 16 * segment) = q;
    if (segment == 0) out_t_scale[block * cols + channel] = scale;
  }
}

__device__ __forceinline__ int chunk_swizzle(int row, int chunk) { return chunk ^ ((row ^ (row >> 4)) & 7); }

__global__ void __launch_bounds__(kThreads, 3) gather_fp8_t_kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ x_scale, const int* __restrict__ token_of_row,
    uint8_t* __restrict__ out_t, float* __restrict__ out_t_scale, int cols, int64_t global_rows) {
  constexpr int kRowsPerLoad = 2, kLoads = kRows / (kRowsPerLoad * kThreads / 32);
  __shared__ __align__(16) uint8_t tile[kRows][kGatherCols];
  const int t = threadIdx.x;
  const int warp = t >> 5, lane = t & 31;
  const int first = blockIdx.x * kRows;
  const int col_block = blockIdx.y;
  const int piece = lane & 15;
  const int blocks_per_row = cols / kGatherCols;
  auto row_of = [&](int i) { return kRowsPerLoad * (kLoads * warp + i) + (lane >> 4); };
  float vals[kLoads][8];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    const int64_t token = token_of_row[first + row_of(i)];
    const int64_t read = max(token, int64_t{0});
    const uint2 loaded = reinterpret_cast<const uint2*>(x + read * cols + col_block * kGatherCols)[piece];
    const uint2 raw = token < 0 ? make_uint2(0, 0) : loaded;
    const float loaded_scale = x_scale[read * blocks_per_row + col_block];
    const float scale = token < 0 ? 0.0f : loaded_scale;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) vals[i][j] = __fmul_rn(fp8_to_float(bytes[j]), scale);
  }
  {
    __shared__ __align__(16) float s_col_amax[kThreads / 32][kGatherCols];
    __shared__ __align__(16) float s_inv[kGatherCols];
    float col_amax[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      col_amax[j] = 0.0f;
#pragma unroll
      for (int i = 0; i < kLoads; ++i) col_amax[j] = nan_max(col_amax[j], fabsf(vals[i][j]));
      col_amax[j] = nan_max(col_amax[j], __shfl_xor_sync(0xffffffff, col_amax[j], 16));
    }
    if (lane < 16) {
      float4* part = reinterpret_cast<float4*>(&s_col_amax[warp][8 * piece]);
      part[0] = make_float4(col_amax[0], col_amax[1], col_amax[2], col_amax[3]);
      part[1] = make_float4(col_amax[4], col_amax[5], col_amax[6], col_amax[7]);
    }
    __syncthreads();
    if (t < kGatherCols) {
      float amax = 0.0f;
#pragma unroll
      for (int w = 0; w < kThreads / 32; ++w) amax = nan_max(amax, s_col_amax[w][t]);
      const float scale = pow2_ceil(scale_of(amax));
      s_inv[t] = __fdiv_rn(1.0f, scale);
      out_t_scale[(first / kRows) * cols + col_block * kGatherCols + t] = scale;
    }
    __syncthreads();
    float inv[8];
    *reinterpret_cast<float4*>(&inv[0]) = reinterpret_cast<const float4*>(&s_inv[8 * piece])[0];
    *reinterpret_cast<float4*>(&inv[4]) = reinterpret_cast<const float4*>(&s_inv[8 * piece])[1];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      uint2 q;
      uint16_t* q16 = reinterpret_cast<uint16_t*>(&q);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float a = __fmul_rn(vals[i][2 * j], inv[2 * j]), b = __fmul_rn(vals[i][2 * j + 1], inv[2 * j + 1]);
        q16[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
      }
      const int r = row_of(i);
      *reinterpret_cast<uint2*>(&tile[r][16 * chunk_swizzle(r, piece >> 1) + 8 * (piece & 1)]) = q;
    }
  }
  __syncthreads();
  const int segment = lane & 7, word = lane >> 3;
  uint32_t w[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int rr = 16 * segment + i;
    w[i] = *reinterpret_cast<const uint32_t*>(&tile[rr][16 * chunk_swizzle(rr, warp) + 4 * word]);
  }
  uint4 out[4];
  uint32_t* out32 = reinterpret_cast<uint32_t*>(out);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t lo_ab = __byte_perm(w[4 * k], w[4 * k + 1], 0x5140), hi_ab = __byte_perm(w[4 * k], w[4 * k + 1], 0x7362);
    const uint32_t lo_cd = __byte_perm(w[4 * k + 2], w[4 * k + 3], 0x5140);
    const uint32_t hi_cd = __byte_perm(w[4 * k + 2], w[4 * k + 3], 0x7362);
    out32[0 * 4 + k] = __byte_perm(lo_ab, lo_cd, 0x5410);
    out32[1 * 4 + k] = __byte_perm(lo_ab, lo_cd, 0x7632);
    out32[2 * 4 + k] = __byte_perm(hi_ab, hi_cd, 0x5410);
    out32[3 * 4 + k] = __byte_perm(hi_ab, hi_cd, 0x7632);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int64_t channel = col_block * kGatherCols + 16 * warp + 4 * word + j;
    *reinterpret_cast<uint4*>(out_t + channel * global_rows + first + 16 * segment) = out[j];
  }
}

}  // namespace prime_swiglu_t

void swiglu_backward_t(const torch::Tensor& preact_q, const torch::Tensor& preact_scale,
                       const torch::Tensor& grad_act, const torch::Tensor& row_scores,
                       const torch::Tensor& expert_of_row, const torch::Tensor& cu, torch::Tensor& grad_q,
                       torch::Tensor& grad_scale_buffer, torch::Tensor& grad_t, torch::Tensor& grad_t_scale,
                       torch::Tensor& act_t, torch::Tensor& act_t_scale, torch::Tensor& dots_part, int64_t row0,
                       int64_t groups, int64_t global_rows) {
  const int64_t rows = grad_act.size(0), width = grad_act.size(1);
  TORCH_CHECK(rows % prime_swiglu_t::kRows == 0 && width % prime_swiglu_t::kCols == 0);
  TORCH_CHECK(row0 % prime_swiglu_t::kRows == 0);
  TORCH_CHECK(global_rows > 0 && width % (2 * prime_swiglu_t::kCols) == 0,
              "the SwiGLU backward needs the token-contiguous layout and a width divisible by 128");
  c10::cuda::CUDAGuard guard(grad_act.device());
  const int smem = prime_swiglu_t::kGradSmem + prime_swiglu_t::kActSmem + prime_swiglu_t::kAmaxSmem;
  const auto kernel = prime_swiglu_t::swiglu_backward_t_kernel;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  dim3 grid(rows / prime_swiglu_t::kRows, groups);
  kernel<<<grid, prime_swiglu_t::kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(preact_q.data_ptr()), preact_scale.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(grad_act.data_ptr()), row_scores.data_ptr<float>(),
      expert_of_row.data_ptr<int>(), cu.data_ptr<int>(), reinterpret_cast<uint8_t*>(grad_q.data_ptr()),
      grad_scale_buffer.data_ptr<float>(), reinterpret_cast<uint8_t*>(grad_t.data_ptr()),
      grad_t_scale.data_ptr<float>(), reinterpret_cast<uint8_t*>(act_t.data_ptr()), act_t_scale.data_ptr<float>(),
      dots_part.data_ptr<float>(), static_cast<int>(row0), static_cast<int>(width), grad_scale_buffer.stride(0),
      dots_part.size(1), global_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_quant_t(const torch::Tensor& x, const torch::Tensor& token_of_row, const torch::Tensor& expert_of_row,
                    const torch::Tensor& cu, torch::Tensor& out_t, torch::Tensor& out_t_scale, int64_t row0,
                    int64_t rows, int64_t global_rows) {
  const int64_t cols = x.size(1);
  TORCH_CHECK(rows % prime_swiglu_t::kRows == 0 && cols % prime_swiglu_t::kGatherCols == 0 &&
              row0 % prime_swiglu_t::kRows == 0);
  c10::cuda::CUDAGuard guard(x.device());
  dim3 grid(rows / prime_swiglu_t::kRows, cols / prime_swiglu_t::kGatherCols);
  prime_swiglu_t::gather_quant_t_kernel<<<grid, prime_swiglu_t::kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), token_of_row.data_ptr<int>(), expert_of_row.data_ptr<int>(),
      cu.data_ptr<int>(), reinterpret_cast<uint8_t*>(out_t.data_ptr()), out_t_scale.data_ptr<float>(),
      static_cast<int>(row0), static_cast<int>(cols), global_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_fp8_t(const torch::Tensor& x, const torch::Tensor& x_scale, const torch::Tensor& token_of_row,
                  torch::Tensor& out_t, torch::Tensor& out_t_scale) {
  const int64_t rows = token_of_row.size(0), cols = x.size(1);
  TORCH_CHECK(x.scalar_type() == torch::kFloat8_e4m3fn && x_scale.scalar_type() == torch::kFloat);
  TORCH_CHECK(x.is_contiguous() && x_scale.is_contiguous() && x_scale.size(1) == cols / prime_swiglu_t::kGatherCols);
  TORCH_CHECK(rows % prime_swiglu_t::kRows == 0 && cols % prime_swiglu_t::kGatherCols == 0);
  TORCH_CHECK(out_t.size(1) == rows, "the token-contiguous output spans every padded row");
  TORCH_CHECK(out_t_scale.size(0) == rows / prime_swiglu_t::kRows);
  c10::cuda::CUDAGuard guard(x.device());
  dim3 grid(rows / prime_swiglu_t::kRows, cols / prime_swiglu_t::kGatherCols);
  prime_swiglu_t::gather_fp8_t_kernel<<<grid, prime_swiglu_t::kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(x.data_ptr()), x_scale.data_ptr<float>(), token_of_row.data_ptr<int>(),
      reinterpret_cast<uint8_t*>(out_t.data_ptr()), out_t_scale.data_ptr<float>(), static_cast<int>(cols), rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("swiglu_backward_t", &swiglu_backward_t);
  module.def("gather_quant_t", &gather_quant_t);
  module.def("gather_fp8_t", &gather_fp8_t);
}
