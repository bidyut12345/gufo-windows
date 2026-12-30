#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/models/ming_image_02/hip/attention.hpp"
#include "src/models/ming_image_02/hip/bf16.hpp"
#include "src/models/ming_image_02/hip/runtime.hpp"

namespace gufo::models::ming_image_02::hip {
namespace {

using B = hip_bfloat16;

constexpr std::size_t kPoolLimitBytes = 8ULL << 30U;

unsigned Blocks(std::size_t count, unsigned threads = 256) {
  return static_cast<unsigned>((count + threads - 1) / threads);
}

__device__ __forceinline__ float ToFloat(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16U);
}

template<bool Maximum>
__device__ float Reduce256(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  if (tid < 128)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 128])
                          : shared[tid] + shared[tid + 128];
  __syncthreads();
  if (tid < 64)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 64])
                          : shared[tid] + shared[tid + 64];
  __syncthreads();
  value = tid < 32 ? (Maximum ? fmaxf(shared[tid], shared[tid + 32])
                              : shared[tid] + shared[tid + 32])
                   : 0.0F;
#pragma unroll
  for (int stride = 16; stride; stride /= 2) {
    const float peer = __shfl_down(value, stride, 32);
    if (tid < stride)
      value = Maximum ? fmaxf(value, peer) : value + peer;
  }
  if (tid == 0)
    shared[0] = value;
  __syncthreads();
  return shared[0];
}

__global__ void FloatToBf16Kernel(const float* x, std::uint16_t* y,
                                  std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(x[i]).data;
}

__global__ void Bf16ToFloatKernel(const std::uint16_t* x, float* y,
                                  std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = ToFloat(x[i]);
}

__device__ __forceinline__ float DecodeFp8E4M3(std::uint8_t bits) {
  const std::uint32_t sign = (bits >> 7U) & 1U;
  const std::uint32_t exp = (bits >> 3U) & 0xFU;
  const std::uint32_t mant = bits & 0x7U;
  if (exp == 15U && mant == 7U)
    return 0.0F;
  const float mag =
      exp == 0U ? ldexpf(static_cast<float>(mant), -9)
                : ldexpf(static_cast<float>(8U + mant), static_cast<int>(exp) - 10);
  return sign ? -mag : mag;
}

__global__ void Int8ToBf16Kernel(const std::int8_t* x, const float* scale,
                                 std::uint16_t* y, std::size_t n, int cols,
                                 std::size_t scale_count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float s = 1.0F;
    if (scale != nullptr && scale_count != 0U)
      s = scale_count == 1U ? scale[0] : scale[i / static_cast<std::size_t>(cols)];
    y[i] = Bf16(static_cast<float>(x[i]) * s).data;
  }
}

__global__ void Int8ConvrotToBf16Kernel(const std::int8_t* x,
                                        const float* scale, std::uint16_t* y,
                                        int rows, int cols,
                                        std::size_t scale_count,
                                        std::uint32_t groupsize) {
  const int row = static_cast<int>(blockIdx.x);
  const int group = static_cast<int>(blockIdx.y);
  const std::uint32_t tid = threadIdx.x;
  if (row >= rows ||
      static_cast<std::size_t>(group + 1) * groupsize >
          static_cast<std::size_t>(cols))
    return;
  const std::size_t offset =
      static_cast<std::size_t>(row) * cols +
      static_cast<std::size_t>(group) * groupsize;
  extern __shared__ float buf[];
  float s = 1.0F;
  if (scale != nullptr && scale_count != 0U)
    s = scale_count == 1U ? scale[0] : scale[row];
  for (std::uint32_t i = tid; i < groupsize; i += blockDim.x)
    buf[i] = static_cast<float>(x[offset + i]) * s;
  __syncthreads();
  for (std::uint32_t stride = 1U; stride < groupsize; stride *= 4U) {
    const std::uint32_t block_idx = tid / stride;
    const std::uint32_t lane_off = tid % stride;
    const std::uint32_t i0 = block_idx * (4U * stride) + lane_off;
    const std::uint32_t i1 = i0 + stride;
    const std::uint32_t i2 = i0 + 2U * stride;
    const std::uint32_t i3 = i0 + 3U * stride;
    const float a = buf[i0];
    const float b = buf[i1];
    const float c = buf[i2];
    const float d = buf[i3];
    const float half_sum = 0.5F * (a + b + c + d);
    buf[i0] = half_sum - d;
    buf[i1] = half_sum - c;
    buf[i2] = half_sum - b;
    buf[i3] = half_sum - a;
    __syncthreads();
  }
  for (std::uint32_t i = tid; i < groupsize; i += blockDim.x)
    y[offset + i] = Bf16(buf[i]).data;
}

__global__ void Fp8E4M3ToBf16Kernel(const std::uint8_t* x, const float* scale,
                                    std::uint16_t* y, std::size_t n, int cols,
                                    std::size_t scale_count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float s = 1.0F;
    if (scale != nullptr && scale_count != 0U)
      s = scale_count == 1U ? scale[0] : scale[i / static_cast<std::size_t>(cols)];
    y[i] = Bf16(DecodeFp8E4M3(x[i]) * s).data;
  }
}

__global__ void SliceCausalConv3dKernel(const std::uint16_t* src,
                                        std::uint16_t* dst, int total_planes,
                                        int kt, int spatial) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(total_planes) * spatial;
  if (idx >= total)
    return;
  const std::size_t plane = idx / spatial;
  const std::size_t s = idx % spatial;
  dst[idx] = src[(plane * kt + (kt - 1)) * spatial + s];
}

__global__ void AddBiasKernel(std::uint16_t* y, const std::uint16_t* bias,
                              int rows, int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (idx < total) {
    const int c = static_cast<int>(idx % cols);
    y[idx] = Bf16(ToFloat(y[idx]) + ToFloat(bias[c])).data;
  }
}

__global__ void RmsNormKernel(const std::uint16_t* x, const std::uint16_t* w,
                              const std::uint16_t* mod_scale, int scale_offset,
                              std::uint16_t* y, int rows, int cols, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;
  __shared__ float shared[256];
  const std::uint16_t* src = x + static_cast<std::size_t>(row) * cols;
  std::uint16_t* dst = y + static_cast<std::size_t>(row) * cols;
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = ToFloat(src[c]);
    sum += v * v;
  }
  const float inv = rsqrtf(Reduce256<false>(sum, shared) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = ToFloat(Bf16(ToFloat(src[c]) * inv).data);
    if (w)
      v = ToFloat(Bf16(v * ToFloat(w[c])).data);
    if (mod_scale) {
      const float s = 1.0F + ToFloat(mod_scale[scale_offset + c]);
      v = ToFloat(Bf16(v * s).data);
    }
    dst[c] = Bf16(v).data;
  }
}

__global__ void LayerNormNoAffineScaleKernel(const std::uint16_t* x,
                                             const std::uint16_t* mod_scale,
                                             std::uint16_t* y, int rows,
                                             int cols, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;
  __shared__ float shared[256];
  const std::uint16_t* src = x + static_cast<std::size_t>(row) * cols;
  std::uint16_t* dst = y + static_cast<std::size_t>(row) * cols;
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    sum += ToFloat(src[c]);
  const float mean = Reduce256<false>(sum, shared) / cols;
  float var = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float d = ToFloat(src[c]) - mean;
    var += d * d;
  }
  const float inv = rsqrtf(Reduce256<false>(var, shared) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float norm = ToFloat(Bf16((ToFloat(src[c]) - mean) * inv).data);
    const float s = 1.0F + ToFloat(mod_scale[c]);
    dst[c] = Bf16(norm * s).data;
  }
}

__global__ void VaeNormKernel(const std::uint16_t* x,
                              const std::uint16_t* gamma, std::uint16_t* y,
                              int rows, int cols) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;
  __shared__ float shared[256];
  const std::uint16_t* src = x + static_cast<std::size_t>(row) * cols;
  std::uint16_t* dst = y + static_cast<std::size_t>(row) * cols;
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = ToFloat(src[c]);
    sum += v * v;
  }
  const float inv = 1.0F / fmaxf(sqrtf(Reduce256<false>(sum, shared)), 1e-12F);
  const float scale = sqrtf(static_cast<float>(cols));
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float norm = ToFloat(Bf16(ToFloat(src[c]) * inv).data);
    const float scaled = ToFloat(Bf16(norm * scale).data);
    dst[c] = Bf16(scaled * ToFloat(gamma[c])).data;
  }
}

__global__ void SiluKernel(const std::uint16_t* x, std::uint16_t* y,
                           std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    B v;
    v.data = x[i];
    y[i] = SiluBf16(v).data;
  }
}

__global__ void SwiGluKernel(const std::uint16_t* gate, const std::uint16_t* up,
                             std::uint16_t* y, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    B g;
    g.data = gate[i];
    const float gv = float(SiluBf16(g));
    y[i] = Bf16(gv * ToFloat(up[i])).data;
  }
}

__global__ void SwiGluChunkedKernel(const std::uint16_t* gate_up,
                                    std::uint16_t* y, int rows, int half_cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * half_cols;
  if (idx < total) {
    const int row = static_cast<int>(idx / half_cols);
    const int col = static_cast<int>(idx % half_cols);
    const std::size_t base = static_cast<std::size_t>(row) * (half_cols * 2);
    B g;
    g.data = gate_up[base + col];
    const float gv = float(SiluBf16(g));
    const float uv = ToFloat(gate_up[base + half_cols + col]);
    y[idx] = Bf16(gv * uv).data;
  }
}

__global__ void AddKernel(const std::uint16_t* a, const std::uint16_t* b,
                          std::uint16_t* y, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(ToFloat(a[i]) + ToFloat(b[i])).data;
}

__global__ void AddTanhGatedKernel(const std::uint16_t* x,
                                   const std::uint16_t* gate_row,
                                   int gate_offset, const std::uint16_t* y_in,
                                   std::uint16_t* out, int rows, int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (idx < total) {
    const int c = static_cast<int>(idx % cols);
    const float g = tanhf(ToFloat(gate_row[gate_offset + c]));
    out[idx] = Bf16(ToFloat(x[idx]) + g * ToFloat(y_in[idx])).data;
  }
}

__global__ void EmbedKernel(const std::uint16_t* table,
                            const std::uint32_t* ids, std::uint16_t* out,
                            int rows, int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (idx < total) {
    const int row = static_cast<int>(idx / cols);
    const int col = static_cast<int>(idx % cols);
    out[idx] = table[static_cast<std::size_t>(ids[row]) * cols + col];
  }
}

__global__ void CopyColsKernel(const std::uint16_t* src, int src_cols,
                               int src_offset, std::uint16_t* dst, int dst_cols,
                               int dst_offset, int rows, int count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * count;
  if (idx < total) {
    const int r = static_cast<int>(idx / count);
    const int c = static_cast<int>(idx % count);
    dst[static_cast<std::size_t>(r) * dst_cols + dst_offset + c] =
        src[static_cast<std::size_t>(r) * src_cols + src_offset + c];
  }
}

__global__ void GatherRowsKernel(const std::uint16_t* x, const int* indices,
                                 std::uint16_t* out, int count, int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(count) * cols;
  if (idx < total) {
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    const int src_row = indices[r];
    out[idx] = x[static_cast<std::size_t>(src_row) * cols + c];
  }
}

__global__ void ScatterAddWeightedKernel(float* dst, const std::uint16_t* src,
                                         const int* indices,
                                         const float* weights, int count,
                                         int cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(count) * cols;
  if (idx < total) {
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    const int dst_row = indices[r];
    atomicAdd(&dst[static_cast<std::size_t>(dst_row) * cols + c],
              ToFloat(src[idx]) * weights[r]);
  }
}

// Packs row-major Q [rows, heads * 128] into Attention128 query layout:
// [head][row / 16][d / 16][half_d][row % 16][8] in BF16.
// One block (128 threads) per (row, head).
__global__ void PackQueries128Kernel(const std::uint16_t* q,
                                     const std::uint16_t* q_norm,
                                     const float* rope, std::uint16_t* out,
                                     int rows, int heads, int stride,
                                     float eps, int rotary_kind) {
  const int row = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;  // 0..127
  if (row >= rows || head >= heads)
    return;
  __shared__ float vals[128];
  const std::uint16_t* src =
      q + (static_cast<std::size_t>(row) * heads + head) * 128;
  float v = ToFloat(src[tid]);
  vals[tid] = v;
  __syncthreads();
  if (q_norm != nullptr) {
    __shared__ float sq[128];
    sq[tid] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (tid < s)
        sq[tid] += sq[tid + s];
      __syncthreads();
    }
    const float inv = rsqrtf(sq[0] / 128.0F + eps);
    v = ToFloat(Bf16(ToFloat(Bf16(v * inv).data) * ToFloat(q_norm[tid])).data);
    vals[tid] = v;
    __syncthreads();
  }
  if (rope != nullptr && rotary_kind != 0) {
    if (rotary_kind == 1) {
      // kSplitPartial64: rotate first 64 dims in pairs (i, i + 32).
      // rope[row * 128 + 2*i] = cos[i], rope[row * 128 + 2*i + 1] = sin[i].
      if (tid < 32) {
        const float c = rope[static_cast<std::size_t>(row) * 128 + tid * 2];
        const float s = rope[static_cast<std::size_t>(row) * 128 + tid * 2 + 1];
        const float x0 = vals[tid];
        const float x1 = vals[tid + 32];
        v = x0 * c - x1 * s;
      } else if (tid < 64) {
        const int i = tid - 32;
        const float c = rope[static_cast<std::size_t>(row) * 128 + i * 2];
        const float s = rope[static_cast<std::size_t>(row) * 128 + i * 2 + 1];
        const float x0 = vals[i];
        const float x1 = vals[tid];
        v = x1 * c + x0 * s;
      }
    } else if (rotary_kind == 2) {
      // kSplitFull128: rotate all 128 dims in pairs (i, i + 64).
      const int i = tid & 63;
      const float c = rope[static_cast<std::size_t>(row) * 128 + i * 2];
      const float s = rope[static_cast<std::size_t>(row) * 128 + i * 2 + 1];
      const float x0 = vals[i];
      const float x1 = vals[i + 64];
      v = (tid < 64) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    } else if (rotary_kind == 3) {
      // kAdjacentComplex128: adjacent pairs (2k, 2k+1) in FP32.
      const int pair = tid >> 1;
      const float c = rope[static_cast<std::size_t>(row) * 128 + pair * 2];
      const float s = rope[static_cast<std::size_t>(row) * 128 + pair * 2 + 1];
      const float x0 = vals[pair * 2];
      const float x1 = vals[pair * 2 + 1];
      v = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
  }
  const int d = tid / 16;
  const int half_d = (tid % 16) / 8;
  const int lane_d = tid % 8;
  const std::size_t dst_idx =
      (static_cast<std::size_t>(head) * stride + row / 16) * HeadBlock(128) +
      d * 256 + half_d * 128 + (row % 16) * 8 + lane_d;
  out[dst_idx] = Bf16(v).data;
}

// Packs row-major K and V [rows, kv_heads * 128] into Attention128 interleaved
// KV layout. One block (128 threads) per (row, kv_head). Covers padded rows up
// to `padded_rows` so trailing V slots are finite zeros.
__global__ void PackKeysValues128Kernel(const std::uint16_t* k,
                                        const std::uint16_t* v_in,
                                        const std::uint16_t* k_norm,
                                        const float* rope, std::uint16_t* out,
                                        int rows, int padded_rows, int kv_heads,
                                        int stride, float eps,
                                        int rotary_kind) {
  const int row = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int tid = threadIdx.x;  // 0..127
  if (row >= padded_rows || head >= kv_heads)
    return;
  const std::size_t block_base =
      (static_cast<std::size_t>(head) * stride + row / 16) * 2 * HeadBlock(128);
  const int d = tid / 16;
  const int half_d = (tid % 16) / 8;
  const int lane_d = tid % 8;
  const int c_in = tid % 16;
  const std::size_t k_idx =
      block_base + d * 256 + half_d * 128 + (row % 16) * 8 + lane_d;
  const std::size_t v_idx = block_base + HeadBlock(128) + d * 256 +
                            (row % 2) * 128 + c_in * 8 + (row % 16) / 2;
  if (row >= rows) {
    out[k_idx] = 0;
    reinterpret_cast<_Float16*>(out)[v_idx] = static_cast<_Float16>(0.0F);
    return;
  }
  __shared__ float vals[128];
  const std::size_t in_off =
      (static_cast<std::size_t>(row) * kv_heads + head) * 128;
  float kv = ToFloat(k[in_off + tid]);
  vals[tid] = kv;
  __syncthreads();
  if (k_norm != nullptr) {
    __shared__ float sq[128];
    sq[tid] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
      if (tid < s)
        sq[tid] += sq[tid + s];
      __syncthreads();
    }
    const float inv = rsqrtf(sq[0] / 128.0F + eps);
    kv = ToFloat(Bf16(ToFloat(Bf16(kv * inv).data) * ToFloat(k_norm[tid])).data);
    vals[tid] = kv;
    __syncthreads();
  }
  if (rope != nullptr && rotary_kind != 0) {
    if (rotary_kind == 1) {
      if (tid < 32) {
        const float c = rope[static_cast<std::size_t>(row) * 128 + tid * 2];
        const float s = rope[static_cast<std::size_t>(row) * 128 + tid * 2 + 1];
        kv = vals[tid] * c - vals[tid + 32] * s;
      } else if (tid < 64) {
        const int i = tid - 32;
        const float c = rope[static_cast<std::size_t>(row) * 128 + i * 2];
        const float s = rope[static_cast<std::size_t>(row) * 128 + i * 2 + 1];
        kv = vals[tid] * c + vals[i] * s;
      }
    } else if (rotary_kind == 2) {
      const int i = tid & 63;
      const float c = rope[static_cast<std::size_t>(row) * 128 + i * 2];
      const float s = rope[static_cast<std::size_t>(row) * 128 + i * 2 + 1];
      kv = (tid < 64) ? (vals[i] * c - vals[i + 64] * s)
                      : (vals[i + 64] * c + vals[i] * s);
    } else if (rotary_kind == 3) {
      const int pair = tid >> 1;
      const float c = rope[static_cast<std::size_t>(row) * 128 + pair * 2];
      const float s = rope[static_cast<std::size_t>(row) * 128 + pair * 2 + 1];
      const float x0 = vals[pair * 2];
      const float x1 = vals[pair * 2 + 1];
      kv = ((tid & 1) == 0) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
    }
  }
  out[k_idx] = Bf16(kv).data;
  reinterpret_cast<_Float16*>(out)[v_idx] =
      static_cast<_Float16>(ToFloat(v_in[in_off + tid]));
}

// Single-head attention for VAE mid block (e.g., 1024-4096 spatial tokens,
// 384 channels). Exact FP32 softmax.
__global__ void SoftmaxRowsKernel(float* scores, int rows, int cols,
                                  float scale) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows)
    return;
  __shared__ float shared[256];
  float* line = scores + static_cast<std::size_t>(row) * cols;
  float mx = -FLT_MAX;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = line[c] * scale;
    line[c] = v;
    mx = fmaxf(mx, v);
  }
  mx = Reduce256<true>(mx, shared);
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float e = expf(line[c] - mx);
    line[c] = e;
    sum += e;
  }
  const float inv = 1.0F / Reduce256<false>(sum, shared);
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    line[c] *= inv;
}

__global__ void Patchify2x2Kernel(const float* latent, std::uint16_t* tokens,
                                  int lat_h, int lat_w) {
  const int h_tok = lat_h / 2;
  const int w_tok = lat_w / 2;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(h_tok) * w_tok * 64;
  if (idx >= total)
    return;
  const int tok = static_cast<int>(idx / 64);
  const int feat = static_cast<int>(idx % 64);
  const int py = tok / w_tok;
  const int px = tok % w_tok;
  const int c = feat % 16;
  const int p = feat / 16;
  const int dy = p / 2;
  const int dx = p % 2;
  const std::size_t lat_idx =
      (static_cast<std::size_t>(c) * lat_h + (py * 2 + dy)) * lat_w +
      (px * 2 + dx);
  tokens[idx] = Bf16(latent[lat_idx]).data;
}

__global__ void Unpatchify2x2Kernel(const std::uint16_t* tokens, float* latent,
                                    int lat_h, int lat_w) {
  const int h_tok = lat_h / 2;
  const int w_tok = lat_w / 2;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(h_tok) * w_tok * 64;
  if (idx >= total)
    return;
  const int tok = static_cast<int>(idx / 64);
  const int feat = static_cast<int>(idx % 64);
  const int py = tok / w_tok;
  const int px = tok % w_tok;
  const int c = feat % 16;
  const int p = feat / 16;
  const int dy = p / 2;
  const int dx = p % 2;
  const std::size_t lat_idx =
      (static_cast<std::size_t>(c) * lat_h + (py * 2 + dy)) * lat_w +
      (px * 2 + dx);
  latent[lat_idx] = ToFloat(tokens[idx]);
}

__global__ void EulerNegatedKernel(float* latent, const float* pred, float dt,
                                   std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    latent[i] += dt * (-pred[i]);
}

__global__ void CfgCombineKernel(const float* pos, const float* neg, float* out,
                                 float scale, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = neg[i] + scale * (pos[i] - neg[i]);
}

__global__ void MixNoiseKernel(float* noise, const float* clean, float sigma,
                               std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    noise[i] = sigma * noise[i] + (1.0F - sigma) * clean[i];
}

__global__ void LatentToVaeKernel(const float* latent, std::uint16_t* vae_in,
                                  int hw, float inv_scale, float shift) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(hw) * 16;
  if (idx >= total)
    return;
  const int pos = static_cast<int>(idx / 16);
  const int c = static_cast<int>(idx % 16);
  const float val = latent[static_cast<std::size_t>(c) * hw + pos] * inv_scale + shift;
  vae_in[idx] = Bf16(val).data;
}

__global__ void VaeToLatentKernel(const std::uint16_t* vae_out, float* latent,
                                  int hw, float scale, float shift) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(hw) * 16;
  if (idx >= total)
    return;
  const int pos = static_cast<int>(idx / 16);
  const int c = static_cast<int>(idx % 16);
  const float val = (ToFloat(vae_out[static_cast<std::size_t>(pos) * 32 + c]) - shift) * scale;
  latent[static_cast<std::size_t>(c) * hw + pos] = val;
}

__global__ void PixelsToBf16Kernel(const std::uint8_t* rgba, std::uint16_t* out,
                                   std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = Bf16((static_cast<float>(rgba[i]) / 255.0F) * 2.0F - 1.0F).data;
}

__global__ void Bf16ToPixelsKernel(const std::uint16_t* pixels,
                                   std::uint8_t* rgba, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = fminf(fmaxf(ToFloat(pixels[i]), -1.0F), 1.0F);
    v = fminf(fmaxf((v * 0.5F + 0.5F) * 255.0F, 0.0F), 255.0F);
    rgba[i] = static_cast<std::uint8_t>(nearbyintf(v));
  }
}

__global__ void AddScaledFloatKernel(float* dst, const float* delta,
                                     float scale, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] += scale * delta[i];
}

__global__ void AddKronKernel(float* dst, const float* w1, int n1,
                              const float* w2, int m2, int n2, float scale,
                              int total_rows, int total_cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(total_rows) * total_cols;
  if (idx >= total)
    return;
  const int r = static_cast<int>(idx / total_cols);
  const int c = static_cast<int>(idx % total_cols);
  const int r1 = r / m2;
  const int r2 = r % m2;
  const int c1 = c / n2;
  const int c2 = c % n2;
  dst[idx] += scale * w1[static_cast<std::size_t>(r1) * n1 + c1] *
              w2[static_cast<std::size_t>(r2) * n2 + c2];
}

std::uint32_t ReadConvrotGroupSize(const Weights& weights,
                                   std::string_view weight_name, int cols) {
  if (!weight_name.ends_with(".weight"))
    return 0;
  const std::string cq_key =
      std::string(weight_name.substr(0, weight_name.size() - 7)) +
      ".comfy_quant";
  const Weight* cq = weights.Find(cq_key);
  if (!cq)
    return 0;
  if (cq->dtype != WeightDType::kU8 || cq->bytes == 0 || cq->bytes > 4096)
    throw std::runtime_error("invalid Ming-Image comfy_quant: " + cq_key);
  const auto meta = json::parse(
      std::string_view(static_cast<const char*>(cq->data), cq->bytes));
  const auto* convrot = meta.find("convrot");
  if (!convrot || !convrot->is_bool() || !convrot->as_bool())
    return 0;
  std::uint32_t gs = 256;
  if (const auto* gs_val = meta.find("convrot_groupsize");
      gs_val && gs_val->is_number())
    gs = static_cast<std::uint32_t>(gs_val->as_double());
  if ((gs != 4U && gs != 16U && gs != 64U && gs != 256U && gs != 1024U) ||
      cols <= 0 || (static_cast<std::uint32_t>(cols) % gs) != 0U)
    throw std::runtime_error("unsupported convrot_groupsize for " + cq_key);
  return gs;
}

}  // namespace

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Ming-Image HIP failed: ") +
                             hipGetErrorString(status));
}

Matrix Matrix::Slice(int start, int count) const {
  if (start < 0 || count < 0 || start + count > rows || packed)
    throw std::out_of_range("invalid matrix slice");
  return {owner, data + static_cast<std::size_t>(start) * cols, count, cols,
          false};
}

Matrix Matrix::Reshape(int r, int c) const {
  if (packed || static_cast<std::size_t>(r) * c != size())
    throw std::invalid_argument("invalid matrix reshape");
  return {owner, data, r, c, false};
}

struct Runtime::Pool : std::enable_shared_from_this<Runtime::Pool> {
  std::mutex mutex;
  std::map<std::size_t, std::deque<void*>> free_blocks;
  std::size_t cached_bytes{0};
  hipStream_t stream{nullptr};

  ~Pool() { TrimLocked(); }

  std::shared_ptr<void> Acquire(std::size_t bytes) {
    if (bytes == 0)
      return {};
    const std::size_t alloc_bytes = (bytes + 4095U) & ~std::size_t(4095U);
    void* ptr = nullptr;
    {
      std::lock_guard<std::mutex> lock(mutex);
      auto it = free_blocks.lower_bound(alloc_bytes);
      if (it != free_blocks.end() && it->first <= alloc_bytes * 2U &&
          !it->second.empty()) {
        ptr = it->second.back();
        const std::size_t reused_bytes = it->first;
        it->second.pop_back();
        cached_bytes -= reused_bytes;
        if (it->second.empty())
          free_blocks.erase(it);
        return Wrap(ptr, reused_bytes);
      }
    }
    hipError_t err = hipMalloc(&ptr, alloc_bytes);
    if (err != hipSuccess) {
      if (stream)
        (void)hipStreamSynchronize(stream);
      Trim();
      err = hipMalloc(&ptr, alloc_bytes);
      if (err != hipSuccess)
        throw InsufficientMemory(std::string("Ming-Image GPU OOM allocating ") +
                                 std::to_string(alloc_bytes >> 20U) + " MiB");
    }
    return Wrap(ptr, alloc_bytes);
  }

  void Trim() {
    std::lock_guard<std::mutex> lock(mutex);
    TrimLocked();
  }

private:
  void TrimLocked() {
    for (auto& [sz, q] : free_blocks) {
      (void)sz;
      for (void* p : q)
        (void)hipFree(p);
    }
    free_blocks.clear();
    cached_bytes = 0;
  }

  std::shared_ptr<void> Wrap(void* ptr, std::size_t alloc_bytes) {
    std::weak_ptr<Pool> weak = shared_from_this();
    return std::shared_ptr<void>(ptr, [weak, alloc_bytes](void* p) {
      if (!p)
        return;
      if (auto pool = weak.lock()) {
        std::lock_guard<std::mutex> lock(pool->mutex);
        if (pool->cached_bytes + alloc_bytes <= kPoolLimitBytes) {
          pool->free_blocks[alloc_bytes].push_back(p);
          pool->cached_bytes += alloc_bytes;
          return;
        }
      }
      (void)hipFree(p);
    });
  }
};

Runtime::Runtime(const Weights& weights)
    : pool_(std::make_shared<Pool>()), weights_(weights) {
  Check(hipStreamCreate(&stream_));
  pool_->stream = stream_;
  if (hipblasCreate(&blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(blas_, stream_) != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Ming-Image hipBLAS init failed");
}

Runtime::~Runtime() {
  if (stream_)
    (void)hipStreamSynchronize(stream_);
  device_weights_.clear();
  if (blas_)
    (void)hipblasDestroy(blas_);
  pool_->Trim();
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

Matrix Runtime::Raw(std::size_t bytes) {
  auto owner = pool_->Acquire(bytes);
  return {owner, static_cast<std::uint16_t*>(owner.get()), 1,
          static_cast<int>((bytes + 1) / 2), false};
}

Matrix Runtime::New(int rows, int cols) {
  const std::size_t bytes = static_cast<std::size_t>(rows) * cols * 2U;
  auto owner = pool_->Acquire(bytes);
  return {owner, static_cast<std::uint16_t*>(owner.get()), rows, cols, false};
}

Matrix Runtime::NewPacked(int rows, int cols) {
  const std::size_t padded = PaddedRows(rows);
  // Extra 4 KiB guard for read-ahead loads in Attention128.
  const std::size_t bytes = padded * static_cast<std::size_t>(cols) * 2U + 4096U;
  auto owner = pool_->Acquire(bytes);
  return {owner, static_cast<std::uint16_t*>(owner.get()), rows, cols, true};
}

FloatBuffer Runtime::NewFloat(int rows, int cols) {
  const std::size_t bytes = static_cast<std::size_t>(rows) * cols * 4U;
  auto owner = pool_->Acquire(bytes);
  return {owner, static_cast<float*>(owner.get()), rows, cols};
}

void Runtime::CopyH2DAsync(void* dst, const void* src, std::size_t bytes) {
  if (bytes == 0)
    return;
  Check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream_));
}

void Runtime::CopyH2D(void* dst, const void* src, std::size_t bytes) {
  if (bytes == 0)
    return;
  Check(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream_));
  Check(hipStreamSynchronize(stream_));
}

void Runtime::SyncStream() { Check(hipStreamSynchronize(stream_)); }

Matrix Runtime::Upload(std::span<const float> values, int rows, int cols) {
  auto tmp = UploadFloat(values, rows, cols);
  return FloatToBf16(tmp);
}

FloatBuffer Runtime::UploadFloat(std::span<const float> values, int rows,
                                 int cols) {
  auto out = NewFloat(rows, cols);
  CopyH2D(out.data, values.data(), values.size() * sizeof(float));
  return out;
}

Matrix Runtime::UploadInt32(std::span<const int> values) {
  auto out = Raw(values.size() * sizeof(int));
  CopyH2D(out.data, values.data(), values.size() * sizeof(int));
  out.rows = static_cast<int>(values.size());
  out.cols = 2;
  return out;
}

std::vector<float> Runtime::Download(const Matrix& matrix) {
  auto f = NewFloat(matrix.rows, matrix.cols);
  Bf16ToFloatKernel<<<Blocks(matrix.size()), 256, 0, stream_>>>(
      matrix.data, f.data, matrix.size());
  Check(hipGetLastError());
  return DownloadFloat(f);
}

std::vector<float> Runtime::DownloadFloat(const FloatBuffer& buf) {
  std::vector<float> out(buf.size());
  Check(hipMemcpyAsync(out.data(), buf.data, buf.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream_));
  Check(hipStreamSynchronize(stream_));
  return out;
}

Matrix Runtime::Weight(std::string_view name) {
  if (const auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  const auto& w = weights_.Get(name);
  const bool is_conv_weight = name.ends_with(".weight");
  const bool is_conv5d = is_conv_weight && w.shape.size() == 5;
  const bool is_conv4d = is_conv_weight && w.shape.size() == 4;
  if (is_conv5d || is_conv4d) {
    const int out_c = w.shape[0];
    const int in_c = w.shape[1];
    const int kt = is_conv5d ? w.shape[2] : 1;
    const int kh = is_conv5d ? w.shape[3] : w.shape[2];
    const int kw = is_conv5d ? w.shape[4] : w.shape[3];
    if (kh != kw || (kh != 1 && kh != 3))
      throw std::runtime_error("unsupported VAE conv kernel for " +
                               std::string(name));
    Matrix raw_bf16;
    const std::size_t raw_elems =
        static_cast<std::size_t>(out_c) * in_c * kt * kh * kw;
    if (w.dtype == WeightDType::kBf16) {
      raw_bf16 = Raw(w.bytes);
      CopyH2D(raw_bf16.data, w.data, w.bytes);
    } else if (w.dtype == WeightDType::kF32) {
      auto tmp = Raw(w.bytes);
      CopyH2D(tmp.data, w.data, w.bytes);
      raw_bf16 = Raw(raw_elems * 2U);
      FloatToBf16Kernel<<<Blocks(raw_elems), 256, 0, stream_>>>(
          reinterpret_cast<const float*>(tmp.data), raw_bf16.data, raw_elems);
      Check(hipGetLastError());
    } else {
      throw std::runtime_error("unsupported VAE conv dtype for " +
                               std::string(name));
    }
    Matrix flat2d;
    if (kt > 1) {
      const std::size_t elems2d =
          static_cast<std::size_t>(out_c) * in_c * kh * kw;
      flat2d = Raw(elems2d * 2U);
      SliceCausalConv3dKernel<<<Blocks(elems2d), 256, 0, stream_>>>(
          raw_bf16.data, flat2d.data, out_c * in_c, kt, kh * kw);
      Check(hipGetLastError());
    } else {
      flat2d = raw_bf16;
    }
    const int conv_cols = ConvolutionColumns(in_c, kh);
    auto ordered = New(out_c, conv_cols);
    OrderConvolution(flat2d.data, ordered.data, out_c, in_c, kh, stream_);
    Check(hipGetLastError());
    auto packed = NewPacked(out_c, conv_cols);
    PackDense16(ordered.data, packed.data, out_c, conv_cols, stream_);
    Check(hipGetLastError());
    weight_bytes_ += PaddedRows(out_c) * static_cast<std::size_t>(conv_cols) * 2U;
    device_weights_.emplace(std::string(name), packed);
    return packed;
  }

  int rows = 1, cols = 1;
  if (w.shape.size() == 1) {
    cols = w.shape[0];
  } else if (w.shape.size() == 2) {
    rows = w.shape[0];
    cols = w.shape[1];
  } else {
    // Higher-rank norm gamma like [384, 1, 1, 1] -> [1, 384]
    cols = w.shape[0];
    for (std::size_t i = 1; i < w.shape.size(); ++i)
      cols *= w.shape[i];
  }
  const std::size_t count = static_cast<std::size_t>(rows) * cols;
  Matrix out = New(rows, cols);
  const auto lora_it = lora_terms_.find(name);
  const bool has_lora = lora_it != lora_terms_.end() && !lora_it->second.empty();
  if (has_lora && (w.dtype == WeightDType::kBf16 || w.dtype == WeightDType::kF32)) {
    auto fbuf = NewFloat(rows, cols);
    if (w.dtype == WeightDType::kBf16) {
      auto raw = Raw(w.bytes);
      CopyH2D(raw.data, w.data, w.bytes);
      Bf16ToFloatKernel<<<Blocks(count), 256, 0, stream_>>>(
          raw.data, fbuf.data, count);
      Check(hipGetLastError());
    } else {
      CopyH2D(fbuf.data, w.data, w.bytes);
    }
    MergeLoraIntoFloat(fbuf.data, rows, cols, lora_it->second);
    FloatToBf16Kernel<<<Blocks(count), 256, 0, stream_>>>(
        fbuf.data, out.data, count);
    Check(hipGetLastError());
  } else if (w.dtype == WeightDType::kBf16) {
    CopyH2D(out.data, w.data, w.bytes);
  } else if (w.dtype == WeightDType::kF32) {
    auto tmp = Raw(w.bytes);
    CopyH2D(tmp.data, w.data, w.bytes);
    FloatToBf16Kernel<<<Blocks(count), 256, 0, stream_>>>(
        reinterpret_cast<const float*>(tmp.data), out.data, count);
    Check(hipGetLastError());
  } else if (w.dtype == WeightDType::kI8 || w.dtype == WeightDType::kF8E4M3) {
    auto raw = Raw(w.bytes);
    CopyH2D(raw.data, w.data, w.bytes);
    FloatBuffer scale_dev;
    std::size_t scale_count = 0;
    if (name.ends_with(".weight")) {
      const std::string base(name.substr(0, name.size() - 7));
      const auto* sw = weights_.Find(base + ".weight_scale");
      if (!sw)
        sw = weights_.Find(base + "._weight_scale");
      if (sw) {
        const std::size_t elem_b = sw->dtype == WeightDType::kF32 ? 4U : 2U;
        scale_count = sw->bytes / elem_b;
        scale_dev = NewFloat(1, static_cast<int>(scale_count));
        if (sw->dtype == WeightDType::kF32) {
          CopyH2D(scale_dev.data, sw->data, sw->bytes);
        } else {
          auto sr = Raw(sw->bytes);
          CopyH2D(sr.data, sw->data, sw->bytes);
          Bf16ToFloatKernel<<<Blocks(scale_count), 256, 0, stream_>>>(
              sr.data, scale_dev.data, scale_count);
          Check(hipGetLastError());
        }
      }
    }
    if (w.dtype == WeightDType::kI8) {
      const std::uint32_t gs = ReadConvrotGroupSize(weights_, name, cols);
      if (gs != 0U) {
        const dim3 grid(static_cast<unsigned>(rows),
                        static_cast<unsigned>(cols / static_cast<int>(gs)));
        Int8ConvrotToBf16Kernel<<<
            grid, gs / 4U, static_cast<std::size_t>(gs) * sizeof(float),
            stream_>>>(reinterpret_cast<const std::int8_t*>(raw.data),
                       scale_dev.data, out.data, rows, cols, scale_count, gs);
      } else {
        Int8ToBf16Kernel<<<Blocks(count), 256, 0, stream_>>>(
            reinterpret_cast<const std::int8_t*>(raw.data), scale_dev.data,
            out.data, count, cols, scale_count);
      }
      Check(hipGetLastError());
    } else {
      Fp8E4M3ToBf16Kernel<<<Blocks(count), 256, 0, stream_>>>(
          reinterpret_cast<const std::uint8_t*>(raw.data), scale_dev.data,
          out.data, count, cols, scale_count);
      Check(hipGetLastError());
    }
  } else {
    throw std::runtime_error("unsupported weight dtype for " +
                             std::string(name));
  }
  weight_bytes_ += count * 2U;
  device_weights_.emplace(std::string(name), out);
  return out;
}

Matrix Runtime::LoadExpertSlice(std::string_view weight_name, int expert_idx,
                                int expert_rows, int expert_cols) {
  const auto& w = weights_.Get(weight_name);
  const std::size_t elems =
      static_cast<std::size_t>(expert_rows) * expert_cols;
  Matrix out = New(expert_rows, expert_cols);
  if (w.dtype == WeightDType::kBf16) {
    const auto* src =
        static_cast<const std::uint16_t*>(w.data) +
        static_cast<std::size_t>(expert_idx) * elems;
    CopyH2DAsync(out.data, src, elems * 2U);
    return out;
  }
  if (w.dtype == WeightDType::kI8) {
    const auto* src =
        static_cast<const std::int8_t*>(w.data) +
        static_cast<std::size_t>(expert_idx) * elems;
    auto raw = Raw(elems);
    CopyH2DAsync(raw.data, src, elems);
    const std::string base(weight_name.substr(0, weight_name.size() - 7));
    const auto& sw = weights_.Get(base + ".weight_scale");
    FloatBuffer scale_dev = NewFloat(1, expert_rows);
    if (sw.dtype == WeightDType::kF32) {
      const auto* ssrc = static_cast<const float*>(sw.data) +
                         static_cast<std::size_t>(expert_idx) * expert_rows;
      CopyH2DAsync(scale_dev.data, ssrc,
                   static_cast<std::size_t>(expert_rows) * 4U);
    } else {
      const auto* ssrc = static_cast<const std::uint16_t*>(sw.data) +
                         static_cast<std::size_t>(expert_idx) * expert_rows;
      auto sr = Raw(static_cast<std::size_t>(expert_rows) * 2U);
      CopyH2DAsync(sr.data, ssrc, static_cast<std::size_t>(expert_rows) * 2U);
      Bf16ToFloatKernel<<<Blocks(expert_rows), 256, 0, stream_>>>(
          sr.data, scale_dev.data, expert_rows);
      Check(hipGetLastError());
    }
    const std::uint32_t gs =
        ReadConvrotGroupSize(weights_, weight_name, expert_cols);
    if (gs != 0U) {
      const dim3 grid(static_cast<unsigned>(expert_rows),
                      static_cast<unsigned>(expert_cols / static_cast<int>(gs)));
      Int8ConvrotToBf16Kernel<<<
          grid, gs / 4U, static_cast<std::size_t>(gs) * sizeof(float),
          stream_>>>(reinterpret_cast<const std::int8_t*>(raw.data),
                     scale_dev.data, out.data, expert_rows, expert_cols,
                     static_cast<std::size_t>(expert_rows), gs);
    } else {
      Int8ToBf16Kernel<<<Blocks(elems), 256, 0, stream_>>>(
          reinterpret_cast<const std::int8_t*>(raw.data), scale_dev.data,
          out.data, elems, expert_cols, static_cast<std::size_t>(expert_rows));
    }
    Check(hipGetLastError());
    return out;
  }
  throw std::runtime_error("unsupported MoE expert dtype for " +
                           std::string(weight_name));
}

void Runtime::Matmul(const Matrix& x, const Matrix& w, void* out_ptr,
                     bool float_output, const Matrix* bias) {
  if (x.cols != w.cols)
    throw std::invalid_argument("Matmul inner dimension mismatch: " +
                                std::to_string(x.cols) + " vs " +
                                std::to_string(w.cols));
  if (!gemm_.Run(w.data, x.data, out_ptr, x.rows, w.rows, x.cols, float_output,
                 stream_)) {
    const float alpha = 1.0F, beta = 0.0F;
    const auto status = hipblasGemmEx(
        blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, x.rows, x.cols, &alpha,
        w.data, HIP_R_16BF, x.cols, x.data, HIP_R_16BF, x.cols, &beta, out_ptr,
        float_output ? HIP_R_32F : HIP_R_16BF, w.rows, HIPBLAS_COMPUTE_32F,
        HIPBLAS_GEMM_DEFAULT);
    if (status != HIPBLAS_STATUS_SUCCESS)
      throw std::runtime_error("Ming-Image hipblasGemmEx failed: " +
                               std::to_string(status));
  }
  if (bias && !float_output) {
    AddBiasKernel<<<Blocks(static_cast<std::size_t>(x.rows) * w.rows), 256, 0,
                    stream_>>>(static_cast<std::uint16_t*>(out_ptr), bias->data,
                               x.rows, w.rows);
    Check(hipGetLastError());
  }
}

Matrix Runtime::Linear(const Matrix& x, std::string_view prefix) {
  const auto w = Weight(std::string(prefix) + ".weight");
  const std::string bias_key = std::string(prefix) + ".bias";
  if (weights_.Contains(bias_key)) {
    const auto b = Weight(bias_key);
    return LinearMat(x, w, &b);
  }
  return LinearMat(x, w, nullptr);
}

Matrix Runtime::LinearMat(const Matrix& x, const Matrix& w,
                          const Matrix* bias) {
  auto out = New(x.rows, w.rows);
  Matmul(x, w, out.data, false, bias);
  return out;
}

FloatBuffer Runtime::LinearFloat(const Matrix& x,
                                 std::string_view weight_name) {
  const auto w = Weight(weight_name);
  auto out = NewFloat(x.rows, w.rows);
  Matmul(x, w, out.data, true, nullptr);
  return out;
}

Matrix Runtime::RmsNorm(const Matrix& x, std::string_view weight_name,
                        float eps) {
  auto out = New(x.rows, x.cols);
  const std::uint16_t* wptr =
      weight_name.empty() ? nullptr : Weight(weight_name).data;
  RmsNormKernel<<<x.rows, 256, 0, stream_>>>(x.data, wptr, nullptr, 0, out.data,
                                             x.rows, x.cols, eps);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::RmsNormModScale(const Matrix& x, std::string_view weight_name,
                                const Matrix& scale_row, int scale_offset,
                                float eps) {
  auto out = New(x.rows, x.cols);
  const auto w = Weight(weight_name);
  RmsNormKernel<<<x.rows, 256, 0, stream_>>>(x.data, w.data, scale_row.data,
                                             scale_offset, out.data, x.rows,
                                             x.cols, eps);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::LayerNormNoAffineModScale(const Matrix& x,
                                          const Matrix& scale_row, float eps) {
  auto out = New(x.rows, x.cols);
  LayerNormNoAffineScaleKernel<<<x.rows, 256, 0, stream_>>>(
      x.data, scale_row.data, out.data, x.rows, x.cols, eps);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::VaeNorm(const Matrix& x, std::string_view gamma_name) {
  auto out = New(x.rows, x.cols);
  const auto g = Weight(gamma_name);
  VaeNormKernel<<<x.rows, 256, 0, stream_>>>(x.data, g.data, out.data, x.rows,
                                             x.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Silu(const Matrix& x) {
  auto out = New(x.rows, x.cols);
  SiluKernel<<<Blocks(x.size()), 256, 0, stream_>>>(x.data, out.data, x.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::SwiGlu(const Matrix& gate, const Matrix& up) {
  auto out = New(gate.rows, gate.cols);
  SwiGluKernel<<<Blocks(gate.size()), 256, 0, stream_>>>(gate.data, up.data,
                                                         out.data, gate.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::SwiGluChunked(const Matrix& gate_up) {
  const int half = gate_up.cols / 2;
  auto out = New(gate_up.rows, half);
  SwiGluChunkedKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      gate_up.data, out.data, gate_up.rows, half);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Add(const Matrix& a, const Matrix& b) {
  auto out = New(a.rows, a.cols);
  AddKernel<<<Blocks(a.size()), 256, 0, stream_>>>(a.data, b.data, out.data,
                                                   a.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::AddTanhGated(const Matrix& x, const Matrix& gate_row,
                             int gate_offset, const Matrix& y) {
  auto out = New(x.rows, x.cols);
  AddTanhGatedKernel<<<Blocks(x.size()), 256, 0, stream_>>>(
      x.data, gate_row.data, gate_offset, y.data, out.data, x.rows, x.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Embed(std::string_view weight_name,
                      std::span<const std::uint32_t> ids) {
  const auto table = Weight(weight_name);
  auto id_dev = Raw(ids.size() * sizeof(std::uint32_t));
  CopyH2D(id_dev.data, ids.data(), ids.size() * sizeof(std::uint32_t));
  auto out = New(static_cast<int>(ids.size()), table.cols);
  EmbedKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      table.data, reinterpret_cast<const std::uint32_t*>(id_dev.data), out.data,
      out.rows, out.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ReplaceSpan(const Matrix& x, const Matrix& values,
                            int start_row) {
  auto out = New(x.rows, x.cols);
  Check(hipMemcpyAsync(out.data, x.data, x.size() * 2U,
                       hipMemcpyDeviceToDevice, stream_));
  Check(hipMemcpyAsync(
      out.data + static_cast<std::size_t>(start_row) * x.cols, values.data,
      values.size() * 2U, hipMemcpyDeviceToDevice, stream_));
  return out;
}

Matrix Runtime::ConcatRows(std::span<const Matrix> parts) {
  int total_rows = 0;
  const int cols = parts.front().cols;
  for (const auto& p : parts)
    total_rows += p.rows;
  auto out = New(total_rows, cols);
  int offset = 0;
  for (const auto& p : parts) {
    Check(hipMemcpyAsync(out.data + static_cast<std::size_t>(offset) * cols,
                         p.data, p.size() * 2U, hipMemcpyDeviceToDevice,
                         stream_));
    offset += p.rows;
  }
  return out;
}

Matrix Runtime::ConcatCols(std::span<const Matrix> parts) {
  const int rows = parts.front().rows;
  int total_cols = 0;
  for (const auto& p : parts)
    total_cols += p.cols;
  auto out = New(rows, total_cols);
  int offset = 0;
  for (const auto& p : parts) {
    CopyColsKernel<<<Blocks(static_cast<std::size_t>(rows) * p.cols), 256, 0,
                     stream_>>>(p.data, p.cols, 0, out.data, total_cols, offset,
                                rows, p.cols);
    Check(hipGetLastError());
    offset += p.cols;
  }
  return out;
}

Matrix Runtime::SliceCols(const Matrix& x, int start_col, int count_cols) {
  auto out = New(x.rows, count_cols);
  CopyColsKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      x.data, x.cols, start_col, out.data, count_cols, 0, x.rows, count_cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::GatherRows(const Matrix& x, std::span<const int> row_indices) {
  auto idx_dev = UploadInt32(row_indices);
  return GatherRowsDev(x, reinterpret_cast<const int*>(idx_dev.data),
                       static_cast<int>(row_indices.size()));
}

Matrix Runtime::GatherRowsDev(const Matrix& x, const int* dev_indices,
                              int count) {
  auto out = New(count, x.cols);
  GatherRowsKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      x.data, dev_indices, out.data, out.rows, out.cols);
  Check(hipGetLastError());
  return out;
}

void Runtime::ZeroFloat(FloatBuffer& buf) {
  Check(hipMemsetAsync(buf.data, 0, buf.size() * sizeof(float), stream_));
}

void Runtime::ScatterAddWeightedBatched(FloatBuffer& dst, const Matrix& src,
                                        const int* dev_indices,
                                        const float* dev_weights, int count) {
  ScatterAddWeightedKernel<<<Blocks(src.size()), 256, 0, stream_>>>(
      dst.data, src.data, dev_indices, dev_weights, count, src.cols);
  Check(hipGetLastError());
}

void Runtime::ScatterAddWeighted(FloatBuffer& dst, const Matrix& src,
                                 std::span<const int> row_indices,
                                 std::span<const float> weights) {
  auto idx_dev = UploadInt32(row_indices);
  auto w_dev = UploadFloat(weights, 1, static_cast<int>(weights.size()));
  ScatterAddWeightedBatched(dst, src,
                            reinterpret_cast<const int*>(idx_dev.data),
                            w_dev.data, src.rows);
}

Matrix Runtime::FloatToBf16(const FloatBuffer& src) {
  auto out = New(src.rows, src.cols);
  FloatToBf16Kernel<<<Blocks(src.size()), 256, 0, stream_>>>(
      src.data, out.data, src.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Attend128(const Matrix& q, const Matrix& k, const Matrix& v,
                          int q_heads, int kv_heads,
                          std::string_view q_norm_name,
                          std::string_view k_norm_name, float norm_eps,
                          const FloatBuffer* rope, RotaryKind rotary_kind,
                          const Matrix* limits) {
  const int rows = q.rows;
  const int padded = static_cast<int>(PaddedRows(rows));
  const int stride = padded / 16;
  auto q_packed = NewPacked(rows, q_heads * 128);
  auto kv_packed = NewPacked(rows, 2 * kv_heads * 128);
  const std::uint16_t* qn =
      q_norm_name.empty() ? nullptr : Weight(q_norm_name).data;
  const std::uint16_t* kn =
      k_norm_name.empty() ? nullptr : Weight(k_norm_name).data;
  const float* rope_ptr = rope ? rope->data : nullptr;
  const int rk = static_cast<int>(rotary_kind);

  PackQueries128Kernel<<<dim3(rows, q_heads), 128, 0, stream_>>>(
      q.data, qn, rope_ptr, q_packed.data, rows, q_heads, stride, norm_eps, rk);
  Check(hipGetLastError());
  PackKeysValues128Kernel<<<dim3(padded, kv_heads), 128, 0, stream_>>>(
      k.data, v.data, kn, rope_ptr, kv_packed.data, rows, padded, kv_heads,
      stride, norm_eps, rk);
  Check(hipGetLastError());

  KeySpans spans{};
  spans.data[0] = kv_packed.data;
  spans.stride[0] = stride;
  spans.rows[0] = rows;
  spans.repeat = q_heads / kv_heads;
  auto out = New(rows, q_heads * 128);
  Attention128(q_packed.data, stride, spans, out.data, q_heads, rows, stream_,
               limits ? reinterpret_cast<const int*>(limits->data) : nullptr);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::SingleHeadAttention(const Matrix& q, const Matrix& k,
                                    const Matrix& v) {
  const int n = q.rows;
  const int d = q.cols;
  // scores[n, n] = q[n, d] * k[n, d]^T in FP32
  auto scores = NewFloat(n, n);
  Matmul(q, k, scores.data, true, nullptr);
  SoftmaxRowsKernel<<<n, 256, 0, stream_>>>(scores.data, n, n,
                                            1.0F / std::sqrt(static_cast<float>(d)));
  Check(hipGetLastError());
  auto probs = FloatToBf16(scores);
  // out[n, d] = probs[n, n] * v[n, d] -> col-major: v^T[d, n] * probs^T[n, n]
  auto out = New(n, d);
  const float alpha = 1.0F, beta = 0.0F;
  const auto status = hipblasGemmEx(
      blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, d, n, n, &alpha, v.data, HIP_R_16BF, d,
      probs.data, HIP_R_16BF, n, &beta, out.data, HIP_R_16BF, d,
      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Ming-Image VAE attention GEMM failed: " +
                             std::to_string(status));
  return out;
}

Matrix Runtime::Conv(const Matrix& x, int height, int width,
                     std::string_view name, const ConvOptions& options) {
  const auto& meta = weights_.Get(std::string(name) + ".weight");
  const int outputs = meta.shape[0];
  const int channels = meta.shape[1];
  const int kernel = meta.shape.size() == 5 ? meta.shape[3] : meta.shape[2];
  const auto w = Weight(std::string(name) + ".weight");
  const std::string bias_key = std::string(name) + ".bias";
  const std::uint16_t* bias_ptr =
      weights_.Contains(bias_key) ? Weight(bias_key).data : nullptr;
  const std::uint16_t* res_ptr =
      options.residual.data ? options.residual.data : nullptr;

  const int out_h = options.sampling == Sampling::kHalf
                        ? height / 2
                        : (options.sampling == Sampling::kDouble ? height * 2
                                                                 : height);
  const int out_w = options.sampling == Sampling::kHalf
                        ? width / 2
                        : (options.sampling == Sampling::kDouble ? width * 2
                                                                 : width);
  auto out = New(std::max(out_h * out_w, kConvolveRows), outputs);
  Matrix in_buf = x;
  if (kernel == 3) {
    const std::uint16_t* gamma =
        options.norm.empty() ? nullptr
                             : Weight(options.norm + ".gamma").data;
    in_buf = Raw(ImageBlockValues(height, width, channels) * 2U);
    PackImage(x.data, gamma, in_buf.data, height, width, channels, stream_);
    Check(hipGetLastError());
  } else if (!options.norm.empty()) {
    in_buf = Silu(VaeNorm(x, options.norm + ".gamma"));
  }
  if (!Convolve(in_buf.data, w.data, bias_ptr, res_ptr, out.data, height, width,
                channels, outputs, kernel, options.sampling, stream_))
    throw std::runtime_error("unsupported VAE convolution shape for " +
                             std::string(name));
  Check(hipGetLastError());
  return out.Slice(0, out_h * out_w);
}

Matrix Runtime::Patchify2x2(const FloatBuffer& latent, int lat_h, int lat_w) {
  const int n_tokens = (lat_h / 2) * (lat_w / 2);
  auto out = New(n_tokens, 64);
  Patchify2x2Kernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      latent.data, out.data, lat_h, lat_w);
  Check(hipGetLastError());
  return out;
}

FloatBuffer Runtime::Unpatchify2x2(const Matrix& tokens, int lat_h, int lat_w) {
  auto out = NewFloat(16, lat_h * lat_w);
  Unpatchify2x2Kernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      tokens.data, out.data, lat_h, lat_w);
  Check(hipGetLastError());
  return out;
}

void Runtime::EulerStepNegated(FloatBuffer& latent, const FloatBuffer& pred,
                               float dt) {
  EulerNegatedKernel<<<Blocks(latent.size()), 256, 0, stream_>>>(
      latent.data, pred.data, dt, latent.size());
  Check(hipGetLastError());
}

FloatBuffer Runtime::CfgCombine(const FloatBuffer& pos, const FloatBuffer& neg,
                                float scale) {
  auto out = NewFloat(pos.rows, pos.cols);
  CfgCombineKernel<<<Blocks(pos.size()), 256, 0, stream_>>>(
      pos.data, neg.data, out.data, scale, pos.size());
  Check(hipGetLastError());
  return out;
}

void Runtime::MixNoise(FloatBuffer& latent, const FloatBuffer& clean,
                       float sigma) {
  MixNoiseKernel<<<Blocks(latent.size()), 256, 0, stream_>>>(
      latent.data, clean.data, sigma, latent.size());
  Check(hipGetLastError());
}

Matrix Runtime::LatentToVaeInput(const FloatBuffer& latent,
                                 float scaling_factor, float shift_factor) {
  const int hw = latent.cols;
  auto out = New(std::max(hw, kConvolveRows), 16);
  LatentToVaeKernel<<<Blocks(static_cast<std::size_t>(hw) * 16), 256, 0,
                      stream_>>>(latent.data, out.data, hw,
                                 1.0F / scaling_factor, shift_factor);
  Check(hipGetLastError());
  return out.Slice(0, hw);
}

FloatBuffer Runtime::VaeOutputToLatent(const Matrix& encoded,
                                       float scaling_factor,
                                       float shift_factor) {
  const int hw = encoded.rows;
  auto out = NewFloat(16, hw);
  VaeToLatentKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      encoded.data, out.data, hw, scaling_factor, shift_factor);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UploadPixels(std::span<const std::uint8_t> rgba) {
  auto raw = Raw(rgba.size());
  CopyH2D(raw.data, rgba.data(), rgba.size());
  const int pixels = static_cast<int>(rgba.size() / 4);
  auto out = New(std::max(pixels, kConvolveRows), 4);
  PixelsToBf16Kernel<<<Blocks(rgba.size()), 256, 0, stream_>>>(
      reinterpret_cast<const std::uint8_t*>(raw.data), out.data, rgba.size());
  Check(hipGetLastError());
  return out.Slice(0, pixels);
}

std::vector<std::uint8_t> Runtime::DownloadPixels(const Matrix& pixels) {
  auto raw = Raw(pixels.size());
  Bf16ToPixelsKernel<<<Blocks(pixels.size()), 256, 0, stream_>>>(
      pixels.data, reinterpret_cast<std::uint8_t*>(raw.data), pixels.size());
  Check(hipGetLastError());
  std::vector<std::uint8_t> out(pixels.size());
  Check(hipMemcpyAsync(out.data(), raw.data, out.size(), hipMemcpyDeviceToHost,
                       stream_));
  Check(hipStreamSynchronize(stream_));
  return out;
}

void Runtime::Synchronize() { Check(hipStreamSynchronize(stream_)); }

void Runtime::Evict(std::string_view prefix) {
  Synchronize();
  for (auto it = device_weights_.begin(); it != device_weights_.end();) {
    if (it->first.starts_with(prefix)) {
      weight_bytes_ -= std::min(weight_bytes_, it->second.size() * 2U);
      it = device_weights_.erase(it);
    } else {
      ++it;
    }
  }
  Trim();
}

void Runtime::Trim() {
  Synchronize();
  pool_->Trim();
}

void Runtime::MergeLoraIntoFloat(float* dst, int rows, int cols,
                                 const std::vector<LoraTerm>& terms) {
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  for (const auto& term : terms) {
    const auto* p = term.patch;
    if (!p || term.strength == 0.0F)
      continue;
    const float eff_scale = term.strength * p->scale;
    if (eff_scale == 0.0F)
      continue;
    if (p->kind == LoraPatchKind::kLora) {
      const auto down_h =
          LoraFloats(p->down, 0, static_cast<std::size_t>(p->rank) * p->cols);
      const auto up_h = LoraFloats(
          p->up, static_cast<std::size_t>(p->first_row) * p->rank,
          static_cast<std::size_t>(p->rows) * p->rank);
      auto down_d = UploadFloat(down_h, p->rank, p->cols);
      auto up_d = UploadFloat(up_h, p->rows, p->rank);
      const float alpha = eff_scale;
      const float beta = 1.0F;
      // Row-major dst[rows, cols] += alpha * up[rows, rank] @ down[rank, cols]
      // Col-major: dst^T[cols, rows] += alpha * down^T[cols, rank] @ up^T[rank, rows]
      const auto status = hipblasSgemm(
          blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, cols, rows, p->rank, &alpha,
          down_d.data, cols, up_d.data, p->rank, &beta, dst, cols);
      if (status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Ming-Image LoRA hipblasSgemm failed: " +
                                 std::to_string(status));
    } else if (p->kind == LoraPatchKind::kLokr) {
      const int m1 = p->w1.shape[0];
      const int n1 = p->w1.shape[1];
      const int m2 = p->w2.shape[0];
      const int n2 = p->w2.shape[1];
      const auto w1_h =
          LoraFloats(p->w1, 0, static_cast<std::size_t>(m1) * n1);
      const auto w2_h =
          LoraFloats(p->w2, 0, static_cast<std::size_t>(m2) * n2);
      auto w1_d = UploadFloat(w1_h, m1, n1);
      auto w2_d = UploadFloat(w2_h, m2, n2);
      AddKronKernel<<<Blocks(total), 256, 0, stream_>>>(
          dst, w1_d.data, n1, w2_d.data, m2, n2, eff_scale, rows, cols);
      Check(hipGetLastError());
    } else if (p->kind == LoraPatchKind::kDiff) {
      const auto diff_h = LoraFloats(
          p->diff, static_cast<std::size_t>(p->first_row) * cols, total);
      auto diff_d = UploadFloat(diff_h, rows, cols);
      AddScaledFloatKernel<<<Blocks(total), 256, 0, stream_>>>(
          dst, diff_d.data, eff_scale, total);
      Check(hipGetLastError());
    }
  }
}

std::vector<std::string> Runtime::SetLoras(
    std::map<std::string, std::vector<LoraTerm>, std::less<>> terms) {
  auto same = [](const std::vector<LoraTerm>& a,
                 const std::vector<LoraTerm>& b) {
    if (a.size() != b.size())
      return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (a[i].patch != b[i].patch || a[i].strength != b[i].strength)
        return false;
    }
    return true;
  };
  std::vector<std::string> changed;
  for (const auto& [name, old_t] : lora_terms_) {
    const auto it = terms.find(name);
    if (it == terms.end() || !same(old_t, it->second))
      changed.push_back(name);
  }
  for (const auto& [name, new_t] : terms) {
    const auto it = lora_terms_.find(name);
    if (it == lora_terms_.end())
      changed.push_back(name);
  }
  Synchronize();
  for (const auto& name : changed) {
    if (auto it = device_weights_.find(name); it != device_weights_.end()) {
      weight_bytes_ -= std::min(weight_bytes_, it->second.size() * 2U);
      device_weights_.erase(it);
    }
  }
  lora_terms_ = std::move(terms);
  return changed;
}

void Runtime::ApplyLoraTargets(const std::vector<std::string>& targets) {
  for (const auto& name : targets) {
    if (lora_terms_.contains(name))
      (void)Weight(name);
  }
  Synchronize();
}

}  // namespace gufo::models::ming_image_02::hip
