#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <future>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "src/models/qwen_image_21/hip/attention.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"

namespace gufo::models::qwen_image_21::hip {
namespace {

using B = hip_bfloat16;

__device__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

template<bool Maximum>
__device__ float Reduce(float value, float* shared) {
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
                   : 0;
  // Finish exactly the same descending tree within the first 32 lanes.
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

__device__ float Sum(float value, float* shared) {
  return Reduce<false>(value, shared);
}

__global__ void FloatToBf16(const float* x, B* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(x[i]);
}

__device__ __forceinline__ float DecodeFp8E4M3(std::uint8_t bits) {
  const std::uint32_t sign = (bits >> 7U) & 1U;
  const std::uint32_t exp = (bits >> 3U) & 0xFU;
  const std::uint32_t mant = bits & 0x7U;
  if (exp == 15U && mant == 7U)
    return 0.0F;
  float mag = 0.0F;
  if (exp == 0U) {
    mag = ldexpf(static_cast<float>(mant), -9);
  } else {
    mag = ldexpf(static_cast<float>(8U + mant), static_cast<int>(exp) - 10);
  }
  return sign ? -mag : mag;
}

__global__ void Int8ToBf16(const std::int8_t* x, const float* scale, B* y,
                           std::size_t n, int cols, std::size_t scale_count) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float s = 1.0F;
    if (scale != nullptr && scale_count != 0U) {
      s = scale_count == 1U ? scale[0] : scale[i / static_cast<std::size_t>(cols)];
    }
    y[i] = Bf16(static_cast<float>(x[i]) * s);
  }
}

// Fused INT8 dequantize and inverse Regular Hadamard Transform for
// ComfyUI `.comfy_quant` (`convrot`) weights; `row` uses blockIdx.x so
// large embedding tables (>65535 rows) remain within grid.y limits.
__global__ void Int8ConvrotToBf16(const std::int8_t* x, const float* scale,
                                  B* y, int rows, int cols,
                                  std::size_t scale_count,
                                  std::uint32_t groupsize) {
  const int row = static_cast<int>(blockIdx.x);
  const int group = static_cast<int>(blockIdx.y);
  const std::uint32_t tid = threadIdx.x;
  if (row >= rows ||
      static_cast<std::size_t>(group + 1) * groupsize >
          static_cast<std::size_t>(cols)) {
    return;
  }
  const std::size_t offset =
      static_cast<std::size_t>(row) * cols +
      static_cast<std::size_t>(group) * groupsize;
  extern __shared__ float buf[];
  float s = 1.0F;
  if (scale != nullptr && scale_count != 0U) {
    s = scale_count == 1U ? scale[0] : scale[row];
  }
  for (std::uint32_t i = tid; i < groupsize; i += blockDim.x) {
    buf[i] = static_cast<float>(x[offset + i]) * s;
  }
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
  for (std::uint32_t i = tid; i < groupsize; i += blockDim.x) {
    y[offset + i] = Bf16(buf[i]);
  }
}

__global__ void Fp8E4M3ToBf16(const std::uint8_t* x, const float* scale, B* y,
                              std::size_t n, int cols,
                              std::size_t scale_count) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float s = 1.0F;
    if (scale != nullptr && scale_count != 0U) {
      s = scale_count == 1U ? scale[0] : scale[i / static_cast<std::size_t>(cols)];
    }
    y[i] = Bf16(DecodeFp8E4M3(x[i]) * s);
  }
}

__device__ __forceinline__ float F16ToFloatDevice(std::uint16_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1FU;
  const std::uint32_t mant = bits & 0x3FFU;
  if (exp == 0x1FU) {
    return mant == 0 ? __uint_as_float(sign | 0x7F800000U)
                     : __uint_as_float(0x7FC00000U);
  }
  if (exp == 0) {
    if (mant == 0)
      return __uint_as_float(sign);
    const float mag = ldexpf(static_cast<float>(mant), -24);
    return sign ? -mag : mag;
  }
  return __uint_as_float(sign | ((exp + 112U) << 23) | (mant << 13));
}

__global__ void Bf16ToFloat(const B* x, float* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = float(x[i]);
}

__global__ void F16ToFloat(const std::uint16_t* x, float* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = F16ToFloatDevice(x[i]);
}

__global__ void AddScaledDiffBf16(float* w, const B* diff, float strength,
                                  std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    w[i] += strength * float(diff[i]);
}

__global__ void AddScaledDiffF16(float* w, const std::uint16_t* diff,
                                 float strength, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    w[i] += strength * F16ToFloatDevice(diff[i]);
}

__global__ void AddScaledDiffF32(float* w, const float* diff, float strength,
                                 std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    w[i] += strength * diff[i];
}

template<bool Convolution>
__global__ void Bias(const float* x, const B* bias, B* y, int cols,
                     std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    // PyTorch/MIOpen adds convolution bias after rounding the BF16 product.
    // Linear/addmm instead includes bias before the output conversion.
    const float product = Convolution ? Round(x[i]) : x[i];
    y[i] = Bf16(product + float(bias[i % cols]));
  }
}

__global__ void PixelsFromBytes(const std::uint8_t* x, B* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(static_cast<float>(x[i]) / 255.0F * 2.0F - 1.0F);
}

// Counts nonfinite values in `invalid`.
__global__ void PixelsToBytes(const B* x, std::uint8_t* y, unsigned* invalid,
                              std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float value = float(x[i]);
  if (!isfinite(value))
    atomicAdd(invalid, 1U);
  // Diffusers divides and adds in the VAE dtype before converting to FP32.
  const float v = Round(Round(fminf(fmaxf(value, -1.0F), 1.0F) / 2.0F) + 0.5F);
  y[i] = static_cast<std::uint8_t>(rintf(v * 255.0F));
}

template<bool Silu>
__global__ void NormKernel(const B* x, B* y, const B* w, const B* bias,
                           int cols, int kind, float eps) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float value = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
      value += float(x[offset + c]);
    mean = Sum(value, scratch) / cols;
    __syncthreads();
  }
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]) - mean;
    square += v * v;
  }
  float sum = Sum(square, scratch);
  const float inv = kind == static_cast<int>(Norm::kVae)
                        ? 1.0F / fmaxf(sqrtf(sum), 1e-12F)
                        : rsqrtf(sum / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else if (kind == static_cast<int>(Norm::kZeroRms)) {
      v *= 1.0F + float(w[c]);
    } else if (kind == static_cast<int>(Norm::kVae)) {
      v = Round(Round(v) * sqrtf(static_cast<float>(cols)));
      if (w)
        v = Round(v * float(w[c]));
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    if constexpr (Silu) {
      v = float(SiluBf16(Bf16(v)));
    }
    y[offset + c] = Bf16(v);
  }
}

// One wave owns each short row. Fold the eight original 32-lane
// partials in the same 256-thread reduction order before the wave reduction.
__device__ float WaveTree(float* p) {
#pragma unroll
  for (int j = 0; j < 4; j++)
    p[j] += p[j + 4];
#pragma unroll
  for (int j = 0; j < 2; j++)
    p[j] += p[j + 2];
  float sum = p[0] + p[1];
#pragma unroll
  for (int d = 16; d; d /= 2) {
    float v = __shfl_down(sum, d, 32);
    if (int(threadIdx.x % 32) < d)
      sum += v;
  }
  return __shfl(sum, 0, 32);
}
template<bool Silu>
__global__ void WaveNorm(const B* x, B* y, const B* w, const B* bias, int rows,
                         int cols, int kind, float eps) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows)
    return;
  size_t offset = size_t(row) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float partial[8]{};
#pragma unroll
    for (int j = 0; j < 8; j++)
      for (int c = lane + j * 32; c < cols; c += 256)
        partial[j] += float(x[offset + c]);
    mean = WaveTree(partial) / cols;
  }
  float partial[8]{};
#pragma unroll
  for (int j = 0; j < 8; j++)
    for (int c = lane + j * 32; c < cols; c += 256) {
      float v = float(x[offset + c]) - mean;
      partial[j] += v * v;
    }
  float sum = WaveTree(partial);
  float inv = kind == static_cast<int>(Norm::kVae)
                  ? 1.0F / fmaxf(sqrtf(sum), 1e-12F)
                  : rsqrtf(sum / cols + eps);
  for (int c = lane; c < cols; c += 32) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else if (kind == static_cast<int>(Norm::kZeroRms))
      v *= 1.0F + float(w[c]);
    else if (kind == static_cast<int>(Norm::kVae)) {
      v = Round(Round(v) * sqrtf(float(cols)));
      if (w)
        v = Round(v * float(w[c]));
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    if constexpr (Silu) {
      v = float(SiluBf16(Bf16(v)));
    }
    y[offset + c] = Bf16(v);
  }
}

// Preserve the RMS reduction and both BF16 normalization boundaries, then
// rotate channel pairs while the normalized values remain in registers.
// The result goes to the query or key blocks of Attention128.
template<bool Split>
__global__ void RmsRotary128(const B* x, B* y, const B* weight,
                             const float* frequencies, int rows, int heads,
                             int stride, int pitch, float epsilon) {
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows * heads)
    return;
  const auto offset = std::size_t(row) * 128;
  float values[4], partial[8]{};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    values[j] = float(x[offset + lane + j * 32]);
    partial[j] = values[j] * values[j];
  }
  const float inverse = rsqrtf(WaveTree(partial) / 128 + epsilon);
  const int token = row / heads, head = row % heads;
  auto* target = y + (std::size_t(head) * stride + token / 16) * pitch +
                 token % 16 * 8 + lane / 8 * 128 + lane % 8;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    values[j] =
        Round(Round(values[j] * inverse) * float(weight[lane + j * 32]));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int channel = lane + j * 32;
    const float value = values[j];
    float rotated;
    if constexpr (Split) {
      const int pair = token * 128 + channel % 64 * 2;
      const float cosine = Round(frequencies[pair]);
      const float sine = Round(frequencies[pair + 1]);
      const float other = values[j ^ 2];
      rotated = j < 2 ? Round(value * cosine) - Round(other * sine)
                      : Round(value * cosine) + Round(other * sine);
    } else {
      const int pair = token * 128 + (channel & ~1);
      const float cosine = frequencies[pair], sine = frequencies[pair + 1];
      const float other = __shfl_xor(value, 1, 32);
      rotated = lane % 2 ? value * cosine + other * sine
                         : value * cosine - other * sine;
    }
    target[j * 512] = Bf16(rotated);
  }
}

// 16 heads of 72 channels, padded to 80. Rotates channels (i, i + 36) and
// zeroes the padding.
__global__ void VisionHeads(const B* x, B* queries, B* keys,
                            const float* frequencies, int rows) {
  constexpr int kHeads = 16, kPairs = 40, kBlock = HeadBlock(72);
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int pair = i % kPairs, head = i / kPairs % kHeads,
            row = i / (kPairs * kHeads);
  const int blocks = PaddedRows(rows) / 16;
  if (row >= blocks * 16)
    return;
  const bool used = pair < 36 && row < rows;
  const int left = pair < 36 ? pair : pair * 2,
            right = pair < 36 ? pair + 36 : left + 1;
  const auto block = static_cast<std::size_t>(head * blocks + row / 16);
  const auto* source =
      x + (static_cast<std::size_t>(row) * 3 * kHeads + head) * 72;
  const auto* rotation =
      frequencies + (static_cast<std::size_t>(row) * 36 + pair) * 2;
  const auto rotate = [&](const B* values, B* target) {
    float a = 0, b = 0;
    if (used) {
      const float c = rotation[0], s = rotation[1];
      const float l = float(values[left]), r = float(values[right]);
      a = l * c - r * s;
      b = r * c + l * s;
    }
    target += row % 16 * 8;
    target[left / 8 * 128 + left % 8] = Bf16(a);
    target[right / 8 * 128 + right % 8] = Bf16(b);
  };
  rotate(source, queries + block * kBlock);
  rotate(source + kHeads * 72, keys + block * 2 * kBlock);
  source += 2 * kHeads * 72;
  auto* values = reinterpret_cast<_Float16*>(keys + (block * 2 + 1) * kBlock) +
                 row % 2 * 128 + row % 16 / 2;
  values[left / 16 * 256 + left % 16 * 8] =
      used ? static_cast<_Float16>(float(source[left])) : _Float16(0);
  values[right / 16 * 256 + right % 16 * 8] =
      used ? static_cast<_Float16>(float(source[right])) : _Float16(0);
}

__global__ void Elementwise(const B* x, const B* other, B* y, std::size_t n,
                            int op, float scalar) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float a = float(x[i]);
  float value = a;
  if (op == 0)
    value = float(SiluBf16(x[i]));
  if (op == 1)
    value = 0.5F * a *
            (1.0F + tanhf(0.7978845608028654F * (a + 0.044715F * a * a * a)));
  if (op == 2)
    value = 0.5F * a * (1.0F + erff(a * 0.7071067811865475F));
  if (op == 4)
    value = float(SiluBf16(x[i])) * float(other[i]);
  if (op == 5)
    value = a + float(other[i]);
  // FlowMatchEuler keeps dt * model_output in BF16 (a zero-dimensional
  // FP32 dt does not promote the BF16 tensor), then adds to the FP32 sample.
  if (op == 6)
    value = a + Round(scalar * float(other[i]));
  // True CFG in BF16 tensor arithmetic: negative + scale * (positive -
  // negative), each operation rounded as in the Diffusers pipeline.
  if (op == 7) {
    const float negative = float(other[i]);
    value = negative + Round(scalar * Round(a - negative));
  }
  // Image to image start: sigma * noise + (1 - sigma) * image in FP32.
  if (op == 8)
    value = scalar * a + (1.0F - scalar) * float(other[i]);
  if (op == 9)
    value = a - float(other[i]);
  y[i] = Bf16(value);
}

constexpr int kRelativeL1Blocks = 128;

__global__ void RelativeL1Partials(const B* current, const B* previous,
                                   std::size_t n, float* partials) {
  __shared__ float shared_diff[256];
  __shared__ float shared_ref[256];
  const int tid = threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  float diff = 0.0F;
  float ref = 0.0F;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
       i < n; i += stride) {
    const float c = float(current[i]);
    const float p = float(previous[i]);
    diff += fabsf(c - p);
    ref += fabsf(p);
  }
  shared_diff[tid] = diff;
  shared_ref[tid] = ref;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) {
      shared_diff[tid] += shared_diff[tid + s];
      shared_ref[tid] += shared_ref[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    partials[blockIdx.x] = shared_diff[0];
    partials[kRelativeL1Blocks + blockIdx.x] = shared_ref[0];
  }
}

__global__ void RelativeL1Finalize(float* partials) {
  __shared__ float shared_diff[kRelativeL1Blocks];
  __shared__ float shared_ref[kRelativeL1Blocks];
  const int tid = threadIdx.x;
  shared_diff[tid] = partials[tid];
  shared_ref[tid] = partials[kRelativeL1Blocks + tid];
  __syncthreads();
  for (int s = kRelativeL1Blocks / 2; s > 0; s >>= 1) {
    if (tid < s) {
      shared_diff[tid] += shared_diff[tid + s];
      shared_ref[tid] += shared_ref[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) {
    partials[0] = shared_diff[0];
    partials[1] = shared_ref[0];
  }
}

__global__ void PrepareModulation(const B* x, B* y, int count, bool gates) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float value = float(x[i]);
    y[i] = Bf16(gates && ((i / 4096) % 2) ? tanhf(value) : 1.0F + value);
  }
}

// LayerNorm's original sum tree and BF16 boundary, followed by modulation.
// Cache each lane's input so neither normalization nor the fused scale needs
// another full activation read. The result is in PackDense16 layout.
__global__ void NormModulation(const B* x, const B* mod, B* y, int rows) {
  constexpr int cols = 4096;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const auto offset = std::size_t(row) * cols;
  __shared__ float scratch[256];
  float values[16], sum = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    values[i] = float(x[offset + lane + i * 256]);
    sum += values[i];
  }
  const float mean = Sum(sum, scratch) / cols;
  __syncthreads();
  float square = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    values[i] -= mean;
    square += values[i] * values[i];
  }
  const float inv = rsqrtf(Sum(square, scratch) / cols + 1e-6F);
  const std::size_t stride = PaddedRows(rows) * 16;
  auto* target = y + lane / 16 * stride + row / 16 * 256 + row % 16 * 8 +
                 lane % 16 / 8 * 128 + lane % 8;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    target[i * 16 * stride] =
        Bf16(Round(values[i] * inv) * float(mod[lane + i * 256]));
}

__global__ void Modulation(const B* x, const B* mod, const B* residual, B* y,
                           int rows, int cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * cols)
    return;
  y[i] = Bf16(float(residual[i]) + Round(float(x[i]) * float(mod[i % cols])));
}

__global__ void Softmax(const float* scores, float* probabilities, int kv_rows,
                        float scale) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * kv_rows;
  float maximum = -INFINITY;
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    maximum = fmaxf(maximum, scores[offset + i] * scale);
  maximum = Reduce<true>(maximum, scratch);
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    sum += expf(scores[offset + i] * scale - maximum);
  sum = Sum(sum, scratch);
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    probabilities[offset + i] =
        expf(scores[offset + i] * scale - maximum) / sum;
}

__global__ void CopyColumns(const B* x, B* y, int rows, int in_cols, int start,
                            int out_cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(rows) * out_cols)
    y[i] = x[(i / out_cols) * in_cols + start + i % out_cols];
}

__global__ void Embedding(const B* w, B* y, const std::uint32_t* ids, int rows,
                          int cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(rows) * cols)
    y[i] = w[static_cast<std::size_t>(ids[i / cols]) * cols + i % cols];
}

__global__ void Scatter(const B* values, B* y, const int* positions, int count,
                        int cols, bool add) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(count) * cols)
    return;
  const auto dst =
      static_cast<std::size_t>(positions[i / cols]) * cols + i % cols;
  y[dst] = add ? Bf16(float(y[dst]) + float(values[i])) : values[i];
}

__global__ void Shortcut(const B* x, B* y, int height, int width,
                         int in_channels, int out_channels, int temporal,
                         int spatial, bool up) {
  const int out_height = up ? height * spatial : height / spatial;
  const int out_width = up ? width * spatial : width / spatial;
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(out_height) * out_width * out_channels)
    return;
  const int c = i % out_channels;
  const int py = (i / out_channels) / out_width;
  const int px = (i / out_channels) % out_width;
  if (up) {
    const int repeats =
        out_channels * temporal * spatial * spatial / in_channels;
    const int expanded =
        ((c * temporal + temporal - 1) * spatial + py % spatial) * spatial +
        px % spatial;
    const int ic = expanded / repeats;
    y[i] = x[(static_cast<std::size_t>(py / spatial) * width + px / spatial) *
                 in_channels +
             ic];
  } else {
    const int group = in_channels * temporal * spatial * spatial / out_channels;
    float sum = 0;
    for (int j = 0; j < group; ++j) {
      const int index = c * group + j;
      const int ic = index / (temporal * spatial * spatial);
      const int time = (index / (spatial * spatial)) % temporal;
      if (time == temporal - 1) {
        const int iy = py * spatial + (index / spatial) % spatial;
        const int ix = px * spatial + index % spatial;
        sum += float(
            x[(static_cast<std::size_t>(iy) * width + ix) * in_channels + ic]);
      }
    }
    y[i] = Bf16(sum / group);
  }
}

__global__ void ScaleLatents(const B* x, B* y, const B* mean, const B* stddev,
                             std::size_t n, bool encode) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const int c = i % 64;
  const float v = float(x[i]), m = float(mean[c]), s = float(stddev[c]);
  y[i] = Bf16(encode ? Round(v - m) / s : Round(v * s) + m);
}

__global__ void Position(const B* x, const B* table, B* y, int height,
                         int width) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(height) * width * 1152)
    return;
  const int token = i / 1152, c = i % 1152;
  const int py = (token / 4 / (width / 2)) * 2 + (token / 2) % 2;
  const int px = ((token / 4) % (width / 2)) * 2 + token % 2;
  const float fy = static_cast<float>(py) * 47.0F / (height - 1);
  const float fx = static_cast<float>(px) * 47.0F / (width - 1);
  const int y0 = static_cast<int>(fy), x0 = static_cast<int>(fx);
  const int y1 = min(y0 + 1, 47), x1 = min(x0 + 1, 47);
  const float dy = fy - y0, dx = fx - x0;
  // Transformers 5.17 interpolates the BF16 position table with FP32
  // coefficients and accumulates in FP32 before one final BF16 conversion.
  const float p0 =
      float(table[(y0 * 48 + x0) * 1152 + c]) * ((1 - dy) * (1 - dx));
  const float p1 = float(table[(y0 * 48 + x1) * 1152 + c]) * ((1 - dy) * dx);
  const float p2 = float(table[(y1 * 48 + x0) * 1152 + c]) * (dy * (1 - dx));
  const float p3 = float(table[(y1 * 48 + x1) * 1152 + c]) * (dy * dx);
  y[i] = Bf16(float(x[i]) + Round(p0 + p1 + p2 + p3));
}

// ComfyUI weight_decompose: the row norm is taken before the update, with the
// FP32 epsilon; strength 1 stores the scaled weight directly.
__global__ void Dora(float* w, const float* delta, const float* magnitude,
                     int cols, float strength) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  if ((cols & 3) == 0) {
    const auto* w4 = reinterpret_cast<const float4*>(w + offset);
    for (int c4 = threadIdx.x; c4 < cols / 4; c4 += blockDim.x) {
      const float4 v = w4[c4];
      square += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float v = w[offset + c];
      square += v * v;
    }
  }
  const float scale =
      magnitude[blockIdx.x] / (sqrtf(Sum(square, scratch)) + FLT_EPSILON);
  if ((cols & 3) == 0) {
    auto* w4 = reinterpret_cast<float4*>(w + offset);
    const auto* d4 = reinterpret_cast<const float4*>(delta + offset);
    for (int c4 = threadIdx.x; c4 < cols / 4; c4 += blockDim.x) {
      const float4 v = w4[c4];
      const float4 d = d4[c4];
      const float c0 = (v.x + d.x) * scale;
      const float c1 = (v.y + d.y) * scale;
      const float c2 = (v.z + d.z) * scale;
      const float c3 = (v.w + d.w) * scale;
      w4[c4] = strength == 1
                   ? make_float4(c0, c1, c2, c3)
                   : make_float4(v.x + strength * (c0 - v.x),
                                 v.y + strength * (c1 - v.y),
                                 v.z + strength * (c2 - v.z),
                                 v.w + strength * (c3 - v.w));
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float value = w[offset + c];
      const float calc = (value + delta[offset + c]) * scale;
      w[offset + c] = strength == 1 ? calc : value + strength * (calc - value);
    }
  }
}

__global__ void DoraFromBf16(const B* w_bf16, float* delta_inout, B* out_bf16,
                             const float* magnitude, int cols, float strength) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  if ((cols & 3) == 0) {
    const auto* w4 = reinterpret_cast<const uint2*>(w_bf16 + offset);
    for (int c4 = threadIdx.x; c4 < cols / 4; c4 += blockDim.x) {
      const uint2 packed = w4[c4];
      const std::uint16_t raw[4] = {
          static_cast<std::uint16_t>(packed.x),
          static_cast<std::uint16_t>(packed.x >> 16),
          static_cast<std::uint16_t>(packed.y),
          static_cast<std::uint16_t>(packed.y >> 16)};
      for (int k = 0; k < 4; ++k) {
        const float v =
            __uint_as_float(static_cast<std::uint32_t>(raw[k]) << 16);
        square += v * v;
      }
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float v = float(w_bf16[offset + c]);
      square += v * v;
    }
  }
  const float scale =
      magnitude[blockIdx.x] / (sqrtf(Sum(square, scratch)) + FLT_EPSILON);
  if ((cols & 3) == 0) {
    const auto* w4 = reinterpret_cast<const uint2*>(w_bf16 + offset);
    auto* d4 = reinterpret_cast<float4*>(delta_inout + offset);
    auto* o4 = out_bf16 ? reinterpret_cast<uint2*>(out_bf16 + offset) : nullptr;
    for (int c4 = threadIdx.x; c4 < cols / 4; c4 += blockDim.x) {
      const uint2 packed = w4[c4];
      const float4 d = d4[c4];
      const std::uint16_t raw[4] = {
          static_cast<std::uint16_t>(packed.x),
          static_cast<std::uint16_t>(packed.x >> 16),
          static_cast<std::uint16_t>(packed.y),
          static_cast<std::uint16_t>(packed.y >> 16)};
      const float ds[4] = {d.x, d.y, d.z, d.w};
      float out_f[4];
      for (int k = 0; k < 4; ++k) {
        const float value =
            __uint_as_float(static_cast<std::uint32_t>(raw[k]) << 16);
        const float calc = (value + ds[k]) * scale;
        out_f[k] = strength == 1 ? calc : value + strength * (calc - value);
      }
      if (o4) {
        const std::uint16_t b0 = Bf16(out_f[0]).data;
        const std::uint16_t b1 = Bf16(out_f[1]).data;
        const std::uint16_t b2 = Bf16(out_f[2]).data;
        const std::uint16_t b3 = Bf16(out_f[3]).data;
        o4[c4] = make_uint2(static_cast<std::uint32_t>(b0) |
                                (static_cast<std::uint32_t>(b1) << 16),
                            static_cast<std::uint32_t>(b2) |
                                (static_cast<std::uint32_t>(b3) << 16));
      } else {
        d4[c4] = make_float4(out_f[0], out_f[1], out_f[2], out_f[3]);
      }
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float value = float(w_bf16[offset + c]);
      const float calc = (value + delta_inout[offset + c]) * scale;
      const float out_v =
          strength == 1 ? calc : value + strength * (calc - value);
      if (out_bf16)
        out_bf16[offset + c] = Bf16(out_v);
      else
        delta_inout[offset + c] = out_v;
    }
  }
}

void BlasCheck(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Qwen-Image hipBLAS failed: " +
                             std::to_string(status));
}

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + 255) / 256);
}
B* Ptr(const Matrix& m) {
  return reinterpret_cast<B*>(m.data);
}

}  // namespace

void NormalizeRows(const std::uint16_t* input, std::uint16_t* output,
                   const std::uint16_t* weight, const std::uint16_t* bias,
                   int rows, int cols, Norm kind, float epsilon,
                   hipStream_t stream, bool silu) {
  const auto* x = reinterpret_cast<const B*>(input);
  auto* y = reinterpret_cast<B*>(output);
  const auto* w = reinterpret_cast<const B*>(weight);
  const auto* b = reinterpret_cast<const B*>(bias);
  if (cols <= 1152) {
    if (silu)
      WaveNorm<true><<<(rows + 7) / 8, 256, 0, stream>>>(
          x, y, w, b, rows, cols, static_cast<int>(kind), epsilon);
    else
      WaveNorm<false><<<(rows + 7) / 8, 256, 0, stream>>>(
          x, y, w, b, rows, cols, static_cast<int>(kind), epsilon);
  } else {
    if (silu)
      NormKernel<true><<<rows, 256, 0, stream>>>(
          x, y, w, b, cols, static_cast<int>(kind), epsilon);
    else
      NormKernel<false><<<rows, 256, 0, stream>>>(
          x, y, w, b, cols, static_cast<int>(kind), epsilon);
  }
}

void NormalizeRotary128(const std::uint16_t* input, std::uint16_t* output,
                        const std::uint16_t* weight, const float* frequencies,
                        int rows, int heads, int stride, int pitch,
                        float epsilon, RotaryPairs pairs, hipStream_t stream) {
  const auto launch = [&]<bool Split>() {
    RmsRotary128<Split><<<(rows * heads + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const B*>(input), reinterpret_cast<B*>(output),
        reinterpret_cast<const B*>(weight), frequencies, rows, heads, stride,
        pitch, epsilon);
  };
  if (pairs == RotaryPairs::kSplit)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}

void RotaryHeads72(const std::uint16_t* input, std::uint16_t* queries,
                   std::uint16_t* keys, const float* frequencies, int rows,
                   hipStream_t stream) {
  VisionHeads<<<Blocks(PaddedRows(rows) * 16 * 40), 256, 0, stream>>>(
      reinterpret_cast<const B*>(input), reinterpret_cast<B*>(queries),
      reinterpret_cast<B*>(keys), frequencies, rows);
}

void LoraLowRank(hipblasHandle_t blas, float* weight, const float* up,
                 const float* down, int rows, int cols, int rank, float scale,
                 float beta) {
  // Without atomics the reduction order is fixed, so rebuilding a merged
  // weight after an adapter switch is bit-identical.
  hipblasAtomicsMode_t atomics{};
  BlasCheck(hipblasGetAtomicsMode(blas, &atomics));
  struct AtomicsGuard {
    hipblasHandle_t blas;
    hipblasAtomicsMode_t previous;
    ~AtomicsGuard() { (void)hipblasSetAtomicsMode(blas, previous); }
  } guard{blas, atomics};
  BlasCheck(hipblasSetAtomicsMode(blas, HIPBLAS_ATOMICS_NOT_ALLOWED));
  // Row-major W = beta * W + s * U * D is column-major W^T = beta * W^T + s *
  // D^T * U^T.
  const auto status =
      hipblasSgemm(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, cols, rows, rank, &scale,
                   down, cols, up, rank, &beta, weight, cols);
  BlasCheck(status);
}

void LoraDora(float* weight, const float* delta, const float* magnitude,
              int rows, int cols, float strength, hipStream_t stream) {
  Dora<<<rows, 256, 0, stream>>>(weight, delta, magnitude, cols, strength);
}

void LoraDoraFromBf16(const std::uint16_t* weight_bf16, float* delta_inout,
                      std::uint16_t* out_bf16, const float* magnitude, int rows,
                      int cols, float strength, hipStream_t stream) {
  DoraFromBf16<<<rows, 256, 0, stream>>>(
      reinterpret_cast<const B*>(weight_bf16), delta_inout,
      reinterpret_cast<B*>(out_bf16), magnitude, cols, strength);
}

void ConvertF16ToFloat(const std::uint16_t* input, float* output,
                       std::size_t count, hipStream_t stream) {
  F16ToFloat<<<Blocks(count), 256, 0, stream>>>(input, output, count);
}

void TeaCacheRelativeL1(const std::uint16_t* current,
                        const std::uint16_t* previous, std::size_t count,
                        float* scratch, hipStream_t stream) {
  RelativeL1Partials<<<kRelativeL1Blocks, 256, 0, stream>>>(
      reinterpret_cast<const B*>(current),
      reinterpret_cast<const B*>(previous), count, scratch);
  RelativeL1Finalize<<<1, kRelativeL1Blocks, 0, stream>>>(scratch);
}

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Qwen-Image HIP: ") +
                             hipGetErrorString(status));
}

Matrix Matrix::Slice(int start, int count) const {
  if (packed || start < 0 || count < 0 || start > rows - count)
    throw std::logic_error("invalid Qwen-Image tensor slice");
  return {owner, data + static_cast<std::size_t>(start) * cols, count, cols};
}

Matrix Matrix::Reshape(int r, int c) const {
  if (packed || r <= 0 || c <= 0 || static_cast<std::size_t>(r) * c != size())
    throw std::logic_error("invalid Qwen-Image tensor reshape");
  return {owner, data, r, c};
}

struct Runtime::Pool {
  std::size_t max_cached_bytes = 8ULL << 30;
  std::multimap<std::size_t, void*> free;
  std::size_t cached_bytes{0};
  ~Pool() { Clear(); }
  void Clear() noexcept {
    for (auto [size, p] : free) {
      (void)size;
      (void)hipFree(p);
    }
    free.clear();
    cached_bytes = 0;
  }
  void Limit(std::size_t bytes) noexcept {
    max_cached_bytes = bytes;
    while (cached_bytes > bytes) {
      const auto it = std::prev(free.end());
      cached_bytes -= it->first;
      (void)hipFree(it->second);
      free.erase(it);
    }
  }
  void Release(void* p, std::size_t bytes) noexcept {
    if (cached_bytes <= max_cached_bytes &&
        bytes <= max_cached_bytes - cached_bytes) {
      try {
        free.emplace(bytes, p);
        cached_bytes += bytes;
        return;
      } catch (...) {
        // Returning a tensor during exception unwinding must not throw.
      }
    }
    (void)hipFree(p);
  }
  std::shared_ptr<void> Allocate(std::size_t bytes,
                                 const std::shared_ptr<Pool>& self,
                                 bool exact = false) {
    void* p = nullptr;
    auto it = free.lower_bound(bytes);
    if (it != free.end() &&
        (exact ? it->first == bytes : it->first <= bytes * 2)) {
      bytes = it->first;
      p = it->second;
      cached_bytes -= bytes;
      free.erase(it);
    } else {
      auto status = hipMalloc(&p, bytes);
      if (status == hipErrorOutOfMemory && !free.empty()) {
        Clear();
        (void)hipGetLastError();
        status = hipMalloc(&p, bytes);
      }
      Check(status);
    }
    return std::shared_ptr<void>(p, [self, bytes](void* value) noexcept {
      self->Release(value, bytes);
    });
  }
};

Runtime::Runtime(const Weights& weights)
    : pool_(std::make_shared<Pool>()), weights_(weights) {
  Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  try {
    BlasCheck(hipblasCreate(&blas_));
    BlasCheck(hipblasSetStream(blas_, stream_));
  } catch (...) {
    if (blas_)
      (void)hipblasDestroy(blas_);
    (void)hipStreamDestroy(stream_);
    throw;
  }
}

Runtime::~Runtime() {
  (void)hipStreamSynchronize(stream_);
  uploader_.reset();
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (staging_[i])
      (void)hipHostFree(staging_[i]);
    if (staging_done_[i])
      (void)hipEventDestroy(staging_done_[i]);
  }
  device_weights_.clear();
  ReleaseLoraScratch();
  packed_source_ = {};
  packed_input_ = {};
  pool_.reset();
  if (blas_)
    (void)hipblasDestroy(blas_);
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

// Copy mapped weights through runtime-owned pinned buffers. A direct
// hipMemcpyAsync from the file mapping lets HIP pin the mapped page-cache
// pages for the transfer; when the host reclaims them, every invalidation
// evicts this process's GPU queues, and a 64 GB host stalls indefinitely.
void Runtime::UploadMapped(void* device, const void* host, std::size_t bytes) {
  constexpr std::size_t kStagingBytes = 64ULL << 20;
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (!staging_[i])
      Check(hipHostMalloc(&staging_[i], kStagingBytes, hipHostMallocDefault));
    if (!staging_done_[i])
      Check(hipEventCreateWithFlags(&staging_done_[i], hipEventDisableTiming));
  }
  Synchronize();  // see CopyToDevice
  auto* target = static_cast<std::byte*>(device);
  const auto* source = static_cast<const std::byte*>(host);
  staging_offset_ = 0;
  std::size_t offset = 0;
  while (offset < bytes) {
    staging_offset_ = (staging_offset_ + 15U) & ~std::size_t(15U);
    if (staging_offset_ >= kStagingBytes) {
      Check(hipEventRecord(staging_done_[staging_slot_], stream_));
      staging_slot_ ^= 1U;
      staging_offset_ = 0;
      Check(hipEventSynchronize(staging_done_[staging_slot_]));
    }
    const auto avail = kStagingBytes - staging_offset_;
    const auto chunk = std::min(avail, bytes - offset);
    auto* dst = static_cast<std::byte*>(staging_[staging_slot_]) +
                staging_offset_;
    std::memcpy(dst, source + offset, chunk);
    Check(hipMemcpyAsync(target + offset, dst, chunk, hipMemcpyHostToDevice,
                         stream_));
    staging_offset_ += chunk;
    offset += chunk;
  }
}

// Pool blocks can still be in use by queued work. On Windows a host copy
// overtakes queued hipBLAS products that read its destination, so every host
// copy starts on an idle stream.
void Runtime::CopyToDevice(void* device, const void* host, std::size_t bytes) {
  Synchronize();
  Check(hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, stream_));
}

Matrix Runtime::Raw(std::size_t bytes, bool exact) {
  if (!bytes || bytes > (32ULL << 30))
    throw std::length_error("Qwen-Image tensor exceeds memory limit");
  auto owner = pool_->Allocate(bytes, pool_, exact);
  return {owner, static_cast<std::uint16_t*>(owner.get()), 1, 1};
}

Matrix Runtime::New(int rows, int cols) {
  if (rows <= 0 || cols <= 0)
    throw std::logic_error("empty Qwen-Image tensor");
  auto m = Raw(static_cast<std::size_t>(rows) * cols * 2);
  m.rows = rows;
  m.cols = cols;
  return m;
}

Matrix Runtime::NewExact(int rows, int cols) {
  if (rows <= 0 || cols <= 0)
    throw std::logic_error("empty Qwen-Image tensor");
  auto m = Raw(static_cast<std::size_t>(rows) * cols * 2, /*exact=*/true);
  m.rows = rows;
  m.cols = cols;
  return m;
}

Matrix Runtime::NewPacked(int rows, int cols) {
  if (rows <= 0 || cols <= 0)
    throw std::logic_error("empty Qwen-Image tensor");
  // Wide tiles read rows past the last fragment, and loads run ahead of their
  // products.
  constexpr std::size_t kReadAhead = 4096;
  auto m = Raw(PaddedRows(rows) * cols * 2 + kReadAhead);
  m.rows = rows;
  m.cols = cols;
  m.packed = true;
  return m;
}

Matrix Runtime::Upload(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("Qwen-Image upload size mismatch");
  Matrix result = New(rows, cols);
  std::vector<std::uint16_t> packed(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    auto bits = std::bit_cast<std::uint32_t>(values[i]);
    packed[i] = static_cast<std::uint16_t>(
        (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
  }
  CopyToDevice(result.data, packed.data(), packed.size() * 2);
  Synchronize();
  return result;
}

Matrix Runtime::UploadFloat(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("FP32 upload size mismatch");
  auto out = New(rows, cols * 2);
  CopyToDevice(out.data, values.data(), values.size() * 4);
  Synchronize();
  return out;
}

Matrix Runtime::UploadLimits(std::span<const int> limits) {
  auto out = New(static_cast<int>(limits.size()), 2);
  CopyToDevice(out.data, limits.data(), limits.size() * 4);
  Synchronize();
  return out;
}

Matrix Runtime::Weight(std::string_view name) {
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  // Load complete active components at once. Text-to-image never needs the
  // visual encoder.
  for (const std::string_view prefix :
       {"transformer.", "text_encoder.model.language_model.",
        "text_encoder.model.visual.", "vae.encoder.", "vae.decoder."}) {
    if (name.starts_with(prefix) &&
        std::ranges::find(prefetched_groups_, prefix) ==
            prefetched_groups_.end()) {
      // Without a readable file, fault the component in parallel instead of
      // serial faults during each HIP upload.
      if (!UploadGroup(prefix))
        weights_.Prefetch(prefix);
      prefetched_groups_.push_back(prefix);
      break;
    }
  }
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  const auto& w = weights_.Get(name);
  auto target = Stage(w);
  UploadMapped(target.raw.data ? target.raw.data : target.m.data, w.data,
               w.bytes);
  auto m = Store(name, w, std::move(target));
  Synchronize();
  return m;
}

Runtime::StagedWeight Runtime::Stage(const qwen_image_21::Weight& w) {
  const int rows = w.shape.empty() ? 1 : w.shape[0];
  std::size_t elem_size = 2;
  if (w.dtype == WeightDType::kF32)
    elem_size = 4;
  else if (w.dtype == WeightDType::kI8 || w.dtype == WeightDType::kF8E4M3 ||
           w.dtype == WeightDType::kU8)
    elem_size = 1;
  const auto count = w.bytes / elem_size;
  if (count / rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("Qwen-Image weight exceeds matrix dimensions");
  StagedWeight target{
      .m = NewExact(rows, static_cast<int>(count / rows)), .raw = {}};
  if (w.dtype != WeightDType::kBf16)
    target.raw = Raw(w.bytes);
  return target;
}

namespace {

bool IsAuxiliaryWeight(std::string_view name, const qwen_image_21::Weight& w) {
  return w.dtype == WeightDType::kU8 || name.ends_with("._weight_scale") ||
         name.ends_with("._weight_zero_point") ||
         name.ends_with(".weight_scale") || name.ends_with(".input_scale") ||
         name.ends_with(".comfy_quant");
}

std::uint32_t ConvrotGroupSize(const Weights& weights, std::string_view name,
                               int cols) {
  if (!name.ends_with(".weight"))
    return 0U;
  const std::string key =
      std::string(name.substr(0, name.size() - 7U)) + ".comfy_quant";
  if (!weights.Contains(key))
    return 0U;
  const auto& cq = weights.Get(key);
  if (cq.dtype != WeightDType::kU8 || cq.bytes == 0U || cq.bytes > 4096U)
    throw std::runtime_error("invalid Qwen-Image comfy_quant metadata: " + key);
  const auto meta = json::parse(
      std::string_view(static_cast<const char*>(cq.data), cq.bytes));
  const auto* convrot = meta.find("convrot");
  if (!convrot || !convrot->is_bool() || !convrot->as_bool())
    return 0U;
  std::uint32_t gs = 256U;
  if (const auto* gs_val = meta.find("convrot_groupsize")) {
    const double number = gs_val->as_double(-1);
    if (!gs_val->is_number() || !std::isfinite(number) || number <= 0 ||
        number > 4096 ||
        number != static_cast<double>(static_cast<std::uint32_t>(number)))
      throw std::runtime_error("unsupported Qwen-Image convrot_groupsize for " +
                               std::string(name));
    gs = static_cast<std::uint32_t>(number);
  }
  const bool valid_power_of_4 =
      gs == 4U || gs == 16U || gs == 64U || gs == 256U || gs == 1024U;
  if (!valid_power_of_4 || cols <= 0 ||
      (static_cast<std::uint32_t>(cols) % gs) != 0U)
    throw std::runtime_error("unsupported Qwen-Image convrot_groupsize for " +
                             std::string(name));
  return gs;
}

}  // namespace

// Streams a component from its safetensors files through WeightUpload's
// bounded pinned buffers. Copying through the mapping faults every page into
// the process working set first; on Windows those pages stay resident, so a
// 31 GB model exhausts a 32 GB host beside the GPU carve-out.
bool Runtime::UploadGroup(std::string_view prefix,
                          const CancellationCheck& cancelled) {
  std::vector<std::pair<std::string_view, const qwen_image_21::Weight*>>
      pending;
  for (const auto& [name, w] : weights_.Group(prefix)) {
    if (device_weights_.contains(name) || IsAuxiliaryWeight(name, *w))
      continue;
    pending.emplace_back(name, w);
  }
  if (pending.empty())
    return true;

  // Batches bound temporary device storage: the files stream into the later
  // ones while the GPU packs the first. Keeping an entire F32 component staged
  // needs three times its final BF16 size.
  constexpr std::size_t kBatches = 4, kBatchBytes = 128ULL << 20;
  struct Batch {
    std::vector<std::tuple<std::string_view, const qwen_image_21::Weight*,
                           StagedWeight>>
        weights;
    std::size_t bytes{0};
    std::uint64_t end{0};
  };
  std::deque<Batch> batches;
  std::vector<Matrix> garbage;
  std::string error;
  // Destroy the uploader before the batches on every failure, including
  // allocations, so no worker can write to a destination returned to the pool.
  auto uploader = std::move(uploader_);
  if (!uploader)
    uploader = gufo::hip::WeightUpload::Create(weights_.Files(), &error);
  if (!uploader)
    return false;
  // Pool blocks handed out below may still be read by queued kernels, and the
  // uploader copies on its own streams.
  Synchronize();
  const auto store = [&] {
    if (cancelled && cancelled())
      throw std::runtime_error("image request cancelled");
    if (!uploader->Wait(batches.front().end, &error))
      throw std::runtime_error("Qwen-Image weight upload failed: " + error);
    garbage.clear();
    for (auto& [name, w, target] : batches.front().weights)
      Store(name, *w, std::move(target), &garbage);
    Synchronize();
    garbage.clear();
    lora_garbage_.clear();
    batches.pop_front();
  };
  for (const auto& [name, w] : pending) {
    if (cancelled && cancelled())
      throw std::runtime_error("image request cancelled");
    const auto bytes =
        w->dtype == WeightDType::kBf16
            ? w->bytes
            : (w->dtype == WeightDType::kF32 ? w->bytes + w->bytes / 2
                                             : w->bytes + w->bytes * 2);
    // A tensor larger than the budget is uploaded alone.
    if (batches.empty() ||
        bytes > kBatchBytes - std::min(batches.back().bytes, kBatchBytes)) {
      if (batches.size() == kBatches)
        store();
      batches.emplace_back();
    }
    auto& batch = batches.back();
    auto target = Stage(*w);
    void* destination = target.raw.data ? target.raw.data : target.m.data;
    batch.weights.emplace_back(name, w, std::move(target));
    batch.bytes += bytes;
    const bool queued =
        uploader->Copy(w->file, w->offset, w->bytes, destination, &error);
    batch.end = uploader->Position();
    if (!queued)
      break;
  }
  while (!batches.empty())
    store();
  uploader_ = std::move(uploader);
  return true;
}

Matrix Runtime::Store(std::string_view name, const qwen_image_21::Weight& w,
                      StagedWeight target, std::vector<Matrix>* garbage) {
  Matrix m = std::move(target.m);
  const int rows = m.rows, cols = m.cols;
  const auto count = static_cast<std::size_t>(rows) * cols;
  const auto lora = loras_.find(name);
  const bool has_loras = lora != loras_.end() && !lora->second.empty();
  const bool convolution = w.shape.size() == 4 && w.shape[2] == w.shape[3] &&
                           ConvolutionShape(w.shape[1], rows, w.shape[2]);
  const bool dense_pack =
      w.shape.size() == 2 && DenseShape(rows, cols) &&
      name.ends_with(".weight") &&
      !weights_.Contains(std::string(name.substr(0, name.size() - 7)) +
                         ".bias");
  const auto recycle = [&](Matrix buf) {
    if (garbage && buf.owner)
      garbage->push_back(std::move(buf));
  };

  if (target.raw.data) {
    if (w.dtype == WeightDType::kF32) {
      if (has_loras) {
        MergeLoras(m, &target.raw, lora->second, dense_pack, garbage);
        recycle(std::move(target.raw));
      } else {
        FloatToBf16<<<Blocks(count), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(target.raw.data), Ptr(m), count);
        recycle(std::move(target.raw));
      }
    } else if (w.dtype == WeightDType::kI8 || w.dtype == WeightDType::kF8E4M3) {
      Matrix scale_dev, scale_raw;
      std::size_t scale_count = 0;
      if (name.ends_with(".weight")) {
        const std::string base(name.substr(0, name.size() - 7));
        std::string scale_key;
        if (weights_.Contains(base + "._weight_scale"))
          scale_key = base + "._weight_scale";
        else if (weights_.Contains(base + ".weight_scale"))
          scale_key = base + ".weight_scale";
        if (!scale_key.empty()) {
          const auto& sw = weights_.Get(scale_key);
          if (sw.dtype != WeightDType::kF32 && sw.dtype != WeightDType::kBf16)
            throw std::runtime_error(
                "unsupported Qwen-Image scale dtype for " + scale_key);
          const std::size_t elem_bytes = sw.dtype == WeightDType::kF32 ? 4U : 2U;
          const std::size_t count_elems = sw.bytes / elem_bytes;
          if (sw.bytes < elem_bytes ||
              (count_elems != 1U &&
               count_elems != static_cast<std::size_t>(rows)))
            throw std::runtime_error(
                "unsupported Qwen-Image scale shape for " + scale_key);
          if (sw.dtype == WeightDType::kF32) {
            scale_dev = Raw(sw.bytes);
            UploadMapped(scale_dev.data, sw.data, sw.bytes);
          } else {
            scale_raw = Raw(sw.bytes);
            UploadMapped(scale_raw.data, sw.data, sw.bytes);
            scale_dev = Raw(count_elems * 4U);
            Bf16ToFloat<<<Blocks(count_elems), 256, 0, stream_>>>(
                Ptr(scale_raw), reinterpret_cast<float*>(scale_dev.data),
                count_elems);
            Check(hipGetLastError());
          }
          scale_count = count_elems;
        }
        if (w.dtype == WeightDType::kI8 &&
            weights_.Contains(base + "._weight_zero_point")) {
          const auto& zp = weights_.Get(base + "._weight_zero_point");
          if (zp.dtype != WeightDType::kI8)
            throw std::runtime_error(
                "unsupported Qwen-Image zero point dtype for " + base);
          const auto* zp_bytes = static_cast<const std::int8_t*>(zp.data);
          for (std::size_t zi = 0; zi < zp.bytes; ++zi) {
            if (zp_bytes[zi] != 0)
              throw std::runtime_error(
                  "unsupported non-zero Qwen-Image zero point for " + base);
          }
        }
      }
      const float* scale_ptr =
          scale_dev.data ? reinterpret_cast<const float*>(scale_dev.data)
                         : nullptr;
      if (w.dtype == WeightDType::kI8) {
        const std::uint32_t convrot_gs = ConvrotGroupSize(weights_, name, cols);
        if (convrot_gs != 0U) {
          const dim3 grid(
              static_cast<unsigned>(rows),
              static_cast<unsigned>(cols / static_cast<int>(convrot_gs)));
          Int8ConvrotToBf16<<<
              grid, convrot_gs / 4U,
              static_cast<std::size_t>(convrot_gs) * sizeof(float), stream_>>>(
              reinterpret_cast<const std::int8_t*>(target.raw.data), scale_ptr,
              Ptr(m), rows, cols, scale_count, convrot_gs);
        } else {
          Int8ToBf16<<<Blocks(count), 256, 0, stream_>>>(
              reinterpret_cast<const std::int8_t*>(target.raw.data), scale_ptr,
              Ptr(m), count, cols, scale_count);
        }
        Check(hipGetLastError());
      } else {
        if (ConvrotGroupSize(weights_, name, cols) != 0U)
          throw std::runtime_error("unsupported convrot on FP8 weight: " +
                                   std::string(name));
        Fp8E4M3ToBf16<<<Blocks(count), 256, 0, stream_>>>(
            reinterpret_cast<const std::uint8_t*>(target.raw.data), scale_ptr,
            Ptr(m), count, cols, scale_count);
        Check(hipGetLastError());
      }
      recycle(std::move(scale_raw));
      recycle(std::move(scale_dev));
      recycle(std::move(target.raw));
      if (has_loras)
        MergeLoras(m, nullptr, lora->second, dense_pack, garbage);
    } else {
      recycle(std::move(target.raw));
      if (has_loras)
        MergeLoras(m, nullptr, lora->second, dense_pack, garbage);
    }
  } else if (has_loras) {
    MergeLoras(m, nullptr, lora->second, dense_pack, garbage);
  }

  if (!m.packed && convolution) {
    auto ordered = New(rows, ConvolutionColumns(w.shape[1], w.shape[2]));
    OrderConvolution(m.data, ordered.data, rows, w.shape[1], w.shape[2],
                     stream_);
    recycle(std::move(m));
    m = std::move(ordered);
  }
  if (!m.packed && (convolution || dense_pack)) {
    auto packed = NewPacked(rows, m.cols);
    PackDense16(m.data, packed.data, rows, m.cols, stream_);
    recycle(std::move(m));
    m = std::move(packed);
  }
  weight_bytes_ += count * 2;
  device_weights_.emplace(std::string(name), m);
  return m;
}

void Runtime::ReleaseLoraScratch() {
  lora_scratch_ = {};
  lora_scratch_bytes_ = 0;
  cached_down_source_ = nullptr;
  cached_down_count_ = 0;
  cached_down_ = {};
  lora_garbage_.clear();
}

Matrix Runtime::EnsureLoraScratch(std::size_t bytes) {
  if (!lora_scratch_.data || lora_scratch_bytes_ < bytes) {
    if (lora_scratch_.data)
      lora_garbage_.push_back(std::move(lora_scratch_));
    lora_scratch_ = Raw(bytes);
    lora_scratch_bytes_ = bytes;
  }
  return lora_scratch_;
}

Matrix Runtime::UploadLoraTensor(const LoraTensor& tensor, std::size_t first,
                                 std::size_t count, bool cache,
                                 std::vector<Matrix>* garbage) {
  if (cache && first == 0 && cached_down_source_ == tensor.data &&
      cached_down_dtype_ == tensor.dtype && cached_down_count_ == count &&
      cached_down_.data != nullptr) {
    return cached_down_;
  }
  const std::size_t elem_bytes = tensor.dtype == LoraDtype::kF32 ? 4 : 2;
  const auto* src =
      static_cast<const std::byte*>(tensor.data) + first * elem_bytes;
  Matrix out = Raw(count * 4);
  if (tensor.dtype == LoraDtype::kF32) {
    UploadMapped(out.data, src, count * 4);
  } else {
    Matrix raw = Raw(count * 2);
    UploadMapped(raw.data, src, count * 2);
    if (tensor.dtype == LoraDtype::kBf16) {
      Bf16ToFloat<<<Blocks(count), 256, 0, stream_>>>(
          Ptr(raw), reinterpret_cast<float*>(out.data), count);
    } else {
      F16ToFloat<<<Blocks(count), 256, 0, stream_>>>(
          raw.data, reinterpret_cast<float*>(out.data), count);
    }
    if (garbage)
      garbage->push_back(std::move(raw));
  }
  if (cache && first == 0) {
    if (cached_down_.data) {
      if (garbage)
        garbage->push_back(std::move(cached_down_));
      else
        lora_garbage_.push_back(std::move(cached_down_));
    }
    cached_down_source_ = tensor.data;
    cached_down_dtype_ = tensor.dtype;
    cached_down_count_ = count;
    cached_down_ = out;
  }
  return out;
}

// Terms apply in order to an FP32 copy of the uploaded BF16 weight (or directly
// to an FP32 checkpoint tensor), then round/pack back to BF16 once.
void Runtime::MergeLoras(Matrix& weight, const Matrix* fp32_base,
                         std::span<const LoraTerm> terms, bool pack_output,
                         std::vector<Matrix>* garbage) {
  const auto recycle = [&](Matrix buf) {
    if (garbage && buf.owner)
      garbage->push_back(std::move(buf));
  };
  for (const auto& term : terms) {
    const auto& patch = *term.patch;
    if (patch.base_row < 0 || patch.base_row + patch.rows > weight.rows ||
        patch.cols != weight.cols)
      throw std::logic_error("LoRA patch shape mismatch: " + patch.target);
  }

  // Fast path: fuse BF16 load + FP32 low-rank update + PackDense16 store.
  bool can_fuse = fp32_base == nullptr && pack_output &&
                  (weight.rows % 64) == 0 && (weight.cols % 64) == 0 &&
                  !terms.empty() && terms.size() <= 16;
  if (can_fuse) {
    for (const auto& term : terms) {
      const auto& patch = *term.patch;
      if (patch.diff.data || patch.magnitude.data || patch.base_row != 0 ||
          patch.rows != weight.rows || patch.cols != weight.cols ||
          patch.rank < 1 || patch.rank > 128) {
        can_fuse = false;
        break;
      }
    }
  }
  if (can_fuse) {
    std::array<LoraFactor, 16> factors{};
    std::vector<Matrix> factor_buffers;
    factor_buffers.reserve(terms.size() * 2);
    for (std::size_t i = 0; i < terms.size(); ++i) {
      const auto& patch = *terms[i].patch;
      const auto first = static_cast<std::size_t>(patch.first_row);
      auto up = UploadLoraTensor(
          patch.up, first * patch.rank,
          static_cast<std::size_t>(patch.rows) * patch.rank, false, garbage);
      auto down = UploadLoraTensor(
          patch.down, 0, static_cast<std::size_t>(patch.rank) * patch.cols,
          true, garbage);
      factors[i] = {reinterpret_cast<const float*>(up.data),
                    reinterpret_cast<const float*>(down.data), patch.rank,
                    patch.scale * terms[i].strength};
      factor_buffers.push_back(std::move(up));
      factor_buffers.push_back(std::move(down));
    }
    auto packed = NewPacked(weight.rows, weight.cols);
    if (!MergeLoraPackDense16(weight.data, packed.data, weight.rows,
                              weight.cols, factors.data(),
                              static_cast<int>(terms.size()), stream_))
      throw std::logic_error("fused LoRA pack failed");
    Check(hipGetLastError());
    recycle(std::move(weight));
    weight = std::move(packed);
    for (auto& buf : factor_buffers)
      recycle(std::move(buf));
    return;
  }

  // Fast path: single-term DoRA reads BF16 base weights directly.
  if (fp32_base == nullptr && terms.size() == 1 &&
      terms[0].patch->magnitude.data != nullptr &&
      terms[0].patch->base_row == 0 && terms[0].patch->rows == weight.rows) {
    const auto& patch = *terms[0].patch;
    const auto first = static_cast<std::size_t>(patch.first_row);
    const auto count = static_cast<std::size_t>(patch.rows) * patch.cols;
    auto scratch = EnsureLoraScratch(count * 4);
    auto* dw = reinterpret_cast<float*>(scratch.data);
    auto up = UploadLoraTensor(
        patch.up, first * patch.rank,
        static_cast<std::size_t>(patch.rows) * patch.rank, false, garbage);
    auto down = UploadLoraTensor(
        patch.down, 0, static_cast<std::size_t>(patch.rank) * patch.cols,
        true, garbage);
    auto magnitude =
        UploadLoraTensor(patch.magnitude, first, patch.rows, false, garbage);
    LoraLowRank(blas_, dw, reinterpret_cast<const float*>(up.data),
                reinterpret_cast<const float*>(down.data), patch.rows,
                patch.cols, patch.rank, patch.scale, 0.0F);
    if (pack_output) {
      LoraDoraFromBf16(weight.data, dw, nullptr,
                       reinterpret_cast<const float*>(magnitude.data),
                       patch.rows, patch.cols, terms[0].strength, stream_);
      auto packed = NewPacked(weight.rows, weight.cols);
      PackDense16FromFloat(dw, packed.data, weight.rows, weight.cols, stream_);
      recycle(std::move(weight));
      weight = std::move(packed);
    } else {
      LoraDoraFromBf16(weight.data, dw, weight.data,
                       reinterpret_cast<const float*>(magnitude.data),
                       patch.rows, patch.cols, terms[0].strength, stream_);
    }
    recycle(std::move(up));
    recycle(std::move(down));
    recycle(std::move(magnitude));
    Check(hipGetLastError());
    return;
  }

  const auto n = weight.size();
  float* w = nullptr;
  if (fp32_base != nullptr) {
    w = reinterpret_cast<float*>(fp32_base->data);
  } else {
    auto scratch = EnsureLoraScratch(n * 4);
    w = reinterpret_cast<float*>(scratch.data);
    Bf16ToFloat<<<Blocks(n), 256, 0, stream_>>>(Ptr(weight), w, n);
  }
  for (const auto& term : terms) {
    const auto& patch = *term.patch;
    const auto first = static_cast<std::size_t>(patch.first_row);
    // The patch covers rows [base_row, base_row + rows) of the weight.
    const auto count = static_cast<std::size_t>(patch.rows) * patch.cols;
    auto* rows = w + static_cast<std::size_t>(patch.base_row) * patch.cols;
    if (patch.diff.data) {
      const std::size_t elem_bytes = patch.diff.dtype == LoraDtype::kF32 ? 4 : 2;
      const auto* src = static_cast<const std::byte*>(patch.diff.data) +
                        first * patch.cols * elem_bytes;
      auto diff = Raw(count * elem_bytes);
      UploadMapped(diff.data, src, count * elem_bytes);
      if (patch.diff.dtype == LoraDtype::kF32) {
        AddScaledDiffF32<<<Blocks(count), 256, 0, stream_>>>(
            rows, reinterpret_cast<const float*>(diff.data), term.strength,
            count);
      } else if (patch.diff.dtype == LoraDtype::kBf16) {
        AddScaledDiffBf16<<<Blocks(count), 256, 0, stream_>>>(
            rows, Ptr(diff), term.strength, count);
      } else {
        AddScaledDiffF16<<<Blocks(count), 256, 0, stream_>>>(
            rows, diff.data, term.strength, count);
      }
      recycle(std::move(diff));
      continue;
    }
    auto up = UploadLoraTensor(
        patch.up, first * patch.rank,
        static_cast<std::size_t>(patch.rows) * patch.rank, false, garbage);
    auto down = UploadLoraTensor(
        patch.down, 0, static_cast<std::size_t>(patch.rank) * patch.cols,
        true, garbage);
    const auto* u = reinterpret_cast<const float*>(up.data);
    const auto* d = reinterpret_cast<const float*>(down.data);
    if (!patch.magnitude.data) {
      LoraLowRank(blas_, rows, u, d, patch.rows, patch.cols, patch.rank,
                  patch.scale * term.strength, 1.0F);
      recycle(std::move(up));
      recycle(std::move(down));
      continue;
    }
    auto delta = Raw(count * 4);
    auto* dw = reinterpret_cast<float*>(delta.data);
    LoraLowRank(blas_, dw, u, d, patch.rows, patch.cols, patch.rank,
                patch.scale, 0.0F);
    auto magnitude =
        UploadLoraTensor(patch.magnitude, first, patch.rows, false, garbage);
    LoraDora(rows, dw, reinterpret_cast<const float*>(magnitude.data),
             patch.rows, patch.cols, term.strength, stream_);
    recycle(std::move(up));
    recycle(std::move(down));
    recycle(std::move(delta));
    recycle(std::move(magnitude));
  }
  if (pack_output) {
    auto packed = NewPacked(weight.rows, weight.cols);
    PackDense16FromFloat(w, packed.data, weight.rows, weight.cols, stream_);
    recycle(std::move(weight));
    weight = std::move(packed);
  } else {
    FloatToBf16<<<Blocks(n), 256, 0, stream_>>>(w, Ptr(weight), n);
  }
  Check(hipGetLastError());
}

std::vector<std::string> Runtime::SetLoras(
    std::map<std::string, std::vector<LoraTerm>, std::less<>> terms) {
  std::vector<std::string> rebuild;
  const auto drop = [&](const std::string& name) {
    const auto it = device_weights_.find(name);
    if (it == device_weights_.end())
      return false;
    weight_bytes_ -= it->second.size() * 2;
    device_weights_.erase(it);
    return true;
  };
  for (const auto& entry : loras_)
    if (!terms.contains(entry.first) && drop(entry.first))
      rebuild.push_back(entry.first);
  for (const auto& [name, next] : terms) {
    const auto old = loras_.find(name);
    if (old != loras_.end() && device_weights_.contains(name) &&
        std::equal(old->second.begin(), old->second.end(), next.begin(),
                   next.end(), [](const LoraTerm& a, const LoraTerm& b) {
                     return a.patch == b.patch && a.strength == b.strength;
                   }))
      continue;
    drop(name);
    rebuild.push_back(name);
  }
  loras_ = std::move(terms);
  return rebuild;
}

void Runtime::Evict(std::string_view prefix) {
  Synchronize();
  for (auto it = device_weights_.begin(); it != device_weights_.end();) {
    if (it->first.starts_with(prefix)) {
      weight_bytes_ -= it->second.size() * 2;
      it = device_weights_.erase(it);
    } else {
      ++it;
    }
  }
  std::erase(prefetched_groups_, prefix);
  Trim();
}

void Runtime::ProjectHeads(const Matrix& x, const HeadNames& names,
                           const Matrix& frequencies, RotaryPairs pairs,
                           const Matrix& queries, const Matrix& keys, int row) {
  const int key_heads = keys.cols / 256;
  if (x.cols != 4096 || frequencies.rows != x.rows || frequencies.cols != 256 ||
      !queries.packed || queries.cols != 4096 || !keys.packed ||
      keys.cols != key_heads * 256 || keys.rows != queries.rows || row < 0 ||
      row % 16 || row > queries.rows - x.rows)
    throw std::logic_error("Qwen-Image head projection shape mismatch");
  constexpr int kBlock = HeadBlock(128);
  const auto first = static_cast<std::size_t>(row) / 16 * kBlock;
  const int stride = static_cast<int>(PaddedRows(queries.rows) / 16);
  const auto rotary = reinterpret_cast<const float*>(frequencies.data);
  const auto rotate = [&](const std::string& projection,
                          const std::string& norm, std::uint16_t* output,
                          int heads, int pitch) {
    const auto w = Weight(norm + ".weight");
    const auto projected = Linear(x, projection);
    if (w.size() != 128 || projected.cols != heads * 128)
      throw std::logic_error("Qwen-Image head normalization shape mismatch");
    NormalizeRotary128(projected.data, output, w.data, rotary, x.rows, heads,
                       stride, pitch, 1e-6F, pairs, stream_);
  };
  rotate(names.q, names.q_norm, queries.data + first, 32, kBlock);
  rotate(names.k, names.k_norm, keys.data + 2 * first, key_heads, 2 * kBlock);
  const auto w = Weight(names.v + ".weight");
  if (!w.packed || w.rows != key_heads * 128 || w.cols != 4096)
    throw std::logic_error("Qwen-Image value projection shape mismatch");
  DenseValues(w.data, PackedInput(x).data, keys.data + 2 * first, stride,
              x.rows, w.rows, stream_);
  Check(hipGetLastError());
}

Matrix Runtime::HeadAttention(const Matrix& queries, int start, int count,
                              std::span<const KeyRows> spans,
                              const Matrix& limits) {
  if (!queries.packed || queries.cols != 4096 || start < 0 || start % 16 ||
      count < 1 || start > queries.rows - count || spans.empty() ||
      spans.size() > 3 || (limits.data && limits.rows < start + count))
    throw std::logic_error("Qwen-Image head attention shape mismatch");
  KeySpans keys;
  const int width = spans[0].keys.cols;
  keys.repeat = 8192 / width;
  for (std::size_t i = 0; i < spans.size(); ++i) {
    const auto& [matrix, rows] = spans[i];
    if (!matrix.packed || matrix.cols != width || keys.repeat * width != 8192 ||
        rows < 1 || rows > matrix.rows)
      throw std::logic_error("Qwen-Image head attention key mismatch");
    keys.data[i] = matrix.data;
    keys.stride[i] = static_cast<int>(PaddedRows(matrix.rows) / 16);
    keys.rows[i] = rows;
  }
  auto out = NewPacked(count, 4096);
  Attention128(
      queries.data + static_cast<std::size_t>(start) / 16 * HeadBlock(128),
      static_cast<int>(PaddedRows(queries.rows) / 16), keys, out.data, 32,
      count, stream_,
      limits.data ? reinterpret_cast<const int*>(limits.data) + start
                  : nullptr);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::VisionAttention(const Matrix& qkv, const Matrix& frequencies) {
  constexpr int kHeads = 16, kPadded = 80;
  if (qkv.cols != 3 * kHeads * 72 || frequencies.rows != qkv.rows ||
      frequencies.cols != 144)
    throw std::logic_error("Qwen-Image vision attention shape mismatch");
  const auto queries = NewPacked(qkv.rows, kHeads * kPadded),
             keys = NewPacked(qkv.rows, 2 * kHeads * kPadded);
  RotaryHeads72(qkv.data, queries.data, keys.data,
                reinterpret_cast<const float*>(frequencies.data), qkv.rows,
                stream_);
  const int stride = static_cast<int>(PaddedRows(qkv.rows) / 16);
  auto out = New(qkv.rows, kHeads * 72);
  Attention72(queries.data, stride,
              {.data = {keys.data}, .stride = {stride}, .rows = {qkv.rows}},
              out.data, kHeads, qkv.rows, stream_);
  Check(hipGetLastError());
  return out;
}

std::size_t Runtime::CachedBytes() const {
  return pool_->cached_bytes;
}

std::size_t Runtime::MissingBytes(std::string_view prefix) const {
  std::size_t bytes = 0;
  for (const auto& [name, w] : weights_.Group(prefix)) {
    if (device_weights_.contains(name) || IsAuxiliaryWeight(name, *w))
      continue;
    if (w->dtype == WeightDType::kBf16)
      bytes += w->bytes;
    else if (w->dtype == WeightDType::kF32)
      bytes += w->bytes / 2;
    else
      bytes += w->bytes * 2;
  }
  return bytes;
}

void Runtime::SetCacheLimit(std::size_t bytes) {
  pool_->Limit(bytes);
}

void Runtime::EndUploads() {
  uploader_.reset();
}

void Runtime::Trim() {
  Synchronize();
  EndUploads();
  ReleaseLoraScratch();
  packed_source_ = {};
  packed_input_ = {};
  pool_->Clear();
}

Matrix Runtime::PackedInput(const Matrix& x) {
  if (x.packed)
    return x;
  // Inputs are immutable. Retaining the source owner prevents pool reuse
  // from mistaking a new tensor for a cached QKV/gate-up input.
  if (packed_source_.data != x.data || packed_source_.rows != x.rows ||
      packed_source_.cols != x.cols) {
    auto packed = NewPacked(x.rows, x.cols);
    PackDense16(x.data, packed.data, x.rows, x.cols, stream_);
    packed_source_ = x;
    packed_input_ = std::move(packed);
  }
  return packed_input_;
}

void Runtime::Matmul(const Matrix& x, const Matrix& w, Matrix& output,
                     const Matrix* bias, bool convolution) {
  if (x.cols != w.cols || output.cols != w.rows || output.rows != x.rows)
    throw std::logic_error("Qwen-Image GEMM shape mismatch");
  if (bias && bias->size() != static_cast<std::size_t>(output.cols))
    throw std::logic_error("Qwen-Image bias shape mismatch");
  if (w.packed) {
    if (bias)
      throw std::logic_error("Qwen-Image packed projection contract mismatch");
    const auto packed = PackedInput(x);
    if (!DenseBf16(w.data, packed.data, output.data, x.rows, w.rows, x.cols,
                   stream_))
      throw std::logic_error("unsupported Qwen-Image packed projection");
    Check(hipGetLastError());
    return;
  }
  if (x.packed)
    throw std::logic_error(
        "Qwen-Image packed input requires a packed projection");
  const float alpha = 1, beta = 0;
  Matrix accumulation;
  void* dst = output.data;
  if (bias) {
    accumulation = Raw(output.size() * 4);
    dst = accumulation.data;
  }
  if (!gemm_.Run(w.data, x.data, dst, x.rows, w.rows, x.cols, bias != nullptr,
                 stream_))
    BlasCheck(hipblasGemmEx(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, x.rows,
                            x.cols, &alpha, w.data, HIP_R_16BF, w.cols, x.data,
                            HIP_R_16BF, x.cols, &beta, dst,
                            bias ? HIP_R_32F : HIP_R_16BF, output.cols,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  if (bias) {
    if (convolution)
      Bias<true><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
    else
      Bias<false><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
  }
  Check(hipGetLastError());
}

Matrix Runtime::Linear(const Matrix& x, const std::string& name) {
  const auto w = Weight(name + ".weight");
  auto out = New(x.rows, w.rows);
  Matrix bias;
  if (weights_.Contains(name + ".bias"))
    bias = Weight(name + ".bias");
  Matmul(x, w, out, bias.data ? &bias : nullptr,
         weights_.Get(name + ".weight").shape.size() > 2);
  return out;
}

Matrix Runtime::Normalize(const Matrix& x, Norm kind, const std::string& weight,
                          float epsilon) {
  Matrix w, bias;
  if (!weight.empty()) {
    w = Weight(weight + (kind == Norm::kVae ? ".gamma" : ".weight"));
    if (weights_.Contains(weight + ".bias"))
      bias = Weight(weight + ".bias");
    if (w.size() != static_cast<std::size_t>(x.cols))
      throw std::logic_error("Qwen-Image norm shape mismatch");
    if (bias.data && bias.size() != w.size())
      throw std::logic_error("Qwen-Image norm bias shape mismatch");
  }
  auto out = New(x.rows, x.cols);
  NormalizeRows(x.data, out.data, w.data, bias.data, x.rows, x.cols, kind,
                epsilon, stream_);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Activate(const Matrix& x, Activation activation) {
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), nullptr, Ptr(out), x.size(), static_cast<int>(activation), 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::GatedLinear(const Matrix& x, const std::string& gate,
                            const std::string& up) {
  const auto g = Weight(gate + ".weight"), u = Weight(up + ".weight");
  if (!g.packed || !u.packed || g.rows != u.rows || g.cols != u.cols ||
      x.cols != g.cols)
    throw std::logic_error("Qwen-Image gated projection contract mismatch");
  auto out = NewPacked(x.rows, g.rows);
  const auto packed = PackedInput(x);
  if (!DenseSwiGlu(g.data, u.data, packed.data, out.data, x.rows, g.rows,
                   x.cols, stream_))
    throw std::logic_error("unsupported Qwen-Image gated projection");
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Add(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols)
    throw std::logic_error("residual shape");
  auto out = New(a.rows, a.cols);
  Elementwise<<<Blocks(a.size()), 256, 0, stream_>>>(Ptr(a), Ptr(b), Ptr(out),
                                                     a.size(), 5, 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Sub(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols)
    throw std::logic_error("residual shape");
  auto out = New(a.rows, a.cols);
  Elementwise<<<Blocks(a.size()), 256, 0, stream_>>>(Ptr(a), Ptr(b), Ptr(out),
                                                     a.size(), 9, 0);
  Check(hipGetLastError());
  return out;
}

float Runtime::RelativeL1(const Matrix& current, const Matrix& previous) {
  if (current.packed || previous.packed || current.rows != previous.rows ||
      current.cols != previous.cols)
    throw std::logic_error("Qwen-Image relative L1 shape mismatch");
  auto scratch = Raw(static_cast<std::size_t>(kRelativeL1Blocks) * 2 * 4);
  TeaCacheRelativeL1(current.data, previous.data, current.size(),
                     reinterpret_cast<float*>(scratch.data), stream_);
  float pair[2]{0.0F, 0.0F};
  Check(hipMemcpyAsync(pair, scratch.data, sizeof(pair), hipMemcpyDeviceToHost,
                       stream_));
  Synchronize();
  return pair[1] > 1e-6F ? pair[0] / pair[1] : 1.0F;
}

Matrix Runtime::ModulationFactors(const Matrix& mod, bool gates) {
  if (mod.rows != 2 || mod.cols != (gates ? 16384 : 4096))
    throw std::logic_error("Qwen-Image modulation factors shape mismatch");
  auto out = New(mod.rows, mod.cols);
  PrepareModulation<<<Blocks(mod.size()), 256, 0, stream_>>>(Ptr(mod), Ptr(out),
                                                             mod.size(), gates);
  Check(hipGetLastError());
  return out;
}

namespace {
/// Values of a one-row modulation matrix for one part of the block.
const B* ModulationPart(const Matrix& x, const Matrix& mod, int part) {
  if (x.packed || x.cols != 4096 || mod.rows != 1 ||
      (mod.cols != 4096 && mod.cols != 16384) || part < 0 ||
      part >= mod.cols / x.cols)
    throw std::logic_error("Qwen-Image modulation shape mismatch");
  return Ptr(mod) + static_cast<std::size_t>(part) * x.cols;
}
}  // namespace

Matrix Runtime::NormalizeModulate(const Matrix& x, const Matrix& mod,
                                  int part) {
  const auto* factors = ModulationPart(x, mod, part);
  auto out = NewPacked(x.rows, x.cols);
  NormModulation<<<x.rows, 256, 0, stream_>>>(Ptr(x), factors, Ptr(out),
                                              x.rows);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Modulate(const Matrix& x, const Matrix& mod, int part,
                         const Matrix& residual) {
  const auto* factors = ModulationPart(x, mod, part);
  if (residual.rows != x.rows || residual.cols != x.cols)
    throw std::logic_error("Qwen-Image modulation shape mismatch");
  auto out = New(x.rows, x.cols);
  Modulation<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), factors, Ptr(residual), Ptr(out), x.rows, x.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Attention(const Matrix& q, const Matrix& k, const Matrix& v) {
  const int dim = q.cols;
  if (k.cols != dim || v.cols != dim || v.rows != k.rows)
    throw std::logic_error("attention shape mismatch");
  auto out = New(q.rows, dim);
  auto vf = Raw(v.size() * 4), of = Raw(out.size() * 4);
  Bf16ToFloat<<<Blocks(v.size()), 256, 0, stream_>>>(
      Ptr(v), reinterpret_cast<float*>(vf.data), v.size());
  const int tile = std::min(128, q.rows);
  auto scores = Raw(static_cast<std::size_t>(tile) * k.rows * 4);
  auto probabilities = Raw(static_cast<std::size_t>(tile) * k.rows * 4);
  const float alpha = 1, beta = 0;
  for (int start = 0; start < q.rows; start += tile) {
    const int count = std::min(tile, q.rows - start);
    auto* queries = q.data + static_cast<std::size_t>(start) * dim;
    if (!gemm_.RunBatched(k.data, queries, scores.data, count, k.rows, dim, 1,
                          static_cast<std::int64_t>(k.rows) * dim,
                          static_cast<std::int64_t>(q.rows) * dim,
                          static_cast<std::int64_t>(k.rows) * count, stream_))
      BlasCheck(hipblasGemmEx(
          blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, k.rows, count, dim, &alpha, k.data,
          HIP_R_16BF, dim, queries, HIP_R_16BF, dim, &beta, scores.data,
          HIP_R_32F, k.rows, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    Softmax<<<count, 256, 0, stream_>>>(
        reinterpret_cast<float*>(scores.data),
        reinterpret_cast<float*>(probabilities.data), k.rows,
        1.0F / std::sqrt(float(dim)));
    BlasCheck(hipblasGemmEx(
        blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, count, k.rows, &alpha, vf.data,
        HIP_R_32F, dim, probabilities.data, HIP_R_32F, k.rows, &beta,
        reinterpret_cast<float*>(of.data) +
            static_cast<std::size_t>(start) * dim,
        HIP_R_32F, dim, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  }
  FloatToBf16<<<Blocks(out.size()), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(of.data), Ptr(out), out.size());
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Pad(const Matrix& x, int rows) {
  if (x.rows >= rows)
    return x;
  auto out = New(rows, x.cols);
  Check(hipMemcpyAsync(out.data, x.data, x.size() * 2, hipMemcpyDeviceToDevice,
                       stream_));
  return out;
}

Matrix Runtime::Concat(std::span<const Matrix> matrices) {
  if (matrices.empty())
    throw std::logic_error("empty tensor concatenation");
  int rows = 0;
  for (const auto& m : matrices) {
    if (m.cols != matrices[0].cols)
      throw std::logic_error("concat shape");
    rows += m.rows;
  }
  auto out = New(rows, matrices[0].cols);
  std::size_t offset = 0;
  for (const auto& m : matrices) {
    Check(hipMemcpyAsync(out.data + offset, m.data, m.size() * 2,
                         hipMemcpyDeviceToDevice, stream_));
    offset += m.size();
  }
  return out;
}

Matrix Runtime::Columns(const Matrix& x, int start, int count) {
  if (start < 0 || count <= 0 || start > x.cols - count)
    throw std::logic_error("column slice");
  auto out = New(x.rows, count);
  CopyColumns<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(out), x.rows,
                                                       x.cols, start, count);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Embed(const Matrix& weights,
                      std::span<const std::uint32_t> ids) {
  for (auto id : ids)
    if (id >= static_cast<unsigned>(weights.rows))
      throw std::logic_error("token ID range");
  auto indices = Raw(ids.size() * 4);
  CopyToDevice(indices.data, ids.data(), ids.size() * 4);
  Synchronize();
  auto out = New(static_cast<int>(ids.size()), weights.cols);
  Embedding<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(weights), Ptr(out), reinterpret_cast<std::uint32_t*>(indices.data),
      out.rows, out.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ReplaceRows(const Matrix& x, const Matrix& values,
                            std::span<const int> positions, bool add) {
  if (values.rows != static_cast<int>(positions.size()) ||
      values.cols != x.cols)
    throw std::logic_error("image scatter shape");
  for (int i : positions)
    if (i < 0 || i >= x.rows)
      throw std::logic_error("image scatter index");
  auto indices = Raw(positions.size() * 4);
  CopyToDevice(indices.data, positions.data(), positions.size() * 4);
  Synchronize();
  auto out = New(x.rows, x.cols);
  Check(hipMemcpyAsync(out.data, x.data, x.size() * 2, hipMemcpyDeviceToDevice,
                       stream_));
  Scatter<<<Blocks(values.size()), 256, 0, stream_>>>(
      Ptr(values), Ptr(out), reinterpret_cast<int*>(indices.data), values.rows,
      values.cols, add);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Conv(const Matrix& x, int height, int width,
                     const std::string& name, const ConvOptions& options) {
  const auto& spec = weights_.Get(name + ".weight");
  if (spec.shape.size() != 4 || spec.shape[1] != x.cols ||
      spec.shape[2] != spec.shape[3] || x.rows != height * width)
    throw std::logic_error("convolution shape: " + name);
  const int kernel = spec.shape[2];
  const int rows = options.sampling == Sampling::kHalf     ? x.rows / 4
                   : options.sampling == Sampling::kDouble ? x.rows * 4
                                                           : x.rows;
  auto out = New(rows, spec.shape[0]);
  if (options.residual.data &&
      (options.residual.rows != out.rows || options.residual.cols != out.cols))
    throw std::logic_error("convolution residual shape: " + name);
  const auto w = Weight(name + ".weight");
  Matrix bias, input = x;
  if (weights_.Contains(name + ".bias"))
    bias = Weight(name + ".bias");
  if (kernel == 3) {
    Matrix gamma;
    if (!options.norm.empty())
      gamma = Weight(options.norm + ".gamma");
    // Fragments read up to 64 pixels past a row, and loads run ahead.
    input = Raw((ImageBlockValues(height, width, x.cols) + 2048) * 2);
    PackImage(x.data, gamma.data, input.data, height, width, x.cols, stream_);
  } else {
    input = Pad(x, kConvolveRows);
  }
  if (!w.packed ||
      !Convolve(input.data, w.data, bias.data, options.residual.data, out.data,
                height, width, x.cols, out.cols, kernel, options.sampling,
                stream_))
    throw std::logic_error("unsupported Qwen-Image convolution: " + name);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::DownShortcut(const Matrix& x, int height, int width,
                             int out_channels, int temporal, int spatial) {
  auto out = New((height / spatial) * (width / spatial), out_channels);
  Shortcut<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(out), height,
                                                    width, x.cols, out_channels,
                                                    temporal, spatial, false);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UpShortcut(const Matrix& x, int height, int width,
                           int out_channels, int temporal) {
  auto out = New(height * width * 4, out_channels);
  Shortcut<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(out), height, width, x.cols, out_channels, temporal, 2, true);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Euler(const Matrix& x, const Matrix& velocity, float dt) {
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(velocity), Ptr(out), out.size(), 6, dt);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Guidance(const Matrix& positive, const Matrix& negative,
                         float scale) {
  if (positive.rows != negative.rows || positive.cols != negative.cols)
    throw std::logic_error("Qwen-Image guidance shape mismatch");
  auto out = New(positive.rows, positive.cols);
  Elementwise<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(positive), Ptr(negative), Ptr(out), out.size(), 7, scale);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::NoiseMix(const Matrix& noise, const Matrix& image,
                         float sigma) {
  if (noise.rows != image.rows || noise.cols != image.cols)
    throw std::logic_error("Qwen-Image start latent shape mismatch");
  auto out = New(noise.rows, noise.cols);
  Elementwise<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(noise), Ptr(image), Ptr(out), out.size(), 8, sigma);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::LatentScale(const Matrix& x, std::span<const float> mean,
                            std::span<const float> stddev, bool encode) {
  auto m = Upload(mean, 1, 64), s = Upload(stddev, 1, 64);
  auto out = New(x.rows, x.cols);
  ScaleLatents<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(out), Ptr(m), Ptr(s), out.size(), encode);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::VisionPosition(const Matrix& x, int height, int width) {
  const auto w = Weight("text_encoder.model.visual.pos_embed.weight");
  if (x.cols != 1152 || x.rows != height * width || w.rows != 2304 ||
      w.cols != 1152)
    throw std::logic_error("Qwen-Image vision position shape mismatch");
  auto out = New(x.rows, x.cols);
  Position<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(w), Ptr(out),
                                                    height, width);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UploadPixels(std::span<const std::uint8_t> rgba) {
  auto out = New(static_cast<int>(rgba.size() / 4), 4);
  auto bytes = Raw(rgba.size());
  CopyToDevice(bytes.data, rgba.data(), rgba.size());
  PixelsFromBytes<<<Blocks(rgba.size()), 256, 0, stream_>>>(
      reinterpret_cast<const std::uint8_t*>(bytes.data), Ptr(out), rgba.size());
  Synchronize();
  return out;
}

std::vector<std::uint8_t> Runtime::DownloadPixels(const Matrix& pixels) {
  // The count of nonfinite values precedes the pixels.
  auto bytes = Raw(pixels.size() + 4);
  auto* invalid = reinterpret_cast<unsigned*>(bytes.data);
  Check(hipMemsetAsync(invalid, 0, 4, stream_));
  PixelsToBytes<<<Blocks(pixels.size()), 256, 0, stream_>>>(
      Ptr(pixels), reinterpret_cast<std::uint8_t*>(invalid + 1), invalid,
      pixels.size());
  unsigned count = 0;
  std::vector<std::uint8_t> result(pixels.size());
  Check(hipMemcpyAsync(&count, invalid, 4, hipMemcpyDeviceToHost, stream_));
  Check(hipMemcpyAsync(result.data(), invalid + 1, result.size(),
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  if (count)
    throw std::runtime_error("nonfinite image output");
  return result;
}

std::vector<float> Runtime::Download(const Matrix& matrix) {
  auto tmp = Raw(matrix.size() * 4);
  Bf16ToFloat<<<Blocks(matrix.size()), 256, 0, stream_>>>(
      Ptr(matrix), reinterpret_cast<float*>(tmp.data), matrix.size());
  std::vector<float> result(matrix.size());
  Check(hipMemcpyAsync(result.data(), tmp.data, result.size() * 4,
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  return result;
}

void Runtime::Observe(const Observer& observer, std::string_view name,
                      const Matrix& matrix) {
  if (observer.Wants(name))
    observer.write(name, Download(matrix), matrix.rows, matrix.cols);
}

void Runtime::Synchronize() {
  // hipStreamSynchronize alone spins, holding a CPU core for whole denoising
  // steps. A lost GPU may never run the callback, but fails the call.
  using Signal = std::promise<void>;
  auto done = std::make_unique<Signal>();
  const auto finished = done->get_future();
  Check(hipLaunchHostFunc(
      stream_,
      [](void* data) {
        const std::unique_ptr<Signal> signal(static_cast<Signal*>(data));
        signal->set_value();
      },
      done.get()));
  (void)done.release();
  (void)finished.wait_for(std::chrono::seconds(10));
  Check(hipStreamSynchronize(stream_));
}

}  // namespace gufo::models::qwen_image_21::hip
