#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/platform/mapped_file.hpp"
#include "src/models/minimax_h3/corrector.hpp"

namespace gufo::minimax_h3 {
namespace {

using Fragment = __attribute__((ext_vector_type(16))) short;
using Accumulator = __attribute__((ext_vector_type(8))) float;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string HipError(std::string_view op, hipError_t status) {
  return std::string(op) + ": " + hipGetErrorString(status);
}

bool CheckLaunch(std::string_view op, std::string* error) {
  const hipError_t st = hipPeekAtLastError();
  if (st == hipSuccess) {
    return true;
  }
  SetError(error, HipError(op, st));
  return false;
}

__device__ __forceinline__ float CorrBf16ToFloat(std::uint16_t value) {
  return __uint_as_float(static_cast<std::uint32_t>(value) << 16U);
}

__device__ __forceinline__ std::uint16_t CorrFloatToBf16(float value) {
  const unsigned bits = __float_as_uint(value);
  const unsigned nan = 0U - unsigned((bits & 0x7fffffffU) > 0x7f800000U);
  const unsigned rounded = bits + 0x7fffU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(((rounded & ~nan) |
                                     ((bits | 0x00400000U) & nan)) >>
                                    16U);
}

__device__ Fragment CorrLoadFragment(const std::uint16_t* source) {
  union {
    Fragment fragment;
    uint4 words[2];
  } value;
  value.words[0] = *reinterpret_cast<const uint4*>(source);
  value.words[1] = *reinterpret_cast<const uint4*>(source + 8);
  return value.fragment;
}

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  void Reset() noexcept {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
      bytes_ = 0;
    }
  }

  bool Allocate(std::size_t bytes, std::string* error) {
    if (bytes == bytes_) {
      return true;
    }
    Reset();
    if (bytes == 0U) {
      return true;
    }
    const hipError_t st = hipMalloc(&data_, bytes);
    if (st != hipSuccess) {
      SetError(error, HipError("allocate H3 corrector device buffer", st));
      return false;
    }
    bytes_ = bytes;
    return true;
  }

  [[nodiscard]] void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  template<typename T>
  [[nodiscard]] T* As() const noexcept {
    return static_cast<T*>(data_);
  }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

class CorrectorGemm {
public:
  CorrectorGemm() {
    if (rocblas_create_handle(&handle_) == rocblas_status_success) {
      (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
    } else {
      handle_ = nullptr;
    }
  }
  ~CorrectorGemm() {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
      handle_ = nullptr;
    }
  }
  CorrectorGemm(const CorrectorGemm&) = delete;
  CorrectorGemm& operator=(const CorrectorGemm&) = delete;

  bool RunBf16(const std::uint16_t* weight, const std::uint16_t* input,
               std::uint16_t* output, std::size_t batch, std::size_t rows,
               std::size_t columns, hipStream_t stream, std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "invalid H3 corrector BF16 GEMM");
      return false;
    }
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    const rocblas_status st = rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), &beta,
        output, rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows), output,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows),
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) {
      SetError(error, "H3 corrector BF16 GEMM failed: " +
                          std::to_string(static_cast<int>(st)));
      return false;
    }
    return true;
  }

private:
  rocblas_handle handle_{nullptr};
};

__global__ void F32ToBf16Kernel(const float* src, std::uint16_t* dst,
                                std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    dst[i] = CorrFloatToBf16(src[i]);
  }
}

__global__ void ConcatPatchInBf16Kernel(const float* z_f32, const float* v_f32,
                                        std::uint16_t* dst_bf16,
                                        std::size_t rows) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = rows * 192U;
  if (idx >= total) {
    return;
  }
  const std::size_t r = idx / 192U;
  const std::size_t c = idx % 192U;
  const float val = c < 96U ? z_f32[r * 96U + c] : v_f32[r * 96U + (c - 96U)];
  dst_bf16[idx] = CorrFloatToBf16(val);
}

__global__ void AddBiasF32ToF32Kernel(const std::uint16_t* src_bf16,
                                      const float* bias_f32, float* dst_f32,
                                      std::size_t rows, std::size_t cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < rows * cols) {
    dst_f32[idx] = CorrBf16ToFloat(src_bf16[idx]) + bias_f32[idx % cols];
  }
}

template<typename InputT>
__global__ void LayerNormModulateBf16Kernel(
    const InputT* x, const float* weight, const float* bias,
    const float* scale_mod, const float* shift_mod, std::uint16_t* out_bf16,
    std::size_t rows, std::size_t cols, float eps) {
  __shared__ float shared[256];
  const std::size_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const InputT* row_in = x + row * cols;
  std::uint16_t* row_out = out_bf16 + row * cols;
  const std::size_t tid = threadIdx.x;

  float local_sum = 0.0F;
  for (std::size_t c = tid; c < cols; c += blockDim.x) {
    float v = 0.0F;
    if constexpr (sizeof(InputT) == 2U) {
      v = CorrBf16ToFloat(row_in[c]);
    } else {
      v = row_in[c];
    }
    local_sum += v;
  }
  shared[tid] = local_sum;
  __syncthreads();
  for (std::size_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) {
      shared[tid] += shared[tid + s];
    }
    __syncthreads();
  }
  const float mean = shared[0] / static_cast<float>(cols);
  __syncthreads();

  float local_var = 0.0F;
  for (std::size_t c = tid; c < cols; c += blockDim.x) {
    float v = 0.0F;
    if constexpr (sizeof(InputT) == 2U) {
      v = CorrBf16ToFloat(row_in[c]);
    } else {
      v = row_in[c];
    }
    const float d = v - mean;
    local_var += d * d;
  }
  shared[tid] = local_var;
  __syncthreads();
  for (std::size_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) {
      shared[tid] += shared[tid + s];
    }
    __syncthreads();
  }
  const float inv_std =
      rsqrtf(shared[0] / static_cast<float>(cols) + eps);

  for (std::size_t c = tid; c < cols; c += blockDim.x) {
    float v = 0.0F;
    if constexpr (sizeof(InputT) == 2U) {
      v = CorrBf16ToFloat(row_in[c]);
    } else {
      v = row_in[c];
    }
    float normed = (v - mean) * inv_std * weight[c] + bias[c];
    if (scale_mod != nullptr && shift_mod != nullptr) {
      normed = normed * (1.0F + scale_mod[c]) + shift_mod[c];
    }
    row_out[c] = CorrFloatToBf16(normed);
  }
}

__global__ void SplitSelfQkvBiasRopeKernel(
    const std::uint16_t* qkv, const float* bias, const std::uint16_t* rope_cos,
    const std::uint16_t* rope_sin, std::uint16_t* q_out, std::uint16_t* k_out,
    std::uint16_t* v_out, std::size_t rows) {
  const std::size_t pair_idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr std::size_t kHeads = kCorrectorHeads;
  constexpr std::size_t kHalfHead = kCorrectorHeadDim / 2U;  // 32
  const std::size_t total_pairs = rows * kHeads * kHalfHead;
  if (pair_idx >= total_pairs) {
    return;
  }
  const std::size_t d_pair = pair_idx % kHalfHead;
  const std::size_t row_head = pair_idx / kHalfHead;
  const std::size_t head = row_head % kHeads;
  const std::size_t row = row_head / kHeads;

  const std::size_t d0 = 2U * d_pair;
  const std::size_t qkv_stride = 3U * kCorrectorWidth;
  const std::size_t head_offset = head * kCorrectorHeadDim;
  const std::size_t dst_base =
      (head * rows + row) * kCorrectorHeadDim + d0;

  const float c = CorrBf16ToFloat(rope_cos[row * kHalfHead + d_pair]);
  const float s = CorrBf16ToFloat(rope_sin[row * kHalfHead + d_pair]);

  const std::size_t q_off = head_offset + d0;
  const float q0 = CorrBf16ToFloat(
      CorrFloatToBf16(CorrBf16ToFloat(qkv[row * qkv_stride + q_off]) +
                      bias[q_off]));
  const float q1 = CorrBf16ToFloat(
      CorrFloatToBf16(CorrBf16ToFloat(qkv[row * qkv_stride + q_off + 1U]) +
                      bias[q_off + 1U]));
  q_out[dst_base] = CorrFloatToBf16(q0 * c - q1 * s);
  q_out[dst_base + 1U] = CorrFloatToBf16(q0 * s + q1 * c);

  const std::size_t k_off = kCorrectorWidth + head_offset + d0;
  const float k0 = CorrBf16ToFloat(
      CorrFloatToBf16(CorrBf16ToFloat(qkv[row * qkv_stride + k_off]) +
                      bias[k_off]));
  const float k1 = CorrBf16ToFloat(
      CorrFloatToBf16(CorrBf16ToFloat(qkv[row * qkv_stride + k_off + 1U]) +
                      bias[k_off + 1U]));
  k_out[dst_base] = CorrFloatToBf16(k0 * c - k1 * s);
  k_out[dst_base + 1U] = CorrFloatToBf16(k0 * s + k1 * c);

  const std::size_t v_off = 2U * kCorrectorWidth + head_offset + d0;
  v_out[dst_base] =
      CorrFloatToBf16(CorrBf16ToFloat(qkv[row * qkv_stride + v_off]) +
                      bias[v_off]);
  v_out[dst_base + 1U] =
      CorrFloatToBf16(CorrBf16ToFloat(qkv[row * qkv_stride + v_off + 1U]) +
                      bias[v_off + 1U]);
}

__global__ void AddBiasToHeadMajorBf16Kernel(const std::uint16_t* src,
                                             const float* bias,
                                             std::uint16_t* dst,
                                             std::size_t rows) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = rows * kCorrectorWidth;
  if (idx >= total) {
    return;
  }
  const std::size_t row = idx / kCorrectorWidth;
  const std::size_t col = idx % kCorrectorWidth;
  const std::size_t head = col / kCorrectorHeadDim;
  const std::size_t d = col % kCorrectorHeadDim;
  dst[(head * rows + row) * kCorrectorHeadDim + d] =
      CorrFloatToBf16(CorrBf16ToFloat(src[idx]) + bias[col]);
}

// Head-dimension 64 WMMA BF16 attention for both self- and cross-attention.
// Query: [heads, q_rows, 64] BF16; Key/Value: [heads, kv_rows, 64] BF16;
// Output: [q_rows, heads * 64] BF16.
__global__ __launch_bounds__(256, 1) void CorrectorWmmaAttention(
    const std::uint16_t* query, const std::uint16_t* key,
    const std::uint16_t* value, std::uint16_t* output, std::uint32_t q_rows,
    std::uint32_t kv_rows, std::uint32_t heads) {
  struct Staging {
    std::uint16_t key[32][72];
    std::uint16_t value[64][40];
  };
  __shared__ Staging staging;
  auto& staged_key = staging.key;
  auto& staged_value = staging.value;

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int wave = tid / 32;
  const int first_query = blockIdx.x * 128 + wave * 16;

  query += std::size_t(blockIdx.y) * q_rows * 64;
  key += std::size_t(blockIdx.y) * kv_rows * 64;
  value += std::size_t(blockIdx.y) * kv_rows * 64;

  Fragment q[4];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    q[d] = {};
    if (static_cast<std::uint32_t>(first_query + lane % 16) < q_rows) {
      q[d] = CorrLoadFragment(
          query + std::size_t(first_query + lane % 16) * 64 + d * 16);
    }
  }
  Accumulator result[4]{};
  float maximum = -INFINITY;
  float sum = 0.0F;

  const std::uint32_t k_row = tid / 8;
  const std::uint32_t k_col = (tid % 8) * 8;

  for (std::uint32_t base = 0; base < kv_rows; base += 32) {
    uint4 k_vec{};
    uint4 v_vec{};
    if (base + k_row < kv_rows) {
      k_vec = *reinterpret_cast<const uint4*>(
          key + std::size_t(base + k_row) * 64 + k_col);
      v_vec = *reinterpret_cast<const uint4*>(
          value + std::size_t(base + k_row) * 64 + k_col);
    }
    *reinterpret_cast<uint4*>(staged_key[k_row] + k_col) = k_vec;
    union {
      uint4 packed;
      std::uint16_t half[8];
    } v_unpack;
    v_unpack.packed = v_vec;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      staged_value[k_col + i][k_row] = v_unpack.half[i];
    }
    __syncthreads();

    Accumulator scores[2]{};
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const Fragment k =
            CorrLoadFragment(staged_key[half * 16 + lane % 16] + d * 16);
        scores[half] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k, q[d], scores[half]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    if (base + 32 > kv_rows) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (base + half * 16 + 2 * i + lane / 16 >= kv_rows) {
            scores[half][i] = -INFINITY;
          }
        }
      }
    }
    float next = maximum;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // log2(e) / sqrt(64) = 1.4426950408889634 / 8
        scores[half][i] *= 0.18033688011112042F;
        next = fmaxf(next, scores[half][i]);
      }
    }
    next = fmaxf(next, __uint_as_float(__builtin_amdgcn_permlanex16(
                           __float_as_uint(next), __float_as_uint(next),
                           0x76543210U, 0xfedcba98U, false, false)));
    const float correction = __builtin_amdgcn_exp2f(maximum - next);
    float subtotal = 0.0F;
    Fragment probability_fragments[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float p = __builtin_amdgcn_exp2f(scores[half][i] - next);
        subtotal += p;
        const unsigned own = CorrFloatToBf16(p);
        const unsigned peer = __builtin_amdgcn_permlanex16(
            own, own, 0x76543210U, 0xfedcba98U, false, false);
        probability_fragments[half][2 * i] = lane < 16 ? own : peer;
        probability_fragments[half][2 * i + 1] = lane < 16 ? peer : own;
      }
    }
    subtotal += __uint_as_float(__builtin_amdgcn_permlanex16(
        __float_as_uint(subtotal), __float_as_uint(subtotal), 0x76543210U,
        0xfedcba98U, false, false));
    sum = sum * correction + subtotal;
    maximum = next;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      result[d] *= correction;
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const Fragment p = probability_fragments[half];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const Fragment v =
            CorrLoadFragment(staged_value[d * 16 + lane % 16] + half * 16);
        result[d] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v, p, result[d]);
      }
    }
    __syncthreads();
  }

  const std::uint32_t row = first_query + lane % 16;
  if (row < q_rows) {
    const float reciprocal = sum > 0.0F ? __builtin_amdgcn_rcpf(sum) : 0.0F;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        output[(std::size_t(row) * heads + blockIdx.y) * 64 + d * 16 +
               2 * i + lane / 16] =
            CorrFloatToBf16(result[d][i] * reciprocal);
      }
    }
  }
}

__global__ void AddBiasGatedResidualF32Kernel(float* hidden,
                                             const std::uint16_t* branch,
                                             const float* bias,
                                             const float* gate,
                                             std::size_t rows,
                                             std::size_t cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }
  const std::size_t col = idx % cols;
  const float val = CorrBf16ToFloat(branch[idx]) + bias[col];
  const float scale = gate != nullptr ? (1.0F + gate[col]) : 1.0F;
  hidden[idx] += scale * val;
}

__global__ void AddBiasGeluTanhBf16Kernel(std::uint16_t* data,
                                          const float* bias, std::size_t rows,
                                          std::size_t cols) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) {
    return;
  }
  const float x = CorrBf16ToFloat(data[idx]) + bias[idx % cols];
  const float inner =
      0.7978845608028654F * (x + 0.044715F * x * x * x);
  const float y = 0.5F * x * (1.0F + tanhf(inner));
  data[idx] = CorrFloatToBf16(y);
}

__global__ void SumSquaresKernel(const float* velocity, const float* raw,
                                 std::size_t n, float* partial_sums) {
  __shared__ float s_v[256];
  __shared__ float s_r[256];
  const std::size_t tid = threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  float lv = 0.0F;
  float lr = 0.0F;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;
       i < n; i += stride) {
    const float v = velocity[i];
    const float r = raw[i];
    lv += v * v;
    lr += r * r;
  }
  s_v[tid] = lv;
  s_r[tid] = lr;
  __syncthreads();
  for (std::size_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) {
      s_v[tid] += s_v[tid + s];
      s_r[tid] += s_r[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0U) {
    atomicAdd(&partial_sums[0], s_v[0]);
    atomicAdd(&partial_sums[1], s_r[0]);
  }
}

__global__ void ApplyBoundedResidualKernel(float* velocity, const float* raw,
                                           const float* sums, std::size_t n,
                                           float strength,
                                           float budget_fraction,
                                           float velocity_floor) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const float inv_n = 1.0F / static_cast<float>(n);
  const float mean_v2 = sums[0] * inv_n;
  const float mean_r2 = sums[1] * inv_n;
  const float base_rms = sqrtf(mean_v2);
  const float budget =
      budget_fraction * fmaxf(base_rms, velocity_floor);
  const float budget2 = fmaxf(budget * budget, 1.0e-12F);
  const float scale = rsqrtf(1.0F + mean_r2 / budget2);
  velocity[i] += strength * raw[i] * scale;
}

bool LoadExactTensor(const platform::PlatformFile& file,
                     const CorrectorSafetensorsInfo& info,
                     const std::string& name, std::span<const std::uint64_t> shape,
                     std::vector<float>* host_scratch, DeviceBuffer* dst,
                     bool convert_bf16, DeviceBuffer* f32_scratch,
                     hipStream_t stream, std::string* error) {
  const auto it = info.tensors.find(name);
  if (it == info.tensors.end()) {
    SetError(error, "H3 corrector missing required tensor: " + name);
    return false;
  }
  const CorrectorTensorEntry& entry = it->second;
  if (entry.dtype != DType::kFloat32 || entry.shape.size() != shape.size() ||
      !std::equal(shape.begin(), shape.end(), entry.shape.begin())) {
    SetError(error, "H3 corrector tensor contract mismatch: " + name);
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(entry.payload_bytes);
  const std::size_t count = bytes / sizeof(float);
  host_scratch->resize(count);
  std::size_t done = 0U;
  while (done < bytes) {
    const std::size_t n = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(host_scratch->data()) + done,
        bytes - done, entry.file_offset + done);
    if (n == 0U) {
      SetError(error, "short read loading H3 corrector tensor: " + name);
      return false;
    }
    done += n;
  }
  if (!convert_bf16) {
    if (!dst->Allocate(bytes, error)) {
      return false;
    }
    const hipError_t st = hipMemcpyAsync(
        dst->data(), host_scratch->data(), bytes, hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
      SetError(error, HipError("copy H3 corrector tensor", st));
      return false;
    }
    return hipStreamSynchronize(stream) == hipSuccess;
  }
  if (f32_scratch->bytes() < bytes && !f32_scratch->Allocate(bytes, error)) {
    return false;
  }
  if (!dst->Allocate(count * sizeof(std::uint16_t), error)) {
    return false;
  }
  const hipError_t st =
      hipMemcpyAsync(f32_scratch->data(), host_scratch->data(), bytes,
                     hipMemcpyHostToDevice, stream);
  if (st != hipSuccess) {
    SetError(error, HipError("upload H3 corrector weight", st));
    return false;
  }
  constexpr std::size_t kThreads = 256U;
  F32ToBf16Kernel<<<(count + kThreads - 1U) / kThreads, kThreads, 0, stream>>>(
      f32_scratch->As<float>(), dst->As<std::uint16_t>(), count);
  if (!CheckLaunch("convert H3 corrector weight to BF16", error)) {
    return false;
  }
  const hipError_t sync = hipStreamSynchronize(stream);
  if (sync != hipSuccess) {
    SetError(error, HipError("synchronize H3 corrector weight", sync));
    return false;
  }
  return true;
}

bool LoadHostVector(const platform::PlatformFile& file,
                    const CorrectorSafetensorsInfo& info,
                    const std::string& name, std::span<const std::uint64_t> shape,
                    std::vector<float>* out, std::string* error) {
  const auto it = info.tensors.find(name);
  if (it == info.tensors.end()) {
    SetError(error, "H3 corrector missing required tensor: " + name);
    return false;
  }
  const CorrectorTensorEntry& entry = it->second;
  if (entry.dtype != DType::kFloat32 || entry.shape.size() != shape.size() ||
      !std::equal(shape.begin(), shape.end(), entry.shape.begin())) {
    SetError(error, "H3 corrector host tensor contract mismatch: " + name);
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(entry.payload_bytes);
  out->resize(bytes / sizeof(float));
  std::size_t done = 0U;
  while (done < bytes) {
    const std::size_t n = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(out->data()) + done, bytes - done,
        entry.file_offset + done);
    if (n == 0U) {
      SetError(error, "short read loading H3 corrector tensor: " + name);
      return false;
    }
    done += n;
  }
  return true;
}

struct CorrectorBlockWeights {
  DeviceBuffer norm_self_w;
  DeviceBuffer norm_self_b;
  DeviceBuffer norm_cross_w;
  DeviceBuffer norm_cross_b;
  DeviceBuffer norm_mlp_w;
  DeviceBuffer norm_mlp_b;
  DeviceBuffer mod_w;
  DeviceBuffer mod_b;
  DeviceBuffer self_qkv_w;
  DeviceBuffer self_qkv_b;
  DeviceBuffer self_out_w;
  DeviceBuffer self_out_b;
  DeviceBuffer cross_q_w;
  DeviceBuffer cross_q_b;
  DeviceBuffer cross_k_precomputed;  // [heads, text_rows, head_dim] BF16
  DeviceBuffer cross_v_precomputed;  // [heads, text_rows, head_dim] BF16
  DeviceBuffer cross_out_w;
  DeviceBuffer cross_out_b;
  DeviceBuffer mlp_fc1_w;
  DeviceBuffer mlp_fc1_b;
  DeviceBuffer mlp_fc2_w;
  DeviceBuffer mlp_fc2_b;
};

}  // namespace

struct S3CorrectorSession::Impl {
  int device{0};
  hipStream_t stream{nullptr};
  bool owns_stream{false};
  CorrectorGemm gemm;

  std::size_t video_rows{0};
  std::size_t text_rows{0};
  int video_frames{0};
  int patch_h{0};
  int patch_w{0};
  float norm_eps{1e-5F};

  // Host weights for 1-row time_mlp (exact F32).
  std::vector<float> time_w0, time_b0, time_w2, time_b2;

  // Device weights.
  DeviceBuffer patch_in_w;
  DeviceBuffer patch_in_b;
  DeviceBuffer final_norm_w;
  DeviceBuffer final_norm_b;
  DeviceBuffer final_mod_w;
  DeviceBuffer final_mod_b;
  DeviceBuffer patch_out_w;
  DeviceBuffer patch_out_b;
  std::vector<CorrectorBlockWeights> blocks;

  // Precomputed 3D RoPE tables [video_rows, 32] BF16.
  DeviceBuffer rope_cos;
  DeviceBuffer rope_sin;

  // Reusable activation buffers.
  DeviceBuffer patch_in_bf16;
  DeviceBuffer hidden_f32;
  DeviceBuffer norm_bf16;
  DeviceBuffer qkv_bf16;
  DeviceBuffer q_bf16;
  DeviceBuffer k_bf16;
  DeviceBuffer v_bf16;
  DeviceBuffer attn_out_bf16;
  DeviceBuffer proj_out_bf16;
  DeviceBuffer fc1_bf16;
  DeviceBuffer raw_f32;
  DeviceBuffer time_bf16;
  DeviceBuffer mod_bf16;
  DeviceBuffer mod_f32;
  DeviceBuffer sums_f32;

  ~Impl() {
    if (owns_stream && stream != nullptr) {
      (void)hipStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

S3CorrectorSession::S3CorrectorSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
S3CorrectorSession::~S3CorrectorSession() = default;
S3CorrectorSession::S3CorrectorSession(S3CorrectorSession&&) noexcept = default;
S3CorrectorSession& S3CorrectorSession::operator=(
    S3CorrectorSession&&) noexcept = default;

std::unique_ptr<S3CorrectorSession> S3CorrectorSession::Create(
    const std::filesystem::path& corrector_path,
    std::span<const std::uint16_t> text_layer50, std::size_t text_rows,
    const GenerationGeometry& geometry, const CancellationToken* cancellation,
    std::string* error) {
  if (text_rows == 0 ||
      text_layer50.size() != text_rows * kCorrectorTextDim ||
      geometry.temporal.video_latent_frames <= 0 ||
      geometry.latent_height < 2 || geometry.latent_width < 2 ||
      (geometry.latent_height % 2) != 0 || (geometry.latent_width % 2) != 0) {
    SetError(error, "invalid geometry or caption conditioning for H3 corrector");
    return nullptr;
  }
  CorrectorSafetensorsInfo info;
  if (!InspectCorrectorSafetensors(corrector_path, &info, error)) {
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  if (hipGetDevice(&impl->device) != hipSuccess ||
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking) !=
          hipSuccess) {
    SetError(error, "cannot initialize HIP stream for H3 corrector");
    return nullptr;
  }
  impl->owns_stream = true;
  impl->text_rows = text_rows;
  impl->video_frames = geometry.temporal.video_latent_frames;
  impl->patch_h = geometry.latent_height / 2;
  impl->patch_w = geometry.latent_width / 2;
  impl->video_rows = static_cast<std::size_t>(impl->video_frames) *
                     static_cast<std::size_t>(impl->patch_h) *
                     static_cast<std::size_t>(impl->patch_w);
  impl->norm_eps = info.config.norm_eps;

  std::string open_err;
  const platform::PlatformFile file =
      platform::OpenReadFile(corrector_path, &open_err);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open H3 corrector " + corrector_path.string() +
                        ": " + open_err);
    return nullptr;
  }

  std::vector<float> host_scratch;
  DeviceBuffer f32_scratch;
  bool ok = true;

  auto close_file = [&]() { platform::CloseFile(file); };

  ok = ok &&
       LoadHostVector(file, info, "time_mlp.0.weight",
                      std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                   3U * kCorrectorTimeEmbedDim},
                      &impl->time_w0, error) &&
       LoadHostVector(file, info, "time_mlp.0.bias",
                      std::array<std::uint64_t, 1>{kCorrectorWidth},
                      &impl->time_b0, error) &&
       LoadHostVector(file, info, "time_mlp.2.weight",
                      std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                   kCorrectorWidth},
                      &impl->time_w2, error) &&
       LoadHostVector(file, info, "time_mlp.2.bias",
                      std::array<std::uint64_t, 1>{kCorrectorWidth},
                      &impl->time_b2, error);

  ok = ok &&
       LoadExactTensor(file, info, "patch_in.weight",
                       std::array<std::uint64_t, 5>{
                           kCorrectorWidth, 2U * kCorrectorVideoChannels, 1U,
                           2U, 2U},
                       &host_scratch, &impl->patch_in_w, true, &f32_scratch,
                       impl->stream, error) &&
       LoadExactTensor(file, info, "patch_in.bias",
                       std::array<std::uint64_t, 1>{kCorrectorWidth},
                       &host_scratch, &impl->patch_in_b, false, &f32_scratch,
                       impl->stream, error) &&
       LoadExactTensor(file, info, "final_norm.weight",
                       std::array<std::uint64_t, 1>{kCorrectorWidth},
                       &host_scratch, &impl->final_norm_w, false, &f32_scratch,
                       impl->stream, error) &&
       LoadExactTensor(file, info, "final_norm.bias",
                       std::array<std::uint64_t, 1>{kCorrectorWidth},
                       &host_scratch, &impl->final_norm_b, false, &f32_scratch,
                       impl->stream, error) &&
       LoadExactTensor(file, info, "final_modulation.weight",
                       std::array<std::uint64_t, 2>{2U * kCorrectorWidth,
                                                    kCorrectorWidth},
                       &host_scratch, &impl->final_mod_w, true, &f32_scratch,
                       impl->stream, error) &&
       LoadExactTensor(file, info, "final_modulation.bias",
                       std::array<std::uint64_t, 1>{2U * kCorrectorWidth},
                       &host_scratch, &impl->final_mod_b, false, &f32_scratch,
                       impl->stream, error) &&
       LoadExactTensor(file, info, "patch_out.weight",
                       std::array<std::uint64_t, 2>{kCorrectorPatchWidth,
                                                    kCorrectorWidth},
                       &host_scratch, &impl->patch_out_w, true, &f32_scratch,
                       impl->stream, error) &&
       LoadExactTensor(file, info, "patch_out.bias",
                       std::array<std::uint64_t, 1>{kCorrectorPatchWidth},
                       &host_scratch, &impl->patch_out_b, false, &f32_scratch,
                       impl->stream, error);

  // Precompute normalized + projected text states [text_rows, 1280] BF16.
  DeviceBuffer text_proj_bf16;
  if (ok) {
    DeviceBuffer text_norm_w, text_norm_b, text_proj_w, text_proj_b;
    DeviceBuffer raw_text_bf16, norm_text_bf16;
    ok = LoadExactTensor(file, info, "text_norm.weight",
                         std::array<std::uint64_t, 1>{kCorrectorTextDim},
                         &host_scratch, &text_norm_w, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, "text_norm.bias",
                         std::array<std::uint64_t, 1>{kCorrectorTextDim},
                         &host_scratch, &text_norm_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, "text_projection.weight",
                         std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                      kCorrectorTextDim},
                         &host_scratch, &text_proj_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, "text_projection.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &text_proj_b, false, &f32_scratch,
                         impl->stream, error) &&
         raw_text_bf16.Allocate(text_layer50.size() * sizeof(std::uint16_t),
                                error) &&
         norm_text_bf16.Allocate(text_layer50.size() * sizeof(std::uint16_t),
                                 error) &&
         text_proj_bf16.Allocate(
             text_rows * kCorrectorWidth * sizeof(std::uint16_t), error);
    if (ok) {
      if (hipMemcpyAsync(raw_text_bf16.data(), text_layer50.data(),
                         raw_text_bf16.bytes(), hipMemcpyHostToDevice,
                         impl->stream) != hipSuccess) {
        SetError(error, "cannot copy raw caption states to H3 corrector");
        ok = false;
      }
    }
    if (ok) {
      LayerNormModulateBf16Kernel<std::uint16_t>
          <<<text_rows, 256, 0, impl->stream>>>(
              raw_text_bf16.As<std::uint16_t>(), text_norm_w.As<float>(),
              text_norm_b.As<float>(), nullptr, nullptr,
              norm_text_bf16.As<std::uint16_t>(), text_rows, kCorrectorTextDim,
              impl->norm_eps);
      ok = CheckLaunch("H3 corrector text_norm", error) &&
           impl->gemm.RunBf16(text_proj_w.As<std::uint16_t>(),
                              norm_text_bf16.As<std::uint16_t>(),
                              text_proj_bf16.As<std::uint16_t>(), text_rows,
                              kCorrectorWidth, kCorrectorTextDim, impl->stream,
                              error);
      if (ok) {
        // Add text_projection.bias in-place using LayerNorm or tiny kernel.
        // We can reuse raw_text_bf16 as F32 scratch or run a small F32/BF16 add.
        const std::size_t n = text_rows * kCorrectorWidth;
        if (f32_scratch.bytes() < n * sizeof(float)) {
          ok = f32_scratch.Allocate(n * sizeof(float), error);
        }
        if (ok) {
          AddBiasF32ToF32Kernel<<<(n + 255U) / 256U, 256, 0, impl->stream>>>(
              text_proj_bf16.As<std::uint16_t>(), text_proj_b.As<float>(),
              f32_scratch.As<float>(), text_rows, kCorrectorWidth);
          F32ToBf16Kernel<<<(n + 255U) / 256U, 256, 0, impl->stream>>>(
              f32_scratch.As<float>(), text_proj_bf16.As<std::uint16_t>(), n);
          ok = CheckLaunch("H3 corrector text_projection bias", error) &&
               hipStreamSynchronize(impl->stream) == hipSuccess;
        }
      }
    }
  }

  DeviceBuffer tmp_cross_kv_w, tmp_cross_kv_b, tmp_cross_kv_out;
  if (ok) {
    ok = tmp_cross_kv_out.Allocate(
        text_rows * kCorrectorWidth * sizeof(std::uint16_t), error);
  }

  impl->blocks.resize(kCorrectorDepth);
  for (std::size_t b = 0; ok && b < kCorrectorDepth; ++b) {
    if (cancellation != nullptr && cancellation->IsCancelled()) {
      SetError(error, "H3 corrector loading cancelled");
      ok = false;
      break;
    }
    CorrectorBlockWeights& blk = impl->blocks[b];
    const std::string p = "blocks." + std::to_string(b) + ".";
    ok = LoadExactTensor(file, info, p + "norm_self.weight",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.norm_self_w, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "norm_self.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.norm_self_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "norm_cross.weight",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.norm_cross_w, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "norm_cross.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.norm_cross_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "norm_mlp.weight",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.norm_mlp_w, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "norm_mlp.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.norm_mlp_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "modulation.weight",
                         std::array<std::uint64_t, 2>{6U * kCorrectorWidth,
                                                      kCorrectorWidth},
                         &host_scratch, &blk.mod_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "modulation.bias",
                         std::array<std::uint64_t, 1>{6U * kCorrectorWidth},
                         &host_scratch, &blk.mod_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "self_attention.qkv.weight",
                         std::array<std::uint64_t, 2>{3U * kCorrectorWidth,
                                                      kCorrectorWidth},
                         &host_scratch, &blk.self_qkv_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "self_attention.qkv.bias",
                         std::array<std::uint64_t, 1>{3U * kCorrectorWidth},
                         &host_scratch, &blk.self_qkv_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "self_attention.out.weight",
                         std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                      kCorrectorWidth},
                         &host_scratch, &blk.self_out_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "self_attention.out.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.self_out_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "cross_attention.q.weight",
                         std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                      kCorrectorWidth},
                         &host_scratch, &blk.cross_q_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "cross_attention.q.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.cross_q_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "cross_attention.out.weight",
                         std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                      kCorrectorWidth},
                         &host_scratch, &blk.cross_out_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "cross_attention.out.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.cross_out_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "mlp.fc1.weight",
                         std::array<std::uint64_t, 2>{kCorrectorMlpHidden,
                                                      kCorrectorWidth},
                         &host_scratch, &blk.mlp_fc1_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "mlp.fc1.bias",
                         std::array<std::uint64_t, 1>{kCorrectorMlpHidden},
                         &host_scratch, &blk.mlp_fc1_b, false, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "mlp.fc2.weight",
                         std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                      kCorrectorMlpHidden},
                         &host_scratch, &blk.mlp_fc2_w, true, &f32_scratch,
                         impl->stream, error) &&
         LoadExactTensor(file, info, p + "mlp.fc2.bias",
                         std::array<std::uint64_t, 1>{kCorrectorWidth},
                         &host_scratch, &blk.mlp_fc2_b, false, &f32_scratch,
                         impl->stream, error);

    if (!ok) {
      break;
    }

    auto precompute_kv = [&](const std::string& suffix,
                             DeviceBuffer* dst_hm) -> bool {
      if (!LoadExactTensor(file, info, p + suffix + ".weight",
                           std::array<std::uint64_t, 2>{kCorrectorWidth,
                                                        kCorrectorWidth},
                           &host_scratch, &tmp_cross_kv_w, true, &f32_scratch,
                           impl->stream, error) ||
          !LoadExactTensor(file, info, p + suffix + ".bias",
                           std::array<std::uint64_t, 1>{kCorrectorWidth},
                           &host_scratch, &tmp_cross_kv_b, false, &f32_scratch,
                           impl->stream, error) ||
          !dst_hm->Allocate(text_rows * kCorrectorWidth * sizeof(std::uint16_t),
                            error) ||
          !impl->gemm.RunBf16(tmp_cross_kv_w.As<std::uint16_t>(),
                              text_proj_bf16.As<std::uint16_t>(),
                              tmp_cross_kv_out.As<std::uint16_t>(), text_rows,
                              kCorrectorWidth, kCorrectorWidth, impl->stream,
                              error)) {
        return false;
      }
      const std::size_t n = text_rows * kCorrectorWidth;
      AddBiasToHeadMajorBf16Kernel<<<(n + 255U) / 256U, 256, 0, impl->stream>>>(
          tmp_cross_kv_out.As<std::uint16_t>(), tmp_cross_kv_b.As<float>(),
          dst_hm->As<std::uint16_t>(), text_rows);
      return CheckLaunch("H3 corrector precompute cross KV", error) &&
             hipStreamSynchronize(impl->stream) == hipSuccess;
    };

    ok = precompute_kv("cross_attention.k", &blk.cross_k_precomputed) &&
         precompute_kv("cross_attention.v", &blk.cross_v_precomputed);
  }
  close_file();
  if (!ok) {
    return nullptr;
  }

  // Build 3D RoPE cos/sin tables [video_rows, 32] BF16.
  constexpr std::size_t kHalfHead = kCorrectorHeadDim / 2U;  // 32
  constexpr std::size_t kTemporalPairs = kCorrectorHeadDim / 8U;  // 8
  constexpr std::size_t kHeightPairs = (kCorrectorHeadDim - 2U * kTemporalPairs) / 4U;  // 12
  constexpr std::size_t kWidthPairs = kHalfHead - kTemporalPairs - kHeightPairs;  // 12
  std::vector<float> rope_cos_host(impl->video_rows * kHalfHead);
  std::vector<float> rope_sin_host(impl->video_rows * kHalfHead);
  const float log_10k = std::log(10000.0F);
  std::array<float, kHalfHead> inv_freq{};
  for (std::size_t i = 0; i < kTemporalPairs; ++i) {
    inv_freq[i] = std::exp(-log_10k * static_cast<float>(i) /
                           static_cast<float>(kTemporalPairs));
  }
  for (std::size_t i = 0; i < kHeightPairs; ++i) {
    inv_freq[kTemporalPairs + i] = std::exp(
        -log_10k * static_cast<float>(i) / static_cast<float>(kHeightPairs));
  }
  for (std::size_t i = 0; i < kWidthPairs; ++i) {
    inv_freq[kTemporalPairs + kHeightPairs + i] = std::exp(
        -log_10k * static_cast<float>(i) / static_cast<float>(kWidthPairs));
  }
  std::size_t r = 0;
  for (int t = 0; t < impl->video_frames; ++t) {
    for (int y = 0; y < impl->patch_h; ++y) {
      for (int x = 0; x < impl->patch_w; ++x) {
        const std::size_t base = r * kHalfHead;
        for (std::size_t i = 0; i < kTemporalPairs; ++i) {
          const float a = static_cast<float>(t) * inv_freq[i];
          rope_cos_host[base + i] = std::cos(a);
          rope_sin_host[base + i] = std::sin(a);
        }
        for (std::size_t i = 0; i < kHeightPairs; ++i) {
          const float a = static_cast<float>(y) * inv_freq[kTemporalPairs + i];
          rope_cos_host[base + kTemporalPairs + i] = std::cos(a);
          rope_sin_host[base + kTemporalPairs + i] = std::sin(a);
        }
        for (std::size_t i = 0; i < kWidthPairs; ++i) {
          const float a =
              static_cast<float>(x) * inv_freq[kTemporalPairs + kHeightPairs + i];
          rope_cos_host[base + kTemporalPairs + kHeightPairs + i] = std::cos(a);
          rope_sin_host[base + kTemporalPairs + kHeightPairs + i] = std::sin(a);
        }
        ++r;
      }
    }
  }

  const std::size_t rope_elems = impl->video_rows * kHalfHead;
  if (f32_scratch.bytes() < rope_elems * sizeof(float) &&
      !f32_scratch.Allocate(rope_elems * sizeof(float), error)) {
    return nullptr;
  }
  if (!impl->rope_cos.Allocate(rope_elems * sizeof(std::uint16_t), error) ||
      !impl->rope_sin.Allocate(rope_elems * sizeof(std::uint16_t), error)) {
    return nullptr;
  }
  if (hipMemcpyAsync(f32_scratch.data(), rope_cos_host.data(),
                     rope_elems * sizeof(float), hipMemcpyHostToDevice,
                     impl->stream) != hipSuccess) {
    SetError(error, "cannot upload H3 corrector RoPE cos");
    return nullptr;
  }
  F32ToBf16Kernel<<<(rope_elems + 255U) / 256U, 256, 0, impl->stream>>>(
      f32_scratch.As<float>(), impl->rope_cos.As<std::uint16_t>(), rope_elems);
  if (hipMemcpyAsync(f32_scratch.data(), rope_sin_host.data(),
                     rope_elems * sizeof(float), hipMemcpyHostToDevice,
                     impl->stream) != hipSuccess) {
    SetError(error, "cannot upload H3 corrector RoPE sin");
    return nullptr;
  }
  F32ToBf16Kernel<<<(rope_elems + 255U) / 256U, 256, 0, impl->stream>>>(
      f32_scratch.As<float>(), impl->rope_sin.As<std::uint16_t>(), rope_elems);

  // Allocate reusable activation scratch.
  const std::size_t vr = impl->video_rows;
  if (!impl->patch_in_bf16.Allocate(vr * 192U * sizeof(std::uint16_t), error) ||
      !impl->hidden_f32.Allocate(vr * kCorrectorWidth * sizeof(float), error) ||
      !impl->norm_bf16.Allocate(vr * kCorrectorWidth * sizeof(std::uint16_t),
                                error) ||
      !impl->qkv_bf16.Allocate(vr * 3U * kCorrectorWidth * sizeof(std::uint16_t),
                               error) ||
      !impl->q_bf16.Allocate(vr * kCorrectorWidth * sizeof(std::uint16_t),
                             error) ||
      !impl->k_bf16.Allocate(vr * kCorrectorWidth * sizeof(std::uint16_t),
                             error) ||
      !impl->v_bf16.Allocate(vr * kCorrectorWidth * sizeof(std::uint16_t),
                             error) ||
      !impl->attn_out_bf16.Allocate(
          vr * kCorrectorWidth * sizeof(std::uint16_t), error) ||
      !impl->proj_out_bf16.Allocate(
          vr * kCorrectorWidth * sizeof(std::uint16_t), error) ||
      !impl->fc1_bf16.Allocate(vr * kCorrectorMlpHidden * sizeof(std::uint16_t),
                               error) ||
      !impl->raw_f32.Allocate(vr * kCorrectorPatchWidth * sizeof(float),
                              error) ||
      !impl->time_bf16.Allocate(kCorrectorWidth * sizeof(std::uint16_t),
                                error) ||
      !impl->mod_bf16.Allocate(6U * kCorrectorWidth * sizeof(std::uint16_t),
                               error) ||
      !impl->mod_f32.Allocate(6U * kCorrectorWidth * sizeof(float), error) ||
      !impl->sums_f32.Allocate(2U * sizeof(float), error)) {
    return nullptr;
  }
  if (hipStreamSynchronize(impl->stream) != hipSuccess) {
    SetError(error, "cannot synchronize H3 corrector initialization");
    return nullptr;
  }
  return std::unique_ptr<S3CorrectorSession>(
      new S3CorrectorSession(std::move(impl)));
}

bool S3CorrectorSession::ApplyStep(float* video_sample_f32,
                                   float* video_velocity_f32, float sigma,
                                   float sigma_next, float strength,
                                   float budget_fraction, float velocity_floor,
                                   void* stream_opaque, std::string* error) {
  if (impl_ == nullptr || video_sample_f32 == nullptr ||
      video_velocity_f32 == nullptr) {
    SetError(error, "invalid H3 corrector step input");
    return false;
  }
  if (strength == 0.0F) {
    return true;
  }
  hipStream_t stream =
      stream_opaque != nullptr ? static_cast<hipStream_t>(stream_opaque)
                               : impl_->stream;
  const std::size_t vr = impl_->video_rows;
  constexpr std::size_t kThreads = 256U;

  // 1. Time MLP on host (1x768 -> 1x1280 -> 1x1280, exact F32) -> BF16 on GPU.
  std::array<float, 3U * kCorrectorTimeEmbedDim> t_in{};
  ComputeCorrectorTimeEmbedding(sigma, sigma_next, t_in);
  std::array<float, kCorrectorWidth> t_hid{};
  for (std::size_t o = 0; o < kCorrectorWidth; ++o) {
    double acc = static_cast<double>(impl_->time_b0[o]);
    const float* w_row =
        impl_->time_w0.data() + o * (3U * kCorrectorTimeEmbedDim);
    for (std::size_t k = 0; k < 3U * kCorrectorTimeEmbedDim; ++k) {
      acc += static_cast<double>(w_row[k]) * static_cast<double>(t_in[k]);
    }
    const float x = static_cast<float>(acc);
    t_hid[o] = x / (1.0F + std::exp(-x));
  }
  std::array<std::uint16_t, kCorrectorWidth> t_out_bf16{};
  for (std::size_t o = 0; o < kCorrectorWidth; ++o) {
    double acc = static_cast<double>(impl_->time_b2[o]);
    const float* w_row = impl_->time_w2.data() + o * kCorrectorWidth;
    for (std::size_t k = 0; k < kCorrectorWidth; ++k) {
      acc += static_cast<double>(w_row[k]) * static_cast<double>(t_hid[k]);
    }
    const float f = static_cast<float>(acc);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    bits += 0x7FFFU + ((bits >> 16U) & 1U);
    t_out_bf16[o] = static_cast<std::uint16_t>(bits >> 16U);
  }
  if (hipMemcpyAsync(impl_->time_bf16.data(), t_out_bf16.data(),
                     t_out_bf16.size() * sizeof(std::uint16_t),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    SetError(error, "cannot upload H3 corrector step time embedding");
    return false;
  }

  // 2. Patch in: concat(z, v) -> [R, 192] BF16 -> [R, 1280] F32.
  const std::size_t patch_in_elems = vr * 192U;
  ConcatPatchInBf16Kernel<<<(patch_in_elems + kThreads - 1U) / kThreads,
                           kThreads, 0, stream>>>(
      video_sample_f32, video_velocity_f32,
      impl_->patch_in_bf16.As<std::uint16_t>(), vr);
  if (!CheckLaunch("H3 corrector concat patch_in", error) ||
      !impl_->gemm.RunBf16(impl_->patch_in_w.As<std::uint16_t>(),
                           impl_->patch_in_bf16.As<std::uint16_t>(),
                           impl_->norm_bf16.As<std::uint16_t>(), vr,
                           kCorrectorWidth, 192U, stream, error)) {
    return false;
  }
  const std::size_t hidden_elems = vr * kCorrectorWidth;
  AddBiasF32ToF32Kernel<<<(hidden_elems + kThreads - 1U) / kThreads, kThreads,
                          0, stream>>>(
      impl_->norm_bf16.As<std::uint16_t>(), impl_->patch_in_b.As<float>(),
      impl_->hidden_f32.As<float>(), vr, kCorrectorWidth);
  if (!CheckLaunch("H3 corrector patch_in bias", error)) {
    return false;
  }

  const dim3 attn_grid(static_cast<unsigned int>((vr + 127U) / 128U),
                       static_cast<unsigned int>(kCorrectorHeads));
  const std::size_t rope_pairs = vr * kCorrectorHeads * (kCorrectorHeadDim / 2U);
  const std::size_t mlp_elems = vr * kCorrectorMlpHidden;

  // 3. 55 Transformer blocks.
  for (std::size_t b = 0; b < kCorrectorDepth; ++b) {
    const CorrectorBlockWeights& blk = impl_->blocks[b];
    // Modulation [1, 1280] -> [1, 7680]
    if (!impl_->gemm.RunBf16(blk.mod_w.As<std::uint16_t>(),
                             impl_->time_bf16.As<std::uint16_t>(),
                             impl_->mod_bf16.As<std::uint16_t>(), 1U,
                             6U * kCorrectorWidth, kCorrectorWidth, stream,
                             error)) {
      return false;
    }
    AddBiasF32ToF32Kernel<<<(6U * kCorrectorWidth + kThreads - 1U) / kThreads,
                            kThreads, 0, stream>>>(
        impl_->mod_bf16.As<std::uint16_t>(), blk.mod_b.As<float>(),
        impl_->mod_f32.As<float>(), 1U, 6U * kCorrectorWidth);
    const float* shift_sa = impl_->mod_f32.As<float>();
    const float* scale_sa = shift_sa + kCorrectorWidth;
    const float* gate_sa = shift_sa + 2U * kCorrectorWidth;
    const float* shift_ff = shift_sa + 3U * kCorrectorWidth;
    const float* scale_ff = shift_sa + 4U * kCorrectorWidth;
    const float* gate_ff = shift_sa + 5U * kCorrectorWidth;

    // Self-attention
    LayerNormModulateBf16Kernel<float><<<vr, 256, 0, stream>>>(
        impl_->hidden_f32.As<float>(), blk.norm_self_w.As<float>(),
        blk.norm_self_b.As<float>(), scale_sa, shift_sa,
        impl_->norm_bf16.As<std::uint16_t>(), vr, kCorrectorWidth,
        impl_->norm_eps);
    if (!CheckLaunch("H3 corrector self norm", error) ||
        !impl_->gemm.RunBf16(blk.self_qkv_w.As<std::uint16_t>(),
                             impl_->norm_bf16.As<std::uint16_t>(),
                             impl_->qkv_bf16.As<std::uint16_t>(), vr,
                             3U * kCorrectorWidth, kCorrectorWidth, stream,
                             error)) {
      return false;
    }
    SplitSelfQkvBiasRopeKernel<<<(rope_pairs + kThreads - 1U) / kThreads,
                                 kThreads, 0, stream>>>(
        impl_->qkv_bf16.As<std::uint16_t>(), blk.self_qkv_b.As<float>(),
        impl_->rope_cos.As<std::uint16_t>(),
        impl_->rope_sin.As<std::uint16_t>(), impl_->q_bf16.As<std::uint16_t>(),
        impl_->k_bf16.As<std::uint16_t>(), impl_->v_bf16.As<std::uint16_t>(),
        vr);
    CorrectorWmmaAttention<<<attn_grid, 256, 0, stream>>>(
        impl_->q_bf16.As<std::uint16_t>(), impl_->k_bf16.As<std::uint16_t>(),
        impl_->v_bf16.As<std::uint16_t>(),
        impl_->attn_out_bf16.As<std::uint16_t>(),
        static_cast<std::uint32_t>(vr), static_cast<std::uint32_t>(vr),
        static_cast<std::uint32_t>(kCorrectorHeads));
    if (!CheckLaunch("H3 corrector self attention", error) ||
        !impl_->gemm.RunBf16(blk.self_out_w.As<std::uint16_t>(),
                             impl_->attn_out_bf16.As<std::uint16_t>(),
                             impl_->proj_out_bf16.As<std::uint16_t>(), vr,
                             kCorrectorWidth, kCorrectorWidth, stream, error)) {
      return false;
    }
    AddBiasGatedResidualF32Kernel<<<(hidden_elems + kThreads - 1U) / kThreads,
                                    kThreads, 0, stream>>>(
        impl_->hidden_f32.As<float>(), impl_->proj_out_bf16.As<std::uint16_t>(),
        blk.self_out_b.As<float>(), gate_sa, vr, kCorrectorWidth);

    // Cross-attention
    LayerNormModulateBf16Kernel<float><<<vr, 256, 0, stream>>>(
        impl_->hidden_f32.As<float>(), blk.norm_cross_w.As<float>(),
        blk.norm_cross_b.As<float>(), nullptr, nullptr,
        impl_->norm_bf16.As<std::uint16_t>(), vr, kCorrectorWidth,
        impl_->norm_eps);
    if (!CheckLaunch("H3 corrector cross norm", error) ||
        !impl_->gemm.RunBf16(blk.cross_q_w.As<std::uint16_t>(),
                             impl_->norm_bf16.As<std::uint16_t>(),
                             impl_->proj_out_bf16.As<std::uint16_t>(), vr,
                             kCorrectorWidth, kCorrectorWidth, stream, error)) {
      return false;
    }
    AddBiasToHeadMajorBf16Kernel<<<(hidden_elems + kThreads - 1U) / kThreads,
                                   kThreads, 0, stream>>>(
        impl_->proj_out_bf16.As<std::uint16_t>(), blk.cross_q_b.As<float>(),
        impl_->q_bf16.As<std::uint16_t>(), vr);
    CorrectorWmmaAttention<<<attn_grid, 256, 0, stream>>>(
        impl_->q_bf16.As<std::uint16_t>(),
        blk.cross_k_precomputed.As<std::uint16_t>(),
        blk.cross_v_precomputed.As<std::uint16_t>(),
        impl_->attn_out_bf16.As<std::uint16_t>(),
        static_cast<std::uint32_t>(vr),
        static_cast<std::uint32_t>(impl_->text_rows),
        static_cast<std::uint32_t>(kCorrectorHeads));
    if (!CheckLaunch("H3 corrector cross attention", error) ||
        !impl_->gemm.RunBf16(blk.cross_out_w.As<std::uint16_t>(),
                             impl_->attn_out_bf16.As<std::uint16_t>(),
                             impl_->proj_out_bf16.As<std::uint16_t>(), vr,
                             kCorrectorWidth, kCorrectorWidth, stream, error)) {
      return false;
    }
    AddBiasGatedResidualF32Kernel<<<(hidden_elems + kThreads - 1U) / kThreads,
                                    kThreads, 0, stream>>>(
        impl_->hidden_f32.As<float>(), impl_->proj_out_bf16.As<std::uint16_t>(),
        blk.cross_out_b.As<float>(), nullptr, vr, kCorrectorWidth);

    // MLP
    LayerNormModulateBf16Kernel<float><<<vr, 256, 0, stream>>>(
        impl_->hidden_f32.As<float>(), blk.norm_mlp_w.As<float>(),
        blk.norm_mlp_b.As<float>(), scale_ff, shift_ff,
        impl_->norm_bf16.As<std::uint16_t>(), vr, kCorrectorWidth,
        impl_->norm_eps);
    if (!CheckLaunch("H3 corrector MLP norm", error) ||
        !impl_->gemm.RunBf16(blk.mlp_fc1_w.As<std::uint16_t>(),
                             impl_->norm_bf16.As<std::uint16_t>(),
                             impl_->fc1_bf16.As<std::uint16_t>(), vr,
                             kCorrectorMlpHidden, kCorrectorWidth, stream,
                             error)) {
      return false;
    }
    AddBiasGeluTanhBf16Kernel<<<(mlp_elems + kThreads - 1U) / kThreads,
                                kThreads, 0, stream>>>(
        impl_->fc1_bf16.As<std::uint16_t>(), blk.mlp_fc1_b.As<float>(), vr,
        kCorrectorMlpHidden);
    if (!CheckLaunch("H3 corrector GELU", error) ||
        !impl_->gemm.RunBf16(blk.mlp_fc2_w.As<std::uint16_t>(),
                             impl_->fc1_bf16.As<std::uint16_t>(),
                             impl_->proj_out_bf16.As<std::uint16_t>(), vr,
                             kCorrectorWidth, kCorrectorMlpHidden, stream,
                             error)) {
      return false;
    }
    AddBiasGatedResidualF32Kernel<<<(hidden_elems + kThreads - 1U) / kThreads,
                                    kThreads, 0, stream>>>(
        impl_->hidden_f32.As<float>(), impl_->proj_out_bf16.As<std::uint16_t>(),
        blk.mlp_fc2_b.As<float>(), gate_ff, vr, kCorrectorWidth);
    if (!CheckLaunch("H3 corrector MLP residual", error)) {
      return false;
    }
  }

  // 4. Final modulation + final_norm + patch_out.
  if (!impl_->gemm.RunBf16(impl_->final_mod_w.As<std::uint16_t>(),
                           impl_->time_bf16.As<std::uint16_t>(),
                           impl_->mod_bf16.As<std::uint16_t>(), 1U,
                           2U * kCorrectorWidth, kCorrectorWidth, stream,
                           error)) {
    return false;
  }
  AddBiasF32ToF32Kernel<<<(2U * kCorrectorWidth + kThreads - 1U) / kThreads,
                          kThreads, 0, stream>>>(
      impl_->mod_bf16.As<std::uint16_t>(), impl_->final_mod_b.As<float>(),
      impl_->mod_f32.As<float>(), 1U, 2U * kCorrectorWidth);
  const float* final_shift = impl_->mod_f32.As<float>();
  const float* final_scale = final_shift + kCorrectorWidth;
  LayerNormModulateBf16Kernel<float><<<vr, 256, 0, stream>>>(
      impl_->hidden_f32.As<float>(), impl_->final_norm_w.As<float>(),
      impl_->final_norm_b.As<float>(), final_scale, final_shift,
      impl_->norm_bf16.As<std::uint16_t>(), vr, kCorrectorWidth,
      impl_->norm_eps);
  if (!CheckLaunch("H3 corrector final norm", error) ||
      !impl_->gemm.RunBf16(impl_->patch_out_w.As<std::uint16_t>(),
                           impl_->norm_bf16.As<std::uint16_t>(),
                           impl_->proj_out_bf16.As<std::uint16_t>(), vr,
                           kCorrectorPatchWidth, kCorrectorWidth, stream,
                           error)) {
    return false;
  }
  const std::size_t out_elems = vr * kCorrectorPatchWidth;
  AddBiasF32ToF32Kernel<<<(out_elems + kThreads - 1U) / kThreads, kThreads, 0,
                          stream>>>(
      impl_->proj_out_bf16.As<std::uint16_t>(), impl_->patch_out_b.As<float>(),
      impl_->raw_f32.As<float>(), vr, kCorrectorPatchWidth);

  // 5. Bound residual and apply to video_velocity_f32.
  if (hipMemsetAsync(impl_->sums_f32.data(), 0, 2U * sizeof(float), stream) !=
      hipSuccess) {
    SetError(error, "cannot reset H3 corrector residual sums");
    return false;
  }
  const unsigned int red_blocks = static_cast<unsigned int>(
      std::min<std::size_t>(256U, (out_elems + kThreads - 1U) / kThreads));
  SumSquaresKernel<<<red_blocks, kThreads, 0, stream>>>(
      video_velocity_f32, impl_->raw_f32.As<float>(), out_elems,
      impl_->sums_f32.As<float>());
  ApplyBoundedResidualKernel<<<(out_elems + kThreads - 1U) / kThreads, kThreads,
                               0, stream>>>(
      video_velocity_f32, impl_->raw_f32.As<float>(),
      impl_->sums_f32.As<float>(), out_elems, strength, budget_fraction,
      velocity_floor);
  if (!CheckLaunch("H3 corrector bound_residual", error)) {
    return false;
  }
  return true;
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
