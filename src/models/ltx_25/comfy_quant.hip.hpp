#ifndef GUFO_MODELS_LTX_25_COMFY_QUANT_HIP_HPP_
#define GUFO_MODELS_LTX_25_COMFY_QUANT_HIP_HPP_

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/models/ltx_25/runtime.hpp"

namespace gufo::ltx_25 {

__device__ __forceinline__ std::uint16_t FloatToBf16(float x) {
  std::uint32_t bits = __float_as_uint(x);
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  bits += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(bits >> 16U);
}

__device__ __forceinline__ float Bf16ToFloat(std::uint16_t x) {
  return __uint_as_float(static_cast<std::uint32_t>(x) << 16U);
}

/// Reads ComfyUI `.comfy_quant` JSON metadata for an INT8 weight and returns
/// its ConvRot group size (0 if ConvRot is absent/disabled).
[[nodiscard]] inline std::optional<std::uint32_t> ReadComfyConvrotGroupSize(
    const ModelInventory& inventory, const TensorDescriptor& descriptor,
    std::uint64_t logical_cols, std::string* error) {
  if (descriptor.dtype != DType::kInt8 ||
      !descriptor.name.ends_with(".weight")) {
    return 0U;
  }
  const std::string base =
      descriptor.name.substr(0, descriptor.name.size() - 7U);
  const TensorDescriptor* cq = inventory.FindTensor(base + ".comfy_quant");
  if (cq == nullptr) {
    return 0U;
  }
  if (cq->dtype != DType::kUint8 || cq->payload_bytes == 0U ||
      cq->payload_bytes > 4096U) {
    if (error != nullptr) {
      *error = "invalid LTX-2.5 comfy_quant metadata tensor: " + cq->name;
    }
    return std::nullopt;
  }
  const auto path = inventory.model_root() / cq->shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    if (error != nullptr) {
      *error = "cannot open LTX-2.5 shard for comfy_quant " + path.string() +
               ": " + open_error;
    }
    return std::nullopt;
  }
  std::string raw(static_cast<std::size_t>(cq->payload_bytes), '\0');
  std::size_t read_bytes = 0;
  while (read_bytes < raw.size()) {
    const std::size_t r = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(raw.data()) + read_bytes,
        raw.size() - read_bytes, cq->file_offset + read_bytes);
    if (r == 0) break;
    read_bytes += r;
  }
  platform::CloseFile(file);
  if (read_bytes != raw.size()) {
    if (error != nullptr) {
      *error = "short read loading LTX-2.5 comfy_quant: " + cq->name;
    }
    return std::nullopt;
  }
  try {
    const json::Value meta = json::parse(raw);
    const json::Value* convrot = meta.find("convrot");
    if (convrot == nullptr || !convrot->is_bool() || !convrot->as_bool()) {
      return 0U;
    }
    std::uint64_t gs = 256U;
    if (const json::Value* gs_val = meta.find("convrot_groupsize")) {
      gs = gs_val->as_size(256U);
    }
    const bool valid_power_of_4 =
        gs == 4U || gs == 16U || gs == 64U || gs == 256U || gs == 1024U;
    if (!valid_power_of_4 || logical_cols == 0U || (logical_cols % gs) != 0U) {
      if (error != nullptr) {
        *error = "unsupported LTX-2.5 convrot_groupsize " +
                 std::to_string(gs) + " for " + descriptor.name;
      }
      return std::nullopt;
    }
    return static_cast<std::uint32_t>(gs);
  } catch (const std::exception& exc) {
    if (error != nullptr) {
      *error = "failed parsing LTX-2.5 comfy_quant " + cq->name + ": " +
               exc.what();
    }
    return std::nullopt;
  }
}

static __global__ void TransposeInt8Kernel(const std::int8_t* src,
                                           std::int8_t* dst,
                                           std::size_t src_rows,
                                           std::size_t src_cols) {
  const std::size_t c =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r =
      static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (r < src_rows && c < src_cols) {
    dst[c * src_rows + r] = src[r * src_cols + c];
  }
}

static __global__ void DequantInt8PlainToBf16Kernel(
    const std::int8_t* source, const float* scale, std::uint16_t* destination,
    std::size_t rows, std::size_t columns, std::size_t scale_count) {
  const std::size_t col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (row >= rows || col >= columns) return;
  float s = 1.0F;
  if (scale != nullptr && scale_count != 0U) {
    s = scale_count == 1U ? scale[0] : scale[row];
  }
  const std::size_t idx = row * columns + col;
  destination[idx] = FloatToBf16(static_cast<float>(source[idx]) * s);
}

static __global__ void DequantInt8ConvrotToBf16Kernel(
    const std::int8_t* source, const float* scale, std::uint16_t* destination,
    std::size_t rows, std::size_t columns, std::size_t scale_count,
    std::uint32_t groupsize) {
  const std::size_t group = static_cast<std::size_t>(blockIdx.x);
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  const std::uint32_t tid = threadIdx.x;
  if (row >= rows || (group + 1U) * groupsize > columns) return;
  const std::size_t src_offset = row * columns + group * groupsize;
  extern __shared__ float buf[];
  float s = 1.0F;
  if (scale != nullptr && scale_count != 0U) {
    s = scale_count == 1U ? scale[0] : scale[row];
  }
  for (std::uint32_t i = tid; i < groupsize; i += blockDim.x) {
    buf[i] = static_cast<float>(source[src_offset + i]) * s;
  }
  __syncthreads();
  for (std::uint32_t stride = 1U; stride < groupsize; stride *= 4U) {
    const std::uint32_t block_idx = tid / stride;
    const std::uint32_t offset = tid % stride;
    const std::uint32_t i0 = block_idx * (4U * stride) + offset;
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
    destination[src_offset + i] = FloatToBf16(buf[i]);
  }
}

inline void LaunchDequantInt8ToBf16(const std::int8_t* src, const float* scale,
                                    std::uint16_t* dst, std::size_t rows,
                                    std::size_t columns,
                                    std::size_t scale_count,
                                    std::uint32_t groupsize,
                                    hipStream_t stream) {
  if (groupsize == 0U) {
    const dim3 block(32, 8);
    const dim3 grid(static_cast<std::uint32_t>((columns + 31U) / 32U),
                    static_cast<std::uint32_t>((rows + 7U) / 8U));
    hipLaunchKernelGGL(DequantInt8PlainToBf16Kernel, grid, block, 0, stream,
                       src, scale, dst, rows, columns, scale_count);
    return;
  }
  const dim3 grid(static_cast<std::uint32_t>(columns / groupsize),
                  static_cast<std::uint32_t>(rows));
  const dim3 block(groupsize / 4U);
  const std::size_t shared_bytes =
      static_cast<std::size_t>(groupsize) * sizeof(float);
  hipLaunchKernelGGL(DequantInt8ConvrotToBf16Kernel, grid, block, shared_bytes,
                     stream, src, scale, dst, rows, columns, scale_count,
                     groupsize);
}

static __global__ void AddScaledFloatToBf16Kernel(std::uint16_t* dst,
                                                  const float* delta,
                                                  std::size_t count,
                                                  float scale) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float updated = Bf16ToFloat(dst[idx]) + delta[idx] * scale;
  dst[idx] = FloatToBf16(updated);
}

__device__ __forceinline__ float RocmFpxUe4m3ToFloat(std::uint8_t e) {
  if (e > 0x7EU) return 0.0F;
  const int exp = e >> 3U;
  const int mant = e & 7U;
  if (exp == 0) {
    return ldexpf(static_cast<float>(mant), -10);
  }
  return ldexpf(static_cast<float>(8 + mant), exp - 11);
}

static __global__ void DequantRocmFp4ToBf16Kernel(const std::uint8_t* src,
                                                   std::uint16_t* dst,
                                                   std::size_t n_blocks) {
  static constexpr std::int8_t kRocmFp4Values[16] = {
      0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10,
  };
  const std::size_t ib =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ib >= n_blocks) return;
  const std::uint8_t* blk = src + ib * 18U;
  const float d0 = RocmFpxUe4m3ToFloat(blk[16]);
  const float d1 = RocmFpxUe4m3ToFloat(blk[17]);
  std::uint16_t* out = dst + ib * 32U;
  for (int j = 0; j < 16; ++j) {
    const std::uint8_t q = blk[j];
    out[j] = FloatToBf16(static_cast<float>(kRocmFp4Values[q & 0x0FU]) * d0);
    out[j + 16] =
        FloatToBf16(static_cast<float>(kRocmFp4Values[q >> 4U]) * d1);
  }
}

static __global__ void DequantRocmFp8ToBf16Kernel(const std::uint8_t* src,
                                                   std::uint16_t* dst,
                                                   std::size_t n_blocks) {
  const std::size_t ib =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ib >= n_blocks) return;
  const std::uint8_t* blk = src + ib * 33U;
  const float scale = RocmFpxUe4m3ToFloat(blk[32]);
  std::uint16_t* out = dst + ib * 32U;
  for (int i = 0; i < 32; ++i) {
    const std::int8_t q = static_cast<std::int8_t>(blk[i]);
    out[i] = FloatToBf16(static_cast<float>(q) * scale);
  }
}

inline void LaunchDequantRocmFp4ToBf16(const std::uint8_t* src,
                                       std::uint16_t* dst, std::size_t n_elems,
                                       hipStream_t stream) {
  const std::size_t n_blocks = n_elems / 32U;
  hipLaunchKernelGGL(
      DequantRocmFp4ToBf16Kernel,
      dim3(static_cast<std::uint32_t>((n_blocks + 255U) / 256U)), dim3(256),
      0, stream, src, dst, n_blocks);
}

inline void LaunchDequantRocmFp8ToBf16(const std::uint8_t* src,
                                       std::uint16_t* dst, std::size_t n_elems,
                                       hipStream_t stream) {
  const std::size_t n_blocks = n_elems / 32U;
  hipLaunchKernelGGL(
      DequantRocmFp8ToBf16Kernel,
      dim3(static_cast<std::uint32_t>((n_blocks + 255U) / 256U)), dim3(256),
      0, stream, src, dst, n_blocks);
}

}  // namespace gufo::ltx_25

#endif  // GUFO_MODELS_LTX_25_COMFY_QUANT_HIP_HPP_
