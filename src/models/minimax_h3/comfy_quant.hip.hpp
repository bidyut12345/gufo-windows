#ifndef GUFO_MODELS_MINIMAX_H3_COMFY_QUANT_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_COMFY_QUANT_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include <gufo/ext/platform/mapped_file.hpp>
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::minimax_h3 {

/// Reads ComfyUI `.comfy_quant` JSON metadata for an INT8 weight and returns
/// its ConvRot group size (0 if ConvRot is absent/disabled).
[[nodiscard]] inline std::optional<std::uint32_t> ReadComfyConvrotGroupSize(
    const ModelInventory& inventory, const TensorDescriptor& descriptor,
    std::string* error) {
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
      *error = "invalid H3 comfy_quant metadata tensor: " + cq->name;
    }
    return std::nullopt;
  }
  const auto path = inventory.model_root() / cq->shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    if (error != nullptr) {
      *error = "cannot open H3 shard for comfy_quant " + path.string() + ": " +
               open_error;
    }
    return std::nullopt;
  }
  std::string raw(static_cast<std::size_t>(cq->payload_bytes), '\0');
  std::size_t read_bytes = 0;
  while (read_bytes < raw.size()) {
    const std::size_t r = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(raw.data()) + read_bytes,
        raw.size() - read_bytes, cq->file_offset + read_bytes);
    if (r == 0) {
      break;
    }
    read_bytes += r;
  }
  platform::CloseFile(file);
  if (read_bytes != raw.size()) {
    if (error != nullptr) {
      *error = "short read loading H3 comfy_quant: " + cq->name;
    }
    return std::nullopt;
  }
  try {
    const json::Value meta = json::Parse(raw);
    const json::Value* convrot = meta.Find("convrot");
    if (convrot == nullptr || !convrot->IsBool() || !convrot->AsBool()) {
      return 0U;
    }
    std::uint64_t gs = 256U;
    if (const json::Value* gs_val = meta.Find("convrot_groupsize")) {
      gs = gs_val->AsUint64();
    }
    const bool valid_power_of_4 =
        gs == 4U || gs == 16U || gs == 64U || gs == 256U || gs == 1024U;
    const std::uint64_t cols =
        descriptor.shape.size() == 2U ? descriptor.shape[1] : 0U;
    if (!valid_power_of_4 || cols == 0U || (cols % gs) != 0U) {
      if (error != nullptr) {
        *error = "unsupported H3 convrot_groupsize " + std::to_string(gs) +
                 " for " + descriptor.name;
      }
      return std::nullopt;
    }
    return static_cast<std::uint32_t>(gs);
  } catch (const std::exception& exc) {
    if (error != nullptr) {
      *error = "failed parsing H3 comfy_quant " + cq->name + ": " + exc.what();
    }
    return std::nullopt;
  }
}

// Fused INT8 dequantize + inverse Regular Hadamard Transform (ComfyUI convrot)
// with optional planar [Q, K, V] -> head-interleaved QKV row repacking.
static __global__ void DequantInt8ConvrotToBf16QkvKernel(
    const std::int8_t* source, const float* scale, std::uint16_t* destination,
    std::size_t rows, std::size_t columns, std::size_t scale_count,
    std::uint32_t groupsize, bool repack_qkv) {
  const std::size_t group = static_cast<std::size_t>(blockIdx.x);
  const std::size_t row = static_cast<std::size_t>(blockIdx.y);
  const std::uint32_t tid = threadIdx.x;
  if (row >= rows || (group + 1U) * groupsize > columns) {
    return;
  }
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
  std::size_t dst_row = row;
  if (repack_qkv && rows == 21504U) {
    const std::size_t qkv = row / 7168U;
    const std::size_t rem = row % 7168U;
    const std::size_t head = rem / 128U;
    const std::size_t d = rem % 128U;
    dst_row = (head * 3U + qkv) * 128U + d;
  }
  const std::size_t dst_offset = dst_row * columns + group * groupsize;
  for (std::uint32_t i = tid; i < groupsize; i += blockDim.x) {
    destination[dst_offset + i] = dit_ops::FloatToBf16(buf[i]);
  }
}

inline void LaunchDequantInt8ConvrotToBf16(
    const std::int8_t* src, const float* scale, std::uint16_t* dst,
    std::size_t rows, std::size_t columns, std::size_t scale_count,
    std::uint32_t groupsize, bool repack_qkv, hipStream_t stream) {
  const dim3 grid(static_cast<std::uint32_t>(columns / groupsize),
                  static_cast<std::uint32_t>(rows));
  const dim3 block(groupsize / 4U);
  const std::size_t shared_bytes =
      static_cast<std::size_t>(groupsize) * sizeof(float);
  hipLaunchKernelGGL(DequantInt8ConvrotToBf16QkvKernel, grid, block,
                     shared_bytes, stream, src, scale, dst, rows, columns,
                     scale_count, groupsize, repack_qkv);
}

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_COMFY_QUANT_HIP_HPP_
