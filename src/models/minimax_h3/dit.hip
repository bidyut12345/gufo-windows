#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <gufo/ext/platform/mapped_file.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/comfy_quant.hip.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kWeightStagingBytes = 16ULL << 20U;
constexpr std::size_t kMaximumAttentionRows = 262'144;
constexpr std::size_t kMaximumScalarAttentionRows = 16'384;
constexpr std::size_t kShortAttentionRows = 4'096;
// Pinned by byte-repeat validation on gfx1151 with ROCm 7.2.3. If a newer
// rocBLAS database removes an index, validate its default before using it.
constexpr rocblas_int kGfx1151RocblasBf16Solution = -1162085109;

rocblas_int PinnedBf16Solution(std::size_t batch, std::size_t rows,
                               std::size_t columns) {
  if (batch == 1872) {
    if (rows == 21504 && columns == 5376) {
      return -1162085131;
    }
    if (rows == 5376 && columns == 7168) {
      return -1162085139;
    }
    if (rows == 28672 && columns == 5376) {
      return -1162085137;
    }
    if (rows == 5376 && columns == 14336) {
      return -1162085127;
    }
  }
  return kGfx1151RocblasBf16Solution;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

bool ValidateTarget(int* device, std::string* error) {
  hipError_t status = hipGetDevice(device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDevice", status));
    return false;
  }
  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, *device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDeviceProperties", status));
    return false;
  }
  if (!std::string_view(properties.gcnArchName).starts_with("gfx1151") ||
      properties.integrated == 0) {
    SetError(error,
             "MiniMax H3 DiT supports only integrated gfx1151 Strix Halo; "
             "detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  if (properties.sharedMemPerBlock <
      kMaximumScalarAttentionRows * sizeof(float)) {
    SetError(error, "gfx1151 reports insufficient shared memory for H3 SDPA");
    return false;
  }
  return true;
}

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)),
        owned_(std::exchange(other.owned_, false)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
      owned_ = std::exchange(other.owned_, false);
    }
    return *this;
  }

  bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      SetError(error, HipError("hipMalloc", status));
      return false;
    }
    bytes_ = bytes;
    owned_ = true;
    return true;
  }

  void Alias(void* data, std::size_t bytes) noexcept {
    Reset();
    data_ = data;
    bytes_ = bytes;
    owned_ = false;
  }

  void Reset() noexcept {
    if (data_ != nullptr && owned_) {
      (void)hipFree(data_);
    }
    data_ = nullptr;
    bytes_ = 0;
    owned_ = false;
  }

  template<typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template<typename T>
  [[nodiscard]] const T* As() const noexcept {
    return static_cast<const T*>(data_);
  }
  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
  bool owned_{false};
};

struct WorkspaceRegion {
  std::size_t offset{0};
  std::size_t bytes{0};
};

struct SharedWorkspaceLayout {
  WorkspaceRegion row_map;
  WorkspaceRegion qkv_fc1;
  WorkspaceRegion activated;
  WorkspaceRegion query_modulation_mlp;
  WorkspaceRegion key_modulation_attention;
  WorkspaceRegion normalization;
  std::size_t bytes{0};
};

SharedWorkspaceLayout MakeSharedWorkspaceLayout(std::size_t rows,
                                                bool native_projections,
                                                std::string* error) {
  constexpr unsigned __int128 kAlignment = 256;
  unsigned __int128 total = 0;
  bool overflow = false;
  const auto add = [&](unsigned __int128 bytes) {
    total = (total + kAlignment - 1U) & ~(kAlignment - 1U);
    const unsigned __int128 offset = total;
    total += bytes;
    if (offset > std::numeric_limits<std::size_t>::max() ||
        bytes > std::numeric_limits<std::size_t>::max() ||
        total > std::numeric_limits<std::size_t>::max()) {
      overflow = true;
      return WorkspaceRegion{};
    }
    return WorkspaceRegion{.offset = static_cast<std::size_t>(offset),
                           .bytes = static_cast<std::size_t>(bytes)};
  };
  const unsigned __int128 row_count = rows;
  const unsigned __int128 padded_rows =
      native_projections ? dit_ops::PaddedRows(rows) : rows;
  const unsigned __int128 bf16 = sizeof(std::uint16_t);
  const unsigned __int128 f32 = sizeof(float);
  const unsigned __int128 attention = padded_rows * kDitAttentionWidth;
  const unsigned __int128 activated = padded_rows * kDitFeedForwardSize;

  SharedWorkspaceLayout layout;
  layout.row_map = add(row_count * sizeof(std::uint32_t));
  layout.qkv_fc1 =
      add((native_projections ? attention
                              : std::max(attention * 3U, activated * 2U)) *
          bf16);
  layout.activated = add(activated * bf16);
  layout.query_modulation_mlp = add(attention * bf16);
  layout.key_modulation_attention = add(attention * bf16);
  layout.normalization = add(row_count * f32);
  if (overflow) {
    SetError(error, "MiniMax H3 shared DiT workspace size overflows");
    return {};
  }
  layout.bytes = static_cast<std::size_t>(total);
  return layout;
}

bool HasShape(const TensorDescriptor& descriptor,
              std::initializer_list<std::uint64_t> shape) {
  return (descriptor.dtype == DType::kBFloat16 ||
          descriptor.dtype == DType::kInt8 ||
          descriptor.dtype == DType::kFloat8E4M3) &&
         descriptor.shape ==
             std::vector<std::uint64_t>(shape.begin(), shape.end());
}

const TensorDescriptor* RequireTensor(
    const ModelInventory& inventory, std::string_view name,
    std::initializer_list<std::uint64_t> shape, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error, "MiniMax H3 DiT tensor is missing: " + std::string(name));
    return nullptr;
  }
  if (descriptor->phase != Phase::kDitCore || !HasShape(*descriptor, shape)) {
    SetError(error,
             "MiniMax H3 DiT tensor contract differs: " + std::string(name));
    return nullptr;
  }
  return descriptor;
}

struct LoadedWeight {
  const TensorDescriptor* descriptor{nullptr};
  DeviceBuffer storage;
};

__device__ __forceinline__ std::uint16_t DitFloatToBf16(float value) {
  const std::uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    return static_cast<std::uint16_t>((bits | 0x0040U) >> 16U);
  }
  const std::uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

__device__ __forceinline__ float DitDecodeFp8E4M3(std::uint8_t bits) {
  const std::uint32_t sign = (bits >> 7U) & 1U;
  const std::uint32_t exp = (bits >> 3U) & 0xFU;
  const std::uint32_t mant = bits & 0x7U;
  if (exp == 15U && mant == 7U) {
    return 0.0F;
  }
  const float mag = exp == 0U ? ldexpf(static_cast<float>(mant), -9)
                              : ldexpf(static_cast<float>(8U + mant),
                                       static_cast<int>(exp) - 10);
  return sign != 0U ? -mag : mag;
}

__global__ void DitDequantInt8ToBf16Kernel(
    const std::int8_t* src, const float* scale, std::uint16_t* dst,
    std::size_t n, std::size_t cols, std::size_t scale_count, bool repack_qkv) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float s = 1.0F;
    if (scale != nullptr && scale_count != 0U) {
      s = scale_count == 1U ? scale[0] : scale[i / cols];
    }
    std::size_t dst_i = i;
    if (repack_qkv) {
      const std::size_t row = i / cols;
      const std::size_t col = i % cols;
      const std::size_t qkv = row / 7168U;
      const std::size_t rem = row % 7168U;
      const std::size_t head = rem / 128U;
      const std::size_t d = rem % 128U;
      dst_i = ((head * 3U + qkv) * 128U + d) * cols + col;
    }
    dst[dst_i] = DitFloatToBf16(static_cast<float>(src[i]) * s);
  }
}

__global__ void DitDequantFp8ToBf16Kernel(
    const std::uint8_t* src, const float* scale, std::uint16_t* dst,
    std::size_t n, std::size_t cols, std::size_t scale_count, bool repack_qkv) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    float s = 1.0F;
    if (scale != nullptr && scale_count != 0U) {
      s = scale_count == 1U ? scale[0] : scale[i / cols];
    }
    std::size_t dst_i = i;
    if (repack_qkv) {
      const std::size_t row = i / cols;
      const std::size_t col = i % cols;
      const std::size_t qkv = row / 7168U;
      const std::size_t rem = row % 7168U;
      const std::size_t head = rem / 128U;
      const std::size_t d = rem % 128U;
      dst_i = ((head * 3U + qkv) * 128U + d) * cols + col;
    }
    dst[dst_i] = DitFloatToBf16(DitDecodeFp8E4M3(src[i]) * s);
  }
}

bool LoadWeight(const ModelInventory& inventory,
                const TensorDescriptor& descriptor, int device,
                hipStream_t stream, void* staging, std::size_t staging_bytes,
                const CancellationToken* cancellation, LoadedWeight* output,
                std::string* error) {
  if (descriptor.payload_bytes > std::numeric_limits<std::size_t>::max()) {
    SetError(error, "MiniMax H3 DiT weight exceeds addressable memory");
    return false;
  }
  const bool quantized = descriptor.dtype == DType::kInt8 ||
                         descriptor.dtype == DType::kFloat8E4M3;
  const auto bytes = static_cast<std::size_t>(descriptor.payload_bytes);
  DeviceBuffer raw_buffer;
  if (quantized) {
    if (!raw_buffer.Allocate(bytes, error) ||
        !output->storage.Allocate(bytes * 2U, error)) {
      return false;
    }
  } else if (!output->storage.Allocate(bytes, error)) {
    return false;
  }
  void* upload_dst = quantized ? raw_buffer.data() : output->storage.data();
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 DiT shard " + path.string() + ": " +
                        open_error);
    return false;
  }
  std::size_t copied = 0;
  bool success = true;
  while (copied < bytes) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 DiT weight load cancelled");
      success = false;
      break;
    }
    const std::size_t chunk = std::min(staging_bytes, bytes - copied);
    std::size_t read_bytes = 0;
    while (read_bytes < chunk) {
      const std::size_t result = platform::ReadFileAt(
          file, static_cast<std::byte*>(staging) + read_bytes,
          chunk - read_bytes, descriptor.file_offset + copied + read_bytes);
      if (result == 0) {
        SetError(error,
                 "short read loading MiniMax H3 DiT tensor " + descriptor.name);
        success = false;
        break;
      }
      read_bytes += result;
    }
    if (!success) {
      break;
    }
    hipError_t status = hipSetDevice(device);
    if (status == hipSuccess) {
      status = hipMemcpyAsync(static_cast<std::byte*>(upload_dst) + copied,
                              staging, chunk, hipMemcpyHostToDevice, stream);
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("copy MiniMax H3 DiT weight", status));
      success = false;
      break;
    }
    copied += chunk;
  }
  platform::CloseFile(file);
  if (!success) {
    output->storage.Reset();
    return false;
  }
  if (quantized) {
    DeviceBuffer scale_dev;
    std::size_t scale_count = 0;
    const std::size_t cols = descriptor.shape.size() == 2
                                 ? static_cast<std::size_t>(descriptor.shape[1])
                                 : bytes;
    const std::size_t rows = descriptor.shape.size() == 2
                                 ? static_cast<std::size_t>(descriptor.shape[0])
                                 : 1U;
    if (descriptor.name.ends_with(".weight")) {
      const std::string base =
          descriptor.name.substr(0, descriptor.name.size() - 7U);
      const TensorDescriptor* scale_desc =
          inventory.FindTensor(base + "._weight_scale");
      if (scale_desc == nullptr) {
        scale_desc = inventory.FindTensor(base + ".weight_scale");
      }
      if (scale_desc != nullptr && scale_desc->dtype == DType::kFloat32 &&
          scale_desc->payload_bytes >= 4U) {
        const std::size_t sc =
            static_cast<std::size_t>(scale_desc->payload_bytes / 4U);
        if (sc == 1U || sc == rows) {
          std::vector<float> host_scale(sc);
          const std::filesystem::path spath =
              inventory.model_root() / scale_desc->shard;
          const platform::PlatformFile sfile =
              platform::OpenReadFile(spath, nullptr);
          if (platform::FileValid(sfile)) {
            std::size_t sread = 0;
            while (sread < scale_desc->payload_bytes) {
              const std::size_t r = platform::ReadFileAt(
                  sfile,
                  reinterpret_cast<std::byte*>(host_scale.data()) + sread,
                  scale_desc->payload_bytes - sread,
                  scale_desc->file_offset + sread);
              if (r == 0) {
                break;
              }
              sread += r;
            }
            platform::CloseFile(sfile);
            if (sread == scale_desc->payload_bytes &&
                scale_dev.Allocate(scale_desc->payload_bytes, error) &&
                hipMemcpyAsync(scale_dev.data(), host_scale.data(),
                               scale_desc->payload_bytes, hipMemcpyHostToDevice,
                               stream) == hipSuccess) {
              scale_count = sc;
            }
          }
        }
      }
    }
    const unsigned threads = 256U;
    const unsigned blocks =
        static_cast<unsigned>((bytes + threads - 1U) / threads);
    const float* scale_ptr =
        scale_count != 0U ? scale_dev.As<float>() : nullptr;
    const bool repack_qkv = inventory.has_planar_qkv() &&
                            descriptor.name.ends_with("attn.qkv_proj.weight") &&
                            rows == 21504U && cols != 0U;
    if (descriptor.dtype == DType::kInt8) {
      const auto convrot_gs =
          ReadComfyConvrotGroupSize(inventory, descriptor, error);
      if (!convrot_gs.has_value()) {
        output->storage.Reset();
        return false;
      }
      if (*convrot_gs > 0U) {
        LaunchDequantInt8ConvrotToBf16(raw_buffer.As<std::int8_t>(), scale_ptr,
                                       output->storage.As<std::uint16_t>(),
                                       rows, cols, scale_count, *convrot_gs,
                                       repack_qkv, stream);
      } else {
        DitDequantInt8ToBf16Kernel<<<blocks, threads, 0, stream>>>(
            raw_buffer.As<std::int8_t>(), scale_ptr,
            output->storage.As<std::uint16_t>(), bytes, cols, scale_count,
            repack_qkv);
      }
    } else {
      DitDequantFp8ToBf16Kernel<<<blocks, threads, 0, stream>>>(
          raw_buffer.As<std::uint8_t>(), scale_ptr,
          output->storage.As<std::uint16_t>(), bytes, cols, scale_count,
          repack_qkv);
    }
    const hipError_t launch_status = hipGetLastError();
    if (launch_status != hipSuccess) {
      SetError(error, HipError("launch dequantize MiniMax H3 DiT weight",
                               launch_status));
      output->storage.Reset();
      return false;
    }
    const hipError_t sync_status = hipStreamSynchronize(stream);
    if (sync_status != hipSuccess) {
      SetError(error,
               HipError("dequantize MiniMax H3 DiT weight", sync_status));
      output->storage.Reset();
      return false;
    }
  } else if (descriptor.dtype == DType::kBFloat16 &&
             inventory.has_planar_qkv() &&
             descriptor.name.ends_with("attn.qkv_proj.weight") &&
             descriptor.shape.size() == 2U && descriptor.shape[0] == 21504U &&
             descriptor.shape[1] != 0U) {
    DeviceBuffer repacked;
    if (!repacked.Allocate(bytes, error)) {
      output->storage.Reset();
      return false;
    }
    dit_ops::LaunchRepackPlanarQkvBf16(
        output->storage.As<std::uint16_t>(), repacked.As<std::uint16_t>(),
        static_cast<std::size_t>(descriptor.shape[0]),
        static_cast<std::size_t>(descriptor.shape[1]), stream);
    const hipError_t launch_status = hipGetLastError();
    if (launch_status != hipSuccess) {
      SetError(error, HipError("launch repack MiniMax H3 DiT QKV weight",
                               launch_status));
      output->storage.Reset();
      return false;
    }
    const hipError_t sync_status = hipStreamSynchronize(stream);
    if (sync_status != hipSuccess) {
      SetError(error,
               HipError("repack MiniMax H3 DiT QKV weight", sync_status));
      output->storage.Reset();
      return false;
    }
    output->storage = std::move(repacked);
  }
  output->descriptor = &descriptor;
  return true;
}

__device__ __forceinline__ float DitBf16ToFloat(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16U);
}

__device__ __forceinline__ std::size_t DitLoraDstIndex(std::size_t row,
                                                       std::size_t col,
                                                       std::size_t cols,
                                                       bool repack_qkv) {
  if (!repack_qkv) {
    return row * cols + col;
  }
  const std::size_t qkv = row / 7168U;
  const std::size_t rem = row % 7168U;
  const std::size_t head = rem / 128U;
  const std::size_t d = rem % 128U;
  return ((head * 3U + qkv) * 128U + d) * cols + col;
}

__global__ void DitAddLoraDeltaBf16Kernel(std::uint16_t* weight,
                                          const float* delta, std::size_t n,
                                          std::size_t cols, bool repack_qkv) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const std::size_t row = i / cols;
  const std::size_t col = i % cols;
  const std::size_t dst_i = DitLoraDstIndex(row, col, cols, repack_qkv);
  weight[dst_i] = DitFloatToBf16(DitBf16ToFloat(weight[dst_i]) + delta[i]);
}

__global__ void DitApplyDoraBf16Kernel(std::uint16_t* weight,
                                       const float* delta,
                                       const float* magnitude,
                                       std::size_t base_row, std::size_t rows,
                                       std::size_t cols, float strength,
                                       bool repack_qkv) {
  __shared__ float scratch[256];
  const std::size_t local_row = blockIdx.x;
  if (local_row >= rows) {
    return;
  }
  const std::size_t row = base_row + local_row;
  float square = 0.0F;
  for (std::size_t col = threadIdx.x; col < cols; col += blockDim.x) {
    const std::size_t dst_i = DitLoraDstIndex(row, col, cols, repack_qkv);
    const float w = DitBf16ToFloat(weight[dst_i]);
    square += w * w;
  }
  scratch[threadIdx.x] = square;
  __syncthreads();
  for (std::uint32_t s = blockDim.x / 2U; s > 0U; s >>= 1U) {
    if (threadIdx.x < s) {
      scratch[threadIdx.x] += scratch[threadIdx.x + s];
    }
    __syncthreads();
  }
  const float scale =
      magnitude[local_row] / (sqrtf(scratch[0]) + 1.19209290e-7F);
  const std::size_t delta_base = local_row * cols;
  for (std::size_t col = threadIdx.x; col < cols; col += blockDim.x) {
    const std::size_t dst_i = DitLoraDstIndex(row, col, cols, repack_qkv);
    const float w = DitBf16ToFloat(weight[dst_i]);
    const float calc = (w + delta[delta_base + col]) * scale;
    const float merged = strength == 1.0F ? calc : w + strength * (calc - w);
    weight[dst_i] = DitFloatToBf16(merged);
  }
}

__global__ void DitAddLokrDeltaBf16Kernel(std::uint16_t* weight,
                                          const float* w1, const float* w2,
                                          int w1_cols, int w2_rows, int w2_cols,
                                          std::size_t n, std::size_t cols,
                                          float scale, bool repack_qkv) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const int row = static_cast<int>(i / cols);
  const int col = static_cast<int>(i % cols);
  const int r1 = row / w2_rows;
  const int r2 = row % w2_rows;
  const int c1 = col / w2_cols;
  const int c2 = col % w2_cols;
  const float delta = scale * w1[r1 * w1_cols + c1] * w2[r2 * w2_cols + c2];
  const std::size_t dst_i =
      DitLoraDstIndex(static_cast<std::size_t>(row),
                      static_cast<std::size_t>(col), cols, repack_qkv);
  weight[dst_i] = DitFloatToBf16(DitBf16ToFloat(weight[dst_i]) + delta);
}

bool ApplyLokrTerms(const TensorDescriptor& desc, std::uint16_t* weight_storage,
                    std::span<const LokrTerm> terms, hipStream_t stream,
                    std::string* error, bool planar_qkv) {
  if (terms.empty() || weight_storage == nullptr || desc.shape.size() != 2U) {
    return true;
  }
  const std::size_t rows = static_cast<std::size_t>(desc.shape[0]);
  const std::size_t cols = static_cast<std::size_t>(desc.shape[1]);
  const std::size_t count = rows * cols;
  if (count == 0U) {
    return true;
  }
  const bool repack_qkv = planar_qkv &&
                          desc.name.ends_with("attn.qkv_proj.weight") &&
                          rows == 21504U && cols != 0U;
  const unsigned threads = 256U;
  const unsigned blocks =
      static_cast<unsigned>((count + threads - 1U) / threads);
  for (const auto& term : terms) {
    const auto& p = *term.patch;
    DeviceBuffer w1_dev;
    DeviceBuffer w2_dev;
    if (!w1_dev.Allocate(p.w1.size() * sizeof(float), error) ||
        !w2_dev.Allocate(p.w2.size() * sizeof(float), error)) {
      return false;
    }
    if (hipMemcpyAsync(w1_dev.data(), p.w1.data(), p.w1.size() * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(w2_dev.data(), p.w2.data(), p.w2.size() * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
      SetError(error, "failed to upload MiniMax H3 LoKr factors");
      return false;
    }
    DitAddLokrDeltaBf16Kernel<<<blocks, threads, 0, stream>>>(
        weight_storage, w1_dev.As<float>(), w2_dev.As<float>(), p.w1_cols,
        p.w2_rows, p.w2_cols, count, cols, p.scale * term.strength, repack_qkv);
    hipError_t status = hipGetLastError();
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("apply MiniMax H3 LoKr delta", status));
      return false;
    }
  }
  return true;
}

bool AccumulateLoraTermDelta(const TensorDescriptor& /*desc*/,
                             const LoraTerm& term, std::size_t cols,
                             float alpha_scale, float beta, float* delta_dst,
                             hipStream_t stream, rocblas_handle blas,
                             std::string* error) {
  const auto& patch = *term.patch;
  const std::size_t patch_rows = static_cast<std::size_t>(patch.rows);
  const std::size_t first_row = static_cast<std::size_t>(patch.first_row);
  const std::size_t slice_count = patch_rows * cols;
  if (patch.diff.data) {
    const auto diff_host =
        LoraFloats(patch.diff, first_row * cols, slice_count);
    DeviceBuffer diff_dev;
    if (!diff_dev.Allocate(slice_count * sizeof(float), error)) {
      return false;
    }
    hipError_t status =
        hipMemcpyAsync(diff_dev.data(), diff_host.data(),
                       slice_count * sizeof(float), hipMemcpyHostToDevice,
                       stream);
    if (status != hipSuccess) {
      SetError(error, HipError("upload MiniMax H3 LoRA diff", status));
      return false;
    }
    const float diff_alpha = alpha_scale;
    const rocblas_status bstat =
        rocblas_saxpy(blas, static_cast<rocblas_int>(slice_count), &diff_alpha,
                      diff_dev.As<float>(), 1, delta_dst, 1);
    if (bstat != rocblas_status_success) {
      SetError(error, "rocBLAS MiniMax H3 LoRA diff failed: " +
                          std::to_string(static_cast<int>(bstat)));
      return false;
    }
    status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize MiniMax H3 LoRA diff", status));
      return false;
    }
    return true;
  }
  const std::size_t rank = static_cast<std::size_t>(patch.rank);
  const std::size_t up_count = patch_rows * rank;
  const std::size_t down_count = rank * cols;
  const auto up_host = LoraFloats(patch.up, first_row * rank, up_count);
  const auto down_host = LoraFloats(patch.down, 0, down_count);
  DeviceBuffer up_dev;
  DeviceBuffer down_dev;
  if (!up_dev.Allocate(up_count * sizeof(float), error) ||
      !down_dev.Allocate(down_count * sizeof(float), error)) {
    return false;
  }
  if (hipMemcpyAsync(up_dev.data(), up_host.data(), up_count * sizeof(float),
                     hipMemcpyHostToDevice, stream) != hipSuccess ||
      hipMemcpyAsync(down_dev.data(), down_host.data(),
                     down_count * sizeof(float), hipMemcpyHostToDevice,
                     stream) != hipSuccess) {
    SetError(error, "failed to upload MiniMax H3 LoRA factors");
    return false;
  }
  const float alpha = patch.scale * alpha_scale;
  const rocblas_status bstat = rocblas_sgemm(
      blas, rocblas_operation_none, rocblas_operation_none,
      static_cast<rocblas_int>(cols), static_cast<rocblas_int>(patch_rows),
      static_cast<rocblas_int>(patch.rank), &alpha, down_dev.As<float>(),
      static_cast<rocblas_int>(cols), up_dev.As<float>(),
      static_cast<rocblas_int>(patch.rank), &beta, delta_dst,
      static_cast<rocblas_int>(cols));
  if (bstat != rocblas_status_success) {
    SetError(error, "rocBLAS MiniMax H3 LoRA SGEMM failed: " +
                        std::to_string(static_cast<int>(bstat)));
    return false;
  }
  hipError_t status = hipStreamSynchronize(stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize MiniMax H3 LoRA factors", status));
    return false;
  }
  return true;
}

bool ApplyLoraTerms(const TensorDescriptor& desc, std::uint16_t* weight_storage,
                    std::span<const LoraTerm> terms, hipStream_t stream,
                    rocblas_handle blas, std::string* error, bool planar_qkv) {
  if (terms.empty() || weight_storage == nullptr || desc.shape.size() != 2U) {
    return true;
  }
  const std::size_t rows = static_cast<std::size_t>(desc.shape[0]);
  const std::size_t cols = static_cast<std::size_t>(desc.shape[1]);
  const std::size_t count = rows * cols;
  if (count == 0U) {
    return true;
  }
  const bool is_qkv_weight =
      desc.name.ends_with("attn.qkv_proj.weight") && rows == 21504U &&
      cols != 0U;
  DeviceBuffer delta_dev;
  if (!delta_dev.Allocate(count * sizeof(float), error)) {
    return false;
  }
  hipError_t status =
      hipMemsetAsync(delta_dev.data(), 0, count * sizeof(float), stream);
  if (status != hipSuccess) {
    SetError(error, HipError("zero MiniMax H3 LoRA delta", status));
    return false;
  }
  const auto flush_additive = [&](bool flush_repack_qkv) -> bool {
    const unsigned threads = 256U;
    const unsigned blocks =
        static_cast<unsigned>((count + threads - 1U) / threads);
    DitAddLoraDeltaBf16Kernel<<<blocks, threads, 0, stream>>>(
        weight_storage, delta_dev.As<float>(), count, cols, flush_repack_qkv);
    hipError_t fstat = hipGetLastError();
    if (fstat == hipSuccess) {
      fstat = hipStreamSynchronize(stream);
    }
    if (fstat != hipSuccess) {
      SetError(error, HipError("apply MiniMax H3 LoRA delta", fstat));
      return false;
    }
    return true;
  };
  bool has_additive_delta = false;
  bool additive_repack_qkv = false;
  for (const auto& term : terms) {
    const auto& patch = *term.patch;
    if (patch.base_row < 0 || patch.rows <= 0 ||
        patch.base_row + patch.rows > static_cast<int>(rows) ||
        patch.cols != static_cast<int>(cols)) {
      SetError(error,
               "unsupported MiniMax H3 LoRA patch layout for " + desc.name);
      return false;
    }
    // Diffusers to_q / to_k / to_v patches target planar 7168-row slices of
    // attn.qkv_proj.weight, whereas the on-device weight is always
    // head-interleaved. Full 21504-row native qkv_proj patches follow the
    // base checkpoint's own planar_qkv convention.
    const bool is_planar_qkv_slice =
        is_qkv_weight && patch.rows == 7168 &&
        (patch.base_row == 0 || patch.base_row == 7168 ||
         patch.base_row == 14336);
    const bool term_repack_qkv =
        is_planar_qkv_slice ? true : (planar_qkv && is_qkv_weight);
    if (patch.magnitude.data != nullptr) {
      const std::size_t patch_rows = static_cast<std::size_t>(patch.rows);
      const std::size_t slice_count = patch_rows * cols;
      DeviceBuffer dora_delta;
      DeviceBuffer mag_dev;
      if (!dora_delta.Allocate(slice_count * sizeof(float), error) ||
          !mag_dev.Allocate(patch_rows * sizeof(float), error)) {
        return false;
      }
      status = hipMemsetAsync(dora_delta.data(), 0,
                              slice_count * sizeof(float), stream);
      if (status != hipSuccess) {
        SetError(error, HipError("zero MiniMax H3 DoRA delta", status));
        return false;
      }
      if (!AccumulateLoraTermDelta(desc, term, cols, 1.0F, 0.0F,
                                   dora_delta.As<float>(), stream, blas,
                                   error)) {
        return false;
      }
      const auto mag_host = LoraFloats(
          patch.magnitude, static_cast<std::size_t>(patch.first_row),
          patch_rows);
      if (hipMemcpyAsync(mag_dev.data(), mag_host.data(),
                         patch_rows * sizeof(float), hipMemcpyHostToDevice,
                         stream) != hipSuccess) {
        SetError(error, "failed to upload MiniMax H3 DoRA magnitude");
        return false;
      }
      DitApplyDoraBf16Kernel<<<static_cast<unsigned>(patch_rows), 256U, 0,
                               stream>>>(
          weight_storage, dora_delta.As<float>(), mag_dev.As<float>(),
          static_cast<std::size_t>(patch.base_row), patch_rows, cols,
          term.strength, term_repack_qkv);
      status = hipGetLastError();
      if (status == hipSuccess) {
        status = hipStreamSynchronize(stream);
      }
      if (status != hipSuccess) {
        SetError(error, HipError("apply MiniMax H3 DoRA delta", status));
        return false;
      }
      continue;
    }
    if (has_additive_delta && additive_repack_qkv != term_repack_qkv) {
      if (!flush_additive(additive_repack_qkv)) {
        return false;
      }
      status =
          hipMemsetAsync(delta_dev.data(), 0, count * sizeof(float), stream);
      if (status != hipSuccess) {
        SetError(error, HipError("zero MiniMax H3 LoRA delta", status));
        return false;
      }
      has_additive_delta = false;
    }
    float* dst_ptr =
        delta_dev.As<float>() + static_cast<std::size_t>(patch.base_row) * cols;
    if (!AccumulateLoraTermDelta(desc, term, cols, term.strength, 1.0F, dst_ptr,
                                 stream, blas, error)) {
      return false;
    }
    additive_repack_qkv = term_repack_qkv;
    has_additive_delta = true;
  }
  if (!has_additive_delta) {
    return true;
  }
  return flush_additive(additive_repack_qkv);
}

bool ApplyBf16WeightLorasWithHandle(const TensorDescriptor& desc,
                                    std::uint16_t* weight_storage,
                                    const DitLoras* loras, hipStream_t stream,
                                    rocblas_handle* shared_blas,
                                    std::string* error,
                                    bool planar_qkv = false) {
  if (loras == nullptr || weight_storage == nullptr ||
      desc.shape.size() != 2U ||
      (loras->terms.empty() && loras->lokr_terms.empty())) {
    return true;
  }
  const auto it = loras->terms.find(desc.name);
  if (it != loras->terms.end() && !it->second.empty()) {
    if (*shared_blas == nullptr) {
      if (rocblas_create_handle(shared_blas) != rocblas_status_success ||
          rocblas_set_atomics_mode(*shared_blas, rocblas_atomics_not_allowed) !=
              rocblas_status_success ||
          rocblas_set_stream(*shared_blas, stream) != rocblas_status_success) {
        if (*shared_blas != nullptr) {
          (void)rocblas_destroy_handle(*shared_blas);
          *shared_blas = nullptr;
        }
        SetError(error, "failed to create rocBLAS handle for MiniMax H3 LoRA");
        return false;
      }
    }
    if (!ApplyLoraTerms(desc, weight_storage, it->second, stream, *shared_blas,
                        error, planar_qkv)) {
      return false;
    }
  }
  const auto lit = loras->lokr_terms.find(desc.name);
  if (lit != loras->lokr_terms.end() && !lit->second.empty()) {
    if (!ApplyLokrTerms(desc, weight_storage, lit->second, stream, error,
                        planar_qkv)) {
      return false;
    }
  }
  return true;
}

class Bf16Gemm {
private:
  struct Plan {
    std::size_t batch;
    std::size_t rows;
    std::size_t columns;
    rocblas_int solution_index;
    bool selected;
  };

public:
  Bf16Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
    plans_.reserve(4);
  }
  ~Bf16Gemm() {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
    }
  }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    std::size_t bytes = 0;
    if (handle_ != nullptr)
      (void)rocblas_get_device_memory_size(handle_, &bytes);
    return bytes;
  }

  bool Prepare(std::size_t batch, std::size_t rows, std::size_t columns,
               std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max())) {
      SetError(error, "invalid rocBLAS BF16 DiT matmul dimensions");
      return false;
    }
    if (FindPlan(batch, rows, columns) == nullptr) {
      plans_.push_back({batch, rows, columns,
                        PinnedBf16Solution(batch, rows, columns), false});
    }
    return true;
  }

  bool TrustPinnedSolution(std::size_t batch, std::size_t rows,
                           std::size_t columns, std::string* error) {
    if (!Prepare(batch, rows, columns, error)) {
      return false;
    }
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr) {
      SetError(error, "rocBLAS BF16 DiT plan lookup failed");
      return false;
    }
    plan->selected = true;
    return true;
  }

  bool SelectDeterministic(const std::uint16_t* weight,
                           const std::uint16_t* input, std::uint16_t* output,
                           std::uint16_t* reference,
                           unsigned long long* first_mismatch,
                           std::size_t batch, std::size_t rows,
                           std::size_t columns, hipStream_t stream,
                           std::string* error) {
    if (!Prepare(batch, rows, columns, error) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot prepare deterministic rocBLAS DiT solution");
      return false;
    }
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr) {
      SetError(error, "rocBLAS BF16 DiT plan lookup failed");
      return false;
    }
    const std::size_t output_elements = batch * rows;
    auto status = Execute(weight, input, output, batch, rows, columns,
                          plan->solution_index);
    if (status != rocblas_status_success) {
      // Solution indices belong to a rocBLAS database, not to a matrix
      // shape. Validate the current library's default when that database
      // no longer contains the previously qualified index.
      plan->solution_index = 0;
      status = Execute(weight, input, output, batch, rows, columns,
                       plan->solution_index);
      if (status != rocblas_status_success) {
        SetError(error, "rocBLAS BF16 DiT solution is unavailable: " +
                            std::to_string(static_cast<int>(status)));
        return false;
      }
    }
    hipError_t hip_status = hipMemcpyAsync(
        reference, output, output_elements * sizeof(std::uint16_t),
        hipMemcpyDeviceToDevice, stream);
    if (hip_status == hipSuccess &&
        Execute(weight, input, output, batch, rows, columns,
                plan->solution_index) != rocblas_status_success) {
      hip_status = hipErrorUnknown;
    }
    if (hip_status == hipSuccess) {
      hip_status = hipMemsetAsync(first_mismatch, 0xFF,
                                  sizeof(unsigned long long), stream);
    }
    if (hip_status == hipSuccess) {
      dit_ops::LaunchFirstMismatch(reference, output, output_elements,
                                   first_mismatch, stream);
      hip_status = hipPeekAtLastError();
    }
    unsigned long long host_mismatch = 0;
    if (hip_status == hipSuccess) {
      hip_status =
          hipMemcpyAsync(&host_mismatch, first_mismatch, sizeof(host_mismatch),
                         hipMemcpyDeviceToHost, stream);
    }
    if (hip_status == hipSuccess) {
      hip_status = hipStreamSynchronize(stream);
    }
    if (hip_status != hipSuccess) {
      SetError(error,
               HipError("validate pinned rocBLAS DiT solution", hip_status));
      return false;
    }
    if (host_mismatch != std::numeric_limits<unsigned long long>::max()) {
      SetError(error,
               "pinned gfx1151 rocBLAS BF16 DiT solution is not deterministic");
      return false;
    }
    plan->selected = true;
    return true;
  }

  bool Run(const std::uint16_t* weight, const std::uint16_t* input,
           std::uint16_t* output, std::size_t batch, std::size_t rows,
           std::size_t columns, hipStream_t stream, std::string* error) {
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr || !plan->selected) {
      if (!TrustPinnedSolution(batch, rows, columns, error)) {
        return false;
      }
      plan = FindPlan(batch, rows, columns);
    }
    if (rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot set rocBLAS DiT stream");
      return false;
    }
    rocblas_status status = Execute(weight, input, output, batch, rows, columns,
                                    plan->solution_index);
    if (status != rocblas_status_success && plan->solution_index != 0) {
      plan->solution_index = 0;
      status = Execute(weight, input, output, batch, rows, columns,
                       plan->solution_index);
    }
    if (status != rocblas_status_success) {
      SetError(error, "rocBLAS BF16 DiT matmul dispatch failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  Plan* FindPlan(std::size_t batch, std::size_t rows, std::size_t columns) {
    for (Plan& plan : plans_) {
      if (plan.batch == batch && plan.rows == rows && plan.columns == columns) {
        return &plan;
      }
    }
    return nullptr;
  }

  rocblas_status Execute(const std::uint16_t* weight,
                         const std::uint16_t* input, std::uint16_t* output,
                         std::size_t batch, std::size_t rows,
                         std::size_t columns,
                         rocblas_int solution_index) const {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    return rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), &beta,
        output, rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows), output,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows),
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        solution_index, 0);
  }

  rocblas_handle handle_{nullptr};
  std::vector<Plan> plans_;
};

bool CheckLaunch(std::string_view label, std::string* error) {
  const hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, HipError(label, status));
  return false;
}

std::string FindFirstNonFinite(std::string_view name,
                               std::span<const std::uint16_t> values) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint32_t bits = static_cast<std::uint32_t>(values[index]) << 16U;
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) {
      return std::string(name) + "[" + std::to_string(index) +
             "]=" + std::to_string(value);
    }
  }
  return {};
}

}  // namespace

struct DitBlockWorkspace::Impl {
  std::size_t rows{0};
  bool row_parallel_attention{true};
  SharedWorkspaceLayout layout;
  DeviceBuffer storage;
  DeviceBuffer rope_cos;
  DeviceBuffer rope_sin;
  DeviceBuffer rope_cos_f32;
  DeviceBuffer rope_sin_f32;
  DeviceBuffer silu_lookup;
  std::unique_ptr<Bf16Gemm> gemm;
  std::mutex gemm_setup_mutex;
  std::mutex rope_mutex;
  std::vector<std::uint16_t> rope_cos_host;
  std::vector<std::uint16_t> rope_sin_host;
  std::vector<float> rope_cos_f32_host;
  std::vector<float> rope_sin_f32_host;
  bool rope_prepared{false};
  bool rope_f32_prepared{false};
  std::atomic_bool accounting_claimed{false};
};

DitBlockWorkspace::DitBlockWorkspace(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DitBlockWorkspace::~DitBlockWorkspace() = default;

std::shared_ptr<DitBlockWorkspace> DitBlockWorkspace::Create(
    const DitBlockWorkspaceOptions& options, std::string* error) {
  if (options.rows == 0 || options.rows > kMaximumAttentionRows ||
      options.rows > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "invalid MiniMax H3 shared DiT workspace options");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->rows = options.rows;
  const bool native_projections = options.row_parallel_attention;
  if (!native_projections)
    impl->gemm = std::make_unique<Bf16Gemm>();
  impl->row_parallel_attention = options.row_parallel_attention;
  int device = 0;
  if (!ValidateTarget(&device, error)) {
    return nullptr;
  }
  if (!options.row_parallel_attention &&
      options.rows > kMaximumScalarAttentionRows) {
    SetError(error, "MiniMax H3 scalar attention row limit exceeded");
    return nullptr;
  }
  impl->layout =
      MakeSharedWorkspaceLayout(options.rows, native_projections, error);
  const std::size_t rope_bytes =
      options.rows * kDitRopeHalf * sizeof(std::uint16_t);
  const std::size_t rope_f32_bytes =
      options.rows * kDitRopeHalf * sizeof(float);
  constexpr std::size_t kBf16SiluLookupBytes = (1ULL << 16U) * sizeof(float);
  if (impl->layout.bytes == 0 ||
      !impl->storage.Allocate(impl->layout.bytes, error) ||
      !impl->rope_cos.Allocate(rope_bytes, error) ||
      !impl->rope_sin.Allocate(rope_bytes, error) ||
      !impl->rope_cos_f32.Allocate(rope_f32_bytes, error) ||
      !impl->rope_sin_f32.Allocate(rope_f32_bytes, error) ||
      (native_projections &&
       !impl->silu_lookup.Allocate(kBf16SiluLookupBytes, error))) {
    return nullptr;
  }
  if (impl->silu_lookup.data() != nullptr) {
    hipStream_t lookup_stream = nullptr;
    hipError_t status =
        hipStreamCreateWithFlags(&lookup_stream, hipStreamNonBlocking);
    if (status == hipSuccess) {
      dit_ops::LaunchBf16SiluLookup(impl->silu_lookup.As<float>(),
                                    lookup_stream);
      status = hipPeekAtLastError();
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(lookup_stream);
    }
    if (lookup_stream != nullptr) {
      const hipError_t destroy_status = hipStreamDestroy(lookup_stream);
      if (status == hipSuccess) {
        status = destroy_status;
      }
    }
    if (status != hipSuccess) {
      SetError(error, HipError("initialize H3 BF16 SiLU lookup", status));
      return nullptr;
    }
  }
  return std::shared_ptr<DitBlockWorkspace>(
      new DitBlockWorkspace(std::move(impl)));
}

std::size_t DitBlockWorkspace::rows() const noexcept {
  return impl_ == nullptr ? 0 : impl_->rows;
}

std::uint64_t DitBlockWorkspace::bytes() const noexcept {
  return impl_ == nullptr
             ? 0
             : impl_->storage.bytes() + impl_->rope_cos.bytes() +
                   impl_->rope_sin.bytes() + impl_->rope_cos_f32.bytes() +
                   impl_->rope_sin_f32.bytes() + impl_->silu_lookup.bytes() +
                   (impl_->gemm ? impl_->gemm->workspace_bytes() : 0);
}

struct DitBlockSession::Impl {
  std::size_t block_index{0};
  std::size_t rows{0};
  std::size_t modulation_rows{0};
  bool row_parallel_attention{true};
  bool native_projections{false};
  int device{0};
  hipStream_t stream{nullptr};
  hipEvent_t start_event{nullptr};
  hipEvent_t stop_event{nullptr};
  void* staging{nullptr};
  Bf16Gemm* gemm{nullptr};
  std::shared_ptr<DitBlockWorkspace> workspace;

  LoadedWeight norm1;
  LoadedWeight norm2;
  LoadedWeight qkv_weight;
  LoadedWeight query_norm;
  LoadedWeight key_norm;
  LoadedWeight output_weight;
  LoadedWeight fc1_weight;
  LoadedWeight fc2_weight;

  DeviceBuffer hidden;
  DeviceBuffer modulation;
  DeviceBuffer row_map;
  DeviceBuffer rope_cos;
  DeviceBuffer rope_sin;
  DeviceBuffer rope_cos_f32;
  DeviceBuffer rope_sin_f32;
  DeviceBuffer modulation_attention;
  DeviceBuffer qkv;
  DeviceBuffer query;
  DeviceBuffer key;
  DeviceBuffer value;
  DeviceBuffer normalization_factors;
  DeviceBuffer attention_heads;
  DeviceBuffer attention_output;
  DeviceBuffer gated_attention;
  DeviceBuffer modulation_mlp;
  DeviceBuffer fc1;
  DeviceBuffer activated;
  DeviceBuffer mlp_output;
  DeviceBuffer block_output;
  DeviceBuffer gemm_reference;
  DeviceBuffer gemm_first_mismatch;
  const float* silu_lookup{nullptr};

  std::uint64_t weight_bytes{0};
  std::uint64_t activation_bytes{0};
  std::uint64_t gemm_plan_validations{0};
  double load_ms{0.0};
  double lora_merge_ms{0.0};
  bool constants_prepared{false};

  ~Impl() {
    if (staging != nullptr) {
      (void)hipHostFree(staging);
    }
    if (start_event != nullptr) {
      (void)hipEventDestroy(start_event);
    }
    if (stop_event != nullptr) {
      (void)hipEventDestroy(stop_event);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }
};

DitBlockSession::DitBlockSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DitBlockSession::~DitBlockSession() = default;
DitBlockSession::DitBlockSession(DitBlockSession&&) noexcept = default;
DitBlockSession& DitBlockSession::operator=(DitBlockSession&&) noexcept =
    default;

std::unique_ptr<DitBlockSession> DitBlockSession::Create(
    const ModelInventory& inventory, const DitBlockOptions& options,
    const CancellationToken* cancellation, std::string* error) {
  return Create(inventory, options, nullptr, cancellation, error);
}

std::unique_ptr<DitBlockSession> DitBlockSession::Create(
    const ModelInventory& inventory, const DitBlockOptions& options,
    std::shared_ptr<DitBlockWorkspace> workspace,
    const CancellationToken* cancellation, std::string* error) {
  if (options.block_index >= kDitBlocks || options.rows == 0 ||
      options.rows > kMaximumAttentionRows ||
      options.rows > std::numeric_limits<std::uint32_t>::max() ||
      options.modulation_rows == 0 ||
      options.modulation_rows > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "invalid MiniMax H3 DiT block options");
    return nullptr;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT session creation cancelled");
    return nullptr;
  }

  auto impl = std::make_unique<Impl>();
  impl->block_index = options.block_index;
  impl->rows = options.rows;
  impl->native_projections = options.row_parallel_attention;
  impl->modulation_rows = options.modulation_rows;
  impl->row_parallel_attention = options.row_parallel_attention;
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  if (!options.row_parallel_attention &&
      options.rows > kMaximumScalarAttentionRows) {
    SetError(error, "MiniMax H3 scalar attention row limit exceeded");
    return nullptr;
  }
  if (workspace != nullptr) {
    const DitBlockWorkspace::Impl* workspace_impl = workspace->impl_.get();
    if (workspace_impl == nullptr || workspace_impl->rows != options.rows ||
        workspace_impl->row_parallel_attention !=
            options.row_parallel_attention) {
      SetError(error, "MiniMax H3 shared DiT workspace contract differs");
      return nullptr;
    }
    impl->workspace = std::move(workspace);
  } else {
    impl->workspace = DitBlockWorkspace::Create(
        {.rows = options.rows,
         .row_parallel_attention = options.row_parallel_attention},
        error);
    if (impl->workspace == nullptr) {
      return nullptr;
    }
  }
  hipError_t status =
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  if (status == hipSuccess) {
    status = hipEventCreate(&impl->start_event);
  }
  if (status == hipSuccess) {
    status = hipEventCreate(&impl->stop_event);
  }
  if (status == hipSuccess) {
    status = hipHostMalloc(&impl->staging, kWeightStagingBytes,
                           hipHostMallocDefault);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("create MiniMax H3 DiT resources", status));
    return nullptr;
  }

  const std::string prefix =
      "blocks." + std::to_string(options.block_index) + ".";
  const TensorDescriptor* norm1 = RequireTensor(
      inventory, prefix + "norm1.weight", {kDitHiddenSize}, error);
  const TensorDescriptor* norm2 = RequireTensor(
      inventory, prefix + "norm2.weight", {kDitHiddenSize}, error);
  const TensorDescriptor* qkv_weight =
      RequireTensor(inventory, prefix + "attn.qkv_proj.weight",
                    {kDitAttentionWidth * 3U, kDitHiddenSize}, error);
  const TensorDescriptor* query_norm = RequireTensor(
      inventory, prefix + "attn.q_norm.weight", {kDitHeadDimension}, error);
  const TensorDescriptor* key_norm = RequireTensor(
      inventory, prefix + "attn.k_norm.weight", {kDitHeadDimension}, error);
  const TensorDescriptor* output_weight =
      RequireTensor(inventory, prefix + "attn.out_proj.weight",
                    {kDitHiddenSize, kDitAttentionWidth}, error);
  const TensorDescriptor* fc1_weight =
      RequireTensor(inventory, prefix + "mlp.fc1.weight",
                    {kDitFeedForwardSize * 2U, kDitHiddenSize}, error);
  const TensorDescriptor* fc2_weight =
      RequireTensor(inventory, prefix + "mlp.fc2.weight",
                    {kDitHiddenSize, kDitFeedForwardSize}, error);
  if (norm1 == nullptr || norm2 == nullptr || qkv_weight == nullptr ||
      query_norm == nullptr || key_norm == nullptr ||
      output_weight == nullptr || fc1_weight == nullptr ||
      fc2_weight == nullptr) {
    return nullptr;
  }

  const auto load_begin = Clock::now();
  const std::array<std::pair<const TensorDescriptor*, LoadedWeight*>, 8>
      weights = {{
          {norm1, &impl->norm1},
          {norm2, &impl->norm2},
          {qkv_weight, &impl->qkv_weight},
          {query_norm, &impl->query_norm},
          {key_norm, &impl->key_norm},
          {output_weight, &impl->output_weight},
          {fc1_weight, &impl->fc1_weight},
          {fc2_weight, &impl->fc2_weight},
      }};
  for (const auto& [descriptor, weight] : weights) {
    if (!LoadWeight(inventory, *descriptor, impl->device, impl->stream,
                    impl->staging, kWeightStagingBytes, cancellation, weight,
                    error)) {
      return nullptr;
    }
    impl->weight_bytes += descriptor->payload_bytes;
  }
  (void)hipHostFree(impl->staging);
  impl->staging = nullptr;
  if (options.loras != nullptr &&
      (!options.loras->terms.empty() || !options.loras->lokr_terms.empty())) {
    const auto lora_begin = Clock::now();
    rocblas_handle lora_blas = nullptr;
    bool lora_ok = true;
    for (LoadedWeight* weight : {&impl->qkv_weight, &impl->output_weight,
                                 &impl->fc1_weight, &impl->fc2_weight}) {
      if (!ApplyBf16WeightLorasWithHandle(
              *weight->descriptor, weight->storage.As<std::uint16_t>(),
              options.loras.get(), impl->stream, &lora_blas, error,
              inventory.has_planar_qkv())) {
        lora_ok = false;
        break;
      }
    }
    if (lora_blas != nullptr) {
      (void)rocblas_destroy_handle(lora_blas);
    }
    if (!lora_ok) {
      return nullptr;
    }
    impl->lora_merge_ms = Milliseconds(lora_begin, Clock::now());
  }
  if (impl->native_projections) {
    for (LoadedWeight* weight : {&impl->qkv_weight, &impl->output_weight,
                                 &impl->fc1_weight, &impl->fc2_weight}) {
      DeviceBuffer packed;
      if (!packed.Allocate(weight->storage.bytes(), error))
        return nullptr;
      if (weight == &impl->fc1_weight)
        dit_ops::LaunchPackFfnUpWeights(weight->storage.As<std::uint16_t>(),
                                        packed.As<std::uint16_t>(),
                                        impl->stream);
      else if (weight == &impl->qkv_weight)
        dit_ops::LaunchPackQkvWeights(weight->storage.As<std::uint16_t>(),
                                      packed.As<std::uint16_t>(), impl->stream);
      else
        dit_ops::LaunchPackDense(weight->storage.As<std::uint16_t>(),
                                 packed.As<std::uint16_t>(), kDitHiddenSize,
                                 weight == &impl->output_weight
                                     ? kDitAttentionWidth
                                     : kDitFeedForwardSize,
                                 impl->stream);
      status = hipGetLastError();
      if (status == hipSuccess)
        status = hipStreamSynchronize(impl->stream);
      if (status != hipSuccess) {
        SetError(error, HipError("pack H3 projection weights", status));
        return nullptr;
      }
      weight->storage = std::move(packed);
    }
  }
  impl->load_ms = Milliseconds(load_begin, Clock::now());

  const auto bf16_bytes = [](std::size_t elements) {
    return elements * sizeof(std::uint16_t);
  };
  const std::size_t padded_rows = impl->native_projections
                                      ? dit_ops::PaddedRows(options.rows)
                                      : options.rows;
  const std::size_t hidden_elements = options.rows * kDitHiddenSize;
  const std::size_t modulated_elements = padded_rows * kDitHiddenSize;
  const std::size_t attention_elements = padded_rows * kDitAttentionWidth;
  const std::size_t qkv_elements =
      impl->native_projections ? attention_elements : attention_elements * 3U;
  const std::size_t value_elements = attention_elements;
  const std::size_t normalization_factor_elements = options.rows;
  const std::size_t fc1_elements =
      impl->native_projections ? hidden_elements
                               : options.rows * kDitFeedForwardSize * 2U;
  const std::size_t activated_elements = padded_rows * kDitFeedForwardSize;
  const std::size_t modulation_elements =
      options.modulation_rows * kDitModulationSlots * kDitHiddenSize;
  const std::size_t rope_elements = options.rows * kDitRopeHalf;
  const auto allocate_private = [&](DeviceBuffer* buffer, std::size_t bytes) {
    if (!buffer->Allocate(bytes, error)) {
      return false;
    }
    impl->activation_bytes += bytes;
    return true;
  };
  DitBlockWorkspace::Impl* workspace_impl = impl->workspace->impl_.get();
  impl->gemm = workspace_impl->gemm.get();
  impl->silu_lookup = workspace_impl->silu_lookup.As<float>();
  const auto alias_region = [&](DeviceBuffer* buffer,
                                const WorkspaceRegion& region,
                                std::size_t bytes, std::size_t offset = 0) {
    if (workspace_impl == nullptr ||
        region.offset > workspace_impl->storage.bytes() ||
        region.bytes > workspace_impl->storage.bytes() - region.offset ||
        offset > region.bytes || bytes > region.bytes - offset) {
      SetError(error, "MiniMax H3 shared DiT workspace is undersized");
      return false;
    }
    buffer->Alias(static_cast<std::byte*>(workspace_impl->storage.data()) +
                      region.offset + offset,
                  bytes);
    return true;
  };
  const SharedWorkspaceLayout& layout = workspace_impl->layout;
  // Before the MLP, its activation allocation holds the input residual and V
  // in disjoint regions (H + attention_width <= feed_forward_width). After
  // attention, K becomes the gated residual. Native projections add their
  // output to the residual; only a diagnostic copy of the attention output
  // takes the place of Q. Dead QKV storage holds the branch outputs otherwise.
  // No extra full-sequence state or value/output allocation is needed.
  static_assert(kDitHiddenSize + kDitAttentionWidth <= kDitFeedForwardSize);
  if (!alias_region(&impl->hidden, layout.activated,
                    bf16_bytes(hidden_elements)) ||
      !allocate_private(&impl->modulation, bf16_bytes(modulation_elements)) ||
      !alias_region(&impl->row_map, layout.row_map,
                    options.rows * sizeof(std::uint32_t)) ||
      !alias_region(&impl->modulation_attention,
                    impl->native_projections ? layout.qkv_fc1
                                             : layout.key_modulation_attention,
                    bf16_bytes(modulated_elements)) ||
      !alias_region(&impl->qkv, layout.qkv_fc1, bf16_bytes(qkv_elements)) ||
      !alias_region(&impl->query, layout.query_modulation_mlp,
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->key, layout.key_modulation_attention,
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->value, layout.activated, bf16_bytes(value_elements),
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->normalization_factors, layout.normalization,
                    normalization_factor_elements * sizeof(float)) ||
      !alias_region(&impl->attention_heads, layout.qkv_fc1,
                    bf16_bytes(attention_elements)) ||
      !alias_region(
          &impl->attention_output,
          impl->native_projections ? layout.query_modulation_mlp
                                   : layout.qkv_fc1,
          bf16_bytes(hidden_elements),
          impl->native_projections ? 0 : bf16_bytes(attention_elements)) ||
      !alias_region(&impl->gated_attention, layout.key_modulation_attention,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->modulation_mlp, layout.query_modulation_mlp,
                    bf16_bytes(modulated_elements)) ||
      !alias_region(&impl->fc1, layout.qkv_fc1, bf16_bytes(fc1_elements)) ||
      !alias_region(&impl->activated, layout.activated,
                    bf16_bytes(activated_elements)) ||
      !alias_region(&impl->mlp_output, layout.qkv_fc1,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->block_output, layout.key_modulation_attention,
                    bf16_bytes(hidden_elements))) {
    return nullptr;
  }
  impl->rope_cos.Alias(workspace_impl->rope_cos.data(),
                       bf16_bytes(rope_elements));
  impl->rope_sin.Alias(workspace_impl->rope_sin.data(),
                       bf16_bytes(rope_elements));
  impl->rope_cos_f32.Alias(workspace_impl->rope_cos_f32.data(),
                           rope_elements * sizeof(float));
  impl->rope_sin_f32.Alias(workspace_impl->rope_sin_f32.data(),
                           rope_elements * sizeof(float));
  if (!impl->native_projections && options.validate_gemm_plans &&
      (!allocate_private(&impl->gemm_reference,
                         bf16_bytes(std::max(fc1_elements, qkv_elements))) ||
       !allocate_private(&impl->gemm_first_mismatch,
                         sizeof(unsigned long long)))) {
    return nullptr;
  }
  // Weight uploads remain parallel; the shared handle's plan setup,
  // accounting and first-block validation are serialized.
  std::scoped_lock gemm_setup_lock(workspace_impl->gemm_setup_mutex);
  if (!workspace_impl->accounting_claimed.exchange(true,
                                                   std::memory_order_acq_rel)) {
    impl->activation_bytes += impl->workspace->bytes();
  }
  if (impl->native_projections) {
    return std::unique_ptr<DitBlockSession>(
        new DitBlockSession(std::move(impl)));
  }
  if (!impl->gemm->Prepare(options.rows, kDitAttentionWidth * 3U,
                           kDitHiddenSize, error) ||
      !impl->gemm->Prepare(options.rows, kDitHiddenSize, kDitAttentionWidth,
                           error) ||
      !impl->gemm->Prepare(options.rows, kDitFeedForwardSize * 2U,
                           kDitHiddenSize, error) ||
      !impl->gemm->Prepare(options.rows, kDitHiddenSize, kDitFeedForwardSize,
                           error)) {
    return nullptr;
  }
  if (options.validate_gemm_plans) {
    // Validate each fixed orientation once, on the first selected block.
    const auto fill = [&](DeviceBuffer* buffer, std::uint32_t seed) {
      dit_ops::LaunchFillBf16Pattern(buffer->As<std::uint16_t>(),
                                     buffer->bytes() / sizeof(std::uint16_t),
                                     seed, impl->stream);
      return hipPeekAtLastError() == hipSuccess;
    };
    if (!fill(&impl->hidden, 0x169001U) ||
        !fill(&impl->attention_heads, 0x169002U) ||
        !fill(&impl->modulation_mlp, 0x169003U) ||
        !fill(&impl->activated, 0x169004U) ||
        !impl->gemm->SelectDeterministic(
            impl->qkv_weight.storage.As<std::uint16_t>(),
            impl->hidden.As<std::uint16_t>(), impl->qkv.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitAttentionWidth * 3U, kDitHiddenSize, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->output_weight.storage.As<std::uint16_t>(),
            impl->attention_heads.As<std::uint16_t>(),
            impl->attention_output.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitHiddenSize, kDitAttentionWidth, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->fc1_weight.storage.As<std::uint16_t>(),
            impl->modulation_mlp.As<std::uint16_t>(),
            impl->fc1.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitFeedForwardSize * 2U, kDitHiddenSize, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->fc2_weight.storage.As<std::uint16_t>(),
            impl->activated.As<std::uint16_t>(),
            impl->mlp_output.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitHiddenSize, kDitFeedForwardSize, impl->stream, error)) {
      return nullptr;
    }
    status = hipStreamSynchronize(impl->stream);
    if (status != hipSuccess) {
      SetError(error, HipError("validate MiniMax H3 DiT GEMMs", status));
      return nullptr;
    }
    impl->gemm_plan_validations = 4;
    impl->activation_bytes -=
        impl->gemm_reference.bytes() + impl->gemm_first_mismatch.bytes();
    impl->gemm_reference.Reset();
    impl->gemm_first_mismatch.Reset();
  } else if (!impl->gemm->TrustPinnedSolution(options.rows,
                                              kDitAttentionWidth * 3U,
                                              kDitHiddenSize, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows, kDitHiddenSize,
                                              kDitAttentionWidth, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows,
                                              kDitFeedForwardSize * 2U,
                                              kDitHiddenSize, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows, kDitHiddenSize,
                                              kDitFeedForwardSize, error)) {
    return nullptr;
  }
  return std::unique_ptr<DitBlockSession>(new DitBlockSession(std::move(impl)));
}

bool DitBlockSession::PrepareConstants(
    std::span<const std::uint16_t> modulation,
    std::span<const std::uint16_t> rope_cos,
    std::span<const std::uint16_t> rope_sin,
    const CancellationToken* cancellation, std::string* error) {
  if (impl_ == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT constant preparation");
    return false;
  }
  const std::size_t modulation_elements =
      impl_->modulation_rows * kDitModulationSlots * kDitHiddenSize;
  const std::size_t rope_elements = impl_->rows * kDitRopeHalf;
  if (modulation.size() != modulation_elements ||
      rope_cos.size() != rope_elements || rope_sin.size() != rope_elements) {
    SetError(error, "MiniMax H3 DiT constant tensor size differs from session");
    return false;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT constant preparation cancelled");
    return false;
  }
  const auto copy = [&](void* target, const void* source, std::size_t bytes,
                        std::string_view label) {
    const hipError_t status = hipMemcpyAsync(
        target, source, bytes, hipMemcpyHostToDevice, impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  if (!copy(impl_->modulation.data(), modulation.data(),
            modulation.size_bytes(), "copy H3 DiT modulation constant")) {
    return false;
  }
  DitBlockWorkspace::Impl* workspace = impl_->workspace->impl_.get();
  if (workspace == nullptr) {
    SetError(error, "invalid MiniMax H3 shared RoPE workspace");
    return false;
  }
  std::scoped_lock rope_lock(workspace->rope_mutex);
  if (workspace->rope_prepared) {
    if (!std::ranges::equal(workspace->rope_cos_host, rope_cos) ||
        !std::ranges::equal(workspace->rope_sin_host, rope_sin)) {
      SetError(error, "MiniMax H3 shared RoPE constants differ");
      return false;
    }
  } else {
    workspace->rope_cos_host.assign(rope_cos.begin(), rope_cos.end());
    workspace->rope_sin_host.assign(rope_sin.begin(), rope_sin.end());
    if (!copy(workspace->rope_cos.data(), rope_cos.data(),
              rope_cos.size_bytes(), "copy H3 DiT RoPE cosine constant") ||
        !copy(workspace->rope_sin.data(), rope_sin.data(),
              rope_sin.size_bytes(), "copy H3 DiT RoPE sine constant")) {
      return false;
    }
  }
  const hipError_t status = hipStreamSynchronize(impl_->stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize H3 DiT constants", status));
    return false;
  }
  workspace->rope_prepared = true;
  impl_->constants_prepared = true;
  return true;
}

bool DitBlockSession::PrepareConstantsF32(
    std::span<const std::uint16_t> modulation,
    std::span<const float> rope_cos_f32, std::span<const float> rope_sin_f32,
    const CancellationToken* cancellation, std::string* error) {
  if (impl_ == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT constant preparation");
    return false;
  }
  const std::size_t modulation_elements =
      impl_->modulation_rows * kDitModulationSlots * kDitHiddenSize;
  const std::size_t rope_elements = impl_->rows * kDitRopeHalf;
  if (modulation.size() != modulation_elements ||
      rope_cos_f32.size() != rope_elements ||
      rope_sin_f32.size() != rope_elements) {
    SetError(error,
             "MiniMax H3 DiT FP32 constant tensor size differs from session");
    return false;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT constant preparation cancelled");
    return false;
  }
  const auto copy = [&](void* target, const void* source, std::size_t bytes,
                        std::string_view label) {
    const hipError_t status = hipMemcpyAsync(
        target, source, bytes, hipMemcpyHostToDevice, impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  if (!copy(impl_->modulation.data(), modulation.data(),
            modulation.size_bytes(), "copy H3 DiT modulation constant")) {
    return false;
  }
  DitBlockWorkspace::Impl* workspace = impl_->workspace->impl_.get();
  if (workspace == nullptr) {
    SetError(error, "invalid MiniMax H3 shared RoPE workspace");
    return false;
  }
  std::scoped_lock rope_lock(workspace->rope_mutex);
  if (workspace->rope_f32_prepared) {
    if (!std::ranges::equal(workspace->rope_cos_f32_host, rope_cos_f32) ||
        !std::ranges::equal(workspace->rope_sin_f32_host, rope_sin_f32)) {
      SetError(error, "MiniMax H3 shared FP32 RoPE constants differ");
      return false;
    }
  } else {
    workspace->rope_cos_f32_host.assign(rope_cos_f32.begin(),
                                        rope_cos_f32.end());
    workspace->rope_sin_f32_host.assign(rope_sin_f32.begin(),
                                        rope_sin_f32.end());
    if (!copy(workspace->rope_cos_f32.data(), rope_cos_f32.data(),
              rope_cos_f32.size_bytes(),
              "copy H3 DiT FP32 RoPE cosine constant") ||
        !copy(workspace->rope_sin_f32.data(), rope_sin_f32.data(),
              rope_sin_f32.size_bytes(),
              "copy H3 DiT FP32 RoPE sine constant")) {
      return false;
    }
  }
  const hipError_t status = hipStreamSynchronize(impl_->stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize H3 DiT FP32 constants", status));
    return false;
  }
  workspace->rope_f32_prepared = true;
  impl_->constants_prepared = true;
  return true;
}

bool DitBlockSession::UpdateModulation(
    std::span<const std::uint16_t> modulation,
    const CancellationToken* cancellation, std::string* error) {
  if (impl_ == nullptr || !impl_->constants_prepared) {
    SetError(error, "invalid MiniMax H3 DiT modulation update");
    return false;
  }
  const std::size_t modulation_elements =
      impl_->modulation_rows * kDitModulationSlots * kDitHiddenSize;
  if (modulation.size() != modulation_elements) {
    SetError(error, "MiniMax H3 DiT modulation tensor size differs");
    return false;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT modulation update cancelled");
    return false;
  }
  hipError_t status = hipMemcpyAsync(impl_->modulation.data(),
                                     modulation.data(), modulation.size_bytes(),
                                     hipMemcpyHostToDevice, impl_->stream);
  if (status == hipSuccess) {
    status = hipStreamSynchronize(impl_->stream);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("update H3 DiT modulation constant", status));
    return false;
  }
  return true;
}

bool DitBlockSession::RunPrepared(const DitPreparedInput& input,
                                  const CancellationToken* cancellation,
                                  std::span<std::uint16_t> output,
                                  DitBlockTelemetry* telemetry,
                                  std::string* error) {
  return RunInternal(input, cancellation, {}, {}, {}, output, telemetry, error);
}

bool DitBlockSession::RunPreparedDevice(
    const std::uint16_t* hidden_device, const std::uint32_t* row_map_device,
    std::uint16_t* output_device, void* stream, bool input_rms_prepared,
    bool output_rms_required, const CancellationToken* cancellation,
    DitBlockTelemetry* telemetry, std::string* error, std::size_t active_rows,
    const std::uint16_t* rope_cos_override,
    const std::uint16_t* rope_sin_override,
    const DitAttentionHints& attention_hints,
    const float* rope_cos_f32_override, const float* rope_sin_f32_override) {
  if (hidden_device == nullptr || row_map_device == nullptr ||
      output_device == nullptr || stream == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT device run arguments");
    return false;
  }
  return RunInternal({}, cancellation, {}, {}, {}, {}, telemetry, error,
                     hidden_device, row_map_device, output_device, stream,
                     input_rms_prepared, output_rms_required, active_rows,
                     rope_cos_override, rope_sin_override, attention_hints,
                     rope_cos_f32_override, rope_sin_f32_override);
}

bool DitBlockSession::Run(const DitBlockInput& input,
                          const CancellationToken* cancellation,
                          DitBlockRetained* retained,
                          DitBlockTelemetry* telemetry, std::string* error) {
  if (impl_ == nullptr || retained == nullptr || telemetry == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT run arguments");
    return false;
  }
  const std::size_t hidden_elements = impl_->rows * kDitHiddenSize;
  if (input.hidden.size() != hidden_elements ||
      input.row_map.size() != impl_->rows ||
      !PrepareConstants(input.modulation, input.rope_cos, input.rope_sin,
                        cancellation, error)) {
    if (error != nullptr && error->empty()) {
      *error = "MiniMax H3 DiT input tensor size differs from session";
    }
    return false;
  }
  retained->rows = impl_->rows;
  retained->width = kDitHiddenSize;
  retained->modulation_attention.resize(hidden_elements);
  retained->attention_output.resize(hidden_elements);
  retained->modulation_mlp.resize(hidden_elements);
  retained->block_output.resize(hidden_elements);
  return RunInternal({input.hidden, input.row_map}, cancellation,
                     retained->modulation_attention, retained->attention_output,
                     retained->modulation_mlp, retained->block_output,
                     telemetry, error);
}

bool DitBlockSession::RunInternal(
    const DitPreparedInput& input, const CancellationToken* cancellation,
    std::span<std::uint16_t> modulation_attention,
    std::span<std::uint16_t> attention_output,
    std::span<std::uint16_t> modulation_mlp,
    std::span<std::uint16_t> block_output, DitBlockTelemetry* telemetry,
    std::string* error, const std::uint16_t* hidden_device,
    const std::uint32_t* row_map_device, std::uint16_t* output_device,
    void* external_stream, bool input_rms_prepared, bool output_rms_required,
    std::size_t active_rows, const std::uint16_t* rope_cos_override,
    const std::uint16_t* rope_sin_override,
    const DitAttentionHints& attention_hints,
    const float* rope_cos_f32_override, const float* rope_sin_f32_override) {
  if (impl_ == nullptr || telemetry == nullptr || !impl_->constants_prepared) {
    SetError(error, "MiniMax H3 DiT constants are not prepared");
    return false;
  }
  const std::size_t effective_rows =
      active_rows != 0 ? active_rows : impl_->rows;
  if (effective_rows > impl_->rows) {
    SetError(error, "MiniMax H3 DiT active_rows exceeds workspace capacity");
    return false;
  }
  const bool device_run = external_stream != nullptr;
  const std::size_t hidden_elements = effective_rows * kDitHiddenSize;
  const auto valid_optional = [&](std::span<std::uint16_t> values) {
    return values.empty() || values.size() == hidden_elements;
  };
  if ((!device_run && (input.hidden.size() != hidden_elements ||
                       input.row_map.size() != impl_->rows ||
                       block_output.size() != hidden_elements)) ||
      (device_run && (hidden_device == nullptr || row_map_device == nullptr ||
                      output_device == nullptr)) ||
      !valid_optional(modulation_attention) ||
      !valid_optional(attention_output) || !valid_optional(modulation_mlp) ||
      (device_run &&
       (!modulation_attention.empty() || !attention_output.empty() ||
        !modulation_mlp.empty() || !block_output.empty()))) {
    SetError(error, "MiniMax H3 DiT prepared input size differs from session");
    return false;
  }
  if (!device_run) {
    for (const std::uint32_t row : input.row_map) {
      if (row >= impl_->modulation_rows) {
        SetError(error, "MiniMax H3 DiT row map exceeds modulation rows");
        return false;
      }
    }
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT block cancelled before submission");
    return false;
  }

  *telemetry = {};
  telemetry->weight_bytes = impl_->weight_bytes;
  telemetry->activation_bytes = impl_->activation_bytes;
  telemetry->gemm_workspace_bytes =
      impl_->gemm ? impl_->gemm->workspace_bytes() : 0;
  telemetry->load_ms = impl_->load_ms;
  telemetry->lora_merge_ms = impl_->lora_merge_ms;
  telemetry->scratch_address =
      reinterpret_cast<std::uintptr_t>(impl_->qkv.data());

  const auto copy = [&](void* target, const void* source, std::size_t bytes,
                        hipMemcpyKind kind, std::string_view label) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  if (!device_run) {
    if (!copy(impl_->hidden.data(), input.hidden.data(),
              input.hidden.size_bytes(), hipMemcpyHostToDevice,
              "copy H3 DiT hidden") ||
        !copy(impl_->row_map.data(), input.row_map.data(),
              input.row_map.size_bytes(), hipMemcpyHostToDevice,
              "copy H3 DiT row map")) {
      return false;
    }
  }

  const auto rows = static_cast<std::uint32_t>(effective_rows);
  const bool use_f32_rope =
      (rope_cos_f32_override != nullptr && rope_sin_f32_override != nullptr) ||
      (rope_cos_override == nullptr && rope_sin_override == nullptr &&
       impl_->workspace != nullptr &&
       impl_->workspace->impl_->rope_f32_prepared);
  const std::uint16_t* rope_cos = rope_cos_override != nullptr
                                      ? rope_cos_override
                                      : impl_->rope_cos.As<std::uint16_t>();
  const std::uint16_t* rope_sin = rope_sin_override != nullptr
                                      ? rope_sin_override
                                      : impl_->rope_sin.As<std::uint16_t>();
  const float* rope_cos_f32 = rope_cos_f32_override != nullptr
                                  ? rope_cos_f32_override
                                  : impl_->rope_cos_f32.As<float>();
  const float* rope_sin_f32 = rope_sin_f32_override != nullptr
                                  ? rope_sin_f32_override
                                  : impl_->rope_sin_f32.As<float>();
  const hipStream_t run_stream =
      device_run ? static_cast<hipStream_t>(external_stream) : impl_->stream;
  const auto snapshot = [&](std::span<std::uint16_t> target,
                            const DeviceBuffer& source,
                            std::string_view label) {
    if (target.empty()) {
      return true;
    }
    const hipError_t status =
        hipMemcpyAsync(target.data(), source.data(), target.size_bytes(),
                       hipMemcpyDeviceToHost, run_stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  const std::uint16_t* hidden =
      device_run ? hidden_device : impl_->hidden.As<std::uint16_t>();
  const std::uint32_t* row_map =
      device_run ? row_map_device : impl_->row_map.As<std::uint32_t>();
  std::uint16_t* block_target =
      device_run ? output_device : impl_->block_output.As<std::uint16_t>();
  if (!device_run &&
      hipEventRecord(impl_->start_event, run_stream) != hipSuccess) {
    SetError(error, "cannot record MiniMax H3 DiT start event");
    return false;
  }
  if (impl_->native_projections) {
    dit_ops::LaunchPackedAttentionAdaLn(
        hidden, impl_->norm1.storage.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->modulation_attention.As<std::uint16_t>(), rows, run_stream);
    if (!modulation_attention.empty()) {
      dit_ops::LaunchUnpackDense(
          impl_->modulation_attention.As<std::uint16_t>(),
          impl_->query.As<std::uint16_t>(), rows, kDitHiddenSize, run_stream);
      if (!snapshot(modulation_attention, impl_->query,
                    "snapshot H3 packed attention modulation"))
        return false;
    }
    if (use_f32_rope) {
      dit_ops::LaunchQkv(impl_->qkv_weight.storage.As<std::uint16_t>(),
                         impl_->modulation_attention.As<std::uint16_t>(),
                         impl_->query_norm.storage.As<std::uint16_t>(),
                         impl_->key_norm.storage.As<std::uint16_t>(),
                         rope_cos_f32, rope_sin_f32,
                         impl_->query.As<std::uint16_t>(),
                         impl_->key.As<std::uint16_t>(),
                         impl_->value.As<std::uint16_t>(), rows, run_stream);
    } else {
      dit_ops::LaunchQkv(impl_->qkv_weight.storage.As<std::uint16_t>(),
                         impl_->modulation_attention.As<std::uint16_t>(),
                         impl_->query_norm.storage.As<std::uint16_t>(),
                         impl_->key_norm.storage.As<std::uint16_t>(), rope_cos,
                         rope_sin, impl_->query.As<std::uint16_t>(),
                         impl_->key.As<std::uint16_t>(),
                         impl_->value.As<std::uint16_t>(), rows, run_stream);
    }
    if (!CheckLaunch("H3 fused QKV projection/norm/RoPE", error))
      return false;
  } else {
    if (input_rms_prepared) {
      dit_ops::LaunchAdaLnApplyPrepared(
          hidden, impl_->norm1.storage.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map,
          impl_->normalization_factors.As<float>(),
          impl_->modulation_attention.As<std::uint16_t>(), rows, kDitHiddenSize,
          kDitModulationSlots, 0, 1, run_stream);
    } else {
      dit_ops::LaunchAdaLnSplit(
          hidden, impl_->norm1.storage.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map,
          impl_->normalization_factors.As<float>(),
          impl_->modulation_attention.As<std::uint16_t>(), rows, kDitHiddenSize,
          kDitModulationSlots, 0, 1, kDitNormEpsilon, run_stream);
    }
    if (!CheckLaunch("H3 DiT attention AdaLN", error) ||
        !snapshot(modulation_attention, impl_->modulation_attention,
                  "snapshot H3 DiT attention modulation") ||
        !impl_->gemm->Run(impl_->qkv_weight.storage.As<std::uint16_t>(),
                          impl_->modulation_attention.As<std::uint16_t>(),
                          impl_->qkv.As<std::uint16_t>(), effective_rows,
                          kDitAttentionWidth * 3U, kDitHiddenSize, run_stream,
                          error)) {
      return false;
    }
    if (use_f32_rope) {
      dit_ops::LaunchGroupedQkvNormRope(
          impl_->qkv.As<std::uint16_t>(),
          impl_->query_norm.storage.As<std::uint16_t>(),
          impl_->key_norm.storage.As<std::uint16_t>(), rope_cos_f32,
          rope_sin_f32, impl_->query.As<std::uint16_t>(),
          impl_->key.As<std::uint16_t>(), impl_->value.As<std::uint16_t>(),
          rows, kDitAttentionHeads, kDitHeadDimension, kDitRopeHalf,
          kDitNormEpsilon, run_stream,
          impl_->row_parallel_attention ||
              effective_rows > kShortAttentionRows);
    } else {
      dit_ops::LaunchGroupedQkvNormRope(
          impl_->qkv.As<std::uint16_t>(),
          impl_->query_norm.storage.As<std::uint16_t>(),
          impl_->key_norm.storage.As<std::uint16_t>(), rope_cos, rope_sin,
          impl_->query.As<std::uint16_t>(), impl_->key.As<std::uint16_t>(),
          impl_->value.As<std::uint16_t>(), rows, kDitAttentionHeads,
          kDitHeadDimension, kDitRopeHalf, kDitNormEpsilon, run_stream,
          impl_->row_parallel_attention ||
              effective_rows > kShortAttentionRows);
    }
    if (!CheckLaunch("H3 DiT grouped QKV norm/RoPE", error)) {
      return false;
    }
  }
  const dit_ops::SparseAttentionHints sparse_hints{
      .protected_prefix_rows =
          static_cast<std::uint32_t>(attention_hints.protected_prefix_rows),
      .audio_begin_row =
          static_cast<std::uint32_t>(attention_hints.audio_begin_row),
      .audio_end_row =
          static_cast<std::uint32_t>(attention_hints.audio_end_row),
      .video_begin_row =
          static_cast<std::uint32_t>(attention_hints.video_begin_row),
      .video_frame_rows =
          static_cast<std::uint32_t>(attention_hints.video_frame_rows),
      .force_dense = attention_hints.force_dense,
  };
  if (impl_->native_projections) {
    dit_ops::LaunchWmmaAttention(impl_->query.As<std::uint16_t>(),
                                 impl_->key.As<std::uint16_t>(),
                                 impl_->value.As<std::uint16_t>(),
                                 impl_->attention_heads.As<std::uint16_t>(),
                                 rows, kDitAttentionHeads, run_stream,
                                 sparse_hints);
  } else {
    dit_ops::LaunchFullAttention(
        impl_->query.As<std::uint16_t>(), impl_->key.As<std::uint16_t>(),
        impl_->value.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(), rows, kDitAttentionHeads,
        kDitHeadDimension,
        1.0F / std::sqrt(static_cast<float>(kDitHeadDimension)), run_stream,
        false);
  }
  if (!CheckLaunch("H3 DiT full SDPA", error))
    return false;
  if (impl_->native_projections) {
    if (!attention_output.empty()) {
      dit_ops::LaunchAttentionBranch(
          impl_->output_weight.storage.As<std::uint16_t>(),
          impl_->attention_heads.As<std::uint16_t>(),
          impl_->attention_output.As<std::uint16_t>(), rows, run_stream);
      if (!CheckLaunch("H3 DiT attention output projection", error) ||
          !snapshot(attention_output, impl_->attention_output,
                    "snapshot H3 DiT attention output"))
        return false;
    }
    dit_ops::LaunchAttentionOutput(
        impl_->output_weight.storage.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(), hidden,
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->gated_attention.As<std::uint16_t>(), rows, run_stream);
    if (!CheckLaunch("H3 DiT attention gated residual", error))
      return false;
    dit_ops::LaunchPackedMlpAdaLn(
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->norm2.storage.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->modulation_mlp.As<std::uint16_t>(), rows, run_stream);
    if (!CheckLaunch("H3 DiT MLP AdaLN", error))
      return false;
    // AdaLN and SwiGLU write directly in the native projection layout.
    // No full gate/up activation tensor or packing copy is retained.
    dit_ops::LaunchFfnUp(impl_->fc1_weight.storage.As<std::uint16_t>(),
                         impl_->modulation_mlp.As<std::uint16_t>(),
                         impl_->activated.As<std::uint16_t>(),
                         impl_->silu_lookup, rows, run_stream);
  } else {
    if (!impl_->gemm->Run(impl_->output_weight.storage.As<std::uint16_t>(),
                          impl_->attention_heads.As<std::uint16_t>(),
                          impl_->attention_output.As<std::uint16_t>(),
                          effective_rows, kDitHiddenSize, kDitAttentionWidth,
                          run_stream, error) ||
        !snapshot(attention_output, impl_->attention_output,
                  "snapshot H3 DiT attention output")) {
      return false;
    }
    dit_ops::LaunchGateRmsInverse(
        hidden, impl_->attention_output.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->normalization_factors.As<float>(), rows, kDitHiddenSize,
        kDitModulationSlots, 2, kDitNormEpsilon, run_stream);
    if (!CheckLaunch("H3 DiT attention gated residual", error)) {
      return false;
    }
    dit_ops::LaunchAdaLnApplyPrepared(
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->norm2.storage.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->normalization_factors.As<float>(),
        impl_->modulation_mlp.As<std::uint16_t>(), rows, kDitHiddenSize,
        kDitModulationSlots, 3, 4, run_stream);
    if (!CheckLaunch("H3 DiT MLP AdaLN", error) ||
        !impl_->gemm->Run(impl_->fc1_weight.storage.As<std::uint16_t>(),
                          impl_->modulation_mlp.As<std::uint16_t>(),
                          impl_->fc1.As<std::uint16_t>(), effective_rows,
                          kDitFeedForwardSize * 2U, kDitHiddenSize, run_stream,
                          error))
      return false;
    dit_ops::LaunchSwiGlu(impl_->fc1.As<std::uint16_t>(),
                          impl_->activated.As<std::uint16_t>(), rows,
                          kDitFeedForwardSize, run_stream);
  }
  if (!CheckLaunch("H3 DiT SwiGLU", error))
    return false;
  if (impl_->native_projections) {
    dit_ops::LaunchFfnDown(impl_->fc2_weight.storage.As<std::uint16_t>(),
                           impl_->activated.As<std::uint16_t>(),
                           impl_->gated_attention.As<std::uint16_t>(),
                           impl_->modulation.As<std::uint16_t>(), row_map,
                           block_target, rows, run_stream);
  } else {
    if (!impl_->gemm->Run(impl_->fc2_weight.storage.As<std::uint16_t>(),
                          impl_->activated.As<std::uint16_t>(),
                          impl_->mlp_output.As<std::uint16_t>(),
                          effective_rows, kDitHiddenSize, kDitFeedForwardSize,
                          run_stream, error)) {
      return false;
    }
    if (output_rms_required) {
      dit_ops::LaunchGateRmsInverse(
          impl_->gated_attention.As<std::uint16_t>(),
          impl_->mlp_output.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map, block_target,
          impl_->normalization_factors.As<float>(), rows, kDitHiddenSize,
          kDitModulationSlots, 5, kDitNormEpsilon, run_stream);
    } else {
      dit_ops::LaunchGate(impl_->gated_attention.As<std::uint16_t>(),
                          impl_->mlp_output.As<std::uint16_t>(),
                          impl_->modulation.As<std::uint16_t>(), row_map,
                          block_target, rows, kDitHiddenSize,
                          kDitModulationSlots, 5, run_stream);
    }
  }
  if (!CheckLaunch("H3 DiT feed-forward residual", error)) {
    return false;
  }
  // Native: two AdaLNs, attention and five projections.
  telemetry->dispatches = impl_->native_projections ? 8U
                          : input_rms_prepared      ? 11U
                                                    : 12U;
  telemetry->attention_backend =
      impl_->native_projections ? "hip_bf16_wmma_flash" : "scalar";
  if (device_run) {
    return true;
  }
  if (hipEventRecord(impl_->stop_event, run_stream) != hipSuccess) {
    if (error != nullptr && error->empty()) {
      *error = "cannot record MiniMax H3 DiT stop event";
    }
    return false;
  }

  const auto read_optional = [&](std::span<std::uint16_t> target,
                                 const DeviceBuffer& source,
                                 std::string_view label) {
    return target.empty() ||
           copy(target.data(), source.data(), target.size_bytes(),
                hipMemcpyDeviceToHost, label);
  };
  // Run() exposes row-major diagnostic tensors. Reuse dead QKV storage to
  // unpack only when that optional intermediate is requested.
  const DeviceBuffer* retained_mlp = &impl_->modulation_mlp;
  if (impl_->native_projections && !modulation_mlp.empty()) {
    dit_ops::LaunchUnpackDense(impl_->modulation_mlp.As<std::uint16_t>(),
                               impl_->fc1.As<std::uint16_t>(), rows,
                               kDitHiddenSize, impl_->stream);
    if (!CheckLaunch("unpack H3 DiT MLP diagnostic", error))
      return false;
    retained_mlp = &impl_->fc1;
  }
  if (!read_optional(modulation_mlp, *retained_mlp,
                     "read H3 DiT MLP modulation") ||
      !copy(block_output.data(), impl_->block_output.data(),
            block_output.size_bytes(), hipMemcpyDeviceToHost,
            "read H3 DiT block output")) {
    return false;
  }
  const hipError_t synchronize = hipStreamSynchronize(impl_->stream);
  if (synchronize != hipSuccess) {
    SetError(error, HipError("synchronize MiniMax H3 DiT block", synchronize));
    return false;
  }
  float elapsed = 0.0F;
  if (hipEventElapsedTime(&elapsed, impl_->start_event, impl_->stop_event) !=
      hipSuccess) {
    SetError(error, "cannot read MiniMax H3 DiT elapsed time");
    return false;
  }
  telemetry->gpu_ms = elapsed;
  const std::array<std::pair<std::string_view, std::span<std::uint16_t>>, 4>
      retained_tensors = {{
          {"modulation_attention", modulation_attention},
          {"attention_output", attention_output},
          {"modulation_mlp", modulation_mlp},
          {"block_output", block_output},
      }};
  for (const auto& [name, values] : retained_tensors) {
    if (values.empty()) {
      continue;
    }
    telemetry->first_non_finite = FindFirstNonFinite(name, values);
    if (!telemetry->first_non_finite.empty()) {
      SetError(error, "MiniMax H3 DiT produced non-finite value at " +
                          telemetry->first_non_finite);
      return false;
    }
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT block cancelled after completion");
    return false;
  }
  return true;
}

std::size_t DitBlockSession::rows() const noexcept {
  return impl_ == nullptr ? 0 : impl_->rows;
}

std::size_t DitBlockSession::block_index() const noexcept {
  return impl_ == nullptr ? 0 : impl_->block_index;
}

std::uintptr_t DitBlockSession::scratch_address() const noexcept {
  return impl_ == nullptr ? 0
                          : reinterpret_cast<std::uintptr_t>(impl_->qkv.data());
}

std::uint64_t DitBlockSession::weight_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->weight_bytes;
}

std::uint64_t DitBlockSession::activation_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->activation_bytes;
}

std::uint64_t DitBlockSession::gemm_plan_validations() const noexcept {
  return impl_ == nullptr ? 0 : impl_->gemm_plan_validations;
}

double DitBlockSession::load_ms() const noexcept {
  return impl_ == nullptr ? 0.0 : impl_->load_ms;
}

double DitBlockSession::lora_merge_ms() const noexcept {
  return impl_ == nullptr ? 0.0 : impl_->lora_merge_ms;
}

bool ApplyBf16WeightLoras(const TensorDescriptor& descriptor,
                          std::uint16_t* device_weight, const DitLoras* loras,
                          void* hip_stream, std::string* error,
                          bool planar_qkv) {
  if (loras == nullptr || device_weight == nullptr || hip_stream == nullptr) {
    return true;
  }
  rocblas_handle lora_blas = nullptr;
  const bool ok = ApplyBf16WeightLorasWithHandle(
      descriptor, device_weight, loras, static_cast<hipStream_t>(hip_stream),
      &lora_blas, error, planar_qkv);
  if (lora_blas != nullptr) {
    (void)rocblas_destroy_handle(lora_blas);
  }
  return ok;
}

}  // namespace gufo::minimax_h3

#endif
