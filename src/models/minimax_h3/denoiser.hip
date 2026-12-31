#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/platform/os_info.hpp>
#include <limits>
#include <memory>
#include <numeric>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/comfy_quant.hip.hpp"
#include "src/models/minimax_h3/corrector.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kWeightStagingBytes = 16ULL << 20U;
constexpr std::size_t kTimeInputWidth = 256;
constexpr std::size_t kTimeHiddenWidth = 5376;
constexpr std::size_t kTimeOutputWidth = 2688;
constexpr std::size_t kDitModalities = 3;
constexpr std::size_t kFinalModulationSlots = 2;
constexpr std::size_t kBlockModulationWidth =
    kDitModalities * kDitModulationSlots * kDitHiddenSize;
constexpr std::size_t kFinalModulationWidth =
    kFinalModulationSlots * kDitHiddenSize;
constexpr std::size_t kRopeFrequencies = 16;
constexpr std::size_t kMaximumRetainedGateRankingBytes = 512ULL << 20U;
constexpr rocblas_int kGfx1151RocblasBf16Solution = -1162085109;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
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
             "MiniMax H3 denoising supports only integrated gfx1151 Gufo "
             "Halo; detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  return true;
}

using Faults = platform::PageFaults;
Faults ReadFaults() {
  return platform::ReadPageFaults();
}

std::uint64_t ReadSwapBytes() {
  std::ifstream status("/proc/self/status");
  std::string key;
  std::uint64_t kib = 0;
  std::string unit;
  while (status >> key) {
    if (key == "VmSwap:") {
      status >> kib >> unit;
      return kib * 1024ULL;
    }
    status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  return 0;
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

  bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      SetError(error, HipError("hipMalloc MiniMax H3 denoiser", status));
      return false;
    }
    bytes_ = bytes;
    return true;
  }

  void Reset() noexcept {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
    }
    bytes_ = 0;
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
};

bool HasShape(const TensorDescriptor& descriptor, DType dtype,
              std::initializer_list<std::uint64_t> shape) {
  const bool dtype_ok =
      descriptor.dtype == dtype ||
      (dtype == DType::kBFloat16 && (descriptor.dtype == DType::kFloat16 ||
                                     descriptor.dtype == DType::kInt8 ||
                                     descriptor.dtype == DType::kFloat8E4M3)) ||
      (dtype == DType::kFloat32 && (descriptor.dtype == DType::kBFloat16 ||
                                    descriptor.dtype == DType::kFloat16));
  return dtype_ok && descriptor.shape ==
                         std::vector<std::uint64_t>(shape.begin(), shape.end());
}

const TensorDescriptor* RequireTensor(
    const ModelInventory& inventory, std::string_view name, DType dtype,
    std::initializer_list<std::uint64_t> shape, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error,
             "MiniMax H3 denoiser tensor is missing: " + std::string(name));
    return nullptr;
  }
  if (!HasShape(*descriptor, dtype, shape)) {
    SetError(error, "MiniMax H3 denoiser tensor contract differs: " +
                        std::string(name));
    return nullptr;
  }
  return descriptor;
}

__device__ __forceinline__ std::uint16_t DenFloatToBf16(float value) {
  const std::uint32_t bits = __float_as_uint(value);
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    return static_cast<std::uint16_t>((bits | 0x0040U) >> 16U);
  }
  const std::uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

__device__ __forceinline__ float DenBf16ToFloat(std::uint16_t bits) {
  return __uint_as_float(static_cast<std::uint32_t>(bits) << 16U);
}

constexpr std::uint32_t kTeaCacheSampleCount = 4096U;

__global__ void TeaCacheSnapshotKernel(const std::uint16_t* hidden,
                                       std::uint16_t* prev_sample,
                                       std::size_t elements) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= kTeaCacheSampleCount || elements == 0U)
    return;
  const std::size_t stride =
      std::max<std::size_t>(1U, elements / kTeaCacheSampleCount);
  const std::size_t pos = std::min<std::size_t>(
      static_cast<std::size_t>(idx) * stride, elements - 1U);
  prev_sample[idx] = hidden[pos];
}

__global__ void TeaCacheSampleDeltaKernel(const std::uint16_t* hidden,
                                          std::uint16_t* prev_sample,
                                          float* metrics,
                                          std::size_t elements) {
  __shared__ float shared_diff[256];
  __shared__ float shared_ref[256];
  const std::uint32_t tid = threadIdx.x;
  float diff = 0.0F;
  float ref = 0.0F;
  const std::size_t stride =
      std::max<std::size_t>(1U, elements / kTeaCacheSampleCount);
  for (std::uint32_t idx = tid; idx < kTeaCacheSampleCount; idx += 256U) {
    const std::size_t pos = std::min<std::size_t>(
        static_cast<std::size_t>(idx) * stride, elements - 1U);
    const float c = DenBf16ToFloat(hidden[pos]);
    const float p = DenBf16ToFloat(prev_sample[idx]);
    diff += fabsf(c - p);
    ref += fabsf(p);
    prev_sample[idx] = hidden[pos];
  }
  shared_diff[tid] = diff;
  shared_ref[tid] = ref;
  __syncthreads();
  for (std::uint32_t s = 128U; s > 0U; s >>= 1U) {
    if (tid < s) {
      shared_diff[tid] += shared_diff[tid + s];
      shared_ref[tid] += shared_ref[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0U) {
    metrics[0] = shared_diff[0];
    metrics[1] = shared_ref[0];
  }
}

__global__ void TeaCacheSubBf16Kernel(const std::uint16_t* after49,
                                      std::uint16_t* residual_in_out,
                                      std::size_t elements) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < elements) {
    residual_in_out[idx] = DenFloatToBf16(DenBf16ToFloat(after49[idx]) -
                                          DenBf16ToFloat(residual_in_out[idx]));
  }
}

__global__ void TeaCacheAddBf16Kernel(std::uint16_t* hidden_in_out,
                                      const std::uint16_t* residual,
                                      std::size_t elements) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < elements) {
    hidden_in_out[idx] = DenFloatToBf16(DenBf16ToFloat(hidden_in_out[idx]) +
                                        DenBf16ToFloat(residual[idx]));
  }
}

__device__ __forceinline__ float DenDecodeFp8E4M3(std::uint8_t bits) {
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

__global__ void DenDequantInt8ToBf16Kernel(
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
    dst[dst_i] = DenFloatToBf16(static_cast<float>(src[i]) * s);
  }
}

__global__ void DenDequantFp8ToBf16Kernel(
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
    dst[dst_i] = DenFloatToBf16(DenDecodeFp8E4M3(src[i]) * s);
  }
}

bool UploadTensorBytes(const ModelInventory& inventory,
                       const TensorDescriptor& descriptor, int device,
                       hipStream_t stream, void* staging,
                       std::size_t staging_bytes,
                       const CancellationToken* cancellation, void* upload_dst,
                       std::size_t bytes, std::string* error) {
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 shard " + path.string() + ": " +
                        open_error);
    return false;
  }
  std::size_t copied = 0;
  bool success = true;
  while (copied < bytes) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 tensor load cancelled");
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
                 "short read loading MiniMax H3 tensor " + descriptor.name);
        success = false;
        break;
      }
      read_bytes += static_cast<std::size_t>(result);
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
      SetError(error, HipError("copy MiniMax H3 tensor", status));
      success = false;
      break;
    }
    copied += chunk;
  }
  platform::CloseFile(file);
  return success;
}

void LoadTensorScale(const ModelInventory& inventory,
                     const TensorDescriptor& descriptor, std::size_t rows,
                     hipStream_t stream, DeviceBuffer* scale_dev,
                     std::size_t* scale_count, std::string* error) {
  *scale_count = 0;
  if (!descriptor.name.ends_with(".weight")) {
    return;
  }
  const std::string base =
      descriptor.name.substr(0, descriptor.name.size() - 7U);
  const TensorDescriptor* scale_desc =
      inventory.FindTensor(base + "._weight_scale");
  if (scale_desc == nullptr) {
    scale_desc = inventory.FindTensor(base + ".weight_scale");
  }
  if (scale_desc == nullptr || scale_desc->dtype != DType::kFloat32 ||
      scale_desc->payload_bytes < 4U) {
    return;
  }
  const std::size_t sc =
      static_cast<std::size_t>(scale_desc->payload_bytes / 4U);
  if (sc != 1U && sc != rows) {
    return;
  }
  std::vector<float> host_scale(sc);
  const std::filesystem::path spath =
      inventory.model_root() / scale_desc->shard;
  const platform::PlatformFile sfile = platform::OpenReadFile(spath, nullptr);
  if (!platform::FileValid(sfile)) {
    return;
  }
  std::size_t sread = 0;
  while (sread < scale_desc->payload_bytes) {
    const std::size_t r = platform::ReadFileAt(
        sfile, reinterpret_cast<std::byte*>(host_scale.data()) + sread,
        scale_desc->payload_bytes - sread, scale_desc->file_offset + sread);
    if (r == 0) {
      break;
    }
    sread += r;
  }
  platform::CloseFile(sfile);
  if (sread == scale_desc->payload_bytes &&
      scale_dev->Allocate(scale_desc->payload_bytes, error) &&
      hipMemcpyAsync(scale_dev->data(), host_scale.data(),
                     scale_desc->payload_bytes, hipMemcpyHostToDevice,
                     stream) == hipSuccess) {
    *scale_count = sc;
  }
}

bool LoadTensor(const ModelInventory& inventory,
                const TensorDescriptor& descriptor, int device,
                hipStream_t stream, void* staging, std::size_t staging_bytes,
                const CancellationToken* cancellation, DeviceBuffer* output,
                std::string* error) {
  const bool quantized = descriptor.dtype == DType::kInt8 ||
                         descriptor.dtype == DType::kFloat8E4M3;
  const bool is_f16 = descriptor.dtype == DType::kFloat16;
  if (descriptor.payload_bytes > std::numeric_limits<std::size_t>::max()) {
    SetError(error, "MiniMax H3 tensor exceeds addressable memory");
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(descriptor.payload_bytes);
  DeviceBuffer raw_buffer;
  if (quantized) {
    if (!raw_buffer.Allocate(bytes, error) ||
        !output->Allocate(bytes * 2U, error)) {
      return false;
    }
  } else if (is_f16) {
    if (!raw_buffer.Allocate(bytes, error) || !output->Allocate(bytes, error)) {
      return false;
    }
  } else if (!output->Allocate(bytes, error)) {
    return false;
  }
  void* upload_dst = (quantized || is_f16) ? raw_buffer.data() : output->data();
  if (!UploadTensorBytes(inventory, descriptor, device, stream, staging,
                         staging_bytes, cancellation, upload_dst, bytes,
                         error)) {
    output->Reset();
    return false;
  }
  if (is_f16) {
    dit_ops::LaunchF16ToBf16(raw_buffer.As<std::uint16_t>(),
                             output->As<std::uint16_t>(),
                             bytes / sizeof(std::uint16_t), stream);
    const hipError_t launch_status = hipGetLastError();
    if (launch_status != hipSuccess) {
      SetError(error,
               HipError("launch F16->BF16 MiniMax H3 tensor", launch_status));
      output->Reset();
      return false;
    }
    const hipError_t sync_status = hipStreamSynchronize(stream);
    if (sync_status != hipSuccess) {
      SetError(error, HipError("F16->BF16 MiniMax H3 tensor", sync_status));
      output->Reset();
      return false;
    }
    return true;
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
    LoadTensorScale(inventory, descriptor, rows, stream, &scale_dev,
                    &scale_count, error);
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
        output->Reset();
        return false;
      }
      if (*convrot_gs > 0U) {
        LaunchDequantInt8ConvrotToBf16(raw_buffer.As<std::int8_t>(), scale_ptr,
                                       output->As<std::uint16_t>(), rows, cols,
                                       scale_count, *convrot_gs, repack_qkv,
                                       stream);
      } else {
        DenDequantInt8ToBf16Kernel<<<blocks, threads, 0, stream>>>(
            raw_buffer.As<std::int8_t>(), scale_ptr,
            output->As<std::uint16_t>(), bytes, cols, scale_count, repack_qkv);
      }
    } else {
      DenDequantFp8ToBf16Kernel<<<blocks, threads, 0, stream>>>(
          raw_buffer.As<std::uint8_t>(), scale_ptr, output->As<std::uint16_t>(),
          bytes, cols, scale_count, repack_qkv);
    }
    const hipError_t launch_status = hipGetLastError();
    if (launch_status != hipSuccess) {
      SetError(error,
               HipError("launch dequantize MiniMax H3 tensor", launch_status));
      output->Reset();
      return false;
    }
    const hipError_t sync_status = hipStreamSynchronize(stream);
    if (sync_status != hipSuccess) {
      SetError(error, HipError("dequantize MiniMax H3 tensor", sync_status));
      output->Reset();
      return false;
    }
  } else if (descriptor.dtype == DType::kBFloat16 &&
             inventory.has_planar_qkv() &&
             descriptor.name.ends_with("attn.qkv_proj.weight") &&
             descriptor.shape.size() == 2U && descriptor.shape[0] == 21504U &&
             descriptor.shape[1] != 0U) {
    DeviceBuffer repacked;
    if (!repacked.Allocate(bytes, error)) {
      output->Reset();
      return false;
    }
    dit_ops::LaunchRepackPlanarQkvBf16(
        output->As<std::uint16_t>(), repacked.As<std::uint16_t>(),
        static_cast<std::size_t>(descriptor.shape[0]),
        static_cast<std::size_t>(descriptor.shape[1]), stream);
    const hipError_t launch_status = hipGetLastError();
    if (launch_status != hipSuccess) {
      SetError(error,
               HipError("launch repack MiniMax H3 QKV tensor", launch_status));
      output->Reset();
      return false;
    }
    const hipError_t sync_status = hipStreamSynchronize(stream);
    if (sync_status != hipSuccess) {
      SetError(error, HipError("repack MiniMax H3 QKV tensor", sync_status));
      output->Reset();
      return false;
    }
    *output = std::move(repacked);
  }
  return true;
}

bool LoadTensorAsF32(const ModelInventory& inventory,
                     const TensorDescriptor& descriptor, int device,
                     hipStream_t stream, void* staging,
                     std::size_t staging_bytes,
                     const CancellationToken* cancellation,
                     DeviceBuffer* output, std::string* error) {
  if (descriptor.payload_bytes > std::numeric_limits<std::size_t>::max()) {
    SetError(error, "MiniMax H3 F32 tensor exceeds addressable memory");
    return false;
  }
  const std::size_t bytes = static_cast<std::size_t>(descriptor.payload_bytes);
  if (descriptor.dtype == DType::kFloat32) {
    if (!output->Allocate(bytes, error)) {
      return false;
    }
    if (!UploadTensorBytes(inventory, descriptor, device, stream, staging,
                           staging_bytes, cancellation, output->data(), bytes,
                           error)) {
      output->Reset();
      return false;
    }
    return true;
  }
  const std::size_t elem_size = DTypeSize(descriptor.dtype);
  if (elem_size == 0U) {
    SetError(error, "unsupported MiniMax H3 F32 conversion dtype");
    return false;
  }
  const std::size_t elements = bytes / elem_size;
  DeviceBuffer raw_buffer;
  if (!raw_buffer.Allocate(bytes, error) ||
      !output->Allocate(elements * sizeof(float), error)) {
    return false;
  }
  if (!UploadTensorBytes(inventory, descriptor, device, stream, staging,
                         staging_bytes, cancellation, raw_buffer.data(), bytes,
                         error)) {
    output->Reset();
    return false;
  }
  if (descriptor.dtype == DType::kBFloat16) {
    dit_ops::LaunchBf16ToF32(raw_buffer.As<std::uint16_t>(),
                             output->As<float>(), elements, stream);
  } else if (descriptor.dtype == DType::kFloat16) {
    dit_ops::LaunchF16ToF32(raw_buffer.As<std::uint16_t>(), output->As<float>(),
                            elements, stream);
  } else if (descriptor.dtype == DType::kInt8 ||
             descriptor.dtype == DType::kFloat8E4M3) {
    DeviceBuffer scale_dev;
    std::size_t scale_count = 0;
    const std::size_t cols = descriptor.shape.size() == 2
                                 ? static_cast<std::size_t>(descriptor.shape[1])
                                 : elements;
    const std::size_t rows = descriptor.shape.size() == 2
                                 ? static_cast<std::size_t>(descriptor.shape[0])
                                 : 1U;
    LoadTensorScale(inventory, descriptor, rows, stream, &scale_dev,
                    &scale_count, error);
    const float* scale_ptr =
        scale_count != 0U ? scale_dev.As<float>() : nullptr;
    if (descriptor.dtype == DType::kInt8) {
      dit_ops::LaunchDequantInt8ToF32(raw_buffer.As<std::int8_t>(), scale_ptr,
                                      output->As<float>(), elements, cols,
                                      scale_count, stream);
    } else {
      dit_ops::LaunchDequantFp8ToF32(raw_buffer.As<std::uint8_t>(), scale_ptr,
                                     output->As<float>(), elements, cols,
                                     scale_count, stream);
    }
  } else {
    SetError(error, "unsupported MiniMax H3 F32 tensor dtype: " +
                        std::string(ToString(descriptor.dtype)));
    output->Reset();
    return false;
  }
  const hipError_t launch_status = hipGetLastError();
  if (launch_status != hipSuccess) {
    SetError(error, HipError("launch widen MiniMax H3 tensor", launch_status));
    output->Reset();
    return false;
  }
  const hipError_t sync_status = hipStreamSynchronize(stream);
  if (sync_status != hipSuccess) {
    SetError(error, HipError("widen MiniMax H3 tensor", sync_status));
    output->Reset();
    return false;
  }
  return true;
}

bool ReadTensorHost(const ModelInventory& inventory,
                    const TensorDescriptor& descriptor, void* output,
                    std::size_t bytes, std::string* error) {
  if (bytes != descriptor.payload_bytes) {
    SetError(error, "invalid MiniMax H3 host tensor read size");
    return false;
  }
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 shard " + path.string() + ": " +
                        open_error);
    return false;
  }
  std::size_t completed = 0;
  while (completed < bytes) {
    const std::size_t result = platform::ReadFileAt(
        file, static_cast<std::byte*>(output) + completed, bytes - completed,
        descriptor.file_offset + completed);
    if (result == 0) {
      platform::CloseFile(file);
      SetError(error,
               "short host read loading MiniMax H3 tensor " + descriptor.name);
      return false;
    }
    completed += static_cast<std::size_t>(result);
  }
  platform::CloseFile(file);
  return true;
}

bool CheckLaunch(std::string_view operation, std::string* error) {
  const hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, HipError(operation, status));
  return false;
}

class Bf16Gemm {
private:
  struct Plan {
    std::size_t batch{0};
    std::size_t rows{0};
    std::size_t columns{0};
    bool selected{false};
  };

public:
  Bf16Gemm() {
    (void)EnsureHandle();
    plans_.reserve(8);
  }
  ~Bf16Gemm() { Reset(); }
  void Reset() noexcept {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
      handle_ = nullptr;
    }
    plans_.clear();
  }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  bool Select(const std::uint16_t* weight, const std::uint16_t* input,
              std::uint16_t* output, DeviceBuffer* reference,
              DeviceBuffer* first_mismatch, std::size_t batch, std::size_t rows,
              std::size_t columns, hipStream_t stream, std::string* error) {
    if (!Prepare(batch, rows, columns, error) ||
        !reference->Allocate(batch * rows * sizeof(std::uint16_t), error) ||
        !first_mismatch->Allocate(sizeof(unsigned long long), error) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot prepare MiniMax H3 deterministic BF16 GEMM");
      return false;
    }
    if (Execute(weight, input, output, batch, rows, columns) !=
        rocblas_status_success) {
      // Solution indices belong to a rocBLAS database, not to a matrix
      // shape. Validate the current library's default when that database
      // no longer contains the pinned index (as the DiT GEMM does).
      solution_index_ = 0;
      if (Execute(weight, input, output, batch, rows, columns) !=
          rocblas_status_success) {
        SetError(error,
                 "pinned gfx1151 MiniMax H3 BF16 GEMM solution is unavailable");
        return false;
      }
    }
    hipError_t status =
        hipMemcpyAsync(reference->data(), output, reference->bytes(),
                       hipMemcpyDeviceToDevice, stream);
    if (status == hipSuccess && Execute(weight, input, output, batch, rows,
                                        columns) != rocblas_status_success) {
      status = hipErrorUnknown;
    }
    if (status == hipSuccess) {
      status = hipMemsetAsync(first_mismatch->data(), 0xFF,
                              first_mismatch->bytes(), stream);
    }
    if (status == hipSuccess) {
      dit_ops::LaunchFirstMismatch(
          reference->As<std::uint16_t>(), output, batch * rows,
          first_mismatch->As<unsigned long long>(), stream);
      status = hipPeekAtLastError();
    }
    unsigned long long mismatch = 0;
    if (status == hipSuccess) {
      status = hipMemcpyAsync(&mismatch, first_mismatch->data(),
                              sizeof(mismatch), hipMemcpyDeviceToHost, stream);
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    reference->Reset();
    first_mismatch->Reset();
    if (status != hipSuccess) {
      SetError(error, HipError("validate MiniMax H3 BF16 GEMM", status));
      return false;
    }
    if (mismatch != std::numeric_limits<unsigned long long>::max()) {
      SetError(error, "MiniMax H3 BF16 GEMM is not byte deterministic");
      return false;
    }
    Find(batch, rows, columns)->selected = true;
    return true;
  }

  bool Run(const std::uint16_t* weight, const std::uint16_t* input,
           std::uint16_t* output, std::size_t batch, std::size_t rows,
           std::size_t columns, hipStream_t stream, std::string* error) {
    Plan* plan = Find(batch, rows, columns);
    if (plan == nullptr || !plan->selected ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "MiniMax H3 BF16 GEMM plan is not selected");
      return false;
    }
    const rocblas_status status =
        Execute(weight, input, output, batch, rows, columns);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 BF16 GEMM dispatch failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  bool EnsureHandle() noexcept {
    if (handle_ != nullptr) {
      return true;
    }
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return false;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
    solution_index_ = kGfx1151RocblasBf16Solution;
    return true;
  }

  bool Prepare(std::size_t batch, std::size_t rows, std::size_t columns,
               std::string* error) {
    if (!EnsureHandle() || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max())) {
      SetError(error, "invalid MiniMax H3 BF16 GEMM dimensions");
      return false;
    }
    if (Find(batch, rows, columns) == nullptr) {
      plans_.push_back({batch, rows, columns, false});
    }
    return true;
  }

  Plan* Find(std::size_t batch, std::size_t rows, std::size_t columns) {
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
                         std::size_t columns) const {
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
        solution_index_, 0);
  }

  rocblas_handle handle_{nullptr};
  std::vector<Plan> plans_;
  rocblas_int solution_index_{kGfx1151RocblasBf16Solution};
};

class F32Gemm {
public:
  F32Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
  }
  ~F32Gemm() {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
    }
  }
  F32Gemm(const F32Gemm&) = delete;
  F32Gemm& operator=(const F32Gemm&) = delete;

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    std::size_t bytes = 0;
    if (handle_ != nullptr)
      (void)rocblas_get_device_memory_size(handle_, &bytes);
    return bytes;
  }

  bool Run(const float* weight, const float* input, float* output,
           std::size_t batch, std::size_t rows, std::size_t columns,
           hipStream_t stream, std::string* error, float alpha = 1.0F,
           float beta = 0.0F) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "invalid MiniMax H3 F32 projection GEMM");
      return false;
    }
    const rocblas_status status = rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(columns), &beta,
        output, rocblas_datatype_f32_r, static_cast<rocblas_int>(rows), output,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(rows),
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 F32 projection GEMM failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  rocblas_handle handle_{nullptr};
};

bool HasDenseAdalnLora(const DitLoras* loras) {
  if (loras == nullptr) {
    return false;
  }
  for (const auto& [target, terms] : loras->terms) {
    if (!target.ends_with("adaln_proj.linear.weight")) {
      continue;
    }
    for (const auto& term : terms) {
      if (term.patch != nullptr &&
          term.patch->cols == static_cast<int>(kTimeOutputWidth)) {
        return true;
      }
    }
  }
  return false;
}

bool TryLoadSiblingTimeEmbedder(const ModelInventory& inventory,
                                hipStream_t stream, DeviceBuffer* in_weight,
                                DeviceBuffer* in_bias, DeviceBuffer* out_weight,
                                DeviceBuffer* out_bias, std::string* error) {
  const std::filesystem::path tx_dir =
      inventory.model_root() / inventory.variant_dir() / "transformer";
  const std::array<std::filesystem::path, 2> candidates = {
      tx_dir / "time_embedder.safetensors",
      tx_dir / "model.safetensors",
  };
  struct Spec {
    const char* name;
    std::vector<std::uint64_t> shape;
    DeviceBuffer* target;
  };
  const std::array<Spec, 4> specs = {{
      {"time_embedder.proj_in.weight",
       {kTimeHiddenWidth, kTimeInputWidth},
       in_weight},
      {"time_embedder.proj_in.bias", {kTimeHiddenWidth}, in_bias},
      {"time_embedder.proj_out.weight",
       {kTimeOutputWidth, kTimeHiddenWidth},
       out_weight},
      {"time_embedder.proj_out.bias", {kTimeOutputWidth}, out_bias},
  }};
  for (const auto& path : candidates) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
      continue;
    }
    const platform::PlatformFile file = platform::OpenReadFile(path, nullptr);
    if (!platform::FileValid(file)) {
      continue;
    }
    const auto file_size = platform::FileSizeBytes(file);
    std::uint64_t header_len = 0;
    bool ok = file_size.has_value() && *file_size >= 8U;
    if (ok) {
      std::array<std::byte, 8> len_buf{};
      std::size_t r = 0;
      while (r < 8U) {
        const std::size_t n =
            platform::ReadFileAt(file, len_buf.data() + r, 8U - r, r);
        if (n == 0U)
          break;
        r += n;
      }
      ok = r == 8U;
      if (ok) {
        std::memcpy(&header_len, len_buf.data(), 8U);
        ok = header_len > 0U && header_len <= (64U << 20U) &&
             header_len <= *file_size - 8U;
      }
    }
    std::string header_str;
    if (ok) {
      header_str.resize(static_cast<std::size_t>(header_len));
      std::size_t r = 0;
      while (r < header_str.size()) {
        const std::size_t n = platform::ReadFileAt(
            file, header_str.data() + r, header_str.size() - r, 8U + r);
        if (n == 0U)
          break;
        r += n;
      }
      ok = r == header_str.size();
    }
    if (!ok) {
      platform::CloseFile(file);
      continue;
    }
    try {
      const json::Value root = json::Parse(header_str);
      const std::uint64_t payload_offset = 8U + header_len;
      bool all_present = true;
      for (const Spec& spec : specs) {
        const json::Value* entry = root.Find(spec.name);
        if (entry == nullptr || !entry->IsObject()) {
          all_present = false;
          break;
        }
        const json::Value* dt = entry->Find("dtype");
        const json::Value* sh = entry->Find("shape");
        const json::Value* off = entry->Find("data_offsets");
        if (dt == nullptr || !dt->IsString() || dt->AsString() != "F32" ||
            sh == nullptr || !sh->IsArray() || off == nullptr ||
            !off->IsArray() || off->AsArray().size() != 2U) {
          all_present = false;
          break;
        }
        std::vector<std::uint64_t> actual_shape;
        std::uint64_t elems = 1U;
        for (const auto& dim : sh->AsArray()) {
          actual_shape.push_back(dim.AsUint64());
          elems *= dim.AsUint64();
        }
        const std::uint64_t b0 = off->AsArray()[0].AsUint64();
        const std::uint64_t b1 = off->AsArray()[1].AsUint64();
        if (actual_shape != spec.shape || b1 <= b0 ||
            b1 - b0 != elems * sizeof(float) ||
            payload_offset + b1 > *file_size) {
          all_present = false;
          break;
        }
      }
      if (!all_present) {
        platform::CloseFile(file);
        continue;
      }
      for (const Spec& spec : specs) {
        const auto& off = root.Find(spec.name)->Find("data_offsets")->AsArray();
        const std::uint64_t b0 = off[0].AsUint64();
        const std::size_t bytes =
            static_cast<std::size_t>(off[1].AsUint64() - b0);
        std::vector<std::byte> host(bytes);
        std::size_t r = 0;
        while (r < bytes) {
          const std::size_t n = platform::ReadFileAt(
              file, host.data() + r, bytes - r, payload_offset + b0 + r);
          if (n == 0U)
            break;
          r += n;
        }
        if (r != bytes || !spec.target->Allocate(bytes, error) ||
            hipMemcpyAsync(spec.target->data(), host.data(), bytes,
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
          platform::CloseFile(file);
          for (const Spec& s : specs)
            s.target->Reset();
          if (error != nullptr && error->empty()) {
            SetError(error, "failed loading sibling MiniMax H3 time_embedder");
          }
          return false;
        }
      }
      platform::CloseFile(file);
      if (hipStreamSynchronize(stream) != hipSuccess) {
        for (const Spec& s : specs)
          s.target->Reset();
        SetError(error,
                 "failed synchronizing sibling MiniMax H3 time_embedder");
        return false;
      }
      return true;
    } catch (const std::exception&) {
      platform::CloseFile(file);
      continue;
    }
  }
  return false;
}

std::vector<float> BuildSinusoidalTimestepFeatures(
    std::span<const float> times) {
  std::vector<float> features(times.size() * kTimeInputWidth);
  for (std::size_t row = 0; row < times.size(); ++row) {
    for (std::size_t index = 0; index < kTimeInputWidth / 2U; ++index) {
      const float frequency =
          std::exp(-std::log(10000.0F) * static_cast<float>(index) /
                   static_cast<float>(kTimeInputWidth / 2U));
      const float angle = times[row] * frequency;
      features[row * kTimeInputWidth + index] = std::cos(angle);
      features[row * kTimeInputWidth + kTimeInputWidth / 2U + index] =
          std::sin(angle);
    }
  }
  return features;
}

bool SolveLinearSystemF64(std::size_t n, std::vector<double>& a,
                          std::vector<double>& b, std::size_t rhs_cols) {
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t r = col + 1U; r < n; ++r) {
      const double candidate = std::abs(a[r * n + col]);
      if (candidate > best) {
        best = candidate;
        pivot = r;
      }
    }
    if (!(best > 1.0e-12)) {
      return false;
    }
    if (pivot != col) {
      for (std::size_t k = col; k < n; ++k) {
        std::swap(a[col * n + k], a[pivot * n + k]);
      }
      for (std::size_t j = 0; j < rhs_cols; ++j) {
        std::swap(b[col * rhs_cols + j], b[pivot * rhs_cols + j]);
      }
    }
    const double inv_diag = 1.0 / a[col * n + col];
    for (std::size_t k = col; k < n; ++k) {
      a[col * n + k] *= inv_diag;
    }
    for (std::size_t j = 0; j < rhs_cols; ++j) {
      b[col * rhs_cols + j] *= inv_diag;
    }
    for (std::size_t r = 0; r < n; ++r) {
      if (r == col) {
        continue;
      }
      const double factor = a[r * n + col];
      if (factor == 0.0) {
        continue;
      }
      for (std::size_t k = col; k < n; ++k) {
        a[r * n + k] -= factor * a[col * n + k];
      }
      for (std::size_t j = 0; j < rhs_cols; ++j) {
        b[r * rhs_cols + j] -= factor * b[col * rhs_cols + j];
      }
    }
  }
  return true;
}

bool HipCopyAsync(void* destination, const void* source, std::size_t bytes,
                  hipMemcpyKind kind, hipStream_t stream,
                  std::string_view context, std::string* error) {
  const hipError_t status =
      hipMemcpyAsync(destination, source, bytes, kind, stream);
  if (status != hipSuccess) {
    SetError(error, HipError(context, status));
    return false;
  }
  return true;
}

bool RunTimeEmbedderMlpHost(std::span<const float> times,
                            const DeviceBuffer& in_w, const DeviceBuffer& in_b,
                            const DeviceBuffer& out_w,
                            const DeviceBuffer& out_b, hipStream_t stream,
                            std::vector<float>* out_host, std::string* error) {
  const std::size_t rows = times.size();
  const std::vector<float> features = BuildSinusoidalTimestepFeatures(times);
  DeviceBuffer d_in;
  DeviceBuffer d_hidden;
  DeviceBuffer d_act;
  DeviceBuffer d_proj;
  if (!d_in.Allocate(features.size() * sizeof(float), error) ||
      !d_hidden.Allocate(rows * kTimeHiddenWidth * sizeof(float), error) ||
      !d_act.Allocate(d_hidden.bytes(), error) ||
      !d_proj.Allocate(rows * kTimeOutputWidth * sizeof(float), error) ||
      !HipCopyAsync(d_in.data(), features.data(), d_in.bytes(),
                    hipMemcpyHostToDevice, stream, "copy H3 timestep features",
                    error)) {
    return false;
  }
  dit_ops::LaunchF32Projection(d_in.As<float>(), in_w.As<float>(),
                               in_b.As<float>(), d_hidden.As<float>(), rows,
                               kTimeInputWidth, kTimeHiddenWidth, stream);
  dit_ops::LaunchSiluF32(d_hidden.As<float>(), d_act.As<float>(),
                         rows * kTimeHiddenWidth, stream);
  dit_ops::LaunchF32Projection(d_act.As<float>(), out_w.As<float>(),
                               out_b.As<float>(), d_proj.As<float>(), rows,
                               kTimeHiddenWidth, kTimeOutputWidth, stream);
  if (!CheckLaunch("H3 timestep embedder MLP", error)) {
    return false;
  }
  out_host->resize(rows * kTimeOutputWidth);
  if (!HipCopyAsync(out_host->data(), d_proj.data(), d_proj.bytes(),
                    hipMemcpyDeviceToHost, stream,
                    "read H3 timestep embedder MLP", error)) {
    return false;
  }
  const hipError_t status = hipStreamSynchronize(stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize H3 timestep embedder MLP", status));
    return false;
  }
  return true;
}

bool ApplyFloat32Loras(const TensorDescriptor& desc, DeviceBuffer* buffer,
                       const DitLoras* loras, hipStream_t stream,
                       std::string* error);

bool ApplyTimeEmbedderLoras(std::string_view prefix, DeviceBuffer* in_w,
                            DeviceBuffer* out_w, const DitLoras* loras,
                            hipStream_t stream, std::string* error) {
  if (loras == nullptr) {
    return true;
  }
  TensorDescriptor in_desc;
  in_desc.name = std::string(prefix) + ".proj_in.weight";
  in_desc.dtype = DType::kFloat32;
  in_desc.shape = {kTimeHiddenWidth, kTimeInputWidth};
  TensorDescriptor out_desc;
  out_desc.name = std::string(prefix) + ".proj_out.weight";
  out_desc.dtype = DType::kFloat32;
  out_desc.shape = {kTimeOutputWidth, kTimeHiddenWidth};
  return ApplyFloat32Loras(in_desc, in_w, loras, stream, error) &&
         ApplyFloat32Loras(out_desc, out_w, loras, stream, error);
}

bool ComputeTwoTimeActivatedHost(
    std::span<const float> row_t, std::span<const float> row_r, float gate,
    const DeviceBuffer& orig_in_w, const DeviceBuffer& orig_in_b,
    const DeviceBuffer& orig_out_w, const DeviceBuffer& orig_out_b,
    const DitLoras* loras, hipStream_t stream, std::vector<float>* out_act,
    std::string* error) {
  if (row_t.size() != row_r.size() || row_t.empty()) {
    SetError(error, "invalid HyperFlow two-time row arrays");
    return false;
  }
  DeviceBuffer base_in_w;
  DeviceBuffer base_out_w;
  DeviceBuffer end_in_w;
  DeviceBuffer end_out_w;
  if (!base_in_w.Allocate(orig_in_w.bytes(), error) ||
      !base_out_w.Allocate(orig_out_w.bytes(), error) ||
      !end_in_w.Allocate(orig_in_w.bytes(), error) ||
      !end_out_w.Allocate(orig_out_w.bytes(), error) ||
      !HipCopyAsync(base_in_w.data(), orig_in_w.data(), orig_in_w.bytes(),
                    hipMemcpyDeviceToDevice, stream,
                    "clone base time_embedder in", error) ||
      !HipCopyAsync(base_out_w.data(), orig_out_w.data(), orig_out_w.bytes(),
                    hipMemcpyDeviceToDevice, stream,
                    "clone base time_embedder out", error) ||
      !HipCopyAsync(end_in_w.data(), orig_in_w.data(), orig_in_w.bytes(),
                    hipMemcpyDeviceToDevice, stream,
                    "clone endpoint time_embedder in", error) ||
      !HipCopyAsync(end_out_w.data(), orig_out_w.data(), orig_out_w.bytes(),
                    hipMemcpyDeviceToDevice, stream,
                    "clone endpoint time_embedder out", error)) {
    return false;
  }
  if (!ApplyTimeEmbedderLoras("time_embedder", &base_in_w, &base_out_w, loras,
                              stream, error) ||
      !ApplyTimeEmbedderLoras("endpoint_time_embedder", &end_in_w, &end_out_w,
                              loras, stream, error)) {
    return false;
  }
  std::vector<float> t_emb;
  std::vector<float> r_emb;
  if (!RunTimeEmbedderMlpHost(row_t, base_in_w, orig_in_b, base_out_w,
                              orig_out_b, stream, &t_emb, error) ||
      !RunTimeEmbedderMlpHost(row_r, end_in_w, orig_in_b, end_out_w, orig_out_b,
                              stream, &r_emb, error)) {
    return false;
  }
  out_act->resize(t_emb.size());
  for (std::size_t i = 0; i < t_emb.size(); ++i) {
    const float blended = t_emb[i] + gate * (r_emb[i] - t_emb[i]);
    (*out_act)[i] = blended / (1.0F + std::exp(-blended));
  }
  return true;
}

struct RefinerWeights {
  DeviceBuffer norm1;
  DeviceBuffer norm2;
  DeviceBuffer qkv;
  DeviceBuffer query_norm;
  DeviceBuffer key_norm;
  DeviceBuffer output;
  DeviceBuffer fc1;
  DeviceBuffer fc2;
};

bool LoadRefinerBlock(const ModelInventory& inventory, std::size_t block,
                      int device, hipStream_t stream, void* staging,
                      const DitLoras* loras,
                      const CancellationToken* cancellation,
                      RefinerWeights* weights, std::uint64_t* loaded_bytes,
                      std::string* error) {
  const std::string prefix =
      "token_refiner.blocks." + std::to_string(block) + ".";
  const std::array<const TensorDescriptor*, 8> tensors = {
      RequireTensor(inventory, prefix + "norm1.weight", DType::kBFloat16,
                    {kDitHiddenSize}, error),
      RequireTensor(inventory, prefix + "norm2.weight", DType::kBFloat16,
                    {kDitHiddenSize}, error),
      RequireTensor(inventory, prefix + "attn.qkv_proj.weight",
                    DType::kBFloat16, {kDitAttentionWidth * 3U, kDitHiddenSize},
                    error),
      RequireTensor(inventory, prefix + "attn.q_norm.weight", DType::kBFloat16,
                    {kDitHeadDimension}, error),
      RequireTensor(inventory, prefix + "attn.k_norm.weight", DType::kBFloat16,
                    {kDitHeadDimension}, error),
      RequireTensor(inventory, prefix + "attn.out_proj.weight",
                    DType::kBFloat16, {kDitHiddenSize, kDitAttentionWidth},
                    error),
      RequireTensor(inventory, prefix + "mlp.fc1.weight", DType::kBFloat16,
                    {kDitFeedForwardSize * 2U, kDitHiddenSize}, error),
      RequireTensor(inventory, prefix + "mlp.fc2.weight", DType::kBFloat16,
                    {kDitHiddenSize, kDitFeedForwardSize}, error),
  };
  if (std::ranges::any_of(tensors, [](const TensorDescriptor* value) {
        return value == nullptr;
      })) {
    return false;
  }
  const std::array<DeviceBuffer*, 8> buffers = {
      &weights->norm1,    &weights->norm2,  &weights->qkv, &weights->query_norm,
      &weights->key_norm, &weights->output, &weights->fc1, &weights->fc2,
  };
  for (std::size_t index = 0; index < tensors.size(); ++index) {
    if (!LoadTensor(inventory, *tensors[index], device, stream, staging,
                    kWeightStagingBytes, cancellation, buffers[index], error)) {
      return false;
    }
    if (loras != nullptr && tensors[index]->shape.size() == 2U &&
        !ApplyBf16WeightLoras(*tensors[index],
                              buffers[index]->As<std::uint16_t>(), loras,
                              stream, error, inventory.has_planar_qkv())) {
      return false;
    }
    *loaded_bytes += tensors[index]->payload_bytes;
  }
  return true;
}

bool ApplyFloat32Loras(const TensorDescriptor& desc, DeviceBuffer* buffer,
                       const DitLoras* loras, hipStream_t stream,
                       std::string* error) {
  if (loras == nullptr || desc.shape.size() != 2U) {
    return true;
  }
  const auto it = loras->terms.find(desc.name);
  const auto lit = loras->lokr_terms.find(desc.name);
  const bool has_lora = it != loras->terms.end() && !it->second.empty();
  const bool has_lokr = lit != loras->lokr_terms.end() && !lit->second.empty();
  if (!has_lora && !has_lokr) {
    return true;
  }
  const std::size_t rows = static_cast<std::size_t>(desc.shape[0]);
  const std::size_t cols = static_cast<std::size_t>(desc.shape[1]);
  const std::size_t count = rows * cols;
  std::vector<float> host(count);
  if (hipMemcpyAsync(host.data(), buffer->data(), count * sizeof(float),
                     hipMemcpyDeviceToHost, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    SetError(error, "failed to read F32 tensor for LoRA: " + desc.name);
    return false;
  }
  if (has_lora) {
    for (const auto& term : it->second) {
      const auto& p = *term.patch;
      if (p.base_row != 0 || p.rows != static_cast<int>(rows) ||
          p.cols != static_cast<int>(cols)) {
        SetError(error, "unsupported MiniMax H3 F32 LoRA patch layout for " +
                            desc.name);
        return false;
      }
      if (p.magnitude.data != nullptr) {
        const auto mag = LoraFloats(p.magnitude, 0, rows);
        std::vector<float> delta(count, 0.0F);
        if (p.diff.data) {
          const auto d = LoraFloats(p.diff, 0, count);
          std::copy(d.begin(), d.end(), delta.begin());
        } else {
          const auto up =
              LoraFloats(p.up, 0, rows * static_cast<std::size_t>(p.rank));
          const auto down =
              LoraFloats(p.down, 0, static_cast<std::size_t>(p.rank) * cols);
          for (std::size_t r = 0; r < rows; ++r) {
            float* dst_row = delta.data() + r * cols;
            for (int k = 0; k < p.rank; ++k) {
              const float u =
                  p.scale * up[r * static_cast<std::size_t>(p.rank) +
                               static_cast<std::size_t>(k)];
              const float* down_row =
                  down.data() + static_cast<std::size_t>(k) * cols;
              for (std::size_t c = 0; c < cols; ++c) {
                dst_row[c] += u * down_row[c];
              }
            }
          }
        }
        for (std::size_t r = 0; r < rows; ++r) {
          double sq = 0.0;
          for (std::size_t c = 0; c < cols; ++c) {
            const double w = host[r * cols + c];
            sq += w * w;
          }
          const float scale =
              mag[r] / (static_cast<float>(std::sqrt(sq)) + 1.19209290e-7F);
          for (std::size_t c = 0; c < cols; ++c) {
            const float w = host[r * cols + c];
            const float calc = (w + delta[r * cols + c]) * scale;
            host[r * cols + c] =
                term.strength == 1.0F ? calc : w + term.strength * (calc - w);
          }
        }
        continue;
      }
      if (p.diff.data) {
        const auto d = LoraFloats(p.diff, 0, count);
        for (std::size_t i = 0; i < count; ++i) {
          host[i] += term.strength * d[i];
        }
        continue;
      }
      const auto up =
          LoraFloats(p.up, 0, rows * static_cast<std::size_t>(p.rank));
      const auto down =
          LoraFloats(p.down, 0, static_cast<std::size_t>(p.rank) * cols);
      const float s = p.scale * term.strength;
      for (std::size_t r = 0; r < rows; ++r) {
        float* dst_row = host.data() + r * cols;
        for (int k = 0; k < p.rank; ++k) {
          const float u =
              s * up[r * static_cast<std::size_t>(p.rank) +
                     static_cast<std::size_t>(k)];
          const float* down_row =
              down.data() + static_cast<std::size_t>(k) * cols;
          for (std::size_t c = 0; c < cols; ++c) {
            dst_row[c] += u * down_row[c];
          }
        }
      }
    }
  }
  if (has_lokr) {
    for (const auto& term : lit->second) {
      const auto& p = *term.patch;
      const float s = p.scale * term.strength;
      for (std::size_t r = 0; r < rows; ++r) {
        const int r1 = static_cast<int>(r) / p.w2_rows;
        const int r2 = static_cast<int>(r) % p.w2_rows;
        for (std::size_t c = 0; c < cols; ++c) {
          const int c1 = static_cast<int>(c) / p.w2_cols;
          const int c2 = static_cast<int>(c) % p.w2_cols;
          host[r * cols + c] +=
              s * p.w1[r1 * p.w1_cols + c1] * p.w2[r2 * p.w2_cols + c2];
        }
      }
    }
  }
  if (hipMemcpyAsync(buffer->data(), host.data(), count * sizeof(float),
                     hipMemcpyHostToDevice, stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    SetError(error, "failed to upload F32 tensor after LoRA: " + desc.name);
    return false;
  }
  return true;
}

bool IsFinite(std::span<const float> values, std::string_view name,
              std::string* first_non_finite) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (!std::isfinite(values[index])) {
      *first_non_finite = std::string(name) + "[" + std::to_string(index) + "]";
      return false;
    }
  }
  return true;
}

}  // namespace

struct DenoiserSession::Impl {
  const ModelInventory* inventory{nullptr};
  GenerationGeometry geometry;
  PackedLayout layout;
  PackedLayout uncond_layout;
  SigmaSchedule schedule;
  TimeRowSchedule time_rows;
  std::vector<EulerStepPlan> euler_plan;
  std::vector<std::uint8_t> text_tags;
  std::vector<std::uint8_t> uncond_text_tags;
  std::vector<std::vector<std::uint32_t>> row_maps;
  std::vector<std::vector<std::uint32_t>> uncond_row_maps;
  std::vector<std::uint16_t> refined_text_host;
  std::vector<std::uint16_t> uncond_refined_text_host;
  std::vector<std::uint16_t> block0_modulation_host;
  std::vector<std::uint16_t> final_modulation_host;
  std::vector<float> video_rows_host;
  std::vector<float> audio_rows_host;
  std::vector<float> condition_rows_host;
  std::vector<float> audio_condition_rows_host;
  std::vector<std::unique_ptr<DitBlockSession>> blocks;
  std::vector<double> forward_history;

  int device{0};
  hipStream_t stream{nullptr};
  void* staging{nullptr};
  Bf16Gemm gemm;
  F32Gemm projection_gemm;

  DeviceBuffer video_patch_weight;
  DeviceBuffer video_patch_bias;
  DeviceBuffer audio_patch_weight;
  DeviceBuffer audio_patch_bias;
  DeviceBuffer final_norm_weight;
  DeviceBuffer final_video_weight;
  DeviceBuffer final_video_bias;
  DeviceBuffer final_audio_weight;
  DeviceBuffer final_audio_bias;
  DeviceBuffer final_modulation;

  DeviceBuffer video_sample;
  DeviceBuffer audio_sample;
  DeviceBuffer condition_sample;
  DeviceBuffer audio_condition_sample;
  DeviceBuffer projected_video_condition;
  DeviceBuffer projected_audio_condition;
  std::size_t projected_video_condition_rows{0};
  std::size_t projected_audio_condition_rows{0};
  DeviceBuffer driven_audio_clean;
  DeviceBuffer driven_audio_noise;
  DeviceBuffer driven_video_clean;
  DeviceBuffer driven_video_noise;
  DeviceBuffer projection_scratch_f32;
  DeviceBuffer hidden_device;
  DeviceBuffer block_row_map;
  DeviceBuffer video_velocity_f32;
  DeviceBuffer audio_velocity_f32;
  DeviceBuffer uncond_video_velocity_f32;
  DeviceBuffer uncond_audio_velocity_f32;
  DeviceBuffer uncond_rope_cos_device;
  DeviceBuffer uncond_rope_sin_device;
  DeviceBuffer cond_rope_cos_override;
  DeviceBuffer cond_rope_sin_override;
  DeviceBuffer dense_adaln_time_embedding;
  DeviceBuffer previous_video_velocity_f32;
  DeviceBuffer previous_audio_velocity_f32;
  struct TeaCacheState {
    DeviceBuffer residual;
    DeviceBuffer prev_sample;
    DeviceBuffer audio_prev_sample;
    DeviceBuffer metrics;
    bool valid{false};
    float accum{0.0F};
    int consecutive_skips{0};
  };
  TeaCacheState cond_teacache;
  TeaCacheState uncond_teacache;

  DenoiserTelemetry base_telemetry;
  int active_blocks{static_cast<int>(kDitBlocks)};
  int reuse_interval{1};
  bool row_parallel_attention{true};
  bool disable_teacache{false};
  bool bypass_teacache_audio{false};
  bool dense_attention{false};
  bool use_adaln_curves{false};
  std::size_t adaln_input_width{kTimeOutputWidth};
  float cfg_scale{1.0F};
  float hf_detail_boost{0.0F};
  float hf_detail_start_ratio{0.60F};
  std::size_t max_rows_capacity{0};
  std::size_t max_condition_rows_capacity{0};
  std::size_t max_audio_condition_rows_capacity{0};
  std::size_t max_video_elements_capacity{0};
  std::size_t max_audio_elements_capacity{0};
  DitAttentionHints attention_hints;
  DitAttentionHints uncond_attention_hints;
  std::shared_ptr<const DitLoras> loras;
  std::unique_ptr<S3CorrectorSession> s3_corrector;

  [[nodiscard]] std::size_t VideoElements() const noexcept {
    return kH3VideoLatentChannels *
           static_cast<std::size_t>(geometry.temporal.video_latent_frames) *
           static_cast<std::size_t>(geometry.latent_height) *
           static_cast<std::size_t>(geometry.latent_width);
  }
  [[nodiscard]] std::size_t VideoBytes() const noexcept {
    return VideoElements() * sizeof(float);
  }
  [[nodiscard]] std::size_t AudioElements() const noexcept {
    return kH3AudioLatentChannels * kH3AudioTracks *
           static_cast<std::size_t>(geometry.temporal.audio_latent_frames);
  }
  [[nodiscard]] std::size_t AudioBytes() const noexcept {
    return AudioElements() * sizeof(float);
  }
  [[nodiscard]] std::size_t MaxLayoutRows() const noexcept {
    const std::size_t base_rows =
        cfg_scale > 1.0F ? std::max(layout.rows(), uncond_layout.rows())
                         : layout.rows();
    return std::max(base_rows, max_rows_capacity);
  }

  ~Impl() {
    if (staging != nullptr) {
      (void)hipHostFree(staging);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  bool CopyAsync(void* target, const void* source, std::size_t bytes,
                 hipMemcpyKind kind, std::string_view label,
                 std::string* error) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  }

  bool Load(const TensorDescriptor& descriptor, DeviceBuffer* output,
            const CancellationToken* cancellation, std::string* error) {
    if (!LoadTensor(*inventory, descriptor, device, stream, staging,
                    kWeightStagingBytes, cancellation, output, error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
    return true;
  }

  bool LoadF32(const TensorDescriptor& descriptor, DeviceBuffer* output,
               const CancellationToken* cancellation, std::string* error) {
    if (!LoadTensorAsF32(*inventory, descriptor, device, stream, staging,
                         kWeightStagingBytes, cancellation, output, error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
    return true;
  }

  bool RefineText(std::span<const std::uint16_t> conditioning, std::size_t rows,
                  std::vector<std::uint16_t>* out_refined_text,
                  const CancellationToken* cancellation, std::string* error,
                  bool has_references = false) {
    const auto begin = Clock::now();
    const std::size_t hidden_elements = rows * kDitHiddenSize;
    const std::size_t attention_elements = rows * kDitAttentionWidth;
    const std::size_t qkv_elements = attention_elements * 3U;
    const std::size_t fc1_elements = rows * kDitFeedForwardSize * 2U;
    const std::size_t activated_elements = rows * kDitFeedForwardSize;
    // The kernel for prompts without references scores a row in shared memory.
    // It keeps their output, but is slow for long prompts and ends at 16,384
    // rows.
    constexpr std::size_t kSharedAttentionRows = 4'096;
    const bool native_attention = has_references || rows > kSharedAttentionRows;

    const TensorDescriptor* condition_weight =
        RequireTensor(*inventory, "condition_proj.weight", DType::kBFloat16,
                      {kDitHiddenSize, kH3TextConditionWidth}, error);
    const TensorDescriptor* condition_bias =
        RequireTensor(*inventory, "condition_proj.bias", DType::kBFloat16,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* final_norm =
        RequireTensor(*inventory, "token_refiner.final_norm.weight",
                      DType::kBFloat16, {kDitHiddenSize}, error);
    if (condition_weight == nullptr || condition_bias == nullptr ||
        final_norm == nullptr) {
      return false;
    }

    DeviceBuffer source;
    DeviceBuffer hidden;
    DeviceBuffer norm;
    DeviceBuffer qkv;
    DeviceBuffer query;
    DeviceBuffer key;
    DeviceBuffer value;
    DeviceBuffer heads;
    DeviceBuffer attention_scratch;
    DeviceBuffer branch;
    DeviceBuffer fc1;
    DeviceBuffer activated;
    DeviceBuffer condition_weight_device;
    DeviceBuffer condition_bias_device;
    DeviceBuffer final_norm_device;
    DeviceBuffer reference;
    DeviceBuffer mismatch;
    const auto bf16 = [](std::size_t elements) {
      return elements * sizeof(std::uint16_t);
    };
    if (!source.Allocate(conditioning.size_bytes(), error) ||
        !hidden.Allocate(bf16(hidden_elements), error) ||
        !norm.Allocate(bf16(hidden_elements), error) ||
        !qkv.Allocate(bf16(qkv_elements), error) ||
        !query.Allocate(bf16(attention_elements), error) ||
        !key.Allocate(bf16(attention_elements), error) ||
        !value.Allocate(bf16(attention_elements), error) ||
        !heads.Allocate(bf16(attention_elements), error) ||
        (native_attention &&
         !attention_scratch.Allocate(bf16(dit_ops::RefinerAttentionScratch(
                                         static_cast<std::uint32_t>(rows))),
                                     error)) ||
        !branch.Allocate(bf16(hidden_elements), error) ||
        !fc1.Allocate(bf16(fc1_elements), error) ||
        !activated.Allocate(bf16(activated_elements), error) ||
        !Load(*condition_weight, &condition_weight_device, cancellation,
              error) ||
        !Load(*condition_bias, &condition_bias_device, cancellation, error) ||
        !Load(*final_norm, &final_norm_device, cancellation, error) ||
        !CopyAsync(source.data(), conditioning.data(),
                   conditioning.size_bytes(), hipMemcpyHostToDevice,
                   "copy H3 text conditioning", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes +=
        source.bytes() + hidden.bytes() + norm.bytes() + qkv.bytes() +
        query.bytes() + key.bytes() + value.bytes() + heads.bytes() +
        attention_scratch.bytes() + branch.bytes() + fc1.bytes() +
        activated.bytes();

    dit_ops::LaunchFillBf16Pattern(hidden.As<std::uint16_t>(), hidden_elements,
                                   0x170001U, stream);
    if (!CheckLaunch("fill H3 text refiner", error) ||
        !gemm.Select(condition_weight_device.As<std::uint16_t>(),
                     source.As<std::uint16_t>(), hidden.As<std::uint16_t>(),
                     &reference, &mismatch, rows, kDitHiddenSize,
                     kH3TextConditionWidth, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasBf16(
        hidden.As<std::uint16_t>(), condition_bias_device.As<std::uint16_t>(),
        static_cast<std::uint32_t>(rows), kDitHiddenSize, stream);
    if (!CheckLaunch("H3 condition projection bias", error)) {
      return false;
    }

    for (std::size_t block = 0; block < 2; ++block) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 text refinement cancelled");
        return false;
      }
      RefinerWeights weights;
      std::uint64_t loaded_bytes = 0;
      if (!LoadRefinerBlock(*inventory, block, device, stream, staging,
                            loras.get(), cancellation, &weights, &loaded_bytes,
                            error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes += loaded_bytes;
      dit_ops::LaunchRmsNorm(
          hidden.As<std::uint16_t>(), weights.norm1.As<std::uint16_t>(),
          norm.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitHiddenSize, kDitNormEpsilon, stream);
      if (!CheckLaunch("H3 refiner attention norm", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.qkv.As<std::uint16_t>(),
                         norm.As<std::uint16_t>(), qkv.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitAttentionWidth * 3U,
                         kDitHiddenSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.qkv.As<std::uint16_t>(),
                           norm.As<std::uint16_t>(), qkv.As<std::uint16_t>(),
                           rows, kDitAttentionWidth * 3U, kDitHiddenSize,
                           stream, error)) {
        return false;
      }
      dit_ops::LaunchGroupedQkvNormRope(
          qkv.As<std::uint16_t>(), weights.query_norm.As<std::uint16_t>(),
          weights.key_norm.As<std::uint16_t>(),
          static_cast<const std::uint16_t*>(nullptr),
          static_cast<const std::uint16_t*>(nullptr), query.As<std::uint16_t>(),
          key.As<std::uint16_t>(), value.As<std::uint16_t>(),
          static_cast<std::uint32_t>(rows), kDitAttentionHeads,
          kDitHeadDimension, 0, kDitNormEpsilon, stream);
      if (native_attention) {
        dit_ops::LaunchRefinerWmmaAttention(
            query.As<std::uint16_t>(), key.As<std::uint16_t>(),
            value.As<std::uint16_t>(), heads.As<std::uint16_t>(),
            attention_scratch.As<std::uint16_t>(),
            static_cast<std::uint32_t>(rows), stream);
      } else {
        dit_ops::LaunchFullAttention(
            query.As<std::uint16_t>(), key.As<std::uint16_t>(),
            value.As<std::uint16_t>(), heads.As<std::uint16_t>(),
            static_cast<std::uint32_t>(rows), kDitAttentionHeads,
            kDitHeadDimension,
            1.0F / std::sqrt(static_cast<float>(kDitHeadDimension)), stream,
            row_parallel_attention);
      }
      if (!CheckLaunch("H3 text refiner attention", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.output.As<std::uint16_t>(),
                         heads.As<std::uint16_t>(), branch.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitHiddenSize,
                         kDitAttentionWidth, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.output.As<std::uint16_t>(),
                           heads.As<std::uint16_t>(),
                           branch.As<std::uint16_t>(), rows, kDitHiddenSize,
                           kDitAttentionWidth, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddSubtract(
          hidden.As<std::uint16_t>(), branch.As<std::uint16_t>(),
          hidden.As<std::uint16_t>(), hidden_elements, false, stream);
      dit_ops::LaunchRmsNorm(
          hidden.As<std::uint16_t>(), weights.norm2.As<std::uint16_t>(),
          norm.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitHiddenSize, kDitNormEpsilon, stream);
      if (!CheckLaunch("H3 refiner residual/norm", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.fc1.As<std::uint16_t>(),
                         norm.As<std::uint16_t>(), fc1.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitFeedForwardSize * 2U,
                         kDitHiddenSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.fc1.As<std::uint16_t>(),
                           norm.As<std::uint16_t>(), fc1.As<std::uint16_t>(),
                           rows, kDitFeedForwardSize * 2U, kDitHiddenSize,
                           stream, error)) {
        return false;
      }
      dit_ops::LaunchSwiGlu(
          fc1.As<std::uint16_t>(), activated.As<std::uint16_t>(),
          static_cast<std::uint32_t>(rows), kDitFeedForwardSize, stream);
      if (!CheckLaunch("H3 refiner SwiGLU", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(
                weights.fc2.As<std::uint16_t>(), activated.As<std::uint16_t>(),
                branch.As<std::uint16_t>(), &reference, &mismatch, rows,
                kDitHiddenSize, kDitFeedForwardSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.fc2.As<std::uint16_t>(),
                           activated.As<std::uint16_t>(),
                           branch.As<std::uint16_t>(), rows, kDitHiddenSize,
                           kDitFeedForwardSize, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddSubtract(
          hidden.As<std::uint16_t>(), branch.As<std::uint16_t>(),
          hidden.As<std::uint16_t>(), hidden_elements, false, stream);
      if (!CheckLaunch("H3 refiner MLP residual", error)) {
        return false;
      }
    }
    dit_ops::LaunchRmsNorm(
        hidden.As<std::uint16_t>(), final_norm_device.As<std::uint16_t>(),
        hidden.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
        kDitHiddenSize, kDitNormEpsilon, stream);
    if (!CheckLaunch("H3 refiner final norm", error)) {
      return false;
    }
    out_refined_text->resize(hidden_elements);
    if (!CopyAsync(out_refined_text->data(), hidden.data(),
                   out_refined_text->size() * sizeof(std::uint16_t),
                   hipMemcpyDeviceToHost, "read H3 refined text", error) ||
        hipStreamSynchronize(stream) != hipSuccess) {
      if (error != nullptr && error->empty()) {
        *error = "cannot synchronize MiniMax H3 text refinement";
      }
      return false;
    }
    base_telemetry.text_refiner_ms += Milliseconds(begin, Clock::now());
    return true;
  }

  bool BuildRopeF32(const PackedLayout& target_layout,
                    std::vector<float>* cosine, std::vector<float>* sine,
                    std::string* error) {
    const TensorDescriptor* descriptor =
        RequireTensor(*inventory, "rope.inv_freq", DType::kFloat32,
                      {kRopeFrequencies}, error);
    if (descriptor == nullptr) {
      return false;
    }
    std::array<float, kRopeFrequencies> inverse{};
    if (!ReadTensorHost(*inventory, *descriptor, inverse.data(),
                        sizeof(inverse), error)) {
      return false;
    }
    cosine->resize(target_layout.rows() * kDitRopeHalf);
    sine->resize(target_layout.rows() * kDitRopeHalf);
    for (std::size_t row = 0; row < target_layout.rows(); ++row) {
      const std::array<double, 3> axes = {target_layout.positions[row].temporal,
                                          target_layout.positions[row].height,
                                          target_layout.positions[row].width};
      for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        for (std::size_t frequency = 0; frequency < kRopeFrequencies;
             ++frequency) {
          const std::size_t index =
              row * kDitRopeHalf + axis * kRopeFrequencies + frequency;
          const double angle =
              axes[axis] * static_cast<double>(inverse[frequency]);
          (*cosine)[index] = static_cast<float>(std::cos(angle));
          (*sine)[index] = static_cast<float>(std::sin(angle));
        }
      }
    }
    return true;
  }

  bool BuildTimeEmbedding(DeviceBuffer* output,
                          const CancellationToken* cancellation,
                          std::string* error) {
    const bool has_hyperflow = loras != nullptr &&
                               loras->hyperflow.has_value() &&
                               time_rows.row_t.size() == time_rows.time_rows &&
                               time_rows.row_r.size() == time_rows.time_rows;
    std::vector<float> times(time_rows.time_rows, 0.0F);
    if (has_hyperflow) {
      times = time_rows.row_t;
    } else {
      for (int step = 0; step < schedule.evaluations(); ++step) {
        const std::size_t index = static_cast<std::size_t>(step);
        times[time_rows.video_rows[index]] = 1.0F - schedule.video[index];
        times[time_rows.audio_rows[index]] = 1.0F - schedule.audio[index];
      }
      for (std::size_t index = 0; index < time_rows.condition_rows.size();
           ++index) {
        times[time_rows.condition_rows[index]] =
            std::max(1.0F - schedule.video[index], kH3KeyframeConditionTimestep);
      }
      for (std::size_t index = 0; index < time_rows.audio_condition_rows.size();
           ++index) {
        times[time_rows.audio_condition_rows[index]] =
            std::max(1.0F - schedule.audio[index], kH3AudioConditionTimestep);
      }
    }
    if (const TensorDescriptor* table_desc =
            inventory->FindTensor("adaln_t_table")) {
      if (table_desc->dtype != DType::kFloat32 ||
          table_desc->shape.size() != 2U || table_desc->shape[0] < 2U ||
          table_desc->shape[1] < 1U ||
          table_desc->payload_bytes !=
              table_desc->shape[0] * table_desc->shape[1] * sizeof(float)) {
        SetError(error, "MiniMax H3 adaln_t_table contract differs");
        return false;
      }
      const std::size_t grid = static_cast<std::size_t>(table_desc->shape[0]);
      const std::size_t dim = static_cast<std::size_t>(table_desc->shape[1]);
      use_adaln_curves = true;
      adaln_input_width = dim;
      std::vector<float> table(grid * dim);
      if (!ReadTensorHost(*inventory, *table_desc, table.data(),
                          table.size() * sizeof(float), error)) {
        return false;
      }
      const auto interp_table = [&](float raw_t, std::size_t d) -> float {
        const float t = std::clamp(raw_t, 0.0F, 1.0F);
        const float pos = t * static_cast<float>(grid - 1U);
        const std::size_t i0 =
            std::min(static_cast<std::size_t>(std::floor(pos)), grid - 2U);
        const float frac = pos - static_cast<float>(i0);
        const float a = table[i0 * dim + d];
        const float b = table[(i0 + 1U) * dim + d];
        return a + frac * (b - a);
      };
      std::vector<float> embedded(time_rows.time_rows * dim);
      std::vector<float> hyperflow_activated;
      bool projected_hyperflow = false;
      if (has_hyperflow) {
        const float gate = loras->hyperflow->gate;
        DeviceBuffer in_w, in_b, out_w, out_b;
        std::string sibling_error;
        if (TryLoadSiblingTimeEmbedder(*inventory, stream, &in_w, &in_b, &out_w,
                                       &out_b, &sibling_error)) {
          // Recover the pruned AdaLN PCA basis (B_lin, mu) from the unpatched
          // sibling time_embedder over the table's [0, 1] grid, then project
          // the exact TwoTimeEmbedder output into that basis.
          std::vector<float> grid_ts(grid);
          for (std::size_t k = 0; k < grid; ++k) {
            grid_ts[k] =
                static_cast<float>(k) / static_cast<float>(grid - 1U);
          }
          std::vector<float> e0_grid;
          if (!RunTimeEmbedderMlpHost(grid_ts, in_w, in_b, out_w, out_b, stream,
                                      &e0_grid, error) ||
              !ComputeTwoTimeActivatedHost(time_rows.row_t, time_rows.row_r,
                                           gate, in_w, in_b, out_w, out_b,
                                           loras.get(), stream,
                                           &hyperflow_activated, error)) {
            return false;
          }
          for (float& v : e0_grid) {
            v = v / (1.0F + std::exp(-v));
          }
          const std::size_t p = dim + 1U;
          std::vector<double> gram(p * p, 0.0);
          std::vector<double> rhs(p * kTimeOutputWidth, 0.0);
          for (std::size_t k = 0; k < grid; ++k) {
            const float* t_row = table.data() + k * dim;
            const float* e_row = e0_grid.data() + k * kTimeOutputWidth;
            for (std::size_t i = 0; i < p; ++i) {
              const double ti = i < dim ? static_cast<double>(t_row[i]) : 1.0;
              for (std::size_t j = 0; j < p; ++j) {
                const double tj =
                    j < dim ? static_cast<double>(t_row[j]) : 1.0;
                gram[i * p + j] += ti * tj;
              }
              double* r_dst = rhs.data() + i * kTimeOutputWidth;
              for (std::size_t c = 0; c < kTimeOutputWidth; ++c) {
                r_dst[c] += ti * static_cast<double>(e_row[c]);
              }
            }
          }
          if (SolveLinearSystemF64(p, gram, rhs, kTimeOutputWidth)) {
            // rhs[0..dim-1] = B_lin [dim, 2688], rhs[dim] = mu [2688].
            const double* b_lin = rhs.data();
            const double* mu = rhs.data() + dim * kTimeOutputWidth;
            std::vector<double> bb(dim * dim, 0.0);
            for (std::size_t i = 0; i < dim; ++i) {
              for (std::size_t j = 0; j < dim; ++j) {
                double acc = 0.0;
                for (std::size_t c = 0; c < kTimeOutputWidth; ++c) {
                  acc += b_lin[i * kTimeOutputWidth + c] *
                         b_lin[j * kTimeOutputWidth + c];
                }
                bb[i * dim + j] = acc;
              }
            }
            const std::size_t nrows = time_rows.time_rows;
            std::vector<double> proj_rhs(dim * nrows, 0.0);
            for (std::size_t row = 0; row < nrows; ++row) {
              const float* e_row =
                  hyperflow_activated.data() + row * kTimeOutputWidth;
              for (std::size_t i = 0; i < dim; ++i) {
                double acc = 0.0;
                for (std::size_t c = 0; c < kTimeOutputWidth; ++c) {
                  acc += b_lin[i * kTimeOutputWidth + c] *
                         (static_cast<double>(e_row[c]) - mu[c]);
                }
                proj_rhs[i * nrows + row] = acc;
              }
            }
            if (SolveLinearSystemF64(dim, bb, proj_rhs, nrows)) {
              for (std::size_t row = 0; row < nrows; ++row) {
                for (std::size_t d = 0; d < dim; ++d) {
                  embedded[row * dim + d] =
                      static_cast<float>(proj_rhs[d * nrows + row]);
                }
              }
              projected_hyperflow = true;
            }
          }
        }
        if (!projected_hyperflow) {
          for (std::size_t row = 0; row < time_rows.time_rows; ++row) {
            for (std::size_t d = 0; d < dim; ++d) {
              const float ct = interp_table(time_rows.row_t[row], d);
              const float cr = interp_table(time_rows.row_r[row], d);
              embedded[row * dim + d] = ct + gate * (cr - ct);
            }
          }
        }
      } else {
        for (std::size_t row = 0; row < time_rows.time_rows; ++row) {
          for (std::size_t d = 0; d < dim; ++d) {
            embedded[row * dim + d] = interp_table(times[row], d);
          }
        }
      }
      if (!output->Allocate(embedded.size() * sizeof(float), error) ||
          !CopyAsync(output->data(), embedded.data(), output->bytes(),
                     hipMemcpyHostToDevice, "copy H3 curve time embedding",
                     error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes += output->bytes();
      const hipError_t status = hipStreamSynchronize(stream);
      if (status != hipSuccess) {
        SetError(error,
                 HipError("synchronize H3 curve time embedding", status));
        return false;
      }
      if (HasDenseAdalnLora(loras.get())) {
        if (!hyperflow_activated.empty()) {
          if (!dense_adaln_time_embedding.Allocate(
                  hyperflow_activated.size() * sizeof(float), error) ||
              !CopyAsync(dense_adaln_time_embedding.data(),
                         hyperflow_activated.data(),
                         dense_adaln_time_embedding.bytes(),
                         hipMemcpyHostToDevice,
                         "copy H3 HyperFlow dense AdaLN embedding", error)) {
            return false;
          }
          const hipError_t dense_sync = hipStreamSynchronize(stream);
          if (dense_sync != hipSuccess) {
            SetError(error,
                     HipError("synchronize H3 HyperFlow dense AdaLN embedding",
                              dense_sync));
            return false;
          }
        } else {
          DeviceBuffer in_w, in_b, out_w, out_b;
          std::string sibling_error;
          if (TryLoadSiblingTimeEmbedder(*inventory, stream, &in_w, &in_b,
                                         &out_w, &out_b, &sibling_error)) {
            if (!ApplyTimeEmbedderLoras("time_embedder", &in_w, &out_w,
                                        loras.get(), stream, error)) {
              return false;
            }
            const std::vector<float> features =
                BuildSinusoidalTimestepFeatures(times);
            DeviceBuffer d_in, d_hidden, d_act, d_proj;
            if (!d_in.Allocate(features.size() * sizeof(float), error) ||
                !d_hidden.Allocate(
                    time_rows.time_rows * kTimeHiddenWidth * sizeof(float),
                    error) ||
                !d_act.Allocate(d_hidden.bytes(), error) ||
                !d_proj.Allocate(
                    time_rows.time_rows * kTimeOutputWidth * sizeof(float),
                    error) ||
                !dense_adaln_time_embedding.Allocate(
                    time_rows.time_rows * kTimeOutputWidth * sizeof(float),
                    error) ||
                !CopyAsync(d_in.data(), features.data(), d_in.bytes(),
                           hipMemcpyHostToDevice,
                           "copy H3 dense AdaLN timestep features", error)) {
              return false;
            }
            dit_ops::LaunchF32Projection(d_in.As<float>(), in_w.As<float>(),
                                         in_b.As<float>(), d_hidden.As<float>(),
                                         time_rows.time_rows, kTimeInputWidth,
                                         kTimeHiddenWidth, stream);
            dit_ops::LaunchSiluF32(d_hidden.As<float>(), d_act.As<float>(),
                                   time_rows.time_rows * kTimeHiddenWidth,
                                   stream);
            dit_ops::LaunchF32Projection(d_act.As<float>(), out_w.As<float>(),
                                         out_b.As<float>(), d_proj.As<float>(),
                                         time_rows.time_rows, kTimeHiddenWidth,
                                         kTimeOutputWidth, stream);
            dit_ops::LaunchSiluF32(
                d_proj.As<float>(), dense_adaln_time_embedding.As<float>(),
                time_rows.time_rows * kTimeOutputWidth, stream);
            if (!CheckLaunch("H3 dense AdaLN timestep embedding", error)) {
              return false;
            }
            const hipError_t dense_sync = hipStreamSynchronize(stream);
            if (dense_sync != hipSuccess) {
              SetError(error,
                       HipError("synchronize H3 dense AdaLN time embedding",
                                dense_sync));
              return false;
            }
          }
        }
      }
      return true;
    }
    const TensorDescriptor* input_weight = RequireTensor(
        *inventory, "time_embedder.proj_in.weight", DType::kFloat32,
        {kTimeHiddenWidth, kTimeInputWidth}, error);
    const TensorDescriptor* input_bias =
        RequireTensor(*inventory, "time_embedder.proj_in.bias", DType::kFloat32,
                      {kTimeHiddenWidth}, error);
    const TensorDescriptor* output_weight = RequireTensor(
        *inventory, "time_embedder.proj_out.weight", DType::kFloat32,
        {kTimeOutputWidth, kTimeHiddenWidth}, error);
    const TensorDescriptor* output_bias =
        RequireTensor(*inventory, "time_embedder.proj_out.bias",
                      DType::kFloat32, {kTimeOutputWidth}, error);
    if (input_weight == nullptr || input_bias == nullptr ||
        output_weight == nullptr || output_bias == nullptr) {
      return false;
    }
    DeviceBuffer input_weight_device;
    DeviceBuffer input_bias_device;
    DeviceBuffer output_weight_device;
    DeviceBuffer output_bias_device;
    if (!output->Allocate(
            time_rows.time_rows * kTimeOutputWidth * sizeof(std::uint16_t),
            error) ||
        !Load(*input_weight, &input_weight_device, cancellation, error) ||
        !Load(*input_bias, &input_bias_device, cancellation, error) ||
        !Load(*output_weight, &output_weight_device, cancellation, error) ||
        !Load(*output_bias, &output_bias_device, cancellation, error)) {
      return false;
    }
    if (has_hyperflow) {
      std::vector<float> activated_host;
      if (!ComputeTwoTimeActivatedHost(
              time_rows.row_t, time_rows.row_r, loras->hyperflow->gate,
              input_weight_device, input_bias_device, output_weight_device,
              output_bias_device, loras.get(), stream, &activated_host,
              error)) {
        return false;
      }
      DeviceBuffer activated_f32;
      if (!activated_f32.Allocate(activated_host.size() * sizeof(float),
                                  error) ||
          !CopyAsync(activated_f32.data(), activated_host.data(),
                     activated_f32.bytes(), hipMemcpyHostToDevice,
                     "copy H3 HyperFlow time embedding", error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes +=
          activated_f32.bytes() + output->bytes();
      dit_ops::LaunchF32ToBf16(activated_f32.As<float>(),
                               output->As<std::uint16_t>(),
                               time_rows.time_rows * kTimeOutputWidth, stream);
      if (!CheckLaunch("H3 HyperFlow timestep embedding", error)) {
        return false;
      }
      const hipError_t status = hipStreamSynchronize(stream);
      if (status != hipSuccess) {
        SetError(error,
                 HipError("synchronize H3 HyperFlow timestep embedding", status));
        return false;
      }
      return true;
    }
    if (!ApplyFloat32Loras(*input_weight, &input_weight_device, loras.get(),
                           stream, error) ||
        !ApplyFloat32Loras(*output_weight, &output_weight_device, loras.get(),
                           stream, error)) {
      return false;
    }
    const std::vector<float> features = BuildSinusoidalTimestepFeatures(times);
    DeviceBuffer input;
    DeviceBuffer hidden;
    DeviceBuffer activated;
    DeviceBuffer projected;
    if (!input.Allocate(features.size() * sizeof(float), error) ||
        !hidden.Allocate(time_rows.time_rows * kTimeHiddenWidth * sizeof(float),
                         error) ||
        !activated.Allocate(hidden.bytes(), error) ||
        !projected.Allocate(
            time_rows.time_rows * kTimeOutputWidth * sizeof(float), error) ||
        !CopyAsync(input.data(), features.data(),
                   features.size() * sizeof(float), hipMemcpyHostToDevice,
                   "copy H3 timestep features", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes +=
        input.bytes() + hidden.bytes() + activated.bytes() + projected.bytes() +
        output->bytes();
    dit_ops::LaunchF32Projection(
        input.As<float>(), input_weight_device.As<float>(),
        input_bias_device.As<float>(), hidden.As<float>(), time_rows.time_rows,
        kTimeInputWidth, kTimeHiddenWidth, stream);
    dit_ops::LaunchSiluF32(hidden.As<float>(), activated.As<float>(),
                           time_rows.time_rows * kTimeHiddenWidth, stream);
    dit_ops::LaunchF32Projection(
        activated.As<float>(), output_weight_device.As<float>(),
        output_bias_device.As<float>(), projected.As<float>(),
        time_rows.time_rows, kTimeHiddenWidth, kTimeOutputWidth, stream);
    // The released timestep MLP is F32. Each BF16 AdaLN projection applies
    // SiLU at the timestep embedding's own precision and casts only the
    // activated result. Rounding before SiLU introduces the same coherent
    // modulation bias in every transformer block.
    dit_ops::LaunchSiluF32(projected.As<float>(), hidden.As<float>(),
                           time_rows.time_rows * kTimeOutputWidth, stream);
    dit_ops::LaunchF32ToBf16(hidden.As<float>(), output->As<std::uint16_t>(),
                             time_rows.time_rows * kTimeOutputWidth, stream);
    if (!CheckLaunch("H3 timestep embedding", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 timestep embedding", status));
      return false;
    }
    return true;
  }

  bool ComputeModulation(std::string_view prefix, std::size_t output_width,
                         const DeviceBuffer& time_embedding, bool select_plan,
                         const CancellationToken* cancellation,
                         std::vector<std::uint16_t>* host_output,
                         std::string* error) {
    if (use_adaln_curves) {
      const TensorDescriptor* weight = RequireTensor(
          *inventory, std::string(prefix) + ".linear.weight", DType::kBFloat16,
          {output_width, adaln_input_width}, error);
      const TensorDescriptor* bias =
          RequireTensor(*inventory, std::string(prefix) + ".linear.bias",
                        DType::kFloat32, {output_width}, error);
      if (weight == nullptr || bias == nullptr) {
        return false;
      }
      DeviceBuffer weight_device;
      DeviceBuffer bias_device;
      DeviceBuffer output_f32;
      DeviceBuffer output;
      if (!LoadF32(*weight, &weight_device, cancellation, error) ||
          !LoadF32(*bias, &bias_device, cancellation, error) ||
          !output_f32.Allocate(
              time_rows.time_rows * output_width * sizeof(float), error) ||
          !output.Allocate(
              time_rows.time_rows * output_width * sizeof(std::uint16_t),
              error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes += output.bytes();
      dit_ops::LaunchF32Projection(
          time_embedding.As<float>(), weight_device.As<float>(),
          bias_device.As<float>(), output_f32.As<float>(), time_rows.time_rows,
          static_cast<std::uint32_t>(adaln_input_width),
          static_cast<std::uint32_t>(output_width), stream);
      if (!CheckLaunch("H3 curve AdaLN projection", error)) {
        return false;
      }
      if (loras != nullptr) {
        const auto it = loras->terms.find(weight->name);
        if (it != loras->terms.end() && !it->second.empty()) {
          for (const auto& term : it->second) {
            if (term.patch == nullptr) {
              continue;
            }
            const auto& patch = *term.patch;
            if (patch.base_row != 0 ||
                patch.rows != static_cast<int>(output_width) ||
                patch.magnitude.data) {
              SetError(error,
                       "unsupported MiniMax H3 AdaLN LoRA patch layout for " +
                           weight->name);
              return false;
            }
            const float* emb_ptr = nullptr;
            std::size_t emb_width = 0;
            if (patch.cols == static_cast<int>(adaln_input_width)) {
              emb_ptr = time_embedding.As<float>();
              emb_width = adaln_input_width;
            } else if (patch.cols == static_cast<int>(kTimeOutputWidth) &&
                       dense_adaln_time_embedding.data() != nullptr) {
              emb_ptr = dense_adaln_time_embedding.As<float>();
              emb_width = kTimeOutputWidth;
            } else {
              continue;
            }
            if (patch.diff.data) {
              const std::size_t diff_count = output_width * emb_width;
              const auto diff_host = LoraFloats(patch.diff, 0, diff_count);
              DeviceBuffer diff_dev;
              if (!diff_dev.Allocate(diff_count * sizeof(float), error) ||
                  !CopyAsync(diff_dev.data(), diff_host.data(),
                             diff_dev.bytes(), hipMemcpyHostToDevice,
                             "upload H3 AdaLN LoRA diff", error) ||
                  !projection_gemm.Run(
                      diff_dev.As<float>(), emb_ptr, output_f32.As<float>(),
                      time_rows.time_rows, output_width, emb_width, stream,
                      error, term.strength, 1.0F)) {
                return false;
              }
              const hipError_t sync = hipStreamSynchronize(stream);
              if (sync != hipSuccess) {
                SetError(error, HipError("sync H3 AdaLN LoRA diff", sync));
                return false;
              }
              continue;
            }
            const std::size_t rank = static_cast<std::size_t>(patch.rank);
            const std::size_t down_count = rank * emb_width;
            const std::size_t up_count = output_width * rank;
            const auto down_host = LoraFloats(patch.down, 0, down_count);
            const auto up_host = LoraFloats(patch.up, 0, up_count);
            DeviceBuffer down_dev;
            DeviceBuffer up_dev;
            DeviceBuffer tmp_dev;
            if (!down_dev.Allocate(down_count * sizeof(float), error) ||
                !up_dev.Allocate(up_count * sizeof(float), error) ||
                !tmp_dev.Allocate(time_rows.time_rows * rank * sizeof(float),
                                  error) ||
                !CopyAsync(down_dev.data(), down_host.data(), down_dev.bytes(),
                           hipMemcpyHostToDevice, "upload H3 AdaLN LoRA down",
                           error) ||
                !CopyAsync(up_dev.data(), up_host.data(), up_dev.bytes(),
                           hipMemcpyHostToDevice, "upload H3 AdaLN LoRA up",
                           error) ||
                !projection_gemm.Run(down_dev.As<float>(), emb_ptr,
                                     tmp_dev.As<float>(), time_rows.time_rows,
                                     rank, emb_width, stream, error, 1.0F,
                                     0.0F) ||
                !projection_gemm.Run(
                    up_dev.As<float>(), tmp_dev.As<float>(),
                    output_f32.As<float>(), time_rows.time_rows, output_width,
                    rank, stream, error, patch.scale * term.strength, 1.0F)) {
              return false;
            }
            const hipError_t sync = hipStreamSynchronize(stream);
            if (sync != hipSuccess) {
              SetError(error, HipError("sync H3 AdaLN LoRA pair", sync));
              return false;
            }
          }
        }
      }
      dit_ops::LaunchF32ToBf16(output_f32.As<float>(),
                               output.As<std::uint16_t>(),
                               time_rows.time_rows * output_width, stream);
      if (!CheckLaunch("H3 curve AdaLN cast", error)) {
        return false;
      }
      host_output->resize(time_rows.time_rows * output_width);
      if (!CopyAsync(host_output->data(), output.data(),
                     host_output->size() * sizeof(std::uint16_t),
                     hipMemcpyDeviceToHost, "read H3 curve AdaLN projection",
                     error)) {
        return false;
      }
      const hipError_t status = hipStreamSynchronize(stream);
      if (status != hipSuccess) {
        SetError(error,
                 HipError("synchronize H3 curve AdaLN projection", status));
        return false;
      }
      return true;
    }
    const TensorDescriptor* weight = RequireTensor(
        *inventory, std::string(prefix) + ".linear.weight", DType::kBFloat16,
        {output_width, kTimeOutputWidth}, error);
    const TensorDescriptor* bias =
        RequireTensor(*inventory, std::string(prefix) + ".linear.bias",
                      DType::kBFloat16, {output_width}, error);
    if (weight == nullptr || bias == nullptr) {
      return false;
    }
    DeviceBuffer weight_device;
    DeviceBuffer bias_device;
    DeviceBuffer output;
    DeviceBuffer reference;
    DeviceBuffer mismatch;
    if (!Load(*weight, &weight_device, cancellation, error) ||
        !ApplyBf16WeightLoras(*weight, weight_device.As<std::uint16_t>(),
                              loras.get(), stream, error) ||
        !Load(*bias, &bias_device, cancellation, error) ||
        !output.Allocate(
            time_rows.time_rows * output_width * sizeof(std::uint16_t),
            error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += output.bytes();
    const bool gemm_ok =
        select_plan ? gemm.Select(weight_device.As<std::uint16_t>(),
                                  time_embedding.As<std::uint16_t>(),
                                  output.As<std::uint16_t>(), &reference,
                                  &mismatch, time_rows.time_rows, output_width,
                                  kTimeOutputWidth, stream, error)
                    : gemm.Run(weight_device.As<std::uint16_t>(),
                               time_embedding.As<std::uint16_t>(),
                               output.As<std::uint16_t>(), time_rows.time_rows,
                               output_width, kTimeOutputWidth, stream, error);
    if (!gemm_ok) {
      return false;
    }
    dit_ops::LaunchAddBiasBf16(output.As<std::uint16_t>(),
                               bias_device.As<std::uint16_t>(),
                               time_rows.time_rows, output_width, stream);
    if (!CheckLaunch("H3 AdaLN projection bias", error)) {
      return false;
    }
    host_output->resize(time_rows.time_rows * output_width);
    if (!CopyAsync(host_output->data(), output.data(),
                   host_output->size() * sizeof(std::uint16_t),
                   hipMemcpyDeviceToHost, "read H3 AdaLN projection", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 AdaLN projection", status));
      return false;
    }
    return true;
  }

  bool BuildBlocks(const CancellationToken* cancellation, std::string* error) {
    DeviceBuffer time_embedding;
    if (!BuildTimeEmbedding(&time_embedding, cancellation, error)) {
      return false;
    }
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;
    if (!BuildRopeF32(layout, &rope_cos, &rope_sin, error)) {
      return false;
    }
    const std::size_t max_rows = MaxLayoutRows();
    if (rope_cos.size() < max_rows * kDitRopeHalf) {
      rope_cos.resize(max_rows * kDitRopeHalf, 0.0F);
      rope_sin.resize(max_rows * kDitRopeHalf, 0.0F);
    }
    if (cfg_scale > 1.0F) {
      std::vector<float> uncond_rope_cos;
      std::vector<float> uncond_rope_sin;
      if (!BuildRopeF32(uncond_layout, &uncond_rope_cos, &uncond_rope_sin,
                        error) ||
          !uncond_rope_cos_device.Allocate(
              uncond_rope_cos.size() * sizeof(float), error) ||
          !uncond_rope_sin_device.Allocate(
              uncond_rope_sin.size() * sizeof(float), error) ||
          !CopyAsync(uncond_rope_cos_device.data(), uncond_rope_cos.data(),
                     uncond_rope_cos_device.bytes(), hipMemcpyHostToDevice,
                     "copy H3 uncond FP32 RoPE cos", error) ||
          !CopyAsync(uncond_rope_sin_device.data(), uncond_rope_sin.data(),
                     uncond_rope_sin_device.bytes(), hipMemcpyHostToDevice,
                     "copy H3 uncond FP32 RoPE sin", error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes +=
          uncond_rope_cos_device.bytes() + uncond_rope_sin_device.bytes();
    }
    std::vector<std::size_t> selected_blocks;
    std::vector<std::vector<std::uint16_t>> ranked_modulations;
    std::vector<std::uint16_t> modulation;
    auto block_workspace = DitBlockWorkspace::Create(
        {.rows = max_rows, .row_parallel_attention = row_parallel_attention},
        error);
    if (block_workspace == nullptr) {
      return false;
    }

    if (active_blocks == static_cast<int>(kDitBlocks)) {
      selected_blocks.resize(kDitBlocks);
      std::iota(selected_blocks.begin(), selected_blocks.end(), 0);
    } else {
      std::vector<double> gate_scores(kDitBlocks, 0.0);
      const std::size_t modulation_elements =
          static_cast<std::size_t>(time_rows.time_rows) * kBlockModulationWidth;
      const std::size_t ranking_candidates = kDitBlocks - 3;
      const bool retain_modulations =
          modulation_elements <=
              std::numeric_limits<std::size_t>::max() /
                  (ranking_candidates * sizeof(std::uint16_t)) &&
          modulation_elements * ranking_candidates * sizeof(std::uint16_t) <=
              kMaximumRetainedGateRankingBytes;
      if (retain_modulations) {
        ranked_modulations.resize(kDitBlocks);
      }
      for (std::size_t block = 2; block + 1 < kDitBlocks; ++block) {
        if (IsCancelled(cancellation)) {
          SetError(error, "MiniMax H3 gate ranking cancelled");
          return false;
        }
        const std::string prefix =
            "blocks." + std::to_string(block) + ".adaln_proj";
        const auto modulation_begin = Clock::now();
        if (!ComputeModulation(prefix, kBlockModulationWidth, time_embedding,
                               block == 2, cancellation, &modulation, error)) {
          return false;
        }
        base_telemetry.adaln_precompute_ms +=
            Milliseconds(modulation_begin, Clock::now());
        const auto score =
            DenoiserGateScore(modulation, time_rows.time_rows, error);
        if (!score.has_value()) {
          return false;
        }
        gate_scores[block] = *score;
        if (retain_modulations) {
          ranked_modulations[block] = std::move(modulation);
        }
      }
      auto selected =
          SelectGateRankedDenoiserBlocks(gate_scores, active_blocks, error);
      if (!selected.has_value()) {
        return false;
      }
      selected_blocks = std::move(*selected);
      if (retain_modulations) {
        std::vector<bool> selected_mask(kDitBlocks, false);
        for (const std::size_t block : selected_blocks) {
          selected_mask[block] = true;
        }
        for (std::size_t block = 2; block + 1 < kDitBlocks; ++block) {
          if (!selected_mask[block]) {
            std::vector<std::uint16_t>().swap(ranked_modulations[block]);
          }
        }
      }
    }

    if (active_blocks == static_cast<int>(kDitBlocks)) {
      struct CoreLoadResult {
        std::vector<std::unique_ptr<DitBlockSession>> sessions;
        double load_ms{0.0};
        double lora_merge_ms{0.0};
        std::uint64_t weight_bytes{0};
        std::uint64_t scratch_bytes{0};
        std::uint64_t cumulative_allocation_bytes{0};
        std::uint64_t gemm_plan_validations{0};
        std::string error;
      };
      const std::size_t rows = max_rows;
      const std::size_t modulation_rows =
          static_cast<std::size_t>(time_rows.time_rows) * kDitModalities;
      auto core_future = std::async(std::launch::async, [this, rows,
                                                         modulation_rows,
                                                         block_workspace,
                                                         cancellation]() {
        CoreLoadResult result;
        const auto load_begin = Clock::now();
        struct WorkerResult {
          std::vector<std::pair<std::size_t, std::unique_ptr<DitBlockSession>>>
              sessions;
          double lora_merge_ms{0.0};
          std::uint64_t weight_bytes{0};
          std::uint64_t scratch_bytes{0};
          std::uint64_t cumulative_allocation_bytes{0};
          std::uint64_t gemm_plan_validations{0};
          std::string error;
        };
        std::atomic<std::size_t> next_block{0};
        const auto worker = [&]() {
          WorkerResult worker_result;
          worker_result.sessions.reserve(kDitBlocks / 2U + 1U);
          while (true) {
            const std::size_t block =
                next_block.fetch_add(1, std::memory_order_relaxed);
            if (block >= kDitBlocks) {
              break;
            }
            if (IsCancelled(cancellation)) {
              worker_result.error = "MiniMax H3 core load cancelled";
              break;
            }
            auto session = DitBlockSession::Create(
                *inventory,
                {.block_index = block,
                 .rows = rows,
                 .modulation_rows = modulation_rows,
                 .row_parallel_attention = row_parallel_attention,
                 .validate_gemm_plans = block == 0,
                 .loras = loras},
                block_workspace, cancellation, &worker_result.error);
            if (session == nullptr) {
              break;
            }
            worker_result.lora_merge_ms += session->lora_merge_ms();
            worker_result.weight_bytes += session->weight_bytes();
            worker_result.scratch_bytes += session->activation_bytes();
            worker_result.gemm_plan_validations +=
                session->gemm_plan_validations();
            worker_result.cumulative_allocation_bytes +=
                session->weight_bytes() + session->activation_bytes();
            worker_result.sessions.emplace_back(block, std::move(session));
          }
          return worker_result;
        };
        auto second_worker = std::async(std::launch::async, worker);
        WorkerResult first = worker();
        WorkerResult second = second_worker.get();
        result.sessions.resize(kDitBlocks);
        const auto merge = [&](WorkerResult* worker_result) {
          if (result.error.empty() && !worker_result->error.empty()) {
            result.error = std::move(worker_result->error);
          }
          result.lora_merge_ms += worker_result->lora_merge_ms;
          result.weight_bytes += worker_result->weight_bytes;
          result.scratch_bytes += worker_result->scratch_bytes;
          result.cumulative_allocation_bytes +=
              worker_result->cumulative_allocation_bytes;
          result.gemm_plan_validations += worker_result->gemm_plan_validations;
          for (auto& [block, session] : worker_result->sessions) {
            result.sessions[block] = std::move(session);
          }
        };
        merge(&first);
        merge(&second);
        result.load_ms = Milliseconds(load_begin, Clock::now());
        return result;
      });

      ranked_modulations.resize(kDitBlocks);
      for (const std::size_t block : selected_blocks) {
        if (IsCancelled(cancellation)) {
          SetError(error, "MiniMax H3 AdaLN precompute cancelled");
          return false;
        }
        const std::string prefix =
            "blocks." + std::to_string(block) + ".adaln_proj";
        const auto modulation_begin = Clock::now();
        if (!ComputeModulation(prefix, kBlockModulationWidth, time_embedding,
                               block == 0, cancellation,
                               &ranked_modulations[block], error)) {
          return false;
        }
        base_telemetry.adaln_precompute_ms +=
            Milliseconds(modulation_begin, Clock::now());
      }
      block0_modulation_host = ranked_modulations[0];
      const auto final_begin = Clock::now();
      if (!ComputeModulation("final_layer.adaln_proj", kFinalModulationWidth,
                             time_embedding, true, cancellation,
                             &final_modulation_host, error)) {
        return false;
      }
      base_telemetry.adaln_precompute_ms +=
          Milliseconds(final_begin, Clock::now());

      CoreLoadResult loaded = core_future.get();
      const bool missing_block = std::ranges::any_of(
          loaded.sessions,
          [](const auto& session) { return session == nullptr; });
      if (!loaded.error.empty() || missing_block) {
        SetError(error, loaded.error.empty()
                            ? "MiniMax H3 core load did not return every block"
                            : std::move(loaded.error));
        return false;
      }
      base_telemetry.core_load_ms += loaded.load_ms;
      base_telemetry.lora_merge_ms += loaded.lora_merge_ms;
      base_telemetry.core_weight_bytes += loaded.weight_bytes;
      base_telemetry.scratch_bytes += loaded.scratch_bytes;
      base_telemetry.core_gemm_plan_validations += loaded.gemm_plan_validations;
      base_telemetry.cumulative_allocation_bytes +=
          loaded.cumulative_allocation_bytes;
      blocks = std::move(loaded.sessions);
      for (std::size_t index = 0; index < blocks.size(); ++index) {
        const auto prepare_begin = Clock::now();
        if (!blocks[index]->PrepareConstantsF32(ranked_modulations[index],
                                                rope_cos, rope_sin,
                                                cancellation, error)) {
          return false;
        }
        base_telemetry.core_load_ms +=
            Milliseconds(prepare_begin, Clock::now());
      }
      dense_adaln_time_embedding.Reset();
      return true;
    }

    blocks.reserve(selected_blocks.size());
    for (const std::size_t block : selected_blocks) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 core load cancelled");
        return false;
      }
      if (block < ranked_modulations.size() &&
          !ranked_modulations[block].empty()) {
        modulation = std::move(ranked_modulations[block]);
      } else {
        const std::string prefix =
            "blocks." + std::to_string(block) + ".adaln_proj";
        const auto modulation_begin = Clock::now();
        const bool select_plan =
            active_blocks == static_cast<int>(kDitBlocks) && block == 0;
        if (!ComputeModulation(prefix, kBlockModulationWidth, time_embedding,
                               select_plan, cancellation, &modulation, error)) {
          return false;
        }
        base_telemetry.adaln_precompute_ms +=
            Milliseconds(modulation_begin, Clock::now());
      }
      if (block == 0) {
        block0_modulation_host = modulation;
      }
      const auto load_begin = Clock::now();
      auto session = DitBlockSession::Create(
          *inventory,
          {.block_index = block,
           .rows = max_rows,
           .modulation_rows =
               static_cast<std::size_t>(time_rows.time_rows) * kDitModalities,
           .row_parallel_attention = row_parallel_attention,
           .validate_gemm_plans = blocks.empty(),
           .loras = loras},
          block_workspace, cancellation, error);
      if (session == nullptr ||
          !session->PrepareConstantsF32(modulation, rope_cos, rope_sin,
                                        cancellation, error)) {
        return false;
      }
      base_telemetry.core_load_ms += Milliseconds(load_begin, Clock::now());
      base_telemetry.lora_merge_ms += session->lora_merge_ms();
      base_telemetry.core_weight_bytes += session->weight_bytes();
      base_telemetry.scratch_bytes += session->activation_bytes();
      base_telemetry.core_gemm_plan_validations +=
          session->gemm_plan_validations();
      base_telemetry.cumulative_allocation_bytes +=
          session->weight_bytes() + session->activation_bytes();
      blocks.push_back(std::move(session));
    }
    const auto final_begin = Clock::now();
    if (!ComputeModulation("final_layer.adaln_proj", kFinalModulationWidth,
                           time_embedding, true, cancellation,
                           &final_modulation_host, error)) {
      return false;
    }
    base_telemetry.adaln_precompute_ms +=
        Milliseconds(final_begin, Clock::now());
    dense_adaln_time_embedding.Reset();
    return true;
  }

  bool LoadHeads(const CancellationToken* cancellation, std::string* error) {
    const TensorDescriptor* video_weight =
        RequireTensor(*inventory, "video_patch_proj.weight", DType::kFloat32,
                      {kDitHiddenSize, kH3VideoPatchWidth}, error);
    const TensorDescriptor* video_bias =
        RequireTensor(*inventory, "video_patch_proj.bias", DType::kFloat32,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* audio_weight =
        RequireTensor(*inventory, "audio_patch_proj.weight", DType::kFloat32,
                      {kDitHiddenSize, kH3AudioLatentChannels}, error);
    const TensorDescriptor* audio_bias =
        RequireTensor(*inventory, "audio_patch_proj.bias", DType::kFloat32,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* final_norm =
        RequireTensor(*inventory, "final_layer.norm.weight", DType::kBFloat16,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* final_video_weight_descriptor = RequireTensor(
        *inventory, "final_layer.video_out.weight", DType::kFloat32,
        {kH3VideoPatchWidth, kDitHiddenSize}, error);
    const TensorDescriptor* final_video_bias_descriptor =
        RequireTensor(*inventory, "final_layer.video_out.bias", DType::kFloat32,
                      {kH3VideoPatchWidth}, error);
    const TensorDescriptor* final_audio_weight_descriptor = RequireTensor(
        *inventory, "final_layer.audio_out.weight", DType::kFloat32,
        {kH3AudioLatentChannels, kDitHiddenSize}, error);
    const TensorDescriptor* final_audio_bias_descriptor =
        RequireTensor(*inventory, "final_layer.audio_out.bias", DType::kFloat32,
                      {kH3AudioLatentChannels}, error);
    if (video_weight == nullptr || video_bias == nullptr ||
        audio_weight == nullptr || audio_bias == nullptr ||
        final_norm == nullptr || final_video_weight_descriptor == nullptr ||
        final_video_bias_descriptor == nullptr ||
        final_audio_weight_descriptor == nullptr ||
        final_audio_bias_descriptor == nullptr) {
      return false;
    }
    if (!LoadF32(*video_weight, &video_patch_weight, cancellation, error) ||
        !ApplyFloat32Loras(*video_weight, &video_patch_weight, loras.get(),
                           stream, error) ||
        !LoadF32(*video_bias, &video_patch_bias, cancellation, error) ||
        !LoadF32(*audio_weight, &audio_patch_weight, cancellation, error) ||
        !ApplyFloat32Loras(*audio_weight, &audio_patch_weight, loras.get(),
                           stream, error) ||
        !LoadF32(*audio_bias, &audio_patch_bias, cancellation, error) ||
        !Load(*final_norm, &final_norm_weight, cancellation, error) ||
        !LoadF32(*final_video_weight_descriptor, &final_video_weight,
                 cancellation, error) ||
        !ApplyFloat32Loras(*final_video_weight_descriptor, &final_video_weight,
                           loras.get(), stream, error) ||
        !LoadF32(*final_video_bias_descriptor, &final_video_bias, cancellation,
                 error) ||
        !LoadF32(*final_audio_weight_descriptor, &final_audio_weight,
                 cancellation, error) ||
        !ApplyFloat32Loras(*final_audio_weight_descriptor, &final_audio_weight,
                           loras.get(), stream, error) ||
        !LoadF32(*final_audio_bias_descriptor, &final_audio_bias, cancellation,
                 error) ||
        !final_modulation.Allocate(
            final_modulation_host.size() * sizeof(std::uint16_t), error) ||
        !CopyAsync(final_modulation.data(), final_modulation_host.data(),
                   final_modulation.bytes(), hipMemcpyHostToDevice,
                   "copy H3 final modulation", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += final_modulation.bytes();
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 persistent heads", status));
      return false;
    }
    return true;
  }

  bool AllocateIo(std::string* error) {
    const std::size_t video_elements =
        std::max(VideoElements(), max_video_elements_capacity);
    const std::size_t audio_elements =
        std::max(AudioElements(), max_audio_elements_capacity);
    const std::size_t video_cap_rows =
        std::max(layout.video_target_rows, video_elements / kH3VideoPatchWidth);
    const std::size_t audio_cap_rows = std::max(
        layout.audio_target_rows, audio_elements / kH3AudioLatentChannels);
    const std::size_t cond_cap_rows =
        std::max(layout.video_condition_rows, max_condition_rows_capacity);
    const std::size_t condition_elements = cond_cap_rows * kH3VideoPatchWidth;
    const std::size_t audio_cond_cap_rows = std::max(
        layout.audio_condition_rows, max_audio_condition_rows_capacity);
    const std::size_t audio_condition_elements =
        audio_cond_cap_rows * kH3AudioLatentChannels;
    const std::size_t max_rows = MaxLayoutRows();
    const std::size_t hidden_elements = max_rows * kDitHiddenSize;
    const std::size_t maximum_projection_rows = std::max(
        {video_cap_rows, audio_cap_rows, cond_cap_rows, audio_cond_cap_rows});
    const auto bf16 = [](std::size_t elements) {
      return elements * sizeof(std::uint16_t);
    };
    const bool enable_teacache = !disable_teacache && blocks.size() >= 10U &&
                                 reuse_interval == 1 &&
                                 schedule.evaluations() >= 10;
    const auto alloc_teacache = [&](TeaCacheState* tc) {
      return tc->residual.Allocate(bf16(hidden_elements), error) &&
             tc->prev_sample.Allocate(
                 kTeaCacheSampleCount * sizeof(std::uint16_t), error) &&
             tc->audio_prev_sample.Allocate(
                 kTeaCacheSampleCount * sizeof(std::uint16_t), error) &&
             tc->metrics.Allocate(4U * sizeof(float), error);
    };
    if (!video_sample.Allocate(video_elements * sizeof(float), error) ||
        !audio_sample.Allocate(audio_elements * sizeof(float), error) ||
        (condition_elements != 0 &&
         (!condition_sample.Allocate(condition_elements * sizeof(float),
                                     error) ||
          !projected_video_condition.Allocate(
              bf16(cond_cap_rows * kDitHiddenSize), error))) ||
        (audio_condition_elements != 0 &&
         (!audio_condition_sample.Allocate(
              audio_condition_elements * sizeof(float), error) ||
          !projected_audio_condition.Allocate(
              bf16(audio_cond_cap_rows * kDitHiddenSize), error))) ||
        !projection_scratch_f32.Allocate(
            maximum_projection_rows * kDitHiddenSize * sizeof(float), error) ||
        !hidden_device.Allocate(bf16(hidden_elements), error) ||
        !block_row_map.Allocate(max_rows * sizeof(std::uint32_t), error) ||
        !video_velocity_f32.Allocate(video_elements * sizeof(float), error) ||
        !audio_velocity_f32.Allocate(audio_elements * sizeof(float), error) ||
        (cfg_scale > 1.0F && (!uncond_video_velocity_f32.Allocate(
                                  video_elements * sizeof(float), error) ||
                              !uncond_audio_velocity_f32.Allocate(
                                  audio_elements * sizeof(float), error))) ||
        (reuse_interval > 1 && !previous_video_velocity_f32.Allocate(
                                   video_elements * sizeof(float), error)) ||
        ((reuse_interval > 1 || schedule.evaluations() < 35) &&
         !previous_audio_velocity_f32.Allocate(audio_elements * sizeof(float),
                                               error)) ||
        (enable_teacache &&
         (!alloc_teacache(&cond_teacache) ||
          (cfg_scale > 1.0F && !alloc_teacache(&uncond_teacache))))) {
      return false;
    }
    video_rows_host.resize(VideoElements());
    audio_rows_host.resize(AudioElements());
    forward_history.reserve(static_cast<std::size_t>(schedule.evaluations()) +
                            16U);
    const std::array<const DeviceBuffer*, 27> buffers = {
        &video_sample,
        &audio_sample,
        &condition_sample,
        &audio_condition_sample,
        &projected_video_condition,
        &projected_audio_condition,
        &projection_scratch_f32,
        &hidden_device,
        &block_row_map,
        &video_velocity_f32,
        &audio_velocity_f32,
        &uncond_video_velocity_f32,
        &uncond_audio_velocity_f32,
        &uncond_rope_cos_device,
        &uncond_rope_sin_device,
        &cond_rope_cos_override,
        &cond_rope_sin_override,
        &previous_video_velocity_f32,
        &previous_audio_velocity_f32,
        &cond_teacache.residual,
        &cond_teacache.prev_sample,
        &cond_teacache.audio_prev_sample,
        &cond_teacache.metrics,
        &uncond_teacache.residual,
        &uncond_teacache.prev_sample,
        &uncond_teacache.audio_prev_sample,
        &uncond_teacache.metrics,
    };
    std::uint64_t bytes = projection_gemm.workspace_bytes();
    for (const DeviceBuffer* buffer : buffers) {
      bytes += buffer->bytes();
    }
    base_telemetry.persistent_bytes =
        base_telemetry.core_weight_bytes + video_patch_weight.bytes() +
        video_patch_bias.bytes() + audio_patch_weight.bytes() +
        audio_patch_bias.bytes() + final_norm_weight.bytes() +
        final_video_weight.bytes() + final_video_bias.bytes() +
        final_audio_weight.bytes() + final_audio_bias.bytes() +
        final_modulation.bytes() + bytes;
    base_telemetry.cumulative_allocation_bytes += bytes;
    base_telemetry.peak_live_bytes =
        base_telemetry.persistent_bytes + base_telemetry.scratch_bytes;
    base_telemetry.scratch_address =
        blocks.empty() ? 0 : blocks.front()->scratch_address();
    return true;
  }

  bool UploadLatents(std::span<const float> video_latent,
                     std::span<const float> audio_latent, std::string* error) {
    video_rows_host.resize(VideoElements());
    audio_rows_host.resize(AudioElements());
    if (!PatchifyVideo(video_latent, kH3VideoLatentChannels,
                       geometry.temporal.video_latent_frames,
                       geometry.latent_height, geometry.latent_width,
                       video_rows_host, error) ||
        !PackAudio(audio_latent, kH3AudioLatentChannels,
                   geometry.temporal.audio_latent_frames, audio_rows_host,
                   error) ||
        !CopyAsync(video_sample.data(), video_rows_host.data(),
                   video_rows_host.size() * sizeof(float),
                   hipMemcpyHostToDevice, "copy H3 video latent", error) ||
        !CopyAsync(audio_sample.data(), audio_rows_host.data(),
                   audio_rows_host.size() * sizeof(float),
                   hipMemcpyHostToDevice, "copy H3 audio latent", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 latent upload", status));
      return false;
    }
    return true;
  }

  // Anchor rows are frozen for the whole Euler trajectory (the reference
  // writes them once before the loop; updates touch generated rows only),
  // so they upload and project once before the loop instead of every step.
  bool UploadConditionRows(std::string* error) {
    projected_video_condition_rows = 0;
    projected_audio_condition_rows = 0;
    if (condition_rows_host.empty() && audio_condition_rows_host.empty()) {
      return true;
    }
    if (!condition_rows_host.empty()) {
      const std::size_t rows = condition_rows_host.size() / kH3VideoPatchWidth;
      if (!CopyAsync(condition_sample.data(), condition_rows_host.data(),
                     condition_rows_host.size() * sizeof(float),
                     hipMemcpyHostToDevice, "copy H3 keyframe anchor rows",
                     error) ||
          !projection_gemm.Run(
              video_patch_weight.As<float>(), condition_sample.As<float>(),
              projection_scratch_f32.As<float>(), rows, kDitHiddenSize,
              kH3VideoPatchWidth, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddBiasF32ToBf16(
          projection_scratch_f32.As<float>(), video_patch_bias.As<float>(),
          projected_video_condition.As<std::uint16_t>(),
          static_cast<std::uint32_t>(rows), kDitHiddenSize, stream);
      if (!CheckLaunch("pre-project H3 video condition rows", error)) {
        return false;
      }
      projected_video_condition_rows = rows;
    }
    if (!audio_condition_rows_host.empty()) {
      const std::size_t rows =
          audio_condition_rows_host.size() / kH3AudioLatentChannels;
      if (!CopyAsync(audio_condition_sample.data(),
                     audio_condition_rows_host.data(),
                     audio_condition_rows_host.size() * sizeof(float),
                     hipMemcpyHostToDevice, "copy H3 audio reference rows",
                     error) ||
          !projection_gemm.Run(audio_patch_weight.As<float>(),
                               audio_condition_sample.As<float>(),
                               projection_scratch_f32.As<float>(), rows,
                               kDitHiddenSize, kH3AudioLatentChannels, stream,
                               error)) {
        return false;
      }
      dit_ops::LaunchAddBiasF32ToBf16(
          projection_scratch_f32.As<float>(), audio_patch_bias.As<float>(),
          projected_audio_condition.As<std::uint16_t>(),
          static_cast<std::uint32_t>(rows), kDitHiddenSize, stream);
      if (!CheckLaunch("pre-project H3 audio condition rows", error)) {
        return false;
      }
      projected_audio_condition_rows = rows;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 anchor upload", status));
      return false;
    }
    return true;
  }

  bool ForwardDevice(int step, const CancellationToken* cancellation,
                     bool read_velocity, DenoiserVelocity* velocity,
                     std::string* error, bool use_uncond = false) {
    if (step < 0 || step >= schedule.evaluations()) {
      SetError(error, "MiniMax H3 denoiser step is out of range");
      return false;
    }
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 denoiser cancelled before forward");
      return false;
    }
    const auto begin = Clock::now();
    const PackedLayout& active_layout = use_uncond ? uncond_layout : layout;
    const std::vector<std::uint16_t>& active_refined =
        use_uncond ? uncond_refined_text_host : refined_text_host;
    const std::vector<std::uint32_t>& active_row_map =
        use_uncond ? uncond_row_maps[static_cast<std::size_t>(step)]
                   : row_maps[static_cast<std::size_t>(step)];
    const float* active_rope_cos_f32 =
        use_uncond ? uncond_rope_cos_device.As<float>()
                   : (cond_rope_cos_override.bytes() != 0
                          ? cond_rope_cos_override.As<float>()
                          : nullptr);
    const float* active_rope_sin_f32 =
        use_uncond ? uncond_rope_sin_device.As<float>()
                   : (cond_rope_sin_override.bytes() != 0
                          ? cond_rope_sin_override.As<float>()
                          : nullptr);
    DeviceBuffer& out_video_velocity =
        use_uncond ? uncond_video_velocity_f32 : video_velocity_f32;
    DeviceBuffer& out_audio_velocity =
        use_uncond ? uncond_audio_velocity_f32 : audio_velocity_f32;

    const std::size_t condition_offset =
        active_layout.text_rows * kDitHiddenSize;
    const std::size_t audio_cond_offset =
        (active_layout.text_rows + active_layout.video_condition_rows) *
        kDitHiddenSize;
    const std::size_t audio_offset =
        (active_layout.text_rows + active_layout.video_condition_rows +
         active_layout.audio_condition_rows) *
        kDitHiddenSize;
    const std::size_t video_offset =
        (active_layout.text_rows + active_layout.video_condition_rows +
         active_layout.audio_condition_rows + active_layout.audio_target_rows) *
        kDitHiddenSize;
    // Compose the token sequence directly in its first trunk input buffer.
    // Separate projected-token allocations and D2D copies serve no purpose.
    if (!projection_gemm.Run(
            video_patch_weight.As<float>(), video_sample.As<float>(),
            projection_scratch_f32.As<float>(), active_layout.video_target_rows,
            kDitHiddenSize, kH3VideoPatchWidth, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasF32ToBf16(
        projection_scratch_f32.As<float>(), video_patch_bias.As<float>(),
        hidden_device.As<std::uint16_t>() + video_offset,
        static_cast<std::uint32_t>(active_layout.video_target_rows),
        kDitHiddenSize, stream);
    if (!projection_gemm.Run(
            audio_patch_weight.As<float>(), audio_sample.As<float>(),
            projection_scratch_f32.As<float>(), active_layout.audio_target_rows,
            kDitHiddenSize, kH3AudioLatentChannels, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasF32ToBf16(
        projection_scratch_f32.As<float>(), audio_patch_bias.As<float>(),
        hidden_device.As<std::uint16_t>() + audio_offset,
        static_cast<std::uint32_t>(active_layout.audio_target_rows),
        kDitHiddenSize, stream);
    if (active_layout.video_condition_rows != 0) {
      if (projected_video_condition_rows >=
          active_layout.video_condition_rows) {
        if (!CopyAsync(hidden_device.As<std::uint16_t>() + condition_offset,
                       projected_video_condition.data(),
                       active_layout.video_condition_rows * kDitHiddenSize *
                           sizeof(std::uint16_t),
                       hipMemcpyDeviceToDevice,
                       "copy pre-projected H3 video condition rows", error)) {
          return false;
        }
      } else {
        if (!projection_gemm.Run(
                video_patch_weight.As<float>(), condition_sample.As<float>(),
                projection_scratch_f32.As<float>(),
                active_layout.video_condition_rows, kDitHiddenSize,
                kH3VideoPatchWidth, stream, error)) {
          return false;
        }
        dit_ops::LaunchAddBiasF32ToBf16(
            projection_scratch_f32.As<float>(), video_patch_bias.As<float>(),
            hidden_device.As<std::uint16_t>() + condition_offset,
            static_cast<std::uint32_t>(active_layout.video_condition_rows),
            kDitHiddenSize, stream);
      }
    }
    if (active_layout.audio_condition_rows != 0) {
      if (projected_audio_condition_rows >=
          active_layout.audio_condition_rows) {
        if (!CopyAsync(hidden_device.As<std::uint16_t>() + audio_cond_offset,
                       projected_audio_condition.data(),
                       active_layout.audio_condition_rows * kDitHiddenSize *
                           sizeof(std::uint16_t),
                       hipMemcpyDeviceToDevice,
                       "copy pre-projected H3 audio condition rows", error)) {
          return false;
        }
      } else {
        if (!projection_gemm.Run(audio_patch_weight.As<float>(),
                                 audio_condition_sample.As<float>(),
                                 projection_scratch_f32.As<float>(),
                                 active_layout.audio_condition_rows,
                                 kDitHiddenSize, kH3AudioLatentChannels, stream,
                                 error)) {
          return false;
        }
        dit_ops::LaunchAddBiasF32ToBf16(
            projection_scratch_f32.As<float>(), audio_patch_bias.As<float>(),
            hidden_device.As<std::uint16_t>() + audio_cond_offset,
            static_cast<std::uint32_t>(active_layout.audio_condition_rows),
            kDitHiddenSize, stream);
      }
    }
    const std::size_t text_bytes =
        active_refined.size() * sizeof(std::uint16_t);
    if (!CheckLaunch("H3 patch projections", error) ||
        !CopyAsync(hidden_device.data(), active_refined.data(), text_bytes,
                   hipMemcpyHostToDevice, "copy H3 refined text", error) ||
        !CopyAsync(block_row_map.data(), active_row_map.data(),
                   active_row_map.size() * sizeof(std::uint32_t),
                   hipMemcpyHostToDevice, "copy H3 block row map", error)) {
      return false;
    }

    std::uint64_t block_dispatches = 0;
    // A block consumes its input before producing the final gated residual;
    // carry the trunk in place instead of reserving a second full hidden state.
    std::uint16_t* hidden_input = hidden_device.As<std::uint16_t>();
    const std::size_t active_elements = active_layout.rows() * kDitHiddenSize;
    const std::size_t audio_elements =
        bypass_teacache_audio
            ? 0U
            : (active_layout.audio_target_rows * kDitHiddenSize);
    const DitAttentionHints& active_attention_hints =
        use_uncond ? uncond_attention_hints : attention_hints;
    const float step_video_sigma =
        schedule.video[static_cast<std::size_t>(step)];
    DitAttentionHints step_attention_hints = active_attention_hints;
    const int total_evals = schedule.evaluations();
    const int early_dense_steps = total_evals >= 12 ? 2 : 1;
    const int late_dense_steps = total_evals >= 12 ? 2 : 1;
    if (use_uncond && step >= 2) {
      step_attention_hints.force_dense = false;
    } else if (!use_uncond && !step_attention_hints.force_dense &&
               (step < early_dense_steps ||
                (total_evals >= 16 && step_video_sigma < 0.25F) ||
                step + late_dense_steps >= total_evals)) {
      // Force exact dense attention during early anatomy/face anchoring and
      // final detail polish steps. Middle sparse steps still keep the first
      // two and last two transformer blocks dense below.
      step_attention_hints.force_dense = true;
    }
    const auto hints_for_block = [&](std::size_t block_idx) {
      DitAttentionHints h = step_attention_hints;
      if (!use_uncond && !h.force_dense &&
          (block_idx < 2U || block_idx + 2U >= blocks.size())) {
        h.force_dense = true;
      }
      return h;
    };
    TeaCacheState& tc = use_uncond ? uncond_teacache : cond_teacache;
    const bool use_teacache =
        !use_uncond && !disable_teacache && !read_velocity &&
        tc.residual.bytes() == hidden_device.bytes() && blocks.size() >= 10U &&
        schedule.evaluations() >= 10;
    if (use_teacache) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 denoiser cancelled before block 0");
        return false;
      }
      DitBlockTelemetry block0_telemetry;
      if (!blocks[0]->RunPreparedDevice(
              hidden_input, block_row_map.As<std::uint32_t>(), hidden_input,
              static_cast<void*>(stream), false, true, cancellation,
              &block0_telemetry, error, active_layout.rows(), nullptr, nullptr,
              hints_for_block(0U), active_rope_cos_f32, active_rope_sin_f32)) {
        return false;
      }
      block_dispatches += block0_telemetry.dispatches;

      bool skip_remaining = false;
      const float teacache_video_sigma = step_video_sigma;
      const int tail_protect = std::max(5, schedule.evaluations() / 6);
      const bool protected_step =
          step < 2 || step + tail_protect >= schedule.evaluations() ||
          teacache_video_sigma < 0.40F;
      if (!protected_step && tc.valid) {
        TeaCacheSampleDeltaKernel<<<1, 256, 0, stream>>>(
            hidden_input, tc.prev_sample.As<std::uint16_t>(),
            tc.metrics.As<float>(), active_elements);
        if (audio_elements > 0U) {
          TeaCacheSampleDeltaKernel<<<1, 256, 0, stream>>>(
              hidden_input + audio_offset,
              tc.audio_prev_sample.As<std::uint16_t>(),
              tc.metrics.As<float>() + 2, audio_elements);
        }
        float metrics[4]{0.0F, 0.0F, 0.0F, 0.0F};
        const std::size_t copy_bytes =
            audio_elements > 0U ? 4U * sizeof(float) : 2U * sizeof(float);
        if (!CheckLaunch("H3 TeaCache sample delta", error) ||
            !CopyAsync(metrics, tc.metrics.data(), copy_bytes,
                       hipMemcpyDeviceToHost, "read H3 TeaCache metrics",
                       error)) {
          return false;
        }
        const hipError_t tc_sync = hipStreamSynchronize(stream);
        if (tc_sync != hipSuccess) {
          SetError(error, HipError("synchronize H3 TeaCache metrics", tc_sync));
          return false;
        }
        const float rel_l1 =
            metrics[1] > 1.0e-6F ? metrics[0] / metrics[1] : 1.0F;
        const float audio_rel_l1 =
            audio_elements == 0U
                ? 0.0F
                : (metrics[3] > 1.0e-6F ? metrics[2] / metrics[3] : 1.0F);
        tc.accum += rel_l1;
        const bool early_anatomy = teacache_video_sigma >= 0.70F;
        const float max_accum = early_anatomy ? 0.08F : 0.12F;
        const float max_audio_l1 = early_anatomy ? 0.06F : 0.09F;
        const int max_consec_skips = early_anatomy ? 1 : 2;
        if (tc.accum < max_accum && audio_rel_l1 < max_audio_l1 &&
            tc.consecutive_skips < max_consec_skips) {
          skip_remaining = true;
          ++tc.consecutive_skips;
        }
      }

      if (skip_remaining) {
        constexpr std::uint32_t kThreads = 256U;
        const std::uint32_t grid = static_cast<std::uint32_t>(
            (active_elements + kThreads - 1U) / kThreads);
        TeaCacheAddBf16Kernel<<<grid, kThreads, 0, stream>>>(
            hidden_input, tc.residual.As<std::uint16_t>(), active_elements);
        if (!CheckLaunch("H3 TeaCache add residual", error)) {
          return false;
        }
        ++block_dispatches;
        ++base_telemetry.teacache_skips;
      } else {
        if (!CopyAsync(tc.residual.data(), hidden_input,
                       active_elements * sizeof(std::uint16_t),
                       hipMemcpyDeviceToDevice,
                       "snapshot H3 TeaCache block0 hidden", error)) {
          return false;
        }
        if (protected_step || !tc.valid) {
          TeaCacheSnapshotKernel<<<(kTeaCacheSampleCount + 255U) / 256U, 256U,
                                   0, stream>>>(
              hidden_input, tc.prev_sample.As<std::uint16_t>(),
              active_elements);
          if (audio_elements > 0U) {
            TeaCacheSnapshotKernel<<<(kTeaCacheSampleCount + 255U) / 256U, 256U,
                                     0, stream>>>(
                hidden_input + audio_offset,
                tc.audio_prev_sample.As<std::uint16_t>(), audio_elements);
          }
          if (!CheckLaunch("H3 TeaCache snapshot", error)) {
            return false;
          }
        }
        for (std::size_t block = 1; block < blocks.size(); ++block) {
          if (IsCancelled(cancellation)) {
            SetError(error, "MiniMax H3 denoiser cancelled after block " +
                                std::to_string(block));
            return false;
          }
          DitBlockTelemetry block_telemetry;
          if (!blocks[block]->RunPreparedDevice(
                  hidden_input, block_row_map.As<std::uint32_t>(), hidden_input,
                  static_cast<void*>(stream), true, block + 1U < blocks.size(),
                  cancellation, &block_telemetry, error, active_layout.rows(),
                  nullptr, nullptr, hints_for_block(block), active_rope_cos_f32,
                  active_rope_sin_f32)) {
            return false;
          }
          block_dispatches += block_telemetry.dispatches;
        }
        constexpr std::uint32_t kThreads = 256U;
        const std::uint32_t grid = static_cast<std::uint32_t>(
            (active_elements + kThreads - 1U) / kThreads);
        TeaCacheSubBf16Kernel<<<grid, kThreads, 0, stream>>>(
            hidden_input, tc.residual.As<std::uint16_t>(), active_elements);
        if (!CheckLaunch("H3 TeaCache compute residual", error)) {
          return false;
        }
        tc.valid = true;
        tc.accum = 0.0F;
        tc.consecutive_skips = 0;
      }
    } else {
      for (std::size_t block = 0; block < blocks.size(); ++block) {
        if (IsCancelled(cancellation)) {
          SetError(error, "MiniMax H3 denoiser cancelled after block " +
                              std::to_string(block));
          return false;
        }
        DitBlockTelemetry block_telemetry;
        if (!blocks[block]->RunPreparedDevice(
                hidden_input, block_row_map.As<std::uint32_t>(), hidden_input,
                static_cast<void*>(stream), block != 0,
                block + 1U < blocks.size(), cancellation, &block_telemetry,
                error, active_layout.rows(), nullptr, nullptr,
                hints_for_block(block), active_rope_cos_f32,
                active_rope_sin_f32)) {
          return false;
        }
        block_dispatches += block_telemetry.dispatches;
      }
    }

    dit_ops::LaunchFinalAdaLn(
        hidden_input + audio_offset, final_norm_weight.As<std::uint16_t>(),
        final_modulation.As<std::uint16_t>(), time_rows.audio_rows[step],
        projection_scratch_f32.As<float>(),
        static_cast<std::uint32_t>(active_layout.audio_target_rows),
        kDitHiddenSize, kFinalModulationSlots, 0, 1, kDitNormEpsilon, stream);
    if (!CheckLaunch("H3 final audio normalization", error) ||
        !projection_gemm.Run(
            final_audio_weight.As<float>(), projection_scratch_f32.As<float>(),
            out_audio_velocity.As<float>(), active_layout.audio_target_rows,
            kH3AudioLatentChannels, kDitHiddenSize, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasF32(
        out_audio_velocity.As<float>(), final_audio_bias.As<float>(),
        static_cast<std::uint32_t>(active_layout.audio_target_rows),
        kH3AudioLatentChannels, stream);
    dit_ops::LaunchFinalAdaLn(
        hidden_input + video_offset, final_norm_weight.As<std::uint16_t>(),
        final_modulation.As<std::uint16_t>(), time_rows.video_rows[step],
        projection_scratch_f32.As<float>(),
        static_cast<std::uint32_t>(active_layout.video_target_rows),
        kDitHiddenSize, kFinalModulationSlots, 0, 1, kDitNormEpsilon, stream);
    if (!CheckLaunch("H3 final video normalization", error) ||
        !projection_gemm.Run(
            final_video_weight.As<float>(), projection_scratch_f32.As<float>(),
            out_video_velocity.As<float>(), active_layout.video_target_rows,
            kH3VideoPatchWidth, kDitHiddenSize, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasF32(
        out_video_velocity.As<float>(), final_video_bias.As<float>(),
        static_cast<std::uint32_t>(active_layout.video_target_rows),
        kH3VideoPatchWidth, stream);
    if (!CheckLaunch("H3 final velocity heads", error)) {
      return false;
    }
    if (read_velocity) {
      const std::size_t v_elems = VideoElements();
      const std::size_t a_elems = AudioElements();
      if (velocity == nullptr || velocity->video.size() != v_elems ||
          velocity->audio.size() != a_elems) {
        SetError(error, "MiniMax H3 velocity output shape differs");
        return false;
      }
      if (!CopyAsync(velocity->video.data(), video_velocity_f32.data(),
                     v_elems * sizeof(float), hipMemcpyDeviceToHost,
                     "read H3 video velocity", error) ||
          !CopyAsync(velocity->audio.data(), audio_velocity_f32.data(),
                     a_elems * sizeof(float), hipMemcpyDeviceToHost,
                     "read H3 audio velocity", error)) {
        return false;
      }
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 full forward", status));
      return false;
    }
    if (read_velocity && (!IsFinite(velocity->video, "video_velocity",
                                    &base_telemetry.first_non_finite) ||
                          !IsFinite(velocity->audio, "audio_velocity",
                                    &base_telemetry.first_non_finite))) {
      SetError(error, "MiniMax H3 forward produced non-finite velocity");
      return false;
    }
    forward_history.push_back(Milliseconds(begin, Clock::now()));
    // Two patch projections and their casts; two final norms, projections
    // and biases. Memory copies are not model-kernel dispatches.
    base_telemetry.dispatches += 4 + block_dispatches + 6;
    return true;
  }

  void PublishTelemetry(DenoiserTelemetry* telemetry) const {
    if (telemetry == nullptr) {
      return;
    }
    *telemetry = base_telemetry;
    telemetry->forward_ms = forward_history;
  }
};

namespace {

DitAttentionHints BuildDitAttentionHints(
    const PackedLayout& l, std::span<const ConditionBlock> cond_blocks,
    bool dense) {
  std::size_t prefix = l.text_rows;
  bool hit_video_ref = false;
  if (!cond_blocks.empty()) {
    for (const ConditionBlock& cb : cond_blocks) {
      if (cb.latent_frames > 1) {
        hit_video_ref = true;
        break;
      }
      prefix += static_cast<std::size_t>(cb.latent_height / 2) *
                static_cast<std::size_t>(cb.latent_width / 2);
    }
  } else if (l.video_condition_rows > 0) {
    prefix += l.video_condition_rows;
  }
  if (!hit_video_ref && l.audio_condition_rows > 0) {
    prefix += l.audio_condition_rows;
  }
  if (cond_blocks.empty() && l.video_condition_rows == 0 &&
      l.audio_condition_rows == 0) {
    prefix += l.audio_target_rows;
  }
  DitAttentionHints hints;
  hints.protected_prefix_rows = std::max<std::size_t>(2048U, prefix);
  hints.audio_begin_row =
      l.text_rows + l.video_condition_rows + l.audio_condition_rows;
  hints.audio_end_row = hints.audio_begin_row + l.audio_target_rows;
  hints.video_begin_row = hints.audio_end_row;
  hints.video_frame_rows = static_cast<std::size_t>(l.latent_height / 2) *
                           static_cast<std::size_t>(l.latent_width / 2);
  hints.force_dense = dense;
  return hints;
}

std::optional<PackedLayout> BuildConditioningLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    const DenoiserConditioning& conditioning, double target_origin,
    std::string* error) {
  if (!conditioning.condition_blocks.empty() ||
      !conditioning.audio_condition_blocks.empty()) {
    return BuildReferenceLayout(
        text_rows, geometry, conditioning.condition_blocks,
        conditioning.audio_condition_blocks, target_origin, error);
  }
  if (!conditioning.anchor_temporal.empty()) {
    return BuildKeyframeLayout(text_rows, geometry,
                               conditioning.anchor_temporal, error);
  }
  return BuildTextOnlyLayout(text_rows, geometry, error);
}

}  // namespace

DenoiserSession::DenoiserSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DenoiserSession::~DenoiserSession() = default;
DenoiserSession::DenoiserSession(DenoiserSession&&) noexcept = default;
DenoiserSession& DenoiserSession::operator=(DenoiserSession&&) noexcept =
    default;

std::unique_ptr<DenoiserSession> DenoiserSession::Create(
    const ModelInventory& inventory, const DenoiserOptions& options,
    const DenoiserConditioning& conditioning,
    const CancellationToken* cancellation, DenoiserTelemetry* telemetry,
    std::string* error) {
  const auto setup_begin = Clock::now();
  const Faults faults_before = ReadFaults();
  const bool has_anchors = !conditioning.anchor_temporal.empty();
  const bool has_blocks = !conditioning.condition_blocks.empty();
  const bool has_audio_blocks = !conditioning.audio_condition_blocks.empty();
  const bool video_conditioned = has_anchors || has_blocks;
  const bool conditioned = video_conditioned || has_audio_blocks;
  const bool use_cfg = options.cfg_scale > 1.0F;
  if (options.evaluations < 2 || options.evaluations > kH3MaximumEvaluations ||
      options.active_blocks < 3 ||
      options.active_blocks > static_cast<int>(kDitBlocks) ||
      options.reuse_interval < 1 || options.reuse_interval > 32 ||
      !std::isfinite(options.cfg_scale) || options.cfg_scale < 1.0F ||
      options.cfg_scale > 20.0F || options.text_rows == 0 ||
      conditioning.layer50.size() !=
          options.text_rows * kH3TextConditionWidth ||
      (!conditioning.tags.empty() &&
       conditioning.tags.size() != options.text_rows) ||
      (use_cfg &&
       (options.uncond_text_rows == 0 ||
        conditioning.uncond_layer50.size() !=
            options.uncond_text_rows * kH3TextConditionWidth ||
        (!conditioning.uncond_tags.empty() &&
         conditioning.uncond_tags.size() != options.uncond_text_rows))) ||
      (has_anchors && (has_blocks || has_audio_blocks)) ||
      (video_conditioned != (options.condition_video_rows != 0)) ||
      conditioning.condition_rows.size() !=
          options.condition_video_rows * kH3VideoPatchWidth ||
      (has_audio_blocks != (options.condition_audio_rows != 0)) ||
      conditioning.audio_condition_rows.size() !=
          options.condition_audio_rows * kH3AudioLatentChannels ||
      (options.custom_schedule.has_value() &&
       options.custom_schedule->evaluations() != options.evaluations) ||
      IsCancelled(cancellation)) {
    SetError(error, "invalid MiniMax H3 denoiser creation arguments");
    return nullptr;
  }
  const bool has_hyperflow =
      options.loras != nullptr && options.loras->hyperflow.has_value();
  const int effective_reuse_interval =
      has_hyperflow ? 1 : options.reuse_interval;
  const double target_origin = conditioning.target_temporal_origin > 0.0
                                   ? conditioning.target_temporal_origin
                                   : static_cast<double>(options.text_rows);
  auto layout = BuildConditioningLayout(options.text_rows, options.geometry,
                                        conditioning, target_origin, error);
  std::optional<SigmaSchedule> schedule;
  if (options.custom_schedule.has_value()) {
    schedule = options.custom_schedule;
  } else if (has_hyperflow) {
    const auto& hf = *options.loras->hyperflow;
    schedule = BuildHyperFlowSchedule(hf.sigmas, hf.video_shift, hf.audio_shift,
                                      error);
    if (schedule && schedule->evaluations() != options.evaluations) {
      SetError(error,
               "MiniMax H3 HyperFlow schedule requires " +
                   std::to_string(schedule->evaluations()) +
                   " evaluations, got " + std::to_string(options.evaluations));
      return nullptr;
    }
  } else {
    schedule =
        BuildServingSchedule(options.evaluations, options.geometry, error);
  }
  if (!layout || !schedule) {
    return nullptr;
  }
  if ((video_conditioned &&
       layout->video_condition_rows != options.condition_video_rows) ||
      (has_audio_blocks &&
       layout->audio_condition_rows != options.condition_audio_rows)) {
    SetError(error, "MiniMax H3 anchor rows differ from the packed layout");
    return nullptr;
  }
  const bool reserve_video_cond =
      video_conditioned || options.max_condition_rows_capacity > 0;
  const bool reserve_audio_cond =
      has_audio_blocks || options.max_audio_condition_rows_capacity > 0;
  const bool need_cond_schedule =
      conditioned || reserve_video_cond || reserve_audio_cond;
  auto time_rows =
      has_hyperflow
          ? BuildTwoTimeRowSchedule(*schedule, reserve_video_cond,
                                    reserve_audio_cond, error)
          : (need_cond_schedule
                 ? BuildConditionedTimeRowSchedule(
                       *schedule, reserve_video_cond, reserve_audio_cond, error)
                 : BuildTimeRowSchedule(*schedule, error));
  if (!time_rows) {
    return nullptr;
  }
  auto euler_plan =
      BuildEulerPlan(*schedule, effective_reuse_interval, error);
  if (!euler_plan) {
    return nullptr;
  }
  std::optional<PackedLayout> uncond_layout;
  if (use_cfg) {
    const double uncond_origin =
        conditioning.uncond_target_temporal_origin > 0.0
            ? conditioning.uncond_target_temporal_origin
            : static_cast<double>(options.uncond_text_rows);
    const std::span<const ConditionBlock> uncond_blocks =
        !conditioning.uncond_condition_blocks.empty()
            ? conditioning.uncond_condition_blocks
            : conditioning.condition_blocks;
    const std::span<const AudioConditionBlock> uncond_audio_blocks =
        !conditioning.uncond_audio_condition_blocks.empty()
            ? conditioning.uncond_audio_condition_blocks
            : conditioning.audio_condition_blocks;
    const std::span<const double> uncond_anchors =
        !conditioning.uncond_anchor_temporal.empty()
            ? conditioning.uncond_anchor_temporal
            : conditioning.anchor_temporal;
    uncond_layout =
        (has_blocks || has_audio_blocks)
            ? BuildReferenceLayout(options.uncond_text_rows, options.geometry,
                                   uncond_blocks, uncond_audio_blocks,
                                   uncond_origin, error)
            : (has_anchors ? BuildKeyframeLayout(options.uncond_text_rows,
                                                 options.geometry,
                                                 uncond_anchors, error)
                           : BuildTextOnlyLayout(options.uncond_text_rows,
                                                 options.geometry, error));
    if (!uncond_layout) {
      return nullptr;
    }
  }
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  impl->geometry = options.geometry;
  impl->layout = std::move(*layout);
  if (use_cfg) {
    impl->uncond_layout = std::move(*uncond_layout);
  }
  impl->schedule = std::move(*schedule);
  impl->time_rows = std::move(*time_rows);
  impl->euler_plan = std::move(*euler_plan);
  impl->active_blocks = options.active_blocks;
  impl->reuse_interval = effective_reuse_interval;
  impl->row_parallel_attention = options.row_parallel_attention;
  impl->disable_teacache = options.disable_teacache || has_hyperflow;
  impl->dense_attention = options.dense_attention;
  impl->cfg_scale = options.cfg_scale;
  impl->hf_detail_boost = options.hf_detail_boost;
  impl->hf_detail_start_ratio = options.hf_detail_start_ratio;
  impl->max_rows_capacity = options.max_rows_capacity;
  impl->max_condition_rows_capacity = options.max_condition_rows_capacity;
  impl->max_audio_condition_rows_capacity =
      options.max_audio_condition_rows_capacity;
  impl->max_video_elements_capacity = options.max_video_elements_capacity;
  impl->max_audio_elements_capacity = options.max_audio_elements_capacity;
  impl->attention_hints = BuildDitAttentionHints(
      impl->layout, conditioning.condition_blocks, options.dense_attention);
  if (use_cfg) {
    const std::span<const ConditionBlock> uncond_blocks =
        !conditioning.uncond_condition_blocks.empty()
            ? conditioning.uncond_condition_blocks
            : conditioning.condition_blocks;
    impl->uncond_attention_hints = BuildDitAttentionHints(
        impl->uncond_layout, uncond_blocks, options.dense_attention);
  }
  impl->loras = options.loras;
  impl->base_telemetry.row_parallel_attention = options.row_parallel_attention;
  impl->text_tags.assign(conditioning.tags.begin(), conditioning.tags.end());
  if (impl->text_tags.empty()) {
    impl->text_tags.assign(options.text_rows, 1);
  }
  impl->condition_rows_host.assign(conditioning.condition_rows.begin(),
                                   conditioning.condition_rows.end());
  impl->audio_condition_rows_host.assign(
      conditioning.audio_condition_rows.begin(),
      conditioning.audio_condition_rows.end());
  impl->row_maps.reserve(static_cast<std::size_t>(options.evaluations));
  for (int step = 0; step < options.evaluations; ++step) {
    auto rows = BuildModulationRowMap(impl->time_rows, step, impl->layout,
                                      impl->text_tags, error);
    if (!rows) {
      return nullptr;
    }
    impl->row_maps.push_back(std::move(*rows));
  }
  if (use_cfg) {
    impl->uncond_text_tags.assign(conditioning.uncond_tags.begin(),
                                  conditioning.uncond_tags.end());
    if (impl->uncond_text_tags.empty()) {
      impl->uncond_text_tags.assign(options.uncond_text_rows, 1);
    }
    impl->uncond_row_maps.reserve(
        static_cast<std::size_t>(options.evaluations));
    for (int step = 0; step < options.evaluations; ++step) {
      auto rows =
          BuildModulationRowMap(impl->time_rows, step, impl->uncond_layout,
                                impl->uncond_text_tags, error);
      if (!rows) {
        return nullptr;
      }
      impl->uncond_row_maps.push_back(std::move(*rows));
    }
  }
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  hipError_t status =
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  if (status == hipSuccess) {
    status = hipHostMalloc(&impl->staging, kWeightStagingBytes,
                           hipHostMallocDefault);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("create MiniMax H3 denoiser resources", status));
    return nullptr;
  }
  const bool has_references =
      !conditioning.condition_blocks.empty() ||
      !conditioning.audio_condition_rows.empty();
  if (!impl->RefineText(conditioning.layer50, impl->layout.text_rows,
                        &impl->refined_text_host, cancellation, error,
                        has_references) ||
      (use_cfg && !impl->RefineText(conditioning.uncond_layer50,
                                    impl->uncond_layout.text_rows,
                                    &impl->uncond_refined_text_host,
                                    cancellation, error, has_references)) ||
      !impl->BuildBlocks(cancellation, error) ||
      !impl->LoadHeads(cancellation, error) || !impl->AllocateIo(error) ||
      !impl->UploadConditionRows(error)) {
    return nullptr;
  }
  if (!options.s3_corrector_path.empty()) {
    impl->s3_corrector = S3CorrectorSession::Create(
        options.s3_corrector_path, conditioning.layer50, impl->layout.text_rows,
        impl->geometry, cancellation, error);
    if (!impl->s3_corrector) {
      return nullptr;
    }
  }
  // Text refinement and modulation precomputation are complete. Inference
  // uses the blocks' shared handle and the FP32 projection handle.
  impl->gemm.Reset();
  (void)hipHostFree(impl->staging);
  impl->staging = nullptr;
  impl->base_telemetry.setup_ms = Milliseconds(setup_begin, Clock::now());
  const Faults faults_after = ReadFaults();
  impl->base_telemetry.minor_page_faults =
      faults_after.minor - faults_before.minor;
  impl->base_telemetry.major_page_faults =
      faults_after.major - faults_before.major;
  impl->base_telemetry.swap_bytes = ReadSwapBytes();
  impl->PublishTelemetry(telemetry);
  return std::unique_ptr<DenoiserSession>(new DenoiserSession(std::move(impl)));
}

bool DenoiserSession::Forward(int step, std::span<const float> video_latent,
                              std::span<const float> audio_latent,
                              const CancellationToken* cancellation,
                              DenoiserVelocity* velocity,
                              DenoiserTelemetry* telemetry,
                              std::string* error) {
  const Faults faults_before = ReadFaults();
  if (impl_ == nullptr || velocity == nullptr) {
    SetError(error, "invalid MiniMax H3 forward output");
    return false;
  }
  velocity->video.resize(impl_->VideoElements());
  velocity->audio.resize(impl_->AudioElements());
  if (!impl_->UploadLatents(video_latent, audio_latent, error) ||
      !impl_->ForwardDevice(step, cancellation, true, velocity, error)) {
    return false;
  }
  std::swap(velocity->video, impl_->video_rows_host);
  std::swap(velocity->audio, impl_->audio_rows_host);
  if (!UnpatchifyVideo(impl_->video_rows_host, kH3VideoLatentChannels,
                       impl_->geometry.temporal.video_latent_frames,
                       impl_->geometry.latent_height,
                       impl_->geometry.latent_width, velocity->video, error) ||
      !UnpackAudio(impl_->audio_rows_host, kH3AudioLatentChannels,
                   impl_->geometry.temporal.audio_latent_frames,
                   velocity->audio, error)) {
    return false;
  }
  const Faults faults_after = ReadFaults();
  impl_->base_telemetry.minor_page_faults +=
      faults_after.minor - faults_before.minor;
  impl_->base_telemetry.major_page_faults +=
      faults_after.major - faults_before.major;
  impl_->base_telemetry.swap_bytes =
      std::max(impl_->base_telemetry.swap_bytes, ReadSwapBytes());
  impl_->PublishTelemetry(telemetry);
  return true;
}

bool DenoiserSession::Denoise(std::span<float> video_latent,
                              std::span<float> audio_latent,
                              const CancellationToken* cancellation,
                              DenoiserTelemetry* telemetry,
                              std::string* error) {
  return DenoiseWithProgress(video_latent, audio_latent, cancellation, nullptr,
                             nullptr, telemetry, error);
}

bool DenoiserSession::DenoiseWithProgress(
    std::span<float> video_latent, std::span<float> audio_latent,
    const CancellationToken* cancellation, DenoiserProgress progress,
    void* progress_opaque, DenoiserTelemetry* telemetry, std::string* error) {
  return DenoiseWithCheckpoints(video_latent, audio_latent, 0, nullptr,
                                cancellation, progress, progress_opaque,
                                nullptr, nullptr, telemetry, error);
}

bool DenoiserSession::DenoiseWithCheckpoints(
    std::span<float> video_latent, std::span<float> audio_latent,
    int start_step, const DenoiserCheckpointState* initial_state,
    const CancellationToken* cancellation, DenoiserProgress progress,
    void* progress_opaque, DenoiserStepCheckpoint step_checkpoint,
    void* step_checkpoint_opaque, DenoiserTelemetry* telemetry,
    std::string* error, const DrivenAudioConfig* driven_audio,
    const DrivenVideoConfig* driven_video) {
  const Faults faults_before = ReadFaults();
  if (impl_ == nullptr || start_step < 0 ||
      start_step > impl_->schedule.evaluations()) {
    SetError(error, "invalid MiniMax H3 denoiser start step");
    return false;
  }
  const std::size_t active_video_elems = impl_->VideoElements();
  const std::size_t active_video_bytes = active_video_elems * sizeof(float);
  const std::size_t active_audio_elems = impl_->AudioElements();
  const std::size_t active_audio_bytes = active_audio_elems * sizeof(float);
  const int total_audio_frames = impl_->geometry.temporal.audio_latent_frames;
  const int total_video_frames = impl_->geometry.temporal.video_latent_frames;
  const bool has_driven_audio =
      driven_audio != nullptr && driven_audio->clamp_latent_frames > 0;
  const int clamp_audio_frames =
      has_driven_audio ? driven_audio->clamp_latent_frames : 0;
  const bool full_driven_audio =
      has_driven_audio && clamp_audio_frames == total_audio_frames;
  if (has_driven_audio) {
    const std::size_t expected_clean =
        static_cast<std::size_t>(kH3AudioTracks) *
        static_cast<std::size_t>(clamp_audio_frames) * kH3AudioLatentChannels;
    if (clamp_audio_frames > total_audio_frames ||
        driven_audio->clean_rows.size() != expected_clean) {
      SetError(error, "invalid MiniMax H3 driven audio configuration");
      return false;
    }
  }
  const bool has_driven_video =
      driven_video != nullptr && driven_video->clamp_latent_frames > 0;
  const int clamp_video_frames =
      has_driven_video ? driven_video->clamp_latent_frames : 0;
  const std::size_t frame_video_elems =
      static_cast<std::size_t>(impl_->geometry.latent_height / 2) *
      static_cast<std::size_t>(impl_->geometry.latent_width / 2) *
      kH3VideoPatchWidth;
  const std::size_t clamp_video_elems =
      static_cast<std::size_t>(clamp_video_frames) * frame_video_elems;
  if (has_driven_video) {
    if (clamp_video_frames >= total_video_frames ||
        driven_video->clean_rows.size() != clamp_video_elems) {
      SetError(error, "invalid MiniMax H3 driven video configuration");
      return false;
    }
  }
  const std::span<const float> upload_video =
      (start_step > 0 && initial_state != nullptr &&
       !initial_state->video_latent.empty())
          ? std::span<const float>(initial_state->video_latent)
          : std::span<const float>(video_latent);
  const std::span<const float> upload_audio =
      (start_step > 0 && initial_state != nullptr &&
       !initial_state->audio_latent.empty())
          ? std::span<const float>(initial_state->audio_latent)
          : std::span<const float>(audio_latent);
  if (!impl_->UploadLatents(upload_video, upload_audio, error)) {
    return false;
  }
  if (has_driven_audio) {
    const std::size_t clamp_elems =
        static_cast<std::size_t>(kH3AudioTracks) *
        static_cast<std::size_t>(clamp_audio_frames) * kH3AudioLatentChannels;
    const std::size_t clamp_bytes = clamp_elems * sizeof(float);
    std::vector<float> noise_prefix(clamp_elems);
    for (int track = 0; track < static_cast<int>(kH3AudioTracks); ++track) {
      const std::size_t src_off = static_cast<std::size_t>(track) *
                                  static_cast<std::size_t>(total_audio_frames) *
                                  kH3AudioLatentChannels;
      const std::size_t dst_off = static_cast<std::size_t>(track) *
                                  static_cast<std::size_t>(clamp_audio_frames) *
                                  kH3AudioLatentChannels;
      std::copy_n(
          impl_->audio_rows_host.data() + src_off,
          static_cast<std::size_t>(clamp_audio_frames) * kH3AudioLatentChannels,
          noise_prefix.data() + dst_off);
    }
    if ((impl_->driven_audio_clean.bytes() < clamp_bytes &&
         !impl_->driven_audio_clean.Allocate(clamp_bytes, error)) ||
        (impl_->driven_audio_noise.bytes() < clamp_bytes &&
         !impl_->driven_audio_noise.Allocate(clamp_bytes, error)) ||
        !impl_->CopyAsync(impl_->driven_audio_clean.data(),
                          driven_audio->clean_rows.data(), clamp_bytes,
                          hipMemcpyHostToDevice, "upload H3 driven audio clean",
                          error) ||
        !impl_->CopyAsync(impl_->driven_audio_noise.data(), noise_prefix.data(),
                          clamp_bytes, hipMemcpyHostToDevice,
                          "upload H3 driven audio noise", error)) {
      return false;
    }
    const hipError_t sync = hipStreamSynchronize(impl_->stream);
    if (sync != hipSuccess) {
      SetError(error, HipError("synchronize H3 driven audio upload", sync));
      return false;
    }
  }
  if (has_driven_video) {
    const std::size_t clamp_bytes = clamp_video_elems * sizeof(float);
    if ((impl_->driven_video_clean.bytes() < clamp_bytes &&
         !impl_->driven_video_clean.Allocate(clamp_bytes, error)) ||
        (impl_->driven_video_noise.bytes() < clamp_bytes &&
         !impl_->driven_video_noise.Allocate(clamp_bytes, error)) ||
        !impl_->CopyAsync(impl_->driven_video_clean.data(),
                          driven_video->clean_rows.data(), clamp_bytes,
                          hipMemcpyHostToDevice, "upload H3 driven video clean",
                          error) ||
        !impl_->CopyAsync(impl_->driven_video_noise.data(),
                          impl_->video_rows_host.data(), clamp_bytes,
                          hipMemcpyHostToDevice, "upload H3 driven video noise",
                          error)) {
      return false;
    }
    const hipError_t sync = hipStreamSynchronize(impl_->stream);
    if (sync != hipSuccess) {
      SetError(error, HipError("synchronize H3 driven video upload", sync));
      return false;
    }
  }
  impl_->bypass_teacache_audio = full_driven_audio;

  impl_->cond_teacache.valid = false;
  impl_->cond_teacache.accum = 0.0F;
  impl_->cond_teacache.consecutive_skips = 0;
  impl_->uncond_teacache.valid = false;
  impl_->uncond_teacache.accum = 0.0F;
  impl_->uncond_teacache.consecutive_skips = 0;
  double sampler_ms = 0.0;
  bool have_velocity = false;
  bool have_uncond_video_velocity = false;
  bool have_uncond_audio_velocity = false;
  if (start_step > 0 && initial_state != nullptr) {
    have_velocity = initial_state->have_velocity;
    if (!initial_state->video_velocity.empty()) {
      if (initial_state->video_velocity.size() != active_video_elems ||
          initial_state->audio_velocity.size() != active_audio_elems ||
          !impl_->CopyAsync(impl_->video_velocity_f32.data(),
                            initial_state->video_velocity.data(),
                            active_video_bytes, hipMemcpyHostToDevice,
                            "restore H3 video velocity", error) ||
          !impl_->CopyAsync(impl_->audio_velocity_f32.data(),
                            initial_state->audio_velocity.data(),
                            active_audio_bytes, hipMemcpyHostToDevice,
                            "restore H3 audio velocity", error)) {
        return false;
      }
    }
    if (impl_->reuse_interval > 1 &&
        !initial_state->previous_video_velocity.empty()) {
      if (initial_state->previous_video_velocity.size() != active_video_elems ||
          initial_state->previous_audio_velocity.size() != active_audio_elems ||
          !impl_->CopyAsync(impl_->previous_video_velocity_f32.data(),
                            initial_state->previous_video_velocity.data(),
                            active_video_bytes, hipMemcpyHostToDevice,
                            "restore H3 previous video velocity", error) ||
          !impl_->CopyAsync(impl_->previous_audio_velocity_f32.data(),
                            initial_state->previous_audio_velocity.data(),
                            active_audio_bytes, hipMemcpyHostToDevice,
                            "restore H3 previous audio velocity", error)) {
        return false;
      }
    }
    const hipError_t restore_sync = hipStreamSynchronize(impl_->stream);
    if (restore_sync != hipSuccess) {
      SetError(error,
               HipError("synchronize H3 velocity restore", restore_sync));
      return false;
    }
  }
  for (int step = start_step; step < impl_->schedule.evaluations(); ++step) {
    const EulerStepPlan& plan =
        impl_->euler_plan[static_cast<std::size_t>(step)];
    const bool retain_previous_video = impl_->reuse_interval > 1;
    const bool retain_previous_audio =
        impl_->reuse_interval > 1 || impl_->schedule.evaluations() < 35;
    if (plan.evaluate) {
      if (have_velocity &&
          ((retain_previous_video &&
            !impl_->CopyAsync(impl_->previous_video_velocity_f32.data(),
                              impl_->video_velocity_f32.data(),
                              active_video_bytes, hipMemcpyDeviceToDevice,
                              "retain H3 previous video velocity", error)) ||
           (retain_previous_audio &&
            !impl_->CopyAsync(impl_->previous_audio_velocity_f32.data(),
                              impl_->audio_velocity_f32.data(),
                              active_audio_bytes, hipMemcpyDeviceToDevice,
                              "retain H3 previous audio velocity", error)))) {
        return false;
      }
      const float video_sigma =
          impl_->schedule.video[static_cast<std::size_t>(step)];
      const float audio_sigma =
          impl_->schedule.audio[static_cast<std::size_t>(step)];
      if (has_driven_audio) {
        const float mix_sigma =
            (full_driven_audio && driven_audio->pin_clean) ? 0.0F : audio_sigma;
        if (!HipMixDrivenAudio(
                impl_->audio_sample.data(), impl_->driven_audio_clean.data(),
                impl_->driven_audio_noise.data(), total_audio_frames,
                clamp_audio_frames, kH3AudioLatentChannels, mix_sigma,
                impl_->stream, error)) {
          return false;
        }
      }
      if (has_driven_video) {
        if (!HipMixDrivenVideo(
                impl_->video_sample.data(), impl_->driven_video_clean.data(),
                impl_->driven_video_noise.data(), clamp_video_elems,
                video_sigma, impl_->stream, error)) {
          return false;
        }
      }
      const int total_evals = impl_->schedule.evaluations();
      const bool have_cfg = impl_->cfg_scale > 1.0F;
      const bool apply_video_cfg =
          have_cfg && video_sigma <= 0.985F &&
          (total_evals < 10 ||
           (step >= 1 && static_cast<float>(step) <=
                             0.45F * static_cast<float>(total_evals)));
      const bool apply_audio_cfg =
          !full_driven_audio && have_cfg && active_audio_elems > 0U &&
          (total_evals < 10 || (audio_sigma >= 0.20F && audio_sigma <= 0.85F));
      const bool stride_uncond =
          total_evals >= 20 && step >= 4 && (step % 2) != 0;
      const bool need_fresh_uncond =
          (apply_video_cfg &&
           (!have_uncond_video_velocity || !stride_uncond)) ||
          (apply_audio_cfg && (!have_uncond_audio_velocity || !stride_uncond));
      if (need_fresh_uncond) {
        if (!impl_->ForwardDevice(step, cancellation, false, nullptr, error,
                                  true)) {
          return false;
        }
        have_uncond_video_velocity = true;
        if (active_audio_elems > 0U) {
          have_uncond_audio_velocity = true;
        }
      }
      if (!impl_->ForwardDevice(step, cancellation, false, nullptr, error,
                                false)) {
        return false;
      }
      if (apply_video_cfg && have_uncond_video_velocity) {
        // Apply mild rescaled CFG only during early layout/anatomy formation
        // to prevent duplicate subjects and extra limbs without frying late
        // skin-texture steps.
        const float video_cfg =
            std::min(2.2F, 1.0F + 0.30F * (impl_->cfg_scale - 1.0F));
        if (!HipCfgCombineRescaled(impl_->video_velocity_f32.data(),
                                   impl_->uncond_video_velocity_f32.data(),
                                   active_video_elems, video_cfg, 0.70F,
                                   impl_->projection_scratch_f32.data(),
                                   impl_->stream, error)) {
          return false;
        }
      }
      if (apply_audio_cfg && have_uncond_audio_velocity) {
        if (!HipCfgCombine(impl_->audio_velocity_f32.data(),
                           impl_->uncond_audio_velocity_f32.data(),
                           active_audio_elems, impl_->cfg_scale, impl_->stream,
                           error)) {
          return false;
        }
      }
      if (impl_->s3_corrector != nullptr) {
        const float next_video_sigma =
            impl_->schedule.video[static_cast<std::size_t>(step) + 1U];
        if (!impl_->s3_corrector->ApplyStep(
                impl_->video_sample.As<float>(),
                impl_->video_velocity_f32.As<float>(), video_sigma,
                next_video_sigma, 1.0F, 0.5F, 0.001F, impl_->stream, error)) {
          return false;
        }
      }
      if (!have_velocity &&
          ((retain_previous_video &&
            !impl_->CopyAsync(impl_->previous_video_velocity_f32.data(),
                              impl_->video_velocity_f32.data(),
                              active_video_bytes, hipMemcpyDeviceToDevice,
                              "initialize H3 previous video velocity",
                              error)) ||
           (retain_previous_audio &&
            !impl_->CopyAsync(impl_->previous_audio_velocity_f32.data(),
                              impl_->audio_velocity_f32.data(),
                              active_audio_bytes, hipMemcpyDeviceToDevice,
                              "initialize H3 previous audio velocity",
                              error)))) {
        return false;
      }
      have_velocity = true;
    }
    if (plan.evaluate && impl_->hf_detail_boost > 0.0F) {
      const int start_step_hf = static_cast<int>(
          std::floor(static_cast<double>(impl_->schedule.evaluations()) *
                     impl_->hf_detail_start_ratio));
      if (step >= start_step_hf &&
          impl_->projection_scratch_f32.bytes() >= active_video_bytes) {
        if (!impl_->CopyAsync(impl_->projection_scratch_f32.data(),
                              impl_->video_velocity_f32.data(),
                              active_video_bytes, hipMemcpyDeviceToDevice,
                              "copy H3 HF velocity scratch", error) ||
            !HipBoostHighFreqVelocity(
                impl_->projection_scratch_f32.data(),
                impl_->video_velocity_f32.data(),
                impl_->geometry.temporal.video_latent_frames,
                impl_->geometry.latent_height / 2,
                impl_->geometry.latent_width / 2, kH3VideoPatchWidth,
                impl_->hf_detail_boost, impl_->stream, error)) {
          return false;
        }
      }
    }
    const void* previous_video = retain_previous_video
                                     ? impl_->previous_video_velocity_f32.data()
                                     : impl_->video_velocity_f32.data();
    const void* previous_audio = retain_previous_audio
                                     ? impl_->previous_audio_velocity_f32.data()
                                     : impl_->audio_velocity_f32.data();
    const auto sampler_begin = Clock::now();
    if (!HipEulerUpdate(impl_->video_sample.data(), active_video_elems, 0,
                        impl_->video_velocity_f32.data(), previous_video,
                        active_video_elems, plan.video_sigma_from_timestep,
                        plan.video_ratio, plan.video_extrapolation,
                        impl_->stream, error)) {
      return false;
    }
    if (!full_driven_audio) {
      if (!HipEulerUpdate(impl_->audio_sample.data(), active_audio_elems, 0,
                          impl_->audio_velocity_f32.data(), previous_audio,
                          active_audio_elems, plan.audio_sigma_from_timestep,
                          plan.audio_ratio, plan.audio_extrapolation,
                          impl_->stream, error)) {
        return false;
      }
    }
    if (has_driven_audio && step + 1 == impl_->schedule.evaluations()) {
      if (!HipMixDrivenAudio(
              impl_->audio_sample.data(), impl_->driven_audio_clean.data(),
              nullptr, total_audio_frames, clamp_audio_frames,
              kH3AudioLatentChannels, 0.0F, impl_->stream, error)) {
        return false;
      }
    }
    if (has_driven_video && step + 1 == impl_->schedule.evaluations()) {
      if (!HipMixDrivenVideo(impl_->video_sample.data(),
                             impl_->driven_video_clean.data(), nullptr,
                             clamp_video_elems, 0.0F, impl_->stream, error)) {
        return false;
      }
    }
    const hipError_t status = hipStreamSynchronize(impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 Euler step", status));
      return false;
    }
    sampler_ms += Milliseconds(sampler_begin, Clock::now());
    impl_->base_telemetry.dispatches += 2;
    if (progress != nullptr) {
      progress(step + 1, impl_->schedule.evaluations(), progress_opaque);
    }
    if (step_checkpoint != nullptr) {
      DenoiserCheckpointState cp_state;
      cp_state.completed_steps = step + 1;
      cp_state.have_velocity = have_velocity;
      cp_state.video_latent.resize(video_latent.size());
      cp_state.audio_latent.resize(audio_latent.size());
      if (!impl_->CopyAsync(impl_->video_rows_host.data(),
                            impl_->video_sample.data(), active_video_bytes,
                            hipMemcpyDeviceToHost, "checkpoint H3 video latent",
                            error) ||
          !impl_->CopyAsync(impl_->audio_rows_host.data(),
                            impl_->audio_sample.data(), active_audio_bytes,
                            hipMemcpyDeviceToHost, "checkpoint H3 audio latent",
                            error)) {
        return false;
      }
      const bool save_velocity =
          have_velocity &&
          (impl_->reuse_interval > 1 ||
           (step + 1 < impl_->schedule.evaluations() &&
            !impl_->euler_plan[static_cast<std::size_t>(step + 1)].evaluate));
      if (save_velocity) {
        cp_state.video_velocity.resize(active_video_elems);
        cp_state.audio_velocity.resize(active_audio_elems);
        if (!impl_->CopyAsync(cp_state.video_velocity.data(),
                              impl_->video_velocity_f32.data(),
                              active_video_bytes, hipMemcpyDeviceToHost,
                              "checkpoint H3 video velocity", error) ||
            !impl_->CopyAsync(cp_state.audio_velocity.data(),
                              impl_->audio_velocity_f32.data(),
                              active_audio_bytes, hipMemcpyDeviceToHost,
                              "checkpoint H3 audio velocity", error)) {
          return false;
        }
        if (impl_->reuse_interval > 1 &&
            impl_->previous_video_velocity_f32.bytes() != 0U) {
          cp_state.previous_video_velocity.resize(active_video_elems);
          cp_state.previous_audio_velocity.resize(active_audio_elems);
          if (!impl_->CopyAsync(cp_state.previous_video_velocity.data(),
                                impl_->previous_video_velocity_f32.data(),
                                active_video_bytes, hipMemcpyDeviceToHost,
                                "checkpoint H3 previous video velocity",
                                error) ||
              !impl_->CopyAsync(cp_state.previous_audio_velocity.data(),
                                impl_->previous_audio_velocity_f32.data(),
                                active_audio_bytes, hipMemcpyDeviceToHost,
                                "checkpoint H3 previous audio velocity",
                                error)) {
            return false;
          }
        }
      }
      const hipError_t cp_sync = hipStreamSynchronize(impl_->stream);
      if (cp_sync != hipSuccess) {
        SetError(error, HipError("synchronize H3 step checkpoint", cp_sync));
        return false;
      }
      if (!UnpatchifyVideo(impl_->video_rows_host, kH3VideoLatentChannels,
                           impl_->geometry.temporal.video_latent_frames,
                           impl_->geometry.latent_height,
                           impl_->geometry.latent_width, cp_state.video_latent,
                           error) ||
          !UnpackAudio(impl_->audio_rows_host, kH3AudioLatentChannels,
                       impl_->geometry.temporal.audio_latent_frames,
                       cp_state.audio_latent, error) ||
          !step_checkpoint(cp_state, step_checkpoint_opaque, error)) {
        return false;
      }
    }
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 denoiser cancelled after step " +
                          std::to_string(step + 1));
      return false;
    }
  }
  if (!impl_->CopyAsync(impl_->video_rows_host.data(),
                        impl_->video_sample.data(), active_video_bytes,
                        hipMemcpyDeviceToHost, "read H3 final video latent",
                        error) ||
      !impl_->CopyAsync(impl_->audio_rows_host.data(),
                        impl_->audio_sample.data(), active_audio_bytes,
                        hipMemcpyDeviceToHost, "read H3 final audio latent",
                        error)) {
    return false;
  }
  const hipError_t status = hipStreamSynchronize(impl_->stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize H3 final latent read", status));
    return false;
  }
  if (!UnpatchifyVideo(impl_->video_rows_host, kH3VideoLatentChannels,
                       impl_->geometry.temporal.video_latent_frames,
                       impl_->geometry.latent_height,
                       impl_->geometry.latent_width, video_latent, error) ||
      !UnpackAudio(impl_->audio_rows_host, kH3AudioLatentChannels,
                   impl_->geometry.temporal.audio_latent_frames, audio_latent,
                   error)) {
    return false;
  }
  if (!IsFinite(video_latent, "video_latent",
                &impl_->base_telemetry.first_non_finite) ||
      !IsFinite(audio_latent, "audio_latent",
                &impl_->base_telemetry.first_non_finite)) {
    SetError(error, "MiniMax H3 denoiser produced non-finite latent");
    return false;
  }
  impl_->base_telemetry.sampler_ms = sampler_ms;
  const Faults faults_after = ReadFaults();
  impl_->base_telemetry.minor_page_faults +=
      faults_after.minor - faults_before.minor;
  impl_->base_telemetry.major_page_faults +=
      faults_after.major - faults_before.major;
  impl_->base_telemetry.swap_bytes =
      std::max(impl_->base_telemetry.swap_bytes, ReadSwapBytes());
  impl_->PublishTelemetry(telemetry);
  return true;
}

bool DenoiserSession::UpdateConditioning(
    std::size_t text_rows, std::size_t condition_video_rows,
    const DenoiserConditioning& conditioning,
    const CancellationToken* cancellation, std::string* error) {
  if (impl_ == nullptr) {
    SetError(error, "invalid MiniMax H3 conditioning update arguments");
    return false;
  }
  return UpdateGeometryAndConditioning(impl_->geometry, text_rows,
                                       condition_video_rows, conditioning,
                                       cancellation, error);
}

bool DenoiserSession::UpdateGeometryAndConditioning(
    const GenerationGeometry& geometry, std::size_t text_rows,
    std::size_t condition_video_rows, const DenoiserConditioning& conditioning,
    const CancellationToken* cancellation, std::string* error) {
  const bool use_cfg = impl_ != nullptr && impl_->cfg_scale > 1.0F;
  const std::size_t uncond_text_rows =
      use_cfg ? (conditioning.uncond_layer50.size() / kH3TextConditionWidth)
              : 0U;
  if (impl_ == nullptr || text_rows == 0 ||
      conditioning.layer50.size() != text_rows * kH3TextConditionWidth ||
      (!conditioning.tags.empty() && conditioning.tags.size() != text_rows) ||
      (use_cfg && (uncond_text_rows == 0 ||
                   conditioning.uncond_layer50.size() !=
                       uncond_text_rows * kH3TextConditionWidth ||
                   (!conditioning.uncond_tags.empty() &&
                    conditioning.uncond_tags.size() != uncond_text_rows))) ||
      (!conditioning.anchor_temporal.empty() &&
       (!conditioning.condition_blocks.empty() ||
        !conditioning.audio_condition_blocks.empty())) ||
      ((!conditioning.anchor_temporal.empty() ||
        !conditioning.condition_blocks.empty()) !=
       (condition_video_rows != 0)) ||
      conditioning.condition_rows.size() !=
          condition_video_rows * kH3VideoPatchWidth ||
      (conditioning.audio_condition_blocks.empty() !=
       conditioning.audio_condition_rows.empty()) ||
      conditioning.audio_condition_rows.size() % kH3AudioLatentChannels != 0 ||
      IsCancelled(cancellation)) {
    SetError(error, "invalid MiniMax H3 conditioning update arguments");
    return false;
  }
  const std::size_t new_video_elems =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(geometry.temporal.video_latent_frames) *
      static_cast<std::size_t>(geometry.latent_height) *
      static_cast<std::size_t>(geometry.latent_width);
  const std::size_t new_audio_elems =
      kH3AudioLatentChannels * kH3AudioTracks *
      static_cast<std::size_t>(geometry.temporal.audio_latent_frames);
  if (new_video_elems > impl_->video_sample.bytes() / sizeof(float) ||
      new_audio_elems > impl_->audio_sample.bytes() / sizeof(float)) {
    SetError(error,
             "MiniMax H3 geometry update exceeds session latent capacity");
    return false;
  }
  const bool now_conditioned = condition_video_rows != 0;
  const bool now_audio_conditioned =
      !conditioning.audio_condition_blocks.empty();
  if (now_conditioned && impl_->time_rows.condition_rows.empty()) {
    SetError(error,
             "MiniMax H3 conditioning update requires reserved video condition "
             "capacity");
    return false;
  }
  if (now_audio_conditioned && impl_->time_rows.audio_condition_rows.empty()) {
    SetError(error,
             "MiniMax H3 conditioning update requires reserved audio condition "
             "capacity");
    return false;
  }

  const bool has_hyperflow =
      impl_->loras != nullptr && impl_->loras->hyperflow.has_value();
  const bool geometry_changed =
      geometry.width != impl_->geometry.width ||
      geometry.height != impl_->geometry.height ||
      geometry.temporal.frames != impl_->geometry.temporal.frames;
  std::optional<SigmaSchedule> new_schedule;
  std::optional<TimeRowSchedule> new_time_rows;
  std::optional<std::vector<EulerStepPlan>> new_euler_plan;
  bool schedule_changed = false;
  if (geometry_changed && !has_hyperflow) {
    new_schedule =
        BuildServingSchedule(impl_->schedule.evaluations(), geometry, error);
    if (!new_schedule) {
      return false;
    }
    schedule_changed = new_schedule->video != impl_->schedule.video ||
                       new_schedule->audio != impl_->schedule.audio;
    if (schedule_changed) {
      const bool reserve_v = !impl_->time_rows.condition_rows.empty();
      const bool reserve_a = !impl_->time_rows.audio_condition_rows.empty();
      new_time_rows = (reserve_v || reserve_a)
                          ? BuildConditionedTimeRowSchedule(
                                *new_schedule, reserve_v, reserve_a, error)
                          : BuildTimeRowSchedule(*new_schedule, error);
      if (!new_time_rows) {
        return false;
      }
      if (new_time_rows->time_rows != impl_->time_rows.time_rows) {
        SetError(error,
                 "MiniMax H3 geometry update changes timestep row count");
        return false;
      }
      new_euler_plan =
          BuildEulerPlan(*new_schedule, impl_->reuse_interval, error);
      if (!new_euler_plan) {
        return false;
      }
    }
  }
  const TimeRowSchedule& active_time_rows =
      schedule_changed ? *new_time_rows : impl_->time_rows;

  const double target_origin = conditioning.target_temporal_origin > 0.0
                                   ? conditioning.target_temporal_origin
                                   : static_cast<double>(text_rows);
  auto new_layout = BuildConditioningLayout(text_rows, geometry, conditioning,
                                            target_origin, error);
  if (!new_layout) {
    return false;
  }
  if ((now_conditioned &&
       new_layout->video_condition_rows != condition_video_rows) ||
      (now_audio_conditioned &&
       new_layout->audio_condition_rows * kH3AudioLatentChannels !=
           conditioning.audio_condition_rows.size())) {
    SetError(error, "MiniMax H3 anchor rows differ from the packed layout");
    return false;
  }
  const std::size_t max_rows = impl_->MaxLayoutRows();
  const std::size_t max_cond_rows = std::max(
      impl_->layout.video_condition_rows, impl_->max_condition_rows_capacity);
  const std::size_t max_audio_cond_rows =
      std::max(impl_->layout.audio_condition_rows,
               impl_->max_audio_condition_rows_capacity);
  if (new_layout->rows() > max_rows ||
      new_layout->video_condition_rows > max_cond_rows ||
      new_layout->audio_condition_rows > max_audio_cond_rows) {
    SetError(error,
             "MiniMax H3 conditioning update exceeds session row capacity");
    return false;
  }

  std::optional<PackedLayout> new_uncond_layout;
  if (use_cfg) {
    const double uncond_origin =
        conditioning.uncond_target_temporal_origin > 0.0
            ? conditioning.uncond_target_temporal_origin
            : static_cast<double>(uncond_text_rows);
    const std::span<const ConditionBlock> uncond_blocks =
        !conditioning.uncond_condition_blocks.empty()
            ? conditioning.uncond_condition_blocks
            : conditioning.condition_blocks;
    const std::span<const AudioConditionBlock> uncond_audio_blocks =
        !conditioning.uncond_audio_condition_blocks.empty()
            ? conditioning.uncond_audio_condition_blocks
            : conditioning.audio_condition_blocks;
    const std::span<const double> uncond_anchors =
        !conditioning.uncond_anchor_temporal.empty()
            ? conditioning.uncond_anchor_temporal
            : conditioning.anchor_temporal;
    const bool has_blocks = !uncond_blocks.empty();
    const bool has_audio_blocks = !uncond_audio_blocks.empty();
    const bool has_anchors = !uncond_anchors.empty();
    new_uncond_layout =
        (has_blocks || has_audio_blocks)
            ? BuildReferenceLayout(uncond_text_rows, geometry, uncond_blocks,
                                   uncond_audio_blocks, uncond_origin, error)
            : (has_anchors
                   ? BuildKeyframeLayout(uncond_text_rows, geometry,
                                         uncond_anchors, error)
                   : BuildTextOnlyLayout(uncond_text_rows, geometry, error));
    if (!new_uncond_layout || new_uncond_layout->rows() > max_rows) {
      if (error != nullptr && error->empty()) {
        SetError(error, "MiniMax H3 uncond layout exceeds session capacity");
      }
      return false;
    }
  }

  std::vector<std::uint8_t> new_tags(conditioning.tags.begin(),
                                     conditioning.tags.end());
  if (new_tags.empty()) {
    new_tags.assign(text_rows, 1);
  }
  std::vector<std::vector<std::uint32_t>> new_row_maps;
  new_row_maps.reserve(static_cast<std::size_t>(impl_->schedule.evaluations()));
  for (int step = 0; step < impl_->schedule.evaluations(); ++step) {
    auto rows = BuildModulationRowMap(active_time_rows, step, *new_layout,
                                      new_tags, error);
    if (!rows) {
      return false;
    }
    new_row_maps.push_back(std::move(*rows));
  }

  std::vector<std::uint8_t> new_uncond_tags;
  std::vector<std::vector<std::uint32_t>> new_uncond_row_maps;
  if (use_cfg) {
    new_uncond_tags.assign(conditioning.uncond_tags.begin(),
                           conditioning.uncond_tags.end());
    if (new_uncond_tags.empty()) {
      new_uncond_tags.assign(uncond_text_rows, 1);
    }
    new_uncond_row_maps.reserve(
        static_cast<std::size_t>(impl_->schedule.evaluations()));
    for (int step = 0; step < impl_->schedule.evaluations(); ++step) {
      auto rows = BuildModulationRowMap(
          active_time_rows, step, *new_uncond_layout, new_uncond_tags, error);
      if (!rows) {
        return false;
      }
      new_uncond_row_maps.push_back(std::move(*rows));
    }
  }

  struct StagingGuard {
    DenoiserSession::Impl* impl{nullptr};
    ~StagingGuard() {
      if (impl != nullptr) {
        impl->gemm.Reset();
        if (impl->staging != nullptr) {
          (void)hipHostFree(impl->staging);
          impl->staging = nullptr;
        }
      }
    }
  } staging_guard{impl_.get()};

  if (impl_->staging == nullptr) {
    const hipError_t status = hipHostMalloc(
        &impl_->staging, kWeightStagingBytes, hipHostMallocDefault);
    if (status != hipSuccess) {
      SetError(error, HipError("allocate H3 conditioning staging", status));
      return false;
    }
  }

  const bool has_references =
      !conditioning.condition_blocks.empty() ||
      !conditioning.audio_condition_rows.empty();
  std::vector<std::uint16_t> new_refined_text;
  if (!impl_->RefineText(conditioning.layer50, new_layout->text_rows,
                         &new_refined_text, cancellation, error,
                         has_references)) {
    return false;
  }
  std::vector<std::uint16_t> new_uncond_refined_text;
  if (use_cfg && !impl_->RefineText(
                     conditioning.uncond_layer50, new_uncond_layout->text_rows,
                     &new_uncond_refined_text, cancellation, error,
                     has_references)) {
    return false;
  }

  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  if (!impl_->BuildRopeF32(*new_layout, &rope_cos, &rope_sin, error)) {
    return false;
  }
  if (rope_cos.size() < max_rows * kDitRopeHalf) {
    rope_cos.resize(max_rows * kDitRopeHalf, 0.0F);
    rope_sin.resize(max_rows * kDitRopeHalf, 0.0F);
  }
  const std::size_t rope_bytes = rope_cos.size() * sizeof(float);
  if ((impl_->cond_rope_cos_override.bytes() < rope_bytes &&
       !impl_->cond_rope_cos_override.Allocate(rope_bytes, error)) ||
      (impl_->cond_rope_sin_override.bytes() < rope_bytes &&
       !impl_->cond_rope_sin_override.Allocate(rope_bytes, error)) ||
      !impl_->CopyAsync(impl_->cond_rope_cos_override.data(), rope_cos.data(),
                        rope_bytes, hipMemcpyHostToDevice,
                        "copy H3 cond override FP32 RoPE cos", error) ||
      !impl_->CopyAsync(impl_->cond_rope_sin_override.data(), rope_sin.data(),
                        rope_bytes, hipMemcpyHostToDevice,
                        "copy H3 cond override FP32 RoPE sin", error)) {
    return false;
  }
  if (use_cfg) {
    std::vector<float> uncond_rope_cos;
    std::vector<float> uncond_rope_sin;
    if (!impl_->BuildRopeF32(*new_uncond_layout, &uncond_rope_cos,
                             &uncond_rope_sin, error)) {
      return false;
    }
    if (uncond_rope_cos.size() < max_rows * kDitRopeHalf) {
      uncond_rope_cos.resize(max_rows * kDitRopeHalf, 0.0F);
      uncond_rope_sin.resize(max_rows * kDitRopeHalf, 0.0F);
    }
    const std::size_t uncond_rope_bytes =
        uncond_rope_cos.size() * sizeof(float);
    if ((impl_->uncond_rope_cos_device.bytes() < uncond_rope_bytes &&
         !impl_->uncond_rope_cos_device.Allocate(uncond_rope_bytes, error)) ||
        (impl_->uncond_rope_sin_device.bytes() < uncond_rope_bytes &&
         !impl_->uncond_rope_sin_device.Allocate(uncond_rope_bytes, error)) ||
        !impl_->CopyAsync(impl_->uncond_rope_cos_device.data(),
                          uncond_rope_cos.data(), uncond_rope_bytes,
                          hipMemcpyHostToDevice,
                          "copy H3 uncond override FP32 RoPE cos", error) ||
        !impl_->CopyAsync(impl_->uncond_rope_sin_device.data(),
                          uncond_rope_sin.data(), uncond_rope_bytes,
                          hipMemcpyHostToDevice,
                          "copy H3 uncond override FP32 RoPE sin", error)) {
      return false;
    }
  }

  impl_->condition_rows_host.assign(conditioning.condition_rows.begin(),
                                    conditioning.condition_rows.end());
  impl_->audio_condition_rows_host.assign(
      conditioning.audio_condition_rows.begin(),
      conditioning.audio_condition_rows.end());
  if (!impl_->UploadConditionRows(error)) {
    return false;
  }
  if (impl_->condition_rows_host.empty() &&
      impl_->audio_condition_rows_host.empty()) {
    const hipError_t rope_sync = hipStreamSynchronize(impl_->stream);
    if (rope_sync != hipSuccess) {
      SetError(error,
               HipError("synchronize H3 override RoPE upload", rope_sync));
      return false;
    }
  }

  if (schedule_changed) {
    const SigmaSchedule saved_schedule = std::move(impl_->schedule);
    const TimeRowSchedule saved_time_rows = std::move(impl_->time_rows);
    impl_->schedule = *new_schedule;
    impl_->time_rows = *new_time_rows;
    auto restore_schedule = [&]() {
      impl_->schedule = saved_schedule;
      impl_->time_rows = saved_time_rows;
      impl_->dense_adaln_time_embedding.Reset();
    };
    DeviceBuffer time_embedding;
    if (!impl_->BuildTimeEmbedding(&time_embedding, cancellation, error)) {
      restore_schedule();
      return false;
    }
    std::vector<std::vector<std::uint16_t>> block_mods(impl_->blocks.size());
    std::vector<std::uint16_t> new_final_mod;
    for (std::size_t i = 0; i < impl_->blocks.size(); ++i) {
      const std::string prefix =
          "blocks." + std::to_string(impl_->blocks[i]->block_index()) +
          ".adaln_proj";
      if (!impl_->ComputeModulation(prefix, kBlockModulationWidth,
                                    time_embedding, i == 0, cancellation,
                                    &block_mods[i], error)) {
        restore_schedule();
        return false;
      }
    }
    if (!impl_->ComputeModulation("final_layer.adaln_proj",
                                  kFinalModulationWidth, time_embedding, true,
                                  cancellation, &new_final_mod, error)) {
      restore_schedule();
      return false;
    }
    impl_->dense_adaln_time_embedding.Reset();
    for (std::size_t i = 0; i < impl_->blocks.size(); ++i) {
      if (!impl_->blocks[i]->UpdateModulation(block_mods[i], cancellation,
                                              error)) {
        restore_schedule();
        return false;
      }
    }
    if (!impl_->CopyAsync(impl_->final_modulation.data(), new_final_mod.data(),
                          new_final_mod.size() * sizeof(std::uint16_t),
                          hipMemcpyHostToDevice, "update H3 final modulation",
                          error) ||
        hipStreamSynchronize(impl_->stream) != hipSuccess) {
      restore_schedule();
      if (error != nullptr && error->empty()) {
        SetError(error, "cannot synchronize updated H3 final modulation");
      }
      return false;
    }
    impl_->block0_modulation_host = std::move(block_mods[0]);
    impl_->final_modulation_host = std::move(new_final_mod);
    impl_->euler_plan = std::move(*new_euler_plan);
  }

  impl_->geometry = geometry;
  impl_->video_rows_host.resize(new_video_elems);
  impl_->audio_rows_host.resize(new_audio_elems);
  impl_->layout = std::move(*new_layout);
  impl_->text_tags = std::move(new_tags);
  impl_->row_maps = std::move(new_row_maps);
  impl_->refined_text_host = std::move(new_refined_text);
  impl_->attention_hints = BuildDitAttentionHints(
      impl_->layout, conditioning.condition_blocks, impl_->dense_attention);
  impl_->cond_teacache.valid = false;
  impl_->cond_teacache.accum = 0.0F;
  impl_->cond_teacache.consecutive_skips = 0;
  if (use_cfg) {
    impl_->uncond_layout = std::move(*new_uncond_layout);
    impl_->uncond_text_tags = std::move(new_uncond_tags);
    impl_->uncond_row_maps = std::move(new_uncond_row_maps);
    impl_->uncond_refined_text_host = std::move(new_uncond_refined_text);
    const std::span<const ConditionBlock> uncond_blocks =
        !conditioning.uncond_condition_blocks.empty()
            ? conditioning.uncond_condition_blocks
            : conditioning.condition_blocks;
    impl_->uncond_attention_hints = BuildDitAttentionHints(
        impl_->uncond_layout, uncond_blocks, impl_->dense_attention);
    impl_->uncond_teacache.valid = false;
    impl_->uncond_teacache.accum = 0.0F;
    impl_->uncond_teacache.consecutive_skips = 0;
  }
  return true;
}

const GenerationGeometry& DenoiserSession::geometry() const noexcept {
  static const GenerationGeometry empty;
  return impl_ == nullptr ? empty : impl_->geometry;
}

const PackedLayout& DenoiserSession::layout() const noexcept {
  static const PackedLayout empty;
  return impl_ == nullptr ? empty : impl_->layout;
}

const SigmaSchedule& DenoiserSession::schedule() const noexcept {
  static const SigmaSchedule empty;
  return impl_ == nullptr ? empty : impl_->schedule;
}

std::span<const std::uint16_t> DenoiserSession::block0_modulation()
    const noexcept {
  return impl_ == nullptr
             ? std::span<const std::uint16_t>{}
             : std::span<const std::uint16_t>(impl_->block0_modulation_host);
}

std::span<const std::uint16_t> DenoiserSession::refined_text() const noexcept {
  return impl_ == nullptr
             ? std::span<const std::uint16_t>{}
             : std::span<const std::uint16_t>(impl_->refined_text_host);
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
