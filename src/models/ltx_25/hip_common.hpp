#ifndef GUFO_MODELS_LTX_25_HIP_COMMON_HPP_
#define GUFO_MODELS_LTX_25_HIP_COMMON_HPP_

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/ltx_25/lora.hpp"
#include "src/models/ltx_25/runtime.hpp"

namespace gufo::ltx_25 {

struct DeviceBuffer {
  void* ptr{nullptr};
  std::size_t bytes{0};

  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr(other.ptr), bytes(other.bytes) {
    other.ptr = nullptr;
    other.bytes = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      ptr = other.ptr;
      bytes = other.bytes;
      other.ptr = nullptr;
      other.bytes = 0;
    }
    return *this;
  }
  ~DeviceBuffer() { Reset(); }

  bool Allocate(std::size_t new_bytes, std::string* error);
  void Reset() noexcept;

  template <typename T>
  T* As() const {
    return static_cast<T*>(ptr);
  }
};

[[nodiscard]] bool ReadTensorHost(const ModelInventory& inventory,
                                  const TensorDescriptor& desc,
                                  std::vector<std::byte>* out,
                                  std::string* error);

[[nodiscard]] bool UploadTensorBf16(const ModelInventory& inventory,
                                    std::string_view name, DeviceBuffer* out,
                                    hipStream_t stream, std::string* error);

[[nodiscard]] bool UploadAndDequantLinearWeight(
    const ModelInventory& inventory, const TensorDescriptor& desc,
    bool is_input_major, const LoraTargetMap* lora_map,
    const LokrTargetMap* lokr_map, DeviceBuffer* out_bf16, int* out_rows,
    int* out_cols, hipStream_t stream, std::string* error);

[[nodiscard]] bool GemmBf16(rocblas_handle handle, const std::uint16_t* a_mk,
                            const std::uint16_t* b_nk, std::uint16_t* c_mn,
                            int m, int n, int k, hipStream_t stream,
                            std::string* error);

[[nodiscard]] bool LinearBf16(rocblas_handle handle, const std::uint16_t* x_mk,
                              const std::uint16_t* w_nk,
                              const std::uint16_t* bias_n,
                              std::uint16_t* y_mn, int m, int n, int k,
                              hipStream_t stream, std::string* error);

/// Releases cached file handles, pinned staging memory, and scratch GPU buffers
/// accumulated by UploadTensorBf16 / UploadAndDequantLinearWeight.
void ReleaseUploadCache(hipStream_t stream = nullptr) noexcept;

/// Enables or disables GPU-resident quantized weight caching across steps.
void SetWeightCachingEnabled(bool enabled) noexcept;

/// Frees all GPU-resident cached weights after synchronizing `stream`.
void ReleaseWeightCache(hipStream_t stream = nullptr) noexcept;

}  // namespace gufo::ltx_25

#endif
