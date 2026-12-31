#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace gufo::models::ace_music_v1_flash {

/// RAII owner for GPU device allocations without host shadow copies.
template<typename T>
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), count_(other.count_) {
    other.ptr_ = nullptr;
    other.count_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      ptr_ = other.ptr_;
      count_ = other.count_;
      other.ptr_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  void Reset() {
    if (ptr_ != nullptr) {
      (void)hipFree(ptr_);
      ptr_ = nullptr;
      count_ = 0;
    }
  }

  bool Allocate(std::size_t count, std::string* error = nullptr);
  bool EnsureCapacity(std::size_t count, std::string* error = nullptr);
  bool Upload(const T* host_data, std::size_t count,
              std::string* error = nullptr);
  bool UploadAsync(const T* host_data, std::size_t count, hipStream_t stream,
                   std::string* error = nullptr);
  bool Download(T* host_data, std::size_t count,
                std::string* error = nullptr) const;
  bool Zero(std::string* error = nullptr);
  bool ZeroAsync(hipStream_t stream, std::string* error = nullptr);

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  std::size_t size() const noexcept { return count_; }
  bool empty() const noexcept { return count_ == 0; }

private:
  T* ptr_ = nullptr;
  std::size_t count_ = 0;
};

/// Shared HIP/rocBLAS execution context for ACE-Music V1 Flash.
class HipContext {
public:
  static HipContext& Instance();

  bool EnsureReady(std::string* error = nullptr);

  /// Computes row-major C[seq, out_d] = A[seq, in_d] * W[out_d, in_d]^T
  /// (+ beta * C if beta != 0).
  bool LinearF32(const float* d_a, const float* d_w, float* d_c, int seq,
                 int in_d, int out_d, float beta = 0.0f,
                 std::string* error = nullptr);

  /// Computes row-major C[seq, out_d] = A[seq, in_d] * W[out_d, in_d]^T
  /// in BF16 inputs/outputs with FP32 accumulation.
  bool LinearBf16(const std::uint16_t* d_a, const std::uint16_t* d_w,
                  std::uint16_t* d_c, int seq, int in_d, int out_d,
                  float beta = 0.0f, std::string* error = nullptr);

  /// Computes row-major C_f32[seq, out_d] = A_bf16[seq, in_d] * W_bf16^T.
  bool LinearBf16ToF32(const std::uint16_t* d_a, const std::uint16_t* d_w,
                       float* d_c, int seq, int in_d, int out_d,
                       float beta = 0.0f, std::string* error = nullptr);

  /// Computes spatial channel-first Y[c_out, n_pix] = W[c_out, k] * Col[k,
  /// n_pix]. When ldc > 0, uses ldc as stride between Y channel planes (for row
  /// tiling).
  bool SpatialGemmF32(const float* d_w, const float* d_col, float* d_y,
                      int c_out, int k_dim, int n_pix, int ldc = 0,
                      std::string* error = nullptr);

  hipStream_t stream() const noexcept { return stream_; }

private:
  HipContext() = default;
  ~HipContext();

  bool initialized_ = false;
  bool ready_ = false;
  void* rocblas_ = nullptr;
  hipStream_t stream_ = nullptr;
};

}  // namespace gufo::models::ace_music_v1_flash
