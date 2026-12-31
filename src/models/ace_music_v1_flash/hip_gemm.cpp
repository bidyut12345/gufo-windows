#include "hip_gemm.hpp"

#include <rocblas/rocblas.h>

#include <cstdint>
#include <mutex>

#include "qwen35_ops.hpp"

namespace gufo::models::ace_music_v1_flash {
namespace {

std::mutex g_hip_init_mu;

std::string HipErrStr(hipError_t err, const char* what) {
  return std::string(what) + ": " + hipGetErrorString(err);
}

}  // namespace

template<typename T>
bool DeviceBuffer<T>::Allocate(std::size_t count, std::string* error) {
  Reset();
  if (count == 0)
    return true;
  const hipError_t err = hipMalloc(&ptr_, count * sizeof(T));
  if (err != hipSuccess) {
    ptr_ = nullptr;
    if (error != nullptr)
      *error = HipErrStr(err, "hipMalloc failed");
    return false;
  }
  count_ = count;
  return true;
}

template<typename T>
bool DeviceBuffer<T>::EnsureCapacity(std::size_t count, std::string* error) {
  if (count <= count_)
    return true;
  return Allocate(count, error);
}

template<typename T>
bool DeviceBuffer<T>::Upload(const T* host_data, std::size_t count,
                             std::string* error) {
  if (!EnsureCapacity(count, error))
    return false;
  if (count == 0)
    return true;
  const hipError_t err =
      hipMemcpy(ptr_, host_data, count * sizeof(T), hipMemcpyHostToDevice);
  if (err != hipSuccess) {
    if (error != nullptr)
      *error = HipErrStr(err, "hipMemcpy H2D failed");
    return false;
  }
  return true;
}

template<typename T>
bool DeviceBuffer<T>::UploadAsync(const T* host_data, std::size_t count,
                                  hipStream_t stream, std::string* error) {
  if (!EnsureCapacity(count, error))
    return false;
  if (count == 0)
    return true;
  const hipError_t err = hipMemcpyAsync(ptr_, host_data, count * sizeof(T),
                                        hipMemcpyHostToDevice, stream);
  if (err != hipSuccess) {
    if (error != nullptr)
      *error = HipErrStr(err, "hipMemcpyAsync H2D failed");
    return false;
  }
  return true;
}

template<typename T>
bool DeviceBuffer<T>::Download(T* host_data, std::size_t count,
                               std::string* error) const {
  if (count == 0)
    return true;
  const hipError_t err =
      hipMemcpy(host_data, ptr_, count * sizeof(T), hipMemcpyDeviceToHost);
  if (err != hipSuccess) {
    if (error != nullptr)
      *error = HipErrStr(err, "hipMemcpy D2H failed");
    return false;
  }
  return true;
}

template<typename T>
bool DeviceBuffer<T>::Zero(std::string* error) {
  if (ptr_ == nullptr || count_ == 0)
    return true;
  const hipError_t err = hipMemset(ptr_, 0, count_ * sizeof(T));
  if (err != hipSuccess) {
    if (error != nullptr)
      *error = HipErrStr(err, "hipMemset failed");
    return false;
  }
  return true;
}

template<typename T>
bool DeviceBuffer<T>::ZeroAsync(hipStream_t stream, std::string* error) {
  if (ptr_ == nullptr || count_ == 0)
    return true;
  const hipError_t err = hipMemsetAsync(ptr_, 0, count_ * sizeof(T), stream);
  if (err != hipSuccess) {
    if (error != nullptr)
      *error = HipErrStr(err, "hipMemsetAsync failed");
    return false;
  }
  return true;
}

template class DeviceBuffer<float>;
template class DeviceBuffer<std::uint16_t>;
template class DeviceBuffer<std::int32_t>;
template class DeviceBuffer<std::uint8_t>;

HipContext& HipContext::Instance() {
  static HipContext ctx;
  return ctx;
}

HipContext::~HipContext() {
  if (rocblas_ != nullptr) {
    (void)rocblas_destroy_handle(static_cast<rocblas_handle>(rocblas_));
    rocblas_ = nullptr;
  }
  if (stream_ != nullptr) {
    (void)hipStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

bool HipContext::EnsureReady(std::string* error) {
  std::lock_guard<std::mutex> lock(g_hip_init_mu);
  if (initialized_) {
    if (!ready_ && error != nullptr)
      *error = "HIP/rocBLAS initialization previously failed";
    return ready_;
  }
  initialized_ = true;

  int dev_count = 0;
  hipError_t herr = hipGetDeviceCount(&dev_count);
  if (herr != hipSuccess || dev_count <= 0) {
    if (error != nullptr)
      *error = "no HIP GPU device available";
    return false;
  }
  herr = hipStreamCreate(&stream_);
  if (herr != hipSuccess) {
    if (error != nullptr)
      *error = HipErrStr(herr, "hipStreamCreate failed");
    return false;
  }
  rocblas_handle handle = nullptr;
  if (rocblas_create_handle(&handle) != rocblas_status_success) {
    if (error != nullptr)
      *error = "rocblas_create_handle failed";
    return false;
  }
  if (rocblas_set_stream(handle, stream_) != rocblas_status_success) {
    (void)rocblas_destroy_handle(handle);
    if (error != nullptr)
      *error = "rocblas_set_stream failed";
    return false;
  }
  rocblas_ = handle;
  ready_ = true;
  return true;
}

bool HipContext::LinearF32(const float* d_a, const float* d_w, float* d_c,
                           int seq, int in_d, int out_d, float beta,
                           std::string* error) {
  if (!EnsureReady(error))
    return false;
  if (seq <= 0 || in_d <= 0 || out_d <= 0)
    return true;
  const float alpha = 1.0f;
  const rocblas_status st =
      rocblas_sgemm(static_cast<rocblas_handle>(rocblas_),
                    rocblas_operation_transpose, rocblas_operation_none, out_d,
                    seq, in_d, &alpha, d_w, in_d, d_a, in_d, &beta, d_c, out_d);
  if (st != rocblas_status_success) {
    if (error != nullptr)
      *error = "rocblas_sgemm LinearF32 failed";
    return false;
  }
  return true;
}

bool HipContext::LinearBf16(const std::uint16_t* d_a, const std::uint16_t* d_w,
                            std::uint16_t* d_c, int seq, int in_d, int out_d,
                            float beta, std::string* error) {
  if (!EnsureReady(error))
    return false;
  if (seq <= 0 || in_d <= 0 || out_d <= 0)
    return true;
  if (seq == 1 && beta == 0.0f && (in_d & 7) == 0 &&
      ((reinterpret_cast<std::uintptr_t>(d_a) |
        reinterpret_cast<std::uintptr_t>(d_w)) &
       15U) == 0) {
    LaunchGemvBf16(d_a, d_w, d_c, in_d, out_d, stream_);
    return true;
  }
  const float alpha = 1.0f;
  const rocblas_status st = rocblas_gemm_ex(
      static_cast<rocblas_handle>(rocblas_), rocblas_operation_transpose,
      rocblas_operation_none, out_d, seq, in_d, &alpha, d_w,
      rocblas_datatype_bf16_r, in_d, d_a, rocblas_datatype_bf16_r, in_d, &beta,
      d_c, rocblas_datatype_bf16_r, out_d, d_c, rocblas_datatype_bf16_r, out_d,
      rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  if (st != rocblas_status_success) {
    if (error != nullptr)
      *error = "rocblas_gemm_ex LinearBf16 failed";
    return false;
  }
  return true;
}

bool HipContext::LinearBf16ToF32(const std::uint16_t* d_a,
                                 const std::uint16_t* d_w, float* d_c, int seq,
                                 int in_d, int out_d, float beta,
                                 std::string* error) {
  if (!EnsureReady(error))
    return false;
  if (seq <= 0 || in_d <= 0 || out_d <= 0)
    return true;
  if (seq == 1 && beta == 0.0f && (in_d & 7) == 0 &&
      ((reinterpret_cast<std::uintptr_t>(d_a) |
        reinterpret_cast<std::uintptr_t>(d_w)) &
       15U) == 0) {
    LaunchGemvBf16ToF32(d_a, d_w, d_c, in_d, out_d, stream_);
    return true;
  }
  const float alpha = 1.0f;
  const rocblas_status st = rocblas_gemm_ex(
      static_cast<rocblas_handle>(rocblas_), rocblas_operation_transpose,
      rocblas_operation_none, out_d, seq, in_d, &alpha, d_w,
      rocblas_datatype_bf16_r, in_d, d_a, rocblas_datatype_bf16_r, in_d, &beta,
      d_c, rocblas_datatype_f32_r, out_d, d_c, rocblas_datatype_f32_r, out_d,
      rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  if (st != rocblas_status_success) {
    if (error != nullptr)
      *error = "rocblas_gemm_ex LinearBf16ToF32 failed";
    return false;
  }
  return true;
}

bool HipContext::SpatialGemmF32(const float* d_w, const float* d_col,
                                float* d_y, int c_out, int k_dim, int n_pix,
                                int ldc, std::string* error) {
  if (!EnsureReady(error))
    return false;
  if (c_out <= 0 || k_dim <= 0 || n_pix <= 0)
    return true;
  const int eff_ldc = ldc > 0 ? ldc : n_pix;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const rocblas_status st = rocblas_sgemm(
      static_cast<rocblas_handle>(rocblas_), rocblas_operation_none,
      rocblas_operation_none, n_pix, c_out, k_dim, &alpha, d_col, n_pix, d_w,
      k_dim, &beta, d_y, eff_ldc);
  if (st != rocblas_status_success) {
    if (error != nullptr)
      *error = "rocblas_sgemm SpatialGemmF32 failed";
    return false;
  }
  return true;
}

}  // namespace gufo::models::ace_music_v1_flash
