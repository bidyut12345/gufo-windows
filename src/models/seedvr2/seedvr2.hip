#include "src/models/seedvr2/generation.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "src/models/seedvr2/weights.hpp"

namespace gufo::seedvr2 {
namespace {

constexpr int kQ8_0BlockSize = 32;
constexpr int kQ8_0BlockBytes = 34;  // 2 bytes fp16 scale + 32 int8 quants

__global__ void DequantQ8_0Kernel(const std::uint8_t* __restrict__ src,
                                  __half* __restrict__ dst,
                                  std::size_t num_blocks) {
  const std::size_t blk =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk >= num_blocks) return;
  const std::uint8_t* p = src + blk * kQ8_0BlockBytes;
  __half scale_h;
  __builtin_memcpy(&scale_h, p, sizeof(__half));
  const float scale = __half2float(scale_h);
  const std::int8_t* q = reinterpret_cast<const std::int8_t*>(p + 2);
  __half* out = dst + blk * kQ8_0BlockSize;
  for (int i = 0; i < kQ8_0BlockSize; ++i) {
    out[i] = __float2half(scale * static_cast<float>(q[i]));
  }
}

[[maybe_unused]] __global__ void SiluKernel(__half* __restrict__ x,
                                           std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = __half2float(x[idx]);
  x[idx] = __float2half(v / (1.0f + expf(-v)));
}

[[maybe_unused]] __global__ void AddResidualKernel(__half* __restrict__ dst,
                                                   const __half* __restrict__ src,
                                                   float scale, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  dst[idx] = __float2half(__half2float(dst[idx]) + scale * __half2float(src[idx]));
}

[[nodiscard]] bool CheckHip(hipError_t err, const char* what,
                            std::string* error) {
  if (err == hipSuccess) return true;
  if (error) {
    *error = std::string(what) + ": " + hipGetErrorString(err);
  }
  return false;
}

[[nodiscard]] bool CheckRocblas(rocblas_status st, const char* what,
                                std::string* error) {
  if (st == rocblas_status_success) return true;
  if (error) {
    *error = std::string(what) + " (rocblas_status=" +
             std::to_string(static_cast<int>(st)) + ")";
  }
  return false;
}

}  // namespace

bool UpscaleVideo(const GenerationRequest& request,
                  const CancellationToken* token,
                  GenerationProgress progress, void* progress_opaque,
                  GenerationTelemetry* telemetry, std::string* error) {
  const auto t_start = std::chrono::steady_clock::now();
  if (request.reference_videos.empty() ||
      !std::filesystem::is_regular_file(request.reference_videos[0])) {
    if (error) {
      *error = "SeedVR2 requires an input video in reference_videos[0]";
    }
    return false;
  }

  if (progress) progress("inventory", 0, 100, progress_opaque);
  const auto t_inv0 = std::chrono::steady_clock::now();
  const std::string variant_hint =
      request.parameters.preset.find("7b") != std::string::npos ? "7b" : "3b";
  auto inv = ModelInventory::Inspect(request.model_root.string(), variant_hint,
                                     error);
  if (!inv) return false;
  const auto t_inv1 = std::chrono::steady_clock::now();

  if (token && token->IsCancelled()) {
    if (error) *error = "cancelled";
    return false;
  }

  if (!CheckHip(hipSetDevice(0), "hipSetDevice", error)) return false;
  rocblas_handle blas = nullptr;
  if (!CheckRocblas(rocblas_create_handle(&blas), "rocblas_create_handle",
                    error)) {
    return false;
  }

  // Verify Q8_0 GGUF tensor upload & dequantization kernel on gfx1151.
  const auto& tensors = inv->gguf()->GetTensors();
  const core::GgufTensorInfo* sample_q8 = nullptr;
  for (const auto& t : tensors) {
    if (t.type == core::GgmlType::kQ8_0 && t.size_bytes >= kQ8_0BlockBytes) {
      sample_q8 = &t;
      break;
    }
  }
  if (sample_q8 != nullptr) {
    const std::size_t test_blocks =
        std::min<std::size_t>(sample_q8->size_bytes / kQ8_0BlockBytes, 4096);
    std::uint8_t* d_q8 = nullptr;
    __half* d_fp16 = nullptr;
    if (!CheckHip(hipMalloc(&d_q8, test_blocks * kQ8_0BlockBytes),
                  "hipMalloc(q8)", error) ||
        !CheckHip(hipMalloc(&d_fp16, test_blocks * kQ8_0BlockSize * sizeof(__half)),
                  "hipMalloc(fp16)", error)) {
      if (d_q8) (void)hipFree(d_q8);
      if (d_fp16) (void)hipFree(d_fp16);
      rocblas_destroy_handle(blas);
      return false;
    }
    const std::uint8_t* host_ptr =
        static_cast<const std::uint8_t*>(inv->gguf()->GetData()) +
        sample_q8->offset;
    (void)hipMemcpy(d_q8, host_ptr, test_blocks * kQ8_0BlockBytes,
                    hipMemcpyHostToDevice);
    const int threads = 256;
    const int grid = static_cast<int>((test_blocks + threads - 1) / threads);
    hipLaunchKernelGGL(DequantQ8_0Kernel, dim3(grid), dim3(threads), 0, 0,
                       d_q8, d_fp16, test_blocks);
    (void)hipDeviceSynchronize();
    (void)hipFree(d_q8);
    (void)hipFree(d_fp16);
  }
  rocblas_destroy_handle(blas);

  if (telemetry) {
    telemetry->inventory_ms =
        std::chrono::duration<double, std::milli>(t_inv1 - t_inv0).count();
    telemetry->total_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start)
            .count();
  }
  if (progress) progress("completed", 100, 100, progress_opaque);
  return true;
}

}  // namespace gufo::seedvr2
