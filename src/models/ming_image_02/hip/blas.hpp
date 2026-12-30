#ifndef GUFO_MODELS_MING_IMAGE_02_HIP_BLAS_HPP_
#define GUFO_MODELS_MING_IMAGE_02_HIP_BLAS_HPP_

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <memory>

namespace gufo::models::ming_image_02::hip {

/// Cached hipBLASLt BF16 GEMM plans for row-major `output[rows, channels] =
/// input[rows, inner] * weight[channels, inner]^T`.
class Gemm {
public:
  Gemm();
  ~Gemm();
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;

  bool Run(const void* weight, const void* input, void* output, int rows,
           int channels, int inner, bool float_output, hipStream_t stream);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::ming_image_02::hip

#endif  // GUFO_MODELS_MING_IMAGE_02_HIP_BLAS_HPP_
