#ifndef GUFO_MODELS_MING_IMAGE_02_HIP_RUNTIME_HPP_
#define GUFO_MODELS_MING_IMAGE_02_HIP_RUNTIME_HPP_

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/ming_image_02/hip/attention.hpp"
#include "src/models/ming_image_02/hip/blas.hpp"
#include "src/models/ming_image_02/lora.hpp"
#include "src/models/ming_image_02/model.hpp"
#include "src/models/ming_image_02/weights.hpp"

namespace gufo::models::ming_image_02::hip {

void Check(hipError_t status);

void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream);

enum class Sampling { kSame, kHalf, kDouble };

bool ConvolutionShape(int channels, int outputs, int kernel);
int ConvolutionColumns(int channels, int kernel);
void OrderConvolution(const std::uint16_t* weights, std::uint16_t* output,
                      int outputs, int channels, int kernel,
                      hipStream_t stream);
constexpr std::size_t ImageBlockValues(int height, int width, int channels) {
  return (static_cast<std::size_t>(height) + 2) * (width + 2) *
         ((channels + 15) / 16 * 16);
}
void PackImage(const std::uint16_t* input, const std::uint16_t* gamma,
               std::uint16_t* output, int height, int width, int channels,
               hipStream_t stream);
constexpr int kConvolveRows = 64;
bool Convolve(const std::uint16_t* input, const std::uint16_t* weights,
              const std::uint16_t* bias, const std::uint16_t* residual,
              std::uint16_t* output, int height, int width, int channels,
              int outputs, int kernel, Sampling sampling, hipStream_t stream);

struct Matrix {
  std::shared_ptr<void> owner;
  std::uint16_t* data{nullptr};
  int rows{0};
  int cols{0};
  bool packed{false};
  std::size_t size() const { return static_cast<std::size_t>(rows) * cols; }
  Matrix Slice(int start, int count) const;
  Matrix Reshape(int r, int c) const;
};

struct FloatBuffer {
  std::shared_ptr<void> owner;
  float* data{nullptr};
  int rows{0};
  int cols{0};
  std::size_t size() const { return static_cast<std::size_t>(rows) * cols; }
};

enum class RotaryKind {
  kNone,
  kSplitPartial64,     // BailingMoeV2: rotate_half on first 64 dims of 128
  kSplitFull128,       // Qwen2 connector: rotate_half on all 128 dims
  kAdjacentComplex128, // S3-DiT: adjacent pairs (2k, 2k+1) complex mul in FP32
};

struct ConvOptions {
  std::string norm;
  Matrix residual;
  Sampling sampling{Sampling::kSame};
};

class Runtime {
public:
  explicit Runtime(const Weights& weights);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  Matrix New(int rows, int cols);
  Matrix NewPacked(int rows, int cols);
  FloatBuffer NewFloat(int rows, int cols);
  Matrix Upload(std::span<const float> values, int rows, int cols);
  FloatBuffer UploadFloat(std::span<const float> values, int rows, int cols);
  Matrix UploadInt32(std::span<const int> values);
  std::vector<float> Download(const Matrix& matrix);
  std::vector<float> DownloadFloat(const FloatBuffer& buf);

  /// Cached BF16 weight on device (dequantizing I8/ConvRot/F8/F32 and slicing
  /// 5D VAE Conv3D weights as needed).
  Matrix Weight(std::string_view name);
  const Weights& weights() const { return weights_; }

  /// Load a single MoE expert slice from a stacked 3D `[E, rows, cols]` weight
  /// into a transient BF16 Matrix (dequantizing INT8+ConvRot on GPU).
  /// When `expert_buf` is large enough it is reused across experts.
  Matrix LoadExpertSlice(std::string_view weight_name, int expert_idx,
                         int expert_rows, int expert_cols);
  void SyncStream();

  /// Row-major `x[rows, K] * W[N, K]^T + optional bias`.
  Matrix Linear(const Matrix& x, std::string_view prefix);
  Matrix LinearMat(const Matrix& x, const Matrix& w,
                   const Matrix* bias = nullptr);
  FloatBuffer LinearFloat(const Matrix& x, std::string_view weight_name);

  /// Norms & activations
  Matrix RmsNorm(const Matrix& x, std::string_view weight_name, float eps);
  Matrix RmsNormModScale(const Matrix& x, std::string_view weight_name,
                         const Matrix& scale_row, int scale_offset, float eps);
  Matrix LayerNormNoAffineModScale(const Matrix& x, const Matrix& scale_row,
                                   float eps);
  Matrix VaeNorm(const Matrix& x, std::string_view gamma_name);
  Matrix Silu(const Matrix& x);
  Matrix SwiGlu(const Matrix& gate, const Matrix& up);
  Matrix SwiGluChunked(const Matrix& gate_up);
  Matrix Add(const Matrix& a, const Matrix& b);
  Matrix AddTanhGated(const Matrix& x, const Matrix& gate_row, int gate_offset,
                      const Matrix& y);

  /// Sequence / tensor helpers
  Matrix Embed(std::string_view weight_name,
               std::span<const std::uint32_t> ids);
  Matrix ReplaceSpan(const Matrix& x, const Matrix& values, int start_row);
  Matrix ConcatRows(std::span<const Matrix> parts);
  Matrix ConcatCols(std::span<const Matrix> parts);
  Matrix SliceCols(const Matrix& x, int start_col, int count_cols);
  Matrix GatherRows(const Matrix& x, std::span<const int> row_indices);
  void ZeroFloat(FloatBuffer& buf);
  void ScatterAddWeighted(FloatBuffer& dst, const Matrix& src,
                          std::span<const int> row_indices,
                          std::span<const float> weights);
  void ScatterAddWeightedBatched(FloatBuffer& dst, const Matrix& src,
                                 const int* dev_indices,
                                 const float* dev_weights, int count);
  Matrix GatherRowsDev(const Matrix& x, const int* dev_indices, int count);
  Matrix FloatToBf16(const FloatBuffer& src);

  /// 128-wide head attention (supports GQA repeat, optional q/k RMSNorm,
  /// optional RoPE, optional causal limits).
  Matrix Attend128(const Matrix& q, const Matrix& k, const Matrix& v,
                   int q_heads, int kv_heads, std::string_view q_norm_name,
                   std::string_view k_norm_name, float norm_eps,
                   const FloatBuffer* rope, RotaryKind rotary_kind,
                   const Matrix* limits = nullptr);

  /// Single-head VAE mid-block attention (arbitrary channel dim, e.g., 384).
  Matrix SingleHeadAttention(const Matrix& q, const Matrix& k, const Matrix& v);

  /// VAE Conv (1x1 or 3x3, optional fused norm+SiLU, residual, kSame/kHalf/kDouble).
  Matrix Conv(const Matrix& x, int height, int width, std::string_view name,
              const ConvOptions& options = {});

  /// Diffusion latent & pixel helpers
  Matrix Patchify2x2(const FloatBuffer& latent, int lat_h, int lat_w);
  FloatBuffer Unpatchify2x2(const Matrix& tokens, int lat_h, int lat_w);
  void EulerStepNegated(FloatBuffer& latent, const FloatBuffer& pred, float dt);
  FloatBuffer CfgCombine(const FloatBuffer& pos, const FloatBuffer& neg,
                         float scale);
  Matrix LatentToVaeInput(const FloatBuffer& latent, float scaling_factor,
                          float shift_factor);
  FloatBuffer VaeOutputToLatent(const Matrix& encoded, float scaling_factor,
                                float shift_factor);
  void MixNoise(FloatBuffer& latent, const FloatBuffer& clean, float sigma);
  Matrix UploadPixels(std::span<const std::uint8_t> rgba);
  std::vector<std::uint8_t> DownloadPixels(const Matrix& pixels);

  void Synchronize();
  void Evict(std::string_view prefix);
  void Trim();
  /// Install active LoRA/LoKr/diff terms and evict any cached weights whose
  /// term list changed. Returns the targets whose terms changed.
  std::vector<std::string> SetLoras(
      std::map<std::string, std::vector<LoraTerm>, std::less<>> terms);
  /// Eagerly rebuild/merge the given targets into `device_weights_`.
  void ApplyLoraTargets(const std::vector<std::string>& targets);
  std::size_t WeightBytes() const { return weight_bytes_; }
  hipStream_t stream() const { return stream_; }

private:
  struct Pool;
  std::shared_ptr<Pool> pool_;
  const Weights& weights_;
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  Gemm gemm_;
  std::map<std::string, Matrix, std::less<>> device_weights_;
  std::map<std::string, std::vector<LoraTerm>, std::less<>> lora_terms_;
  std::size_t weight_bytes_{0};
  Matrix Raw(std::size_t bytes);
  void CopyH2DAsync(void* dst, const void* src, std::size_t bytes);
  void CopyH2D(void* dst, const void* src, std::size_t bytes);
  void Matmul(const Matrix& x, const Matrix& w, void* out_ptr,
              bool float_output, const Matrix* bias = nullptr);
  void MergeLoraIntoFloat(float* dst, int rows, int cols,
                          const std::vector<LoraTerm>& terms);
};

}  // namespace gufo::models::ming_image_02::hip

#endif  // GUFO_MODELS_MING_IMAGE_02_HIP_RUNTIME_HPP_
