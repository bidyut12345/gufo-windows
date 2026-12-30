#ifndef GUFO_MODELS_QWEN_IMAGE_21_HIP_RUNTIME_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_HIP_RUNTIME_HPP_

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <array>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen_image_21/hip/blas.hpp"
#include "src/models/qwen_image_21/lora.hpp"
#include "src/models/qwen_image_21/model.hpp"
#include "src/models/qwen_image_21/weights.hpp"

namespace gufo::hip {
class WeightUpload;
}

namespace gufo::models::qwen_image_21::hip {

void Check(hipError_t status);

// Model-private operators; callers supply validated dimensions and buffers.
bool DenseShape(int channels, int inner);
// Pads to whole 16-row fragments. Columns must be a multiple of 16.
void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream);
void PackDense16FromFloat(const float* input, std::uint16_t* output, int rows,
                          int cols, hipStream_t stream);
struct LoraFactor {
  const float* up{nullptr};
  const float* down{nullptr};
  int rank{0};
  float scale{1.0F};
};
bool MergeLoraPackDense16(const std::uint16_t* w_bf16,
                          std::uint16_t* out_packed, int rows, int cols,
                          const LoraFactor* factors, int factor_count,
                          hipStream_t stream);
// The last tile of a projection reads up to 1.5 KiB past its packed input.
bool DenseBf16(const std::uint16_t* weights, const std::uint16_t* input,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream);
// Projection of 4096 channels into the value blocks of 128-wide heads;
// `stride` counts 16-row blocks per head.
void DenseValues(const std::uint16_t* weights, const std::uint16_t* input,
                 std::uint16_t* output, int stride, int rows, int channels,
                 hipStream_t stream);
// All inputs and the output use PackDense16 layout.
bool DenseSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                 const std::uint16_t* input, std::uint16_t* output, int rows,
                 int channels, int inner, hipStream_t stream);
/// kHalf pads the right and bottom edges only, kDouble repeats every pixel.
enum class Sampling { kSame, kHalf, kDouble };
/// Square 1x1 and 3x3 kernels of the VAE.
bool ConvolutionShape(int channels, int outputs, int kernel);
int ConvolutionColumns(int channels, int kernel);
// Orders trained weights by tap; PackDense16 of the result, with
// ConvolutionColumns columns, is what Convolve reads.
void OrderConvolution(const std::uint16_t* weights, std::uint16_t* output,
                      int outputs, int channels, int kernel,
                      hipStream_t stream);
/// Values of an image in the blocks that 3x3 kernels read.
constexpr std::size_t ImageBlockValues(int height, int width, int channels) {
  return (static_cast<std::size_t>(height) + 2) * (width + 2) *
         ((channels + 15) / 16 * 16);
}
// `gamma` applies the RMS norm and SiLU as well.
void PackImage(const std::uint16_t* input, const std::uint16_t* gamma,
               std::uint16_t* output, int height, int width, int channels,
               hipStream_t stream);
/// Rows that 1x1 kernels read at least; smaller images need spare rows.
constexpr int kConvolveRows = 64;
// `input` holds image blocks for 3x3 kernels and plain rows for 1x1 kernels.
// `bias` and `residual` are optional.
bool Convolve(const std::uint16_t* input, const std::uint16_t* weights,
              const std::uint16_t* bias, const std::uint16_t* residual,
              std::uint16_t* output, int height, int width, int channels,
              int outputs, int kernel, Sampling sampling, hipStream_t stream);
// weight[rows x cols] = beta * weight + scale * up[rows x rank] *
// down[rank x cols]; FP32, row-major.
void LoraLowRank(hipblasHandle_t blas, float* weight, const float* up,
                 const float* down, int rows, int cols, int rank, float scale,
                 float beta = 1.0F);
// ComfyUI DoRA on the output axis; norms are of `weight` before this update.
void LoraDora(float* weight, const float* delta, const float* magnitude,
              int rows, int cols, float strength, hipStream_t stream);
// Single-term DoRA directly from a BF16 base weight. Writes BF16 to `out_bf16`
// when non-null, or FP32 in-place to `delta_inout` when `out_bf16` is null.
void LoraDoraFromBf16(const std::uint16_t* weight_bf16, float* delta_inout,
                      std::uint16_t* out_bf16, const float* magnitude, int rows,
                      int cols, float strength, hipStream_t stream);
void ConvertF16ToFloat(const std::uint16_t* input, float* output,
                       std::size_t count, hipStream_t stream);
/// Deterministic full-tensor L1 distance reduction for TeaCache.
/// `scratch` must hold at least 256 floats; on completion, scratch[0] holds
/// sum(|current - previous|) and scratch[1] holds sum(|previous|).
void TeaCacheRelativeL1(const std::uint16_t* current,
                        const std::uint16_t* previous, std::size_t count,
                        float* scratch, hipStream_t stream);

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

enum class Norm { kLayer, kRms, kZeroRms, kVae };
enum class Activation { kSilu, kGeluTanh, kGelu, kIdentity };
/// Adjacent channels (2i, 2i + 1) in FP32, or halves (i, i + 64) in BF16.
enum class RotaryPairs { kAdjacent, kSplit };
void NormalizeRows(const std::uint16_t* input, std::uint16_t* output,
                   const std::uint16_t* weight, const std::uint16_t* bias,
                   int rows, int cols, Norm kind, float epsilon,
                   hipStream_t stream, bool silu = false);
// Normalized and rotated 128-wide heads in the query or key blocks of
// Attention128; `stride` counts blocks per head, `pitch` their distance.
void NormalizeRotary128(const std::uint16_t* input, std::uint16_t* output,
                        const std::uint16_t* weight, const float* frequencies,
                        int rows, int heads, int stride, int pitch,
                        float epsilon, RotaryPairs pairs, hipStream_t stream);
// Fused QKV rows of 16 72-wide vision heads to the blocks of Attention72.
void RotaryHeads72(const std::uint16_t* input, std::uint16_t* queries,
                   std::uint16_t* keys, const float* frequencies, int rows,
                   hipStream_t stream);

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
  /// Packed buffer of whole 16-row fragments, with spare bytes for read-ahead.
  Matrix NewPacked(int rows, int cols);
  Matrix Upload(std::span<const float> values, int rows, int cols);
  /// FP32 rotary tables; logical storage uses two BF16-sized slots per float.
  Matrix UploadFloat(std::span<const float> values, int rows, int cols);
  /// Attention key limits; one int per query row.
  Matrix UploadLimits(std::span<const int> limits);
  Matrix Weight(std::string_view name);
  /// Replace the adapter terms by target name. Weights whose terms change
  /// are dropped and rebuild from the checkpoint originals on next use. Returns
  /// the names to rebuild for the switch: every target whose terms change or
  /// that is not resident, and the dropped weights that lost their terms.
  std::vector<std::string> SetLoras(
      std::map<std::string, std::vector<LoraTerm>, std::less<>> terms);
  /// Upload every weight under `prefix` that is not resident through the
  /// bounded file-streaming path, merging adapter terms as on first load.
  /// False when the files cannot be streamed; Weight() then reads the mapping.
  bool UploadMissing(std::string_view prefix,
                     const CancellationCheck& cancelled = {}) {
    return UploadGroup(prefix, cancelled);
  }
  /// Release transient LoRA merge scratch and cached factor buffers.
  void ReleaseLoraScratch();
  Matrix Linear(const Matrix& x, const std::string& name);
  Matrix Normalize(const Matrix& x, Norm kind, const std::string& weight = {},
                   float epsilon = 1e-6F);
  Matrix Activate(const Matrix& x, Activation activation);
  Matrix GatedLinear(const Matrix& x, const std::string& gate,
                     const std::string& up);
  Matrix Add(const Matrix& a, const Matrix& b);
  Matrix Sub(const Matrix& a, const Matrix& b);
  /// Deterministic relative L1 distance sum(|current - previous|) / sum(|previous|).
  float RelativeL1(const Matrix& current, const Matrix& previous);
  Matrix ModulationFactors(const Matrix& mod, bool gates);
  Matrix Modulate(const Matrix& x, const Matrix& mod, int part,
                  const Matrix& residual);
  /// Packed LayerNorm(x) * mod.
  Matrix NormalizeModulate(const Matrix& x, const Matrix& mod, int part);
  /// One head as wide as its rows.
  Matrix Attention(const Matrix& q, const Matrix& k, const Matrix& v);
  Matrix Concat(std::span<const Matrix> matrices);
  /// At least `rows` rows; the added ones hold arbitrary values.
  Matrix Pad(const Matrix& x, int rows);
  struct HeadNames {
    std::string q, k, v, q_norm, k_norm;
  };
  /// Project 4096-wide rows to normalized, rotated queries and keys and to
  /// values, stored from `row` (a multiple of 16) of the NewPacked buffers.
  void ProjectHeads(const Matrix& x, const HeadNames& names,
                    const Matrix& frequencies, RotaryPairs pairs,
                    const Matrix& queries, const Matrix& keys, int row);
  /// Leading rows of a key/value buffer.
  struct KeyRows {
    Matrix keys;
    int rows{0};
  };
  /// Packed attention of queries [start, start + count), `start` a multiple of
  /// 16, over the concatenated spans. Query i sees its first `limits` keys.
  Matrix HeadAttention(const Matrix& queries, int start, int count,
                       std::span<const KeyRows> spans,
                       const Matrix& limits = {});
  /// Attention of the vision encoder over fused QKV rows.
  Matrix VisionAttention(const Matrix& qkv, const Matrix& frequencies);
  std::size_t CachedBytes() const;
  /// Bytes of a weight group that are not resident yet.
  std::size_t MissingBytes(std::string_view prefix) const;
  Matrix Columns(const Matrix& x, int start, int count);
  Matrix Embed(const Matrix& weights, std::span<const std::uint32_t> ids);
  Matrix ReplaceRows(const Matrix& x, const Matrix& values,
                     std::span<const int> positions, bool add);
  Matrix Conv(const Matrix& x, int height, int width, const std::string& name,
              const ConvOptions& options = {});
  Matrix DownShortcut(const Matrix& x, int height, int width, int out_channels,
                      int temporal, int spatial);
  Matrix UpShortcut(const Matrix& x, int height, int width, int out_channels,
                    int temporal);
  Matrix Euler(const Matrix& x, const Matrix& velocity, float dt);
  Matrix Guidance(const Matrix& positive, const Matrix& negative, float scale);
  Matrix NoiseMix(const Matrix& noise, const Matrix& image, float sigma);
  Matrix LatentScale(const Matrix& x, std::span<const float> mean,
                     std::span<const float> stddev, bool encode);
  Matrix VisionPosition(const Matrix& x, int height, int width);
  std::vector<float> Download(const Matrix& matrix);
  /// RGBA bytes to pixels in [-1, 1] and back.
  Matrix UploadPixels(std::span<const std::uint8_t> rgba);
  std::vector<std::uint8_t> DownloadPixels(const Matrix& pixels);
  void Observe(const Observer& observer, std::string_view name,
               const Matrix& matrix);
  void Synchronize();
  /// Drop a resident weight component (e.g. the text encoder after the
  /// prompts are encoded); it reloads on next use. Also trims the pool.
  void Evict(std::string_view prefix);
  /// Release the upload threads and buffers kept between weight groups.
  void EndUploads();
  /// Return cached pool blocks to HIP. Freed tensors otherwise stay cached
  /// (up to 8 GB) and push the next phase into shared (host) memory.
  void Trim();
  /// Bounds the freed blocks kept for reuse (default 8 GB). Shrinking it
  /// needs an idle stream.
  void SetCacheLimit(std::size_t bytes);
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
  std::map<std::string, std::vector<LoraTerm>, std::less<>> loras_;
  std::vector<std::string_view> prefetched_groups_;
  // Kept between consecutive groups, until EndUploads or Trim.
  std::unique_ptr<gufo::hip::WeightUpload> uploader_;
  Matrix packed_source_, packed_input_;
  std::size_t weight_bytes_{0};
  // Pinned buffers for weight uploads; see Runtime::UploadMapped.
  std::array<void*, 2> staging_{};
  std::array<hipEvent_t, 2> staging_done_{};
  std::size_t staging_slot_{0};
  std::size_t staging_offset_{0};
  // Reusable FP32 merge scratch and cached down factor during a LoRA switch.
  Matrix lora_scratch_;
  std::size_t lora_scratch_bytes_{0};
  const void* cached_down_source_{nullptr};
  LoraDtype cached_down_dtype_{LoraDtype::kF32};
  std::size_t cached_down_count_{0};
  Matrix cached_down_;
  std::vector<Matrix> lora_garbage_;
  /// Device buffers for one weight: `m` in BF16, plus `raw` for F32/quantized.
  struct StagedWeight {
    Matrix m, raw;
  };
  Matrix Raw(std::size_t bytes, bool exact = false);
  Matrix NewExact(int rows, int cols);
  Matrix PackedInput(const Matrix& x);
  void CopyToDevice(void* device, const void* host, std::size_t bytes);
  void UploadMapped(void* device, const void* host, std::size_t bytes);
  StagedWeight Stage(const qwen_image_21::Weight& w);
  bool UploadGroup(std::string_view prefix,
                   const CancellationCheck& cancelled = {});
  Matrix Store(std::string_view name, const qwen_image_21::Weight& w,
               StagedWeight target, std::vector<Matrix>* garbage = nullptr);
  Matrix EnsureLoraScratch(std::size_t bytes);
  Matrix UploadLoraTensor(const LoraTensor& tensor, std::size_t first,
                          std::size_t count, bool cache,
                          std::vector<Matrix>* garbage);
  void MergeLoras(Matrix& weight, const Matrix* fp32_base,
                  std::span<const LoraTerm> terms, bool pack_output,
                  std::vector<Matrix>* garbage);
  void Matmul(const Matrix& x, const Matrix& w, Matrix& output,
              const Matrix* bias = nullptr, bool convolution = false);
};

}  // namespace gufo::models::qwen_image_21::hip
#endif
