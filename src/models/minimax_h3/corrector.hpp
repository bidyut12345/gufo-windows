#ifndef GUFO_MODELS_MINIMAX_H3_CORRECTOR_HPP_
#define GUFO_MODELS_MINIMAX_H3_CORRECTOR_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {

inline constexpr std::size_t kCorrectorVideoChannels = 24;
inline constexpr std::size_t kCorrectorTextDim = 5120;
inline constexpr std::size_t kCorrectorWidth = 1280;
inline constexpr std::size_t kCorrectorDepth = 55;
inline constexpr std::size_t kCorrectorHeads = 20;
inline constexpr std::size_t kCorrectorHeadDim = 64;
inline constexpr std::size_t kCorrectorMlpRatio = 4;
inline constexpr std::size_t kCorrectorMlpHidden =
    kCorrectorWidth * kCorrectorMlpRatio;
inline constexpr std::size_t kCorrectorTimeEmbedDim = 256;
inline constexpr std::size_t kCorrectorPatchWidth =
    kCorrectorVideoChannels * 4U;

struct CorrectorConfig {
  int video_channels{24};
  int text_dim{5120};
  int width{1280};
  int depth{55};
  int heads{20};
  int head_dim{64};
  int mlp_ratio{4};
  int time_embed_dim{256};
  std::array<int, 3> patch{1, 2, 2};
  float norm_eps{1e-5F};
};

struct CorrectorTensorEntry {
  DType dtype{DType::kFloat32};
  std::vector<std::uint64_t> shape;
  std::uint64_t file_offset{0};
  std::uint64_t payload_bytes{0};
};

struct CorrectorSafetensorsInfo {
  CorrectorConfig config;
  std::uint64_t file_bytes{0};
  std::unordered_map<std::string, CorrectorTensorEntry> tensors;
};

[[nodiscard]] bool ParseCorrectorMetadata(std::string_view metadata_json,
                                          CorrectorConfig* out,
                                          std::string* error = nullptr);

[[nodiscard]] bool InspectCorrectorSafetensors(
    const std::filesystem::path& path, CorrectorSafetensorsInfo* out,
    std::string* error = nullptr);

[[nodiscard]] std::optional<std::filesystem::path> ResolveS3CorrectorPath(
    const std::filesystem::path& model_root, std::string_view variant_dir,
    const std::filesystem::path& source_manifest,
    const std::filesystem::path& explicit_path, std::string* error = nullptr);

void ComputeCorrectorTimeEmbedding(float sigma, float sigma_next,
                                   std::span<float> out_768) noexcept;

void BoundCorrectorResidualHost(std::span<const float> raw,
                                std::span<const float> velocity,
                                float budget_fraction, float velocity_floor,
                                std::span<float> applied,
                                float* ratio_out = nullptr) noexcept;

class S3CorrectorSession {
public:
  ~S3CorrectorSession();

  S3CorrectorSession(const S3CorrectorSession&) = delete;
  S3CorrectorSession& operator=(const S3CorrectorSession&) = delete;
  S3CorrectorSession(S3CorrectorSession&&) noexcept;
  S3CorrectorSession& operator=(S3CorrectorSession&&) noexcept;

  [[nodiscard]] static std::unique_ptr<S3CorrectorSession> Create(
      const std::filesystem::path& corrector_path,
      std::span<const std::uint16_t> text_layer50, std::size_t text_rows,
      const GenerationGeometry& geometry, const CancellationToken* cancellation,
      std::string* error = nullptr);

  [[nodiscard]] bool ApplyStep(float* video_sample_f32,
                               float* video_velocity_f32, float sigma,
                               float sigma_next, float strength,
                               float budget_fraction, float velocity_floor,
                               void* stream, std::string* error = nullptr);

private:
  struct Impl;
  explicit S3CorrectorSession(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_CORRECTOR_HPP_
