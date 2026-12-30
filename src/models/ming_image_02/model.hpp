#ifndef GUFO_MODELS_MING_IMAGE_02_MODEL_HPP_
#define GUFO_MODELS_MING_IMAGE_02_MODEL_HPP_

#include <cstdint>
#include <filesystem>
#include <gufo/ext/image.hpp>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::ming_image_02 {

using Image = ext::ImageBuffer;
using Request = ext::ImageRequest;
using Metrics = ext::ImageMetrics;
using Result = ext::ImageResult;
using CancellationCheck = ext::CancellationCheck;
using Lora = ext::ImageLora;
using LoraInfo = ext::ImageLoraInfo;

Image ResizeImage(const Image& image, int width, int height);
std::uint64_t InitialNoiseSeed(std::uint64_t seed,
                               std::span<const Image> images,
                               const Image* init_image = nullptr);

using InsufficientMemory = ext::ImageResourceError;

void ValidateRequest(const Request& request);
float ResolveGuidance(const Request& request);

/// Ming-Image-0.2-Design supports RGBA transparent generation, CFG, and
/// image-to-image (strength < 1).
inline constexpr ext::ImageCapabilities kCapabilities{
    .edits = false,
    .transparent_background = true,
    .guidance = true,
    .image_to_image = true};

/// Exponentially shifted flow-matching sigmas matching
/// inclusionAI/Ming-Image FlowMatchEulerDiscreteScheduler.
/// Returns `steps + 1` values ending in 0.0.
std::vector<float> FlowSigmas(int steps, int image_tokens);
std::vector<float> StrengthTail(std::vector<float> sigmas, double strength);

struct SamplingConfig {
  int default_steps{12};
  float default_cfg{1.0F};
  int ResolveSteps(int requested) const;
  std::vector<float> DenoiseSigmas(int requested, double strength,
                                   int image_tokens) const;
};

class Model {
public:
  explicit Model(const std::filesystem::path& root);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  Result Generate(const Request& request,
                  const CancellationCheck& cancelled = {});
  LoraInfo AddLora(const std::string& name, const std::filesystem::path& path);
  std::vector<Lora> ActiveLoras() const;
  std::vector<std::uint32_t> Tokenize(std::string_view text) const;
  const SamplingConfig& sampling() const;
  bool DeviceLost() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::ming_image_02

#endif  // GUFO_MODELS_MING_IMAGE_02_MODEL_HPP_
