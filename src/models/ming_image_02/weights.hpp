#ifndef GUFO_MODELS_MING_IMAGE_02_WEIGHTS_HPP_
#define GUFO_MODELS_MING_IMAGE_02_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/ming_image_02/model.hpp"

namespace gufo::models::ming_image_02 {

enum class WeightDType : std::uint8_t {
  kBf16,
  kF32,
  kI8,
  kF8E4M3,
  kU8,
};

struct Weight {
  std::vector<int> shape;
  const void* data{nullptr};
  std::size_t bytes{0};
  WeightDType dtype{WeightDType::kBf16};
  std::uint32_t file{0};
  std::uint64_t offset{0};
};

json::Value ReadJson(const std::filesystem::path& path);

class Weights {
public:
  explicit Weights(const std::filesystem::path& root);
  const Weight& Get(std::string_view name) const;
  const Weight* Find(std::string_view name) const;
  bool Contains(std::string_view name) const;
  void Prefetch(std::string_view prefix) const;
  std::vector<std::pair<std::string_view, const Weight*>> Group(
      std::string_view prefix) const;
  std::span<const core::GgufMappedRegion> Files() const { return files_; }
  const SamplingConfig& Sampling() const { return sampling_; }
  float VaeScalingFactor() const { return vae_scaling_factor_; }
  float VaeShiftFactor() const { return vae_shift_factor_; }
  bool IsUnifiedTextEncoder() const { return unified_text_encoder_; }
  bool IsComfyTransformer() const { return comfy_transformer_; }

private:
  void Load(const std::filesystem::path& file, const std::string& prefix,
            bool slice_causal_conv3d = false);
  std::vector<std::shared_ptr<void>> mappings_;
  std::vector<std::span<const std::byte>> regions_;
  std::vector<core::GgufMappedRegion> files_;
  std::map<std::string, Weight, std::less<>> weights_;
  SamplingConfig sampling_;
  float vae_scaling_factor_{8.0064F};
  float vae_shift_factor_{0.0F};
  bool unified_text_encoder_{false};
  bool comfy_transformer_{false};
};

}  // namespace gufo::models::ming_image_02

#endif  // GUFO_MODELS_MING_IMAGE_02_WEIGHTS_HPP_
