#ifndef GUFO_MODELS_LTX_25_RUNTIME_HPP_
#define GUFO_MODELS_LTX_25_RUNTIME_HPP_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::ltx_25 {

enum class DType : std::uint8_t {
  kBf16,
  kF16,
  kF32,
  kInt8,
  kUint8,
  kUint32,
  kQ4_0_RocmFp4,
  kQ8_0_RocmFpx,
};

enum class ComponentKind : std::uint8_t {
  kTransformer,
  kTextEncoder,
  kVideoVae,
  kAudioVae,
};

enum class TransformerLayout : std::uint8_t {
  kOutputMajor,
  kInputMajorV1,
};

struct TensorDescriptor {
  std::string name;
  std::filesystem::path shard;  // relative to model_root
  ComponentKind component{ComponentKind::kTransformer};
  DType dtype{DType::kBf16};
  std::vector<std::uint64_t> shape;
  std::uint64_t file_offset{0};
  std::uint64_t payload_bytes{0};
};

struct ComponentFiles {
  std::filesystem::path transformer;
  std::filesystem::path text_encoder;
  std::filesystem::path video_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path tokenizer_json;
  bool is_distilled{true};
};

struct DitConfig {
  int num_layers{48};
  int num_attention_heads{32};
  int attention_head_dim{128};
  int in_channels{128};
  int out_channels{128};
  int caption_channels{3840};
  int cross_attention_dim{4096};
  int audio_num_attention_heads{32};
  int audio_attention_head_dim{64};
  int audio_out_channels{128};
  int audio_cross_attention_dim{2048};
  int connector_num_layers{8};
  int connector_num_learnable_registers{128};
  float norm_eps{1.0e-6F};
  double positional_embedding_theta{10000.0};
  bool apply_gated_attention{true};
  bool cross_attention_adaln{true};
  bool av_cross_ada_norm{true};
  bool use_audio_video_cross_attention{true};
  TransformerLayout layout{TransformerLayout::kOutputMajor};
};

class ModelInventory {
public:
  static std::optional<ModelInventory> Inspect(
      const std::filesystem::path& model_root,
      const std::filesystem::path& source_manifest, std::string* error);

  const std::filesystem::path& model_root() const { return model_root_; }
  const ComponentFiles& files() const { return files_; }
  const DitConfig& dit_config() const { return dit_config_; }

  const TensorDescriptor* FindTensor(std::string_view name) const;
  const TensorDescriptor* FindComponentTensor(ComponentKind component,
                                              std::string_view name) const;
  std::vector<int> TensorShape(std::string_view name) const;
  std::size_t TensorCount() const { return descriptors_.size(); }

private:
  std::filesystem::path model_root_;
  ComponentFiles files_;
  DitConfig dit_config_;
  std::vector<TensorDescriptor> descriptors_;
  std::unordered_map<std::string, std::size_t> by_name_;
};

[[nodiscard]] bool DiscoverComponentFiles(
    const std::filesystem::path& model_root, ComponentFiles* out,
    std::string* error);

}  // namespace gufo::ltx_25

#endif
