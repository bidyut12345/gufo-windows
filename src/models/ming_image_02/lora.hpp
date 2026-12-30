#ifndef GUFO_MODELS_MING_IMAGE_02_LORA_HPP_
#define GUFO_MODELS_MING_IMAGE_02_LORA_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::ming_image_02 {

enum class LoraDtype : std::uint8_t { kBf16, kF16, kF32 };

struct LoraTensor {
  const void* data{nullptr};
  LoraDtype dtype{LoraDtype::kF32};
  std::vector<int> shape;
};

/// Convert elements [first, first + count) of a BF16/F16/F32 adapter tensor to
/// FP32.
std::vector<float> LoraFloats(const LoraTensor& tensor, std::size_t first,
                              std::size_t count);

enum class LoraPatchKind : std::uint8_t { kLora, kLokr, kDiff };

/// One update to a base DiT tensor (`target`). Supports:
///   kLora: W += (strength * scale) * up[first_row:first_row+rows, :] @ down
///   kLokr: W += (strength * scale) * kron(w1, w2)
///   kDiff: W += strength * diff[first_row:first_row+rows, ...]
struct LoraPatch {
  LoraPatchKind kind{LoraPatchKind::kLora};
  std::string target;
  int rows{0};
  int cols{0};       // 1 for 1D bias/norm targets
  int rank{0};       // for kLora
  int first_row{0};  // row offset inside up/diff for fused splits (e.g. qkv)
  float scale{1.0F}; // alpha / rank for kLora, 1.0 for full-rank kLokr/kDiff
  LoraTensor down, up, w1, w2, diff;
};

struct LoraTerm {
  const LoraPatch* patch{nullptr};
  float strength{1.0F};
};

/// A validated Ming-Image-0.2-Design / Z-Image DiT adapter file.
/// Supports standard LoRA (lora_A/B, lora_down/up, optional .alpha/.scale),
/// full-rank LoKr (lokr_w1/lokr_w2), and ComfyUI .diff / .diff_b / fused qkv
/// layouts in BF16, F16, or F32.
class LoraAdapter {
public:
  using BaseShape = std::function<std::vector<int>(std::string_view)>;
  LoraAdapter(const std::filesystem::path& path, const BaseShape& base,
              bool comfy_transformer = false);

  const std::vector<LoraPatch>& patches() const { return patches_; }
  const std::string& format() const { return format_; }
  int min_rank() const;
  int max_rank() const;

private:
  std::shared_ptr<void> mapping_;
  std::vector<LoraPatch> patches_;
  std::string format_;
};

}  // namespace gufo::models::ming_image_02

#endif  // GUFO_MODELS_MING_IMAGE_02_LORA_HPP_
