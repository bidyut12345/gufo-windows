#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_LORA_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_LORA_HPP_

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen38_flash_next/config.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace gufo::models::qwen38_flash_next {

/// Parsed CLI/option LoRA specification: `<path>[:<scale>]`.
struct LoraSpec {
  std::string path;
  float scale{1.0F};
};

/// Parses `<path>[:<scale>]` without splitting Windows drive letters.
[[nodiscard]] std::optional<LoraSpec> ParseLoraSpec(
    std::string_view spec, std::string* error_msg = nullptr);

/// One low-rank adapter pair `W += scale * (B @ A)` (or `A @ B^T` for
/// `token_embd.weight`, where `a` is `[rank, vocab]` and `b` is `[rank, hidden]`).
struct LoraPair {
  TensorRef a;
  TensorRef b;
  std::uint32_t rank{0};
  float scale{1.0F};

  [[nodiscard]] bool empty() const noexcept { return a.empty() || b.empty(); }
};

struct LayerLora {
  LoraPair attn_output;
  LoraPair ssm_out;
  LoraPair ple_value;
  LoraPair shexp_down;
  LoraPair ffn_down_exps;
};

/// Validated `qwen4exp` GGUF LoRA adapter weights bound to a trunk `Config`.
struct LoraWeights {
  std::shared_ptr<const core::GgufReader> reader;
  float user_scale{1.0F};
  float alpha{1.0F};
  std::uint32_t max_rank{0};
  LoraPair token_embd;
  std::vector<LayerLora> layers;

  [[nodiscard]] static std::optional<LoraWeights> Load(
      std::string_view spec, const Config& config,
      std::string* error_msg = nullptr);
};

}  // namespace gufo::models::qwen38_flash_next

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_LORA_HPP_
