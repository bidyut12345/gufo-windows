#include "src/models/qwen38_flash_next/lora.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <unordered_map>
#include <utility>

namespace gufo::models::qwen38_flash_next {
namespace {

void AssignError(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
}

bool SupportedLoraType(core::GgmlType type) noexcept {
  return type == core::GgmlType::kF32 || type == core::GgmlType::kF16 ||
         type == core::GgmlType::kBF16;
}

TensorRef MakeRef(const core::GgufTensorInfo& info) {
  TensorRef ref;
  ref.data = info.data;
  ref.type = info.type;
  ref.cols = info.dimensions.size() > 0 ? info.dimensions[0] : 1;
  ref.rows = info.dimensions.size() > 1 ? info.dimensions[1] : 1;
  ref.experts = info.dimensions.size() > 2 ? info.dimensions[2] : 1;
  ref.name = info.name;
  return ref;
}

bool ParseLayerIndex(std::string_view s, std::uint32_t* out) {
  if (s.empty() || (s.size() > 1 && s[0] == '0')) {
    return false;
  }
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), *out);
  return ec == std::errc{} && end == s.data() + s.size();
}

}  // namespace

std::optional<LoraSpec> ParseLoraSpec(std::string_view spec,
                                      std::string* error_msg) {
  if (spec.empty()) {
    AssignError(error_msg, "LoRA path must not be empty");
    return std::nullopt;
  }
  const std::size_t last_slash = spec.find_last_of("/\\");
  const std::size_t colon = spec.rfind(':');
  // A colon at index 1 (e.g. `C:\...`) or before the last path separator is
  // part of the path, not a `:SCALE` suffix.
  if (colon != std::string_view::npos &&
      (last_slash == std::string_view::npos ? colon > 1 : colon > last_slash)) {
    const std::string_view scale_sv = spec.substr(colon + 1);
    const std::string_view path_sv = spec.substr(0, colon);
    if (path_sv.empty() || scale_sv.empty()) {
      AssignError(error_msg, "invalid LoRA specification: " + std::string(spec));
      return std::nullopt;
    }
    const std::string scale_str(scale_sv);
    char* end = nullptr;
    const float scale = std::strtof(scale_str.c_str(), &end);
    if (end == scale_str.c_str() || *end != '\0' || !std::isfinite(scale) ||
        std::abs(scale) > 10.0F) {
      AssignError(error_msg,
                  "LoRA scale must be finite and at most 10 in magnitude");
      return std::nullopt;
    }
    return LoraSpec{.path = std::string(path_sv), .scale = scale};
  }
  return LoraSpec{.path = std::string(spec), .scale = 1.0F};
}

std::optional<LoraWeights> LoraWeights::Load(std::string_view spec,
                                             const Config& config,
                                             std::string* error_msg) {
  auto parsed = ParseLoraSpec(spec, error_msg);
  if (!parsed) {
    return std::nullopt;
  }
  auto reader = core::GgufReader::OpenFile(parsed->path, error_msg);
  if (!reader) {
    return std::nullopt;
  }
  if (reader->GetMetadataString("general.architecture") != "qwen4exp") {
    AssignError(error_msg, "LoRA adapter architecture is not qwen4exp");
    return std::nullopt;
  }
  if (reader->GetMetadataString("general.type") != "adapter" ||
      reader->GetMetadataString("adapter.type") != "lora") {
    AssignError(error_msg, "GGUF file is not a LoRA adapter");
    return std::nullopt;
  }
  const float alpha =
      reader->GetMetadataFloat32("adapter.lora_alpha").value_or(1.0F);
  if (!std::isfinite(alpha)) {
    AssignError(error_msg, "invalid adapter.lora_alpha in LoRA GGUF");
    return std::nullopt;
  }

  struct RawPair {
    const core::GgufTensorInfo* a{nullptr};
    const core::GgufTensorInfo* b{nullptr};
  };
  std::unordered_map<std::string, RawPair> pairs;
  for (const auto& t : reader->GetTensors()) {
    constexpr std::string_view kA = ".lora_a";
    constexpr std::string_view kB = ".lora_b";
    if (t.name.ends_with(kA)) {
      const std::string target(t.name.substr(0, t.name.size() - kA.size()));
      pairs[target].a = &t;
    } else if (t.name.ends_with(kB)) {
      const std::string target(t.name.substr(0, t.name.size() - kB.size()));
      pairs[target].b = &t;
    } else {
      AssignError(error_msg,
                  "unexpected tensor in LoRA GGUF: " + std::string(t.name));
      return std::nullopt;
    }
  }
  if (pairs.empty()) {
    AssignError(error_msg, "LoRA GGUF contains no adapter tensors");
    return std::nullopt;
  }

  LoraWeights out;
  out.reader = std::move(reader);
  out.user_scale = parsed->scale;
  out.alpha = alpha;
  out.layers.resize(config.num_layers);

  const auto bind_linear = [&](const std::string& target, const RawPair& raw,
                               std::uint64_t expected_k,
                               std::uint64_t expected_m,
                               std::uint64_t expected_experts,
                               LoraPair* dst) -> bool {
    if (raw.a == nullptr || raw.b == nullptr) {
      AssignError(error_msg, "incomplete LoRA pair for " + target);
      return false;
    }
    if (!SupportedLoraType(raw.a->type) || !SupportedLoraType(raw.b->type)) {
      AssignError(error_msg, "unsupported LoRA tensor format for " + target);
      return false;
    }
    const TensorRef a = MakeRef(*raw.a);
    const TensorRef b = MakeRef(*raw.b);
    const std::uint64_t rank = a.rows;
    if (rank == 0 || rank > 256 || a.cols != expected_k || b.cols != rank ||
        b.rows != expected_m || a.experts != expected_experts ||
        b.experts != expected_experts) {
      AssignError(error_msg, "incompatible LoRA tensor shape for " + target);
      return false;
    }
    dst->a = a;
    dst->b = b;
    dst->rank = static_cast<std::uint32_t>(rank);
    dst->scale = out.user_scale * (out.alpha / static_cast<float>(rank));
    out.max_rank = std::max(out.max_rank, dst->rank);
    return true;
  };

  for (const auto& [target, raw] : pairs) {
    if (target == "token_embd.weight") {
      if (raw.a == nullptr || raw.b == nullptr) {
        AssignError(error_msg, "incomplete LoRA pair for token_embd.weight");
        return std::nullopt;
      }
      if (!SupportedLoraType(raw.a->type) || !SupportedLoraType(raw.b->type)) {
        AssignError(error_msg,
                    "unsupported LoRA tensor format for token_embd.weight");
        return std::nullopt;
      }
      const TensorRef a = MakeRef(*raw.a);
      const TensorRef b = MakeRef(*raw.b);
      const std::uint64_t rank = a.cols;
      if (rank == 0 || rank > 256 || a.rows != config.vocab_size ||
          b.cols != rank || b.rows != config.hidden_size || a.experts != 1 ||
          b.experts != 1) {
        AssignError(error_msg,
                    "incompatible LoRA tensor shape for token_embd.weight");
        return std::nullopt;
      }
      out.token_embd.a = a;
      out.token_embd.b = b;
      out.token_embd.rank = static_cast<std::uint32_t>(rank);
      out.token_embd.scale =
          out.user_scale * (out.alpha / static_cast<float>(rank));
      out.max_rank = std::max(out.max_rank, out.token_embd.rank);
      continue;
    }

    constexpr std::string_view kBlk = "blk.";
    if (!std::string_view(target).starts_with(kBlk)) {
      AssignError(error_msg, "unsupported LoRA target: " + target);
      return std::nullopt;
    }
    const std::string_view rest = std::string_view(target).substr(kBlk.size());
    const std::size_t dot = rest.find('.');
    std::uint32_t il = 0;
    if (dot == std::string_view::npos ||
        !ParseLayerIndex(rest.substr(0, dot), &il) || il >= config.num_layers) {
      AssignError(error_msg, "invalid LoRA layer target: " + target);
      return std::nullopt;
    }
    const std::string_view suffix = rest.substr(dot + 1);
    LayerLora& layer = out.layers[il];
    bool ok = false;
    if (suffix == "attn_output.weight" && !config.IsLinearLayer(il)) {
      ok = bind_linear(target, raw, config.AttentionQDim(), config.hidden_size,
                       1, &layer.attn_output);
    } else if (suffix == "ssm_out.weight" && config.IsLinearLayer(il)) {
      ok = bind_linear(target, raw, config.SsmValueDim(), config.hidden_size, 1,
                       &layer.ssm_out);
    } else if (suffix == "ple_value.weight" && config.IsPleLayer(il)) {
      ok = bind_linear(target, raw, config.PleEmbeddingDim(),
                       config.hidden_size, 1, &layer.ple_value);
    } else if (suffix == "ffn_down_shexp.weight") {
      ok = bind_linear(target, raw, config.shared_expert_ff,
                       config.hidden_size, 1, &layer.shexp_down);
    } else if (suffix == "ffn_down_exps.weight") {
      ok = bind_linear(target, raw, config.expert_ff, config.hidden_size,
                       config.num_experts, &layer.ffn_down_exps);
    } else {
      AssignError(error_msg, "unsupported LoRA target: " + target);
      return std::nullopt;
    }
    if (!ok) {
      return std::nullopt;
    }
  }
  return out;
}

}  // namespace gufo::models::qwen38_flash_next
