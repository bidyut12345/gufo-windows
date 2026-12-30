#include "src/models/minimax_h3/lora.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace gufo::minimax_h3 {
namespace {

constexpr std::string_view kPrefixes[] = {
    "diffusion_model.", "base_model.model.", "transformer."};

constexpr std::string_view kDitBlockModules[] = {
    "attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2",
    "adaln_proj.linear"};

constexpr std::string_view kRefinerModules[] = {
    "attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"};

constexpr std::string_view kGlobalModules[] = {
    "audio_patch_proj", "video_patch_proj", "final_layer.audio_out",
    "final_layer.video_out", "final_layer.adaln_proj.linear"};

bool EqualsAsciiIgnoreCase(std::string_view left, std::string_view right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(left[i])) !=
        std::tolower(static_cast<unsigned char>(right[i]))) {
      return false;
    }
  }
  return true;
}

float ParseMetadataFloat(const std::filesystem::path& path,
                         std::string_view key, const std::string& text) {
  try {
    std::size_t parsed = 0;
    const float value = std::stof(text, &parsed);
    if (parsed != text.size() || !std::isfinite(value)) {
      throw std::invalid_argument("non-finite");
    }
    return value;
  } catch (const std::exception&) {
    throw std::runtime_error(path.string() + ": invalid HyperFlow metadata " +
                             std::string(key) + "='" + text + "'");
  }
}

int ParseMetadataPositiveInt(const std::filesystem::path& path,
                             std::string_view key, const std::string& text) {
  try {
    std::size_t parsed = 0;
    const long long value = std::stoll(text, &parsed);
    if (parsed != text.size() || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("out of range");
    }
    return static_cast<int>(value);
  } catch (const std::exception&) {
    throw std::runtime_error(path.string() + ": invalid HyperFlow metadata " +
                             std::string(key) + "='" + text + "'");
  }
}

std::optional<HyperFlowConfig> ParseHyperFlowMetadata(
    const std::filesystem::path& path, const json::Value& header) {
  const auto* metadata = header.find("__metadata__");
  if (metadata == nullptr || !metadata->is_object()) {
    return std::nullopt;
  }
  const auto* flag = metadata->find("hyperflow");
  if (flag == nullptr || !flag->is_string() ||
      !EqualsAsciiIgnoreCase(flag->str(), "true")) {
    return std::nullopt;
  }
  const auto require_string = [&](std::string_view name) -> std::string {
    const auto* entry = metadata->find(std::string(name));
    if (entry == nullptr || !entry->is_string() || entry->str().empty()) {
      throw std::runtime_error(path.string() +
                               ": missing required HyperFlow metadata '" +
                               std::string(name) + "'");
    }
    return entry->str();
  };

  HyperFlowConfig config;
  config.version = require_string("hyperflow_version");
  (void)require_string("base_model");
  config.gate = ParseMetadataFloat(path, "hyperflow_gate",
                                   require_string("hyperflow_gate"));
  config.lora_alpha =
      ParseMetadataFloat(path, "lora_alpha", require_string("lora_alpha"));
  if (config.lora_alpha <= 0.0F) {
    throw std::runtime_error(path.string() +
                             ": HyperFlow lora_alpha must be positive");
  }
  if (const auto* rank = metadata->find("lora_rank");
      rank != nullptr && rank->is_string() && !rank->str().empty()) {
    config.lora_rank =
        ParseMetadataPositiveInt(path, "lora_rank", rank->str());
  }
  if (const auto* vshift = metadata->find("hyperflow_video_shift");
      vshift != nullptr && vshift->is_string() && !vshift->str().empty()) {
    config.video_shift =
        ParseMetadataFloat(path, "hyperflow_video_shift", vshift->str());
  }
  if (const auto* ashift = metadata->find("hyperflow_audio_shift");
      ashift != nullptr && ashift->is_string() && !ashift->str().empty()) {
    config.audio_shift =
        ParseMetadataFloat(path, "hyperflow_audio_shift", ashift->str());
  }
  if (config.video_shift <= 0.0F || config.audio_shift <= 0.0F) {
    throw std::runtime_error(path.string() +
                             ": HyperFlow shifts must be positive");
  }
  if (const auto* sigmas_val = metadata->find("hyperflow_sigmas");
      sigmas_val != nullptr && sigmas_val->is_string() &&
      !sigmas_val->str().empty()) {
    json::Value parsed;
    try {
      parsed = json::parse(sigmas_val->str());
    } catch (const std::exception&) {
      throw std::runtime_error(path.string() +
                               ": invalid HyperFlow hyperflow_sigmas JSON");
    }
    if (!parsed.is_array() || parsed.items().size() < 2U) {
      throw std::runtime_error(
          path.string() +
          ": HyperFlow hyperflow_sigmas must be a list of at least 2 numbers");
    }
    config.sigmas.reserve(parsed.items().size());
    for (const auto& item : parsed.items()) {
      if (!item.is_number() || !std::isfinite(item.as_double())) {
        throw std::runtime_error(
            path.string() +
            ": HyperFlow hyperflow_sigmas contains a non-finite entry");
      }
      config.sigmas.push_back(static_cast<float>(item.as_double()));
    }
  } else {
    config.sigmas = DefaultHyperFlowSigmas();
  }
  if (config.sigmas.size() < 2U || config.sigmas.front() > 1.0F ||
      config.sigmas.back() != 0.0F) {
    throw std::runtime_error(
        path.string() +
        ": HyperFlow sigma grid must start <= 1.0 and end at 0.0");
  }
  for (std::size_t i = 1; i < config.sigmas.size(); ++i) {
    if (!(config.sigmas[i] < config.sigmas[i - 1U])) {
      throw std::runtime_error(
          path.string() +
          ": HyperFlow sigma grid must be strictly decreasing");
    }
  }
  return config;
}

lora::Schema Schema(const LoraAdapter::BaseShape& base) {
  lora::Schema schema;
  schema.base = base;
  schema.prefixes.assign(std::begin(kPrefixes), std::end(kPrefixes));
  const auto whole = [](const std::string& module) {
    return std::vector<lora::Slice>{{module + ".weight"}};
  };
  const auto register_alias = [&](const std::string& alias,
                                  const std::string& preferred_target) {
    if (!base(preferred_target + ".weight").empty()) {
      schema.modules.emplace(alias, whole(preferred_target));
    } else if (!base(alias + ".weight").empty()) {
      schema.modules.emplace(alias, whole(alias));
    }
  };
  const auto register_diffusers_block = [&](const std::string& diffusers_prefix,
                                            const std::string& native_prefix) {
    const std::string qkv_target = native_prefix + "attn.qkv_proj.weight";
    const auto qkv_shape = base(qkv_target);
    if (qkv_shape.size() == 2U && qkv_shape[0] > 0 && qkv_shape[0] % 3 == 0) {
      const int slice_rows = qkv_shape[0] / 3;
      schema.modules.emplace(
          diffusers_prefix + "attn.to_q",
          std::vector<lora::Slice>{{qkv_target, 0, slice_rows}});
      schema.modules.emplace(
          diffusers_prefix + "attn.to_k",
          std::vector<lora::Slice>{{qkv_target, slice_rows, slice_rows}});
      schema.modules.emplace(
          diffusers_prefix + "attn.to_v",
          std::vector<lora::Slice>{{qkv_target, 2 * slice_rows, slice_rows}});
    }
    register_alias(diffusers_prefix + "attn.to_out.0",
                   native_prefix + "attn.out_proj");
    const std::string fc1_target = native_prefix + "mlp.fc1.weight";
    const auto fc1_shape = base(fc1_target);
    if (fc1_shape.size() == 2U && fc1_shape[0] > 0 && fc1_shape[0] % 2 == 0) {
      // Diffusers MiniMaxH3 FeedForward(activation_fn="swiglu") packs
      // ff.net.0.proj as [value; gate], whereas Gufo's mlp.fc1 uses
      // [gate; value]. Swap the two halves when mapping onto mlp.fc1.weight.
      const int half_rows = fc1_shape[0] / 2;
      schema.modules.emplace(
          diffusers_prefix + "ff.net.0.proj",
          std::vector<lora::Slice>{
              {fc1_target, half_rows, half_rows},
              {fc1_target, 0, half_rows},
          });
    }
    register_alias(diffusers_prefix + "ff.net.2", native_prefix + "mlp.fc2");
  };
  for (int b = 0; !base("blocks." + std::to_string(b) + ".attn.qkv_proj.weight")
                       .empty();
       ++b) {
    const std::string block = "blocks." + std::to_string(b) + ".";
    for (auto module : kDitBlockModules) {
      schema.modules.emplace(block + std::string(module),
                             whole(block + std::string(module)));
    }
    register_alias(block + "adaln_proj", block + "adaln_proj.linear");
    register_diffusers_block(
        "transformer_blocks." + std::to_string(b) + ".", block);
  }
  for (int b = 0; !base("token_refiner.blocks." + std::to_string(b) +
                        ".attn.qkv_proj.weight")
                       .empty();
       ++b) {
    const std::string block = "token_refiner.blocks." + std::to_string(b) + ".";
    for (auto module : kRefinerModules) {
      schema.modules.emplace(block + std::string(module),
                             whole(block + std::string(module)));
    }
    register_diffusers_block(
        "token_refiner.refiner_blocks." + std::to_string(b) + ".", block);
  }
  for (auto module : kGlobalModules) {
    if (!base(std::string(module) + ".weight").empty()) {
      schema.modules.emplace(std::string(module), whole(std::string(module)));
    }
  }
  register_alias("final_layer.adaln_proj", "final_layer.adaln_proj.linear");
  register_alias("time_embedder.proj_in", "time_embedder.proj_in");
  register_alias("time_embedder.linear_1", "time_embedder.proj_in");
  register_alias("time_embedder.proj_out", "time_embedder.proj_out");
  register_alias("time_embedder.linear_2", "time_embedder.proj_out");
  register_alias("endpoint_time_embedder.proj_in",
                 "endpoint_time_embedder.proj_in");
  register_alias("endpoint_time_embedder.linear_1",
                 "endpoint_time_embedder.proj_in");
  register_alias("endpoint_time_embedder.proj_out",
                 "endpoint_time_embedder.proj_out");
  register_alias("endpoint_time_embedder.linear_2",
                 "endpoint_time_embedder.proj_out");
  schema.unknown = [](std::string_view) -> std::string {
    return "not a MiniMax H3 DiT module";
  };
  return schema;
}

std::string_view StripKnownPrefix(std::string_view name) {
  for (std::string_view prefix : kPrefixes) {
    if (name.starts_with(prefix)) {
      name.remove_prefix(prefix.size());
      break;
    }
  }
  return name;
}

std::vector<float> ReadSafetensorsFloats(const std::byte* base_ptr,
                                         std::string_view dtype,
                                         std::size_t count) {
  std::vector<float> out(count);
  if (dtype == "F32") {
    std::memcpy(out.data(), base_ptr, count * sizeof(float));
  } else if (dtype == "F16") {
    const auto* src = reinterpret_cast<const std::uint16_t*>(base_ptr);
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t h = src[i];
      const std::uint32_t sign = (h & 0x8000U) << 16U;
      const std::uint32_t exp = (h >> 10U) & 0x1FU;
      const std::uint32_t mant = h & 0x3FFU;
      std::uint32_t bits = 0;
      if (exp == 0) {
        if (mant != 0) {
          float v = std::ldexp(static_cast<float>(mant), -24);
          if (sign) v = -v;
          out[i] = v;
          continue;
        }
        bits = sign;
      } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13U);
      } else {
        bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
      }
      out[i] = std::bit_cast<float>(bits);
    }
  } else if (dtype == "BF16") {
    const auto* src = reinterpret_cast<const std::uint16_t*>(base_ptr);
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16U;
      out[i] = std::bit_cast<float>(bits);
    }
  } else {
    throw std::runtime_error("unsupported LoKr tensor dtype: " +
                             std::string(dtype));
  }
  return out;
}

struct LokrEntry {
  std::string_view dtype;
  std::vector<int> shape;
  std::size_t begin{0};
  std::size_t end{0};
};

std::vector<LokrPatch> ParseLokrFile(const std::filesystem::path& path,
                                     const LoraAdapter::BaseShape& base,
                                     const std::byte* mapped, std::size_t size,
                                     std::size_t data_offset,
                                     const json::Value& header) {
  struct Group {
    const LokrEntry* w1{nullptr};
    const LokrEntry* w2{nullptr};
    const LokrEntry* alpha{nullptr};
  };
  std::vector<LokrEntry> entries;
  entries.reserve(header.members().size());
  std::map<std::string, Group, std::less<>> groups;

  for (const auto& [key, value] : header.members()) {
    if (key == "__metadata__") continue;
    const auto* dtype = value.find("dtype");
    const auto* shape = value.find("shape");
    const auto* offsets = value.find("data_offsets");
    if (!dtype || !dtype->is_string() || !shape || !shape->is_array() ||
        !offsets || !offsets->is_array() || offsets->items().size() != 2) {
      throw std::runtime_error(path.string() + ": invalid safetensors entry " +
                               key);
    }
    LokrEntry entry;
    entry.dtype = dtype->str();
    for (const auto& dim : shape->items()) {
      entry.shape.push_back(static_cast<int>(dim.as_double()));
    }
    entry.begin = static_cast<std::size_t>(offsets->items()[0].as_double());
    entry.end = static_cast<std::size_t>(offsets->items()[1].as_double());
    if (entry.end < entry.begin || data_offset + entry.end > size) {
      throw std::runtime_error(path.string() + ": truncated tensor " + key);
    }
    entries.push_back(std::move(entry));
    const LokrEntry* ptr = &entries.back();

    std::string_view kview = key;
    if (kview.ends_with(".lokr_w1")) {
      std::string mod(StripKnownPrefix(kview.substr(0, kview.size() - 8)));
      groups[mod].w1 = ptr;
    } else if (kview.ends_with(".lokr_w2")) {
      std::string mod(StripKnownPrefix(kview.substr(0, kview.size() - 8)));
      groups[mod].w2 = ptr;
    } else if (kview.ends_with(".alpha")) {
      std::string mod(StripKnownPrefix(kview.substr(0, kview.size() - 6)));
      groups[mod].alpha = ptr;
    } else {
      throw std::runtime_error(path.string() + ": unsupported LoKr key " + key);
    }
  }

  std::vector<LokrPatch> patches;
  patches.reserve(groups.size());
  for (const auto& [mod, grp] : groups) {
    if (!grp.w1 || !grp.w2 || grp.w1->shape.size() != 2 ||
        grp.w2->shape.size() != 2) {
      throw std::runtime_error(path.string() + ": incomplete LoKr module " +
                               mod);
    }
    std::string target = mod + ".weight";
    auto target_shape = base(target);
    if (target_shape.empty() && mod.ends_with(".adaln_proj")) {
      const std::string linear_target = mod + ".linear.weight";
      auto linear_shape = base(linear_target);
      if (!linear_shape.empty()) {
        target = linear_target;
        target_shape = std::move(linear_shape);
      }
    }
    if (target_shape.size() != 2) {
      throw std::runtime_error(path.string() + ": unknown MiniMax H3 target " +
                               target);
    }
    LokrPatch patch;
    patch.target = target;
    patch.w1_rows = grp.w1->shape[0];
    patch.w1_cols = grp.w1->shape[1];
    patch.w2_rows = grp.w2->shape[0];
    patch.w2_cols = grp.w2->shape[1];
    if (patch.w1_rows * patch.w2_rows != target_shape[0] ||
        patch.w1_cols * patch.w2_cols != target_shape[1]) {
      throw std::runtime_error(path.string() + ": LoKr shape mismatch for " +
                               target);
    }
    const std::size_t w1_count =
        static_cast<std::size_t>(patch.w1_rows) * patch.w1_cols;
    const std::size_t w2_count =
        static_cast<std::size_t>(patch.w2_rows) * patch.w2_cols;
    patch.w1 = ReadSafetensorsFloats(mapped + data_offset + grp.w1->begin,
                                     grp.w1->dtype, w1_count);
    patch.w2 = ReadSafetensorsFloats(mapped + data_offset + grp.w2->begin,
                                     grp.w2->dtype, w2_count);
    const int rank = std::min(patch.w1_rows, patch.w1_cols);
    float alpha = static_cast<float>(rank);
    if (grp.alpha != nullptr && grp.alpha->end > grp.alpha->begin) {
      alpha = ReadSafetensorsFloats(mapped + data_offset + grp.alpha->begin,
                                    grp.alpha->dtype, 1)[0];
    }
    patch.scale = rank > 0 ? alpha / static_cast<float>(rank) : 1.0F;
    patches.push_back(std::move(patch));
  }
  return patches;
}

}  // namespace

std::vector<float> DefaultHyperFlowSigmas() {
  return {1.0F, 0.931506F, 0.839236F, 0.703462F, 0.5F,
          0.296538F, 0.160764F, 0.068494F, 0.0F};
}

LoraAdapter::LoraAdapter(const std::filesystem::path& path,
                         const BaseShape& base)
    : lora::Adapter(path, Schema(base)) {}

LoadedAdapter LoadMinimaxAdapter(const std::filesystem::path& path,
                                 const LoraAdapter::BaseShape& base) {
  platform::RawMappedFile mapped;
  std::string open_error;
  if (!mapped.Open(path, platform::MapHint::kNone, &open_error)) {
    throw std::runtime_error(path.string() + ": " +
                             (open_error.empty() ? "cannot open adapter"
                                                 : open_error));
  }
  const auto* bytes = static_cast<const std::byte*>(mapped.data);
  const std::size_t file_size = mapped.size;
  if (file_size < 8) {
    throw std::runtime_error(path.string() + ": invalid safetensors file");
  }
  std::uint64_t header_len = 0;
  std::memcpy(&header_len, bytes, 8);
  if (header_len == 0 || 8 + header_len > file_size) {
    throw std::runtime_error(path.string() + ": invalid safetensors header");
  }
  const json::Value header = json::parse(std::string_view(
      reinterpret_cast<const char*>(bytes + 8), header_len));
  std::optional<HyperFlowConfig> hyperflow =
      ParseHyperFlowMetadata(path, header);
  bool is_lokr = false;
  for (const auto& [key, val] : header.members()) {
    (void)val;
    if (key.find(".lokr_") != std::string::npos) {
      is_lokr = true;
      break;
    }
  }
  if (is_lokr) {
    LoadedAdapter out;
    out.lokr_patches =
        ParseLokrFile(path, base, bytes, file_size, 8 + header_len, header);
    mapped.Close();
    return out;
  }
  mapped.Close();
  const auto effective_base = [&](std::string_view name) -> std::vector<int> {
    if (auto shape = base(name); !shape.empty()) {
      return shape;
    }
    if (name == "time_embedder.proj_in.weight") {
      return {5376, 256};
    }
    if (name == "time_embedder.proj_out.weight") {
      return {2688, 5376};
    }
    if (hyperflow.has_value()) {
      if (name == "endpoint_time_embedder.proj_in.weight") {
        auto s = base("time_embedder.proj_in.weight");
        return s.empty() ? std::vector<int>{5376, 256} : s;
      }
      if (name == "endpoint_time_embedder.proj_out.weight") {
        auto s = base("time_embedder.proj_out.weight");
        return s.empty() ? std::vector<int>{2688, 5376} : s;
      }
    }
    return {};
  };
  LoadedAdapter out;
  out.lora = std::make_shared<LoraAdapter>(path, effective_base);
  if (hyperflow.has_value()) {
    const int min_r = out.lora->min_rank();
    const int max_r = out.lora->max_rank();
    if (min_r <= 0 || min_r != max_r) {
      throw std::runtime_error(
          path.string() +
          ": HyperFlow LoRA targets must all share one positive rank");
    }
    if (hyperflow->lora_rank > 0 && hyperflow->lora_rank != min_r) {
      throw std::runtime_error(path.string() + ": HyperFlow metadata lora_rank=" +
                               std::to_string(hyperflow->lora_rank) +
                               " disagrees with tensor rank " +
                               std::to_string(min_r));
    }
    hyperflow->lora_rank = min_r;
    out.hyperflow = std::move(hyperflow);
  }
  return out;
}

}  // namespace gufo::minimax_h3
