#include "src/models/ltx_25/lora.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace gufo::ltx_25 {
namespace {

constexpr std::string_view kPrefixes[] = {
    "model.diffusion_model.",
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
};

constexpr std::string_view kAttnModules[] = {
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "to_gate_logits",
};

constexpr std::string_view kBlockAttnGroups[] = {
    "attn1",
    "attn2",
    "audio_attn1",
    "audio_attn2",
    "audio_to_video_attn",
    "video_to_audio_attn",
};

constexpr std::string_view kFfnModules[] = {
    "net.0.proj",
    "net.2",
};

constexpr std::string_view kGlobalModules[] = {
    "patchify_proj",
    "proj_out",
    "audio_patchify_proj",
    "audio_proj_out",
    "adaln_single.emb.timestep_embedder.linear_1",
    "adaln_single.emb.timestep_embedder.linear_2",
    "adaln_single.linear",
    "audio_adaln_single.emb.timestep_embedder.linear_1",
    "audio_adaln_single.emb.timestep_embedder.linear_2",
    "audio_adaln_single.linear",
    "prompt_adaln_single.emb.timestep_embedder.linear_1",
    "prompt_adaln_single.emb.timestep_embedder.linear_2",
    "prompt_adaln_single.linear",
    "audio_prompt_adaln_single.emb.timestep_embedder.linear_1",
    "audio_prompt_adaln_single.emb.timestep_embedder.linear_2",
    "audio_prompt_adaln_single.linear",
    "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1",
    "av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2",
    "av_ca_video_scale_shift_adaln_single.linear",
    "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1",
    "av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2",
    "av_ca_audio_scale_shift_adaln_single.linear",
    "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1",
    "av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2",
    "av_ca_a2v_gate_adaln_single.linear",
    "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1",
    "av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2",
    "av_ca_v2a_gate_adaln_single.linear",
};

// Normalize base lookup so callers can pass either unprefixed names or
// "model.diffusion_model." prefixed inventory names.
LoraAdapter::BaseShape WrapBaseShape(const LoraAdapter::BaseShape& base) {
  return [base](std::string_view name) -> std::vector<int> {
    if (auto s = base(name); !s.empty()) {
      return s;
    }
    return base("model.diffusion_model." + std::string(name));
  };
}

std::string ResolveTargetWeight(const LoraAdapter::BaseShape& base,
                                const std::string& module) {
  const std::string unprefixed = module + ".weight";
  if (!base(unprefixed).empty()) {
    return unprefixed;
  }
  const std::string prefixed = "model.diffusion_model." + unprefixed;
  if (!base(prefixed).empty()) {
    return prefixed;
  }
  return unprefixed;
}

lora::Schema Schema(const LoraAdapter::BaseShape& raw_base) {
  const auto base = WrapBaseShape(raw_base);
  lora::Schema schema;
  schema.base = base;
  schema.prefixes.assign(std::begin(kPrefixes), std::end(kPrefixes));

  const auto whole = [&](const std::string& module) {
    return std::vector<lora::Slice>{{ResolveTargetWeight(raw_base, module)}};
  };

  for (int b = 0; !base("transformer_blocks." + std::to_string(b) +
                        ".attn1.to_q.weight")
                       .empty();
       ++b) {
    const std::string block = "transformer_blocks." + std::to_string(b) + ".";
    for (auto group : kBlockAttnGroups) {
      for (auto attn : kAttnModules) {
        const std::string mod =
            block + std::string(group) + "." + std::string(attn);
        if (!base(mod + ".weight").empty()) {
          schema.modules.emplace(mod, whole(mod));
        }
      }
    }
    for (const char* ffn_group : {"ff.", "audio_ff."}) {
      for (auto ffn : kFfnModules) {
        const std::string mod = block + ffn_group + std::string(ffn);
        if (!base(mod + ".weight").empty()) {
          schema.modules.emplace(mod, whole(mod));
        }
      }
    }
  }

  for (const char* conn : {"video_embeddings_connector.transformer_1d_blocks.",
                           "audio_embeddings_connector.transformer_1d_blocks."}) {
    for (int b = 0;
         !base(std::string(conn) + std::to_string(b) + ".attn1.to_q.weight")
              .empty();
         ++b) {
      const std::string block = std::string(conn) + std::to_string(b) + ".";
      for (auto attn : kAttnModules) {
        const std::string mod = block + "attn1." + std::string(attn);
        if (!base(mod + ".weight").empty()) {
          schema.modules.emplace(mod, whole(mod));
        }
      }
      for (auto ffn : kFfnModules) {
        const std::string mod = block + "ff." + std::string(ffn);
        if (!base(mod + ".weight").empty()) {
          schema.modules.emplace(mod, whole(mod));
        }
      }
    }
  }

  for (auto module : kGlobalModules) {
    const std::string mod(module);
    if (!base(mod + ".weight").empty()) {
      schema.modules.emplace(mod, whole(mod));
    }
  }

  schema.unknown = [](std::string_view) -> std::string {
    return "not an LTX-2.5 DiT/Connector module";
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

}  // namespace

LoraAdapter::LoraAdapter(const std::filesystem::path& path,
                         const BaseShape& base)
    : lora::Adapter(path, Schema(base)) {}

LoadedAdapter LoadLtx25Adapter(const std::filesystem::path& path,
                               const LoraAdapter::BaseShape& base) {
  std::string map_err;
  auto mapped = platform::ReadOnlyMappedFile::Open(path, &map_err);
  if (!mapped.valid() || mapped.size() < 8) {
    throw std::runtime_error("cannot open LTX-2.5 adapter " + path.string() +
                             ": " + map_err);
  }
  std::uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, mapped.data(), 8);
  if (hdr_len == 0 || 8 + hdr_len > mapped.size()) {
    throw std::runtime_error("invalid safetensors header in " + path.string());
  }
  std::string hdr_str(reinterpret_cast<const char*>(mapped.data()) + 8, hdr_len);
  const auto hdr = json::parse(hdr_str);
  if (!hdr.is_object()) {
    throw std::runtime_error("invalid safetensors JSON in " + path.string());
  }

  bool has_lokr = false;
  for (const auto& [k, _] : hdr.members()) {
    if (k.ends_with(".lokr_w1") || k.ends_with(".lokr_w2")) {
      has_lokr = true;
      break;
    }
  }

  LoadedAdapter out;
  if (!has_lokr) {
    out.lora = std::make_shared<LoraAdapter>(path, base);
    return out;
  }

  struct RawLokr {
    std::string w1_dtype;
    std::vector<int> w1_shape;
    std::uint64_t w1_off[2]{0, 0};
    std::string w2_dtype;
    std::vector<int> w2_shape;
    std::uint64_t w2_off[2]{0, 0};
    bool has_alpha{false};
    float alpha{0.0F};
  };
  std::map<std::string, RawLokr> raw_lokr;
  const std::byte* data_base =
      reinterpret_cast<const std::byte*>(mapped.data()) + 8 + hdr_len;

  for (const auto& [k, v] : hdr.members()) {
    if (k == "__metadata__" || !v.is_object()) continue;
    const auto* off_val = v.find("data_offsets");
    const auto* shp_val = v.find("shape");
    if (!off_val || !off_val->is_array() || off_val->items().size() != 2 ||
        !shp_val || !shp_val->is_array()) {
      continue;
    }
    const std::uint64_t b = off_val->items()[0].as_size();
    const std::uint64_t e = off_val->items()[1].as_size();
    std::vector<int> shape;
    for (const auto& d : shp_val->items()) {
      shape.push_back(static_cast<int>(d.as_double()));
    }
    const std::string dtype = v.member_str("dtype");
    if (k.ends_with(".lokr_w1")) {
      std::string mod(StripKnownPrefix(
          std::string_view(k).substr(0, k.size() - 8)));
      auto& r = raw_lokr[mod];
      r.w1_dtype = dtype;
      r.w1_shape = std::move(shape);
      r.w1_off[0] = b;
      r.w1_off[1] = e;
    } else if (k.ends_with(".lokr_w2")) {
      std::string mod(StripKnownPrefix(
          std::string_view(k).substr(0, k.size() - 8)));
      auto& r = raw_lokr[mod];
      r.w2_dtype = dtype;
      r.w2_shape = std::move(shape);
      r.w2_off[0] = b;
      r.w2_off[1] = e;
    } else if (k.ends_with(".alpha")) {
      std::string mod(StripKnownPrefix(
          std::string_view(k).substr(0, k.size() - 6)));
      auto& r = raw_lokr[mod];
      auto vals = ReadSafetensorsFloats(data_base + b, dtype, 1);
      if (!vals.empty()) {
        r.has_alpha = true;
        r.alpha = vals[0];
      }
    }
  }

  for (const auto& [mod, r] : raw_lokr) {
    if (r.w1_shape.size() != 2 || r.w2_shape.size() != 2) {
      throw std::runtime_error("unsupported LoKr tensor rank for " + mod);
    }
    const std::string target = ResolveTargetWeight(base, mod);
    LokrPatch patch;
    patch.target = target;
    patch.w1_rows = r.w1_shape[0];
    patch.w1_cols = r.w1_shape[1];
    patch.w2_rows = r.w2_shape[0];
    patch.w2_cols = r.w2_shape[1];
    patch.w1 = ReadSafetensorsFloats(
        data_base + r.w1_off[0], r.w1_dtype,
        static_cast<std::size_t>(patch.w1_rows) * patch.w1_cols);
    patch.w2 = ReadSafetensorsFloats(
        data_base + r.w2_off[0], r.w2_dtype,
        static_cast<std::size_t>(patch.w2_rows) * patch.w2_cols);
    if (r.has_alpha) {
      const int rank = std::min(patch.w1_rows, patch.w1_cols);
      patch.scale = rank > 0 ? r.alpha / static_cast<float>(rank) : 1.0F;
    }
    out.lokr_patches.push_back(std::move(patch));
  }
  return out;
}

}  // namespace gufo::ltx_25
