#include "src/models/nemochonk_nano/nemochonk_lora.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/sha256.hpp>
#include <map>
#include <utility>

namespace gufo::models::nemochonk {
namespace {

void SetError(std::string* error, const std::string& message) {
  if (error != nullptr)
    *error = message;
}

bool ParseLayerIndex(std::string_view s, std::uint32_t* out) {
  if (s.empty() || (s.size() > 1 && s[0] == '0'))
    return false;
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), *out);
  return ec == std::errc{} && end == s.data() + s.size();
}

std::string HexU32(std::uint32_t v) {
  char buf[9];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return buf;
}

}  // namespace

std::optional<LoraSpec> ParseLoraSpec(std::string_view spec,
                                      std::string* error) {
  if (spec.empty()) {
    SetError(error, "LoRA path must not be empty");
    return std::nullopt;
  }
  const auto parse_scale = [&](std::string_view sv, float* out) -> bool {
    if (sv.empty())
      return false;
    const std::string str(sv);
    char* end = nullptr;
    const float v = std::strtof(str.c_str(), &end);
    if (end == str.c_str() || *end != '\0' || !std::isfinite(v) ||
        std::abs(v) > 10.0f)
      return false;
    *out = v;
    return true;
  };
  const std::size_t last_slash = spec.find_last_of("/\\");
  const std::size_t min_colon =
      last_slash == std::string_view::npos ? 2 : last_slash + 1;
  // Find trailing :scale or :scale:stream_scale after the last path separator
  // (never splitting a Windows drive letter like `C:\...`).
  const std::size_t c1 = spec.rfind(':');
  if (c1 == std::string_view::npos || c1 < min_colon)
    return LoraSpec{.path = std::string(spec), .scale = 1.0f, .stream_scale = 0.0f};
  // Check if there is a second colon after min_colon (`path:scale:stream_scale`).
  const std::size_t c0 = c1 > min_colon ? spec.rfind(':', c1 - 1)
                                        : std::string_view::npos;
  if (c0 != std::string_view::npos && c0 >= min_colon) {
    const std::string_view path_sv = spec.substr(0, c0);
    const std::string_view s1_sv = spec.substr(c0 + 1, c1 - c0 - 1);
    const std::string_view s2_sv = spec.substr(c1 + 1);
    float s1 = 1.0f;
    float s2 = 0.0f;
    if (path_sv.empty() || !parse_scale(s1_sv, &s1) || !parse_scale(s2_sv, &s2)) {
      SetError(error,
               "LoRA scale must be finite and at most 10 in magnitude");
      return std::nullopt;
    }
    return LoraSpec{.path = std::string(path_sv), .scale = s1, .stream_scale = s2};
  }
  const std::string_view path_sv = spec.substr(0, c1);
  const std::string_view s1_sv = spec.substr(c1 + 1);
  if (path_sv.empty() || s1_sv.empty()) {
    SetError(error, "invalid LoRA specification: " + std::string(spec));
    return std::nullopt;
  }
  float s1 = 1.0f;
  if (!parse_scale(s1_sv, &s1)) {
    SetError(error, "LoRA scale must be finite and at most 10 in magnitude");
    return std::nullopt;
  }
  return LoraSpec{.path = std::string(path_sv), .scale = s1, .stream_scale = 0.0f};
}

std::optional<DirectionAdapter> DirectionAdapter::Load(std::string_view spec,
                                                       const Config& config,
                                                       std::string* error) {
  auto parsed = ParseLoraSpec(spec, error);
  if (!parsed)
    return std::nullopt;
  std::string open_err;
  auto owned = core::GgufReader::OpenFile(parsed->path, &open_err);
  if (!owned) {
    SetError(error, "cannot open LoRA adapter '" + parsed->path +
                        "': " + open_err);
    return std::nullopt;
  }
  return Bind(std::shared_ptr<const core::GgufReader>(std::move(owned)),
              parsed->scale, config, error, parsed->stream_scale);
}

std::optional<DirectionAdapter> DirectionAdapter::Bind(
    std::shared_ptr<const core::GgufReader> reader, float scale,
    const Config& config, std::string* error, float stream_scale) {
  if (!reader) {
    SetError(error, "null LoRA GGUF reader");
    return std::nullopt;
  }
  if (!std::isfinite(scale) || std::abs(scale) > 10.0f ||
      !std::isfinite(stream_scale) || std::abs(stream_scale) > 10.0f) {
    SetError(error, "LoRA scale must be finite and at most 10 in magnitude");
    return std::nullopt;
  }
  const auto arch = reader->GetMetadataString("general.architecture");
  if (!arch || (*arch != "nemochonk_nano" && *arch != "nemochonk")) {
    SetError(error,
             "LoRA adapter architecture must be nemochonk_nano (got '" +
                 std::string(arch.value_or("")) + "')");
    return std::nullopt;
  }
  if (reader->GetMetadataString("general.type") != "adapter") {
    SetError(error, "GGUF file is not an adapter (general.type != adapter)");
    return std::nullopt;
  }
  const auto adapter_type = reader->GetMetadataString("adapter.type");
  if (!adapter_type || *adapter_type != "ninfer.direction") {
    SetError(error,
             "unsupported NemoChonk adapter.type '" +
                 std::string(adapter_type.value_or("")) +
                 "' (expected ninfer.direction)");
    return std::nullopt;
  }

  struct RawSite {
    std::uint32_t layer{0};
    bool is_ffn{false};
    const core::GgufTensorInfo* basis{nullptr};
    const core::GgufTensorInfo* strength{nullptr};
  };
  // Ordered by (layer, is_ffn) for deterministic hashing.
  std::map<std::pair<std::uint32_t, bool>, RawSite> sites;

  for (const auto& t : reader->GetTensors()) {
    constexpr std::string_view kBlk = "blk.";
    if (!t.name.starts_with(kBlk)) {
      SetError(error, "unexpected tensor in direction adapter: " +
                          std::string(t.name));
      return std::nullopt;
    }
    const std::string_view rest = t.name.substr(kBlk.size());
    const std::size_t dot1 = rest.find('.');
    std::uint32_t il = 0;
    if (dot1 == std::string_view::npos ||
        !ParseLayerIndex(rest.substr(0, dot1), &il) ||
        il >= config.n_layers) {
      SetError(error,
               "invalid block index in direction adapter tensor: " +
                   std::string(t.name));
      return std::nullopt;
    }
    const std::string_view tail = rest.substr(dot1 + 1);
    const std::size_t dot2 = tail.find('.');
    if (dot2 == std::string_view::npos) {
      SetError(error, "unexpected tensor in direction adapter: " +
                          std::string(t.name));
      return std::nullopt;
    }
    const std::string_view role = tail.substr(0, dot2);
    const std::string_view field = tail.substr(dot2 + 1);
    bool is_ffn = false;
    if (role == "attn_output") {
      is_ffn = false;
    } else if (role == "ffn_output") {
      is_ffn = true;
      if (config.blocks[il].ffn == Ffn::kNone) {
        SetError(error, "direction adapter targets ffn_output on mixer-only "
                        "block " +
                            std::to_string(il));
        return std::nullopt;
      }
    } else {
      SetError(error, "unsupported direction adapter site '" +
                          std::string(role) + "' in " + std::string(t.name));
      return std::nullopt;
    }

    auto& site = sites[{il, is_ffn}];
    site.layer = il;
    site.is_ffn = is_ffn;
    if (field == "basis") {
      if (site.basis != nullptr) {
        SetError(error, "duplicate basis tensor: " + std::string(t.name));
        return std::nullopt;
      }
      site.basis = &t;
    } else if (field == "strength") {
      if (site.strength != nullptr) {
        SetError(error, "duplicate strength tensor: " + std::string(t.name));
        return std::nullopt;
      }
      site.strength = &t;
    } else {
      SetError(error, "unexpected direction adapter tensor: " +
                          std::string(t.name));
      return std::nullopt;
    }
  }

  if (sites.empty()) {
    SetError(error, "direction adapter GGUF contains no site tensors");
    return std::nullopt;
  }

  DirectionAdapter out;
  out.reader = std::move(reader);
  out.user_scale = scale;
  out.stream_scale = stream_scale;
  out.blocks.resize(config.n_layers);

  crypto::Sha256Hasher hasher;
  const auto hash_bytes = [&](const void* p, std::size_t n) {
    hasher.Update({static_cast<const std::uint8_t*>(p), n});
  };
  constexpr std::string_view kHashPrefix = "nemochonk-ninfer-direction-v1";
  hash_bytes(kHashPrefix.data(), kHashPrefix.size());

  for (const auto& [key, raw] : sites) {
    const std::string site_name =
        "blk." + std::to_string(raw.layer) + "." +
        (raw.is_ffn ? "ffn_output" : "attn_output");
    if (raw.basis == nullptr || raw.strength == nullptr) {
      SetError(error, "incomplete direction site " + site_name +
                          " (requires both .basis and .strength)");
      return std::nullopt;
    }
    if (raw.basis->type != core::GgmlType::kF32 ||
        raw.strength->type != core::GgmlType::kF32) {
      SetError(error, "direction site " + site_name +
                          " must use F32 tensors");
      return std::nullopt;
    }
    if (raw.basis->dimensions.size() != 2 ||
        raw.basis->dimensions[1] != Config::kEmbd) {
      SetError(error, "incompatible basis shape for " + site_name +
                          " (expected [rank, 3072])");
      return std::nullopt;
    }
    const std::uint64_t rank = raw.basis->dimensions[0];
    if (rank == 0 || rank > kMaxRank) {
      SetError(error, "direction rank out of range (1.." +
                          std::to_string(kMaxRank) + ") for " + site_name);
      return std::nullopt;
    }
    if (raw.strength->dimensions.size() != 1 ||
        raw.strength->dimensions[0] != rank) {
      SetError(error, "incompatible strength shape for " + site_name +
                          " (expected [rank])");
      return std::nullopt;
    }
    const std::size_t basis_elems =
        static_cast<std::size_t>(rank) * Config::kEmbd;
    const std::size_t strength_elems = static_cast<std::size_t>(rank);
    if (raw.basis->data == nullptr || raw.strength->data == nullptr ||
        raw.basis->size_bytes < basis_elems * sizeof(float) ||
        raw.strength->size_bytes < strength_elems * sizeof(float)) {
      SetError(error, "truncated tensor payload for " + site_name);
      return std::nullopt;
    }

    // Read raw F32 values (GGUF stores basis as [width][rank] row-major, i.e.
    // ne[0] = rank, ne[1] = width) and transpose into [rank][width] for
    // coalesced vector loads along width = 3072 on the GPU.
    std::vector<float> raw_basis(basis_elems);
    std::vector<float> raw_strength(strength_elems);
    std::memcpy(raw_basis.data(), raw.basis->data,
                basis_elems * sizeof(float));
    std::memcpy(raw_strength.data(), raw.strength->data,
                strength_elems * sizeof(float));

    for (float v : raw_basis) {
      if (!std::isfinite(v)) {
        SetError(error, "non-finite value in " + site_name + ".basis");
        return std::nullopt;
      }
    }
    for (float v : raw_strength) {
      if (!std::isfinite(v)) {
        SetError(error, "non-finite value in " + site_name + ".strength");
        return std::nullopt;
      }
    }

    const std::uint32_t tag[3] = {raw.layer, raw.is_ffn ? 1u : 0u,
                                  static_cast<std::uint32_t>(rank)};
    hash_bytes(tag, sizeof(tag));
    hash_bytes(raw_basis.data(), basis_elems * sizeof(float));
    hash_bytes(raw_strength.data(), strength_elems * sizeof(float));

    DirectionSiteData dst;
    dst.rank = static_cast<std::uint32_t>(rank);
    dst.basis.resize(basis_elems);
    for (std::size_t d = 0; d < Config::kEmbd; ++d) {
      for (std::size_t r = 0; r < rank; ++r) {
        dst.basis[r * Config::kEmbd + d] = raw_basis[d * rank + r];
      }
    }
    dst.strength.resize(strength_elems);
    dst.stream_strength.resize(strength_elems);
    for (std::size_t r = 0; r < rank; ++r) {
      const float eff = scale * raw_strength[r];
      const float seff = stream_scale * raw_strength[r];
      if (!std::isfinite(eff) || !std::isfinite(seff)) {
        SetError(error, "non-finite scaled strength for " + site_name);
        return std::nullopt;
      }
      dst.strength[r] = eff;
      dst.stream_strength[r] = seff;
    }

    BlockDirectionData& blk = out.blocks[raw.layer];
    if (raw.is_ffn)
      blk.ffn_output = std::move(dst);
    else
      blk.attn_output = std::move(dst);

    out.max_rank = std::max(out.max_rank, static_cast<std::uint32_t>(rank));
    ++out.site_count;
  }

  if (scale != 0.0f || stream_scale != 0.0f) {
    const float norm_scale = scale == 0.0f ? 0.0f : scale;
    const float norm_stream = stream_scale == 0.0f ? 0.0f : stream_scale;
    const std::uint32_t scale_bits = std::bit_cast<std::uint32_t>(norm_scale);
    out.cache_identity = "ninfer.direction:sha256:" + hasher.FinishHex() +
                         ":scale=" + HexU32(scale_bits);
    if (norm_stream != 0.0f) {
      const std::uint32_t stream_bits =
          std::bit_cast<std::uint32_t>(norm_stream);
      out.cache_identity += ":stream=" + HexU32(stream_bits);
    }
  }
  return out;
}

}  // namespace gufo::models::nemochonk
