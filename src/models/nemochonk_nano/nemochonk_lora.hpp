// NInfer-all OpenUncensored direction adapter loader for NemoChonk Nano
// 95B-A7B.
//
// Format (adapter.type = "ninfer.direction", general.type = "adapter"):
//   blk.<layer>.attn_output.basis     F32 [rank, 3072] (GGUF ne[0]=rank, ne[1]=3072)
//   blk.<layer>.attn_output.strength  F32 [rank]
//   blk.<layer>.ffn_output.basis      F32 [rank, 3072]
//   blk.<layer>.ffn_output.strength   F32 [rank]
//
// For a writer output y [3072], each column b_r contributes a subtraction of
//   (user_scale * strength[r]) * (b_r^T y_orig) * b_r
// using the original y.
#pragma once

#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"

namespace gufo::models::nemochonk {

/// Parsed CLI/option adapter specification: `<path>[:<scale>[:<stream_scale>]]`.
struct LoraSpec {
  std::string path;
  float scale{1.0f};
  float stream_scale{0.0f};
};

/// Parses `<path>[:<scale>]` without splitting Windows drive letters.
[[nodiscard]] std::optional<LoraSpec> ParseLoraSpec(
    std::string_view spec, std::string* error = nullptr);

/// One validated direction-removal site (mixer or FFN output).
struct DirectionSiteData {
  std::uint32_t rank{0};
  /// Column-major basis [rank][Config::kEmbd] in FP32.
  std::vector<float> basis;
  /// Per-direction effective strength [rank] (= user_scale * raw_strength).
  std::vector<float> strength;
  /// Per-direction HC-stream strength [rank] (= stream_scale * raw_strength).
  std::vector<float> stream_strength;

  [[nodiscard]] bool empty() const noexcept { return rank == 0; }
};

struct BlockDirectionData {
  DirectionSiteData attn_output;
  DirectionSiteData ffn_output;
};

/// Validated `ninfer.direction` GGUF adapter bound to a trunk `Config`.
struct DirectionAdapter {
  static constexpr std::uint32_t kMaxRank = 16;

  std::shared_ptr<const core::GgufReader> reader;
  float user_scale{1.0f};
  float stream_scale{0.0f};
  std::uint32_t max_rank{0};
  std::uint32_t site_count{0};
  /// Per trunk block [config.n_layers]. Empty sites when scales are 0.
  std::vector<BlockDirectionData> blocks;
  /// Canonical identity for continuation/prefix caches. Empty when no active
  /// edits apply (both scales == 0).
  std::string cache_identity;

  [[nodiscard]] bool active() const noexcept {
    return site_count > 0 && (user_scale != 0.0f || stream_scale != 0.0f);
  }

  /// Opens and validates `<path>[:<scale>[:<stream_scale>]]` against `config`.
  [[nodiscard]] static std::optional<DirectionAdapter> Load(
      std::string_view spec, const Config& config,
      std::string* error = nullptr);

  /// Validates an already-open GGUF reader at `scale` / `stream_scale`.
  [[nodiscard]] static std::optional<DirectionAdapter> Bind(
      std::shared_ptr<const core::GgufReader> reader, float scale,
      const Config& config, std::string* error = nullptr,
      float stream_scale = 0.0f);
};

}  // namespace gufo::models::nemochonk
