#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/image.hpp"
#include "gufo/ext/text.hpp"
#include "src/models/nemochonk/text/tokenizer.hpp"

namespace gufo::models::nemochonk::vision {

struct PixtralConfig {
  std::uint32_t projection_dim{0};
  std::uint32_t image_longest_edge{1540};
  std::uint32_t patch_size{14};
  std::uint32_t spatial_merge_size{1};
  std::uint32_t n_embd{0};
  std::uint32_t n_ff{0};
  std::uint32_t n_layer{0};
  std::uint32_t n_head{0};
  std::uint32_t head_dim{0};
  float norm_eps{1e-5F};
  float rope_theta{10000.0F};
  std::array<float, 3> image_mean{0.48145467F, 0.45782751F, 0.40821072F};
  std::array<float, 3> image_std{0.26862955F, 0.26130259F, 0.27577710F};
};

struct PixtralGrid {
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint32_t n_patches_x{0};
  std::uint32_t n_patches_y{0};
  std::uint32_t merged_x{0};
  std::uint32_t merged_y{0};
  std::uint32_t vision_tokens{0};

  [[nodiscard]] std::uint32_t num_patches() const noexcept {
    return n_patches_x * n_patches_y;
  }
  bool operator==(const PixtralGrid&) const = default;
};

struct PreparedImage {
  std::size_t offset{0};
  PixtralGrid grid;
  /// Planar CHW floats normalized by image_mean / image_std.
  std::vector<float> pixels_chw;
  std::array<std::uint8_t, 32> prefix_identity{};
};

struct PreparedPrompt {
  std::vector<ext::TextRunnerToken> tokens;
  std::vector<PreparedImage> images;
  std::vector<std::uint8_t> cache_identity;

  [[nodiscard]] std::span<const std::uint8_t> IdentityForPrefix(
      std::size_t prefix_len) const noexcept;
};

[[nodiscard]] bool ParsePixtralConfig(const core::GgufReader& reader,
                                      PixtralConfig* out, std::string* error);

[[nodiscard]] PixtralGrid PlanPixtralGrid(std::uint32_t orig_w,
                                          std::uint32_t orig_h,
                                          const PixtralConfig& cfg,
                                          bool has_img_break = true);

[[nodiscard]] std::vector<float> PreprocessPixtralImage(
    const core::Image& img, const PixtralGrid& grid, const PixtralConfig& cfg);

[[nodiscard]] bool ExpandImagePrompt(const text::Tokenizer& tokenizer,
                                     const PixtralConfig& cfg,
                                     std::string_view encoder_identity,
                                     bool has_img_break,
                                     const ext::ChatRequest& request,
                                     bool decode_pixels, PreparedPrompt* out,
                                     std::string* error);

}  // namespace gufo::models::nemochonk::vision
