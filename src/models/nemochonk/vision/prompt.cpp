#include "src/models/nemochonk/vision/prompt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "gufo/ext/sha256.hpp"
#include "src/models/nemochonk/text/chat_template.hpp"

namespace gufo::models::nemochonk::vision {
namespace {

constexpr std::string_view kPrepVersion = "nemochonk-pixtral-v1";

bool SetErr(std::string* error, std::string msg) {
  if (error != nullptr)
    *error = std::move(msg);
  return false;
}

bool ReadFloat3(const core::GgufReader& reader, std::string_view key,
                std::array<float, 3>* out, std::string* error) {
  const auto* meta = reader.FindMetadata(key);
  if (meta == nullptr) {
    return SetErr(error, std::string(key) + " is missing");
  }
  const auto* arr = std::get_if<std::vector<double>>(&meta->value);
  if (arr == nullptr || arr->size() != 3) {
    return SetErr(error, std::string(key) + " must be a 3-element float array");
  }
  for (std::size_t i = 0; i < 3; ++i) {
    (*out)[i] = static_cast<float>((*arr)[i]);
  }
  return true;
}

void HashU32(crypto::Sha256Hasher& hasher, std::uint32_t value) {
  const std::array<std::uint8_t, 4> bytes{
      static_cast<std::uint8_t>(value),
      static_cast<std::uint8_t>(value >> 8),
      static_cast<std::uint8_t>(value >> 16),
      static_cast<std::uint8_t>(value >> 24),
  };
  hasher.Update(bytes);
}

void HashU64(crypto::Sha256Hasher& hasher, std::uint64_t value) {
  std::array<std::uint8_t, 8> bytes{};
  for (int i = 0; i < 8; ++i) {
    bytes[i] = static_cast<std::uint8_t>(value >> (i * 8));
  }
  hasher.Update(bytes);
}

void HashText(crypto::Sha256Hasher& hasher, std::string_view text) {
  HashU64(hasher, text.size());
  hasher.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

struct BicubicFilter {
  std::uint32_t idx[4]{0, 0, 0, 0};
  float w[4]{0.0F, 0.0F, 0.0F, 0.0F};
};

std::vector<BicubicFilter> BuildOpenCvBicubicFilters(std::uint32_t in_size,
                                                     std::uint32_t out_size) {
  std::vector<BicubicFilter> filters(out_size);
  const double scale = static_cast<double>(in_size) / out_size;
  constexpr float a = -0.75F;
  for (std::uint32_t i = 0; i < out_size; ++i) {
    const float pos =
        static_cast<float>((static_cast<double>(i) + 0.5) * scale - 0.5);
    const int base = static_cast<int>(std::floor(pos));
    const float x = pos - static_cast<float>(base);
    const float y = 1.0F - x;
    auto& f = filters[i];
    for (int j = 0; j < 4; ++j) {
      const int clamped =
          std::max(0, std::min(base + j - 1, static_cast<int>(in_size) - 1));
      f.idx[j] = static_cast<std::uint32_t>(clamped);
    }
    f.w[0] = a * x * y * y;
    f.w[1] = ((a + 2.0F) * x - (a + 3.0F)) * x * x + 1.0F;
    f.w[2] = ((a + 2.0F) * y - (a + 3.0F)) * y * y + 1.0F;
    f.w[3] = 1.0F - f.w[0] - f.w[1] - f.w[2];
  }
  return filters;
}

}  // namespace

std::span<const std::uint8_t> PreparedPrompt::IdentityForPrefix(
    std::size_t prefix_len) const noexcept {
  for (auto it = images.rbegin(); it != images.rend(); ++it) {
    if (it->offset < prefix_len) {
      return it->prefix_identity;
    }
  }
  return {};
}

bool ParsePixtralConfig(const core::GgufReader& reader, PixtralConfig* out,
                        std::string* error) {
  const auto arch = reader.GetMetadataString("general.architecture");
  if (!arch || *arch != "clip") {
    return SetErr(error, "mmproj general.architecture is not 'clip'");
  }
  if (!reader.GetMetadataBool("clip.has_vision_encoder").value_or(false)) {
    return SetErr(error, "mmproj clip.has_vision_encoder is not true");
  }
  const auto proj_type = reader.GetMetadataString("clip.projector_type");
  if (!proj_type || *proj_type != "pixtral") {
    return SetErr(error, "mmproj clip.projector_type is not 'pixtral'");
  }
  if (!reader.GetMetadataBool("clip.use_silu").value_or(true)) {
    return SetErr(error, "mmproj Pixtral requires clip.use_silu");
  }
  const auto resize_algo =
      reader.GetMetadataString("clip.vision.image_resize_algo");
  if (resize_algo && *resize_algo != "bicubic_opencv") {
    return SetErr(error, "unsupported mmproj resize algo: " +
                             std::string(*resize_algo));
  }

  PixtralConfig cfg;
  const auto req_u32 = [&](std::string_view key, std::uint32_t* dst) -> bool {
    const auto v = reader.GetMetadataUint32(key);
    if (!v || *v == 0) {
      return SetErr(error, std::string(key) + " is missing or zero");
    }
    *dst = *v;
    return true;
  };
  if (!req_u32("clip.vision.projection_dim", &cfg.projection_dim) ||
      !req_u32("clip.vision.patch_size", &cfg.patch_size) ||
      !req_u32("clip.vision.embedding_length", &cfg.n_embd) ||
      !req_u32("clip.vision.feed_forward_length", &cfg.n_ff) ||
      !req_u32("clip.vision.block_count", &cfg.n_layer) ||
      !req_u32("clip.vision.attention.head_count", &cfg.n_head)) {
    return false;
  }
  cfg.image_longest_edge =
      reader.GetMetadataUint32("clip.vision.preproc_image_size")
          .value_or(reader.GetMetadataUint32("clip.vision.image_size")
                        .value_or(0));
  if (cfg.image_longest_edge == 0) {
    return SetErr(error, "mmproj clip.vision.image_size is missing or zero");
  }
  cfg.spatial_merge_size =
      reader.GetMetadataUint32("clip.vision.spatial_merge_size").value_or(1);
  if (cfg.spatial_merge_size == 0 || cfg.spatial_merge_size > 2) {
    return SetErr(error, "mmproj spatial_merge_size must be 1 or 2");
  }
  if (cfg.n_embd % cfg.n_head != 0) {
    return SetErr(error, "mmproj embedding_length is not divisible by head_count");
  }
  cfg.head_dim = cfg.n_embd / cfg.n_head;
  if (cfg.head_dim % 4 != 0) {
    return SetErr(error, "mmproj head_dim must be divisible by 4");
  }
  cfg.norm_eps =
      reader.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")
          .value_or(1e-5F);
  cfg.rope_theta =
      reader.GetMetadataFloat32("clip.rope.freq_base").value_or(10000.0F);
  if (cfg.rope_theta <= 0.0F) {
    return SetErr(error, "mmproj clip.rope.freq_base must be positive");
  }
  if (!ReadFloat3(reader, "clip.vision.image_mean", &cfg.image_mean, error) ||
      !ReadFloat3(reader, "clip.vision.image_std", &cfg.image_std, error)) {
    return false;
  }
  for (std::size_t i = 0; i < 3; ++i) {
    if (cfg.image_std[i] <= 0.0F) {
      return SetErr(error, "mmproj image_std must be positive");
    }
  }
  *out = cfg;
  return true;
}

PixtralGrid PlanPixtralGrid(std::uint32_t orig_w, std::uint32_t orig_h,
                            const PixtralConfig& cfg, bool has_img_break) {
  if (orig_w == 0 || orig_h == 0) {
    throw std::invalid_argument("image has zero width or height");
  }
  const std::uint32_t align = cfg.patch_size * cfg.spatial_merge_size;
  const std::uint32_t longest =
      std::min<std::uint32_t>(cfg.image_longest_edge, std::max(orig_w, orig_h));
  const float scale = std::min(static_cast<float>(longest) / orig_w,
                               static_cast<float>(longest) / orig_h);
  const auto ceil_by_factor = [align](float x) -> std::uint32_t {
    const std::uint32_t v =
        static_cast<std::uint32_t>(std::ceil(x / static_cast<float>(align))) *
        align;
    return std::max(align, v);
  };
  const std::uint32_t width = ceil_by_factor(static_cast<float>(orig_w) * scale);
  const std::uint32_t height =
      ceil_by_factor(static_cast<float>(orig_h) * scale);
  const std::uint32_t nx = width / cfg.patch_size;
  const std::uint32_t ny = height / cfg.patch_size;
  const std::uint32_t mx = nx / cfg.spatial_merge_size;
  const std::uint32_t my = ny / cfg.spatial_merge_size;
  const std::uint32_t tokens =
      mx * my + (has_img_break && my > 0 ? (my - 1) : 0);
  return {
      .width = width,
      .height = height,
      .n_patches_x = nx,
      .n_patches_y = ny,
      .merged_x = mx,
      .merged_y = my,
      .vision_tokens = tokens,
  };
}

std::vector<float> PreprocessPixtralImage(const core::Image& img,
                                          const PixtralGrid& grid,
                                          const PixtralConfig& cfg) {
  if (img.width == 0 || img.height == 0 ||
      img.pixels.size() != std::size_t{img.width} * img.height * 3) {
    throw std::invalid_argument("invalid RGB image buffer");
  }
  if (grid.width == 0 || grid.height == 0) {
    throw std::invalid_argument("invalid target Pixtral grid");
  }
  const std::size_t plane = std::size_t{grid.width} * grid.height;
  std::vector<float> chw(plane * 3);
  const std::array<float, 3> inv_std{
      1.0F / cfg.image_std[0],
      1.0F / cfg.image_std[1],
      1.0F / cfg.image_std[2],
  };

  if (img.width == grid.width && img.height == grid.height) {
    constexpr float inv255 = 1.0F / 255.0F;
    for (std::size_t p = 0; p < plane; ++p) {
      const std::uint8_t* src = img.pixels.data() + p * 3;
      chw[p] = (static_cast<float>(src[0]) * inv255 - cfg.image_mean[0]) *
               inv_std[0];
      chw[plane + p] =
          (static_cast<float>(src[1]) * inv255 - cfg.image_mean[1]) *
          inv_std[1];
      chw[2 * plane + p] =
          (static_cast<float>(src[2]) * inv255 - cfg.image_mean[2]) *
          inv_std[2];
    }
    return chw;
  }

  const auto cols = BuildOpenCvBicubicFilters(img.width, grid.width);
  const auto rows = BuildOpenCvBicubicFilters(img.height, grid.height);
  constexpr float inv255 = 1.0F / 255.0F;
  for (std::uint32_t y = 0; y < grid.height; ++y) {
    const auto& rf = rows[y];
    for (std::uint32_t x = 0; x < grid.width; ++x) {
      const auto& cf = cols[x];
      float rgb[3] = {0.0F, 0.0F, 0.0F};
      for (int j = 0; j < 4; ++j) {
        const std::uint8_t* row_ptr =
            img.pixels.data() + std::size_t{rf.idx[j]} * img.width * 3;
        for (int i = 0; i < 4; ++i) {
          const float w = cf.w[i] * rf.w[j];
          const std::uint8_t* px = row_ptr + std::size_t{cf.idx[i]} * 3;
          rgb[0] += static_cast<float>(px[0]) * w;
          rgb[1] += static_cast<float>(px[1]) * w;
          rgb[2] += static_cast<float>(px[2]) * w;
        }
      }
      const std::size_t dst_idx = std::size_t{y} * grid.width + x;
      chw[dst_idx] = (rgb[0] * inv255 - cfg.image_mean[0]) * inv_std[0];
      chw[plane + dst_idx] =
          (rgb[1] * inv255 - cfg.image_mean[1]) * inv_std[1];
      chw[2 * plane + dst_idx] =
          (rgb[2] * inv255 - cfg.image_mean[2]) * inv_std[2];
    }
  }
  return chw;
}

bool ExpandImagePrompt(const text::Tokenizer& tokenizer,
                       const PixtralConfig& cfg,
                       std::string_view encoder_identity, bool has_img_break,
                       const ext::ChatRequest& request, bool decode_pixels,
                       PreparedPrompt* out, std::string* error) {
  out->tokens.clear();
  out->images.clear();
  out->cache_identity.clear();

  const auto img_tok = tokenizer.FindSpecial("[IMG]");
  const auto img_end_tok = tokenizer.FindSpecial("[IMG_END]");
  const auto img_break_tok = tokenizer.FindSpecial("[IMG_BREAK]");
  if (!img_tok || !img_end_tok || (has_img_break && !img_break_tok)) {
    return SetErr(error,
                  "NemoChonk tokenizer lacks required [IMG] control tokens");
  }

  text::Rendered rendered;
  if (!text::RenderChat(request, &rendered, error, /*allow_images=*/true)) {
    return false;
  }

  std::vector<const ext::ChatMessage::ImagePart*> parts;
  for (const auto& msg : request.messages) {
    for (const auto& part : msg.images) {
      parts.push_back(&part);
    }
  }

  crypto::Sha256Hasher identity;
  HashText(identity, kPrepVersion);
  HashText(identity, encoder_identity);

  std::vector<text::TokenId> raw_tokens;
  for (std::size_t i = 0; i < rendered.items.size(); ++i) {
    const auto& item = rendered.items[i];
    if (item.kind != text::Rendered::Kind::kImage) {
      text::TokenizeRenderedItem(tokenizer, item, i == 0, &raw_tokens);
      continue;
    }
    if (item.image_index >= parts.size() || !parts[item.image_index]->bytes) {
      return SetErr(error, "NemoChonk image input has missing byte payload");
    }
    core::Image decoded;
    try {
      decoded = core::DecodeImage(*parts[item.image_index]->bytes);
    } catch (const std::exception& e) {
      return SetErr(error, std::string("NemoChonk image decode failed: ") +
                               e.what());
    }
    const PixtralGrid grid =
        PlanPixtralGrid(decoded.width, decoded.height, cfg, has_img_break);
    const std::size_t offset = raw_tokens.size();
    for (std::uint32_t y = 0; y < grid.merged_y; ++y) {
      raw_tokens.insert(raw_tokens.end(), grid.merged_x, *img_tok);
      if (has_img_break && y + 1 < grid.merged_y) {
        raw_tokens.push_back(*img_break_tok);
      }
    }
    raw_tokens.push_back(*img_end_tok);

    std::vector<float> chw;
    if (decode_pixels) {
      chw = PreprocessPixtralImage(decoded, grid, cfg);
    }

    HashU64(identity, offset);
    HashU32(identity, decoded.width);
    HashU32(identity, decoded.height);
    HashU32(identity, grid.width);
    HashU32(identity, grid.height);
    HashU32(identity, grid.vision_tokens);
    identity.Update(decoded.pixels);
    const auto prefix_digest = identity.Digest();

    out->images.push_back({
        .offset = offset,
        .grid = grid,
        .pixels_chw = std::move(chw),
        .prefix_identity = prefix_digest,
    });
  }

  out->tokens.reserve(raw_tokens.size());
  for (const auto id : raw_tokens) {
    out->tokens.push_back(static_cast<ext::TextRunnerToken>(id));
  }
  if (!out->images.empty()) {
    const auto final_digest = identity.Finish();
    out->cache_identity.assign(final_digest.begin(), final_digest.end());
  }
  return true;
}

}  // namespace gufo::models::nemochonk::vision
