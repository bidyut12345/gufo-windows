#include "src/models/minimax_h3/prompt_encoder.hpp"

#include <string>

#include "src/families/qwen/control_tokens/control_tokens.hpp"

namespace gufo::minimax_h3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

}  // namespace

bool BuildMultimodalPresentation(const Tokenizer& tokenizer,
                                 std::string_view prompt,
                                 std::span<const MultimodalBlock> blocks,
                                 KeyframePresentation* output,
                                 std::string* error) {
  if (output == nullptr || blocks.empty()) {
    SetError(error,
             "MiniMax H3 multimodal presentation requires vision blocks");
    return false;
  }
  std::uint32_t vision_start = 0;
  std::uint32_t vision_end = 0;
  std::uint32_t image_pad = 0;
  std::uint32_t video_pad = 0;
  if (!tokenizer.AddedTokenId(tokenization::kVisionStart, &vision_start) ||
      !tokenizer.AddedTokenId(tokenization::kVisionEnd, &vision_end) ||
      !tokenizer.AddedTokenId(tokenization::kImagePad, &image_pad) ||
      !tokenizer.AddedTokenId(tokenization::kVideoPad, &video_pad)) {
    SetError(error, "MiniMax H3 tokenizer lacks the Qwen vision markers");
    return false;
  }
  *output = {};
  std::int32_t position = 0;
  const auto push_text = [&](std::string_view text, std::uint8_t tag) -> bool {
    std::vector<std::uint32_t> encoded;
    if (!tokenizer.Encode(text, false, &encoded, error) || encoded.empty()) {
      if (error != nullptr && error->empty()) {
        SetError(error, "MiniMax H3 multimodal presentation text is empty");
      }
      return false;
    }
    for (const std::uint32_t id : encoded) {
      output->ids.push_back(id);
      output->tags.push_back(tag);
      output->rope_positions.push_back(position);
      output->rope_positions.push_back(position);
      output->rope_positions.push_back(position);
      ++position;
    }
    return true;
  };
  const auto push_marker = [&](std::uint32_t id) {
    output->ids.push_back(id);
    output->tags.push_back(0);
    output->rope_positions.push_back(position);
    output->rope_positions.push_back(position);
    output->rope_positions.push_back(position);
    ++position;
  };
  const auto emit_block = [&](std::size_t block_idx,
                              bool inline_mention = false) -> bool {
    const MultimodalBlock& block = blocks[block_idx];
    if (block.is_audio) {
      if (!block.prefix_label.empty() && !push_text(block.prefix_label, 1)) {
        return false;
      }
      return true;
    }
    if (block.grid_h < 2 || block.grid_w < 2 || block.grid_h % 2 != 0 ||
        block.grid_w % 2 != 0) {
      SetError(error, "MiniMax H3 multimodal vision grid must be even");
      return false;
    }
    const auto half_h = static_cast<std::int32_t>(block.grid_h / 2);
    const auto half_w = static_cast<std::int32_t>(block.grid_w / 2);
    std::string label = block.prefix_label;
    if (inline_mention && !label.empty()) {
      while (!label.empty() && (label.back() == ' ' || label.back() == ':')) {
        label.pop_back();
      }
      if (!label.empty()) {
        label.push_back(' ');
      }
    }
    if (!label.empty() && !push_text(label, 1)) {
      return false;
    }
    push_marker(vision_start);
    const std::int32_t block_start = position;
    const std::uint32_t pad_id = block.is_video ? video_pad : image_pad;
    for (std::int32_t y = 0; y < half_h; ++y) {
      for (std::int32_t x = 0; x < half_w; ++x) {
        output->image_rows.push_back(
            static_cast<std::uint32_t>(output->ids.size()));
        output->ids.push_back(pad_id);
        output->tags.push_back(0);
        output->rope_positions.push_back(block_start);
        output->rope_positions.push_back(block_start + y);
        output->rope_positions.push_back(block_start + x);
      }
    }
    position += half_h > half_w ? half_h : half_w;
    push_marker(vision_end);
    output->block_order.push_back(block_idx);
    return true;
  };
  struct InlineRefMatch {
    std::size_t pos{0};
    std::size_t len{0};
    std::size_t block_idx{0};
  };
  std::vector<InlineRefMatch> matches;
  if (!prompt.empty()) {
    std::vector<std::pair<std::string, std::size_t>> patterns;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (blocks[i].is_video || blocks[i].is_audio) {
        continue;
      }
      const std::string num = std::to_string(i + 1);
      patterns.emplace_back("@Image" + num, i);
      patterns.emplace_back("@image" + num, i);
      patterns.emplace_back("<Picture " + num + ">", i);
      patterns.emplace_back("<picture " + num + ">", i);
    }
    std::size_t cursor = 0;
    while (cursor < prompt.size()) {
      std::size_t best_pos = std::string_view::npos;
      std::size_t best_len = 0;
      std::size_t best_idx = 0;
      for (const auto& [pat, idx] : patterns) {
        const std::size_t found = prompt.find(pat, cursor);
        if (found != std::string_view::npos &&
            (found < best_pos ||
             (found == best_pos && pat.size() > best_len))) {
          best_pos = found;
          best_len = pat.size();
          best_idx = idx;
        }
      }
      if (best_pos == std::string_view::npos) {
        break;
      }
      matches.push_back({best_pos, best_len, best_idx});
      cursor = best_pos + best_len;
    }
  }
  if (matches.empty()) {
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      if (!emit_block(i, false)) {
        return false;
      }
    }
    if (!push_text(prompt.empty() ? " " : prompt, 1)) {
      return false;
    }
    return true;
  }
  std::vector<bool> emitted(blocks.size(), false);
  std::vector<bool> referenced(blocks.size(), false);
  for (const InlineRefMatch& m : matches) {
    referenced[m.block_idx] = true;
  }
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    if (!referenced[i]) {
      if (!emit_block(i, false)) {
        return false;
      }
      emitted[i] = true;
    }
  }
  std::size_t text_cursor = 0;
  for (const InlineRefMatch& m : matches) {
    if (m.pos > text_cursor) {
      if (!push_text(prompt.substr(text_cursor, m.pos - text_cursor), 1)) {
        return false;
      }
    }
    if (!emitted[m.block_idx]) {
      if (!emit_block(m.block_idx, true)) {
        return false;
      }
      emitted[m.block_idx] = true;
    } else {
      const std::string label =
          "<Picture " + std::to_string(m.block_idx + 1) + ">";
      if (!push_text(label, 1)) {
        return false;
      }
    }
    text_cursor = m.pos + m.len;
  }
  if (text_cursor < prompt.size()) {
    if (!push_text(prompt.substr(text_cursor), 1)) {
      return false;
    }
  }
  return true;
}

bool BuildKeyframePresentation(const Tokenizer& tokenizer,
                               std::string_view prompt,
                               const std::vector<std::pair<int, int>>& grids,
                               KeyframePresentation* output,
                               std::string* error) {
  if (grids.empty()) {
    SetError(error, "MiniMax H3 keyframe presentation requires keyframes");
    return false;
  }
  std::vector<MultimodalBlock> blocks;
  blocks.reserve(grids.size());
  for (std::size_t index = 0; index < grids.size(); ++index) {
    blocks.push_back(
        {.prefix_label = "<Picture " + std::to_string(index + 1) + ">: ",
         .is_video = false,
         .grid_h = grids[index].first,
         .grid_w = grids[index].second});
  }
  return BuildMultimodalPresentation(tokenizer, prompt, blocks, output, error);
}

#if !defined(ENGINE_ENABLE_HIP)
bool EncodePromptLayer50(const ModelInventory&, std::span<const std::uint32_t>,
                         const PromptEncoderOptions&, const CancellationToken*,
                         PromptEmbedding*, PromptEncoderTelemetry*,
                         std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 prompt encoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool GenerateVlmText(const ModelInventory&, const VlmRequest&,
                     const CancellationToken*, std::string*,
                     std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 VLM generation requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool EncodePromptMultimodal(const ModelInventory&, const Tokenizer&,
                            std::string_view,
                            const std::vector<KeyframeVision>&,
                            const CancellationToken*, PromptEmbedding*,
                            PromptEncoderTelemetry*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 prompt encoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool EncodePromptWithVisions(const ModelInventory&, const Tokenizer&,
                             std::string_view, std::span<const MultimodalBlock>,
                             const std::vector<KeyframeVision>&,
                             const CancellationToken*, PromptEmbedding*,
                             PromptEncoderTelemetry*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 prompt encoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool EncodePromptBatch(const ModelInventory&, const Tokenizer&,
                       std::span<const PromptBatchItem>,
                       const CancellationToken*, std::vector<PromptEmbedding>*,
                       PromptEncoderTelemetry*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 prompt encoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

std::uint64_t PromptEncoderLiveRegisteredHostBytes() noexcept {
  return 0;
}
#endif

}  // namespace gufo::minimax_h3
