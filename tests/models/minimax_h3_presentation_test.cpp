// FL2VA keyframe presentation invariants (issue #177). Structural checks on
// BuildKeyframePresentation: ordering, modality tags, image_pad expansion,
// and the interleaved-mRoPE cursor advance. The tokenizer file comes from
// the external checkpoint; the test skips with 77 when it is absent.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"

namespace {

namespace h3 = gufo::minimax_h3;

int failures = 0;

void Check(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL presentation: " << message << '\n';
    ++failures;
  }
}

constexpr std::uint32_t kVisionStart = 151652U;
constexpr std::uint32_t kVisionEnd = 151653U;
constexpr std::uint32_t kImagePad = 151655U;

void TestPresentation(const h3::Tokenizer& tokenizer) {
  const std::vector<std::pair<int, int>> grids{{32, 32}, {32, 32}};
  h3::KeyframePresentation presentation;
  std::string error;
  Check(h3::BuildKeyframePresentation(tokenizer, "a red fox", grids,
                                      &presentation, &error),
        "builder succeeds for two 512-canvas keyframes");
  if (failures != 0) {
    return;
  }
  Check(presentation.ids.size() == presentation.tags.size() &&
            presentation.rope_positions.size() == presentation.ids.size() * 3U,
        "tags and rope positions align with rows");
  // Vision rows: 2 markers + (grid_h/2 * grid_w/2) = 256 pads per keyframe.
  const std::size_t pads_per_block = 16U * 16U;
  std::size_t pads = 0;
  std::size_t starts = 0;
  std::size_t ends = 0;
  for (std::size_t row = 0; row < presentation.ids.size(); ++row) {
    if (presentation.ids[row] == kImagePad) {
      ++pads;
      Check(presentation.tags[row] == 0, "image_pad rows are video-tagged");
    } else if (presentation.ids[row] == kVisionStart) {
      ++starts;
      Check(presentation.tags[row] == 0, "vision_start is video-tagged");
    } else if (presentation.ids[row] == kVisionEnd) {
      ++ends;
      Check(presentation.tags[row] == 0, "vision_end is video-tagged");
    }
  }
  Check(starts == 2 && ends == 2 && pads == 2 * pads_per_block,
        "two blocks with 256 pads each");
  Check(presentation.image_rows.size() == pads,
        "one embedding slot per image_pad row");
  for (std::size_t index = 0; index < presentation.image_rows.size(); ++index) {
    Check(presentation.ids[presentation.image_rows[index]] == kImagePad,
          "image row indexes point at pads");
  }
  // Cursor semantics inside each block: constant t, (y, x) ramp over the
  // 16x16 merged grid, and a >= max(h, w) = 16 advance before the next block.
  const auto rope = [&](std::size_t row, int axis) {
    return presentation
        .rope_positions[row * 3U + static_cast<std::size_t>(axis)];
  };
  const std::size_t first_block = presentation.image_rows.front();
  Check(rope(first_block, 1) == rope(first_block, 2),
        "block origin has h == w");
  Check(rope(first_block + 1U, 2) == rope(first_block, 2) + 1 &&
            rope(first_block + 1U, 1) == rope(first_block, 1),
        "x advances before y inside the row");
  Check(rope(first_block + 16U, 1) == rope(first_block, 1) + 1,
        "y advances per merged row");
  for (std::size_t row = first_block; row < first_block + pads_per_block;
       ++row) {
    Check(rope(row, 0) == rope(first_block, 0),
          "temporal axis is constant across the block");
  }
  // Text rows keep t == h == w.
  for (std::size_t row = 0; row < presentation.ids.size(); ++row) {
    const bool vision_row = presentation.tags[row] == 0;
    if (!vision_row) {
      Check(rope(row, 0) == rope(row, 1) && rope(row, 1) == rope(row, 2),
            "text rows use equal axes");
    }
  }
  const std::size_t second_block = presentation.image_rows[pads_per_block];
  // Block 2 starts after the 16-row cursor advance, the closing marker, the
  // second label, and the opening marker: at least 17 rows later.
  Check(rope(second_block, 0) - rope(first_block, 0) >= 17,
        "second block temporal cursor advanced");

  // Single-keyframe path and odd grids.
  h3::KeyframePresentation single;
  Check(h3::BuildKeyframePresentation(tokenizer, "one", {{16, 18}}, &single,
                                      &error),
        "single keyframe accepted");
  Check(single.image_rows.size() == 8U * 9U, "grid 16x18 -> 72 pads");
  std::string rejection;
  Check(!h3::BuildKeyframePresentation(tokenizer, "x", {{15, 16}}, &single,
                                       &rejection),
        "odd grid rejected");
  Check(!h3::BuildKeyframePresentation(tokenizer, "x", {}, &single, &rejection),
        "empty keyframe list rejected");
}

void TestMultimodalInlineSplicing(const h3::Tokenizer& tokenizer) {
  const std::vector<h3::MultimodalBlock> blocks{
      {.prefix_label = "<Picture 1>: ",
       .is_video = false,
       .grid_h = 32,
       .grid_w = 32},
      {.prefix_label = "<Picture 2>: ",
       .is_video = false,
       .grid_h = 48,
       .grid_w = 32},
  };
  h3::KeyframePresentation inline_pres;
  std::string error;
  Check(h3::BuildMultimodalPresentation(
            tokenizer, "@Image1 looking at @Image2 across the room", blocks,
            &inline_pres, &error),
        "inline @ImageN splicing succeeds");
  if (failures != 0) {
    return;
  }
  const std::size_t expected_pads = 16U * 16U + 24U * 16U;
  Check(inline_pres.image_rows.size() == expected_pads,
        "inline presentation preserves total vision pad rows");
  std::vector<std::size_t> start_indices;
  for (std::size_t row = 0; row < inline_pres.ids.size(); ++row) {
    if (inline_pres.ids[row] == kVisionStart) {
      start_indices.push_back(row);
    }
  }
  Check(start_indices.size() == 2U, "two vision blocks spliced inline");
  if (start_indices.size() == 2U) {
    // Expect text tokens ("looking at ") between the first vision block's end
    // and the second vision block's prefix/start.
    const std::size_t first_block_end_approx =
        start_indices[0] + 1U + 256U + 1U;
    Check(start_indices[1] > first_block_end_approx + 1U,
          "second vision block appears after intervening text tokens");
  }
  h3::KeyframePresentation prefix_pres;
  Check(h3::BuildMultimodalPresentation(tokenizer,
                                        "two people standing in a room", blocks,
                                        &prefix_pres, &error),
        "fallback prefix multimodal presentation succeeds");
  Check(prefix_pres.image_rows.size() == expected_pads,
        "fallback prefix preserves all vision pad rows");

  // 3-reference mixed inline/unreferenced order (blocks with distinct sizes).
  const std::vector<h3::MultimodalBlock> three_blocks{
      {.prefix_label = "<Picture 1>: ",
       .is_video = false,
       .grid_h = 32,
       .grid_w = 32},
      {.prefix_label = "<Picture 2>: ",
       .is_video = false,
       .grid_h = 32,
       .grid_w = 48},
      {.prefix_label = "<Picture 3>: ",
       .is_video = false,
       .grid_h = 48,
       .grid_w = 64},
  };
  const std::size_t expected_three_pads =
      16U * 16U + 16U * 24U + 24U * 32U;

  h3::KeyframePresentation unref_scene_pres;
  Check(h3::BuildMultimodalPresentation(
            tokenizer, "@Image1 looking at @Image2 in a park", three_blocks,
            &unref_scene_pres, &error),
        "3-block presentation with unreferenced 3rd image succeeds");
  Check(unref_scene_pres.image_rows.size() == expected_three_pads,
        "3-block presentation preserves all vision pad rows");
  Check(unref_scene_pres.block_order == std::vector<std::size_t>({2U, 0U, 1U}),
        "3-block presentation records unreferenced-first block_order");
  if (unref_scene_pres.block_order.size() == 3U &&
      unref_scene_pres.image_rows.size() == expected_three_pads) {
    // First emitted block is block 2 (48x64 -> 24x32 merged grid = 768 rows):
    // verify its 2nd merged row starts at offset 32 (width 32).
    const auto r_row0 = unref_scene_pres.image_rows[0U];
    const auto r_row1 = unref_scene_pres.image_rows[32U];
    Check(unref_scene_pres.rope_positions[r_row1 * 3U + 1U] ==
                  unref_scene_pres.rope_positions[r_row0 * 3U + 1U] + 1 &&
              unref_scene_pres.rope_positions[r_row1 * 3U + 2U] ==
                  unref_scene_pres.rope_positions[r_row0 * 3U + 2U],
          "first emitted block uses block 2 (width 32) mRoPE coordinates");
  }

  h3::KeyframePresentation reversed_pres;
  Check(h3::BuildMultimodalPresentation(
            tokenizer, "In <Picture 3>, <Picture 1> talks calmly",
            three_blocks, &reversed_pres, &error),
        "3-block presentation with reversed mentions succeeds");
  Check(reversed_pres.image_rows.size() == expected_three_pads,
        "reversed mention presentation preserves all vision pad rows");
  Check(reversed_pres.block_order == std::vector<std::size_t>({1U, 2U, 0U}),
        "reversed mention presentation records exact block_order");

  h3::KeyframePresentation plain_three_pres;
  Check(h3::BuildMultimodalPresentation(
            tokenizer, "two characters standing in a forest", three_blocks,
            &plain_three_pres, &error),
        "3-block presentation without tags succeeds");
  Check(plain_three_pres.block_order == std::vector<std::size_t>({0U, 1U, 2U}),
        "3-block presentation without tags preserves input block_order");

  // Mixed image + audio blocks: audio emits text-only prefix (tag 1) with no
  // vision rows and does not perturb block_order for the vision tower.
  const std::vector<h3::MultimodalBlock> image_and_audio{
      {.prefix_label = "<Picture 1>: ",
       .is_video = false,
       .is_audio = false,
       .grid_h = 32,
       .grid_w = 32},
      {.prefix_label = "<Audio 1>: ", .is_video = false, .is_audio = true},
  };
  h3::KeyframePresentation mixed_pres;
  Check(h3::BuildMultimodalPresentation(
            tokenizer, "a person speaks with <Audio 1> voice", image_and_audio,
            &mixed_pres, &error),
        "mixed image + audio presentation succeeds");
  Check(mixed_pres.image_rows.size() == 16U * 16U,
        "audio block contributes zero vision pad rows");
  Check(mixed_pres.block_order == std::vector<std::size_t>({0U}),
        "audio block does not add an entry to vision block_order");
  std::vector<std::uint32_t> audio_label_ids;
  Check(tokenizer.Encode("<Audio 1>: ", false, &audio_label_ids, &error) &&
            !audio_label_ids.empty(),
        "audio label tokenizes cleanly");
  bool found_audio_label = false;
  for (std::size_t i = 0;
       i + audio_label_ids.size() <= mixed_pres.ids.size(); ++i) {
    bool match = true;
    for (std::size_t j = 0; j < audio_label_ids.size(); ++j) {
      if (mixed_pres.ids[i + j] != audio_label_ids[j] ||
          mixed_pres.tags[i + j] != 1U) {
        match = false;
        break;
      }
    }
    if (match) {
      found_audio_label = true;
      break;
    }
  }
  Check(found_audio_label, "audio label appears with text modality tag 1");
}

}  // namespace

int main() {
  const char* root = std::getenv("GUFO_H3_MODEL_ROOT");
  if (root == nullptr) {
    std::cout << "SKIP: GUFO_H3_MODEL_ROOT unset\n";
    return 77;
  }
  std::filesystem::path path =
      std::filesystem::path(root) / "FL2VA/tokenizer/tokenizer.json";
  if (!std::filesystem::exists(path)) {
    path = std::filesystem::path(root) / "Ref2VA/tokenizer/tokenizer.json";
  }
  h3::Tokenizer tokenizer;
  std::string error;
  if (!h3::Tokenizer::Load(path, &tokenizer, &error)) {
    std::cerr << "FAIL tokenizer load: " << error << '\n';
    return 1;
  }
  TestPresentation(tokenizer);
  TestMultimodalInlineSplicing(tokenizer);
  if (failures != 0) {
    return 1;
  }
  std::cout << "MiniMax H3 keyframe presentation invariants passed\n";
  return 0;
}
