#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::ace_music_v1_flash {

/// Qwen3.5 byte-level BPE tokenizer loaded from HF tokenizer.json.
class FlashTokenizer {
public:
  struct Options {
    bool letter_allows_marks = true;
  };

  bool Load(const std::string& tokenizer_json_path, Options options,
            std::string* error = nullptr);

  bool Encode(std::string_view text, std::vector<std::int32_t>* ids,
              std::string* error = nullptr) const;
  std::string Decode(const std::vector<std::int32_t>& ids) const;

  std::optional<std::int32_t> FindToken(std::string_view content) const;
  std::size_t VocabSize() const noexcept { return id_to_token_.size(); }

private:
  struct AddedToken {
    std::string content;
    std::int32_t id = 0;
  };

  bool EncodePlain(std::string_view text, std::vector<std::int32_t>* ids,
                   std::string* error) const;
  bool ApplyBpe(std::string_view piece, std::vector<std::int32_t>* ids,
                std::string* error) const;

  Options options_;
  std::unordered_map<std::string, std::int32_t> vocab_;
  std::unordered_map<std::string, std::uint32_t> merge_ranks_;
  std::vector<AddedToken> added_tokens_;
  std::unordered_map<std::string, std::int32_t> added_lookup_;
  std::array<std::vector<std::size_t>, 256> lengths_by_first_;
  std::unordered_map<std::int32_t, std::string> added_id_to_str_;
  std::vector<std::string> id_to_token_;
  std::array<std::string, 256> byte_encoder_;
  std::unordered_map<std::string, std::uint8_t> byte_decoder_;
};

}  // namespace gufo::models::ace_music_v1_flash
