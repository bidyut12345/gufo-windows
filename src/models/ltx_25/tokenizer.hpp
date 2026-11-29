#ifndef GUFO_MODELS_LTX_25_TOKENIZER_HPP_
#define GUFO_MODELS_LTX_25_TOKENIZER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/models/ltx_25/runtime.hpp"

namespace gufo::ltx_25 {

/// Gemma 4 SentencePiece-style BPE tokenizer for LTX-2.5.
/// Loads from `<model_root>/tokenizer/tokenizer.json` or from the bundled
/// `tokenizer_json` tensor inside `gemma4-12b-with-proj-ltx-2.5-*.safetensors`.
class Gemma4Tokenizer {
public:
  [[nodiscard]] static std::optional<Gemma4Tokenizer> Load(
      const ModelInventory& inventory, std::string* error = nullptr);
  [[nodiscard]] static std::optional<Gemma4Tokenizer> Parse(
      std::string_view json_bytes, std::string* error = nullptr);

  Gemma4Tokenizer(Gemma4Tokenizer&&) noexcept = default;
  Gemma4Tokenizer& operator=(Gemma4Tokenizer&&) noexcept = default;
  Gemma4Tokenizer(const Gemma4Tokenizer&) = delete;
  Gemma4Tokenizer& operator=(const Gemma4Tokenizer&) = delete;
  ~Gemma4Tokenizer() = default;

  [[nodiscard]] std::vector<std::uint32_t> Encode(
      std::string_view text, bool add_bos = true) const;

  [[nodiscard]] std::size_t vocab_size() const { return tokens_.size(); }
  [[nodiscard]] std::optional<std::uint32_t> TokenId(
      std::string_view token) const;
  [[nodiscard]] std::uint32_t bos_token_id() const { return bos_id_; }
  [[nodiscard]] std::uint32_t eos_token_id() const { return eos_id_; }
  [[nodiscard]] std::uint32_t pad_token_id() const { return pad_id_; }

private:
  Gemma4Tokenizer() = default;

  struct Merge {
    std::uint32_t rank{0};
    std::uint32_t new_id{0};
  };

  struct AddedToken {
    std::string content;
    std::uint32_t id{0};
  };

  static constexpr std::string_view kSpaceSymbol = "\xE2\x96\x81";

  [[nodiscard]] static std::uint64_t PairKey(std::uint32_t left,
                                             std::uint32_t right) {
    return (static_cast<std::uint64_t>(left) << 32U) | right;
  }
  [[nodiscard]] const Merge* FindMerge(std::uint32_t left,
                                       std::uint32_t right) const;
  [[nodiscard]] std::size_t MatchAddedToken(std::string_view text,
                                            std::size_t pos,
                                            std::uint32_t* id) const;
  void EncodeSegment(std::string_view text,
                     std::vector<std::uint32_t>* out) const;

  std::vector<std::string> tokens_;
  std::unordered_map<std::string_view, std::uint32_t> ids_;
  std::unordered_map<std::uint64_t, Merge> merges_;
  std::vector<AddedToken> added_;
  std::array<bool, 256> added_first_byte_{};
  std::array<std::uint32_t, 256> byte_tokens_{};
  std::uint32_t bos_id_{2};
  std::uint32_t eos_id_{1};
  std::uint32_t pad_id_{0};
};

}  // namespace gufo::ltx_25

#endif
