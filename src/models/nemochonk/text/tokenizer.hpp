#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/models/nemochonk/text/gguf_meta.hpp"

namespace gufo::models::nemochonk::text {

using TokenId = std::uint32_t;
inline constexpr TokenId kInvalidToken = 0xFFFFFFFFu;

class Tokenizer {
public:
  [[nodiscard]] static std::unique_ptr<Tokenizer> Create(
      const TokenizerData& data, std::string* error = nullptr);
  [[nodiscard]] static std::unique_ptr<Tokenizer> CreateFromGguf(
      const gufo::core::GgufReader& reader, std::string* error);

  [[nodiscard]] std::vector<TokenId> Encode(std::string_view text,
                                            bool parse_special = true) const;
  void Encode(std::string_view text, bool parse_special,
              std::vector<TokenId>* out) const;
  void EncodeOrdinary(std::string_view text, std::vector<TokenId>* out) const;

  [[nodiscard]] std::string Decode(std::span<const TokenId> ids) const;
  void DecodeTo(std::span<const TokenId> ids, std::string* out) const;
  [[nodiscard]] std::string_view TokenBytes(TokenId id) const;

  [[nodiscard]] std::size_t VocabSize() const { return bytes_.size(); }
  [[nodiscard]] bool IsSpecial(TokenId id) const {
    return id < is_special_.size() && is_special_[id];
  }
  [[nodiscard]] std::optional<TokenId> FindSpecial(std::string_view text) const;
  [[nodiscard]] std::optional<TokenId> FindToken(std::string_view bytes) const;
  [[nodiscard]] TokenId bos_id() const { return bos_; }
  [[nodiscard]] TokenId eos_id() const { return eos_; }
  [[nodiscard]] TokenId pad_id() const { return pad_; }
  [[nodiscard]] bool add_bos() const { return add_bos_; }
  [[nodiscard]] bool IsStop(TokenId id) const { return id == eos_; }

private:
  Tokenizer() = default;
  void BpePiece(std::string_view piece, std::vector<TokenId>* out) const;

  std::vector<std::string> bytes_;
  std::vector<std::uint8_t> is_special_;
  std::unordered_map<std::string, TokenId> token_to_id_;
  struct PairHash {
    std::size_t operator()(std::uint64_t k) const noexcept {
      return static_cast<std::size_t>(k * 0x9E3779B97F4A7C15ull >> 20);
    }
  };
  struct Merge {
    std::uint32_t rank;
    TokenId result;
  };
  std::unordered_map<std::uint64_t, Merge, PairHash> merges_;
  std::vector<std::pair<std::string, TokenId>> specials_;
  bool special_first_byte_[256]{};
  TokenId byte_token_[256]{};
  TokenId bos_{kInvalidToken};
  TokenId eos_{kInvalidToken};
  TokenId pad_{kInvalidToken};
  bool add_bos_{true};
};

}  // namespace gufo::models::nemochonk::text
