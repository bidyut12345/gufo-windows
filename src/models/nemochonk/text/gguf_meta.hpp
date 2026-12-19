#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::nemochonk::text {

struct TokenizerData {
  std::string model;
  std::string pre;
  std::vector<std::string> tokens;
  std::vector<std::int32_t> token_types;
  std::vector<std::string> merges;
  std::optional<std::uint32_t> eos_id;
  std::optional<std::uint32_t> eot_id;
  std::optional<std::uint32_t> bos_id;
  std::optional<std::uint32_t> pad_id;
  bool add_bos{true};
  bool add_eos{false};
  std::string chat_template;
};

[[nodiscard]] bool ReadTokenizerData(const gufo::core::GgufReader& reader,
                                     TokenizerData* out, std::string* error);

}  // namespace gufo::models::nemochonk::text
