#ifndef GUFO_MODELS_MING_IMAGE_02_TOKENIZER_HPP_
#define GUFO_MODELS_MING_IMAGE_02_TOKENIZER_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::models::ming_image_02 {

class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path& root);
  std::vector<std::uint32_t> Encode(std::string_view text) const;

private:
  std::unique_ptr<tokenization::QwenTokenizer> bpe_;
  std::unordered_map<std::string, std::uint32_t> specials_;
  std::string pattern_;
};

}  // namespace gufo::models::ming_image_02

#endif  // GUFO_MODELS_MING_IMAGE_02_TOKENIZER_HPP_
