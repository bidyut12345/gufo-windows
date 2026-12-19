#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/models/nemochonk/text/tokenizer.hpp"

namespace gufo::models::nemochonk::text {

struct Rendered {
  enum class Kind { kText, kControl, kImage };

  struct Item {
    Kind kind{Kind::kText};
    std::string text;
    std::size_t image_index{0};
  };

  std::vector<Item> items;
  [[nodiscard]] std::string Text() const;
};

[[nodiscard]] std::string ResolveEffort(const ext::ChatRequest& request);

[[nodiscard]] bool RenderChat(const ext::ChatRequest& request, Rendered* out,
                              std::string* error, bool allow_images = false);

void TokenizeRenderedItem(const Tokenizer& tokenizer, const Rendered::Item& item,
                          bool is_first, std::vector<TokenId>* out);

[[nodiscard]] bool RenderAndTokenize(const Tokenizer& tokenizer,
                                     const ext::ChatRequest& request,
                                     std::vector<ext::TextRunnerToken>* out,
                                     std::string* error);

}  // namespace gufo::models::nemochonk::text
