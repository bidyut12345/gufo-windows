#pragma once

#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::nemochonk::text {

/// Appends the [begin, end) byte ranges of the pieces of `text` under the
/// Mistral `tekken-num3` pre-tokenization pattern.
void SplitPieces(std::string_view text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* out);

}  // namespace gufo::models::nemochonk::text
