#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>

namespace gufo::models::nemochonk {

[[nodiscard]] bool ProbeNemoChonkGguf(const core::GgufReader& reader,
                                      std::string* reason);
[[nodiscard]] bool ProbeNemoChonkGguf(const core::GgufReader& reader);
[[nodiscard]] bool ProbeNemoChonk(std::string_view model_root);

}  // namespace gufo::models::nemochonk
