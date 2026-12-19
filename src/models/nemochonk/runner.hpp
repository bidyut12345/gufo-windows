#pragma once

#include <memory>
#include <string>

#include "gufo/ext/text.hpp"

namespace gufo::models::nemochonk {

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);
#endif

}  // namespace gufo::models::nemochonk
