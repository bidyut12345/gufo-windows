#pragma once

#include <memory>
#include <string>
#include <string_view>

#include "src/ext/image.hpp"

namespace gufo::models::ming_image_02 {

[[nodiscard]] bool ProbeMingImage02(std::string_view model_root);
[[nodiscard]] bool ResolveMingImage02Artifacts(std::string_view model_root,
                                               std::string* error = nullptr);

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::unique_ptr<ext::ImageRunner> CreateMingImage02Runner(
    const std::string& model_root, std::string* error = nullptr);
#endif

}  // namespace gufo::models::ming_image_02
