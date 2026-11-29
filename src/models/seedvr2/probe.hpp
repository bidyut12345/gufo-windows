#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "src/ext/video.hpp"

namespace gufo::models::seedvr2 {

[[nodiscard]] bool ProbeSeedVr2(std::string_view model_root);
[[nodiscard]] bool ResolveSeedVr2Artifacts(std::string_view model_root,
                                           std::string_view source_manifest = {},
                                           std::string* error = nullptr);

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::unique_ptr<ext::VideoRunner> CreateSeedVr2Runner(
    const std::string& model_root, std::string* error = nullptr);
#endif

[[nodiscard]] std::optional<ext::VideoParameters> ResolvePreset(
    std::string_view name, std::string* error = nullptr);
[[nodiscard]] std::optional<int> ResolveDuration(std::string_view seconds,
                                                 std::string* error = nullptr);
[[nodiscard]] bool ValidateParameters(const ext::VideoParameters& parameters,
                                      std::string* error = nullptr);
[[nodiscard]] std::string ParametersJson(const ext::VideoParameters& parameters,
                                         std::uint64_t seed,
                                         std::string_view prompt_sha256);
[[nodiscard]] std::string TelemetryJson(const ext::VideoTelemetry& telemetry);

}  // namespace gufo::models::seedvr2
