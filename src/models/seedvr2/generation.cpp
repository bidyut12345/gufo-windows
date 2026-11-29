#include "src/models/seedvr2/generation.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "src/core/json.hpp"
#include "src/models/seedvr2/weights.hpp"

namespace gufo::seedvr2 {

std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error) {
  GenerationParameters p;
  p.evaluations = 1;
  if (name.empty() || name == "2x" || name == "upscale-2x" || name == "exact") {
    p.preset = "2x";
    return p;
  }
  if (name == "3x" || name == "upscale-3x") {
    p.preset = "3x";
    return p;
  }
  if (name == "4x" || name == "upscale-4x") {
    p.preset = "4x";
    return p;
  }
  if (name == "seedvr2-3b" || name == "seedvr2-7b") {
    p.preset = std::string(name);
    return p;
  }
  if (error) {
    *error = "unknown SeedVR2 preset: " + std::string(name);
  }
  return std::nullopt;
}

std::optional<int> ResolveDurationFrames(std::string_view seconds,
                                         std::string* error) {
  double sec = 0.0;
  try {
    std::size_t idx = 0;
    sec = std::stod(std::string(seconds), &idx);
    if (idx != seconds.size() || !std::isfinite(sec) || sec <= 0.0 ||
        sec > 300.0) {
      if (error) *error = "invalid SeedVR2 duration seconds";
      return std::nullopt;
    }
  } catch (...) {
    if (error) *error = "invalid SeedVR2 duration seconds";
    return std::nullopt;
  }
  return std::max(1, static_cast<int>(std::lround(sec * 24.0)));
}

bool ValidateGenerationParameters(const GenerationParameters& p,
                                  std::string* error) {
  if (p.output_width < 0 || p.output_height < 0 || p.frames < 0) {
    if (error) *error = "SeedVR2 output dimensions must be non-negative";
    return false;
  }
  if (p.evaluations <= 0) {
    if (error) *error = "SeedVR2 evaluations must be >= 1";
    return false;
  }
  return true;
}

std::string GenerationParametersJson(const GenerationParameters& p,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  json::Value root = json::Value::object();
  root["preset"] = p.preset;
  root["output_width"] = p.output_width;
  root["output_height"] = p.output_height;
  root["frames"] = p.frames;
  root["evaluations"] = p.evaluations;
  root["seed"] = static_cast<long long>(seed);
  root["prompt_sha256"] = std::string(prompt_sha256);
  return root.dump();
}

std::string GenerationTelemetryJson(const GenerationTelemetry& t) {
  json::Value root = json::Value::object();
  root["inventory_ms"] = t.inventory_ms;
  root["denoiser_ms"] = t.denoiser_ms;
  root["video_vae_ms"] = t.video_vae_ms;
  root["media_ms"] = t.media_ms;
  root["total_ms"] = t.total_ms;
  return root.dump();
}

}  // namespace gufo::seedvr2
