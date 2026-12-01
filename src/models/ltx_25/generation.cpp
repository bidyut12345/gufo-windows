#include "src/models/ltx_25/generation.hpp"

#include <cmath>
#include <cstdlib>
#include <sstream>

#include "src/core/json.hpp"
#include "src/models/ltx_25/runtime.hpp"

namespace gufo::ltx_25 {

std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error) {
  GenerationParameters p;
  if (name.empty() || name == "distilled-512" || name == "exact-512" ||
      name == "exact") {
    p.preset = "distilled-512";
    p.internal_width = 512;
    p.internal_height = 512;
    p.output_width = 512;
    p.output_height = 512;
    p.frames = 121;
    p.evaluations = 8;
    p.cfg_scale = 1.0F;
    return p;
  }
  if (name == "fast-384" || name == "fast") {
    p.preset = "fast-384";
    p.internal_width = 384;
    p.internal_height = 384;
    p.output_width = 384;
    p.output_height = 384;
    p.frames = 121;
    p.evaluations = 8;
    p.cfg_scale = 1.0F;
    return p;
  }
  if (name == "dev-512" || name == "dev" || name == "development-256") {
    p.preset = name == "development-256" ? "development-256" : "dev-512";
    p.internal_width = name == "development-256" ? 256 : 512;
    p.internal_height = name == "development-256" ? 256 : 512;
    p.output_width = p.internal_width;
    p.output_height = p.internal_height;
    p.frames = name == "development-256" ? 65 : 121;
    p.evaluations = name == "development-256" ? 8 : 30;
    p.cfg_scale = name == "development-256" ? 1.0F : 3.0F;
    if (name == "development-256") {
      p.decode_audio = false;
      p.mux = false;
    }
    return p;
  }
  if (name == "exact-1344x768" || name == "768p" || name == "fullres") {
    p.preset = "exact-1344x768";
    p.internal_width = 1344;
    p.internal_height = 768;
    p.output_width = 1344;
    p.output_height = 768;
    p.frames = 121;
    p.evaluations = 8;
    p.cfg_scale = 1.0F;
    return p;
  }
  if (error != nullptr) {
    *error = "unknown LTX-2.5 preset: " + std::string(name);
  }
  return std::nullopt;
}

std::optional<int> ResolveDurationFrames(std::string_view seconds,
                                         std::string* error) {
  if (seconds.empty()) {
    if (error != nullptr) *error = "duration seconds must not be empty";
    return std::nullopt;
  }
  std::string s(seconds);
  char* end = nullptr;
  const double sec = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || *end != '\0' || !std::isfinite(sec) || sec <= 0.0 ||
      sec > 30.0) {
    if (error != nullptr) {
      *error = "invalid LTX-2.5 duration seconds: " + std::string(seconds);
    }
    return std::nullopt;
  }
  const int raw_frames = static_cast<int>(std::llround(sec * 24.0));
  const int buckets = std::max(1, (raw_frames + 4) / 8);
  return buckets * 8 + 1;
}

bool ValidateGenerationParameters(const GenerationParameters& p,
                                  std::string* error) {
  if (p.internal_width < 64 || p.internal_height < 64 ||
      (p.internal_width % 32) != 0 || (p.internal_height % 32) != 0) {
    if (error != nullptr) {
      *error = "LTX-2.5 internal dimensions must be multiples of 32 (>= 64)";
    }
    return false;
  }
  if (p.output_width < 64 || p.output_height < 64 ||
      (p.output_width % 32) != 0 || (p.output_height % 32) != 0) {
    if (error != nullptr) {
      *error = "LTX-2.5 output dimensions must be multiples of 32 (>= 64)";
    }
    return false;
  }
  if (p.frames < 9 || ((p.frames - 1) % 8) != 0) {
    if (error != nullptr) {
      *error = "LTX-2.5 frames must satisfy (frames - 1) % 8 == 0 and >= 9";
    }
    return false;
  }
  if (p.evaluations < 1 || p.evaluations > 100) {
    if (error != nullptr) {
      *error = "LTX-2.5 evaluations (steps) must be in [1, 100]";
    }
    return false;
  }
  if (p.cfg_scale < 1.0F || p.cfg_scale > 20.0F) {
    if (error != nullptr) {
      *error = "LTX-2.5 cfg_scale must be in [1.0, 20.0]";
    }
    return false;
  }
  return true;
}

std::string GenerationParametersJson(const GenerationParameters& p,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  json::Value obj = json::Value::object();
  obj["model"] = "ltx-2.5";
  obj["preset"] = p.preset;
  obj["internal_width"] = p.internal_width;
  obj["internal_height"] = p.internal_height;
  obj["output_width"] = p.output_width;
  obj["output_height"] = p.output_height;
  obj["frames"] = p.frames;
  obj["evaluations"] = p.evaluations;
  obj["cfg_scale"] = static_cast<double>(p.cfg_scale);
  obj["decode_audio"] = p.decode_audio;
  obj["mux"] = p.mux;
  obj["seed"] = static_cast<double>(seed);
  obj["prompt_sha256"] = std::string(prompt_sha256);
  return obj.dump();
}

std::string GenerationTelemetryJson(const GenerationTelemetry& t) {
  json::Value obj = json::Value::object();
  obj["inventory_ms"] = t.inventory_ms;
  obj["tokenizer_ms"] = t.tokenizer_ms;
  obj["prompt_ms"] = t.prompt_ms;
  obj["denoiser_ms"] = t.denoiser_ms;
  obj["video_vae_ms"] = t.video_vae_ms;
  obj["first_preview_ms"] = t.first_preview_ms;
  obj["audio_vae_ms"] = t.audio_vae_ms;
  obj["media_ms"] = t.media_ms;
  obj["total_ms"] = t.total_ms;
  obj["prompt_tokens"] = static_cast<double>(t.prompt_tokens);
  obj["lora_count"] = t.lora_count;
  obj["is_distilled"] = t.is_distilled;
  return obj.dump();
}

}  // namespace gufo::ltx_25
