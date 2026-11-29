#include <filesystem>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/video.hpp>
#include <string>
#include <string_view>

#include "src/models/seedvr2/generation.hpp"
#include "src/models/seedvr2/probe.hpp"
#include "src/models/seedvr2/weights.hpp"

namespace gufo::models::seedvr2 {

bool ProbeSeedVr2(std::string_view model_root) {
  try {
    const std::filesystem::path root(model_root);
    gufo::seedvr2::ComponentFiles files;
    return gufo::seedvr2::DiscoverComponentFiles(root, &files, nullptr);
  } catch (...) {
    return false;
  }
}

bool ResolveSeedVr2Artifacts(std::string_view model_root,
                             std::string_view source_manifest,
                             std::string* error) {
  if (!ProbeSeedVr2(model_root)) {
    if (error != nullptr) {
      *error = "not a valid SeedVR2 model directory: " +
               std::string(model_root);
    }
    return false;
  }
  return gufo::seedvr2::ModelInventory::Inspect(model_root, source_manifest,
                                                error)
      .has_value();
}

std::optional<ext::VideoParameters> ResolvePreset(std::string_view name,
                                                  std::string* error) {
  auto params = gufo::seedvr2::ResolveGenerationPreset(name, error);
  if (!params) {
    return std::nullopt;
  }
  ext::VideoParameters result;
  result.preset = std::move(params->preset);
  result.internal_width = params->internal_width;
  result.internal_height = params->internal_height;
  result.output_width = params->output_width;
  result.output_height = params->output_height;
  result.frames = params->frames;
  result.evaluations = params->evaluations;
  result.active_blocks = params->active_blocks;
  result.reuse_interval = params->reuse_interval;
  result.row_parallel_attention = params->row_parallel_attention;
  result.decode_audio = params->decode_audio;
  result.mux = params->mux;
  result.cfg_scale = params->cfg_scale;
  result.selected_frames = std::move(params->selected_frames);
  return result;
}

std::optional<int> ResolveDuration(std::string_view seconds,
                                   std::string* error) {
  return gufo::seedvr2::ResolveDurationFrames(seconds, error);
}

bool ValidateParameters(const ext::VideoParameters& p, std::string* error) {
  gufo::seedvr2::GenerationParameters internal_p{
      .preset = p.preset,
      .internal_width = p.internal_width,
      .internal_height = p.internal_height,
      .output_width = p.output_width,
      .output_height = p.output_height,
      .frames = p.frames,
      .evaluations = p.evaluations,
      .active_blocks = p.active_blocks,
      .reuse_interval = p.reuse_interval,
      .row_parallel_attention = p.row_parallel_attention,
      .decode_audio = p.decode_audio,
      .mux = p.mux,
      .cfg_scale = p.cfg_scale,
      .selected_frames = p.selected_frames,
  };
  return gufo::seedvr2::ValidateGenerationParameters(internal_p, error);
}

std::string ParametersJson(const ext::VideoParameters& p, std::uint64_t seed,
                           std::string_view prompt_sha256) {
  gufo::seedvr2::GenerationParameters internal_p{
      .preset = p.preset,
      .internal_width = p.internal_width,
      .internal_height = p.internal_height,
      .output_width = p.output_width,
      .output_height = p.output_height,
      .frames = p.frames,
      .evaluations = p.evaluations,
      .active_blocks = p.active_blocks,
      .reuse_interval = p.reuse_interval,
      .row_parallel_attention = p.row_parallel_attention,
      .decode_audio = p.decode_audio,
      .mux = p.mux,
      .cfg_scale = p.cfg_scale,
      .selected_frames = p.selected_frames,
  };
  return gufo::seedvr2::GenerationParametersJson(internal_p, seed,
                                                 prompt_sha256);
}

std::string TelemetryJson(const ext::VideoTelemetry& telemetry) {
  if (!telemetry.extra_json.empty()) {
    return telemetry.extra_json;
  }
  return "{}";
}

}  // namespace gufo::models::seedvr2

void seedvr2_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::seedvr2;
  registry.AddVideoProvider({
      .id = "seedvr2",
      .probe = &ProbeSeedVr2,
      .resolve = &ResolveSeedVr2Artifacts,
      .create = nullptr,
      .resolve_preset = &ResolvePreset,
      .resolve_duration_frames = &ResolveDuration,
      .validate_parameters = &ValidateParameters,
      .parameters_json = &ParametersJson,
      .telemetry_json = &TelemetryJson,
  });
}
