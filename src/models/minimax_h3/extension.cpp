#include <cstdlib>
#include <filesystem>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/video.hpp>
#include <optional>
#include <string>
#include <string_view>

#include "src/models/minimax_h3/corrector.hpp"
#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/probe.hpp"
#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::models::minimax_h3 {

namespace {

std::filesystem::path EffectiveSourceManifest(std::string_view source_manifest) {
  std::filesystem::path manifest_path(source_manifest);
  if (manifest_path.empty()) {
    const char* env_manifest = std::getenv("GUFO_H3_SOURCE_MANIFEST");
    if (env_manifest != nullptr && *env_manifest != '\0') {
      manifest_path = env_manifest;
    }
#if defined(GUFO_H3_SOURCE_MANIFEST)
    if (manifest_path.empty()) {
      manifest_path = GUFO_H3_SOURCE_MANIFEST;
    }
#endif
  }
  return manifest_path;
}

std::string DetectVariantDir(const std::filesystem::path& root,
                             const std::filesystem::path& manifest_path) {
  if (!manifest_path.empty() &&
      gufo::minimax_h3::IsSulphurAssetName(manifest_path.filename().string())) {
    if (std::filesystem::exists(root / "Ref2VA")) {
      return "Ref2VA";
    }
  }
  const std::string manifest_name = manifest_path.filename().string();
  if (manifest_name.find("REF2VA") != std::string::npos ||
      manifest_name.find("Ref2VA") != std::string::npos) {
    return "Ref2VA";
  }
  if (std::filesystem::exists(root / "Ref2VA" / "transformer" / "config.json") &&
      !std::filesystem::exists(root / "FL2VA" / "transformer" / "config.json")) {
    return "Ref2VA";
  }
  return "FL2VA";
}

}  // namespace

bool ProbeMinimaxH3(std::string_view model_root) {
  try {
    const std::filesystem::path root(model_root);
    if (!std::filesystem::is_directory(root)) {
      return false;
    }
    if (std::filesystem::exists(root / "FL2VA" / "transformer" /
                                "config.json") ||
        std::filesystem::exists(root / "FL2VA" / "model_index.json") ||
        std::filesystem::exists(root / "Ref2VA" / "transformer" /
                                "config.json") ||
        std::filesystem::exists(root / "Ref2VA" / "model_index.json") ||
        std::filesystem::exists(root / "model_index.json")) {
      return true;
    }
    return false;
  } catch (...) {
    return false;
  }
}

bool ResolveMinimaxH3Artifacts(std::string_view model_root,
                               std::string_view source_manifest,
                               std::string* error) {
  if (!ProbeMinimaxH3(model_root)) {
    if (error != nullptr) {
      *error =
          "not a valid MiniMax H3 model directory: " + std::string(model_root);
    }
    return false;
  }
  std::filesystem::path manifest_path = EffectiveSourceManifest(source_manifest);
  std::error_code ec;
  if (!manifest_path.empty() &&
      std::filesystem::is_regular_file(manifest_path, ec)) {
    return gufo::minimax_h3::ModelInventory::Inspect(model_root, manifest_path,
                                                     error)
        .has_value();
  }
  return true;
}

bool IsSulphurModel(std::string_view model_root,
                    std::string_view source_manifest) {
  try {
    const std::filesystem::path root(model_root);
    const std::filesystem::path manifest_path =
        EffectiveSourceManifest(source_manifest);
    if (gufo::minimax_h3::IsSulphurAssetName(root.filename().string()) ||
        gufo::minimax_h3::IsSulphurAssetName(
            manifest_path.filename().string())) {
      return true;
    }
    std::error_code ec;
    for (const std::string_view variant : {"Ref2VA", "FL2VA"}) {
      const std::filesystem::path tx_dir =
          root / variant / "transformer";
      if (!std::filesystem::is_directory(tx_dir, ec)) {
        continue;
      }
      for (const auto& entry :
           std::filesystem::directory_iterator(tx_dir, ec)) {
        if (ec) {
          break;
        }
        if (entry.is_regular_file(ec) &&
            entry.path().extension() == ".safetensors" &&
            gufo::minimax_h3::IsSulphurAssetName(
                entry.path().filename().string())) {
          return true;
        }
      }
    }
    if (!manifest_path.empty() &&
        std::filesystem::is_regular_file(manifest_path, ec)) {
      std::string ignored;
      if (const auto inventory = gufo::minimax_h3::ModelInventory::Inspect(
              root, manifest_path, &ignored)) {
        return inventory->is_sulphur();
      }
    }
  } catch (...) {
  }
  return false;
}

std::optional<std::filesystem::path> ResolveS3CorrectorHook(
    std::string_view model_root, std::string_view source_manifest,
    std::string_view explicit_path) {
  const std::filesystem::path root(model_root);
  const std::filesystem::path manifest_path =
      EffectiveSourceManifest(source_manifest);
  const std::filesystem::path explicit_corr(explicit_path);
  std::string variant_dir = DetectVariantDir(root, manifest_path);
  std::string error;
  auto found = gufo::minimax_h3::ResolveS3CorrectorPath(
      root, variant_dir, manifest_path, explicit_corr, &error);
  if (found.has_value()) {
    return found;
  }
  const std::string alt_variant = variant_dir == "Ref2VA" ? "FL2VA" : "Ref2VA";
  std::error_code ec;
  if (std::filesystem::is_directory(root / alt_variant, ec)) {
    std::string ignored;
    if (auto alt = gufo::minimax_h3::ResolveS3CorrectorPath(
            root, alt_variant, manifest_path, explicit_corr, &ignored);
        alt.has_value()) {
      return alt;
    }
  }
  return std::nullopt;
}

std::optional<ext::VideoParameters> ResolvePreset(std::string_view name,
                                                  std::string* error) {
  auto params = gufo::minimax_h3::ResolveGenerationPreset(name, error);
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
  result.selected_frames = std::move(params->selected_frames);
  return result;
}

std::optional<int> ResolveDuration(std::string_view seconds,
                                   std::string* error) {
  return gufo::minimax_h3::ResolveDurationFrames(seconds, error);
}

namespace {

gufo::minimax_h3::GenerationParameters ToInternalParameters(
    const ext::VideoParameters& p) {
  return {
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
      .vae_fp32 = p.vae_fp32,
      .ref_token_upscale = p.ref_token_upscale,
      .ref_min_long_edge = p.ref_min_long_edge,
      .ref_max_vision_tokens = p.ref_max_vision_tokens,
      .disable_teacache = p.disable_teacache,
      .dense_attention = p.dense_attention,
      .hf_detail_boost = p.hf_detail_boost,
      .hf_detail_start_ratio = p.hf_detail_start_ratio,
      .face_refine = p.face_refine,
      .face_refine_denoise = p.face_refine_denoise,
      .face_refine_steps = p.face_refine_steps,
      .face_refine_size = p.face_refine_size,
      .selected_frames = p.selected_frames,
      .s3_corrector = p.s3_corrector,
  };
}

}  // namespace

bool ValidateParameters(const ext::VideoParameters& p, std::string* error) {
  return gufo::minimax_h3::ValidateGenerationParameters(ToInternalParameters(p),
                                                        error);
}

std::string ParametersJson(const ext::VideoParameters& p, std::uint64_t seed,
                           std::string_view prompt_sha256) {
  return gufo::minimax_h3::GenerationParametersJson(ToInternalParameters(p),
                                                    seed, prompt_sha256);
}

std::string TelemetryJson(const ext::VideoTelemetry& telemetry) {
  if (!telemetry.extra_json.empty()) {
    return telemetry.extra_json;
  }
  return "{}";
}

}  // namespace gufo::models::minimax_h3

void minimax_h3_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::minimax_h3;
  registry.AddVideoProvider({
      .id = "minimax-h3",
      .probe = &ProbeMinimaxH3,
      .resolve = &ResolveMinimaxH3Artifacts,
      .create = nullptr,
      .resolve_preset = &ResolvePreset,
      .resolve_duration_frames = &ResolveDuration,
      .validate_parameters = &ValidateParameters,
      .parameters_json = &ParametersJson,
      .telemetry_json = &TelemetryJson,
      .is_sulphur = &IsSulphurModel,
      .resolve_s3_corrector = &ResolveS3CorrectorHook,
  });
}
