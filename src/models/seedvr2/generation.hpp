#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/video.hpp"

namespace gufo::seedvr2 {

struct CancellationToken {
  std::atomic<bool> cancelled{false};
  void Cancel() noexcept { cancelled.store(true, std::memory_order_relaxed); }
  [[nodiscard]] bool IsCancelled() const noexcept {
    return cancelled.load(std::memory_order_relaxed);
  }
};

struct GenerationParameters {
  std::string preset{"2x"};
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  int frames{0};
  int evaluations{1};
  int active_blocks{36};
  int reuse_interval{0};
  bool row_parallel_attention{true};
  bool decode_audio{true};
  bool mux{true};
  float cfg_scale{1.0f};
  std::vector<int> selected_frames;
};

struct GenerationRequest {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path output_path;
  std::filesystem::path frames_directory;
  std::filesystem::path latents_directory;
  std::string prompt;
  std::string negative_prompt;
  std::uint64_t seed{42};
  GenerationParameters parameters;
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  std::vector<std::filesystem::path> reference_images;
  std::vector<std::filesystem::path> reference_videos;
  bool lock_canvas_to_preset{false};
  std::filesystem::path checkpoint_directory;
  bool resume_from_checkpoint{false};
};

struct GenerationTelemetry {
  double inventory_ms{0.0};
  double tokenizer_ms{0.0};
  double prompt_ms{0.0};
  double denoiser_ms{0.0};
  double video_vae_ms{0.0};
  double first_preview_ms{0.0};
  double audio_vae_ms{0.0};
  double media_ms{0.0};
  double total_ms{0.0};
  std::size_t prompt_tokens{0};
};

using GenerationProgress = void (*)(std::string_view phase, int completed,
                                    int total, void* opaque);

[[nodiscard]] std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error = nullptr);
[[nodiscard]] std::optional<int> ResolveDurationFrames(
    std::string_view seconds, std::string* error = nullptr);
[[nodiscard]] bool ValidateGenerationParameters(
    const GenerationParameters& parameters, std::string* error = nullptr);
[[nodiscard]] std::string GenerationParametersJson(
    const GenerationParameters& parameters, std::uint64_t seed,
    std::string_view prompt_sha256);
[[nodiscard]] std::string GenerationTelemetryJson(
    const GenerationTelemetry& telemetry);

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] bool UpscaleVideo(const GenerationRequest& request,
                                const CancellationToken* token,
                                GenerationProgress progress,
                                void* progress_opaque,
                                GenerationTelemetry* telemetry,
                                std::string* error);
#endif

}  // namespace gufo::seedvr2
