#ifndef GUFO_MODELS_LTX_25_GENERATION_HPP_
#define GUFO_MODELS_LTX_25_GENERATION_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::ltx_25 {

struct GenerationParameters {
  std::string preset{"distilled-512"};
  int internal_width{512};
  int internal_height{512};
  int output_width{512};
  int output_height{512};
  int frames{121};
  int evaluations{8};
  int active_blocks{48};
  int reuse_interval{1};
  bool row_parallel_attention{true};
  bool decode_audio{true};
  bool mux{true};
  float cfg_scale{1.0F};
  std::vector<int> selected_frames;
};

struct LoraSpec {
  std::string name;
  std::filesystem::path path;
  float scale{1.0F};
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
  std::vector<LoraSpec> loras;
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
  int lora_count{0};
  bool is_distilled{true};
};

class CancellationToken {
public:
  void Cancel() { cancelled_.store(true, std::memory_order_relaxed); }
  bool IsCancelled() const {
    return cancelled_.load(std::memory_order_relaxed);
  }

private:
  std::atomic<bool> cancelled_{false};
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

[[nodiscard]] bool GenerateTextVideo(const GenerationRequest& request,
                                     const CancellationToken* cancellation,
                                     GenerationProgress progress,
                                     void* progress_opaque,
                                     GenerationTelemetry* telemetry,
                                     std::string* error);

}  // namespace gufo::ltx_25

#endif
