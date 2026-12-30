#ifndef GUFO_MODELS_MINIMAX_H3_DENOISER_HPP_
#define GUFO_MODELS_MINIMAX_H3_DENOISER_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {

inline constexpr std::size_t kH3TextConditionWidth = 5120;
inline constexpr std::size_t kH3VideoLatentChannels = 24;
inline constexpr std::size_t kH3VideoPatchWidth = 96;
inline constexpr std::size_t kH3AudioLatentChannels = 32;
inline constexpr std::size_t kH3AudioTracks = 2;

struct DenoiserOptions {
  GenerationGeometry geometry;
  int evaluations{0};
  std::size_t text_rows{0};
  int active_blocks{50};
  int reuse_interval{1};
  bool row_parallel_attention{true};
  // FL2VA keyframe anchors ride as extra leading video rows; zero keeps the
  // text-only packed sequence [text | audio | video].
  std::size_t condition_video_rows{0};
  // Ref2VA standalone audio references ride as extra leading audio rows;
  // zero keeps the layout free of audio-condition rows.
  std::size_t condition_audio_rows{0};
  float cfg_scale{1.0F};
  std::size_t uncond_text_rows{0};
  bool disable_teacache{false};
  bool dense_attention{false};
  float hf_detail_boost{0.0F};
  float hf_detail_start_ratio{0.60F};
  std::optional<SigmaSchedule> custom_schedule;
  std::size_t max_rows_capacity{0};
  std::size_t max_condition_rows_capacity{0};
  std::size_t max_audio_condition_rows_capacity{0};
  std::size_t max_video_elements_capacity{0};
  std::size_t max_audio_elements_capacity{0};
  std::shared_ptr<const DitLoras> loras;
  std::filesystem::path s3_corrector_path;
};

struct DenoiserConditioning {
  std::span<const std::uint16_t> layer50;
  std::span<const std::uint8_t> tags;
  std::span<const std::uint16_t> uncond_layer50;
  std::span<const std::uint8_t> uncond_tags;
  // Patchified anchor rows in packed order (first, then last),
  // condition_video_rows * kH3VideoPatchWidth F32, frozen for the loop.
  std::span<const float> condition_rows;
  // Channel-major reference audio rows in packed order,
  // condition_audio_rows * kH3AudioLatentChannels F32, frozen at t = 1.0.
  std::span<const float> audio_condition_rows;
  // fp64 rotary time per anchor, same packed order; empty for text-only.
  std::span<const double> anchor_temporal;
  std::span<const double> uncond_anchor_temporal;
  // Ref2VA condition blocks (per-reference latent grid + rotary time).
  // Mutually exclusive with anchor_temporal.
  std::span<const ConditionBlock> condition_blocks;
  std::span<const ConditionBlock> uncond_condition_blocks;
  std::span<const AudioConditionBlock> audio_condition_blocks;
  std::span<const AudioConditionBlock> uncond_audio_condition_blocks;
  double target_temporal_origin{0.0};
  double uncond_target_temporal_origin{0.0};
};

struct DenoiserVelocity {
  std::vector<float> video;
  std::vector<float> audio;
};

[[nodiscard]] std::optional<double> DenoiserGateScore(
    std::span<const std::uint16_t> modulation, std::uint32_t time_rows,
    std::string* error = nullptr);
[[nodiscard]] std::optional<std::vector<std::size_t>>
SelectGateRankedDenoiserBlocks(std::span<const double> gate_scores,
                               int active_blocks, std::string* error = nullptr);

struct DenoiserTelemetry {
  double setup_ms{0.0};
  double text_refiner_ms{0.0};
  double adaln_precompute_ms{0.0};
  double core_load_ms{0.0};
  double lora_merge_ms{0.0};
  std::vector<double> forward_ms;
  double sampler_ms{0.0};
  std::uint64_t core_weight_bytes{0};
  std::uint64_t persistent_bytes{0};
  std::uint64_t scratch_bytes{0};
  std::uint64_t peak_live_bytes{0};
  std::uint64_t cumulative_allocation_bytes{0};
  std::uint64_t core_gemm_plan_validations{0};
  std::uint64_t minor_page_faults{0};
  std::uint64_t major_page_faults{0};
  std::uint64_t swap_bytes{0};
  std::uint64_t dispatches{0};
  std::uint64_t teacache_skips{0};
  std::uintptr_t scratch_address{0};
  bool row_parallel_attention{true};
  std::string first_non_finite;
};

using DenoiserProgress = void (*)(int completed_steps, int total_steps,
                                  void* opaque);

struct DenoiserCheckpointState {
  int completed_steps{0};
  bool have_velocity{false};
  std::vector<float> video_latent;
  std::vector<float> audio_latent;
  std::vector<float> video_velocity;
  std::vector<float> audio_velocity;
  std::vector<float> previous_video_velocity;
  std::vector<float> previous_audio_velocity;
};

struct DrivenAudioConfig {
  // Packed [2 * clamp_latent_frames, kH3AudioLatentChannels] F32 normalized
  // AudioVAE rows in PackAudio order.
  std::span<const float> clean_rows;
  // Number of leading audio latent frames to clamp:
  // - < audio_latent_frames: partial overlap clamping for audio continuation
  // - == audio_latent_frames: full-segment driving audio for lip-sync
  int clamp_latent_frames{0};
  // When true (with full-segment driving), pins audio cleanly at sigma=0
  // instead of flow-matching trajectory clamping `(1 - sigma) * clean + sigma *
  // eps`.
  bool pin_clean{false};
};

struct DrivenVideoConfig {
  // Patchified [clamp_latent_frames * (H/2) * (W/2) * 96] F32 clean video
  // prefix rows in PatchifyVideo order (time outermost).
  std::span<const float> clean_rows;
  // Number of leading video latent frames to clamp (1 .. video_latent_frames -
  // 1).
  int clamp_latent_frames{0};
};

using DenoiserStepCheckpoint = bool (*)(const DenoiserCheckpointState& state,
                                        void* opaque, std::string* error);

class DenoiserSession {
public:
  ~DenoiserSession();

  DenoiserSession(const DenoiserSession&) = delete;
  DenoiserSession& operator=(const DenoiserSession&) = delete;
  DenoiserSession(DenoiserSession&&) noexcept;
  DenoiserSession& operator=(DenoiserSession&&) noexcept;

  [[nodiscard]] static std::unique_ptr<DenoiserSession> Create(
      const ModelInventory& inventory, const DenoiserOptions& options,
      const DenoiserConditioning& conditioning,
      const CancellationToken* cancellation, DenoiserTelemetry* telemetry,
      std::string* error = nullptr);

  [[nodiscard]] bool Forward(int step, std::span<const float> video_latent,
                             std::span<const float> audio_latent,
                             const CancellationToken* cancellation,
                             DenoiserVelocity* velocity,
                             DenoiserTelemetry* telemetry,
                             std::string* error = nullptr);

  [[nodiscard]] bool Denoise(std::span<float> video_latent,
                             std::span<float> audio_latent,
                             const CancellationToken* cancellation,
                             DenoiserTelemetry* telemetry,
                             std::string* error = nullptr);

  [[nodiscard]] bool DenoiseWithProgress(std::span<float> video_latent,
                                         std::span<float> audio_latent,
                                         const CancellationToken* cancellation,
                                         DenoiserProgress progress,
                                         void* progress_opaque,
                                         DenoiserTelemetry* telemetry,
                                         std::string* error = nullptr);

  [[nodiscard]] bool DenoiseWithCheckpoints(
      std::span<float> video_latent, std::span<float> audio_latent,
      int start_step, const DenoiserCheckpointState* initial_state,
      const CancellationToken* cancellation, DenoiserProgress progress,
      void* progress_opaque, DenoiserStepCheckpoint step_checkpoint,
      void* step_checkpoint_opaque, DenoiserTelemetry* telemetry,
      std::string* error = nullptr,
      const DrivenAudioConfig* driven_audio = nullptr,
      const DrivenVideoConfig* driven_video = nullptr);

  [[nodiscard]] bool UpdateConditioning(
      std::size_t text_rows, std::size_t condition_video_rows,
      const DenoiserConditioning& conditioning,
      const CancellationToken* cancellation, std::string* error = nullptr);

  [[nodiscard]] bool UpdateGeometryAndConditioning(
      const GenerationGeometry& geometry, std::size_t text_rows,
      std::size_t condition_video_rows,
      const DenoiserConditioning& conditioning,
      const CancellationToken* cancellation, std::string* error = nullptr);

  [[nodiscard]] const GenerationGeometry& geometry() const noexcept;
  [[nodiscard]] const PackedLayout& layout() const noexcept;
  [[nodiscard]] const SigmaSchedule& schedule() const noexcept;
  [[nodiscard]] std::span<const std::uint16_t> block0_modulation()
      const noexcept;
  [[nodiscard]] std::span<const std::uint16_t> refined_text() const noexcept;

private:
  struct Impl;
  explicit DenoiserSession(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_DENOISER_HPP_
