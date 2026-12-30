#ifndef GUFO_MODELS_MINIMAX_H3_LONG_VIDEO_HPP_
#define GUFO_MODELS_MINIMAX_H3_LONG_VIDEO_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/generation.hpp"

namespace gufo::minimax_h3 {

inline constexpr std::string_view kH3LongVideoSchema =
    "gufo.minimax-h3-long-video.v1";
inline constexpr double kH3LongVideoMaxSeconds = 600.0;
inline constexpr int kH3LongVideoMaxFrames = 14400;  // 10 minutes @ 24 fps
inline constexpr std::size_t kH3LongVideoMaxSegments = 120;
inline constexpr int kH3LongVideoDefaultOverlapFrames = 17;

struct LongVideoSegmentSpec {
  std::string prompt;
  std::string negative_prompt;
  // Requested aligned output frame count for this segment (5..345, 17n+5).
  int frames{0};
  std::optional<std::uint64_t> seed;
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  // Per-segment additional image references (merged after shared images).
  std::vector<std::filesystem::path> reference_images;
  // Per-segment additional audio references (merged after shared audios).
  std::vector<std::filesystem::path> reference_audios;
  // When true, skips chaining segment k-1's last frame into segment k.
  bool cut_transition{false};
};

struct LongVideoAceMusicSpec {
  bool enabled{false};
  std::filesystem::path model_root;
  std::string lyrics;
  std::string caption;
  std::string language;
  std::uint32_t seed{42};
};

struct LongVideoRequest {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path output_path;
  std::string negative_prompt;
  std::uint64_t seed{42};
  GenerationParameters parameters;
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  // Shared Ref2VA image references (separate from audio references).
  std::vector<std::filesystem::path> reference_images;
  // Shared Ref2VA audio references (separate from image references).
  std::vector<std::filesystem::path> reference_audios;
  bool lock_canvas_to_preset{false};
  std::filesystem::path checkpoint_directory;
  bool resume_from_checkpoint{false};
  std::vector<GenerationLora> loras;
  std::vector<LongVideoSegmentSpec> segments;
  // Native H3 continuous audio across segments (optional, ON by default).
  bool audio_continuation{true};
  // Overlap frames aligned to H3's 17-frame cadence (0, 17, or 34).
  int overlap_frames{kH3LongVideoDefaultOverlapFrames};
  // ACE-Music V1 Flash audio replacement with lip-sync (OFF by default).
  LongVideoAceMusicSpec ace_music;
  // Optional pre-generated driving audio path for lip-sync replacement.
  std::filesystem::path driving_audio_path;
  // Pin driven audio cleanly at sigma=0 instead of flow-matching trajectory.
  bool pin_driven_audio_clean{false};
};

struct PlannedLongVideoSegment {
  std::size_t index{0};
  int output_frames{0};
  int generate_frames{0};
  int overlap_frames{0};
  int video_overlap_latents{0};
  int trim_leading_frames{0};
  int output_start_frame{0};
  int audio_gen_latents{0};
  int audio_overlap_latents{0};
  int audio_start_latent{0};
  bool chain_from_previous{false};
};

struct LongVideoSegmentTelemetry {
  std::size_t index{0};
  std::string prompt_sha256;
  std::string embedding_sha256;
  std::size_t prompt_tokens{0};
  int output_frames{0};
  int generate_frames{0};
  double denoiser_ms{0.0};
  double video_vae_ms{0.0};
  double audio_vae_ms{0.0};
  bool reused_dit_session{false};
};

struct LongVideoTelemetry {
  double inventory_ms{0.0};
  double ace_music_ms{0.0};
  double audio_encode_ms{0.0};
  double prompt_batch_ms{0.0};
  double denoiser_ms{0.0};
  double video_vae_ms{0.0};
  double audio_vae_ms{0.0};
  double media_ms{0.0};
  double total_ms{0.0};
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  int total_output_frames{0};
  bool audio_continuation{true};
  bool used_ace_music{false};
  bool used_driving_audio{false};
  std::vector<LongVideoSegmentTelemetry> segments;
};

[[nodiscard]] bool ValidateLongVideoRequest(const LongVideoRequest& request,
                                            std::string* error = nullptr);

[[nodiscard]] std::optional<std::vector<PlannedLongVideoSegment>>
PlanLongVideoSegments(const LongVideoRequest& request,
                      std::string* error = nullptr);

[[nodiscard]] std::uint64_t ResolveLongVideoSegmentSeed(
    const LongVideoRequest& request, std::size_t segment_index) noexcept;

[[nodiscard]] bool GenerateLongVideo(const LongVideoRequest& request,
                                     const CancellationToken* cancellation,
                                     GenerationProgress progress,
                                     void* progress_opaque,
                                     LongVideoTelemetry* telemetry,
                                     std::string* error = nullptr);

[[nodiscard]] std::string LongVideoTelemetryJson(
    const LongVideoTelemetry& telemetry);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_LONG_VIDEO_HPP_
