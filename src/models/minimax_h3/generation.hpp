#ifndef GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_
#define GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/media.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/video_vae.hpp"

namespace gufo::minimax_h3 {

inline constexpr std::string_view kH3GenerationSchema =
    "gufo.minimax-h3-text-generation.v1";

struct GenerationParameters {
  std::string preset;
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  int frames{0};
  int evaluations{0};
  int active_blocks{0};
  int reuse_interval{0};
  bool row_parallel_attention{true};
  bool decode_audio{true};
  bool mux{true};
  float cfg_scale{1.0F};
  bool vae_fp32{false};
  bool ref_token_upscale{true};
  int ref_min_long_edge{768};
  int ref_max_vision_tokens{4096};
  bool disable_teacache{false};
  bool dense_attention{false};
  float hf_detail_boost{0.0F};
  float hf_detail_start_ratio{0.60F};
  bool face_refine{false};
  float face_refine_denoise{0.35F};
  int face_refine_steps{2};
  int face_refine_size{384};
  float segment_seconds{5.0F};
  int overlap_latents{kH3DefaultOverlapLatents};
  std::vector<int> selected_frames;
  std::vector<std::string> segment_prompts;
};

[[nodiscard]] std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error = nullptr);
/// HTTP duration at 24 fps, snapped upward to the official VAE frame grid.
/// The aligned result must fit in 5..60 seconds (multi-segment FL2VA chaining
/// beyond 345 frames). "1" selects the existing 22-frame diagnostic extension.
[[nodiscard]] std::optional<int> ResolveDurationFrames(
    std::string_view seconds, std::string* error = nullptr);
/// Canvas for a keyframe-conditioned request, by the released rule: the
/// geometry-anchor keyframe (packed index 0) sets the aspect ratio, and the
/// preset's internal canvas sets the short edge and pixel budget, so the
/// 1344x768 preset resolves exactly as upstream does and smaller presets keep
/// their cost. A preset that upscales its output keeps that scale per axis
/// (rounded to even). Everything else is copied from `parameters`.
[[nodiscard]] std::optional<GenerationParameters> ResolveKeyframeParameters(
    const GenerationParameters& parameters, int keyframe_width,
    int keyframe_height, std::string* error = nullptr);
[[nodiscard]] bool ValidateGenerationParameters(
    const GenerationParameters& parameters, std::string* error = nullptr);
[[nodiscard]] std::string GenerationParametersJson(
    const GenerationParameters& parameters, std::uint64_t seed,
    std::string_view prompt_sha256);

// Publishes a complete diagnostic PPM frame set by renaming one sibling
// staging directory. Existing output is preserved and never replaced.
[[nodiscard]] bool WriteDiagnosticFrames(const std::filesystem::path& directory,
                                         const VideoFrames& frames,
                                         const CancellationToken* cancellation,
                                         std::string* error = nullptr);
[[nodiscard]] bool WriteDiagnosticLatents(
    const std::filesystem::path& directory, const GenerationGeometry& geometry,
    std::span<const float> video, std::span<const float> audio,
    const CancellationToken* cancellation, std::string* error = nullptr);

struct GenerationLora {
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
  std::uint64_t seed{0};
  GenerationParameters parameters;
  // FL2VA keyframe anchors (issue #177). Empty keeps the text-only path
  // bit-identical. The packed-index-0 keyframe (first, or a lone last) sets
  // the canvas aspect via ResolveKeyframeParameters, with the preset as the
  // size budget; it is then stretched onto that canvas only to absorb the
  // rounding, and a follower is cover-cropped (the released index rule).
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  // Ref2VA image references (up to 9, in packed order).
  std::vector<std::filesystem::path> reference_images;
  // Ref2VA video references (up to 3, in packed order).
  std::vector<std::filesystem::path> reference_videos;
  // When true, FL2VA keyframes cover-crop onto the requested canvas rather
  // than overriding the video aspect ratio via ResolveKeyframeParameters.
  bool lock_canvas_to_preset{false};
  // Optional directory for stage/step checkpoints and resume.
  std::filesystem::path checkpoint_directory;
  bool resume_from_checkpoint{false};
  std::vector<GenerationLora> loras;
  std::filesystem::path input_video_path;
  std::filesystem::path decode_latents_directory;
  std::filesystem::path face_detector_model;
  std::filesystem::path face_embedder_model;
};

struct FaceRefineTelemetry {
  double total_ms{0.0};
  double track_ms{0.0};
  double resize_up_ms{0.0};
  double vae_enc_ms{0.0};
  double prompt_ms{0.0};
  double dit_setup_ms{0.0};
  double dit_denoise_ms{0.0};
  double vae_dec_ms{0.0};
  double blend_ms{0.0};
  int tracks_total{0};
  int tracks_skipped_closeup{0};
  int chunks_processed{0};
  int refine_size{0};
  int refine_steps{0};
};

struct GenerationTelemetry {
  double inventory_ms{0.0};
  double tokenizer_ms{0.0};
  double prompt_ms{0.0};
  double denoiser_ms{0.0};
  double video_vae_ms{0.0};
  double face_refine_ms{0.0};
  FaceRefineTelemetry face_refine;
  double first_preview_ms{0.0};
  double audio_vae_ms{0.0};
  double media_ms{0.0};
  double total_ms{0.0};
  std::size_t prompt_tokens{0};
  // The canvas actually generated: the preset's, or the one a geometry-anchor
  // keyframe resolved (ResolveKeyframeParameters).
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  InspectionTelemetry inventory;
  PromptEncoderTelemetry prompt_encoder;
  DenoiserTelemetry denoiser;
  VideoVaeTelemetry video_vae;
  AudioVaeTelemetry audio_vae;
  MediaMuxTelemetry media;
};

using GenerationProgress = void (*)(std::string_view phase, int completed,
                                    int total, void* opaque);

[[nodiscard]] bool GenerateTextVideo(const GenerationRequest& request,
                                     const CancellationToken* cancellation,
                                     GenerationProgress progress,
                                     void* progress_opaque,
                                     GenerationTelemetry* telemetry,
                                     std::string* error = nullptr);

struct AudioSplicePiece {
  AudioWaveform waveform;
  int overlap_with_prev_samples{0};
};

void SpliceAudioWaveforms(std::span<const AudioSplicePiece> pieces,
                          AudioWaveform* out);

[[nodiscard]] std::vector<std::string> ResolveSegmentPrompts(
    std::string_view full_prompt,
    std::span<const std::string> explicit_segment_prompts,
    std::span<const int> segment_frames, int overlap_pixel_frames);

[[nodiscard]] std::string GenerationTelemetryJson(
    const GenerationTelemetry& telemetry);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_
