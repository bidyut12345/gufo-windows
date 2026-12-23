#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::ext {

struct VideoParameters {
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
  float cfg_scale{1.0f};
  bool vae_fp32{false};
  bool ref_token_upscale{true};
  int ref_min_long_edge{768};
  int ref_max_vision_tokens{4096};
  bool disable_teacache{false};
  bool dense_attention{false};
  float hf_detail_boost{0.18f};
  float hf_detail_start_ratio{0.70f};
  bool face_refine{false};
  float face_refine_denoise{0.45f};
  int face_refine_steps{6};
  int face_refine_size{384};
  std::optional<bool> s3_corrector;
  std::vector<int> selected_frames;
};

struct VideoLora {
  std::string name;
  std::filesystem::path path;
  float scale{1.0f};
};

struct VideoRequest {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path output_path;
  std::filesystem::path frames_directory;
  std::filesystem::path latents_directory;
  std::string prompt;
  std::string negative_prompt;
  std::uint64_t seed{0};
  VideoParameters parameters;
  /// Optional keyframe conditioning anchors (issue #177). Empty paths select
  /// the text-only path, which must stay bit-identical. When set, the file is
  /// a PNG/JPEG/WebP image in display orientation, staged by the caller into a
  /// location owned for the request's lifetime (server jobs stage inside the
  /// job directory so expiry sweeps reclaim it). `first_frame_path` anchors the
  /// first generated frame, `last_frame_path` the final frame; both may be
  /// supplied together. With an anchor, `parameters` geometry is a size
  /// budget: a runner may generate at the anchor's aspect ratio within it
  /// and reports the generated canvas in its telemetry. Runners that do not
  /// implement keyframe conditioning MUST report an error rather than
  /// silently ignore these anchors.
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  /// Optional Ref2VA image references (up to 9, in packed order).
  std::vector<std::filesystem::path> reference_images;
  /// Optional Ref2VA video references (up to 3, in packed order).
  std::vector<std::filesystem::path> reference_videos;
  /// Optional Ref2VA standalone audio references (up to 3, in packed order).
  std::vector<std::filesystem::path> reference_audios;
  /// When true, FL2VA keyframes center-crop onto the requested canvas instead
  /// of letting the anchor image override the video aspect ratio.
  bool lock_canvas_to_preset{false};
  /// Optional directory for stage/step checkpoints and resume.
  std::filesystem::path checkpoint_directory;
  bool resume_from_checkpoint{false};
  /// Optional LoRA adapters to merge into matching DiT weights for this run.
  std::vector<VideoLora> loras;
  /// Optional existing MP4 input for post-render face refinement without
  /// re-running primary denoising.
  std::filesystem::path input_video_path;
  /// Optional directory holding saved F32 latents (`video_final.f32`,
  /// `audio_final.f32`, `manifest.json`) for direct VAE re-decoding.
  std::filesystem::path decode_latents_directory;
  /// Optional ONNX models for `--face-refine` detection and embedding match.
  std::filesystem::path face_detector_model;
  std::filesystem::path face_embedder_model;
  std::filesystem::path s3_corrector_path;
};

struct VideoTelemetry {
  double inventory_ms{0.0};
  double tokenizer_ms{0.0};
  double prompt_ms{0.0};
  double denoise_ms{0.0};
  double video_vae_ms{0.0};
  double first_preview_ms{0.0};
  double audio_vae_ms{0.0};
  double media_ms{0.0};
  double total_ms{0.0};
  std::size_t prompt_tokens{0};
  std::string extra_json;
};

struct VideoResult {
  bool success{false};
  VideoTelemetry telemetry;
  std::string error;
};

struct VideoAnalyzeRequest {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::vector<std::filesystem::path> image_paths;
  std::string prompt;
  std::size_t max_new_tokens{512};
};

struct LongVideoSegmentSpec {
  std::string prompt;
  std::string negative_prompt;
  /// Requested output frames for this segment (aligned to provider grid).
  int frames{0};
  std::optional<std::uint64_t> seed;
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  /// Additional per-segment Ref2VA image references (merged after shared).
  std::vector<std::filesystem::path> reference_images;
  /// Additional per-segment Ref2VA audio references (merged after shared).
  std::vector<std::filesystem::path> reference_audios;
  /// When true, do not chain the previous segment's final frame as first_frame.
  bool cut_transition{false};
};

struct LongVideoAceMusicSpec {
  /// Disabled by default. When true, generates continuous music/vocals via
  /// ACE-Music V1 Flash and drives video lip-sync from its audio latents.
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
  VideoParameters parameters;
  /// Optional start keyframe for segment 0 and end keyframe for final segment.
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  /// Shared Ref2VA image references (applied to every segment).
  std::vector<std::filesystem::path> reference_images;
  /// Shared Ref2VA audio references (applied to every segment).
  std::vector<std::filesystem::path> reference_audios;
  bool lock_canvas_to_preset{false};
  std::filesystem::path checkpoint_directory;
  bool resume_from_checkpoint{false};
  std::vector<VideoLora> loras;
  /// Ordered multi-segment specifications (total output duration up to 600 s).
  std::vector<LongVideoSegmentSpec> segments;
  /// Continuity of native H3 audio across segment boundaries (on by default).
  bool audio_continuation{true};
  /// Overlap frame count aligned to 17-frame cadence (0, 17, or 34).
  int overlap_frames{17};
  /// Optional ACE-Music V1 Flash audio replacement (off by default).
  LongVideoAceMusicSpec ace_music;
  /// Optional pre-generated driving audio file for lip-synced video generation.
  std::filesystem::path driving_audio_path;
  /// Pin driven audio cleanly at sigma=0 instead of flow-matching trajectory.
  bool pin_driven_audio_clean{false};
};

using VideoProgress = void (*)(std::string_view phase, int completed, int total,
                               void* opaque);
using CancellationCheck = std::function<bool()>;

/// Abstract capability runner for video generation models.
class VideoRunner {
public:
  virtual ~VideoRunner() = default;

  [[nodiscard]] virtual bool Generate(const VideoRequest& request,
                                      const CancellationCheck& is_cancelled,
                                      VideoProgress progress,
                                      void* progress_opaque,
                                      VideoTelemetry* telemetry,
                                      std::string* error) = 0;

  [[nodiscard]] virtual bool GenerateLongVideo(
      const LongVideoRequest& /*request*/,
      const CancellationCheck& /*is_cancelled*/, VideoProgress /*progress*/,
      void* /*progress_opaque*/, VideoTelemetry* /*telemetry*/,
      std::string* error) {
    if (error != nullptr) {
      *error =
          "long multi-segment video generation is not supported by this "
          "video provider";
    }
    return false;
  }
};

using VideoProbe = bool (*)(std::string_view model_root);
using VideoArtifactResolver = bool (*)(std::string_view model_root,
                                       std::string_view source_manifest,
                                       std::string* error);
using VideoRunnerFactory = std::unique_ptr<VideoRunner> (*)(
    const std::string& model_root, std::string* error);

struct VideoProvider {
  std::string id;
  VideoProbe probe = nullptr;
  VideoArtifactResolver resolve = nullptr;
  VideoRunnerFactory create = nullptr;
  std::optional<VideoParameters> (*resolve_preset)(
      std::string_view name, std::string* error) = nullptr;
  std::optional<int> (*resolve_duration_frames)(std::string_view seconds,
                                                std::string* error) = nullptr;
  bool (*validate_parameters)(const VideoParameters& parameters,
                              std::string* error) = nullptr;
  std::string (*parameters_json)(const VideoParameters& parameters,
                                 std::uint64_t seed,
                                 std::string_view prompt_sha256) = nullptr;
  std::string (*telemetry_json)(const VideoTelemetry& telemetry) = nullptr;
  bool (*analyze_frames)(const VideoAnalyzeRequest& request,
                         const CancellationCheck& is_cancelled,
                         std::string* output_text,
                         std::string* error) = nullptr;
  bool (*is_sulphur)(std::string_view model_root,
                     std::string_view source_manifest) = nullptr;
  std::optional<std::filesystem::path> (*resolve_s3_corrector)(
      std::string_view model_root, std::string_view source_manifest,
      std::string_view explicit_path) = nullptr;
};

void RegisterVideoProvider(VideoProvider provider);
const VideoProvider* FindVideoProvider(std::string_view id);
const VideoProvider* ProbeVideoProvider(std::string_view model_root);

}  // namespace gufo::ext
