#ifndef GUFO_SERVER_VIDEO_JOBS_HPP_
#define GUFO_SERVER_VIDEO_JOBS_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/video.hpp"

namespace gufo::server {

enum class VideoJobStatus : std::uint8_t {
  kQueued,
  kInProgress,
  kPaused,
  kCompleted,
  kFailed,
  kCancelled,
};

[[nodiscard]] std::string_view ToString(VideoJobStatus status) noexcept;

enum class VideoJobResult : std::uint8_t {
  kOk,
  kInvalid,
  kQueueFull,
  kNotFound,
  kNotReady,
  kExpired,
  kIoError,
};

struct VideoJobRequest {
  std::string model{"minimax-h3"};
  std::string prompt;
  std::string negative_prompt;
  std::string size{"512x512"};
  std::string seconds{"1"};
  std::string output_format{"mp4"};
  ext::VideoParameters parameters;
  std::uint64_t seed{42};
  /// Uploaded keyframe bytes for conditioning (issue #177), already
  /// decoded and validated at admission. Empty selects no anchor. Create()
  /// stages each non-empty vector as `first_frame.img`/`last_frame.img`
  /// INSIDE the job directory so cancellation, DELETE, and TTL expiry sweeps
  /// reclaim the uploaded imagery together with the generated output.
  std::vector<std::uint8_t> first_frame_bytes;
  std::vector<std::uint8_t> last_frame_bytes;
  std::vector<std::vector<std::uint8_t>> reference_image_bytes;
  std::vector<std::vector<std::uint8_t>> reference_video_bytes;
  std::vector<std::vector<std::uint8_t>> reference_audio_bytes;
  bool lock_canvas_to_preset{false};
  std::vector<ext::VideoLora> loras;
  bool save_latents{false};
  bool face_refine_only{false};
  std::string source_job_id;
  std::vector<std::uint8_t> latent_manifest_bytes;
  std::vector<std::uint8_t> latent_video_bytes;
  std::vector<std::uint8_t> latent_audio_bytes;
  std::vector<std::uint8_t> input_video_bytes;
};

struct VideoJobSnapshot {
  std::string id;
  VideoJobStatus status{VideoJobStatus::kQueued};
  int progress{0};
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  std::int64_t expires_at{0};
  std::string model;
  std::string size;
  std::string seconds;
  std::string output_format;
  std::string error_code;
  std::string error_message;
  /// SHA-256 of the staged keyframe bytes, verbatim as uploaded in any
  /// accepted format ("" when absent). Kept in
  /// the persisted snapshot so job provenance survives restart recovery and
  /// is merged into the job's parameters.json report.
  std::string first_frame_sha256;
  std::string last_frame_sha256;
  std::string checkpoint_stage;
  int checkpoint_step{0};
  int checkpoint_total{0};
  bool has_latents{false};
};

struct VideoJobContent {
  std::filesystem::path path;
  std::string media_type;
  std::uint64_t bytes{0};
};

struct VideoJobServiceOptions {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path storage_root;
  std::size_t queue_capacity{1};
  std::chrono::seconds artifact_ttl{std::chrono::hours(1)};
  /// Additional IDs accepted from requests. They behave as the root
  /// `minimax-h3` name; the preset-selecting variants stay fixed (#957).
  std::vector<std::string> model_aliases;
  std::vector<std::pair<std::string, std::filesystem::path>> lora_files;
  std::vector<ext::VideoLora> default_loras;
  bool no_s3_corrector{false};
  std::filesystem::path s3_corrector_path;
  bool validate_model_inventory{true};
  std::function<std::string()> id_factory;
  std::function<std::int64_t()> now;
  std::function<bool(const ext::VideoRequest&, const ext::CancellationCheck&,
                     ext::VideoProgress, void*, ext::VideoTelemetry*,
                     std::string*)>
      runner;
};

struct VideoJobCreateResult {
  VideoJobResult result{VideoJobResult::kInvalid};
  std::optional<VideoJobSnapshot> job;
  std::string error;
};

struct VideoJobLookupResult {
  VideoJobResult result{VideoJobResult::kNotFound};
  std::optional<VideoJobSnapshot> job;
  std::string error;
};

struct VideoJobContentResult {
  VideoJobResult result{VideoJobResult::kNotFound};
  std::optional<VideoJobContent> content;
  std::string error;
};

class VideoJobService {
public:
  explicit VideoJobService(VideoJobServiceOptions options);
  ~VideoJobService();

  VideoJobService(const VideoJobService&) = delete;
  VideoJobService& operator=(const VideoJobService&) = delete;
  VideoJobService(VideoJobService&&) = delete;
  VideoJobService& operator=(VideoJobService&&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] std::string initialization_error() const;
  [[nodiscard]] std::string provider_id() const;
  /// True for a canonical video model name or a configured alias (#957).
  [[nodiscard]] bool serves_model(std::string_view name) const;
  /// The request name as a canonical model: aliases map to the root
  /// provider model name, unknown names are returned unchanged for rejection.
  [[nodiscard]] std::string normalize_model(std::string_view name) const;
  [[nodiscard]] const std::vector<std::string>& model_aliases() const;
  [[nodiscard]] const std::vector<
      std::pair<std::string, std::filesystem::path>>&
  lora_files() const;
  [[nodiscard]] const std::vector<ext::VideoLora>& default_loras() const;
  [[nodiscard]] bool is_sulphur() const noexcept;
  [[nodiscard]] bool s3_corrector_default() const noexcept;
  [[nodiscard]] bool s3_corrector_available() const noexcept;
  [[nodiscard]] bool s3_corrector_disabled_by_cli() const noexcept;
  [[nodiscard]] const std::filesystem::path& s3_corrector_path() const;
  [[nodiscard]] std::optional<std::filesystem::path> FindLora(
      std::string_view name) const;
  [[nodiscard]] VideoJobCreateResult Create(const VideoJobRequest& request);
  [[nodiscard]] VideoJobLookupResult Get(std::string_view id);
  [[nodiscard]] VideoJobContentResult Content(std::string_view id);
  [[nodiscard]] VideoJobContentResult LatentFile(std::string_view id,
                                                 std::string_view filename);
  [[nodiscard]] VideoJobLookupResult Pause(std::string_view id);
  [[nodiscard]] VideoJobLookupResult Resume(std::string_view id);
  [[nodiscard]] VideoJobLookupResult Delete(std::string_view id);
  [[nodiscard]] bool AnalyzeFrames(
      const std::vector<std::vector<std::uint8_t>>& images,
      std::string_view prompt, std::size_t max_new_tokens,
      std::string* output_text, std::string* error);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_VIDEO_JOBS_HPP_
