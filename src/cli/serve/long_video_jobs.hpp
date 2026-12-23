#ifndef GUFO_SERVER_LONG_VIDEO_JOBS_HPP_
#define GUFO_SERVER_LONG_VIDEO_JOBS_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/video.hpp"

namespace gufo::server {

enum class LongVideoJobStatus : std::uint8_t {
  kQueued,
  kInProgress,
  kPaused,
  kCompleted,
  kFailed,
  kCancelled,
};

[[nodiscard]] std::string_view ToString(LongVideoJobStatus status) noexcept;

enum class LongVideoJobResult : std::uint8_t {
  kOk,
  kInvalid,
  kQueueFull,
  kNotFound,
  kNotReady,
  kExpired,
  kIoError,
};

struct LongVideoSegmentInput {
  std::string prompt;
  std::string negative_prompt;
  std::string seconds;
  int frames{0};
  std::optional<std::uint64_t> seed;
  bool cut_transition{false};
  std::vector<std::uint8_t> first_frame_bytes;
  std::vector<std::uint8_t> last_frame_bytes;
  // Additional per-segment image references (separate from audio references).
  std::vector<std::vector<std::uint8_t>> reference_image_bytes;
  // Additional per-segment audio references (separate from image references).
  std::vector<std::vector<std::uint8_t>> reference_audio_bytes;
};

struct LongVideoAceMusicInput {
  bool enabled{false};
  std::string lyrics;
  std::string caption;
  std::string language;
  std::uint32_t seed{42};
};

struct LongVideoJobRequest {
  std::string model{"minimax-h3"};
  std::string negative_prompt;
  std::string size{"512x512"};
  ext::VideoParameters parameters;
  std::uint64_t seed{42};
  bool lock_canvas_to_preset{false};
  std::vector<ext::VideoLora> loras;
  // Shared start/end keyframes.
  std::vector<std::uint8_t> first_frame_bytes;
  std::vector<std::uint8_t> last_frame_bytes;
  // Shared image references (separate from audio references).
  std::vector<std::vector<std::uint8_t>> reference_image_bytes;
  // Shared audio references (separate from image references).
  std::vector<std::vector<std::uint8_t>> reference_audio_bytes;
  // Ordered segment definitions (total duration up to 600 s / 10 minutes).
  std::vector<LongVideoSegmentInput> segments;
  // Native H3 continuous audio across segments (optional, ON by default).
  bool audio_continuation{true};
  // Overlap frames aligned to 17-frame cadence (0, 17, or 34).
  int overlap_frames{17};
  // ACE-Music V1 Flash audio replacement (optional, OFF by default).
  LongVideoAceMusicInput ace_music;
  // Optional pre-generated driving audio bytes for lip-sync replacement.
  std::vector<std::uint8_t> driving_audio_bytes;
  bool pin_driven_audio_clean{false};
};

struct LongVideoJobSnapshot {
  std::string id;
  LongVideoJobStatus status{LongVideoJobStatus::kQueued};
  int progress{0};
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  std::int64_t expires_at{0};
  std::string model;
  std::string size;
  int segment_count{0};
  int total_frames{0};
  double total_seconds{0.0};
  bool audio_continuation{true};
  bool ace_music_enabled{false};
  bool driving_audio_enabled{false};
  std::string checkpoint_stage;
  int checkpoint_step{0};
  int checkpoint_total{0};
  std::string error_code;
  std::string error_message;
};

struct LongVideoJobContent {
  std::filesystem::path path;
  std::string media_type;
  std::uint64_t bytes{0};
};

struct LongVideoJobServiceOptions {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path storage_root;
  std::filesystem::path music_model_root;
  std::size_t queue_capacity{1};
  std::chrono::seconds artifact_ttl{std::chrono::hours(1)};
  std::vector<std::string> model_aliases;
  std::vector<std::pair<std::string, std::filesystem::path>> lora_files;
  std::vector<ext::VideoLora> default_loras;
  bool validate_model_inventory{true};
  std::shared_ptr<std::mutex> gpu_mutex;
  std::function<std::string()> id_factory;
  std::function<std::int64_t()> now;
  std::function<bool(const ext::LongVideoRequest&,
                     const ext::CancellationCheck&, ext::VideoProgress, void*,
                     ext::VideoTelemetry*, std::string*)>
      runner;
};

struct LongVideoJobCreateResult {
  LongVideoJobResult result{LongVideoJobResult::kInvalid};
  std::optional<LongVideoJobSnapshot> job;
  std::string error;
};

struct LongVideoJobLookupResult {
  LongVideoJobResult result{LongVideoJobResult::kNotFound};
  std::optional<LongVideoJobSnapshot> job;
  std::string error;
};

struct LongVideoJobContentResult {
  LongVideoJobResult result{LongVideoJobResult::kNotFound};
  std::optional<LongVideoJobContent> content;
  std::string error;
};

class LongVideoJobService {
public:
  explicit LongVideoJobService(LongVideoJobServiceOptions options);
  ~LongVideoJobService();

  LongVideoJobService(const LongVideoJobService&) = delete;
  LongVideoJobService& operator=(const LongVideoJobService&) = delete;
  LongVideoJobService(LongVideoJobService&&) = delete;
  LongVideoJobService& operator=(LongVideoJobService&&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] std::string initialization_error() const;
  [[nodiscard]] std::string provider_id() const;
  [[nodiscard]] bool ace_music_available() const noexcept;
  [[nodiscard]] bool serves_model(std::string_view name) const;
  [[nodiscard]] std::string normalize_model(std::string_view name) const;
  [[nodiscard]] const std::vector<ext::VideoLora>& default_loras() const;
  [[nodiscard]] std::optional<std::filesystem::path> FindLora(
      std::string_view name) const;

  [[nodiscard]] LongVideoJobCreateResult Create(
      const LongVideoJobRequest& request);
  [[nodiscard]] LongVideoJobLookupResult Get(std::string_view id);
  [[nodiscard]] LongVideoJobContentResult Content(std::string_view id);
  [[nodiscard]] LongVideoJobLookupResult Pause(std::string_view id);
  [[nodiscard]] LongVideoJobLookupResult Resume(std::string_view id);
  [[nodiscard]] LongVideoJobLookupResult Delete(std::string_view id);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_LONG_VIDEO_JOBS_HPP_
