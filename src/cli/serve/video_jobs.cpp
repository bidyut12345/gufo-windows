#include "src/cli/serve/video_jobs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <ranges>
#include <sstream>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/ext/video.hpp"

namespace gufo::server {
namespace {

std::string SelectProviderId(const std::filesystem::path& model_root) {
  if (!model_root.empty()) {
    if (const auto* probed = ext::ProbeVideoProvider(model_root.string())) {
      if (!probed->id.empty()) {
        return probed->id;
      }
    }
  }
  return "minimax-h3";
}

std::optional<int> ResolveDurationFrames(std::string_view provider_id,
                                         std::string_view seconds,
                                         std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider && provider->resolve_duration_frames) {
    return provider->resolve_duration_frames(seconds, error);
  }
  return std::nullopt;
}

bool ValidateGenerationParameters(std::string_view provider_id,
                                  const ext::VideoParameters& parameters,
                                  std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider && provider->validate_parameters) {
    return provider->validate_parameters(parameters, error);
  }
  return false;
}

std::string GenerationParametersJson(std::string_view provider_id,
                                     const ext::VideoParameters& parameters,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider && provider->parameters_json) {
    return provider->parameters_json(parameters, seed, prompt_sha256);
  }
  return "{}";
}

std::string GenerationTelemetryJson(std::string_view provider_id,
                                    const ext::VideoTelemetry& telemetry) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider && provider->telemetry_json) {
    return provider->telemetry_json(telemetry);
  }
  return "{}";
}

bool IsKnownVideoModel(std::string_view provider_id, std::string_view model) {
  if (provider_id == "ltx-25") {
    return model == "ltx-2.5" || model == "ltx-2.5-distilled" ||
           model == "ltx-2.5-dev" || model == "ltx-2.5-768p" ||
           model == "ltx-25";
  }
  return model == "minimax-h3" || model == "minimax-h3-exact" ||
         model == "minimax-h3-fast" || model == "minimax-h3-aggressive" ||
         model == "minimax-h3-dev" || model == "minimax-h3-fullres";
}

bool MatchesSulphurName(std::string_view name) {
  std::string lower;
  lower.reserve(name.size());
  for (const unsigned char ch : name) {
    lower.push_back(static_cast<char>(std::tolower(ch)));
  }
  if (lower.find("sulphur") != std::string::npos) {
    return true;
  }
  const auto is_word = [](char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9');
  };
  std::size_t pos = 0;
  while ((pos = lower.find("s3", pos)) != std::string_view::npos) {
    const bool left_ok = pos == 0 || !is_word(lower[pos - 1U]);
    const bool right_ok =
        pos + 2U >= lower.size() || !is_word(lower[pos + 2U]);
    if (left_ok && right_ok) {
      return true;
    }
    pos += 2U;
  }
  return false;
}

bool ModelMatchesPreset(std::string_view provider_id, std::string_view model,
                        std::string_view preset) {
  if (provider_id == "ltx-25") {
    if (model == "ltx-2.5" || model == "ltx-25") {
      return true;
    }
    return (model == "ltx-2.5-distilled" && preset == "distilled-512") ||
           (model == "ltx-2.5-dev" && preset == "dev-512") ||
           (model == "ltx-2.5-768p" && preset == "exact-1344x768");
  }
  if (model == "minimax-h3") {
    return true;
  }
  return (model == "minimax-h3-exact" && preset == "exact-512") ||
         (model == "minimax-h3-fast" && preset == "fast-384") ||
         (model == "minimax-h3-aggressive" && preset == "aggressive-320") ||
         (model == "minimax-h3-dev" && preset == "development-256") ||
         (model == "minimax-h3-fullres" && preset == "exact-1344x768");
}

bool MatchesOutputContract(std::string_view provider_id,
                           const VideoJobRequest& request) {
  const auto& parameters = request.parameters;
  const auto frames = ResolveDurationFrames(provider_id, request.seconds);
  if (!frames || parameters.frames != *frames ||
      !ModelMatchesPreset(provider_id, request.model, parameters.preset)) {
    return false;
  }
  if (request.output_format == "mp4") {
    const std::string expected_size = std::to_string(parameters.output_width) +
                                      "x" +
                                      std::to_string(parameters.output_height);
    if (provider_id == "ltx-25") {
      const bool valid_ltx_preset = parameters.preset == "distilled-512" ||
                                    parameters.preset == "dev-512" ||
                                    parameters.preset == "exact-1344x768" ||
                                    parameters.preset == "fast-384";
      return valid_ltx_preset && request.size == expected_size &&
             parameters.output_width >= 64 && parameters.output_height >= 64 &&
             parameters.mux && parameters.selected_frames.empty();
    }
    const bool custom_exact = request.size == expected_size &&
                              parameters.output_width >= 32 &&
                              parameters.output_height >= 32 &&
                              (parameters.preset == "exact-512" ||
                               parameters.preset == "exact-1344x768");
    const bool preset_512 = request.size == "512x512" &&
                            parameters.output_width == 512 &&
                            parameters.output_height == 512 &&
                            (parameters.preset == "fast-384" ||
                             parameters.preset == "aggressive-320");
    return (custom_exact || preset_512) && parameters.mux &&
           parameters.selected_frames.empty();
  }
  return request.output_format == "ppm" && request.size == "256x256" &&
         parameters.preset == "development-256" &&
         parameters.internal_width == 256 &&
         parameters.internal_height == 256 && parameters.output_width == 256 &&
         parameters.output_height == 256 && !parameters.mux &&
         !parameters.decode_audio && parameters.selected_frames.size() == 1;
}

void WipeString(std::string* value) noexcept {
  if (value == nullptr) {
    return;
  }
  volatile char* const data = value->data();
  for (std::size_t index = 0; index < value->size(); ++index) {
    data[index] = '\0';
  }
  value->clear();
}

std::string RandomVideoId() {
  std::array<unsigned char, 12> bytes{};
  std::random_device random;
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(random());
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "video_";
  id.reserve(6 + bytes.size() * 2U);
  for (const unsigned char byte : bytes) {
    id.push_back(kHex[byte >> 4U]);
    id.push_back(kHex[byte & 0xFU]);
  }
  return id;
}

std::int64_t UnixNow() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

bool IsVideoId(std::string_view id) {
  if (!id.starts_with("video_") || id.size() != 30) {
    return false;
  }
  return std::ranges::all_of(id.substr(6), [](char value) {
    return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
  });
}

bool IsStrictDescendant(const std::filesystem::path& root,
                        const std::filesystem::path& candidate) {
  auto root_iterator = root.begin();
  auto candidate_iterator = candidate.begin();
  for (; root_iterator != root.end() && candidate_iterator != candidate.end();
       ++root_iterator, ++candidate_iterator) {
    if (*root_iterator != *candidate_iterator) {
      return false;
    }
  }
  return root_iterator == root.end() && candidate_iterator != candidate.end();
}

bool IsSafeRegularContent(const std::filesystem::path& storage_root,
                          const std::filesystem::path& candidate,
                          std::uint64_t* bytes = nullptr) {
  std::error_code filesystem_error;
  const std::filesystem::file_status content_status =
      std::filesystem::symlink_status(candidate, filesystem_error);
  if (filesystem_error || std::filesystem::is_symlink(content_status) ||
      !std::filesystem::is_regular_file(content_status)) {
    return false;
  }
  const std::filesystem::path canonical_content =
      std::filesystem::canonical(candidate, filesystem_error);
  if (filesystem_error ||
      !IsStrictDescendant(storage_root, canonical_content)) {
    return false;
  }
  if (bytes != nullptr) {
    *bytes = std::filesystem::file_size(candidate, filesystem_error);
    if (filesystem_error) {
      return false;
    }
  }
  return true;
}

bool IsAllowedLatentFilename(std::string_view name) {
  return name == "manifest.json" || name == "video_final.f32" ||
         name == "audio_final.f32";
}

bool HasValidLatentsDir(const std::filesystem::path& storage_root,
                        const std::filesystem::path& dir) {
  return IsSafeRegularContent(storage_root, dir / "manifest.json") &&
         IsSafeRegularContent(storage_root, dir / "video_final.f32") &&
         IsSafeRegularContent(storage_root, dir / "audio_final.f32");
}

std::uint64_t NextFileNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
}

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  std::error_code filesystem_error;
  std::filesystem::create_directories(path.parent_path(), filesystem_error);
  if (filesystem_error) {
    if (error != nullptr) {
      *error =
          "cannot create video job directory: " + filesystem_error.message();
    }
    return false;
  }
  const std::filesystem::path partial = path.string() + ".gufo-partial-" +
                                        std::to_string(platform::ProcessId()) +
                                        "-" + std::to_string(NextFileNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output.write(contents.data(),
                 static_cast<std::streamsize>(contents.size()));
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      if (error != nullptr) {
        *error = "cannot write video job metadata";
      }
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    if (error != nullptr) {
      *error =
          "cannot publish video job metadata: " + filesystem_error.message();
    }
    return false;
  }
  return true;
}

// Persisted job.json schema. v2 (issue #177) adds an optional "keyframes"
// provenance object; RecoverJobs() still accepts v1 so pre-keyframe completed
// jobs resurrect unchanged.
constexpr std::string_view kVideoJobSchema = "gufo.video-job.v2";
constexpr std::string_view kLegacyVideoJobSchema = "gufo.video-job.v1";
constexpr std::string_view kFirstFrameFileName = "first_frame.img";
constexpr std::string_view kLastFrameFileName = "last_frame.img";

/// Appends the job-directory keyframe provenance block to a JSON object
/// (job.json and the parameters.json report share one shape).
void AddKeyframeProvenance(json::Value& root,
                           const VideoJobSnapshot& snapshot) {
  if (snapshot.first_frame_sha256.empty() &&
      snapshot.last_frame_sha256.empty()) {
    return;
  }
  json::Value keyframes = json::Value::object();
  if (!snapshot.first_frame_sha256.empty()) {
    json::Value first = json::Value::object();
    first["file"] = std::string(kFirstFrameFileName);
    first["sha256"] = snapshot.first_frame_sha256;
    keyframes["first_frame"] = std::move(first);
  }
  if (!snapshot.last_frame_sha256.empty()) {
    json::Value last = json::Value::object();
    last["file"] = std::string(kLastFrameFileName);
    last["sha256"] = snapshot.last_frame_sha256;
    keyframes["last_frame"] = std::move(last);
  }
  root["keyframes"] = std::move(keyframes);
}

/// Provider parameters report with the job's keyframe provenance merged in
/// (issue #177). The integrator's `parameters_json` provider hook stays
/// untouched; unknown provider payloads are passed through unmodified.
std::string ParametersReportJson(std::string_view provider_id,
                                 const ext::VideoParameters& parameters,
                                 std::uint64_t seed,
                                 std::string_view prompt_sha256,
                                 const VideoJobSnapshot& snapshot) {
  const std::string base =
      GenerationParametersJson(provider_id, parameters, seed, prompt_sha256);
  if (snapshot.first_frame_sha256.empty() &&
      snapshot.last_frame_sha256.empty()) {
    return base;
  }
  try {
    json::Value root = json::parse(base);
    if (!root.is_object()) {
      return base;
    }
    AddKeyframeProvenance(root, snapshot);
    return root.dump();
  } catch (const std::exception&) {
    return base;
  }
}

std::string SnapshotJson(const VideoJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["schema"] = std::string(kVideoJobSchema);
  root["id"] = snapshot.id;
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  root["model"] = snapshot.model;
  root["size"] = snapshot.size;
  root["seconds"] = snapshot.seconds;
  root["output_format"] = snapshot.output_format;
  if (!snapshot.checkpoint_stage.empty()) {
    root["checkpoint_stage"] = snapshot.checkpoint_stage;
    root["checkpoint_step"] = snapshot.checkpoint_step;
    root["checkpoint_total"] = snapshot.checkpoint_total;
  }
  if (snapshot.has_latents) {
    root["has_latents"] = true;
  }
  if (!snapshot.error_code.empty()) {
    json::Value error = json::Value::object();
    error["code"] = snapshot.error_code;
    error["message"] = snapshot.error_message;
    root["error"] = std::move(error);
  } else {
    root["error"] = json::Value();
  }
  AddKeyframeProvenance(root, snapshot);
  return root.dump() + "\n";
}

bool ParseSegmentPhase(std::string_view phase, int* seg_index, int* seg_count,
                       std::string_view* subphase) {
  *seg_index = 1;
  *seg_count = 1;
  *subphase = phase;
  if (!phase.starts_with("seg ")) {
    return false;
  }
  const std::string_view rest = phase.substr(4);
  const std::size_t slash = rest.find('/');
  const std::size_t space = rest.find(' ');
  if (slash == std::string_view::npos || space == std::string_view::npos ||
      slash == 0 || space <= slash + 1) {
    return false;
  }
  int k = 0;
  int n = 0;
  const auto [k_end, k_ec] =
      std::from_chars(rest.data(), rest.data() + slash, k);
  const auto [n_end, n_ec] =
      std::from_chars(rest.data() + slash + 1, rest.data() + space, n);
  if (k_ec != std::errc{} || k_end != rest.data() + slash ||
      n_ec != std::errc{} || n_end != rest.data() + space || n <= 1 || k < 1 ||
      k > n) {
    return false;
  }
  *seg_index = k;
  *seg_count = n;
  *subphase = rest.substr(space + 1);
  return true;
}

double ProgressFraction(std::string_view phase, int completed, int total) {
  int seg_index = 1;
  int seg_count = 1;
  std::string_view subphase = phase;
  const bool multi_seg =
      ParseSegmentPhase(phase, &seg_index, &seg_count, &subphase);
  const auto scaled = [completed, total](double begin, double end) {
    if (total <= 0) {
      return begin;
    }
    const int bounded = std::clamp(completed, 0, total);
    return begin + (end - begin) * (static_cast<double>(bounded) /
                                    static_cast<double>(total));
  };
  if (multi_seg) {
    double f = 0.0;
    if (subphase == "prompt" || subphase == "video_ref_vae" ||
        subphase == "audio_ref_vae") {
      f = scaled(0.00, 0.06);
    } else if (subphase == "denoiser") {
      f = scaled(0.06, 0.82);
    } else if (subphase == "video_vae") {
      f = scaled(0.82, 0.94);
    } else if (subphase == "audio_vae") {
      f = scaled(0.94, 1.00);
    } else if (subphase == "face_refine") {
      f = scaled(0.96, 1.00);
    }
    return 0.02 + 0.95 * (static_cast<double>(seg_index - 1) + f) /
                      static_cast<double>(seg_count);
  }
  if (subphase == "inventory") {
    return scaled(0.01, 0.03);
  }
  if (subphase == "prompt" || subphase == "video_ref_vae" ||
      subphase == "audio_ref_vae") {
    return scaled(0.03, 0.10);
  }
  if (subphase == "denoiser") {
    return scaled(0.10, 0.80);
  }
  if (subphase == "video_vae") {
    return scaled(0.80, 0.90);
  }
  if (subphase == "audio_vae") {
    return scaled(0.90, 0.97);
  }
  if (subphase == "face_refine") {
    return scaled(0.97, 0.985);
  }
  if (subphase == "media" || subphase == "latents") {
    return scaled(0.97, 0.99);
  }
  if (subphase == "media_decode" || subphase == "vae_encode" ||
      subphase == "upscaling" || subphase == "vae_decode" ||
      subphase == "media_encode" || subphase == "completed") {
    return scaled(0.0, 1.0);
  }
  return 0.01;
}

std::string FormatDuration(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0.0) {
    return "--";
  }
  if (seconds < 60.0) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << seconds << 's';
    return out.str();
  }
  const long long total_sec = static_cast<long long>(std::llround(seconds));
  const long long hours = total_sec / 3600;
  const long long mins = (total_sec % 3600) / 60;
  const long long secs = total_sec % 60;
  std::ostringstream out;
  if (hours > 0) {
    out << hours << 'h' << std::setw(2) << std::setfill('0') << mins << 'm'
        << std::setw(2) << std::setfill('0') << secs << 's';
  } else {
    out << mins << 'm' << std::setw(2) << std::setfill('0') << secs << 's';
  }
  return out.str();
}

std::string FormatPercent1(double pct) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(1) << std::clamp(pct, 0.0, 100.0)
      << '%';
  return out.str();
}

}  // namespace

std::string_view ToString(VideoJobStatus status) noexcept {
  switch (status) {
    case VideoJobStatus::kQueued:
      return "queued";
    case VideoJobStatus::kInProgress:
      return "in_progress";
    case VideoJobStatus::kPaused:
      return "paused";
    case VideoJobStatus::kCompleted:
      return "completed";
    case VideoJobStatus::kFailed:
      return "failed";
    case VideoJobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

struct VideoJobService::Impl {
  struct Job {
    VideoJobSnapshot snapshot;
    VideoJobRequest request;
    std::filesystem::path directory;
    /// Staged keyframe anchors inside `directory` (issue #177); empty when
    /// the job is text-only. They ride the directory's lifetime so DELETE,
    /// cancellation, and TTL expiry reclaim uploaded imagery with the output.
    std::filesystem::path first_frame_path;
    std::filesystem::path last_frame_path;
    std::vector<std::filesystem::path> reference_image_paths;
    std::vector<std::filesystem::path> reference_video_paths;
    std::vector<std::filesystem::path> reference_audio_paths;
    std::filesystem::path decode_latents_directory;
    std::filesystem::path input_video_path;
    std::filesystem::path content_path;
    std::string media_type;
    std::atomic<bool> cancelled{false};
    bool pause_requested{false};
    bool resume_from_checkpoint{false};
    bool deleted{false};
    std::string logged_phase;
    int logged_bucket{-1};
    std::chrono::steady_clock::time_point started_at{};
    std::chrono::steady_clock::time_point last_step_at{};
    double progress_frac{0.0};
  };

  explicit Impl(VideoJobServiceOptions supplied)
      : options(std::move(supplied)),
        provider_id(SelectProviderId(options.model_root)) {
    if (!options.id_factory) {
      options.id_factory = RandomVideoId;
    }
    if (!options.now) {
      options.now = UnixNow;
    }
    if (!options.runner) {
      const auto* provider = ext::FindVideoProvider(provider_id);
      if (provider && provider->create) {
        std::string create_err;
        auto video_runner =
            provider->create(options.model_root.string(), &create_err);
        if (video_runner) {
          std::shared_ptr<ext::VideoRunner> shared_runner =
              std::move(video_runner);
          options.runner = [shared_runner](const ext::VideoRequest& req,
                                           const ext::CancellationCheck& check,
                                           ext::VideoProgress progress,
                                           void* progress_opaque,
                                           ext::VideoTelemetry* telem,
                                           std::string* err) {
            return shared_runner->Generate(req, check, progress,
                                           progress_opaque, telem, err);
          };
        }
      }
    }
    if (options.model_root.empty() ||
        (provider_id == "minimax-h3" && options.source_manifest.empty()) ||
        options.storage_root.empty() || options.queue_capacity == 0 ||
        options.artifact_ttl <= std::chrono::seconds::zero()) {
      initialization_error = "invalid video job configuration";
      return;
    }
#if !defined(ENGINE_ENABLE_HIP)
    if (options.validate_model_inventory) {
      initialization_error =
          "video serving requires a ROCm HIP-enabled build; no CPU "
          "inference fallback is provided";
      return;
    }
#endif
    if (options.validate_model_inventory) {
      const auto* provider = ext::FindVideoProvider(provider_id);
      std::string resolve_error;
      if (provider == nullptr ||
          (provider->resolve &&
           !provider->resolve(options.model_root.string(),
                              options.source_manifest.string(),
                              &resolve_error))) {
        initialization_error = resolve_error.empty()
                                   ? "video model not resolved"
                                   : std::move(resolve_error);
        return;
      }
    }
    {
      const auto* provider = ext::FindVideoProvider(provider_id);
      is_sulphur =
          (provider != nullptr && provider->is_sulphur != nullptr &&
           provider->is_sulphur(options.model_root.string(),
                                options.source_manifest.string())) ||
          MatchesSulphurName(options.model_root.filename().string()) ||
          MatchesSulphurName(options.source_manifest.filename().string()) ||
          std::any_of(options.model_aliases.begin(), options.model_aliases.end(),
                      [](const std::string& alias) {
                        return MatchesSulphurName(alias);
                      });
      std::error_code ec;
      if (provider != nullptr && provider->resolve_s3_corrector != nullptr) {
        if (auto resolved = provider->resolve_s3_corrector(
                options.model_root.string(), options.source_manifest.string(),
                options.s3_corrector_path.string());
            resolved.has_value()) {
          s3_corrector_available = true;
          resolved_s3_corrector_path = std::move(*resolved);
        }
      } else if (!options.s3_corrector_path.empty() &&
                 std::filesystem::is_regular_file(options.s3_corrector_path,
                                                  ec)) {
        s3_corrector_available = true;
        resolved_s3_corrector_path = options.s3_corrector_path;
      }
      s3_corrector_disabled_by_cli = options.no_s3_corrector;
      s3_corrector_default =
          !options.no_s3_corrector &&
          (is_sulphur || !options.s3_corrector_path.empty());
      if (options.validate_model_inventory && !options.no_s3_corrector &&
          !options.s3_corrector_path.empty() && !s3_corrector_available) {
        initialization_error =
            "specified --s3-corrector file was not found: " +
            options.s3_corrector_path.string();
        return;
      }
    }
    std::error_code filesystem_error;
    std::filesystem::create_directories(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot create video job storage: " + filesystem_error.message();
      return;
    }
    canonical_storage_root =
        std::filesystem::canonical(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot resolve video job storage: " + filesystem_error.message();
      return;
    }
    options.storage_root = canonical_storage_root;
    RecoverJobs();
    if (!initialization_error.empty()) {
      return;
    }
    worker = std::jthread([this](const std::stop_token& stop) { Run(stop); });
    ready = true;
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  ~Impl() {
    if (worker.joinable()) {
      worker.request_stop();
      {
        const std::lock_guard<std::mutex> lock(mutex);
        if (active != nullptr) {
          active->cancelled.store(true, std::memory_order_relaxed);
        }
        for (const auto& job : queue) {
          job->cancelled.store(true, std::memory_order_relaxed);
          WipeString(&job->request.prompt);
        }
      }
      condition.notify_all();
      worker.join();
    }
  }

  VideoJobSnapshot Snapshot(const Job& job) const { return job.snapshot; }

  bool Persist(const VideoJobSnapshot& snapshot, std::string* error = nullptr) {
    return WriteAtomic(options.storage_root / snapshot.id / "job.json",
                       SnapshotJson(snapshot), error);
  }

  void RecoverJobs() {
    std::error_code filesystem_error;
    const std::int64_t now_value = options.now();
    for (const auto& entry : std::filesystem::directory_iterator(
             options.storage_root, filesystem_error)) {
      if (filesystem_error) {
        initialization_error =
            "cannot inspect video job storage: " + filesystem_error.message();
        return;
      }
      const std::filesystem::file_status entry_status =
          entry.symlink_status(filesystem_error);
      if (filesystem_error) {
        initialization_error =
            "cannot inspect video job entry: " + filesystem_error.message();
        return;
      }
      const std::string directory_id = entry.path().filename().string();
      if (std::filesystem::is_symlink(entry_status) ||
          !std::filesystem::is_directory(entry_status) ||
          !IsVideoId(directory_id)) {
        continue;
      }
      for (const auto& child : std::filesystem::directory_iterator(
               entry.path(), filesystem_error)) {
        if (filesystem_error) {
          break;
        }
        if (child.path().filename().string().find(".gufo-partial-") !=
            std::string::npos) {
          std::filesystem::remove_all(child.path(), filesystem_error);
          filesystem_error.clear();
        }
      }
      const std::filesystem::path metadata = entry.path() / "job.json";
      std::ifstream input(metadata, std::ios::binary);
      const std::string text((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
      if (text.empty()) {
        std::filesystem::remove_all(entry.path(), filesystem_error);
        filesystem_error.clear();
        continue;
      }
      try {
        const json::Value value = json::parse(text);
        auto job = std::make_shared<Job>();
        job->snapshot.id = value.member_str("id");
        job->snapshot.model = value.member_str("model");
        job->snapshot.size = value.member_str("size");
        job->snapshot.seconds = value.member_str("seconds");
        job->snapshot.output_format = value.member_str("output_format");
        const double progress = value.member_double("progress", -1);
        const double created_at = value.member_double("created_at", -1);
        const double completed_at = value.member_double("completed_at", -1);
        const double expires_at = value.member_double("expires_at", -1);
        job->directory = entry.path();
        const bool valid_output =
            (job->snapshot.output_format == "mp4" &&
             job->snapshot.size.find('x') != std::string::npos) ||
            (job->snapshot.output_format == "ppm" &&
             job->snapshot.size == "256x256");
        const bool valid_numbers =
            std::isfinite(progress) && std::floor(progress) == progress &&
            progress == 100.0 && std::isfinite(created_at) &&
            std::floor(created_at) == created_at && created_at > 0.0 &&
            created_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max()) &&
            std::isfinite(completed_at) &&
            std::floor(completed_at) == completed_at &&
            completed_at >= created_at &&
            completed_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max()) &&
            std::isfinite(expires_at) && std::floor(expires_at) == expires_at &&
            expires_at > completed_at &&
            expires_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max());
        const std::string schema = value.member_str("schema");
        // Accept v1 (pre-keyframe) and v2 (issue #177 provenance) snapshots.
        if ((schema != std::string(kVideoJobSchema) &&
             schema != std::string(kLegacyVideoJobSchema)) ||
            !IsVideoId(job->snapshot.id) || job->snapshot.id != directory_id ||
            !IsKnownVideoModel(provider_id, job->snapshot.model) ||
            !ResolveDurationFrames(provider_id, job->snapshot.seconds) ||
            !valid_output || !valid_numbers ||
            expires_at <= static_cast<double>(now_value) ||
            value.member_str("status") != "completed") {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.progress = static_cast<int>(progress);
        job->snapshot.created_at = static_cast<std::int64_t>(created_at);
        job->snapshot.completed_at = static_cast<std::int64_t>(completed_at);
        job->snapshot.expires_at = static_cast<std::int64_t>(expires_at);
        // Optional v2 keyframe provenance; v1 documents simply carry none.
        if (const json::Value* keyframes = value.find("keyframes");
            keyframes != nullptr && keyframes->is_object()) {
          if (const json::Value* first = keyframes->find("first_frame");
              first != nullptr && first->is_object()) {
            job->snapshot.first_frame_sha256 = first->member_str("sha256");
          }
          if (const json::Value* last = keyframes->find("last_frame");
              last != nullptr && last->is_object()) {
            job->snapshot.last_frame_sha256 = last->member_str("sha256");
          }
        }
        if (job->snapshot.output_format == "mp4") {
          job->content_path = entry.path() / "output.mp4";
          job->media_type = "video/mp4";
        } else {
          job->content_path = entry.path() / "output.ppm";
          job->media_type = "image/x-portable-pixmap";
        }
        if (!IsSafeRegularContent(canonical_storage_root, job->content_path)) {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.has_latents = HasValidLatentsDir(
            canonical_storage_root, entry.path() / "latents");
        job->snapshot.status = VideoJobStatus::kCompleted;
        jobs.emplace(job->snapshot.id, std::move(job));
      } catch (...) {
        std::filesystem::remove_all(entry.path(), filesystem_error);
        filesystem_error.clear();
      }
    }
  }

  void SweepExpiredLocked() {
    const std::int64_t now_value = options.now();
    for (auto iterator = jobs.begin(); iterator != jobs.end();) {
      const auto& job = iterator->second;
      if (job->snapshot.expires_at > 0 &&
          job->snapshot.expires_at <= now_value &&
          job->snapshot.status != VideoJobStatus::kInProgress &&
          job->snapshot.status != VideoJobStatus::kQueued) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
        iterator = jobs.erase(iterator);
      } else {
        ++iterator;
      }
    }
  }

  void UpdateProgress(const std::shared_ptr<Job>& job, std::string_view phase,
                      int completed, int total) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (job->deleted || job->snapshot.status != VideoJobStatus::kInProgress) {
      return;
    }
    job->snapshot.checkpoint_stage = std::string(phase);
    job->snapshot.checkpoint_step = completed;
    job->snapshot.checkpoint_total = total;
    job->progress_frac = std::max(
        job->progress_frac,
        std::clamp(ProgressFraction(phase, completed, total), 0.01, 0.99));
    job->snapshot.progress = std::max(
        job->snapshot.progress,
        std::clamp(static_cast<int>(std::lround(job->progress_frac * 100.0)), 1,
                   99));

    int seg_index = 1;
    int seg_count = 1;
    std::string_view subphase = phase;
    const bool multi_seg =
        ParseSegmentPhase(phase, &seg_index, &seg_count, &subphase);
    if (job->logged_phase != phase) {
      job->logged_bucket = -1;
      job->last_step_at = {};
    }
    const bool is_denoiser = (subphase == "denoiser" || subphase == "upscaling");
    const int step_marker =
        is_denoiser
            ? completed
            : (total > 0 ? static_cast<int>(10LL * completed / total) : 0);
    if (job->logged_phase != phase || step_marker > job->logged_bucket) {
      const auto now = std::chrono::steady_clock::now();
      std::string step_tag;
      if (is_denoiser) {
        if (completed > 0 && job->last_step_at.time_since_epoch().count() > 0) {
          const double step_sec =
              std::chrono::duration<double>(now - job->last_step_at).count();
          step_tag = " step=" + FormatDuration(step_sec);
          if (step_sec < 2.0) {
            step_tag += " cached=1";
          }
        }
        job->last_step_at = now;
      }
      job->logged_phase = std::string(phase);
      job->logged_bucket = step_marker;
      const double elapsed_sec =
          job->started_at.time_since_epoch().count() > 0
              ? std::chrono::duration<double>(now - job->started_at).count()
              : 0.0;
      const double done_pct = job->progress_frac * 100.0;
      const double rem_pct = std::max(0.0, 100.0 - done_pct);
      const std::string eta_str =
          (job->progress_frac >= 0.015 && elapsed_sec >= 0.5)
              ? FormatDuration(elapsed_sec * (1.0 - job->progress_frac) /
                               job->progress_frac)
              : "--";
      std::string seg_tag;
      if (multi_seg) {
        seg_tag = " seg=" + std::to_string(seg_index) + "/" +
                  std::to_string(seg_count);
      }
      Logger::Info("video", "job=" + job->snapshot.id + " event=progress" +
                                seg_tag + " phase=" + std::string(subphase) +
                                " completed=" + std::to_string(completed) +
                                " total=" + std::to_string(total) +
                                " done=" + FormatPercent1(done_pct) +
                                " remaining=" + FormatPercent1(rem_pct) +
                                " elapsed=" + FormatDuration(elapsed_sec) +
                                " eta=" + eta_str + step_tag + " " +
                                Logger::MemoryStatus());
    }
  }

  struct ProgressContext {
    Impl* service{nullptr};
    std::shared_ptr<Job> job;
  };

  static void Progress(std::string_view phase, int completed, int total,
                       void* opaque) {
    auto* context = static_cast<ProgressContext*>(opaque);
    if (context != nullptr && context->service != nullptr) {
      context->service->UpdateProgress(context->job, phase, completed, total);
    }
  }

  void Run(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      std::shared_ptr<Job> job;
      bool started = true;
      {
        std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock,
                       [&] { return stop.stop_requested() || !queue.empty(); });
        if (stop.stop_requested()) {
          break;
        }
        job = queue.front();
        queue.pop_front();
        if (job->deleted) {
          continue;
        }
        active = job;
        job->snapshot.status = VideoJobStatus::kInProgress;
        job->snapshot.progress = 1;
        std::string persist_error;
        if (!Persist(job->snapshot, &persist_error)) {
          active.reset();
          WipeString(&job->request.prompt);
          job->snapshot.status = VideoJobStatus::kFailed;
          job->snapshot.completed_at = options.now();
          job->snapshot.expires_at =
              job->snapshot.completed_at + options.artifact_ttl.count();
          job->snapshot.error_code = "storage_error";
          job->snapshot.error_message = "cannot persist video job transition";
          (void)Persist(job->snapshot);
          started = false;
        }
      }
      if (!started) {
        condition.notify_all();
        continue;
      }

      const auto start_time = std::chrono::steady_clock::now();
      {
        const std::lock_guard<std::mutex> lock(mutex);
        job->started_at = start_time;
        job->progress_frac = 0.01;
        job->logged_phase.clear();
        job->logged_bucket = -1;
      }
      Logger::Info(
          "video",
          "job=" + job->snapshot.id + " event=started preset=" +
              job->request.parameters.preset + " size=" + job->request.size +
              " frames=" + std::to_string(job->request.parameters.frames) +
              " steps=" + std::to_string(job->request.parameters.evaluations) +
              " seed=" + std::to_string(job->request.seed) + " " +
              Logger::MemoryStatus());
      std::filesystem::path latents_dir;
      if (job->request.save_latents && !job->request.face_refine_only &&
          job->request.output_format == "mp4") {
        const std::filesystem::path candidate = job->directory / "latents";
        std::error_code fs_err;
        if (!std::filesystem::exists(candidate, fs_err)) {
          latents_dir = candidate;
        }
      }
      ext::VideoRequest generation{
          .model_root = options.model_root,
          .source_manifest = options.source_manifest,
          .output_path = job->directory / "output.mp4",
          .frames_directory = job->request.output_format == "ppm"
                                  ? job->directory / "frames"
                                  : std::filesystem::path(),
          .latents_directory = std::move(latents_dir),
          .prompt = {},
          .negative_prompt = {},
          .seed = job->request.seed,
          .parameters = job->request.parameters,
          .first_frame_path = job->first_frame_path,
          .last_frame_path = job->last_frame_path,
          .reference_images = job->reference_image_paths,
          .reference_videos = job->reference_video_paths,
          .reference_audios = job->reference_audio_paths,
          .lock_canvas_to_preset = job->request.lock_canvas_to_preset,
          .checkpoint_directory = job->request.face_refine_only
                                      ? std::filesystem::path()
                                      : (job->directory / "checkpoint"),
          .resume_from_checkpoint = job->resume_from_checkpoint,
          .loras = job->request.loras,
          .input_video_path = job->input_video_path,
          .decode_latents_directory = job->decode_latents_directory,
          .s3_corrector_path = job->request.face_refine_only
                                   ? std::filesystem::path()
                                   : resolved_s3_corrector_path,
      };
      if (!generation.parameters.s3_corrector.has_value()) {
        generation.parameters.s3_corrector = s3_corrector_default;
      }
      if (generation.s3_corrector_path.empty() &&
          !job->request.face_refine_only) {
        generation.s3_corrector_path = options.s3_corrector_path;
      }
      {
        // Delete can clear a queued/active prompt concurrently with admission.
        const std::lock_guard<std::mutex> lock(mutex);
        generation.prompt = job->request.prompt;
        generation.negative_prompt = job->request.negative_prompt;
      }
      const std::string prompt_hash =
          crypto::Sha256Hex(std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(generation.prompt.data()),
              generation.prompt.size()));
      std::string metadata_error;
      if (!WriteAtomic(
              job->directory / "parameters.json",
              GenerationParametersJson(provider_id, job->request.parameters,
                                       job->request.seed, prompt_hash),
              &metadata_error)) {
        WipeString(&generation.prompt);
        WipeString(&generation.negative_prompt);
        const std::lock_guard<std::mutex> lock(mutex);
        active.reset();
        job->snapshot.status = VideoJobStatus::kFailed;
        job->snapshot.completed_at = options.now();
        job->snapshot.expires_at =
            job->snapshot.completed_at + options.artifact_ttl.count();
        job->snapshot.error_code = "storage_error";
        job->snapshot.error_message = "cannot persist video job parameters";
        (void)Persist(job->snapshot);
        condition.notify_all();
        continue;
      }
      ProgressContext progress{this, job};
      ext::VideoTelemetry telemetry;
      std::string error;
      bool success = false;
      try {
        success = options.runner(
            generation,
            [&] { return job->cancelled.load(std::memory_order_relaxed); },
            Progress, &progress, &telemetry, &error);
      } catch (const std::exception& exception) {
        error = exception.what();
      } catch (...) {
        error = "video generation backend failed unexpectedly";
      }
      WipeString(&generation.prompt);
      WipeString(&generation.negative_prompt);
      if (!success && !job->cancelled.load(std::memory_order_relaxed)) {
        Logger::Error("video", "job=" + job->snapshot.id +
                                   " event=backend_failed detail=" + error);
      }

      std::filesystem::path content_path;
      std::string media_type;
      bool output_ready =
          success && !job->cancelled.load(std::memory_order_relaxed);
      if (output_ready && job->request.output_format == "mp4") {
        content_path = job->directory / "output.mp4";
        media_type = "video/mp4";
      } else if (output_ready) {
        std::ostringstream filename;
        filename << "frame-" << std::setw(4) << std::setfill('0')
                 << job->request.parameters.selected_frames.front() << ".ppm";
        const std::filesystem::path generated =
            job->directory / "frames" / filename.str();
        content_path = job->directory / "output.ppm";
        std::error_code rename_error;
        std::filesystem::rename(generated, content_path, rename_error);
        if (!rename_error) {
          std::filesystem::remove_all(job->directory / "frames", rename_error);
        } else {
          output_ready = false;
        }
        media_type = "image/x-portable-pixmap";
      }
      if (output_ready) {
        output_ready =
            IsSafeRegularContent(canonical_storage_root, content_path);
      }
      bool storage_failure = false;
      if (output_ready) {
        std::string telemetry_error;
        if (!WriteAtomic(job->directory / "telemetry.json",
                         GenerationTelemetryJson(provider_id, telemetry),
                         &telemetry_error)) {
          output_ready = false;
          storage_failure = true;
        }
      }

      VideoJobSnapshot snapshot;
      bool deleted = false;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        active.reset();
        deleted = job->deleted;
        if (!deleted) {
          const std::int64_t completed_at = options.now();
          snapshot = job->snapshot;
          snapshot.completed_at = completed_at;
          snapshot.expires_at = completed_at + options.artifact_ttl.count();
          if (output_ready) {
            snapshot.status = VideoJobStatus::kCompleted;
            snapshot.progress = 100;
            snapshot.error_code.clear();
            snapshot.error_message.clear();
            WipeString(&job->request.prompt);
          } else if (job->pause_requested) {
            snapshot.status = VideoJobStatus::kPaused;
            snapshot.completed_at = 0;
            snapshot.expires_at = 0;
            snapshot.error_code.clear();
            snapshot.error_message.clear();
          } else if (job->cancelled.load(std::memory_order_relaxed)) {
            snapshot.status = VideoJobStatus::kCancelled;
            snapshot.error_code = "cancelled";
            snapshot.error_message = "video generation was cancelled";
            WipeString(&job->request.prompt);
          } else if (storage_failure) {
            snapshot.status = VideoJobStatus::kFailed;
            snapshot.error_code = "storage_error";
            snapshot.error_message = "cannot persist video job telemetry";
            WipeString(&job->request.prompt);
          } else {
            snapshot.status = VideoJobStatus::kFailed;
            snapshot.error_code = "generation_failed";
            snapshot.error_message =
                error.empty() ? "video generation failed" : error;
            WipeString(&job->request.prompt);
          }
          std::string persist_error;
          if (!Persist(snapshot, &persist_error)) {
            snapshot.status = VideoJobStatus::kFailed;
            snapshot.progress = std::min(snapshot.progress, 99);
            snapshot.error_code = "storage_error";
            snapshot.error_message = "cannot persist video job completion";
            (void)Persist(snapshot);
          }
          job->snapshot = snapshot;
          if (snapshot.status == VideoJobStatus::kCompleted) {
            snapshot.has_latents = HasValidLatentsDir(
                canonical_storage_root, job->directory / "latents");
            job->snapshot.has_latents = snapshot.has_latents;
            job->content_path = std::move(content_path);
            job->media_type = std::move(media_type);
          }
        }
      }
      Logger::Log(snapshot.status == VideoJobStatus::kFailed ? LogLevel::kError
                                                             : LogLevel::kInfo,
                  "video",
                  "job=" + job->snapshot.id + " event=finished state=" +
                      (deleted ? std::string("deleted")
                               : std::string(ToString(snapshot.status))) +
                      " elapsed_ms=" +
                      std::to_string(
                          std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start_time)
                              .count()) +
                      " error_code=" + snapshot.error_code + " " +
                      Logger::MemoryStatus());
      if (deleted) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
      } else {
        if (snapshot.status != VideoJobStatus::kCompleted) {
          std::error_code ignored;
          std::filesystem::remove(job->directory / "output.mp4", ignored);
          std::filesystem::remove(job->directory / "output.ppm", ignored);
          std::filesystem::remove_all(job->directory / "frames", ignored);
          std::filesystem::remove(job->directory / "telemetry.json", ignored);
        }
      }
      condition.notify_all();
    }
  }

  VideoJobServiceOptions options;
  std::string provider_id{"minimax-h3"};
  bool ready{false};
  bool is_sulphur{false};
  bool s3_corrector_default{false};
  bool s3_corrector_available{false};
  bool s3_corrector_disabled_by_cli{false};
  std::filesystem::path resolved_s3_corrector_path;
  std::string initialization_error;
  std::filesystem::path canonical_storage_root;
  std::mutex mutex;
  std::condition_variable condition;
  std::map<std::string, std::shared_ptr<Job>, std::less<>> jobs;
  std::deque<std::shared_ptr<Job>> queue;
  std::shared_ptr<Job> active;
  std::jthread worker;
};

VideoJobService::VideoJobService(VideoJobServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

VideoJobService::~VideoJobService() = default;

bool VideoJobService::ready() const noexcept {
  return impl_ != nullptr && impl_->ready;
}

std::string VideoJobService::initialization_error() const {
  return impl_ == nullptr ? "video job service is unavailable"
                          : impl_->initialization_error;
}

std::string VideoJobService::provider_id() const {
  return impl_ == nullptr ? "minimax-h3" : impl_->provider_id;
}

bool VideoJobService::serves_model(std::string_view name) const {
  return IsKnownVideoModel(provider_id(), name) ||
         std::find(impl_->options.model_aliases.begin(),
                   impl_->options.model_aliases.end(),
                   std::string(name)) != impl_->options.model_aliases.end();
}

std::string VideoJobService::normalize_model(std::string_view name) const {
  if (IsKnownVideoModel(provider_id(), name))
    return std::string(name);
  if (!serves_model(name))
    return std::string(name);
  return provider_id() == "ltx-25" ? "ltx-2.5" : "minimax-h3";
}

const std::vector<std::string>& VideoJobService::model_aliases() const {
  return impl_->options.model_aliases;
}

const std::vector<std::pair<std::string, std::filesystem::path>>&
VideoJobService::lora_files() const {
  return impl_->options.lora_files;
}

const std::vector<ext::VideoLora>& VideoJobService::default_loras() const {
  return impl_->options.default_loras;
}

bool VideoJobService::is_sulphur() const noexcept {
  return impl_ != nullptr && impl_->is_sulphur;
}

bool VideoJobService::s3_corrector_default() const noexcept {
  return impl_ != nullptr && impl_->s3_corrector_default;
}

bool VideoJobService::s3_corrector_available() const noexcept {
  return impl_ != nullptr && impl_->s3_corrector_available;
}

bool VideoJobService::s3_corrector_disabled_by_cli() const noexcept {
  return impl_ != nullptr && impl_->s3_corrector_disabled_by_cli;
}

const std::filesystem::path& VideoJobService::s3_corrector_path() const {
  return impl_->resolved_s3_corrector_path;
}

std::optional<std::filesystem::path> VideoJobService::FindLora(
    std::string_view name) const {
  for (const auto& [entry_name, path] : impl_->options.lora_files) {
    if (entry_name == name) {
      return path;
    }
  }
  return std::nullopt;
}

VideoJobCreateResult VideoJobService::Create(const VideoJobRequest& request) {
  if (!ready()) {
    return {.result = VideoJobResult::kIoError,
            .job = std::nullopt,
            .error = initialization_error()};
  }
  const bool is_face_refine = request.face_refine_only;
  if (!IsKnownVideoModel(impl_->provider_id, request.model) ||
      (!is_face_refine && request.prompt.empty()) ||
      request.prompt.find('\0') != std::string::npos ||
      (request.output_format != "mp4" && request.output_format != "ppm") ||
      !ValidateGenerationParameters(impl_->provider_id, request.parameters,
                                    nullptr) ||
      (!is_face_refine &&
       !MatchesOutputContract(impl_->provider_id, request))) {
    return {.result = VideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "invalid video job request"};
  }
  if (is_face_refine) {
    const bool has_source_job = !request.source_job_id.empty();
    const bool has_uploaded_latents = !request.latent_manifest_bytes.empty() ||
                                      !request.latent_video_bytes.empty() ||
                                      !request.latent_audio_bytes.empty();
    const bool has_input_video = !request.input_video_bytes.empty();
    const int mode_count = (has_source_job ? 1 : 0) +
                           (has_uploaded_latents ? 1 : 0) +
                           (has_input_video ? 1 : 0);
    if (impl_->provider_id != "minimax-h3" || request.output_format != "mp4" ||
        !request.parameters.face_refine || mode_count != 1) {
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "invalid face-refine video job request"};
    }
    if (has_uploaded_latents && (request.latent_manifest_bytes.empty() ||
                                 request.latent_video_bytes.empty())) {
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error =
                  "uploaded latent state requires manifest.json and "
                  "video_final.f32"};
    }
    if (!has_source_job && request.reference_image_bytes.empty()) {
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "face refine requires at least one reference image"};
    }
  }

  auto job = std::make_shared<Impl::Job>();
  job->request = request;
  if (is_face_refine && job->request.prompt.empty()) {
    job->request.prompt = " ";
  }
  job->snapshot.id = impl_->options.id_factory();
  job->snapshot.status = VideoJobStatus::kQueued;
  job->snapshot.created_at = impl_->options.now();
  job->snapshot.model = request.model;
  job->snapshot.size = request.size;
  job->snapshot.seconds = request.seconds;
  job->snapshot.output_format = request.output_format;
  if (!IsVideoId(job->snapshot.id)) {
    WipeString(&job->request.prompt);
    return {.result = VideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "video job ID factory returned an invalid ID"};
  }
  job->directory = impl_->options.storage_root / job->snapshot.id;

  VideoJobSnapshot admitted;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    if (impl_->queue.size() >= impl_->options.queue_capacity) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kQueueFull,
              .job = std::nullopt,
              .error = "MiniMax H3 video queue is full"};
    }
    if (impl_->jobs.contains(job->snapshot.id)) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "duplicate video job ID"};
    }
    std::error_code filesystem_error;
    const bool directory_exists =
        std::filesystem::exists(job->directory, filesystem_error);
    if (filesystem_error) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kIoError,
              .job = std::nullopt,
              .error = "cannot inspect video job destination"};
    }
    if (directory_exists) {
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "video job destination already exists"};
    }
    // Stage keyframe anchors inside the job directory (issue #177). Uploaded
    // imagery rides the directory lifetime so DELETE and TTL expiry reclaim
    // it with the outputs; the snapshot carries SHA-256 provenance written
    // before Persist emits job.json.
    const auto stage_keyframe = [&](const std::vector<std::uint8_t>& png,
                                    std::string_view filename,
                                    std::filesystem::path* destination,
                                    std::string* sha256_out) {
      if (png.empty()) {
        return true;
      }
      *destination = job->directory / filename;
      std::error_code filesystem_failure;
      std::filesystem::create_directories(job->directory, filesystem_failure);
      if (filesystem_failure) {
        return false;
      }
      std::ofstream file(*destination, std::ios::binary | std::ios::trunc);
      if (!file) {
        return false;
      }
      file.write(reinterpret_cast<const char*>(png.data()),
                 static_cast<std::streamsize>(png.size()));
      file.close();
      if (!file) {
        return false;
      }
      *sha256_out = crypto::Sha256Hex(
          std::span<const std::uint8_t>(png.data(), png.size()));
      return true;
    };
    bool staged_ok =
        stage_keyframe(request.first_frame_bytes, kFirstFrameFileName,
                       &job->first_frame_path,
                       &job->snapshot.first_frame_sha256) &&
        stage_keyframe(request.last_frame_bytes, kLastFrameFileName,
                       &job->last_frame_path, &job->snapshot.last_frame_sha256);
    if (staged_ok && !request.reference_image_bytes.empty()) {
      job->reference_image_paths.resize(request.reference_image_bytes.size());
      for (std::size_t i = 0; i < request.reference_image_bytes.size(); ++i) {
        std::string unused_sha;
        if (!stage_keyframe(request.reference_image_bytes[i],
                            "reference_" + std::to_string(i) + ".img",
                            &job->reference_image_paths[i], &unused_sha)) {
          staged_ok = false;
          break;
        }
      }
    }
    if (staged_ok && !request.reference_video_bytes.empty()) {
      job->reference_video_paths.resize(request.reference_video_bytes.size());
      for (std::size_t i = 0; i < request.reference_video_bytes.size(); ++i) {
        std::string unused_sha;
        if (!stage_keyframe(request.reference_video_bytes[i],
                            "reference_video_" + std::to_string(i) + ".mp4",
                            &job->reference_video_paths[i], &unused_sha)) {
          staged_ok = false;
          break;
        }
      }
    }
    if (staged_ok && !request.reference_audio_bytes.empty()) {
      job->reference_audio_paths.resize(request.reference_audio_bytes.size());
      for (std::size_t i = 0; i < request.reference_audio_bytes.size(); ++i) {
        std::string unused_sha;
        if (!stage_keyframe(request.reference_audio_bytes[i],
                            "reference_audio_" + std::to_string(i) + ".aud",
                            &job->reference_audio_paths[i], &unused_sha)) {
          staged_ok = false;
          break;
        }
      }
    }
    if (staged_ok && is_face_refine) {
      const auto stage_bytes =
          [](const std::vector<std::uint8_t>& bytes,
             const std::filesystem::path& destination) -> bool {
        std::error_code fs_fail;
        std::filesystem::create_directories(destination.parent_path(), fs_fail);
        if (fs_fail) {
          return false;
        }
        std::ofstream out(destination, std::ios::binary | std::ios::trunc);
        if (!out) {
          return false;
        }
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();
        return static_cast<bool>(out);
      };
      if (!request.source_job_id.empty()) {
        const auto src_it = impl_->jobs.find(request.source_job_id);
        if (!IsVideoId(request.source_job_id) || src_it == impl_->jobs.end()) {
          std::error_code ignored;
          std::filesystem::remove_all(job->directory, ignored);
          WipeString(&job->request.prompt);
          return {.result = VideoJobResult::kNotFound,
                  .job = std::nullopt,
                  .error = "source video job not found or expired"};
        }
        const auto& src_job = src_it->second;
        const std::filesystem::path src_latents =
            src_job->directory / "latents";
        if (src_job->snapshot.status != VideoJobStatus::kCompleted ||
            !HasValidLatentsDir(impl_->canonical_storage_root, src_latents)) {
          std::error_code ignored;
          std::filesystem::remove_all(job->directory, ignored);
          WipeString(&job->request.prompt);
          return {.result = VideoJobResult::kInvalid,
                  .job = std::nullopt,
                  .error = "source video job has no saved latent state"};
        }
        if (job->reference_image_paths.empty() &&
            src_job->reference_image_paths.empty()) {
          std::error_code ignored;
          std::filesystem::remove_all(job->directory, ignored);
          WipeString(&job->request.prompt);
          return {.result = VideoJobResult::kInvalid,
                  .job = std::nullopt,
                  .error = "face refine requires at least one reference image"};
        }
        job->decode_latents_directory = job->directory / "decode_latents";
        std::error_code copy_err;
        std::filesystem::create_directories(job->decode_latents_directory,
                                            copy_err);
        for (const char* fname :
             {"manifest.json", "video_final.f32", "audio_final.f32"}) {
          if (!copy_err) {
            std::filesystem::copy_file(
                src_latents / fname, job->decode_latents_directory / fname,
                std::filesystem::copy_options::overwrite_existing, copy_err);
          }
        }
        if (copy_err) {
          staged_ok = false;
        }
        if (staged_ok && job->reference_image_paths.empty()) {
          for (std::size_t i = 0; i < src_job->reference_image_paths.size();
               ++i) {
            const std::filesystem::path dst =
                job->directory / ("reference_" + std::to_string(i) + ".img");
            std::filesystem::copy_file(
                src_job->reference_image_paths[i], dst,
                std::filesystem::copy_options::overwrite_existing, copy_err);
            if (copy_err) {
              staged_ok = false;
              break;
            }
            job->reference_image_paths.push_back(dst);
          }
        }
        if (job->snapshot.size.empty() || job->snapshot.size == "512x512") {
          if (!src_job->snapshot.size.empty()) {
            job->snapshot.size = src_job->snapshot.size;
            job->request.size = src_job->snapshot.size;
          }
          if (src_job->request.parameters.output_width > 0 &&
              src_job->request.parameters.output_height > 0) {
            job->request.parameters.output_width =
                src_job->request.parameters.output_width;
            job->request.parameters.output_height =
                src_job->request.parameters.output_height;
          } else {
            const std::size_t x_pos = job->snapshot.size.find('x');
            if (x_pos != std::string::npos) {
              int sw = 0;
              int sh = 0;
              const auto [w_end, w_ec] =
                  std::from_chars(job->snapshot.size.data(),
                                  job->snapshot.size.data() + x_pos, sw);
              const auto [h_end, h_ec] = std::from_chars(
                  job->snapshot.size.data() + x_pos + 1,
                  job->snapshot.size.data() + job->snapshot.size.size(), sh);
              if (w_ec == std::errc{} &&
                  w_end == job->snapshot.size.data() + x_pos &&
                  h_ec == std::errc{} &&
                  h_end ==
                      job->snapshot.size.data() + job->snapshot.size.size() &&
                  sw >= 32 && sh >= 32) {
                job->request.parameters.output_width = sw;
                job->request.parameters.output_height = sh;
              }
            }
          }
        }
        if (job->snapshot.seconds.empty() &&
            !src_job->snapshot.seconds.empty()) {
          job->snapshot.seconds = src_job->snapshot.seconds;
          job->request.seconds = src_job->snapshot.seconds;
        }
      } else if (!request.latent_manifest_bytes.empty()) {
        job->decode_latents_directory = job->directory / "decode_latents";
        if (!stage_bytes(request.latent_manifest_bytes,
                         job->decode_latents_directory / "manifest.json") ||
            !stage_bytes(request.latent_video_bytes,
                         job->decode_latents_directory / "video_final.f32") ||
            (!request.latent_audio_bytes.empty() &&
             !stage_bytes(request.latent_audio_bytes,
                          job->decode_latents_directory / "audio_final.f32"))) {
          staged_ok = false;
        }
      } else if (!request.input_video_bytes.empty()) {
        job->input_video_path = job->directory / "input_video.mp4";
        if (!stage_bytes(request.input_video_bytes, job->input_video_path)) {
          staged_ok = false;
        }
      }
      // Drop transient upload buffers once staged on disk.
      job->request.latent_manifest_bytes.clear();
      job->request.latent_manifest_bytes.shrink_to_fit();
      job->request.latent_video_bytes.clear();
      job->request.latent_video_bytes.shrink_to_fit();
      job->request.latent_audio_bytes.clear();
      job->request.latent_audio_bytes.shrink_to_fit();
      job->request.input_video_bytes.clear();
      job->request.input_video_bytes.shrink_to_fit();
    }
    if (!staged_ok) {
      std::error_code ignored;
      std::filesystem::remove_all(job->directory, ignored);
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kIoError,
              .job = std::nullopt,
              .error = "cannot stage keyframe anchors"};
    }
    impl_->jobs.emplace(job->snapshot.id, job);
    impl_->queue.push_back(job);
    std::string persist_error;
    if (!impl_->Persist(job->snapshot, &persist_error)) {
      impl_->queue.pop_back();
      impl_->jobs.erase(job->snapshot.id);
      std::error_code ignored;
      std::filesystem::remove_all(job->directory, ignored);
      WipeString(&job->request.prompt);
      return {.result = VideoJobResult::kIoError,
              .job = std::nullopt,
              .error = std::move(persist_error)};
    }
    admitted = impl_->Snapshot(*job);
  }
  Logger::Info("video", "job=" + admitted.id + " event=queued preset=" +
                            request.parameters.preset);
  impl_->condition.notify_one();
  return {
      .result = VideoJobResult::kOk, .job = std::move(admitted), .error = {}};
}

VideoJobLookupResult VideoJobService::Get(std::string_view id) {
  if (!IsVideoId(id)) {
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  const auto iterator = impl_->jobs.find(id);
  if (iterator == impl_->jobs.end()) {
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  return {.result = VideoJobResult::kOk,
          .job = impl_->Snapshot(*iterator->second),
          .error = {}};
}

VideoJobContentResult VideoJobService::Content(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = VideoJobResult::kNotFound,
              .content = std::nullopt,
              .error = "video job not found"};
    }
    job = iterator->second;
    if (job->snapshot.status != VideoJobStatus::kCompleted) {
      return {.result = VideoJobResult::kNotReady,
              .content = std::nullopt,
              .error = "video content is not ready"};
    }
  }
  std::uint64_t bytes = 0;
  if (!IsSafeRegularContent(impl_->canonical_storage_root, job->content_path,
                            &bytes)) {
    return {.result = VideoJobResult::kIoError,
            .content = std::nullopt,
            .error = "video content is unavailable"};
  }
  return {.result = VideoJobResult::kOk,
          .content =
              VideoJobContent{
                  .path = job->content_path,
                  .media_type = job->media_type,
                  .bytes = bytes,
              },
          .error = {}};
}

VideoJobContentResult VideoJobService::LatentFile(std::string_view id,
                                                  std::string_view filename) {
  if (!IsVideoId(id) || !IsAllowedLatentFilename(filename)) {
    return {.result = VideoJobResult::kNotFound,
            .content = std::nullopt,
            .error = "video latent file not found"};
  }
  std::filesystem::path target_path;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = VideoJobResult::kNotFound,
              .content = std::nullopt,
              .error = "video job not found"};
    }
    const auto& job = iterator->second;
    if (job->snapshot.status != VideoJobStatus::kCompleted) {
      return {.result = VideoJobResult::kNotReady,
              .content = std::nullopt,
              .error = "video job is not completed"};
    }
    if (!job->snapshot.has_latents) {
      return {.result = VideoJobResult::kNotFound,
              .content = std::nullopt,
              .error = "video job has no saved latent state"};
    }
    target_path = job->directory / "latents" / std::string(filename);
  }
  std::uint64_t bytes = 0;
  if (!IsSafeRegularContent(impl_->canonical_storage_root, target_path,
                            &bytes)) {
    return {.result = VideoJobResult::kNotFound,
            .content = std::nullopt,
            .error = "video latent file is unavailable"};
  }
  return {.result = VideoJobResult::kOk,
          .content =
              VideoJobContent{
                  .path = std::move(target_path),
                  .media_type = filename == "manifest.json"
                                    ? "application/json"
                                    : "application/octet-stream",
                  .bytes = bytes,
              },
          .error = {}};
}

VideoJobLookupResult VideoJobService::Pause(std::string_view id) {
  if (!IsVideoId(id)) {
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  const auto iterator = impl_->jobs.find(id);
  if (iterator == impl_->jobs.end()) {
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  const std::shared_ptr<Impl::Job>& job = iterator->second;
  if (job->snapshot.status == VideoJobStatus::kPaused) {
    return {.result = VideoJobResult::kOk,
            .job = impl_->Snapshot(*job),
            .error = {}};
  }
  if (job->snapshot.status == VideoJobStatus::kQueued) {
    std::erase(impl_->queue, job);
    job->snapshot.status = VideoJobStatus::kPaused;
    (void)impl_->Persist(job->snapshot);
    impl_->condition.notify_all();
    return {.result = VideoJobResult::kOk,
            .job = impl_->Snapshot(*job),
            .error = {}};
  }
  if (job->snapshot.status != VideoJobStatus::kInProgress) {
    return {.result = VideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "video job is not running"};
  }
  job->pause_requested = true;
  job->cancelled.store(true, std::memory_order_relaxed);
  return {
      .result = VideoJobResult::kOk, .job = impl_->Snapshot(*job), .error = {}};
}

VideoJobLookupResult VideoJobService::Resume(std::string_view id) {
  if (!IsVideoId(id)) {
    return {.result = VideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "video job not found"};
  }
  VideoJobSnapshot snapshot;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = VideoJobResult::kNotFound,
              .job = std::nullopt,
              .error = "video job not found"};
    }
    const std::shared_ptr<Impl::Job>& job = iterator->second;
    if (job->snapshot.status != VideoJobStatus::kPaused) {
      return {.result = VideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "video job is not paused"};
    }
    if (impl_->queue.size() >= impl_->options.queue_capacity) {
      return {.result = VideoJobResult::kQueueFull,
              .job = std::nullopt,
              .error = "video generation queue is full"};
    }
    job->pause_requested = false;
    job->cancelled.store(false, std::memory_order_relaxed);
    job->resume_from_checkpoint = true;
    job->snapshot.status = VideoJobStatus::kQueued;
    job->snapshot.error_code.clear();
    job->snapshot.error_message.clear();
    (void)impl_->Persist(job->snapshot);
    impl_->queue.push_back(job);
    snapshot = impl_->Snapshot(*job);
  }
  impl_->condition.notify_one();
  return {
      .result = VideoJobResult::kOk, .job = std::move(snapshot), .error = {}};
}

VideoJobLookupResult VideoJobService::Delete(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  VideoJobSnapshot snapshot;
  bool was_active = false;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = VideoJobResult::kNotFound,
              .job = std::nullopt,
              .error = "video job not found"};
    }
    job = iterator->second;
    snapshot = job->snapshot;
    job->deleted = true;
    job->cancelled.store(true, std::memory_order_relaxed);
    WipeString(&job->request.prompt);
    was_active = impl_->active == job;
    std::erase(impl_->queue, job);
    impl_->jobs.erase(iterator);
  }
  if (!was_active) {
    std::error_code ignored;
    std::filesystem::remove_all(job->directory, ignored);
  }
  impl_->condition.notify_all();
  return {
      .result = VideoJobResult::kOk, .job = std::move(snapshot), .error = {}};
}

bool VideoJobService::AnalyzeFrames(
    const std::vector<std::vector<std::uint8_t>>& images,
    std::string_view prompt, std::size_t max_new_tokens,
    std::string* output_text, std::string* error) {
  if (output_text != nullptr) {
    output_text->clear();
  }
  if (!ready()) {
    if (error != nullptr) {
      *error = initialization_error();
    }
    return false;
  }
  const auto* provider = ext::FindVideoProvider(impl_->provider_id);
  if (provider == nullptr || provider->analyze_frames == nullptr) {
    if (error != nullptr) {
      *error = "MiniMax H3 VLM frame analysis is unavailable";
    }
    return false;
  }
  if (images.empty() || prompt.empty()) {
    if (error != nullptr) {
      *error = "images and prompt are required";
    }
    return false;
  }

  const std::string temp_id =
      impl_->options.id_factory ? impl_->options.id_factory() : "vlm_tmp";
  const std::filesystem::path temp_dir =
      impl_->options.storage_root / ("analyze_" + temp_id);
  std::error_code ec;
  std::filesystem::create_directories(temp_dir, ec);
  if (ec) {
    if (error != nullptr) {
      *error = "failed creating VLM staging directory: " + ec.message();
    }
    return false;
  }
  const auto cleanup = [&]() {
    std::error_code ignored;
    std::filesystem::remove_all(temp_dir, ignored);
  };

  std::vector<std::filesystem::path> image_paths;
  image_paths.reserve(images.size());
  for (std::size_t i = 0; i < images.size(); ++i) {
    const std::filesystem::path p =
        temp_dir / ("frame_" + std::to_string(i) + ".img");
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(images[i].data()),
              static_cast<std::streamsize>(images[i].size()));
    if (!out.good()) {
      if (error != nullptr) {
        *error = "failed writing staged VLM frame";
      }
      cleanup();
      return false;
    }
    image_paths.push_back(p);
  }

  const ext::VideoAnalyzeRequest req{
      .model_root = impl_->options.model_root,
      .source_manifest = impl_->options.source_manifest,
      .image_paths = std::move(image_paths),
      .prompt = std::string(prompt),
      .max_new_tokens = max_new_tokens,
  };
  const bool ok = provider->analyze_frames(req, {}, output_text, error);
  cleanup();
  return ok;
}

}  // namespace gufo::server
