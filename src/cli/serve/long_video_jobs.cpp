#include "src/cli/serve/long_video_jobs.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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

constexpr std::string_view kLongVideoJobSchema = "gufo.long-video-job.v1";
constexpr int kMaxLongVideoFrames = 14400;  // 10 minutes @ 24 fps
constexpr std::size_t kMaxLongVideoSegments = 120;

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

bool IsKnownLongVideoModel(std::string_view model) {
  return model == "minimax-h3" || model == "minimax-h3-exact" ||
         model == "minimax-h3-fast" || model == "minimax-h3-aggressive" ||
         model == "minimax-h3-dev" || model == "minimax-h3-fullres";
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

void WipeRequestSecrets(LongVideoJobRequest* req) noexcept {
  if (req == nullptr) {
    return;
  }
  WipeString(&req->negative_prompt);
  WipeString(&req->ace_music.lyrics);
  WipeString(&req->ace_music.caption);
  for (LongVideoSegmentInput& seg : req->segments) {
    WipeString(&seg.prompt);
    WipeString(&seg.negative_prompt);
  }
}

std::string RandomLongVideoId() {
  std::array<unsigned char, 12> bytes{};
  std::random_device random;
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(random());
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "long_video_";
  id.reserve(11 + bytes.size() * 2U);
  for (const unsigned char byte : bytes) {
    id.push_back(kHex[byte >> 4U]);
    id.push_back(kHex[byte & 0xFU]);
  }
  return id;
}

bool IsLongVideoId(std::string_view id) {
  if (!id.starts_with("long_video_") || id.size() != 35) {
    return false;
  }
  return std::ranges::all_of(id.substr(11), [](char value) {
    return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
  });
}

std::int64_t UnixNow() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

bool IsStrictDescendant(const std::filesystem::path& root,
                        const std::filesystem::path& candidate) {
  auto root_it = root.begin();
  auto cand_it = candidate.begin();
  for (; root_it != root.end() && cand_it != candidate.end();
       ++root_it, ++cand_it) {
    if (*root_it != *cand_it) {
      return false;
    }
  }
  return root_it == root.end() && cand_it != candidate.end();
}

bool IsSafeRegularContent(const std::filesystem::path& storage_root,
                          const std::filesystem::path& candidate,
                          std::uint64_t* bytes = nullptr) {
  std::error_code fs_err;
  const std::filesystem::file_status st =
      std::filesystem::symlink_status(candidate, fs_err);
  if (fs_err || std::filesystem::is_symlink(st) ||
      !std::filesystem::is_regular_file(st)) {
    return false;
  }
  const std::filesystem::path canonical =
      std::filesystem::canonical(candidate, fs_err);
  if (fs_err || !IsStrictDescendant(storage_root, canonical)) {
    return false;
  }
  if (bytes != nullptr) {
    *bytes = std::filesystem::file_size(candidate, fs_err);
    if (fs_err) {
      return false;
    }
  }
  return true;
}

std::uint64_t NextFileNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
}

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  std::error_code fs_err;
  std::filesystem::create_directories(path.parent_path(), fs_err);
  if (fs_err) {
    if (error != nullptr) {
      *error = "cannot create long-video job directory: " + fs_err.message();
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
      std::filesystem::remove(partial, fs_err);
      if (error != nullptr) {
        *error = "cannot write long-video job file";
      }
      return false;
    }
  }
  std::filesystem::rename(partial, path, fs_err);
  if (fs_err) {
    std::filesystem::remove(partial, fs_err);
    if (error != nullptr) {
      *error = "cannot publish long-video job file: " + fs_err.message();
    }
    return false;
  }
  return true;
}

bool WriteBytesAtomic(const std::filesystem::path& path,
                      std::span<const std::uint8_t> bytes, std::string* error) {
  return WriteAtomic(
      path,
      std::string_view(reinterpret_cast<const char*>(bytes.data()),
                       bytes.size()),
      error);
}

std::string SnapshotJson(const LongVideoJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["schema"] = std::string(kLongVideoJobSchema);
  root["id"] = snapshot.id;
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  root["model"] = snapshot.model;
  root["size"] = snapshot.size;
  root["segment_count"] = snapshot.segment_count;
  root["total_frames"] = snapshot.total_frames;
  root["total_seconds"] = snapshot.total_seconds;
  root["audio_continuation"] = snapshot.audio_continuation;
  root["ace_music_enabled"] = snapshot.ace_music_enabled;
  root["driving_audio_enabled"] = snapshot.driving_audio_enabled;
  if (!snapshot.checkpoint_stage.empty()) {
    root["checkpoint_stage"] = snapshot.checkpoint_stage;
    root["checkpoint_step"] = snapshot.checkpoint_step;
    root["checkpoint_total"] = snapshot.checkpoint_total;
  }
  if (!snapshot.error_code.empty()) {
    json::Value err = json::Value::object();
    err["code"] = snapshot.error_code;
    err["message"] = snapshot.error_message;
    root["error"] = std::move(err);
  } else {
    root["error"] = json::Value();
  }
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
      n_ec != std::errc{} || n_end != rest.data() + space || n < 1 || k < 1 ||
      k > n) {
    return false;
  }
  *seg_index = k;
  *seg_count = n;
  *subphase = rest.substr(space + 1);
  return true;
}

double LongProgressFraction(std::string_view phase, int completed, int total) {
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
    if (subphase == "denoiser") {
      f = scaled(0.00, 0.82);
    } else if (subphase == "video_vae") {
      f = scaled(0.82, 0.94);
    } else if (subphase == "audio_vae") {
      f = scaled(0.94, 1.00);
    }
    return 0.08 + 0.89 * (static_cast<double>(seg_index - 1) + f) /
                      static_cast<double>(seg_count);
  }
  if (subphase == "ace_music" || subphase == "driving_audio") {
    return scaled(0.01, 0.03);
  }
  if (subphase == "inventory" || subphase == "audio_encode") {
    return scaled(0.03, 0.05);
  }
  if (subphase == "prompt") {
    return scaled(0.05, 0.08);
  }
  if (subphase == "media") {
    return scaled(0.97, 0.99);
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

std::string_view ToString(LongVideoJobStatus status) noexcept {
  switch (status) {
    case LongVideoJobStatus::kQueued:
      return "queued";
    case LongVideoJobStatus::kInProgress:
      return "in_progress";
    case LongVideoJobStatus::kPaused:
      return "paused";
    case LongVideoJobStatus::kCompleted:
      return "completed";
    case LongVideoJobStatus::kFailed:
      return "failed";
    case LongVideoJobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

struct LongVideoJobService::Impl {
  struct StagedSegmentPaths {
    std::filesystem::path first_frame;
    std::filesystem::path last_frame;
    std::vector<std::filesystem::path> reference_images;
    std::vector<std::filesystem::path> reference_audios;
  };

  struct Job {
    LongVideoJobSnapshot snapshot;
    LongVideoJobRequest request;
    std::filesystem::path directory;
    std::filesystem::path first_frame_path;
    std::filesystem::path last_frame_path;
    std::vector<std::filesystem::path> shared_ref_image_paths;
    std::vector<std::filesystem::path> shared_ref_audio_paths;
    std::filesystem::path driving_audio_path;
    std::vector<StagedSegmentPaths> segment_paths;
    std::filesystem::path content_path;
    std::atomic<bool> cancelled{false};
    bool pause_requested{false};
    bool resume_from_checkpoint{false};
    bool deleted{false};
    double progress_frac{0.0};
    std::chrono::steady_clock::time_point started_at{};
    std::chrono::steady_clock::time_point last_step_at{};
    std::string logged_phase;
    int logged_bucket{-1};
  };

  explicit Impl(LongVideoJobServiceOptions supplied)
      : options(std::move(supplied)),
        provider_id(SelectProviderId(options.model_root)) {
    if (!options.id_factory) {
      options.id_factory = RandomLongVideoId;
    }
    if (!options.now) {
      options.now = UnixNow;
    }
    if (!options.runner) {
      const auto* provider = ext::FindVideoProvider(provider_id);
      if (provider != nullptr && provider->create != nullptr) {
        std::string create_err;
        auto video_runner =
            provider->create(options.model_root.string(), &create_err);
        if (video_runner != nullptr) {
          std::shared_ptr<ext::VideoRunner> shared_runner =
              std::move(video_runner);
          options.runner = [shared_runner](const ext::LongVideoRequest& req,
                                           const ext::CancellationCheck& check,
                                           ext::VideoProgress progress,
                                           void* progress_opaque,
                                           ext::VideoTelemetry* telem,
                                           std::string* err) {
            return shared_runner->GenerateLongVideo(
                req, check, progress, progress_opaque, telem, err);
          };
        }
      }
    }
    if (options.model_root.empty() ||
        (provider_id == "minimax-h3" && options.source_manifest.empty()) ||
        options.storage_root.empty() || options.queue_capacity == 0 ||
        options.artifact_ttl <= std::chrono::seconds::zero()) {
      initialization_error = "invalid long-video job service configuration";
      return;
    }
#if !defined(ENGINE_ENABLE_HIP)
    if (options.validate_model_inventory) {
      initialization_error =
          "long-video serving requires a ROCm HIP-enabled build";
      return;
    }
#endif
    if (options.validate_model_inventory) {
      const auto* provider = ext::FindVideoProvider(provider_id);
      std::string resolve_error;
      if (provider == nullptr ||
          (provider->resolve != nullptr &&
           !provider->resolve(options.model_root.string(),
                              options.source_manifest.string(),
                              &resolve_error))) {
        initialization_error = resolve_error.empty()
                                   ? "long-video model not resolved"
                                   : std::move(resolve_error);
        return;
      }
    }
    std::error_code fs_err;
    std::filesystem::create_directories(options.storage_root, fs_err);
    if (fs_err) {
      initialization_error =
          "cannot create long-video job storage: " + fs_err.message();
      return;
    }
    canonical_storage_root =
        std::filesystem::canonical(options.storage_root, fs_err);
    if (fs_err) {
      initialization_error =
          "cannot resolve long-video job storage: " + fs_err.message();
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
          WipeRequestSecrets(&job->request);
        }
      }
      condition.notify_all();
      worker.join();
    }
  }

  bool Persist(const LongVideoJobSnapshot& snapshot,
               std::string* error = nullptr) {
    return WriteAtomic(options.storage_root / snapshot.id / "job.json",
                       SnapshotJson(snapshot), error);
  }

  void RecoverJobs() {
    std::error_code fs_err;
    const std::int64_t now_val = options.now();
    for (const auto& entry :
         std::filesystem::directory_iterator(options.storage_root, fs_err)) {
      if (fs_err) {
        initialization_error =
            "cannot inspect long-video storage: " + fs_err.message();
        return;
      }
      const std::string dir_id = entry.path().filename().string();
      std::error_code status_err;
      const auto st = entry.symlink_status(status_err);
      if (status_err || std::filesystem::is_symlink(st) ||
          !std::filesystem::is_directory(st) || !IsLongVideoId(dir_id)) {
        continue;
      }
      const std::filesystem::path meta_path = entry.path() / "job.json";
      std::string text;
      {
        std::ifstream in(meta_path, std::ios::binary);
        text.assign((std::istreambuf_iterator<char>(in)),
                    std::istreambuf_iterator<char>());
      }
      std::error_code remove_err;
      if (text.empty()) {
        std::filesystem::remove_all(entry.path(), remove_err);
        continue;
      }
      try {
        const json::Value v = json::parse(text);
        const std::string schema = v.member_str("schema");
        const std::string status = v.member_str("status");
        const double expires_at = v.member_double("expires_at", -1);
        const std::filesystem::path mp4 = entry.path() / "output.mp4";
        if (schema != std::string(kLongVideoJobSchema) ||
            v.member_str("id") != dir_id || status != "completed" ||
            expires_at <= static_cast<double>(now_val) ||
            !IsSafeRegularContent(canonical_storage_root, mp4)) {
          std::filesystem::remove_all(entry.path(), remove_err);
          continue;
        }
        auto job = std::make_shared<Job>();
        job->directory = entry.path();
        job->content_path = mp4;
        job->snapshot.id = dir_id;
        job->snapshot.status = LongVideoJobStatus::kCompleted;
        job->snapshot.progress = 100;
        job->snapshot.created_at =
            static_cast<std::int64_t>(v.member_double("created_at", 0));
        job->snapshot.completed_at =
            static_cast<std::int64_t>(v.member_double("completed_at", 0));
        job->snapshot.expires_at = static_cast<std::int64_t>(expires_at);
        job->snapshot.model = v.member_str("model", "minimax-h3");
        job->snapshot.size = v.member_str("size", "512x512");
        job->snapshot.segment_count =
            static_cast<int>(v.member_double("segment_count", 0));
        job->snapshot.total_frames =
            static_cast<int>(v.member_double("total_frames", 0));
        job->snapshot.total_seconds = v.member_double("total_seconds", 0.0);
        const auto read_bool = [&](const std::string& key, bool def) {
          const json::Value* b = v.find(key);
          return (b != nullptr && b->is_bool()) ? b->as_bool() : def;
        };
        job->snapshot.audio_continuation =
            read_bool("audio_continuation", true);
        job->snapshot.ace_music_enabled = read_bool("ace_music_enabled", false);
        job->snapshot.driving_audio_enabled =
            read_bool("driving_audio_enabled", false);
        jobs.emplace(dir_id, std::move(job));
      } catch (...) {
        std::filesystem::remove_all(entry.path(), remove_err);
      }
    }
  }

  void SweepExpiredLocked() {
    const std::int64_t now_val = options.now();
    for (auto it = jobs.begin(); it != jobs.end();) {
      const auto& job = it->second;
      if (job->snapshot.expires_at > 0 && job->snapshot.expires_at <= now_val &&
          job->snapshot.status != LongVideoJobStatus::kInProgress &&
          job->snapshot.status != LongVideoJobStatus::kQueued) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
        it = jobs.erase(it);
      } else {
        ++it;
      }
    }
  }

  void UpdateProgress(const std::shared_ptr<Job>& job, std::string_view phase,
                      int completed, int total) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (job->deleted ||
        job->snapshot.status != LongVideoJobStatus::kInProgress) {
      return;
    }
    job->snapshot.checkpoint_stage = std::string(phase);
    job->snapshot.checkpoint_step = completed;
    job->snapshot.checkpoint_total = total;
    job->progress_frac = std::max(
        job->progress_frac,
        std::clamp(LongProgressFraction(phase, completed, total), 0.01, 0.99));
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
    const bool is_denoiser = (subphase == "denoiser");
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
      Logger::Info("long_video",
                   "job=" + job->snapshot.id + " event=progress" + seg_tag +
                       " phase=" + std::string(subphase) +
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

  static void OnProgress(std::string_view phase, int completed, int total,
                         void* opaque) {
    auto* ctx = static_cast<ProgressContext*>(opaque);
    if (ctx != nullptr && ctx->service != nullptr) {
      ctx->service->UpdateProgress(ctx->job, phase, completed, total);
    }
  }

  void Run(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      std::shared_ptr<Job> job;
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
        job->snapshot.status = LongVideoJobStatus::kInProgress;
        job->snapshot.progress = 1;
        job->progress_frac = 0.01;
        job->started_at = std::chrono::steady_clock::now();
        job->last_step_at = {};
        job->logged_phase.clear();
        job->logged_bucket = -1;
        if (!Persist(job->snapshot)) {
          active.reset();
          WipeRequestSecrets(&job->request);
          job->snapshot.status = LongVideoJobStatus::kFailed;
          job->snapshot.completed_at = options.now();
          job->snapshot.expires_at =
              job->snapshot.completed_at + options.artifact_ttl.count();
          job->snapshot.error_code = "storage_error";
          job->snapshot.error_message = "cannot persist long-video job state";
          (void)Persist(job->snapshot);
          condition.notify_all();
          continue;
        }
      }
      const auto start_time = job->started_at;
      Logger::Info(
          "long_video",
          "job=" + job->snapshot.id + " event=started size=" +
              job->request.size + " segments=" +
              std::to_string(job->snapshot.segment_count) + " frames=" +
              std::to_string(job->snapshot.total_frames) + " steps=" +
              std::to_string(job->request.parameters.evaluations) + " seed=" +
              std::to_string(job->request.seed) + " " + Logger::MemoryStatus());

      ext::LongVideoRequest gen_req{
          .model_root = options.model_root,
          .source_manifest = options.source_manifest,
          .output_path = job->directory / "output.mp4",
          .negative_prompt = {},
          .seed = job->request.seed,
          .parameters = job->request.parameters,
          .first_frame_path = job->first_frame_path,
          .last_frame_path = job->last_frame_path,
          .reference_images = job->shared_ref_image_paths,
          .reference_audios = job->shared_ref_audio_paths,
          .lock_canvas_to_preset = job->request.lock_canvas_to_preset,
          .checkpoint_directory = job->directory / "checkpoint",
          .resume_from_checkpoint = job->resume_from_checkpoint,
          .loras = job->request.loras,
          .segments = {},
          .audio_continuation = job->request.audio_continuation,
          .overlap_frames = job->request.overlap_frames,
          .ace_music =
              {
                  .enabled = job->request.ace_music.enabled,
                  .model_root = options.music_model_root,
                  .lyrics = {},
                  .caption = {},
                  .language = job->request.ace_music.language,
                  .seed = job->request.ace_music.seed,
              },
          .driving_audio_path = job->driving_audio_path,
          .pin_driven_audio_clean = job->request.pin_driven_audio_clean,
      };
      gen_req.parameters.s3_corrector = false;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        gen_req.negative_prompt = job->request.negative_prompt;
        gen_req.ace_music.lyrics = job->request.ace_music.lyrics;
        gen_req.ace_music.caption = job->request.ace_music.caption;
        gen_req.segments.reserve(job->request.segments.size());
        for (std::size_t i = 0; i < job->request.segments.size(); ++i) {
          const LongVideoSegmentInput& src = job->request.segments[i];
          const StagedSegmentPaths& sp = job->segment_paths[i];
          gen_req.segments.push_back({
              .prompt = src.prompt,
              .negative_prompt = src.negative_prompt,
              .frames = src.frames,
              .seed = src.seed,
              .first_frame_path = sp.first_frame,
              .last_frame_path = sp.last_frame,
              .reference_images = sp.reference_images,
              .reference_audios = sp.reference_audios,
              .cut_transition = src.cut_transition,
          });
        }
      }

      ProgressContext pctx{this, job};
      ext::VideoTelemetry telemetry;
      std::string error;
      bool success = false;
      try {
        std::unique_lock<std::mutex> gpu_guard;
        if (options.gpu_mutex != nullptr) {
          gpu_guard = std::unique_lock<std::mutex>(*options.gpu_mutex);
        }
        success = options.runner(
            gen_req,
            [&] { return job->cancelled.load(std::memory_order_relaxed); },
            OnProgress, &pctx, &telemetry, &error);
      } catch (const std::exception& exc) {
        error = exc.what();
      } catch (...) {
        error = "long-video generation backend failed unexpectedly";
      }

      WipeString(&gen_req.negative_prompt);
      WipeString(&gen_req.ace_music.lyrics);
      WipeString(&gen_req.ace_music.caption);
      for (auto& seg : gen_req.segments) {
        WipeString(&seg.prompt);
        WipeString(&seg.negative_prompt);
      }

      const std::filesystem::path output_mp4 = job->directory / "output.mp4";
      bool output_ready =
          success && !job->cancelled.load(std::memory_order_relaxed) &&
          IsSafeRegularContent(canonical_storage_root, output_mp4);
      if (output_ready && !telemetry.extra_json.empty()) {
        (void)WriteAtomic(job->directory / "telemetry.json",
                          telemetry.extra_json, nullptr);
      }

      LongVideoJobSnapshot snapshot;
      bool deleted = false;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        active.reset();
        deleted = job->deleted;
        if (!deleted) {
          const std::int64_t now_ts = options.now();
          snapshot = job->snapshot;
          snapshot.completed_at = now_ts;
          snapshot.expires_at = now_ts + options.artifact_ttl.count();
          if (output_ready) {
            snapshot.status = LongVideoJobStatus::kCompleted;
            snapshot.progress = 100;
            snapshot.error_code.clear();
            snapshot.error_message.clear();
            WipeRequestSecrets(&job->request);
          } else if (job->pause_requested) {
            snapshot.status = LongVideoJobStatus::kPaused;
            snapshot.completed_at = 0;
            snapshot.expires_at = 0;
            snapshot.error_code.clear();
            snapshot.error_message.clear();
          } else if (job->cancelled.load(std::memory_order_relaxed)) {
            snapshot.status = LongVideoJobStatus::kCancelled;
            snapshot.error_code = "cancelled";
            snapshot.error_message = "long-video generation was cancelled";
            WipeRequestSecrets(&job->request);
          } else {
            snapshot.status = LongVideoJobStatus::kFailed;
            snapshot.error_code = "generation_failed";
            snapshot.error_message =
                error.empty() ? "long-video generation failed" : error;
            WipeRequestSecrets(&job->request);
          }
          (void)Persist(snapshot);
          job->snapshot = snapshot;
          if (snapshot.status == LongVideoJobStatus::kCompleted) {
            job->content_path = output_mp4;
          }
        }
      }
      Logger::Log(
          snapshot.status == LongVideoJobStatus::kFailed ? LogLevel::kError
                                                         : LogLevel::kInfo,
          "long_video",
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
      } else if (snapshot.status != LongVideoJobStatus::kCompleted &&
                 snapshot.status != LongVideoJobStatus::kPaused) {
        std::error_code ignored;
        std::filesystem::remove(output_mp4, ignored);
        std::filesystem::remove_all(job->directory / "checkpoint", ignored);
      }
      condition.notify_all();
    }
  }

  LongVideoJobServiceOptions options;
  std::string provider_id{"minimax-h3"};
  bool ready{false};
  std::string initialization_error;
  std::filesystem::path canonical_storage_root;
  std::mutex mutex;
  std::condition_variable condition;
  std::map<std::string, std::shared_ptr<Job>, std::less<>> jobs;
  std::deque<std::shared_ptr<Job>> queue;
  std::shared_ptr<Job> active;
  std::jthread worker;
};

LongVideoJobService::LongVideoJobService(LongVideoJobServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

LongVideoJobService::~LongVideoJobService() = default;

bool LongVideoJobService::ready() const noexcept {
  return impl_ != nullptr && impl_->ready;
}

std::string LongVideoJobService::initialization_error() const {
  return impl_ == nullptr ? "long-video service is unavailable"
                          : impl_->initialization_error;
}

std::string LongVideoJobService::provider_id() const {
  return impl_ == nullptr ? "minimax-h3" : impl_->provider_id;
}

bool LongVideoJobService::ace_music_available() const noexcept {
  return impl_ != nullptr && !impl_->options.music_model_root.empty();
}

bool LongVideoJobService::serves_model(std::string_view name) const {
  return IsKnownLongVideoModel(name) ||
         std::find(impl_->options.model_aliases.begin(),
                   impl_->options.model_aliases.end(),
                   std::string(name)) != impl_->options.model_aliases.end();
}

std::string LongVideoJobService::normalize_model(std::string_view name) const {
  if (IsKnownLongVideoModel(name)) {
    return std::string(name);
  }
  if (!serves_model(name)) {
    return std::string(name);
  }
  return "minimax-h3";
}

const std::vector<ext::VideoLora>& LongVideoJobService::default_loras() const {
  return impl_->options.default_loras;
}

std::optional<std::filesystem::path> LongVideoJobService::FindLora(
    std::string_view name) const {
  for (const auto& [entry_name, path] : impl_->options.lora_files) {
    if (entry_name == name) {
      return path;
    }
  }
  return std::nullopt;
}

LongVideoJobCreateResult LongVideoJobService::Create(
    const LongVideoJobRequest& request) {
  if (!ready()) {
    return {.result = LongVideoJobResult::kIoError,
            .job = std::nullopt,
            .error = initialization_error()};
  }
  if (!IsKnownLongVideoModel(request.model) || request.segments.empty() ||
      request.segments.size() > kMaxLongVideoSegments) {
    return {.result = LongVideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "invalid long-video model or segment count"};
  }
  if (request.ace_music.enabled && !ace_music_available()) {
    return {.result = LongVideoJobResult::kInvalid,
            .job = std::nullopt,
            .error =
                "ACE-Music audio replacement is not configured on this server "
                "(start with --music-model DIR)"};
  }
  if (request.ace_music.enabled && !request.driving_audio_bytes.empty()) {
    return {.result = LongVideoJobResult::kInvalid,
            .job = std::nullopt,
            .error =
                "cannot combine ace_music.enabled with uploaded driving_audio"};
  }
  int total_frames = 0;
  for (std::size_t i = 0; i < request.segments.size(); ++i) {
    const auto& seg = request.segments[i];
    if (seg.prompt.empty() || seg.prompt.find('\0') != std::string::npos ||
        seg.frames < 5 || seg.frames > 345) {
      return {.result = LongVideoJobResult::kInvalid,
              .job = std::nullopt,
              .error = "invalid prompt or frame count in segment " +
                       std::to_string(i)};
    }
    total_frames += seg.frames;
  }
  if (total_frames > kMaxLongVideoFrames) {
    return {.result = LongVideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "total long-video duration exceeds 10 minutes (600 s)"};
  }

  std::unique_lock<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  const std::size_t queued =
      impl_->queue.size() + (impl_->active != nullptr ? 1U : 0U);
  if (queued >= impl_->options.queue_capacity + 1U) {
    return {.result = LongVideoJobResult::kQueueFull,
            .job = std::nullopt,
            .error = "long-video generation queue is full"};
  }

  const std::string id = impl_->options.id_factory();
  if (!IsLongVideoId(id) || impl_->jobs.contains(id)) {
    return {.result = LongVideoJobResult::kIoError,
            .job = std::nullopt,
            .error = "cannot allocate unique long-video job id"};
  }

  auto job = std::make_shared<Impl::Job>();
  job->directory = impl_->options.storage_root / id;
  job->request = request;
  job->snapshot.id = id;
  job->snapshot.status = LongVideoJobStatus::kQueued;
  job->snapshot.progress = 0;
  job->snapshot.created_at = impl_->options.now();
  job->snapshot.model = request.model;
  job->snapshot.size = request.size;
  job->snapshot.segment_count = static_cast<int>(request.segments.size());
  job->snapshot.total_frames = total_frames;
  job->snapshot.total_seconds = static_cast<double>(total_frames) / 24.0;
  job->snapshot.audio_continuation = request.audio_continuation;
  job->snapshot.ace_music_enabled = request.ace_music.enabled;
  job->snapshot.driving_audio_enabled = !request.driving_audio_bytes.empty();

  std::string stage_err;
  const auto cleanup_dir = [&]() {
    std::error_code ignored;
    std::filesystem::remove_all(job->directory, ignored);
  };
  if (!request.first_frame_bytes.empty()) {
    job->first_frame_path = job->directory / "first_frame.img";
    if (!WriteBytesAtomic(job->first_frame_path, request.first_frame_bytes,
                          &stage_err)) {
      cleanup_dir();
      return {.result = LongVideoJobResult::kIoError,
              .job = std::nullopt,
              .error = stage_err};
    }
  }
  if (!request.last_frame_bytes.empty()) {
    job->last_frame_path = job->directory / "last_frame.img";
    if (!WriteBytesAtomic(job->last_frame_path, request.last_frame_bytes,
                          &stage_err)) {
      cleanup_dir();
      return {.result = LongVideoJobResult::kIoError,
              .job = std::nullopt,
              .error = stage_err};
    }
  }
  for (std::size_t i = 0; i < request.reference_image_bytes.size(); ++i) {
    const std::filesystem::path p =
        job->directory / ("shared_ref_img_" + std::to_string(i) + ".img");
    if (!WriteBytesAtomic(p, request.reference_image_bytes[i], &stage_err)) {
      cleanup_dir();
      return {.result = LongVideoJobResult::kIoError,
              .job = std::nullopt,
              .error = stage_err};
    }
    job->shared_ref_image_paths.push_back(p);
  }
  for (std::size_t i = 0; i < request.reference_audio_bytes.size(); ++i) {
    const std::filesystem::path p =
        job->directory / ("shared_ref_aud_" + std::to_string(i) + ".aud");
    if (!WriteBytesAtomic(p, request.reference_audio_bytes[i], &stage_err)) {
      cleanup_dir();
      return {.result = LongVideoJobResult::kIoError,
              .job = std::nullopt,
              .error = stage_err};
    }
    job->shared_ref_audio_paths.push_back(p);
  }
  if (!request.driving_audio_bytes.empty()) {
    job->driving_audio_path = job->directory / "driving_audio.aud";
    if (!WriteBytesAtomic(job->driving_audio_path, request.driving_audio_bytes,
                          &stage_err)) {
      cleanup_dir();
      return {.result = LongVideoJobResult::kIoError,
              .job = std::nullopt,
              .error = stage_err};
    }
  }
  job->segment_paths.resize(request.segments.size());
  for (std::size_t k = 0; k < request.segments.size(); ++k) {
    const LongVideoSegmentInput& seg = request.segments[k];
    auto& sp = job->segment_paths[k];
    const std::string pfx = "seg_" + std::to_string(k) + "_";
    if (!seg.first_frame_bytes.empty()) {
      sp.first_frame = job->directory / (pfx + "first_frame.img");
      if (!WriteBytesAtomic(sp.first_frame, seg.first_frame_bytes,
                            &stage_err)) {
        cleanup_dir();
        return {.result = LongVideoJobResult::kIoError,
                .job = std::nullopt,
                .error = stage_err};
      }
    }
    if (!seg.last_frame_bytes.empty()) {
      sp.last_frame = job->directory / (pfx + "last_frame.img");
      if (!WriteBytesAtomic(sp.last_frame, seg.last_frame_bytes, &stage_err)) {
        cleanup_dir();
        return {.result = LongVideoJobResult::kIoError,
                .job = std::nullopt,
                .error = stage_err};
      }
    }
    for (std::size_t i = 0; i < seg.reference_image_bytes.size(); ++i) {
      const std::filesystem::path p =
          job->directory / (pfx + "ref_img_" + std::to_string(i) + ".img");
      if (!WriteBytesAtomic(p, seg.reference_image_bytes[i], &stage_err)) {
        cleanup_dir();
        return {.result = LongVideoJobResult::kIoError,
                .job = std::nullopt,
                .error = stage_err};
      }
      sp.reference_images.push_back(p);
    }
    for (std::size_t i = 0; i < seg.reference_audio_bytes.size(); ++i) {
      const std::filesystem::path p =
          job->directory / (pfx + "ref_aud_" + std::to_string(i) + ".aud");
      if (!WriteBytesAtomic(p, seg.reference_audio_bytes[i], &stage_err)) {
        cleanup_dir();
        return {.result = LongVideoJobResult::kIoError,
                .job = std::nullopt,
                .error = stage_err};
      }
      sp.reference_audios.push_back(p);
    }
  }
  // Free staged raw bytes from RAM now that files are persisted in job dir.
  job->request.first_frame_bytes.clear();
  job->request.last_frame_bytes.clear();
  job->request.reference_image_bytes.clear();
  job->request.reference_audio_bytes.clear();
  job->request.driving_audio_bytes.clear();
  for (auto& seg : job->request.segments) {
    seg.first_frame_bytes.clear();
    seg.last_frame_bytes.clear();
    seg.reference_image_bytes.clear();
    seg.reference_audio_bytes.clear();
  }

  if (!impl_->Persist(job->snapshot, &stage_err)) {
    cleanup_dir();
    return {.result = LongVideoJobResult::kIoError,
            .job = std::nullopt,
            .error = stage_err};
  }
  const LongVideoJobSnapshot snap = job->snapshot;
  impl_->jobs.emplace(id, job);
  impl_->queue.push_back(std::move(job));
  lock.unlock();
  Logger::Info("long_video",
               "job=" + snap.id + " event=queued size=" + snap.size +
                   " segments=" + std::to_string(snap.segment_count) +
                   " frames=" + std::to_string(snap.total_frames) + " " +
                   Logger::MemoryStatus());
  impl_->condition.notify_one();
  return {.result = LongVideoJobResult::kOk, .job = snap, .error = {}};
}

LongVideoJobLookupResult LongVideoJobService::Get(std::string_view id) {
  if (!ready() || !IsLongVideoId(id)) {
    return {.result = LongVideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "long-video job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  auto it = impl_->jobs.find(id);
  if (it == impl_->jobs.end()) {
    return {.result = LongVideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "long-video job not found"};
  }
  return {.result = LongVideoJobResult::kOk,
          .job = it->second->snapshot,
          .error = {}};
}

LongVideoJobContentResult LongVideoJobService::Content(std::string_view id) {
  if (!ready() || !IsLongVideoId(id)) {
    return {.result = LongVideoJobResult::kNotFound,
            .content = std::nullopt,
            .error = "long-video job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  auto it = impl_->jobs.find(id);
  if (it == impl_->jobs.end()) {
    return {.result = LongVideoJobResult::kNotFound,
            .content = std::nullopt,
            .error = "long-video job not found"};
  }
  if (it->second->snapshot.status != LongVideoJobStatus::kCompleted) {
    return {.result = LongVideoJobResult::kNotReady,
            .content = std::nullopt,
            .error = "long-video content is not ready"};
  }
  std::uint64_t bytes = 0;
  if (!IsSafeRegularContent(impl_->canonical_storage_root,
                            it->second->content_path, &bytes)) {
    return {.result = LongVideoJobResult::kIoError,
            .content = std::nullopt,
            .error = "long-video content is unavailable"};
  }
  return {.result = LongVideoJobResult::kOk,
          .content =
              LongVideoJobContent{
                  .path = it->second->content_path,
                  .media_type = "video/mp4",
                  .bytes = bytes,
              },
          .error = {}};
}

LongVideoJobLookupResult LongVideoJobService::Pause(std::string_view id) {
  if (!ready() || !IsLongVideoId(id)) {
    return {.result = LongVideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "long-video job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  auto it = impl_->jobs.find(id);
  if (it == impl_->jobs.end()) {
    return {.result = LongVideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "long-video job not found"};
  }
  auto& job = it->second;
  if (job->snapshot.status != LongVideoJobStatus::kInProgress) {
    return {.result = LongVideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "only an in-progress long-video job can be paused"};
  }
  job->pause_requested = true;
  job->cancelled.store(true, std::memory_order_relaxed);
  return {.result = LongVideoJobResult::kOk, .job = job->snapshot, .error = {}};
}

LongVideoJobLookupResult LongVideoJobService::Resume(std::string_view id) {
  if (!ready() || !IsLongVideoId(id)) {
    return {.result = LongVideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "long-video job not found"};
  }
  std::unique_lock<std::mutex> lock(impl_->mutex);
  auto it = impl_->jobs.find(id);
  if (it == impl_->jobs.end()) {
    return {.result = LongVideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "long-video job not found"};
  }
  auto& job = it->second;
  if (job->snapshot.status != LongVideoJobStatus::kPaused) {
    return {.result = LongVideoJobResult::kInvalid,
            .job = std::nullopt,
            .error = "only a paused long-video job can be resumed"};
  }
  const std::size_t queued =
      impl_->queue.size() + (impl_->active != nullptr ? 1U : 0U);
  if (queued >= impl_->options.queue_capacity + 1U) {
    return {.result = LongVideoJobResult::kQueueFull,
            .job = std::nullopt,
            .error = "long-video generation queue is full"};
  }
  job->pause_requested = false;
  job->cancelled.store(false, std::memory_order_relaxed);
  job->resume_from_checkpoint = true;
  job->snapshot.status = LongVideoJobStatus::kQueued;
  (void)impl_->Persist(job->snapshot);
  const LongVideoJobSnapshot snap = job->snapshot;
  impl_->queue.push_back(job);
  lock.unlock();
  impl_->condition.notify_one();
  return {.result = LongVideoJobResult::kOk, .job = snap, .error = {}};
}

LongVideoJobLookupResult LongVideoJobService::Delete(std::string_view id) {
  if (!ready() || !IsLongVideoId(id)) {
    return {.result = LongVideoJobResult::kNotFound,
            .job = std::nullopt,
            .error = "long-video job not found"};
  }
  std::filesystem::path dir_to_remove;
  LongVideoJobSnapshot snap;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    auto it = impl_->jobs.find(id);
    if (it == impl_->jobs.end()) {
      return {.result = LongVideoJobResult::kNotFound,
              .job = std::nullopt,
              .error = "long-video job not found"};
    }
    auto job = it->second;
    snap = job->snapshot;
    job->deleted = true;
    job->cancelled.store(true, std::memory_order_relaxed);
    WipeRequestSecrets(&job->request);
    const bool is_active = (impl_->active == job);
    std::erase(impl_->queue, job);
    impl_->jobs.erase(it);
    if (!is_active) {
      dir_to_remove = job->directory;
    }
  }
  if (!dir_to_remove.empty()) {
    std::error_code ignored;
    std::filesystem::remove_all(dir_to_remove, ignored);
  }
  return {.result = LongVideoJobResult::kOk, .job = snap, .error = {}};
}

}  // namespace gufo::server
