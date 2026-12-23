#include "src/models/minimax_h3/long_video.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/registry.hpp>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/long_video_api.hpp"
#include "src/core/json.hpp"
#include "src/models/minimax_h3/probe.hpp"

namespace {

using gufo::ext::LongVideoRequest;
using gufo::ext::VideoProgress;
using gufo::ext::VideoTelemetry;
using gufo::server::HandleLongVideoApiRequest;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using gufo::server::IsLongVideoApiPath;
using gufo::server::LongVideoJobService;
using gufo::server::LongVideoJobServiceOptions;

// Minimal valid 1x1 PNG encoded as base64 data URL.
constexpr std::string_view kTinyPngDataUrl =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ"
    "/pLvAAAAAElFTkSuQmCC";

// Minimal base64 WAV-like dummy audio payload for API staging tests.
constexpr std::string_view kTinyAudioDataUrl =
    "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0"
    "YQAAAAA=";

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL long_video_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

std::string NextLongId() {
  static std::atomic_uint64_t counter{0};
  std::ostringstream output;
  output << "long_video_" << std::setw(24) << std::setfill('0') << std::hex
         << counter.fetch_add(1, std::memory_order_relaxed) + 1;
  return output.str();
}

class FakeLongRunner {
public:
  explicit FakeLongRunner(bool blocked = false) : blocked_(blocked) {}

  bool Run(const LongVideoRequest& request,
           const gufo::ext::CancellationCheck& cancellation,
           VideoProgress progress, void* progress_opaque,
           VideoTelemetry* telemetry, std::string* error) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      ++calls_;
      latest_ = request;
    }
    cv_.notify_all();
    progress("prompt", 1, 1, progress_opaque);
    progress("seg 1/3 denoiser", 1, 2, progress_opaque);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      while (blocked_ && !released_ && (!cancellation || !cancellation())) {
        cv_.wait_for(lock, std::chrono::milliseconds(5));
      }
    }
    if (cancellation && cancellation()) {
      if (error != nullptr) {
        *error = "cancelled";
      }
      return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(request.output_path.parent_path(), ec);
    std::ofstream out(request.output_path, std::ios::binary);
    out << "fake-long-mp4-bytes-0123456789";
    if (telemetry != nullptr) {
      telemetry->extra_json = "{\"ok\":true}\n";
    }
    return true;
  }

  void WaitForCall() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, std::chrono::seconds(5), [&] { return calls_ > 0; });
  }

  void Release() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      released_ = true;
    }
    cv_.notify_all();
  }

  LongVideoRequest latest() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
  }

private:
  bool blocked_{false};
  bool released_{false};
  int calls_{0};
  LongVideoRequest latest_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
};

void RegisterTestProvider() {
  if (gufo::ext::FindVideoProvider("minimax-h3") != nullptr) {
    return;
  }
  gufo::ext::RegisterVideoProvider({
      .id = "minimax-h3",
      .probe = &gufo::models::minimax_h3::ProbeMinimaxH3,
      .resolve = &gufo::models::minimax_h3::ResolveMinimaxH3Artifacts,
      .create = nullptr,
      .resolve_preset = &gufo::models::minimax_h3::ResolvePreset,
      .resolve_duration_frames = &gufo::models::minimax_h3::ResolveDuration,
      .validate_parameters = &gufo::models::minimax_h3::ValidateParameters,
      .parameters_json = &gufo::models::minimax_h3::ParametersJson,
      .telemetry_json = &gufo::models::minimax_h3::TelemetryJson,
  });
}

void TestPlannerAndTenMinuteLimit() {
  using gufo::minimax_h3::PlanLongVideoSegments;
  using gufo::minimax_h3::ResolveGenerationPreset;
  auto preset = ResolveGenerationPreset("exact");
  Check(preset.has_value(), "exact preset resolves");

  // 1. Default audio_continuation=true adds 17-frame overlap on segments > 0.
  gufo::minimax_h3::LongVideoRequest req;
  req.parameters = *preset;
  req.audio_continuation = true;
  req.overlap_frames = 17;
  req.segments = {
      {.prompt = "seg 0 fox in snow", .frames = 124},
      {.prompt = "seg 1 ocean waves", .frames = 124},
      {.prompt = "seg 2 city night", .frames = 345},
  };
  std::string err;
  auto plan = PlanLongVideoSegments(req, &err);
  Check(plan.has_value(), "plan succeeded: " + err);
  Check(plan->size() == 3U, "3 planned segments");
  Check((*plan)[0].generate_frames == 124 && (*plan)[0].overlap_frames == 0 &&
            (*plan)[0].output_frames == 124,
        "seg 0 has no overlap");
  Check((*plan)[1].generate_frames == 141 && (*plan)[1].overlap_frames == 17 &&
            (*plan)[1].output_frames == 124 &&
            (*plan)[1].audio_overlap_latents == 28,
        "seg 1 extends by 17 overlap frames (28 audio latents)");
  Check((*plan)[2].generate_frames == 345 && (*plan)[2].overlap_frames == 17 &&
            (*plan)[2].output_frames == 328,
        "seg 2 caps at 345 frames and trims 17 overlap frames");

  // 2. audio_continuation=false disables overlap.
  req.audio_continuation = false;
  plan = PlanLongVideoSegments(req, &err);
  Check(plan.has_value(), "plan without audio_continuation succeeded");
  Check((*plan)[1].overlap_frames == 0 && (*plan)[1].generate_frames == 124,
        "no overlap when audio_continuation is false");

  // 3. ACE-Music enabled uses zero overlap and monotonic audio_start_latent.
  req.audio_continuation = true;
  req.ace_music.enabled = true;
  plan = PlanLongVideoSegments(req, &err);
  Check(plan.has_value(), "plan with ACE-Music succeeded");
  Check((*plan)[1].overlap_frames == 0 && (*plan)[1].audio_start_latent > 0 &&
            (*plan)[2].audio_start_latent > (*plan)[1].audio_start_latent,
        "ACE-Music slices continuous audio latents monotonically");

  // 4. 10-minute (14400 frames) ceiling: 41 * 345 = 14145 <= 14400 accepted;
  //    42 * 345 = 14490 > 14400 rejected.
  gufo::minimax_h3::LongVideoRequest max_ok;
  max_ok.parameters = *preset;
  max_ok.audio_continuation = false;
  for (int i = 0; i < 41; ++i) {
    max_ok.segments.push_back(
        {.prompt = "seg " + std::to_string(i), .frames = 345});
  }
  Check(PlanLongVideoSegments(max_ok, &err).has_value(),
        "41x345 (589.4s <= 10 min) accepted");
  max_ok.segments.push_back({.prompt = "overflow", .frames = 345});
  Check(!PlanLongVideoSegments(max_ok, &err).has_value(),
        "42x345 (603.75s > 10 min) rejected");
}

void TestApiSeparationAndLifecycle() {
  // Path separation from /v1/videos.
  Check(IsLongVideoApiPath("/v1/long-videos"), "/v1/long-videos matches");
  Check(IsLongVideoApiPath("/v1/long-videos/long_video_0123"),
        "/v1/long-videos/{id} matches");
  Check(!IsLongVideoApiPath("/v1/videos"),
        "/v1/videos MUST NOT match long-video API");
  Check(!IsLongVideoApiPath("/v1/videos/video_0123"),
        "/v1/videos/{id} MUST NOT match long-video API");

  const std::filesystem::path tmp_root =
      std::filesystem::temp_directory_path() / "gufo-long-video-api-test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_root, ec);

  FakeLongRunner runner;
  LongVideoJobService service({
      .model_root = tmp_root / "model",
      .source_manifest = tmp_root / "manifest.json",
      .storage_root = tmp_root / "jobs",
      .music_model_root = {},  // No --music-model configured here.
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::seconds(3600),
      .validate_model_inventory = false,
      .id_factory = &NextLongId,
      .runner =
          [&](const LongVideoRequest& req,
              const gufo::ext::CancellationCheck& cancel,
              VideoProgress progress, void* opaque, VideoTelemetry* telem,
              std::string* err) {
            return runner.Run(req, cancel, progress, opaque, telem, err);
          },
  });
  Check(service.ready(),
        "LongVideoJobService ready: " + service.initialization_error());
  Check(!service.ace_music_available(), "ACE-Music disabled without model dir");

  // 1. Rejects s3_corrector inside gufo options.
  {
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/long-videos";
    req.headers.emplace_back("content-type", "application/json");
    req.body = R"({
      "model": "minimax-h3",
      "segments": [{"prompt": "hello", "seconds": 5}],
      "gufo": {"s3_corrector": true}
    })";
    const HttpResponse resp = HandleLongVideoApiRequest(req, service);
    Check(resp.status == 400, "s3_corrector rejected in /v1/long-videos");
  }

  // 2. Rejects ace_music.enabled=true when server lacks --music-model.
  {
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/long-videos";
    req.headers.emplace_back("content-type", "application/json");
    req.body = R"({
      "model": "minimax-h3",
      "segments": [{"prompt": "singer on stage", "seconds": 5}],
      "ace_music": {"enabled": true, "lyrics": "la la la"}
    })";
    const HttpResponse resp = HandleLongVideoApiRequest(req, service);
    Check(resp.status == 400,
          "ace_music enabled rejected when --music-model not set");
  }

  // 3. Valid 3-segment request with distinct prompts, distinct negative
  //    prompts, separate shared + per-segment image & audio references,
  //    defaults audio_continuation=true and ace_music=false.
  std::string job_id;
  {
    gufo::json::Value body = gufo::json::Value::object();
    body["model"] = "minimax-h3";
    body["size"] = "512x512";
    body["negative_prompt"] = "shared negative";
    gufo::json::Value shared_imgs = gufo::json::Value::array();
    shared_imgs.push_back(std::string(kTinyPngDataUrl));
    body["reference_images"] = std::move(shared_imgs);
    gufo::json::Value shared_auds = gufo::json::Value::array();
    shared_auds.push_back(std::string(kTinyAudioDataUrl));
    body["reference_audios"] = std::move(shared_auds);

    gufo::json::Value segs = gufo::json::Value::array();
    {
      gufo::json::Value s0 = gufo::json::Value::object();
      s0["prompt"] = "Segment zero: red fox in snow";
      s0["negative_prompt"] = "neg zero";
      s0["seconds"] = 5;
      gufo::json::Value imgs = gufo::json::Value::array();
      imgs.push_back(std::string(kTinyPngDataUrl));
      s0["reference_images"] = std::move(imgs);
      segs.push_back(std::move(s0));
    }
    {
      gufo::json::Value s1 = gufo::json::Value::object();
      s1["prompt"] = "Segment one: ocean waves crashing";
      s1["negative_prompt"] = "neg one";
      s1["seconds"] = 5;
      gufo::json::Value auds = gufo::json::Value::array();
      auds.push_back(std::string(kTinyAudioDataUrl));
      s1["reference_audios"] = std::move(auds);
      segs.push_back(std::move(s1));
    }
    {
      gufo::json::Value s2 = gufo::json::Value::object();
      s2["prompt"] = "Segment two: neon city skyline";
      s2["seconds"] = 5;
      s2["cut_transition"] = true;
      segs.push_back(std::move(s2));
    }
    body["segments"] = std::move(segs);

    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/long-videos";
    req.headers.emplace_back("content-type", "application/json");
    req.body = body.dump();
    const HttpResponse resp = HandleLongVideoApiRequest(req, service);
    Check(resp.status == 202, "3-segment POST /v1/long-videos accepted, got " +
                                  std::to_string(resp.status) + ": " +
                                  resp.body);
    const auto parsed = gufo::json::parse(resp.body);
    job_id = parsed.member_str("id");
    Check(job_id.starts_with("long_video_"), "id uses long_video_ prefix");
    const auto* ac_v = parsed.find("audio_continuation");
    const auto* am_v = parsed.find("ace_music_enabled");
    Check(ac_v != nullptr && ac_v->is_bool() && ac_v->as_bool(),
          "audio_continuation defaults to true");
    Check(am_v != nullptr && am_v->is_bool() && !am_v->as_bool(),
          "ace_music_enabled defaults to false");
    Check(static_cast<int>(parsed.member_double("segment_count", 0)) == 3,
          "segment_count is 3");
  }

  // Wait for completion.
  for (int i = 0; i < 200; ++i) {
    HttpRequest get_req;
    get_req.method = "GET";
    get_req.path = "/v1/long-videos/" + job_id;
    const HttpResponse r = HandleLongVideoApiRequest(get_req, service);
    Check(r.status == 200, "GET job succeeded");
    const auto j = gufo::json::parse(r.body);
    if (j.member_str("status") == "completed") {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  // Verify the backend runner received distinct per-segment prompts, negative
  // prompts, and separated shared + per-segment image & audio references!
  const LongVideoRequest captured = runner.latest();
  Check(captured.audio_continuation, "runner got audio_continuation=true");
  Check(!captured.ace_music.enabled, "runner got ace_music.enabled=false");
  Check(captured.parameters.s3_corrector.has_value() &&
            !*captured.parameters.s3_corrector,
        "s3_corrector forced false");
  Check(captured.reference_images.size() == 1U, "1 shared image ref staged");
  Check(captured.reference_audios.size() == 1U, "1 shared audio ref staged");
  Check(captured.segments.size() == 3U, "3 segments delivered");
  Check(captured.segments[0].prompt == "Segment zero: red fox in snow",
        "seg 0 prompt exact");
  Check(captured.segments[1].prompt == "Segment one: ocean waves crashing",
        "seg 1 prompt exact");
  Check(captured.segments[2].prompt == "Segment two: neon city skyline",
        "seg 2 prompt exact");
  Check(captured.segments[0].negative_prompt == "neg zero",
        "seg 0 negative prompt exact");
  Check(captured.segments[1].negative_prompt == "neg one",
        "seg 1 negative prompt exact");
  Check(captured.segments[2].negative_prompt.empty(),
        "seg 2 inherits shared negative prompt");
  Check(captured.segments[0].reference_images.size() == 1U &&
            captured.segments[0].reference_audios.empty(),
        "seg 0 has 1 additional image ref, 0 audio refs");
  Check(captured.segments[1].reference_images.empty() &&
            captured.segments[1].reference_audios.size() == 1U,
        "seg 1 has 0 additional image refs, 1 audio ref");
  Check(captured.segments[2].cut_transition, "seg 2 cut_transition preserved");

  // Verify GET content + Range + DELETE.
  {
    HttpRequest req;
    req.method = "GET";
    req.path = "/v1/long-videos/" + job_id + "/content";
    const HttpResponse r = HandleLongVideoApiRequest(req, service);
    Check(r.status == 200 && r.body == "fake-long-mp4-bytes-0123456789",
          "GET /content returns generated MP4");
  }
  {
    HttpRequest req;
    req.method = "GET";
    req.path = "/v1/long-videos/" + job_id + "/content";
    req.headers.emplace_back("range", "bytes=0-3");
    const HttpResponse r = HandleLongVideoApiRequest(req, service);
    Check(r.status == 206 && r.body == "fake", "Range 206 works");
  }
  {
    HttpRequest req;
    req.method = "DELETE";
    req.path = "/v1/long-videos/" + job_id;
    const HttpResponse r = HandleLongVideoApiRequest(req, service);
    Check(r.status == 200, "DELETE succeeds");
  }

  // 4. Verify ACE-Music accepted when --music-model is configured.
  {
    FakeLongRunner ace_runner;
    LongVideoJobService ace_service({
        .model_root = tmp_root / "model",
        .source_manifest = tmp_root / "manifest.json",
        .storage_root = tmp_root / "jobs-ace",
        .music_model_root = tmp_root / "ace-music-model",
        .queue_capacity = 1,
        .artifact_ttl = std::chrono::seconds(3600),
        .validate_model_inventory = false,
        .id_factory = &NextLongId,
        .runner =
            [&](const LongVideoRequest& req,
                const gufo::ext::CancellationCheck& cancel,
                VideoProgress progress, void* opaque, VideoTelemetry* telem,
                std::string* err) {
              return ace_runner.Run(req, cancel, progress, opaque, telem, err);
            },
    });
    Check(ace_service.ace_music_available(),
          "ACE-Music available with --music-model");
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/long-videos";
    req.headers.emplace_back("content-type", "application/json");
    req.body = R"({
      "model": "minimax-h3",
      "audio_continuation": false,
      "ace_music": {
        "enabled": true,
        "lyrics": "[Verse]\nSinging under neon lights",
        "caption": "upbeat synth pop female vocals",
        "language": "en",
        "seed": 77
      },
      "segments": [
        {"prompt": "close-up singer under neon stage lights", "seconds": 5}
      ]
    })";
    const HttpResponse resp = HandleLongVideoApiRequest(req, ace_service);
    Check(resp.status == 202,
          "ACE-Music request accepted when --music-model set: " + resp.body);
    ace_runner.WaitForCall();
    const LongVideoRequest ace_req = ace_runner.latest();
    Check(!ace_req.audio_continuation, "audio_continuation=false honored");
    Check(ace_req.ace_music.enabled, "ace_music.enabled=true honored");
    Check(ace_req.ace_music.model_root == tmp_root / "ace-music-model",
          "music_model_root passed to runner");
    Check(ace_req.ace_music.lyrics == "[Verse]\nSinging under neon lights",
          "ACE-Music lyrics delivered");
    Check(ace_req.ace_music.seed == 77U, "ACE-Music seed delivered");
  }

  std::filesystem::remove_all(tmp_root, ec);
}

}  // namespace

int main() {
  RegisterTestProvider();
  TestPlannerAndTenMinuteLimit();
  TestApiSeparationAndLifecycle();
  std::cout << "PASS long_video_test\n";
  return 0;
}
