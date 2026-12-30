#include "src/cli/serve/video_jobs.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/registry.hpp>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/core/platform/os_info.hpp"

namespace {

using gufo::ext::CancellationCheck;
using gufo::ext::VideoProgress;
using gufo::ext::VideoRequest;
using gufo::ext::VideoTelemetry;
using gufo::server::VideoJobRequest;
using gufo::server::VideoJobResult;
using gufo::server::VideoJobService;
using gufo::server::VideoJobServiceOptions;
using gufo::server::VideoJobStatus;

gufo::ext::VideoParameters ResolveGenerationPreset(std::string_view preset) {
  const auto* provider = gufo::ext::FindVideoProvider("minimax-h3");
  if (provider && provider->resolve_preset) {
    auto res = provider->resolve_preset(preset, nullptr);
    if (res) {
      return std::move(*res);
    }
  }
  return {};
}

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL video_jobs_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

struct FakeRunner {
  std::mutex mutex;
  std::condition_variable condition;
  int calls{0};
  bool release{false};
  std::vector<VideoRequest> requests;

  bool Run(const VideoRequest& request, const CancellationCheck& cancellation,
           VideoProgress progress, void* progress_opaque,
           VideoTelemetry* telemetry, std::string* error) {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      ++calls;
      requests.push_back(request);
    }
    condition.notify_all();
    progress("inventory", 1, 1, progress_opaque);
    progress("prompt", 1, 1, progress_opaque);
    progress("denoiser", 2, 4, progress_opaque);
    progress("video_vae", 1, 1, progress_opaque);
    {
      std::unique_lock<std::mutex> lock(mutex);
      while (!release && (!cancellation || !cancellation())) {
        condition.wait_for(lock, std::chrono::milliseconds(5));
      }
    }
    if (cancellation && cancellation()) {
      if (error != nullptr) {
        *error = "cancelled";
      }
      return false;
    }
    std::error_code filesystem_error;
    if (request.parameters.mux) {
      std::filesystem::create_directories(request.output_path.parent_path(),
                                          filesystem_error);
      std::ofstream output(request.output_path, std::ios::binary);
      output << "fake-mp4-content";
    } else {
      std::filesystem::create_directories(request.frames_directory,
                                          filesystem_error);
      const int frame = request.parameters.selected_frames.front();
      std::ostringstream filename;
      filename << "frame-" << std::setw(4) << std::setfill('0') << frame
               << ".ppm";
      std::ofstream output(request.frames_directory / filename.str(),
                           std::ios::binary);
      output << "P6\n1 1\n255\nabc";
    }
    if (filesystem_error) {
      if (error != nullptr) {
        *error = filesystem_error.message();
      }
      return false;
    }
    if (telemetry != nullptr) {
      telemetry->prompt_tokens = 6;
      telemetry->extra_json =
          R"({"schema":"gufo.minimax-h3-generation-telemetry.v1","denoiser":{"forward_ms":[1.0, 2.0]}})";
    }
    return true;
  }

  void WaitForCalls(int expected) {
    std::unique_lock<std::mutex> lock(mutex);
    if (!condition.wait_for(lock, std::chrono::seconds(5),
                            [&] { return calls >= expected; })) {
      Fail("timed out waiting for fake video runner");
    }
  }

  void Release() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release = true;
    }
    condition.notify_all();
  }
};

std::string NextId() {
  static int counter = 0;
  ++counter;
  std::ostringstream output;
  output << "video_" << std::setw(24) << std::setfill('0') << std::hex
         << counter;
  return output.str();
}

VideoJobRequest Mp4Request(std::string prompt = "A red fox") {
  auto parameters = ResolveGenerationPreset("fast");
  return {
      .model = "minimax-h3",
      .prompt = std::move(prompt),
      .size = "512x512",
      .seconds = "1",
      .output_format = "mp4",
      .parameters = std::move(parameters),
      .seed = 42,
  };
}

template<typename Predicate>
void WaitUntil(Predicate predicate, std::string_view message) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  Fail(std::string(message));
}

std::string ReadAll(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}

void WriteCompletedJob(const std::filesystem::path& directory,
                       std::string_view id, std::string_view format = "mp4") {
  std::filesystem::create_directories(directory);
  std::ofstream metadata(directory / "job.json");
  metadata << "{\"schema\":\"gufo.video-job.v1\",\"id\":\"" << id
           << "\",\"status\":\"completed\",\"progress\":100,"
              "\"created_at\":3000,\"completed_at\":3001,"
              "\"expires_at\":4000,\"model\":\"minimax-h3\","
              "\"size\":\""
           << (format == "mp4" ? "512x512" : "256x256")
           << "\",\"seconds\":\"1\",\"output_format\":\"" << format
           << "\",\"error\":null}\n";
}

void TestQueueLifecycleAndRecovery(const std::filesystem::path& root) {
  FakeRunner runner;
  std::int64_t now = 1000;
  VideoJobServiceOptions options{
      .model_root = "/private/models/MiniMax-H3",
      .source_manifest = "/private/manifest.json",
      .storage_root = root,
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::seconds(60),
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = [&] { return now; },
      .runner =
          [&](const VideoRequest& request,
              const CancellationCheck& cancellation, VideoProgress progress,
              void* progress_opaque, VideoTelemetry* telemetry,
              std::string* error) {
            return runner.Run(request, cancellation, progress, progress_opaque,
                              telemetry, error);
          },
  };

  std::string completed_id;
  {
    VideoJobService service(options);
    Check(service.ready(), service.initialization_error());
    const auto first = service.Create(Mp4Request("private prompt one"));
    Check(first.result == VideoJobResult::kOk && first.job.has_value(),
          "first video job is admitted");
    const std::string first_id = first.job->id;
    runner.WaitForCalls(1);
    WaitUntil(
        [&] {
          const auto lookup = service.Get(first_id);
          return lookup.job.has_value() &&
                 lookup.job->status == VideoJobStatus::kInProgress &&
                 lookup.job->progress >= 80;
        },
        "first job did not publish expected progress");
    const auto running = service.Get(first_id);
    Check(running.job.has_value() &&
              running.job->status == VideoJobStatus::kInProgress,
          "first job enters in_progress");
    Check(running.job->progress >= 80 && running.job->progress < 100,
          "progress is monotonic and bounded before completion");

    auto longer_request = Mp4Request("private prompt two");
    longer_request.seconds = "14.375";
    longer_request.parameters.frames = 345;
    const auto second = service.Create(longer_request);
    Check(second.result == VideoJobResult::kOk && second.job.has_value(),
          "one queued video job is admitted");
    completed_id = second.job->id;
    const auto saturated = service.Create(Mp4Request("third prompt"));
    Check(saturated.result == VideoJobResult::kQueueFull,
          "bounded queue rejects saturation");

    const auto deleted = service.Delete(first_id);
    Check(deleted.result == VideoJobResult::kOk,
          "active job deletion requests cancellation");
    Check(service.Get(first_id).result == VideoJobResult::kNotFound,
          "deleted active job disappears immediately");
    runner.WaitForCalls(2);
    runner.Release();

    WaitUntil(
        [&] {
          const auto lookup = service.Get(completed_id);
          return lookup.job.has_value() &&
                 lookup.job->status == VideoJobStatus::kCompleted;
        },
        "queued job did not complete");
    const auto completed = service.Get(completed_id);
    Check(completed.job->progress == 100, "completed progress reaches 100");
    const auto content = service.Content(completed_id);
    Check(content.result == VideoJobResult::kOk &&
              content.content.has_value() &&
              content.content->media_type == "video/mp4" &&
              content.content->bytes ==
                  std::string_view("fake-mp4-content").size(),
          "completed MP4 content is retrievable");

    {
      const std::lock_guard<std::mutex> lock(runner.mutex);
      Check(runner.requests.size() == 2, "runner request count");
      const auto& request = runner.requests.back();
      Check(request.parameters.internal_width == 384 &&
                request.parameters.output_width == 512 &&
                request.parameters.evaluations == 19 &&
                request.parameters.active_blocks == 45 &&
                request.parameters.reuse_interval == 2 &&
                request.parameters.frames == 345 && request.seed == 42,
            "server request matches direct fast CLI parameters");
    }
    const std::filesystem::path directory = root / completed_id;
    const std::string metadata = ReadAll(directory / "job.json");
    const std::string parameters = ReadAll(directory / "parameters.json");
    const std::string telemetry = ReadAll(directory / "telemetry.json");
    Check(metadata.find("\"status\":\"completed\"") != std::string::npos &&
              telemetry.find("gufo.minimax-h3-generation-telemetry.v1") !=
                  std::string::npos,
          "completed state is published with telemetry");
    Check(metadata.find("private prompt") == std::string::npos &&
              metadata.find("/private/") == std::string::npos &&
              parameters.find("private prompt") == std::string::npos &&
              parameters.find("/private/") == std::string::npos,
          "persisted job data excludes prompts and private paths");
    std::ofstream(directory / "job.json.gufo-partial-injected") << "incomplete";
  }

  {
    VideoJobService recovered(options);
    Check(recovered.ready(), recovered.initialization_error());
    Check(!std::filesystem::exists(root / completed_id /
                                   "job.json.gufo-partial-injected"),
          "restart removes partial metadata files");
    const auto lookup = recovered.Get(completed_id);
    Check(lookup.job.has_value() &&
              lookup.job->status == VideoJobStatus::kCompleted,
          "completed job survives service restart");
    Check(recovered.Content(completed_id).result == VideoJobResult::kOk,
          "recovered content remains retrievable");
    Check(recovered.Delete(completed_id).result == VideoJobResult::kOk,
          "recovered job can be deleted");
    Check(!std::filesystem::exists(root / completed_id),
          "delete reclaims completed artifacts");
  }
}

void TestPpmAndExpiry(const std::filesystem::path& root) {
  FakeRunner runner;
  runner.release = true;
  std::int64_t now = 2000;
  VideoJobService service({
      .model_root = "/models/h3",
      .source_manifest = "/manifest.json",
      .storage_root = root,
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::seconds(5),
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = [&] { return now; },
      .runner =
          [&](const VideoRequest& request,
              const CancellationCheck& cancellation, VideoProgress progress,
              void* progress_opaque, VideoTelemetry* telemetry,
              std::string* error) {
            return runner.Run(request, cancellation, progress, progress_opaque,
                              telemetry, error);
          },
  });
  auto parameters = ResolveGenerationPreset("dev");
  parameters.selected_frames = {11};
  const auto created = service.Create({
      .model = "minimax-h3",
      .prompt = "diagnostic",
      .size = "256x256",
      .seconds = "1",
      .output_format = "ppm",
      .parameters = parameters,
      .seed = 7,
  });
  Check(created.job.has_value(), "single-frame PPM job admitted");
  const std::string id = created.job->id;
  WaitUntil(
      [&] {
        const auto lookup = service.Get(id);
        return lookup.job.has_value() &&
               lookup.job->status == VideoJobStatus::kCompleted;
      },
      "PPM job did not complete");
  const auto content = service.Content(id);
  Check(content.content.has_value() &&
            content.content->media_type == "image/x-portable-pixmap",
        "diagnostic PPM content type");
  now += 6;
  Check(service.Get(id).result == VideoJobResult::kNotFound,
        "expired job is no longer visible");
  Check(!std::filesystem::exists(root / id), "expired artifacts are reclaimed");
}

void TestValidation(const std::filesystem::path& root) {
  VideoJobService unavailable({
      .model_root = root / "missing-model",
      .source_manifest = root / "missing-manifest.json",
      .storage_root = root / "unavailable",
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::hours(1),
      .validate_model_inventory = true,
      .id_factory = {},
      .now = {},
      .runner = {},
  });
  Check(!unavailable.ready(),
        "invalid checkpoint fails before video request admission");

  VideoJobService service({
      .model_root = "/models/h3",
      .source_manifest = "/manifest.json",
      .storage_root = root,
      .queue_capacity = 1,
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = {},
      .runner = [](const VideoRequest&, const CancellationCheck&, VideoProgress,
                   void*, VideoTelemetry*, std::string*) { return false; },
  });
  Check(service.Create(Mp4Request("")).result == VideoJobResult::kInvalid,
        "empty prompt is rejected");
  Check(service.Create(Mp4Request(std::string("A\0B", 3))).result ==
            VideoJobResult::kInvalid,
        "embedded NUL in prompt is rejected");
  auto invalid = Mp4Request();
  invalid.seconds = "10";
  Check(service.Create(invalid).result == VideoJobResult::kInvalid,
        "job admission rejects seconds/frame mismatch independently of HTTP");
  invalid.parameters.frames = 7230;
  invalid.seconds = "301";
  Check(service.Create(invalid).result == VideoJobResult::kInvalid,
        "job admission rejects alignment beyond the 300-second limit");
  invalid = Mp4Request();
  invalid.model = "../escape";
  Check(service.Create(invalid).result == VideoJobResult::kInvalid,
        "invalid model and traversal-like value rejected");
  invalid = Mp4Request();
  invalid.model = "minimax-h3-exact";
  Check(service.Create(invalid).result == VideoJobResult::kInvalid,
        "model alias cannot disagree with the frozen preset");

  auto development = ResolveGenerationPreset("dev");
  development.selected_frames = {11};
  const VideoJobRequest wrong_ppm_size{
      .model = "minimax-h3-dev",
      .prompt = "diagnostic",
      .size = "512x512",
      .seconds = "1",
      .output_format = "ppm",
      .parameters = development,
      .seed = 42,
  };
  Check(service.Create(wrong_ppm_size).result == VideoJobResult::kInvalid,
        "direct PPM jobs enforce development output geometry");

  const std::string collision_id = "video_0000000000000000000000d1";
  const std::filesystem::path collision_root = root / "collision";
  VideoJobService collision_service({
      .model_root = "/models/h3",
      .source_manifest = "/manifest.json",
      .storage_root = collision_root,
      .queue_capacity = 1,
      .validate_model_inventory = false,
      .id_factory = [collision_id] { return collision_id; },
      .now = {},
      .runner = [](const VideoRequest&, const CancellationCheck&, VideoProgress,
                   void*, VideoTelemetry*, std::string*) { return false; },
  });
  Check(collision_service.ready(), collision_service.initialization_error());
  std::filesystem::create_directories(collision_root / collision_id);
  std::ofstream(collision_root / collision_id / "sentinel") << "preserve";
  Check(
      collision_service.Create(Mp4Request()).result == VideoJobResult::kInvalid,
      "pre-existing job destinations are never reused");
  Check(std::filesystem::is_regular_file(collision_root / collision_id /
                                         "sentinel"),
        "destination collision preserves existing data");
}

void TestRecoveryHardening(const std::filesystem::path& root) {
  const std::string directory_id = "video_0000000000000000000000a1";
  const std::string claimed_id = "video_0000000000000000000000a2";
  const std::filesystem::path mismatched = root / directory_id;
  WriteCompletedJob(mismatched, claimed_id);
  std::ofstream(mismatched / "output.mp4") << "wrong-id";

  const std::string linked_content_id = "video_0000000000000000000000b1";
  const std::filesystem::path linked_content = root / linked_content_id;
  WriteCompletedJob(linked_content, linked_content_id);
  const std::filesystem::path secret = root / "outside-secret.mp4";
  std::ofstream(secret) << "must-not-be-served";
  std::error_code link_error;
  std::filesystem::create_symlink(secret, linked_content / "output.mp4",
                                  link_error);
  Check(!link_error, "content symlink fixture created");

  const std::string linked_directory_id = "video_0000000000000000000000c1";
  const std::filesystem::path external = root / "external-job";
  WriteCompletedJob(external, linked_directory_id);
  std::ofstream(external / "output.mp4") << "outside-directory";
  std::filesystem::create_directory_symlink(
      external, root / linked_directory_id, link_error);
  Check(!link_error, "directory symlink fixture created");

  VideoJobService service({
      .model_root = "/models/h3",
      .source_manifest = "/manifest.json",
      .storage_root = root,
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::hours(1),
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = [] { return 3100; },
      .runner = [](const VideoRequest&, const CancellationCheck&, VideoProgress,
                   void*, VideoTelemetry*, std::string*) { return false; },
  });
  Check(service.ready(), service.initialization_error());
  Check(service.Get(claimed_id).result == VideoJobResult::kNotFound,
        "recovery rejects metadata/directory ID mismatch");
  Check(service.Get(linked_content_id).result == VideoJobResult::kNotFound,
        "recovery rejects symlinked content");
  Check(service.Get(linked_directory_id).result == VideoJobResult::kNotFound,
        "recovery rejects symlinked job directory");
  Check(std::filesystem::is_regular_file(secret),
        "recovery preserves the symlink target");
  Check(std::filesystem::is_regular_file(external / "output.mp4"),
        "recovery does not traverse the directory symlink");
}

void TestRunnerExceptionRecovery(const std::filesystem::path& root) {
  int calls = 0;
  VideoJobService service({
      .model_root = "/models/h3",
      .source_manifest = "/manifest.json",
      .storage_root = root,
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::hours(1),
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = [] { return 5000; },
      .runner =
          [&](const VideoRequest& request, const CancellationCheck&,
              VideoProgress, void*, VideoTelemetry*, std::string*) {
            ++calls;
            if (calls == 1) {
              throw std::runtime_error("injected backend exception");
            }
            std::filesystem::create_directories(
                request.output_path.parent_path());
            std::ofstream(request.output_path, std::ios::binary)
                << "recovered-worker-output";
            return true;
          },
  });
  Check(service.ready(), service.initialization_error());
  const auto first = service.Create(Mp4Request("throwing request"));
  Check(first.job.has_value(), "throwing backend request admitted");
  WaitUntil(
      [&] {
        const auto lookup = service.Get(first.job->id);
        return lookup.job.has_value() &&
               lookup.job->status == VideoJobStatus::kFailed;
      },
      "throwing backend did not become a failed job");

  const auto second = service.Create(Mp4Request("recovery request"));
  Check(second.job.has_value(), "post-exception request admitted");
  WaitUntil(
      [&] {
        const auto lookup = service.Get(second.job->id);
        return lookup.job.has_value() &&
               lookup.job->status == VideoJobStatus::kCompleted;
      },
      "worker did not recover after backend exception");
  Check(service.Content(second.job->id).result == VideoJobResult::kOk,
        "post-exception worker publishes content");
}

void TestRunnerOutputBoundary(const std::filesystem::path& root) {
  const std::filesystem::path external =
      root.parent_path() / "runner-output-secret.mp4";
  std::ofstream(external, std::ios::binary) << "must-not-be-published";
  VideoJobService service({
      .model_root = "/models/h3",
      .source_manifest = "/manifest.json",
      .storage_root = root,
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::hours(1),
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = [] { return 6000; },
      .runner =
          [&](const VideoRequest& request, const CancellationCheck&,
              VideoProgress, void*, VideoTelemetry*, std::string*) {
            std::filesystem::create_directories(
                request.output_path.parent_path());
            std::error_code link_error;
            std::filesystem::create_symlink(external, request.output_path,
                                            link_error);
            return !link_error;
          },
  });
  Check(service.ready(), service.initialization_error());
  const auto created = service.Create(Mp4Request("boundary request"));
  Check(created.job.has_value(), "output-boundary request admitted");
  WaitUntil(
      [&] {
        const auto lookup = service.Get(created.job->id);
        return lookup.job.has_value() &&
               lookup.job->status == VideoJobStatus::kFailed;
      },
      "symlinked runner output did not fail");
  Check(service.Content(created.job->id).result == VideoJobResult::kNotReady,
        "symlinked runner output is not published");
  Check(ReadAll(external) == "must-not-be-published",
        "runner output rejection preserves the external target");
}

void TestMultiSegmentProgress(const std::filesystem::path& root) {
  std::mutex gate_mutex;
  std::condition_variable gate_cv;
  int gate_stage = 0;

  VideoJobService service({
      .model_root = root / "model",
      .source_manifest = root / "manifest.json",
      .storage_root = root / "storage",
      .queue_capacity = 2,
      .artifact_ttl = std::chrono::hours(1),
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = [] { return 6000; },
      .runner =
          [&](const VideoRequest& request, const CancellationCheck&,
              VideoProgress progress, void* progress_opaque, VideoTelemetry*,
              std::string*) {
            progress("seg 1/4 denoiser", 20, 20, progress_opaque);
            {
              std::unique_lock<std::mutex> lock(gate_mutex);
              gate_stage = 1;
              gate_cv.notify_all();
              gate_cv.wait(lock, [&] { return gate_stage >= 2; });
            }
            progress("seg 1/4 audio_vae", 1, 1, progress_opaque);
            {
              std::unique_lock<std::mutex> lock(gate_mutex);
              gate_stage = 3;
              gate_cv.notify_all();
              gate_cv.wait(lock, [&] { return gate_stage >= 4; });
            }
            progress("seg 4/4 audio_vae", 1, 1, progress_opaque);
            {
              std::unique_lock<std::mutex> lock(gate_mutex);
              gate_stage = 5;
              gate_cv.notify_all();
              gate_cv.wait(lock, [&] { return gate_stage >= 6; });
            }
            std::filesystem::create_directories(
                request.output_path.parent_path());
            std::ofstream(request.output_path, std::ios::binary)
                << "multi-seg-mp4";
            return true;
          },
  });
  Check(service.ready(), service.initialization_error());
  const auto created = service.Create(Mp4Request("multi-seg progress"));
  Check(created.job.has_value(), "multi-segment progress job admitted");
  const std::string job_id = created.job->id;

  {
    std::unique_lock<std::mutex> lock(gate_mutex);
    gate_cv.wait(lock, [&] { return gate_stage >= 1; });
  }
  const auto p1 = service.Get(job_id);
  Check(p1.job.has_value() && p1.job->progress >= 18 && p1.job->progress <= 25,
        "seg 1/4 denoiser 20/20 stays near 21% instead of jumping to 80%");

  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    gate_stage = 2;
    gate_cv.notify_all();
  }
  {
    std::unique_lock<std::mutex> lock(gate_mutex);
    gate_cv.wait(lock, [&] { return gate_stage >= 3; });
  }
  const auto p2 = service.Get(job_id);
  Check(p2.job.has_value() && p2.job->progress >= 24 && p2.job->progress <= 30,
        "seg 1/4 audio_vae 1/1 stays near 26% instead of jumping to 97%");

  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    gate_stage = 4;
    gate_cv.notify_all();
  }
  {
    std::unique_lock<std::mutex> lock(gate_mutex);
    gate_cv.wait(lock, [&] { return gate_stage >= 5; });
  }
  const auto p3 = service.Get(job_id);
  Check(p3.job.has_value() && p3.job->progress >= 95 && p3.job->progress <= 99,
        "seg 4/4 audio_vae 1/1 reaches ~97% monotonically");

  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    gate_stage = 6;
    gate_cv.notify_all();
  }
  WaitUntil(
      [&] {
        const auto lookup = service.Get(job_id);
        return lookup.job.has_value() &&
               lookup.job->status == VideoJobStatus::kCompleted;
      },
      "multi-segment progress job did not complete");
}

void TestSaveLatentsAndFaceRefineModes(const std::filesystem::path& root) {
  std::mutex mutex;
  std::vector<VideoRequest> requests;
  VideoJobService service(VideoJobServiceOptions{
      .model_root = root,
      .source_manifest = "/manifest.json",
      .storage_root = root / "jobs",
      .queue_capacity = 2,
      .artifact_ttl = std::chrono::seconds(60),
      .validate_model_inventory = false,
      .now = []() -> std::int64_t { return 2000; },
      .runner =
          [&](const VideoRequest& request, const CancellationCheck&,
              VideoProgress, void*, VideoTelemetry*, std::string*) {
            {
              const std::lock_guard<std::mutex> lock(mutex);
              requests.push_back(request);
            }
            std::filesystem::create_directories(
                request.output_path.parent_path());
            std::ofstream(request.output_path, std::ios::binary) << "fake-mp4";
            if (!request.latents_directory.empty()) {
              std::filesystem::create_directories(request.latents_directory);
              std::ofstream(request.latents_directory / "manifest.json",
                            std::ios::binary)
                  << R"({"schema":"gufo.minimax-h3-final-latents.v1","geometry":{"width":512,"height":512,"frames":22,"output_width":512,"output_height":512}})";
              std::ofstream(request.latents_directory / "video_final.f32",
                            std::ios::binary)
                  << "latent-v";
              std::ofstream(request.latents_directory / "audio_final.f32",
                            std::ios::binary)
                  << "latent-a";
            }
            return true;
          },
  });
  Check(service.ready(), service.initialization_error());

  // 1) Normal job with save_latents=true persists latents and serves
  // LatentFile.
  VideoJobRequest gen = Mp4Request("save latents test");
  gen.save_latents = true;
  gen.reference_image_bytes.push_back({1, 2, 3, 4});
  const auto gen_created = service.Create(gen);
  Check(
      gen_created.result == VideoJobResult::kOk && gen_created.job.has_value(),
      "save_latents job admitted");
  const std::string gen_id = gen_created.job->id;
  WaitUntil(
      [&] {
        const auto l = service.Get(gen_id);
        return l.job.has_value() && l.job->status == VideoJobStatus::kCompleted;
      },
      "save_latents job did not complete");
  const auto gen_done = service.Get(gen_id);
  Check(gen_done.job.has_value() && gen_done.job->has_latents,
        "completed save_latents job marks has_latents=true");
  const auto lat_res = service.LatentFile(gen_id, "video_final.f32");
  Check(lat_res.result == VideoJobResult::kOk && lat_res.content.has_value() &&
            lat_res.content->bytes == 8U,
        "LatentFile serves saved video_final.f32");
  Check(service.LatentFile(gen_id, "secret.txt").result ==
            VideoJobResult::kNotFound,
        "LatentFile rejects disallowed filenames");

  // 2) Face refine from source_job_id stages decode_latents and inherits ref.
  VideoJobRequest fr_src;
  fr_src.model = "minimax-h3";
  fr_src.size = "512x512";
  fr_src.seconds = "5";
  fr_src.parameters = ResolveGenerationPreset("exact");
  fr_src.parameters.face_refine = true;
  fr_src.parameters.face_refine_size = 512;
  fr_src.face_refine_only = true;
  fr_src.source_job_id = gen_id;
  const auto fr_src_created = service.Create(fr_src);
  Check(fr_src_created.result == VideoJobResult::kOk &&
            fr_src_created.job.has_value(),
        "source_job_id face_refine job admitted");
  WaitUntil(
      [&] {
        const auto l = service.Get(fr_src_created.job->id);
        return l.job.has_value() && l.job->status == VideoJobStatus::kCompleted;
      },
      "source_job_id face_refine job did not complete");
  {
    const std::lock_guard<std::mutex> lock(mutex);
    Check(requests.size() == 2U &&
              !requests[1].decode_latents_directory.empty() &&
              requests[1].input_video_path.empty() &&
              requests[1].reference_images.size() == 1U &&
              requests[1].parameters.face_refine_size == 512,
          "source_job_id face_refine populates decode_latents_directory");
  }

  // 3) Face refine from normal input_video stages input_video_path.
  VideoJobRequest fr_mp4;
  fr_mp4.model = "minimax-h3";
  fr_mp4.size = "512x512";
  fr_mp4.seconds = "5";
  fr_mp4.parameters = ResolveGenerationPreset("exact");
  fr_mp4.parameters.face_refine = true;
  fr_mp4.face_refine_only = true;
  fr_mp4.input_video_bytes = {'M', 'P', '4', '0'};
  fr_mp4.reference_image_bytes.push_back({5, 6, 7, 8});
  const auto fr_mp4_created = service.Create(fr_mp4);
  Check(fr_mp4_created.result == VideoJobResult::kOk &&
            fr_mp4_created.job.has_value(),
        "input_video face_refine job admitted");
  WaitUntil(
      [&] {
        const auto l = service.Get(fr_mp4_created.job->id);
        return l.job.has_value() && l.job->status == VideoJobStatus::kCompleted;
      },
      "input_video face_refine job did not complete");
  {
    const std::lock_guard<std::mutex> lock(mutex);
    Check(requests.size() == 3U && !requests[2].input_video_path.empty() &&
              requests[2].decode_latents_directory.empty() &&
              requests[2].parameters.face_refine,
          "input_video face_refine populates input_video_path");
  }
}

void TestSulphurS3CorrectorDefaults(const std::filesystem::path& base) {
  std::mutex mutex;
  std::vector<VideoRequest> captured;
  const auto make_runner = [&mutex, &captured] {
    return [&mutex, &captured](const VideoRequest& request,
                               const CancellationCheck&, VideoProgress progress,
                               void* opaque, VideoTelemetry*,
                               std::string*) -> bool {
      {
        const std::lock_guard<std::mutex> lock(mutex);
        captured.push_back(request);
      }
      if (progress) {
        progress("denoiser", 1, 1, opaque);
      }
      std::error_code ec;
      std::filesystem::create_directories(request.output_path.parent_path(),
                                          ec);
      std::ofstream out(request.output_path, std::ios::binary | std::ios::trunc);
      out << "MP4";
      return static_cast<bool>(out);
    };
  };

  // 1) Sulphur model defaults s3_corrector ON.
  {
    const std::filesystem::path sulphur_root = base / "Sulphur-3-Ref2VA";
    std::filesystem::create_directories(sulphur_root);
    VideoJobService svc(VideoJobServiceOptions{
        .model_root = sulphur_root,
        .source_manifest = base / "manifest.json",
        .storage_root = base / "jobs_on",
        .validate_model_inventory = false,
        .id_factory = NextId,
        .runner = make_runner(),
    });
    Check(svc.ready() && svc.is_sulphur() && !svc.s3_corrector_default() &&
              !svc.s3_corrector_disabled_by_cli(),
          "Sulphur model defaults S3 corrector disabled");
    VideoJobRequest req = Mp4Request("A calm ocean wave");
    const auto created = svc.Create(req);
    Check(created.result == VideoJobResult::kOk && created.job.has_value(),
          "Sulphur default job admitted");
    WaitUntil(
        [&] {
          const auto l = svc.Get(created.job->id);
          return l.job.has_value() && l.job->status == VideoJobStatus::kCompleted;
        },
        "Sulphur default job did not complete");
  }

  // 2) Explicit --s3-corrector enables default; --no-s3-corrector overrides.
  {
    const std::filesystem::path sulphur_root = base / "Sulphur-3-Ref2VA";
    VideoJobService svc(VideoJobServiceOptions{
        .model_root = sulphur_root,
        .source_manifest = base / "manifest.json",
        .storage_root = base / "jobs_explicit",
        .s3_corrector_path = base / "s3_corrector.safetensors",
        .validate_model_inventory = false,
        .id_factory = NextId,
        .runner = make_runner(),
    });
    Check(svc.ready() && svc.is_sulphur() && svc.s3_corrector_default() &&
              !svc.s3_corrector_disabled_by_cli(),
          "explicit --s3-corrector enables default");
    VideoJobRequest req = Mp4Request("A calm ocean wave");
    const auto created = svc.Create(req);
    Check(created.result == VideoJobResult::kOk && created.job.has_value(),
          "Sulphur explicit-corrector job admitted");
    WaitUntil(
        [&] {
          const auto l = svc.Get(created.job->id);
          return l.job.has_value() && l.job->status == VideoJobStatus::kCompleted;
        },
        "Sulphur explicit-corrector job did not complete");
  }

  // 3) --no-s3-corrector disables default even when --s3-corrector is passed.
  {
    const std::filesystem::path sulphur_root = base / "Sulphur-3-Ref2VA";
    VideoJobService svc(VideoJobServiceOptions{
        .model_root = sulphur_root,
        .source_manifest = base / "manifest.json",
        .storage_root = base / "jobs_off",
        .no_s3_corrector = true,
        .s3_corrector_path = base / "s3_corrector.safetensors",
        .validate_model_inventory = false,
        .id_factory = NextId,
        .runner = make_runner(),
    });
    Check(svc.ready() && svc.is_sulphur() && !svc.s3_corrector_default() &&
              svc.s3_corrector_disabled_by_cli(),
          "--no-s3-corrector disables default even with --s3-corrector");
    VideoJobRequest req = Mp4Request("A calm ocean wave");
    const auto created = svc.Create(req);
    Check(created.result == VideoJobResult::kOk && created.job.has_value(),
          "Sulphur disabled-default job admitted");
    WaitUntil(
        [&] {
          const auto l = svc.Get(created.job->id);
          return l.job.has_value() && l.job->status == VideoJobStatus::kCompleted;
        },
        "Sulphur disabled-default job did not complete");
  }

  const std::lock_guard<std::mutex> lock(mutex);
  Check(captured.size() == 3U &&
            captured[0].parameters.s3_corrector == false &&
            captured[1].parameters.s3_corrector == true &&
            captured[2].parameters.s3_corrector == false,
        "runner receives resolved s3_corrector default states");
}

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main() {
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  const std::filesystem::path base =
      std::filesystem::temp_directory_path() /
      ("gufo-video-jobs-test-" + std::to_string(gufo::platform::ProcessId()));
  std::error_code ignored;
  std::filesystem::remove_all(base, ignored);
  std::filesystem::create_directories(base);
  TestQueueLifecycleAndRecovery(base / "lifecycle");
  TestPpmAndExpiry(base / "ppm");
  TestValidation(base / "validation");
  TestRecoveryHardening(base / "recovery-hardening");
  TestRunnerExceptionRecovery(base / "runner-exception");
  TestRunnerOutputBoundary(base / "runner-output-boundary");
  TestMultiSegmentProgress(base / "multi-seg-progress");
  TestSaveLatentsAndFaceRefineModes(base / "latents-and-face-refine");
  TestSulphurS3CorrectorDefaults(base / "sulphur-corrector");
  std::filesystem::remove_all(base, ignored);
  std::cout << "Video job lifecycle tests passed.\n";
  return 0;
}
