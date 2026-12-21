#include "src/cli/serve/video_api.hpp"

#include <algorithm>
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
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/os_info.hpp"

namespace {

using gufo::ext::VideoProgress;
using gufo::ext::VideoRequest;
using gufo::ext::VideoTelemetry;
using gufo::server::HandleVideoApiRequest;
using gufo::server::HttpRequest;
using gufo::server::HttpResponse;
using gufo::server::VideoJobService;
using gufo::server::VideoJobServiceOptions;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL video_api_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

std::string NextId() {
  static std::atomic_uint64_t counter{0};
  std::ostringstream output;
  output << "video_" << std::setw(24) << std::setfill('0') << std::hex
         << counter.fetch_add(1, std::memory_order_relaxed) + 1;
  return output.str();
}

class FakeRunner {
public:
  explicit FakeRunner(bool blocked = false) : blocked_(blocked) {}

  bool Run(const VideoRequest& request,
           const gufo::ext::CancellationCheck& cancellation,
           VideoProgress progress, void* progress_opaque, VideoTelemetry*,
           std::string* error) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      ++calls_;
      latest_ = request;
    }
    condition_.notify_all();
    progress("denoiser", 1, 2, progress_opaque);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      while (blocked_ && !released_ && (!cancellation || !cancellation())) {
        condition_.wait_for(lock, std::chrono::milliseconds(5));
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
      output << "fake-video-content";
    } else {
      std::filesystem::create_directories(request.frames_directory,
                                          filesystem_error);
      std::ostringstream filename;
      filename << "frame-" << std::setw(4) << std::setfill('0')
               << request.parameters.selected_frames.front() << ".ppm";
      std::ofstream output(request.frames_directory / filename.str(),
                           std::ios::binary);
      output << "P6\n1 1\n255\nabc";
    }
    if (!request.latents_directory.empty()) {
      std::filesystem::create_directories(request.latents_directory,
                                          filesystem_error);
      std::ofstream(request.latents_directory / "manifest.json",
                    std::ios::binary)
          << R"({"schema":"gufo.minimax-h3-final-latents.v1","geometry":{"width":512,"height":512,"frames":22,"output_width":512,"output_height":512}})";
      std::ofstream(request.latents_directory / "video_final.f32",
                    std::ios::binary)
          << "fake-video-latent";
      std::ofstream(request.latents_directory / "audio_final.f32",
                    std::ios::binary)
          << "fake-audio-latent";
    }
    return !filesystem_error;
  }

  void WaitForCalls(int expected) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!condition_.wait_for(lock, std::chrono::seconds(5),
                             [&] { return calls_ >= expected; })) {
      Fail("timed out waiting for fake runner");
    }
  }

  void Release() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      released_ = true;
    }
    condition_.notify_all();
  }

  VideoRequest latest() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
  }

private:
  bool blocked_{false};
  bool released_{false};
  int calls_{0};
  VideoRequest latest_;
  std::mutex mutex_;
  std::condition_variable condition_;
};

VideoJobServiceOptions Options(const std::filesystem::path& root,
                               FakeRunner* runner) {
  return {
      .model_root = "/private/models/MiniMax-H3",
      .source_manifest = "/private/manifest.json",
      .storage_root = root,
      .queue_capacity = 1,
      .artifact_ttl = std::chrono::seconds(60),
      .validate_model_inventory = false,
      .id_factory = NextId,
      .now = [] { return 1000; },
      .runner =
          [runner](const VideoRequest& request,
                   const gufo::ext::CancellationCheck& cancellation,
                   VideoProgress progress, void* progress_opaque,
                   VideoTelemetry* telemetry, std::string* error) {
            return runner->Run(request, cancellation, progress, progress_opaque,
                               telemetry, error);
          },
  };
}

HttpResponse Send(VideoJobService& service, std::string method,
                  std::string path, std::string body = {},
                  std::string range = {}, std::string content_type = {}) {
  HttpRequest request{
      .method = std::move(method),
      .path = std::move(path),
      .query = {},
      .body = std::move(body),
      .headers = {},
      .is_cancelled = {},
  };
  if (!range.empty()) {
    request.headers.emplace_back("RaNgE", std::move(range));
  }
  if (!content_type.empty()) {
    request.headers.emplace_back("CoNtEnT-TyPe", std::move(content_type));
  }
  return HandleVideoApiRequest(request, service);
}

std::string Multipart(
    std::string_view boundary,
    const std::vector<std::pair<std::string, std::string>>& fields) {
  std::string body;
  for (const auto& [name, value] : fields) {
    body += "--";
    body += boundary;
    body += "\r\nContent-Disposition: form-data; name=\"";
    body += name;
    body += "\"\r\n\r\n";
    body += value;
    body += "\r\n";
  }
  body += "--";
  body += boundary;
  body += "--\r\n";
  return body;
}

std::string CreatedId(const HttpResponse& response) {
  const auto body = gufo::json::parse(response.body);
  return body.member_str("id");
}

void WaitCompleted(VideoJobService& service, std::string_view id) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < deadline) {
    const HttpResponse response =
        Send(service, "GET", "/v1/videos/" + std::string(id));
    if (response.body.find("\"status\":\"completed\"") != std::string::npos) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  Fail("video API job did not complete");
}

void TestLifecycleAndRange(const std::filesystem::path& root) {
  FakeRunner runner;
  VideoJobService service(Options(root, &runner));
  Check(service.ready(), service.initialization_error());

  const std::string request =
      R"({"model":"minimax-h3-dev","prompt":"private fox prompt","size":"256x256","seconds":"1","gufo":{"seed":7,"frames":22,"output_format":"ppm","selected_frame":4}})";
  const HttpResponse created = Send(service, "POST", "/v1/videos", request, {},
                                    "application/json; charset=utf-8");
  Check(created.status == 202 &&
            created.body.find("private fox prompt") == std::string::npos &&
            created.body.find("\"status\":\"queued\"") != std::string::npos,
        "create returns a private, queued video object");
  const std::string id = CreatedId(created);
  Check(!id.empty(), "create response includes an ID");
  Check(created.log_details.find("job=" + id) != std::string::npos &&
            created.log_details.find("private fox prompt") == std::string::npos,
        "request diagnostics link the worker job without logging the prompt");
  runner.WaitForCalls(1);
  WaitCompleted(service, id);

  const VideoRequest generation = runner.latest();
  Check(generation.seed == 7 &&
            generation.parameters.preset == "development-256" &&
            generation.parameters.frames == 22 &&
            generation.parameters.selected_frames == std::vector<int>({4}) &&
            !generation.parameters.mux,
        "HTTP adapter preserves direct generation parameters");

  const HttpResponse content =
      Send(service, "GET", "/v1/videos/" + id + "/content");
  Check(content.status == 200 && content.body == "P6\n1 1\n255\nabc",
        "completed diagnostic frame is returned");

  const HttpResponse partial =
      Send(service, "GET", "/v1/videos/" + id + "/content", {}, "bytes=0-4");
  Check(partial.status == 206 && partial.body == "P6\n1 ",
        "single HTTP byte range is returned");
  Check(std::ranges::any_of(partial.headers,
                            [](const auto& header) {
                              return header.first == "Content-Range" &&
                                     header.second == "bytes 0-4/14";
                            }),
        "partial content includes a stable Content-Range");

  const HttpResponse invalid_range =
      Send(service, "GET", "/v1/videos/" + id + "/content", {}, "bytes=99-100");
  Check(invalid_range.status == 416, "unsatisfiable range returns HTTP 416");

  const HttpResponse deleted = Send(service, "DELETE", "/v1/videos/" + id);
  Check(deleted.status == 200 &&
            deleted.body.find("\"deleted\":true") != std::string::npos,
        "DELETE returns a deletion object");
  Check(Send(service, "GET", "/v1/videos/" + id).status == 404,
        "deleted jobs are no longer visible");
}

// 8x8 RGB PNG (deterministic) shared by the keyframe anchor tests: hex form
// for raw multipart bodies, base64 form for JSON data URLs, and the SHA-256
// of the decoded bytes for staged-file verification.
constexpr char kTestPngHex[] =
    "89504e470d0a1a0a0000000d49484452000000080000000808020000004b6d29dc000000d3"
    "49"
    "44415478da01c80037ff00890e1b896bb8a51d9175f4f62070f7458b646d01cd846a820061"
    "25"
    "9381f9d054edc912acceee87efd4e2fcb59d8530c7da0045b40b0b32e8b78d01e387a69985"
    "e7"
    "d495948ef83db07832006e99832f770077db39e9e57ef74adf95032c71f1f5badb8a002fb5"
    "fb"
    "e52618bcb871f32656b9b6d7128bc4136aad9351e20078e9738ea030a904a918aa2eeea9cf"
    "75"
    "8f5ce44265893b3a005613eb7a4548db9fe13fd1068003c7926df491591d77f792006f1563"
    "62"
    "7560ef6a1999fadeb3a4bf69878c838ed546e6ea8a8b677f8f947a010000000049454e44ae"
    "42"
    "6082";
std::vector<std::uint8_t> HexToBytes(std::string_view hex) {
  const auto value = [](char c) -> int {
    if (c >= '0' && c <= '9') {
      return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
      return c - 'a' + 10;
    }
    return c - 'A' + 10;
  };
  std::vector<std::uint8_t> bytes;
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    bytes.push_back(
        static_cast<std::uint8_t>((value(hex[i]) << 4) | value(hex[i + 1])));
  }
  return bytes;
}

std::string Base64Encode(const std::vector<std::uint8_t>& bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string output;
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    const std::uint32_t group =
        (static_cast<std::uint32_t>(bytes[i]) << 16) |
        (i + 1 < bytes.size() ? static_cast<std::uint32_t>(bytes[i + 1]) << 8
                              : 0U) |
        (i + 2 < bytes.size() ? static_cast<std::uint32_t>(bytes[i + 2]) : 0U);
    output += kAlphabet[(group >> 18) & 63U];
    output += kAlphabet[(group >> 12) & 63U];
    output += i + 1 < bytes.size() ? kAlphabet[(group >> 6) & 63U] : '=';
    output += i + 2 < bytes.size() ? kAlphabet[group & 63U] : '=';
  }
  return output;
}

std::string MultipartWithFile(
    std::string_view boundary,
    const std::vector<std::pair<std::string, std::string>>& fields,
    std::string_view file_field, std::string_view filename,
    const std::vector<std::uint8_t>& bytes) {
  std::string body;
  for (const auto& [name, value] : fields) {
    body += "--";
    body += boundary;
    body += "\r\nContent-Disposition: form-data; name=\"";
    body += name;
    body += "\"\r\n\r\n";
    body += value;
    body += "\r\n";
  }
  body += "--";
  body += boundary;
  body += "\r\nContent-Disposition: form-data; name=\"";
  body += file_field;
  body += "\"; filename=\"";
  body += filename;
  body += "\"\r\nContent-Type: image/png\r\n\r\n";
  body.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  body += "\r\n--";
  body += boundary;
  body += "--\r\n";
  return body;
}

std::string StagedSha256(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  const std::string contents((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
  return gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(contents.data()), contents.size()));
}

void TestKeyframeAnchors(const std::filesystem::path& root) {
  FakeRunner runner;
  VideoJobService service(Options(root, &runner));
  Check(service.ready(), service.initialization_error());
  const std::vector<std::uint8_t> png =
      HexToBytes(std::string_view(kTestPngHex, sizeof(kTestPngHex) - 1));
  const std::string png_sha = gufo::crypto::Sha256Hex(
      std::span<const std::uint8_t>(png.data(), png.size()));

  const std::string created_body =
      R"({"model":"minimax-h3-dev","prompt":"anchor adherence","size":"256x256","seconds":"1","gufo":{"output_format":"ppm"},"first_frame":"data:image/png;base64,)" +
      Base64Encode(png) + R"("})";
  const HttpResponse created =
      Send(service, "POST", "/v1/videos", created_body, {}, "application/json");
  Check(created.status == 202, "keyframe data URL request is accepted");
  const std::string id = CreatedId(created);
  runner.WaitForCalls(1);
  const VideoRequest generation = runner.latest();
  Check(!generation.first_frame_path.empty() &&
            generation.last_frame_path.empty(),
        "first-frame anchor reaches the runner alone");
  Check(std::filesystem::exists(generation.first_frame_path),
        "the staged anchor file exists inside the job directory");
  Check(StagedSha256(generation.first_frame_path) == png_sha,
        "staged anchor bytes are verbatim");
  // Read job.json only once the worker is done replacing it: an open handle
  // makes the atomic replace fail on Windows.
  WaitCompleted(service, id);
  {
    std::ifstream provenance(generation.first_frame_path.parent_path() /
                             "job.json");
    const std::string persisted((std::istreambuf_iterator<char>(provenance)),
                                std::istreambuf_iterator<char>());
    Check(persisted.find("keyframes") != std::string::npos &&
              persisted.find(png_sha) != std::string::npos,
          "job.json records keyframe provenance");
  }
  const HttpResponse deleted = Send(service, "DELETE", "/v1/videos/" + id);
  Check(deleted.status == 200 &&
            !std::filesystem::exists(generation.first_frame_path),
        "DELETE sweeps staged anchors with the job directory");

  const std::string multipart =
      MultipartWithFile("gufo-keyframe-boundary",
                        {{"model", "minimax-h3-dev"},
                         {"prompt", "multipart anchor"},
                         {"size", "256x256"},
                         {"seconds", "1"},
                         {"gufo", R"({"output_format":"ppm"})"}},
                        "last_frame", "scene.png", png);
  const HttpResponse uploaded =
      Send(service, "POST", "/v1/videos", multipart, {},
           "multipart/form-data; boundary=gufo-keyframe-boundary");
  Check(uploaded.status == 202, "multipart keyframe file part is accepted");
  runner.WaitForCalls(2);
  const VideoRequest from_upload = runner.latest();
  Check(from_upload.first_frame_path.empty() &&
            !from_upload.last_frame_path.empty(),
        "multipart last_frame anchor reaches the runner");
  Check(StagedSha256(from_upload.last_frame_path) == png_sha,
        "multipart staged anchor bytes are verbatim");
  WaitCompleted(service, CreatedId(uploaded));

  const HttpResponse undecodable = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":"data:image/png;base64,!!!!not base64!!!!"})",
      {}, "application/json");
  Check(undecodable.status == 400 &&
            undecodable.body.find("invalid_frame_image") != std::string::npos,
        "an undecodable data URL anchor is rejected");

  const HttpResponse remote_url = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":"https://example.com/frame.png"})",
      {}, "application/json");
  Check(remote_url.status == 400 &&
            remote_url.body.find("invalid_frame_image") != std::string::npos,
        "a remote URL anchor is rejected without fetching");

  const HttpResponse wrong_type =
      Send(service, "POST", "/v1/videos",
           R"({"model":"minimax-h3","prompt":"x","seconds":5,"first_frame":7})",
           {}, "application/json");
  Check(wrong_type.status == 400 &&
            wrong_type.body.find("invalid_frame_image") != std::string::npos,
        "a non-string anchor is rejected");

  const HttpResponse references = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","seconds":5,"references":["a"]})",
      {}, "application/json");
  Check(references.status == 400 &&
            references.body.find("unsupported_input_reference") !=
                std::string::npos,
        "ordered references remain rejected while keyframes work");
}

void TestValidation(const std::filesystem::path& root) {
  FakeRunner runner;
  auto options = Options(root, &runner);
  // One configured alias exercises the repeated --served-model-name path
  // (#957); every other name check below stays unserved.
  options.model_aliases = {"swap-alias"};
  VideoJobService service(std::move(options));
  const HttpResponse fullres = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"A goalkeeper saves a shot","size":"1344x768","seconds":5})");
  Check(fullres.status == 202, "released full-resolution API request accepted");
  runner.WaitForCalls(1);
  const VideoRequest fullres_generation = runner.latest();
  Check(fullres_generation.parameters.preset == "exact-1344x768" &&
            fullres_generation.parameters.internal_width == 1344 &&
            fullres_generation.parameters.internal_height == 768 &&
            fullres_generation.parameters.frames == 124 &&
            fullres_generation.parameters.evaluations == 49,
        "API maps 1344x768 five-second request to the exact preset");
  WaitCompleted(service, CreatedId(fullres));

  // A configured alias creates a job on the root model and reports the
  // canonical ID; an unserved name stays rejected (#957).
  const HttpResponse aliased = Send(
      service, "POST", "/v1/videos",
      R"({"model":"swap-alias","prompt":"x","size":"1344x768","seconds":5})");
  Check(aliased.status == 202 &&
            aliased.body.find("\"model\":\"minimax-h3\"") != std::string::npos,
        "configured aliases create root-model jobs");
  runner.WaitForCalls(2);
  Check(runner.latest().parameters.preset == "exact-1344x768",
        "the alias request resolves like the root model");
  WaitCompleted(service, CreatedId(aliased));
  Check(Send(service, "POST", "/v1/videos",
             R"({"model":"swap-typo","prompt":"x","seconds":"1"})")
                .status == 400,
        "names the video process does not serve stay rejected");

  const HttpResponse reference = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","seconds":"1","input_reference":"secret.png"})");
  Check(reference.status == 400 &&
            reference.body.find("unsupported_input_reference") !=
                std::string::npos,
        "future conditioning inputs fail closed");

  const HttpResponse bad_output = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","size":"512x512","seconds":"1","gufo":{"preset":"dev","output_format":"mp4"}})");
  Check(bad_output.status == 400,
        "development preset cannot silently produce MP4");

  const HttpResponse mismatch = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3-fast","prompt":"x","size":"512x512","seconds":"1","gufo":{"preset":"exact"}})");
  Check(mismatch.status == 400 &&
            mismatch.body.find("preset_model_mismatch") != std::string::npos,
        "model aliases cannot drift from the frozen preset");

  const HttpResponse too_short = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3-dev","prompt":"x","size":"256x256","seconds":"1","gufo":{"frames":5,"output_format":"ppm","selected_frame":4}})");
  Check(too_short.status == 400 &&
            too_short.body.find("invalid_frames") != std::string::npos &&
            too_short.body.find("at least 22 aligned frames") !=
                std::string::npos,
        "sub-chunk requests fail before the released VisualVAE is invoked");

  const HttpResponse unknown = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","size":512,"seconds":"1","silent_typo":true})");
  Check(unknown.status == 400 &&
            unknown.body.find("invalid_parameter_type") != std::string::npos,
        "unknown top-level fields are ignored, as in other OpenAI servers");

  const HttpResponse duplicate_json = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","model":"minimax-h3-fast","prompt":"x","seconds":"1"})");
  Check(duplicate_json.status == 400 &&
            duplicate_json.body.find("parse_error") != std::string::npos,
        "duplicate JSON fields fail closed");

  const HttpResponse trailing_json =
      Send(service, "POST", "/v1/videos",
           R"({"model":"minimax-h3","prompt":"x","seconds":"1"} trailing)");
  Check(trailing_json.status == 400 &&
            trailing_json.body.find("parse_error") != std::string::npos,
        "trailing JSON input fails closed");

  const HttpResponse malformed_number = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","seconds":"1","gufo":{"seed":1e}})");
  Check(malformed_number.status == 400 &&
            malformed_number.body.find("parse_error") != std::string::npos,
        "malformed JSON numbers fail closed");

  const HttpResponse wrong_size_type =
      Send(service, "POST", "/v1/videos",
           R"({"model":"minimax-h3","prompt":"x","size":512,"seconds":"1"})");
  Check(wrong_size_type.status == 400 &&
            wrong_size_type.body.find("invalid_parameter_type") !=
                std::string::npos,
        "wrongly typed optional fields do not fall back to defaults");

  Check(Send(service, "GET", "/v1/videos/../../private").status == 404,
        "path traversal-like IDs fail closed");

  constexpr std::string_view kBoundary = "gufo-openai-video-boundary";
  const HttpResponse multipart =
      Send(service, "POST", "/v1/videos",
           Multipart(kBoundary,
                     {
                         {"model", "minimax-h3-fast"},
                         {"prompt", "A red fox walking through snow"},
                         {"size", "512x512"},
                         {"seconds", "1"},
                     }),
           {}, "multipart/form-data; boundary=\"gufo-openai-video-boundary\"");
  Check(multipart.status == 202,
        "OpenAI-style multipart text-to-video request is admitted");
  runner.WaitForCalls(3);
  Check(runner.latest().parameters.preset == "fast-384",
        "multipart request preserves the selected H3 mode");

  const HttpResponse duplicate =
      Send(service, "POST", "/v1/videos",
           Multipart(kBoundary,
                     {
                         {"model", "minimax-h3"},
                         {"prompt", "first"},
                         {"prompt", "second"},
                         {"seconds", "1"},
                     }),
           {}, "multipart/form-data; boundary=gufo-openai-video-boundary");
  Check(duplicate.status == 400 &&
            duplicate.body.find("invalid_multipart_form") != std::string::npos,
        "multipart duplicate fields fail closed");

  const std::string reference_body =
      "--gufo-openai-video-boundary\r\n"
      "Content-Disposition: form-data; name=\"model\"\r\n\r\n"
      "minimax-h3\r\n"
      "--gufo-openai-video-boundary\r\n"
      "Content-Disposition: form-data; name=\"prompt\"\r\n\r\n"
      "x\r\n"
      "--gufo-openai-video-boundary\r\n"
      "Content-Disposition: form-data; name=\"seconds\"\r\n\r\n"
      "1\r\n"
      "--gufo-openai-video-boundary\r\n"
      "Content-Disposition: form-data; name=\"input_reference\"; "
      "filename=\"frame.png\"\r\n"
      "Content-Type: image/png\r\n\r\n"
      "not-an-image\r\n"
      "--gufo-openai-video-boundary--\r\n";
  const HttpResponse multipart_reference =
      Send(service, "POST", "/v1/videos", reference_body, {},
           "multipart/form-data; boundary=gufo-openai-video-boundary");
  Check(multipart_reference.status == 400 &&
            multipart_reference.body.find("unsupported_input_reference") !=
                std::string::npos,
        "multipart first-frame conditioning remains explicit future work");

  const HttpResponse unsupported_media =
      Send(service, "POST", "/v1/videos", "model=minimax-h3", {},
           "application/x-www-form-urlencoded");
  Check(unsupported_media.status == 415 &&
            unsupported_media.body.find("unsupported_media_type") !=
                std::string::npos,
        "unsupported create content types fail explicitly");
}

void TestDurations(const std::filesystem::path& root) {
  FakeRunner runner;
  VideoJobService service(Options(root, &runner));
  int calls = 0;
  for (const auto size : {"512x512", "1344x768"}) {
    for (const auto& [seconds, frames] :
         std::vector<std::pair<std::string, int>>{{"5", 124},
                                                  {"8", 192},
                                                  {"10", 243},
                                                  {"14.375", 345},
                                                  {"30", 736},
                                                  {"60", 1450}}) {
      const auto response =
          Send(service, "POST", "/v1/videos",
               "{\"model\":\"minimax-h3\",\"prompt\":\"x\",\"size\":\"" +
                   std::string(size) + "\",\"seconds\":" + seconds + "}");
      Check(response.status == 202,
            "numeric aligned duration accepted: " + response.body);
      runner.WaitForCalls(++calls);
      WaitCompleted(service, CreatedId(response));
      Check(runner.latest().parameters.frames == frames,
            "duration reaches generation with official aligned frames");
    }
  }
  const std::string boundary = "h3-duration";
  const auto multipart = Send(service, "POST", "/v1/videos",
                              Multipart(boundary, {{"model", "minimax-h3"},
                                                   {"prompt", "x"},
                                                   {"size", "1344x768"},
                                                   {"seconds", "14.375"}}),
                              {}, "multipart/form-data; boundary=" + boundary);
  Check(multipart.status == 202, "multipart accepts fractional duration");
  runner.WaitForCalls(++calls);
  WaitCompleted(service, CreatedId(multipart));
  Check(runner.latest().parameters.frames == 345,
        "multipart resolves the maximum aligned duration");

  for (const auto seconds : {"0", "4", "60.418", "61", "120"}) {
    const auto response =
        Send(service, "POST", "/v1/videos",
             "{\"model\":\"minimax-h3\",\"prompt\":\"x\",\"seconds\":\"" +
                 std::string(seconds) + "\"}");
    Check(response.status == 400 &&
              response.body.find("invalid_seconds") != std::string::npos,
          "unsupported duration fails before job admission");
  }
  const auto mismatch = Send(
      service, "POST", "/v1/videos",
      R"({"model":"minimax-h3","prompt":"x","seconds":10,"gufo":{"frames":124}})");
  Check(mismatch.status == 400 &&
            mismatch.body.find("invalid_frames") != std::string::npos,
        "explicit frames cannot disagree with duration");
}

void TestLongPrompts(const std::filesystem::path& root) {
  FakeRunner runner;
  VideoJobService service(Options(root, &runner));
  std::string unicode;
  for (int i = 0; i < 2048; ++i)
    unicode += "e\xCC\x81";
  int calls = 0;
  for (const auto& prompt : {std::string(8192, 'A'), unicode}) {
    for (const bool multipart : {false, true}) {
      std::string body;
      std::string content_type;
      if (multipart) {
        body = Multipart(
            "long-prompt",
            {{"model", "minimax-h3"}, {"prompt", prompt}, {"seconds", "1"}});
        content_type = "multipart/form-data; boundary=long-prompt";
      } else {
        auto json = gufo::json::Value::object();
        json["model"] = "minimax-h3";
        json["prompt"] = prompt;
        json["seconds"] = "1";
        body = json.dump();
        content_type = "application/json";
      }
      const auto response =
          Send(service, "POST", "/v1/videos", body, {}, content_type);
      Check(response.status == 202,
            "byte length does not replace the encoder's token limit");
      runner.WaitForCalls(++calls);
      Check(runner.latest().prompt == prompt,
            "HTTP and job admission preserve the entire UTF-8 prompt");
      WaitCompleted(service, CreatedId(response));
    }
  }
}

void TestQueueSaturation(const std::filesystem::path& root) {
  FakeRunner runner(true);
  VideoJobService service(Options(root, &runner));
  const std::string body =
      R"({"model":"minimax-h3","prompt":"x","size":"512x512","seconds":"1","gufo":{"preset":"fast"}})";
  const HttpResponse first = Send(service, "POST", "/v1/videos", body);
  runner.WaitForCalls(1);
  const HttpResponse second = Send(service, "POST", "/v1/videos", body);
  const HttpResponse third = Send(service, "POST", "/v1/videos", body);
  Check(first.status == 202 && second.status == 202 && third.status == 429,
        "one active and one queued request enforce bounded admission");
  Check(std::ranges::any_of(
            third.headers,
            [](const auto& header) { return header.first == "Retry-After"; }),
        "queue saturation supplies Retry-After");
  Check(Send(service, "DELETE", "/v1/videos/" + CreatedId(first)).status == 200,
        "active request can be cancelled through DELETE");
  runner.WaitForCalls(2);
  runner.Release();
}

std::string MultipartWithFiles(
    std::string_view boundary,
    const std::vector<std::pair<std::string, std::string>>& fields,
    const std::vector<std::tuple<std::string, std::string, std::string>>&
        files) {
  std::string body;
  for (const auto& [name, value] : fields) {
    body += "--";
    body += boundary;
    body += "\r\nContent-Disposition: form-data; name=\"";
    body += name;
    body += "\"\r\n\r\n";
    body += value;
    body += "\r\n";
  }
  for (const auto& [name, filename, content] : files) {
    body += "--";
    body += boundary;
    body += "\r\nContent-Disposition: form-data; name=\"";
    body += name;
    body += "\"; filename=\"";
    body += filename;
    body += "\"\r\nContent-Type: application/octet-stream\r\n\r\n";
    body += content;
    body += "\r\n";
  }
  body += "--";
  body += boundary;
  body += "--\r\n";
  return body;
}

void TestLatentsAndFaceRefineEndpoint(const std::filesystem::path& root) {
  FakeRunner runner;
  VideoJobService service(Options(root, &runner));
  Check(service.ready(), service.initialization_error());
  const std::vector<std::uint8_t> png =
      HexToBytes(std::string_view(kTestPngHex, sizeof(kTestPngHex) - 1));
  const std::string ref_b64 = "data:image/png;base64," + Base64Encode(png);

  // 1) Generate MP4 with save_latents=true and a reference image.
  const std::string gen_body =
      R"({"model":"minimax-h3","prompt":"portrait video","size":"512x512","seconds":"1","gufo":{"save_latents":true},"references":[")" +
      ref_b64 + R"("]})";
  const HttpResponse gen_resp =
      Send(service, "POST", "/v1/videos", gen_body, {}, "application/json");
  Check(gen_resp.status == 202, "save_latents generation job is accepted");
  const std::string gen_id = CreatedId(gen_resp);
  runner.WaitForCalls(1);
  Check(!runner.latest().latents_directory.empty(),
        "save_latents populates latents_directory on runner request");
  WaitCompleted(service, gen_id);

  const HttpResponse lookup = Send(service, "GET", "/v1/videos/" + gen_id);
  Check(lookup.status == 200 &&
            lookup.body.find("\"has_latents\":true") != std::string::npos,
        "completed job exposes has_latents=true");

  const HttpResponse m_resp =
      Send(service, "GET", "/v1/videos/" + gen_id + "/latents/manifest.json");
  const HttpResponse v_resp =
      Send(service, "GET", "/v1/videos/" + gen_id + "/latents/video_final.f32");
  const HttpResponse a_resp =
      Send(service, "GET", "/v1/videos/" + gen_id + "/latents/audio_final.f32");
  const HttpResponse bad_lat =
      Send(service, "GET", "/v1/videos/" + gen_id + "/latents/other.bin");
  Check(m_resp.status == 200 && v_resp.status == 200 && a_resp.status == 200 &&
            v_resp.body == "fake-video-latent" && bad_lat.status == 404,
        "saved latent files are served and unknown names return 404");

  // 2) Refine from source_job_id (server-side saved latents + inherited ref).
  const std::string refine_src_body =
      R"({"model":"minimax-h3","source_job_id":")" + gen_id +
      R"(","gufo":{"face_refine_size":512,"face_refine_steps":8,"face_refine_denoise":0.35,"seed":123}})";
  const HttpResponse refine_src =
      Send(service, "POST", "/v1/videos/face-refine", refine_src_body, {},
           "application/json");
  Check(refine_src.status == 202, "face-refine from source_job_id is accepted");
  runner.WaitForCalls(2);
  {
    const VideoRequest req = runner.latest();
    Check(!req.decode_latents_directory.empty() &&
              req.input_video_path.empty() && req.parameters.face_refine &&
              req.parameters.face_refine_size == 512 &&
              req.parameters.face_refine_steps == 8 &&
              req.reference_images.size() == 1U,
          "source_job_id face-refine populates decode_latents_directory and "
          "inherits reference");
  }
  WaitCompleted(service, CreatedId(refine_src));

  // 3) Refine from uploaded latent files (after server TTL/restart).
  const std::string png_str(reinterpret_cast<const char*>(png.data()),
                            png.size());
  const std::string up_lat_body = MultipartWithFiles(
      "fr-latents-boundary",
      {{"model", "minimax-h3"},
       {"gufo", R"({"face_refine_size":384,"face_refine_steps":6})"}},
      {{"latent_manifest", "manifest.json", m_resp.body},
       {"latent_video", "video_final.f32", "fake-video-latent"},
       {"latent_audio", "audio_final.f32", "fake-audio-latent"},
       {"reference_0", "ref.png", png_str}});
  const HttpResponse refine_up_lat =
      Send(service, "POST", "/v1/videos/face-refine", up_lat_body, {},
           "multipart/form-data; boundary=fr-latents-boundary");
  Check(refine_up_lat.status == 202,
        "face-refine from uploaded latents is accepted");
  runner.WaitForCalls(3);
  Check(!runner.latest().decode_latents_directory.empty() &&
            std::filesystem::exists(runner.latest().decode_latents_directory /
                                    "video_final.f32"),
        "uploaded latent files are staged for decode_latents_directory");
  WaitCompleted(service, CreatedId(refine_up_lat));

  // 4) Refine normal uploaded MP4 video via input_video.
  const std::string up_mp4_body = MultipartWithFiles(
      "fr-mp4-boundary",
      {{"model", "minimax-h3"},
       {"gufo", R"({"face_refine_size":384,"face_refine_steps":6})"}},
      {{"input_video", "clip.mp4", "FAKE_MP4_BYTES"},
       {"reference_0", "ref.png", png_str}});
  const HttpResponse refine_mp4 =
      Send(service, "POST", "/v1/videos/face-refine", up_mp4_body, {},
           "multipart/form-data; boundary=fr-mp4-boundary");
  Check(refine_mp4.status == 202, "face-refine from input_video is accepted");
  runner.WaitForCalls(4);
  Check(!runner.latest().input_video_path.empty() &&
            runner.latest().decode_latents_directory.empty() &&
            runner.latest().parameters.face_refine,
        "input_video face-refine stages input_video_path");
  WaitCompleted(service, CreatedId(refine_mp4));

  // 5) Missing reference image with input_video is rejected.
  const std::string bad_mp4_body =
      MultipartWithFiles("fr-bad-boundary", {{"model", "minimax-h3"}},
                         {{"input_video", "clip.mp4", "FAKE_MP4_BYTES"}});
  const HttpResponse bad_mp4 =
      Send(service, "POST", "/v1/videos/face-refine", bad_mp4_body, {},
           "multipart/form-data; boundary=fr-bad-boundary");
  Check(bad_mp4.status == 400,
        "input_video face-refine without reference image is rejected");

  const HttpResponse s3_override = Send(
      service, "POST", "/v1/videos",
      R"({"prompt":"S3 override","model":"minimax-h3","size":"512x512","seconds":"5","gufo":{"s3_corrector":false}})");
  Check(s3_override.status == 202,
        "POST /v1/videos accepts boolean gufo.s3_corrector");
  runner.WaitForCalls(5);
  Check(runner.latest().parameters.s3_corrector == false,
        "gufo.s3_corrector override reaches VideoRequest");
  WaitCompleted(service, CreatedId(s3_override));

  const HttpResponse bad_s3 = Send(
      service, "POST", "/v1/videos",
      R"({"prompt":"Bad S3","model":"minimax-h3","size":"512x512","seconds":"5","gufo":{"s3_corrector":"yes"}})");
  Check(bad_s3.status == 400,
        "non-boolean gufo.s3_corrector returns 400");
}

void TestReferenceAudioMultipart(const std::filesystem::path& root) {
  FakeRunner runner;
  VideoJobService service(Options(root, &runner));
  Check(service.ready(), service.initialization_error());

  const std::string aud0 = "FAKE_AUDIO_BYTES_0";
  const std::string aud1 = "FAKE_AUDIO_BYTES_1";
  const std::string body = MultipartWithFiles(
      "ref-audio-boundary",
      {{"model", "minimax-h3"},
       {"prompt", "<Audio 1> speaks calmly"},
       {"size", "512x512"},
       {"seconds", "5"}},
      {{"reference_audio_0", "voice0.wav", aud0},
       {"reference_audio_1", "voice1.wav", aud1}});
  const HttpResponse resp =
      Send(service, "POST", "/v1/videos", body, {},
           "multipart/form-data; boundary=ref-audio-boundary");
  Check(resp.status == 202,
        "multipart reference_audio_0/1 request is accepted");
  runner.WaitForCalls(1);
  const VideoRequest req = runner.latest();
  Check(req.reference_audios.size() == 2U,
        "both reference_audio files reach the runner");
  const auto read_all = [](const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)),
                       std::istreambuf_iterator<char>());
  };
  Check(read_all(req.reference_audios[0]) == aud0 &&
            read_all(req.reference_audios[1]) == aud1,
        "staged reference audio bytes are verbatim");
  WaitCompleted(service, CreatedId(resp));

  const std::string empty_body = MultipartWithFiles(
      "ref-audio-empty",
      {{"model", "minimax-h3"},
       {"prompt", "x"},
       {"size", "512x512"},
       {"seconds", "5"}},
      {{"reference_audio_0", "empty.wav", ""}});
  const HttpResponse empty_resp =
      Send(service, "POST", "/v1/videos", empty_body, {},
           "multipart/form-data; boundary=ref-audio-empty");
  Check(empty_resp.status == 400 &&
            empty_resp.body.find("invalid_reference_audio") !=
                std::string::npos,
        "empty reference_audio_0 is rejected with 400");
}

}  // namespace

void minimax_h3_register(gufo::ext::Registry&);

int main() {
  gufo::ext::Registry registry;
  minimax_h3_register(registry);
  const std::filesystem::path base =
      std::filesystem::temp_directory_path() /
      ("gufo-video-api-test-" + std::to_string(gufo::platform::ProcessId()));
  std::error_code ignored;
  std::filesystem::remove_all(base, ignored);
  std::filesystem::create_directories(base);
  TestLifecycleAndRange(base / "lifecycle");
  TestKeyframeAnchors(base / "keyframes");
  TestValidation(base / "validation");
  TestDurations(base / "durations");
  TestLongPrompts(base / "long-prompts");
  TestQueueSaturation(base / "queue");
  TestLatentsAndFaceRefineEndpoint(base / "face-refine");
  TestReferenceAudioMultipart(base / "reference-audio");
  std::filesystem::remove_all(base, ignored);
  std::cout << "Video API contract tests passed.\n";
  return 0;
}
