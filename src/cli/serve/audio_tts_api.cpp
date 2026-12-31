#include "src/cli/serve/audio_tts_api.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <ranges>
#include <span>
#include <string>
#include <utility>

#include "src/cli/serve/audio_buffer.hpp"
#include "src/cli/serve/audio_stream.hpp"
#include "src/core/json.hpp"
#include "src/core/logging/logging.hpp"
#include "src/ext/tts.hpp"

namespace gufo::server {
namespace {

constexpr std::string_view kSpeechPath = "/v1/audio/speech";
constexpr std::string_view kVoicesPath = "/v1/audio/voices";
constexpr std::string_view kMusicJobsPath = "/v1/audio/music/jobs";
constexpr std::string_view kMusicJobsPrefix = "/v1/audio/music/jobs/";
constexpr std::size_t kMaximumInputBytes = 16U << 10U;
constexpr std::size_t kMaximumNewTokens = 32768;

std::uint64_t AudioDurationMs(std::size_t samples,
                              std::uint32_t sample_rate) noexcept {
  if (sample_rate == 0)
    return 0;
  const auto count = static_cast<std::uint64_t>(samples);
  return (count / sample_rate) * 1000ULL +
         ((count % sample_rate) * 1000ULL) / sample_rate;
}

bool ReadUnsigned(const json::Value& body, std::string_view name,
                  std::size_t default_value, std::size_t maximum,
                  std::size_t* output) {
  const json::Value* value = body.find(std::string(name));
  if (value == nullptr) {
    *output = default_value;
    return true;
  }
  if (!value->is_number()) {
    return false;
  }
  const double number = value->as_double();
  if (!std::isfinite(number) || number < 0.0 || std::floor(number) != number ||
      number > static_cast<double>(maximum)) {
    return false;
  }
  *output = static_cast<std::size_t>(number);
  return true;
}

bool ReadFloat(const json::Value& body, std::string_view name, float* output) {
  const auto* value = body.find(std::string(name));
  if (value == nullptr) {
    return true;
  }
  if (!value->is_number()) {
    return false;
  }
  *output = static_cast<float>(value->as_double());
  return std::isfinite(*output);
}

std::string SanitizeHeaderValue(std::string value) {
  std::erase_if(value, [](char c) { return c == '\r' || c == '\n'; });
  return value;
}

bool ValidSamplingOptions(const ext::TtsSamplingOptions& options) {
  const auto temperature = [](float value) {
    return std::isfinite(value) && value > 0.0F;
  };
  const auto top_p = [](float value) {
    return std::isfinite(value) && value > 0.0F && value <= 1.0F;
  };
  return temperature(options.temperature) &&
         temperature(options.predictor_temperature) &&
         temperature(options.repetition_penalty) && top_p(options.top_p) &&
         top_p(options.predictor_top_p);
}

HttpResponse Error(int status, std::string reason, std::string message,
                   std::string code) {
  json::Value root = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = "invalid_request_error";
  error["code"] = std::move(code);
  root["error"] = std::move(error);
  return {
      .status = status,
      .reason = std::move(reason),
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

void AppendU16(std::string* output, std::uint16_t value) {
  output->push_back(static_cast<char>(value & 0xFFU));
  output->push_back(static_cast<char>((value >> 8U) & 0xFFU));
}

void AppendU32(std::string* output, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8) {
    output->push_back(static_cast<char>((value >> shift) & 0xFFU));
  }
}

std::string EncodeWavWithChannels(std::span<const float> samples,
                                  std::uint32_t sample_rate,
                                  std::uint16_t channels, bool round_nearest) {
  constexpr std::uint16_t bits_per_sample = 16;
  const std::uint16_t bytes_per_sample =
      bits_per_sample / static_cast<std::uint16_t>(8);
  const std::uint16_t block_align =
      static_cast<std::uint16_t>(channels * bytes_per_sample);
  const std::size_t maximum_values =
      std::numeric_limits<std::uint32_t>::max() / bytes_per_sample;
  if (sample_rate == 0 || channels == 0 || samples.size() > maximum_values ||
      (samples.size() % channels) != 0) {
    return {};
  }
  const auto data_bytes =
      static_cast<std::uint32_t>(samples.size() * bytes_per_sample);
  std::string output;
  output.reserve(44U + data_bytes);
  output.append("RIFF", 4);
  AppendU32(&output, 36U + data_bytes);
  output.append("WAVEfmt ", 8);
  AppendU32(&output, 16);
  AppendU16(&output, 1);
  AppendU16(&output, channels);
  AppendU32(&output, sample_rate);
  AppendU32(&output, sample_rate * block_align);
  AppendU16(&output, block_align);
  AppendU16(&output, bits_per_sample);
  output.append("data", 4);
  AppendU32(&output, data_bytes);
  for (const float sample : samples) {
    if (!std::isfinite(sample))
      return {};
    const float bounded = std::clamp(sample, -1.0F, 1.0F);
    const float scaled = bounded * static_cast<float>(32767);
    const auto pcm = static_cast<std::int16_t>(
        round_nearest ? std::lrintf(scaled) : static_cast<long>(scaled));
    AppendU16(&output, static_cast<std::uint16_t>(pcm));
  }
  return output;
}

std::string EncodeWav(std::span<const float> samples,
                      std::uint32_t sample_rate) {
  return EncodeWavWithChannels(samples, sample_rate, 1,
                               /*round_nearest=*/false);
}

std::string EncodeResultWav(const ext::SynthesisResult& result) {
  if (!result.stereo_samples.empty() &&
      (result.stereo_samples.size() % 2U) == 0 &&
      (result.sample_count == 0 ||
       result.stereo_samples.size() == result.sample_count * 2U)) {
    return EncodeWavWithChannels(result.stereo_samples, result.sample_rate, 2,
                                 /*round_nearest=*/true);
  }
  return EncodeWav(result.samples, result.sample_rate);
}

HttpResponse Voices(TtsService& service) {
  json::Value root = json::Value::object();
  root["object"] = "list";
  root["schema"] = std::string(kAudioTtsApiSchema);
  json::Value data = json::Value::array();
  json::Value names = json::Value::array();
  for (const std::string& voice : service.voices()) {
    json::Value item = json::Value::object();
    item["id"] = voice;
    item["object"] = "voice";
    item["model"] = service.model_id();
    data.push_back(std::move(item));
    names.push_back(json::Value(voice));
  }
  root["data"] = std::move(data);
  // `data` carries the OpenAI-style {object, data} envelope the rest of this
  // API uses. `voices` repeats the same names as a flat array because clients
  // that front this endpoint accept only a bare array or a `voices` key --
  // llama-swap, for one, silently substitutes its own default list when it
  // finds neither, so registered voices never reach its UI. Keep both.
  root["voices"] = std::move(names);
  return {
      .status = 200,
      .reason = "OK",
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

struct ParsedSpeechRequest {
  ext::SynthesisRequest synthesis;
  bool pcm{false};
  bool sse{false};
};

std::optional<HttpResponse> ParseSpeechRequest(const HttpRequest& request,
                                               TtsService& service,
                                               ParsedSpeechRequest* out) {
  json::Value body;
  try {
    body = json::parse(request.body);
  } catch (const std::exception&) {
    return Error(400, "Bad Request", "request body must be valid JSON",
                 "parse_error");
  }
  // As in vLLM and the other OpenAI-compatible servers, unknown members are
  // ignored.
  if (!body.is_object()) {
    return Error(400, "Bad Request", "request body must be a JSON object",
                 "invalid_body");
  }
  const json::Value* model = body.find("model");
  const json::Value* input = body.find("input");
  const json::Value* voice = body.find("voice");
  if (model == nullptr || !model->is_string() || input == nullptr ||
      !input->is_string() || (voice != nullptr && !voice->is_string())) {
    return Error(400, "Bad Request",
                 "'model' and 'input' must be strings; 'voice' must be a "
                 "string when supplied",
                 "invalid_parameter_type");
  }
  if (!service.serves_model(model->str())) {
    return Error(400, "Bad Request", "unsupported audio speech model",
                 "invalid_model");
  }
  if (input->str().empty()) {
    return Error(400, "Bad Request", "'input' must not be empty",
                 "missing_input");
  }
  if (input->str().size() > kMaximumInputBytes) {
    return Error(413, "Payload Too Large",
                 "audio speech input exceeds 16384 UTF-8 bytes",
                 "input_too_large");
  }
  const auto& cond = service.conditioning();
  const std::vector<std::string> voices = service.voices();
  if (cond.require_voice && voice == nullptr) {
    return Error(400, "Bad Request",
                 "this TTS model requires a 'voice' speaker", "missing_voice");
  }
  std::string fallback_voice = cond.default_voice;
  if ((fallback_voice.empty() ||
       std::ranges::find(voices, fallback_voice) == voices.end()) &&
      !voices.empty()) {
    fallback_voice = voices.front();
  }
  const std::string selected_voice =
      voice != nullptr ? voice->str() : fallback_voice;
  if (std::ranges::find(voices, selected_voice) == voices.end()) {
    return Error(400, "Bad Request", "unsupported Qwen3-TTS voice",
                 "invalid_voice");
  }
  for (const std::string_view name : {"language", "instructions"}) {
    const json::Value* value = body.find(std::string(name));
    if (value != nullptr && !value->is_string()) {
      return Error(400, "Bad Request",
                   "'" + std::string(name) + "' must be a string",
                   "invalid_parameter_type");
    }
  }
  const std::string instructions = body.member_str("instructions");
  if (cond.instructions == ext::TtsConditioningMode::kRequired &&
      instructions.empty()) {
    return Error(400, "Bad Request",
                 "VoiceDesign requests require non-empty 'instructions'",
                 "missing_instruction");
  }
  if (cond.instructions == ext::TtsConditioningMode::kUnsupported &&
      body.find("instructions") != nullptr && !instructions.empty()) {
    return Error(400, "Bad Request",
                 "instructions are not supported by this TTS model",
                 "unsupported_field");
  }
  const bool has_reference_fields = body.find("reference_audio") != nullptr ||
                                    body.find("reference_text") != nullptr ||
                                    body.find("voice_clone_mode") != nullptr;
  AudioBuffer reference_audio;
  std::string reference_text;
  bool speaker_embedding_only = false;
  const TtsVoicePreset* preset = service.voice_preset(selected_voice);
  if (preset != nullptr) {
    if (!cond.reference_presets) {
      return Error(400, "Bad Request",
                   "voice presets are not supported by this TTS model",
                   "unsupported_field");
    }
    // The named preset already carries the reference audio, so accepting
    // per-request reference fields too would leave which one wins ambiguous.
    if (has_reference_fields) {
      return Error(400, "Bad Request",
                   "voice '" + selected_voice +
                       "' is a preset that already supplies reference audio",
                   "unsupported_field");
    }
    reference_audio = preset->reference_audio;
    reference_text = preset->reference_text;
    speaker_embedding_only = preset->speaker_embedding_only;
  } else if (has_reference_fields ||
             cond.reference_audio == ext::TtsConditioningMode::kRequired ||
             !cond.unconditioned) {
    if (cond.reference_audio == ext::TtsConditioningMode::kUnsupported) {
      return Error(400, "Bad Request",
                   "reference audio fields are not supported by this TTS "
                   "model",
                   "unsupported_field");
    }
    const json::Value* encoded_audio = body.find("reference_audio");
    const json::Value* clone_text = body.find("reference_text");
    const json::Value* clone_mode = body.find("voice_clone_mode");
    if (encoded_audio == nullptr || !encoded_audio->is_string()) {
      return Error(400, "Bad Request",
                   "voice cloning requires base64 WAV "
                   "'reference_audio'",
                   "missing_reference_audio");
    }
    if (clone_mode != nullptr &&
        (!clone_mode->is_string() ||
         (clone_mode->str() != "icl" &&
          clone_mode->str() != "speaker_embedding_only"))) {
      return Error(400, "Bad Request",
                   "'voice_clone_mode' must be 'icl' or "
                   "'speaker_embedding_only'",
                   "invalid_voice_clone_mode");
    }
    speaker_embedding_only =
        clone_mode != nullptr && clone_mode->str() == "speaker_embedding_only";
    if (!speaker_embedding_only &&
        (clone_text == nullptr || !clone_text->is_string() ||
         clone_text->str().empty())) {
      return Error(400, "Bad Request",
                   "ICL voice cloning requires non-empty "
                   "'reference_text'",
                   "missing_reference_text");
    }
    if (clone_text != nullptr && !clone_text->is_string()) {
      return Error(400, "Bad Request", "'reference_text' must be a string",
                   "invalid_parameter_type");
    }
    std::string audio_error;
    if (!DecodeBase64Wav(encoded_audio->str(), &reference_audio,
                         &audio_error)) {
      return Error(400, "Bad Request", std::move(audio_error),
                   "invalid_reference_audio");
    }
    reference_text = clone_text == nullptr ? std::string{} : clone_text->str();
  }
  const auto* stream_format = body.find("stream_format");
  if (stream_format != nullptr &&
      (!stream_format->is_string() ||
       (stream_format->str() != "audio" && stream_format->str() != "sse"))) {
    return Error(400, "Bad Request", "'stream_format' must be 'audio' or 'sse'",
                 "invalid_stream_format");
  }
  const bool sse = stream_format != nullptr && stream_format->str() == "sse";
  const auto* format = body.find("response_format");
  const bool pcm = format != nullptr ? format->str() == "pcm" : sse;
  if (format != nullptr && (!format->is_string() || (format->str() != "wav" &&
                                                     format->str() != "pcm"))) {
    return Error(400, "Bad Request", "'response_format' must be 'wav' or 'pcm'",
                 "invalid_response_format");
  }
  if (sse && !pcm)
    return Error(400, "Bad Request", "SSE audio requires response_format 'pcm'",
                 "invalid_response_format");
  if (const json::Value* speed = body.find("speed");
      speed != nullptr && (!speed->is_number() || speed->as_double() != 1.0)) {
    return Error(400, "Bad Request",
                 "Qwen3-TTS currently supports speed 1.0 only",
                 "invalid_speed");
  }
  std::size_t max_new_tokens = 0;
  if (!ReadUnsigned(body, "max_new_tokens", kMaximumNewTokens,
                    kMaximumNewTokens, &max_new_tokens) ||
      max_new_tokens == 0) {
    return Error(400, "Bad Request",
                 "'max_new_tokens' must be between 1 and 32768",
                 "invalid_max_new_tokens");
  }
  std::size_t seed = 0;
  if (!ReadUnsigned(body, "seed", 42, std::numeric_limits<std::uint32_t>::max(),
                    &seed)) {
    return Error(400, "Bad Request", "'seed' must be a uint32", "invalid_seed");
  }
  bool greedy = false;
  if (const json::Value* value = body.find("greedy")) {
    if (!value->is_bool()) {
      return Error(400, "Bad Request", "'greedy' must be a boolean",
                   "invalid_greedy");
    }
    greedy = value->as_bool();
  }
  ext::TtsSamplingOptions sampling;
  sampling.seed = static_cast<std::uint32_t>(seed);
  sampling.sample = !greedy;
  sampling.predictor_sample = !greedy;
  if (const auto* value = body.find("subtalker_dosample")) {
    if (!value->is_bool()) {
      return Error(400, "Bad Request", "'subtalker_dosample' must be boolean",
                   "invalid_sampling");
    }
    sampling.predictor_sample = value->as_bool();
  }
  if (!ReadUnsigned(body, "top_k", sampling.top_k,
                    std::numeric_limits<std::uint32_t>::max(),
                    &sampling.top_k) ||
      !ReadUnsigned(body, "subtalker_top_k", sampling.predictor_top_k,
                    std::numeric_limits<std::uint32_t>::max(),
                    &sampling.predictor_top_k) ||
      !ReadFloat(body, "temperature", &sampling.temperature) ||
      !ReadFloat(body, "top_p", &sampling.top_p) ||
      !ReadFloat(body, "repetition_penalty", &sampling.repetition_penalty) ||
      !ReadFloat(body, "subtalker_temperature",
                 &sampling.predictor_temperature) ||
      !ReadFloat(body, "subtalker_top_p", &sampling.predictor_top_p) ||
      !ValidSamplingOptions(sampling)) {
    return Error(400, "Bad Request", "invalid Qwen3-TTS sampling options",
                 "invalid_sampling");
  }

  std::string continuation_id;
  if (const json::Value* cid = body.find("continuation_id"); cid != nullptr) {
    if (!cid->is_string()) {
      return Error(400, "Bad Request", "'continuation_id' must be a string",
                   "invalid_parameter_type");
    }
    continuation_id = cid->str();
    if (continuation_id.size() > 128) {
      return Error(400, "Bad Request", "'continuation_id' is too long",
                   "invalid_parameter");
    }
    if (!continuation_id.empty() && !cond.continuation) {
      return Error(400, "Bad Request",
                   "continuation is not supported by this TTS model",
                   "unsupported_field");
    }
  }
  double cut_seconds = -1.0;
  if (const json::Value* cut = body.find("cut_seconds"); cut != nullptr) {
    if (!cut->is_number() || !std::isfinite(cut->as_double()) ||
        cut->as_double() < 0.0) {
      return Error(400, "Bad Request",
                   "'cut_seconds' must be a non-negative finite number",
                   "invalid_parameter");
    }
    if (continuation_id.empty()) {
      return Error(400, "Bad Request",
                   "'cut_seconds' requires 'continuation_id'",
                   "invalid_parameter");
    }
    cut_seconds = cut->as_double();
  }

  // A registered voice may declare the language it speaks, which spares
  // callers from repeating it -- naming an Italian voice without a language
  // would otherwise synthesize it as English. An explicit request language
  // still wins, so one voice can be driven in another language on purpose.
  std::string language = body.member_str("language");
  if (language.empty()) {
    language = (preset != nullptr && !preset->language.empty())
                   ? preset->language
                   : std::string("english");
  }

  out->synthesis = ext::SynthesisRequest{
      .text = input->str(),
      .speaker = selected_voice,
      .language = std::move(language),
      .instruct = std::move(instructions),
      .reference_audio =
          ext::TtsAudioBuffer{
              .sample_rate = reference_audio.sample_rate,
              .channels = reference_audio.channels,
              .samples = std::move(reference_audio.samples),
          },
      .reference_text = std::move(reference_text),
      .speaker_embedding_only = speaker_embedding_only,
      .max_new_tokens = max_new_tokens,
      .sampling = sampling,
      .continuation_source_id = std::move(continuation_id),
      .cut_seconds = cut_seconds,
  };
  out->pcm = pcm;
  out->sse = sse;
  return std::nullopt;
}

json::Value JobSnapshotJson(const TtsJobSnapshot& snap) {
  json::Value root = json::Value::object();
  root["job_id"] = snap.id;
  root["status"] = snap.status;
  root["stage"] = snap.stage;
  root["detail"] = snap.detail;
  root["progress"] = snap.progress;
  root["stage_progress"] = snap.stage_progress;
  root["elapsed_ms"] = snap.elapsed_ms;
  if (!snap.error.empty())
    root["error"] = snap.error;
  if (!snap.session_id.empty())
    root["session_id"] = snap.session_id;
  if (snap.audio_bytes > 0)
    root["audio_bytes"] = static_cast<std::int64_t>(snap.audio_bytes);
  if (!snap.metadata_json.empty()) {
    try {
      root["metadata"] = json::parse(snap.metadata_json);
    } catch (const std::exception&) {
      root["metadata_json"] = snap.metadata_json;
    }
  }
  return root;
}

HttpResponse HandleMusicJobs(const HttpRequest& request, TtsService& service) {
  if (request.path == kMusicJobsPath) {
    if (request.method != "POST") {
      return Error(405, "Method Not Allowed", "use POST to create a music job",
                   "method_not_allowed");
    }
    ParsedSpeechRequest parsed;
    if (auto err = ParseSpeechRequest(request, service, &parsed))
      return *err;
    const std::string job_id = service.SubmitAsyncJob(
        std::move(parsed.synthesis),
        [](const ext::SynthesisResult& res) { return EncodeResultWav(res); });
    json::Value body = json::Value::object();
    body["job_id"] = job_id;
    body["status"] = "queued";
    return {
        .status = 202,
        .reason = "Accepted",
        .body = body.dump(),
        .headers = {{"Cache-Control", "no-store"}},
        .streaming_body = {},
    };
  }

  const std::string_view tail =
      std::string_view(request.path).substr(kMusicJobsPrefix.size());
  const std::size_t slash = tail.find('/');
  const std::string_view job_id =
      (slash == std::string_view::npos) ? tail : tail.substr(0, slash);
  const std::string_view sub =
      (slash == std::string_view::npos) ? std::string_view{}
                                        : tail.substr(slash + 1);
  if (job_id.empty()) {
    return Error(404, "Not Found", "missing music job id", "not_found");
  }

  if (sub.empty()) {
    if (request.method == "GET") {
      const auto snap = service.GetAsyncJob(job_id);
      if (!snap.has_value()) {
        return Error(404, "Not Found", "music job not found", "not_found");
      }
      return {
          .status = 200,
          .reason = "OK",
          .body = JobSnapshotJson(*snap).dump(),
          .headers = {{"Cache-Control", "no-store"}},
          .streaming_body = {},
      };
    }
    if (request.method == "DELETE") {
      if (!service.CancelAsyncJob(job_id, /*remove=*/true)) {
        return Error(404, "Not Found", "music job not found", "not_found");
      }
      json::Value body = json::Value::object();
      body["job_id"] = std::string(job_id);
      body["status"] = "cancelled";
      return {
          .status = 200,
          .reason = "OK",
          .body = body.dump(),
          .headers = {{"Cache-Control", "no-store"}},
          .streaming_body = {},
      };
    }
    return Error(405, "Method Not Allowed", "unsupported method on music job",
                 "method_not_allowed");
  }

  if (sub == "cancel") {
    if (request.method != "POST") {
      return Error(405, "Method Not Allowed", "use POST to cancel a music job",
                   "method_not_allowed");
    }
    if (!service.CancelAsyncJob(job_id, /*remove=*/false)) {
      return Error(404, "Not Found", "music job not found", "not_found");
    }
    json::Value body = json::Value::object();
    body["job_id"] = std::string(job_id);
    body["status"] = "cancelling";
    return {
        .status = 200,
        .reason = "OK",
        .body = body.dump(),
        .headers = {{"Cache-Control", "no-store"}},
        .streaming_body = {},
    };
  }

  if (sub == "audio") {
    if (request.method != "GET") {
      return Error(405, "Method Not Allowed", "use GET to download job audio",
                   "method_not_allowed");
    }
    auto hit = service.GetAsyncJobAudio(job_id);
    if (!hit.has_value()) {
      const auto snap = service.GetAsyncJob(job_id);
      if (!snap.has_value()) {
        return Error(404, "Not Found", "music job not found", "not_found");
      }
      return Error(409, "Conflict",
                   "music job audio is not ready (status=" + snap->status + ")",
                   "job_not_ready");
    }
    const auto& snap = hit->first;
    std::vector<std::pair<std::string, std::string>> headers{
        {"Content-Type", "audio/wav"},
        {"Cache-Control", "no-store"},
        {"X-Gufo-Schema", std::string(kAudioTtsApiSchema)},
        {"X-Gufo-TTS-Backend", service.backend_name()},
        {"X-Gufo-Codec-Steps", std::to_string(snap.codec_steps)},
    };
    if (!snap.session_id.empty()) {
      headers.emplace_back("X-Gufo-Session-Id",
                           SanitizeHeaderValue(snap.session_id));
    }
    if (!snap.metadata_json.empty()) {
      headers.emplace_back("X-Gufo-Music-Meta",
                           SanitizeHeaderValue(snap.metadata_json));
    }
    return {
        .status = 200,
        .reason = "OK",
        .body = std::move(hit->second),
        .headers = std::move(headers),
        .streaming_body = {},
    };
  }

  return Error(404, "Not Found", "unknown music job sub-route", "not_found");
}

HttpResponse Speech(const HttpRequest& request, TtsService& service,
                    bool validate_only = false) {
  ParsedSpeechRequest parsed;
  if (auto err = ParseSpeechRequest(request, service, &parsed))
    return *err;
  if (validate_only)
    return {};
  auto& synthesis = parsed.synthesis;
  const bool pcm = parsed.pcm;
  const bool sse = parsed.sse;
  if (pcm) {
    auto log = std::make_shared<HttpResponse::StreamLog>();
    HttpResponse response;
    response.headers = {
        {"Content-Type", sse ? "text/event-stream" : "audio/pcm"},
        {"Cache-Control", "no-cache"},
        {"X-Gufo-TTS-Backend", service.backend_name()}};
    response.stream_log = log;
    response
        .streaming_body = [&service, synthesis = std::move(synthesis),
                           cancelled = request.is_cancelled, log, sse,
                           request_id = request.request_id](
                              const HttpResponse::BodyWriter& write) mutable {
      const auto started = std::chrono::steady_clock::now();
      std::size_t samples = 0;
      bool disconnected = false;
      bool invalid_audio = false;
      synthesis.on_audio = [&](std::span<const float> chunk) {
        if (cancelled && cancelled())
          return false;
        std::string bytes = EncodePcm16(chunk);
        if (!chunk.empty() && bytes.empty()) {
          invalid_audio = true;
          return false;
        }
        if (sse) {
          auto event = json::Value::object();
          event["type"] = "speech.audio.delta";
          event["audio"] = EncodeAudioBase64(bytes);
          event["response_format"] = "pcm";
          bytes = "event: speech.audio.delta\ndata: " + event.dump() + "\n\n";
        }
        disconnected = !write(bytes);
        samples += chunk.size();
        return !disconnected;
      };
      ext::SynthesisResult result;
      std::string error;
      const auto check = [&] {
        return disconnected || (cancelled && cancelled());
      };
      if (!service.Synthesize(synthesis, check, &result, &error)) {
        const bool invalid_result = error == kInvalidSynthesisResultError;
        log->error_code = (invalid_audio || invalid_result) ? "invalid_audio"
                          : check() ? "cancelled"
                                    : "generation_failed";
        if (invalid_audio)
          error = "Qwen3-TTS produced invalid audio";
        if (!check() && !error.empty()) {
          Logger::Error("tts", "request=" + request_id +
                                   " event=stream_failed reason=" + error);
        }
        if (sse && !check()) {
          auto event = json::Value::object();
          event["type"] = "error";
          event["message"] = error;
          log->error_event_sent =
              write("event: error\ndata: " + event.dump() + "\n\n");
        }
      } else if (sse) {
        (void)write(
            "event: speech.audio.done\ndata: "
            "{\"type\":\"speech.audio.done\"}\n\n");
      }
      synthesis.on_audio = {};
      log->details =
          "model=" + service.model_id() + " stream=" + (sse ? "sse" : "pcm") +
          " audio_ms=" +
          std::to_string(AudioDurationMs(samples, service.sample_rate())) +
          " synthesis_ms=" +
          std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count());
    };
    return response;
  }
  ext::SynthesisResult result;
  std::string error;
  const auto started = std::chrono::steady_clock::now();
  if (!service.Synthesize(synthesis, request.is_cancelled, &result, &error)) {
    if (request.is_cancelled && request.is_cancelled()) {
      return Error(499, "Client Closed Request", "audio generation cancelled",
                   "cancelled");
    }
    const std::string code = error == kInvalidSynthesisResultError
                                 ? "invalid_audio"
                                 : "generation_failed";
    return Error(500, "Internal Server Error", std::move(error), code);
  }
  std::string wav = EncodeResultWav(result);
  if (wav.empty()) {
    return Error(500, "Internal Server Error",
                 "Qwen3-TTS produced invalid audio", "invalid_audio");
  }
  std::vector<std::pair<std::string, std::string>> headers{
      {"Content-Type", "audio/wav"},
      {"X-Gufo-Schema", std::string(kAudioTtsApiSchema)},
      {"X-Gufo-TTS-Backend", service.backend_name()},
      {"X-Gufo-Codec-Steps",
       std::to_string(result.codes.size() /
                      std::max<std::uint32_t>(1, result.code_groups))},
  };
  if (!result.session_id.empty()) {
    headers.emplace_back("X-Gufo-Session-Id",
                         SanitizeHeaderValue(result.session_id));
  }
  if (!result.metadata_json.empty()) {
    headers.emplace_back("X-Gufo-Music-Meta",
                         SanitizeHeaderValue(result.metadata_json));
  }
  return {
      .status = 200,
      .reason = "OK",
      .body = std::move(wav),
      .headers = std::move(headers),
      .streaming_body = {},
      .log_details =
          "model=" + service.model_id() + " codec_steps=" +
          std::to_string(result.codes.size() /
                         std::max<std::uint32_t>(1, result.code_groups)) +
          " audio_ms=" +
          std::to_string(
              AudioDurationMs(result.samples.size(), result.sample_rate)) +
          " synthesis_ms=" +
          std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count()),
  };
}

}  // namespace

HttpResponse ValidateAudioTtsRequest(const HttpRequest& request,
                                     TtsService& service) {
  return Speech(request, service, true);
}

bool IsAudioTtsApiPath(std::string_view path) noexcept {
  return path == kSpeechPath || path == kVoicesPath ||
         path == kMusicJobsPath || path.starts_with(kMusicJobsPrefix);
}

HttpResponse HandleAudioTtsApiRequest(const HttpRequest& request,
                                      TtsService& service) {
  if (request.path == kVoicesPath && request.method == "GET") {
    return Voices(service);
  }
  if (request.path == kSpeechPath && request.method == "POST") {
    return Speech(request, service);
  }
  if (request.path == kMusicJobsPath ||
      request.path.starts_with(kMusicJobsPrefix)) {
    return HandleMusicJobs(request, service);
  }
  return Error(405, "Method Not Allowed",
               "HTTP method is not supported for this audio endpoint",
               "method_not_allowed");
}

}  // namespace gufo::server
