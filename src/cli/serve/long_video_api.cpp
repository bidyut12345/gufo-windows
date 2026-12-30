#include "src/cli/serve/long_video_api.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <optional>
#include <ranges>
#include <string>
#include <utility>
#include <vector>

#include "src/cli/serve/multipart.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/ext/video.hpp"

namespace gufo::server {
namespace {

constexpr std::string_view kLongVideosPath = "/v1/long-videos";
constexpr double kMaximumExactJsonInteger = 9007199254740991.0;
constexpr std::size_t kMaximumLongMultipartFields = 512;
constexpr std::size_t kMaximumAudioUploadBytes = 128ULL << 20U;
constexpr std::size_t kMaxSegments = 120;
constexpr int kMaxTotalFrames = 14400;  // 10 minutes @ 24 fps

std::optional<int> ResolveDurationFrames(std::string_view provider_id,
                                         std::string_view seconds,
                                         std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider != nullptr && provider->resolve_duration_frames != nullptr) {
    return provider->resolve_duration_frames(seconds, error);
  }
  if (error != nullptr) {
    *error = "video provider '" + std::string(provider_id) + "' not available";
  }
  return std::nullopt;
}

std::optional<ext::VideoParameters> ResolveGenerationPreset(
    std::string_view provider_id, std::string_view preset,
    std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider != nullptr && provider->resolve_preset != nullptr) {
    return provider->resolve_preset(preset, error);
  }
  if (error != nullptr) {
    *error = "video provider '" + std::string(provider_id) + "' not available";
  }
  return std::nullopt;
}

bool ValidateGenerationParameters(std::string_view provider_id,
                                  const ext::VideoParameters& parameters,
                                  std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider != nullptr && provider->validate_parameters != nullptr) {
    return provider->validate_parameters(parameters, error);
  }
  if (error != nullptr) {
    *error = "video provider '" + std::string(provider_id) + "' not available";
  }
  return false;
}

HttpResponse Error(int status, std::string reason, std::string message,
                   std::string code) {
  json::Value root = json::Value::object();
  json::Value err = json::Value::object();
  err["message"] = std::move(message);
  err["type"] = "invalid_request_error";
  err["code"] = std::move(code);
  root["error"] = std::move(err);
  return {
      .status = status,
      .reason = std::move(reason),
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
      .log_details = {},
  };
}

json::Value SnapshotValue(const LongVideoJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["id"] = snapshot.id;
  root["object"] = "long_video";
  root["schema"] = std::string(kLongVideoApiSchema);
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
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
  if (snapshot.completed_at > 0) {
    root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  } else {
    root["completed_at"] = json::Value();
  }
  if (snapshot.expires_at > 0) {
    root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  } else {
    root["expires_at"] = json::Value();
  }
  if (snapshot.error_code.empty()) {
    root["error"] = json::Value();
  } else {
    json::Value err = json::Value::object();
    err["code"] = snapshot.error_code;
    err["message"] = snapshot.error_message;
    root["error"] = std::move(err);
  }
  return root;
}

HttpResponse SnapshotResponse(int status, std::string reason,
                              const LongVideoJobSnapshot& snapshot) {
  return {
      .status = status,
      .reason = std::move(reason),
      .body = SnapshotValue(snapshot).dump(),
      .headers = {},
      .streaming_body = {},
      .log_details = "long_job=" + snapshot.id +
                     " state=" + std::string(ToString(snapshot.status)) +
                     " segments=" + std::to_string(snapshot.segment_count),
  };
}

bool HasOnlyMembers(const json::Value& value,
                    std::initializer_list<std::string_view> allowed) {
  return std::ranges::all_of(value.members(), [&](const auto& member) {
    return std::ranges::find(allowed, member.first) != allowed.end();
  });
}

std::string_view TrimAscii(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front())) != 0) {
    value.remove_prefix(1);
  }
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back())) != 0) {
    value.remove_suffix(1);
  }
  return value;
}

bool EqualCaseInsensitive(std::string_view left, std::string_view right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(left[i])) !=
        std::tolower(static_cast<unsigned char>(right[i]))) {
      return false;
    }
  }
  return true;
}

bool ParseSizeString(std::string_view size, int* width, int* height) {
  const std::size_t sep = size.find('x');
  if (sep == std::string_view::npos || sep == 0 || sep + 1 >= size.size()) {
    return false;
  }
  int w = 0;
  int h = 0;
  const auto [w_end, w_ec] = std::from_chars(size.data(), size.data() + sep, w);
  const auto [h_end, h_ec] =
      std::from_chars(size.data() + sep + 1, size.data() + size.size(), h);
  if (w_ec != std::errc{} || w_end != size.data() + sep ||
      h_ec != std::errc{} || h_end != size.data() + size.size() || w <= 0 ||
      h <= 0) {
    return false;
  }
  *width = w;
  *height = h;
  return true;
}

std::optional<std::uint64_t> JsonUnsigned(const json::Value* value) {
  if (value == nullptr || !value->is_number()) {
    return std::nullopt;
  }
  const double number = value->as_double(-1.0);
  if (!std::isfinite(number) || number < 0.0 ||
      number > kMaximumExactJsonInteger || std::floor(number) != number) {
    return std::nullopt;
  }
  return static_cast<std::uint64_t>(number);
}

std::optional<int> JsonInt(const json::Value* value) {
  const auto parsed = JsonUnsigned(value);
  if (!parsed.has_value() ||
      *parsed > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    return std::nullopt;
  }
  return static_cast<int>(*parsed);
}

// Decodes a standard base64 data URL ("data:<mime>;base64,<payload>") into raw
// bytes (for audio reference / driving audio uploads in JSON payloads).
bool DecodeBase64DataUrl(std::string_view url, std::size_t max_bytes,
                         std::vector<std::uint8_t>* out, std::string* error) {
  out->clear();
  if (!url.starts_with("data:")) {
    if (error != nullptr) {
      *error = "expected a base64 data: URL";
    }
    return false;
  }
  const std::size_t comma = url.find(',');
  if (comma == std::string_view::npos) {
    if (error != nullptr) {
      *error = "malformed data: URL (missing comma)";
    }
    return false;
  }
  const std::string_view header = url.substr(5, comma - 5);
  if (header.find(";base64") == std::string_view::npos) {
    if (error != nullptr) {
      *error = "data: URL must be base64-encoded";
    }
    return false;
  }
  const std::string_view b64 = url.substr(comma + 1);
  if (b64.empty()) {
    if (error != nullptr) {
      *error = "empty base64 payload";
    }
    return false;
  }
  auto decode_char = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z')
      return c - 'A';
    if (c >= 'a' && c <= 'z')
      return c - 'a' + 26;
    if (c >= '0' && c <= '9')
      return c - '0' + 52;
    if (c == '+')
      return 62;
    if (c == '/')
      return 63;
    return -1;
  };
  out->reserve((b64.size() / 4U) * 3U + 3U);
  std::uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : b64) {
    if (c == '=' || std::isspace(c) != 0) {
      continue;
    }
    const int v = decode_char(c);
    if (v < 0) {
      out->clear();
      if (error != nullptr) {
        *error = "invalid base64 character in data: URL";
      }
      return false;
    }
    acc = (acc << 6U) | static_cast<std::uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back(static_cast<std::uint8_t>((acc >> bits) & 0xFFU));
      if (out->size() > max_bytes) {
        out->clear();
        if (error != nullptr) {
          *error = "decoded data: URL exceeds byte limit";
        }
        return false;
      }
    }
  }
  if (out->empty()) {
    if (error != nullptr) {
      *error = "decoded data: URL is empty";
    }
    return false;
  }
  return true;
}

std::optional<std::string> DecodeImageBytes(
    const json::Value* value,
    const std::map<std::string, std::string>& binary_fields,
    std::string_view field, std::vector<std::uint8_t>* out) {
  const auto uploaded = binary_fields.find(std::string(field));
  if (uploaded != binary_fields.end()) {
    out->assign(uploaded->second.begin(), uploaded->second.end());
  } else if (value != nullptr && value->is_string() &&
             value->str().starts_with("data:")) {
    try {
      core::ImageReadBudget budget;
      *out = core::ReadImageUrl(value->str(), budget);
    } catch (const std::exception&) {
      out->clear();
      return "'" + std::string(field) +
             "' could not be read; provide an image data URL or file upload";
    }
  } else if (value == nullptr) {
    return std::nullopt;
  } else {
    return "'" + std::string(field) +
           "' must be a base64 image data URL or file upload";
  }
  if (out->empty() || out->size() > core::kMaxEncodedImageBytes) {
    return "'" + std::string(field) +
           "' is empty or exceeds the encoded image limit";
  }
  try {
    const core::Image decoded = core::DecodeImage(*out);
    if (decoded.width == 0 || decoded.height == 0) {
      throw std::invalid_argument("empty decode");
    }
  } catch (const std::exception&) {
    return "'" + std::string(field) +
           "' is not a decodable PNG, JPEG, or WebP image";
  }
  return std::nullopt;
}

std::optional<std::string> DecodeAudioBytes(
    const json::Value* value,
    const std::map<std::string, std::string>& binary_fields,
    std::string_view field, std::vector<std::uint8_t>* out) {
  const auto uploaded = binary_fields.find(std::string(field));
  if (uploaded != binary_fields.end()) {
    if (uploaded->second.empty() ||
        uploaded->second.size() > kMaximumAudioUploadBytes) {
      return "'" + std::string(field) + "' is empty or exceeds 128 MiB";
    }
    out->assign(uploaded->second.begin(), uploaded->second.end());
    return std::nullopt;
  }
  if (value == nullptr) {
    return std::nullopt;
  }
  if (!value->is_string()) {
    return "'" + std::string(field) +
           "' must be a base64 audio data URL or file upload";
  }
  std::string err;
  if (!DecodeBase64DataUrl(value->str(), kMaximumAudioUploadBytes, out, &err)) {
    return "'" + std::string(field) + "': " + err;
  }
  return std::nullopt;
}

std::optional<json::Value> ParseMultipartLongBody(
    const HttpRequest& request,
    std::map<std::string, std::string>* binary_fields, std::string* error,
    bool* form_data) {
  *form_data = true;
  json::Value result = json::Value::object();
  MultipartResult form = ParseMultipart(
      request.header("content-type"), request.body,
      {.max_fields = kMaximumLongMultipartFields, .unique_names = true},
      [&](const MultipartField& field) {
        const std::string name(field.name);
        if (!field.has_filename && (name == "gufo" || name == "segments" ||
                                    name == "ace_music" || name == "loras")) {
          try {
            result[name] = json::parse(std::string(field.content));
          } catch (const std::exception&) {
            *error = "multipart '" + name + "' field must contain valid JSON";
            return false;
          }
        } else if (field.has_filename && binary_fields != nullptr) {
          (*binary_fields)[name] = std::string(field.content);
          result[name] = std::string();
        } else {
          result[name] = std::string(field.content);
        }
        return true;
      });
  switch (form.status) {
    case MultipartStatus::kComplete:
      return result;
    case MultipartStatus::kNotFormData:
      *form_data = false;
      break;
    case MultipartStatus::kStopped:
      break;
    case MultipartStatus::kBadBoundary:
      *error = "multipart long-video request has an invalid boundary";
      break;
    case MultipartStatus::kTooManyFields:
      *error = "multipart long-video request contains too many fields";
      break;
    case MultipartStatus::kDuplicateField:
      *error = "multipart long-video request repeats a field";
      break;
    case MultipartStatus::kMalformed:
      *error = std::move(form.detail);
      break;
  }
  return std::nullopt;
}

std::optional<HttpResponse> ParsePayload(
    const HttpRequest& request, json::Value* body_out,
    std::map<std::string, std::string>* binary_fields) {
  const std::string content_type = request.header("content-type");
  std::string multipart_err;
  bool form_data = false;
  auto parsed = ParseMultipartLongBody(request, binary_fields, &multipart_err,
                                       &form_data);
  if (form_data) {
    if (!parsed.has_value()) {
      return Error(400, "Bad Request", std::move(multipart_err),
                   "invalid_multipart_form");
    }
    *body_out = std::move(*parsed);
  } else {
    if (!content_type.empty() &&
        !EqualCaseInsensitive(
            TrimAscii(content_type.substr(0, content_type.find(';'))),
            "application/json")) {
      return Error(415, "Unsupported Media Type",
                   "long-video requests must use application/json or "
                   "multipart/form-data",
                   "unsupported_media_type");
    }
    try {
      *body_out = json::parse(request.body);
    } catch (const std::exception&) {
      return Error(400, "Bad Request", "request body must be valid JSON",
                   "parse_error");
    }
  }
  if (!body_out->is_object()) {
    return Error(400, "Bad Request", "request body must be a JSON object",
                 "invalid_body");
  }
  return std::nullopt;
}

std::optional<HttpResponse> LoadImageList(
    const json::Value* json_array,
    const std::map<std::string, std::string>& binary_fields,
    const std::string& multipart_prefix, std::size_t max_count,
    std::vector<std::vector<std::uint8_t>>* out) {
  for (std::size_t i = 0; i < max_count; ++i) {
    const std::string field = multipart_prefix + std::to_string(i);
    if (binary_fields.contains(field)) {
      std::vector<std::uint8_t> bytes;
      if (auto err = DecodeImageBytes(nullptr, binary_fields, field, &bytes);
          err.has_value()) {
        return Error(400, "Bad Request", *err, "invalid_reference_image");
      }
      out->push_back(std::move(bytes));
    }
  }
  if (json_array != nullptr) {
    if (!json_array->is_array()) {
      return Error(400, "Bad Request",
                   "'reference_images' must be an array of base64 image data "
                   "URLs",
                   "invalid_reference_image");
    }
    if (!out->empty() && !json_array->items().empty()) {
      return Error(400, "Bad Request",
                   "cannot mix multipart and JSON reference images at the same "
                   "scope",
                   "invalid_reference_image");
    }
    if (json_array->items().size() > max_count) {
      return Error(
          400, "Bad Request",
          "'reference_images' exceeds maximum of " + std::to_string(max_count),
          "invalid_reference_image");
    }
    for (std::size_t i = 0; i < json_array->items().size(); ++i) {
      std::vector<std::uint8_t> bytes;
      if (auto err =
              DecodeImageBytes(&json_array->items()[i], {},
                               multipart_prefix + std::to_string(i), &bytes);
          err.has_value()) {
        return Error(400, "Bad Request", *err, "invalid_reference_image");
      }
      out->push_back(std::move(bytes));
    }
  }
  return std::nullopt;
}

std::optional<HttpResponse> LoadAudioList(
    const json::Value* json_array,
    const std::map<std::string, std::string>& binary_fields,
    const std::string& multipart_prefix, std::size_t max_count,
    std::vector<std::vector<std::uint8_t>>* out) {
  for (std::size_t i = 0; i < max_count; ++i) {
    const std::string field = multipart_prefix + std::to_string(i);
    if (binary_fields.contains(field)) {
      std::vector<std::uint8_t> bytes;
      if (auto err = DecodeAudioBytes(nullptr, binary_fields, field, &bytes);
          err.has_value()) {
        return Error(400, "Bad Request", *err, "invalid_reference_audio");
      }
      out->push_back(std::move(bytes));
    }
  }
  if (json_array != nullptr) {
    if (!json_array->is_array()) {
      return Error(400, "Bad Request",
                   "'reference_audios' must be an array of base64 audio data "
                   "URLs",
                   "invalid_reference_audio");
    }
    if (!out->empty() && !json_array->items().empty()) {
      return Error(400, "Bad Request",
                   "cannot mix multipart and JSON reference audios at the same "
                   "scope",
                   "invalid_reference_audio");
    }
    if (json_array->items().size() > max_count) {
      return Error(
          400, "Bad Request",
          "'reference_audios' exceeds maximum of " + std::to_string(max_count),
          "invalid_reference_audio");
    }
    for (std::size_t i = 0; i < json_array->items().size(); ++i) {
      std::vector<std::uint8_t> bytes;
      if (auto err =
              DecodeAudioBytes(&json_array->items()[i], {},
                               multipart_prefix + std::to_string(i), &bytes);
          err.has_value()) {
        return Error(400, "Bad Request", *err, "invalid_reference_audio");
      }
      out->push_back(std::move(bytes));
    }
  }
  return std::nullopt;
}

HttpResponse CreateLongVideo(const HttpRequest& request,
                             LongVideoJobService& service) {
  json::Value body;
  std::map<std::string, std::string> binary_fields;
  if (auto err = ParsePayload(request, &body, &binary_fields);
      err.has_value()) {
    return std::move(*err);
  }

  const json::Value* model_val = body.find("model");
  const json::Value* segments_val = body.find("segments");
  if (model_val == nullptr || !model_val->is_string() ||
      segments_val == nullptr || !segments_val->is_array() ||
      segments_val->items().empty()) {
    return Error(400, "Bad Request",
                 "'model' (string) and non-empty 'segments' array are required",
                 "missing_required_parameter");
  }
  if (segments_val->items().size() > kMaxSegments) {
    return Error(400, "Bad Request",
                 "'segments' accepts at most " + std::to_string(kMaxSegments) +
                     " entries",
                 "too_many_segments");
  }

  const std::string model = service.normalize_model(model_val->str());
  const std::string size = body.member_str("size", "512x512");
  std::string negative_prompt;
  if (const json::Value* neg_val = body.find("negative_prompt")) {
    if (!neg_val->is_string()) {
      return Error(400, "Bad Request", "'negative_prompt' must be a string",
                   "invalid_parameter_type");
    }
    negative_prompt = neg_val->str();
  }

  // audio_continuation: optional, ON by default.
  bool audio_continuation = true;
  if (const json::Value* ac_val = body.find("audio_continuation")) {
    if (ac_val->is_bool()) {
      audio_continuation = ac_val->as_bool();
    } else if (ac_val->is_string()) {
      if (ac_val->str() == "true") {
        audio_continuation = true;
      } else if (ac_val->str() == "false") {
        audio_continuation = false;
      } else {
        return Error(400, "Bad Request",
                     "'audio_continuation' must be a boolean",
                     "invalid_audio_continuation");
      }
    } else {
      return Error(400, "Bad Request", "'audio_continuation' must be a boolean",
                   "invalid_audio_continuation");
    }
  }

  int overlap_frames = 17;
  if (const json::Value* ov_val = body.find("overlap_frames")) {
    std::optional<int> parsed = JsonInt(ov_val);
    if (!parsed.has_value() && ov_val->is_string()) {
      const std::string& ov_str = ov_val->str();
      if (ov_str == "0") {
        parsed = 0;
      } else if (ov_str == "17") {
        parsed = 17;
      } else if (ov_str == "34") {
        parsed = 34;
      }
    }
    if (!parsed.has_value() ||
        (*parsed != 0 && *parsed != 17 && *parsed != 34)) {
      return Error(400, "Bad Request", "'overlap_frames' must be 0, 17, or 34",
                   "invalid_overlap_frames");
    }
    overlap_frames = *parsed;
  }

  // Preset & model resolution.
  std::string preset = size == "1344x768" ? "exact-1344x768" : "exact";
  std::string model_preset;
  if (model == "minimax-h3-exact") {
    model_preset = "exact";
  } else if (model == "minimax-h3-fast") {
    model_preset = "fast";
  } else if (model == "minimax-h3-aggressive") {
    model_preset = "aggressive";
  } else if (model == "minimax-h3-dev") {
    model_preset = "dev";
  } else if (model == "minimax-h3-fullres") {
    model_preset = "exact-1344x768";
  } else if (model != "minimax-h3") {
    return Error(400, "Bad Request",
                 "unsupported long-video model (expected minimax-h3)",
                 "invalid_model");
  }
  if (!model_preset.empty()) {
    preset = model_preset;
  }

  std::uint64_t seed = 42;
  std::optional<int> steps_evaluations;
  std::optional<int> active_blocks;
  std::optional<int> reuse_interval;
  bool lock_resolution = false;
  bool step_reuse = false;
  std::optional<float> cfg_scale;
  bool vae_fp32 = false;
  bool ref_token_upscale = true;
  std::optional<int> ref_min_long_edge;
  std::optional<int> ref_max_vision_tokens;
  bool disable_teacache = false;
  bool dense_attention = false;
  float hf_detail_boost = 0.18F;
  float hf_detail_start_ratio = 0.70F;
  bool pin_driven_audio_clean = false;
  bool preset_explicit = false;

  if (const json::Value* ext = body.find("gufo")) {
    if (!ext->is_object() ||
        !HasOnlyMembers(
            *ext,
            {"preset", "seed", "steps", "lock_resolution", "step_reuse",
             "cfg_scale", "active_blocks", "reuse_interval", "vae_fp32",
             "ref_token_upscale", "ref_min_long_edge", "ref_max_vision_tokens",
             "disable_teacache", "dense_attention", "hf_detail_boost",
             "hf_detail_start_ratio", "pin_driven_audio_clean"})) {
      return Error(400, "Bad Request",
                   "'gufo' contains unsupported long-video options",
                   "invalid_gufo_options");
    }
    if (ext->contains("preset")) {
      if (!ext->find("preset")->is_string()) {
        return Error(400, "Bad Request", "'gufo.preset' must be a string",
                     "invalid_preset");
      }
      preset = ext->member_str("preset");
      preset_explicit = true;
    }
    if (ext->contains("seed")) {
      const auto parsed = JsonUnsigned(ext->find("seed"));
      if (!parsed.has_value()) {
        return Error(400, "Bad Request",
                     "'gufo.seed' must be a non-negative exact integer",
                     "invalid_seed");
      }
      seed = *parsed;
    }
    if (ext->contains("steps")) {
      const auto parsed = JsonInt(ext->find("steps"));
      if (!parsed.has_value() || *parsed < 3 || *parsed > 1001) {
        return Error(400, "Bad Request",
                     "'gufo.steps' must be an integer between 3 and 1001",
                     "invalid_steps");
      }
      steps_evaluations = *parsed - 1;
    }
    auto parse_bool = [&](const std::string& key,
                          bool* out) -> std::optional<HttpResponse> {
      if (!ext->contains(key))
        return std::nullopt;
      if (!ext->find(key)->is_bool()) {
        return Error(400, "Bad Request", "'gufo." + key + "' must be a boolean",
                     "invalid_" + key);
      }
      *out = ext->find(key)->as_bool();
      return std::nullopt;
    };
    if (auto err = parse_bool("lock_resolution", &lock_resolution))
      return *err;
    if (auto err = parse_bool("step_reuse", &step_reuse))
      return *err;
    if (auto err = parse_bool("vae_fp32", &vae_fp32))
      return *err;
    if (auto err = parse_bool("ref_token_upscale", &ref_token_upscale))
      return *err;
    if (auto err = parse_bool("disable_teacache", &disable_teacache))
      return *err;
    if (auto err = parse_bool("dense_attention", &dense_attention))
      return *err;
    if (auto err =
            parse_bool("pin_driven_audio_clean", &pin_driven_audio_clean))
      return *err;
    if (ext->contains("cfg_scale")) {
      const json::Value* v = ext->find("cfg_scale");
      if (!v->is_number() || !std::isfinite(v->as_double()) ||
          v->as_double() < 1.0 || v->as_double() > 20.0) {
        return Error(400, "Bad Request",
                     "'gufo.cfg_scale' must be between 1.0 and 20.0",
                     "invalid_cfg_scale");
      }
      cfg_scale = static_cast<float>(v->as_double());
    }
    if (ext->contains("active_blocks")) {
      const auto v = JsonInt(ext->find("active_blocks"));
      if (!v.has_value() || *v < 3 || *v > 50) {
        return Error(400, "Bad Request",
                     "'gufo.active_blocks' must be between 3 and 50",
                     "invalid_active_blocks");
      }
      active_blocks = *v;
    }
    if (ext->contains("reuse_interval")) {
      const auto v = JsonInt(ext->find("reuse_interval"));
      if (!v.has_value() || *v < 1 || *v > 32) {
        return Error(400, "Bad Request",
                     "'gufo.reuse_interval' must be between 1 and 32",
                     "invalid_reuse_interval");
      }
      reuse_interval = *v;
    }
    if (ext->contains("ref_min_long_edge")) {
      const auto v = JsonInt(ext->find("ref_min_long_edge"));
      if (!v.has_value() || *v < 256 || *v > 2048) {
        return Error(400, "Bad Request",
                     "'gufo.ref_min_long_edge' must be between 256 and 2048",
                     "invalid_ref_min_long_edge");
      }
      ref_min_long_edge = *v;
    }
    if (ext->contains("ref_max_vision_tokens")) {
      const auto v = JsonInt(ext->find("ref_max_vision_tokens"));
      if (!v.has_value() || *v < 256 || *v > 16384) {
        return Error(400, "Bad Request",
                     "'gufo.ref_max_vision_tokens' must be between 256 and "
                     "16384",
                     "invalid_ref_max_vision_tokens");
      }
      ref_max_vision_tokens = *v;
    }
    if (ext->contains("hf_detail_boost")) {
      const json::Value* v = ext->find("hf_detail_boost");
      if (!v->is_number() || !std::isfinite(v->as_double()) ||
          v->as_double() < 0.0 || v->as_double() > 2.0) {
        return Error(400, "Bad Request",
                     "'gufo.hf_detail_boost' must be between 0.0 and 2.0",
                     "invalid_hf_detail_boost");
      }
      hf_detail_boost = static_cast<float>(v->as_double());
    }
    if (ext->contains("hf_detail_start_ratio")) {
      const json::Value* v = ext->find("hf_detail_start_ratio");
      if (!v->is_number() || !std::isfinite(v->as_double()) ||
          v->as_double() < 0.0 || v->as_double() > 1.0) {
        return Error(400, "Bad Request",
                     "'gufo.hf_detail_start_ratio' must be between 0.0 and 1.0",
                     "invalid_hf_detail_start_ratio");
      }
      hf_detail_start_ratio = static_cast<float>(v->as_double());
    }
  }
  if (preset_explicit && !model_preset.empty() && preset != model_preset) {
    return Error(400, "Bad Request",
                 "model alias and 'gufo.preset' must select the same preset",
                 "preset_model_mismatch");
  }

  std::string preset_err;
  auto parameters =
      ResolveGenerationPreset(service.provider_id(), preset, &preset_err);
  if (!parameters.has_value()) {
    return Error(400, "Bad Request", preset_err, "invalid_preset");
  }
  if (steps_evaluations.has_value()) {
    parameters->evaluations = *steps_evaluations;
  }
  if (step_reuse) {
    parameters->reuse_interval = 2;
    parameters->active_blocks = 45;
  }
  if (active_blocks.has_value()) {
    parameters->active_blocks = *active_blocks;
  }
  if (reuse_interval.has_value()) {
    parameters->reuse_interval = *reuse_interval;
  }
  if (cfg_scale.has_value()) {
    parameters->cfg_scale = *cfg_scale;
  }
  parameters->vae_fp32 = vae_fp32;
  parameters->ref_token_upscale = ref_token_upscale;
  if (ref_min_long_edge.has_value()) {
    parameters->ref_min_long_edge = *ref_min_long_edge;
  }
  if (ref_max_vision_tokens.has_value()) {
    parameters->ref_max_vision_tokens = *ref_max_vision_tokens;
  }
  parameters->disable_teacache = disable_teacache;
  parameters->dense_attention = dense_attention;
  parameters->hf_detail_boost = hf_detail_boost;
  parameters->hf_detail_start_ratio = hf_detail_start_ratio;
  parameters->decode_audio = true;
  parameters->mux = true;
  parameters->selected_frames.clear();
  parameters->s3_corrector = false;  // Explicitly omitted for long video.

  if (body.find("size") != nullptr &&
      (parameters->preset == "exact-512" ||
       parameters->preset == "exact-1344x768")) {
    int custom_w = 0;
    int custom_h = 0;
    if (!ParseSizeString(size, &custom_w, &custom_h) || custom_w < 32 ||
        custom_h < 32 || custom_w > 4096 || custom_h > 4096 ||
        (custom_w % 32) != 0 || (custom_h % 32) != 0) {
      return Error(400, "Bad Request",
                   "'size' must be WIDTHxHEIGHT multiples of 32 in 32..4096",
                   "invalid_size");
    }
    parameters->output_width = custom_w;
    parameters->output_height = custom_h;
    constexpr std::int64_t kMaxInternalPixels = 1856LL * 576LL;
    constexpr std::int64_t kTargetInternalPixels = 1344LL * 768LL;
    if (static_cast<std::int64_t>(custom_w) * custom_h <= kMaxInternalPixels) {
      parameters->internal_width = custom_w;
      parameters->internal_height = custom_h;
    } else {
      const double scale = std::sqrt(
          static_cast<double>(kTargetInternalPixels) /
          (static_cast<double>(custom_w) * static_cast<double>(custom_h)));
      int int_w = std::max(
          32, static_cast<int>(std::llround((custom_w * scale) / 32.0)) * 32);
      int int_h = std::max(
          32, static_cast<int>(std::llround((custom_h * scale) / 32.0)) * 32);
      while (static_cast<std::int64_t>(int_w) * int_h > kMaxInternalPixels &&
             (int_w > 32 || int_h > 32)) {
        if (int_w >= int_h && int_w > 32) {
          int_w -= 32;
        } else if (int_h > 32) {
          int_h -= 32;
        }
      }
      parameters->internal_width = int_w;
      parameters->internal_height = int_h;
    }
  }

  // Optional ACE-Music V1 Flash audio config (OFF by default).
  LongVideoAceMusicInput ace_music;
  ace_music.enabled = false;
  ace_music.seed = static_cast<std::uint32_t>(seed);
  if (const json::Value* am_val = body.find("ace_music")) {
    if (am_val->is_bool()) {
      ace_music.enabled = am_val->as_bool();
    } else if (am_val->is_object()) {
      if (!HasOnlyMembers(
              *am_val, {"enabled", "lyrics", "caption", "language", "seed"})) {
        return Error(400, "Bad Request",
                     "'ace_music' contains unsupported fields",
                     "invalid_ace_music");
      }
      if (const json::Value* en = am_val->find("enabled")) {
        if (!en->is_bool()) {
          return Error(400, "Bad Request",
                       "'ace_music.enabled' must be a boolean",
                       "invalid_ace_music");
        }
        ace_music.enabled = en->as_bool();
      }
      if (const json::Value* lyr = am_val->find("lyrics")) {
        if (!lyr->is_string()) {
          return Error(400, "Bad Request",
                       "'ace_music.lyrics' must be a string",
                       "invalid_ace_music");
        }
        ace_music.lyrics = lyr->str();
      }
      if (const json::Value* cap = am_val->find("caption")) {
        if (!cap->is_string()) {
          return Error(400, "Bad Request",
                       "'ace_music.caption' must be a string",
                       "invalid_ace_music");
        }
        ace_music.caption = cap->str();
      }
      if (const json::Value* lang = am_val->find("language")) {
        if (!lang->is_string()) {
          return Error(400, "Bad Request",
                       "'ace_music.language' must be a string",
                       "invalid_ace_music");
        }
        ace_music.language = lang->str();
      }
      if (const json::Value* am_seed = am_val->find("seed")) {
        const auto parsed = JsonUnsigned(am_seed);
        if (!parsed.has_value() ||
            *parsed > std::numeric_limits<std::uint32_t>::max()) {
          return Error(400, "Bad Request",
                       "'ace_music.seed' must be a 32-bit unsigned integer",
                       "invalid_ace_music");
        }
        ace_music.seed = static_cast<std::uint32_t>(*parsed);
      }
    } else {
      return Error(400, "Bad Request",
                   "'ace_music' must be a boolean or object",
                   "invalid_ace_music");
    }
  }

  // Optional external driving audio for lip-sync.
  std::vector<std::uint8_t> driving_audio_bytes;
  if (auto err = DecodeAudioBytes(body.find("driving_audio"), binary_fields,
                                  "driving_audio", &driving_audio_bytes);
      err.has_value()) {
    return Error(400, "Bad Request", *err, "invalid_driving_audio");
  }
  if (ace_music.enabled && !driving_audio_bytes.empty()) {
    return Error(400, "Bad Request",
                 "cannot combine 'ace_music.enabled: true' with "
                 "'driving_audio'",
                 "conflicting_audio_source");
  }

  // Shared keyframes.
  std::vector<std::uint8_t> shared_first;
  std::vector<std::uint8_t> shared_last;
  if (auto err = DecodeImageBytes(body.find("first_frame"), binary_fields,
                                  "first_frame", &shared_first);
      err.has_value()) {
    return Error(400, "Bad Request", *err, "invalid_frame_image");
  }
  if (auto err = DecodeImageBytes(body.find("last_frame"), binary_fields,
                                  "last_frame", &shared_last);
      err.has_value()) {
    return Error(400, "Bad Request", *err, "invalid_frame_image");
  }

  // Shared image & audio references kept explicitly separate.
  std::vector<std::vector<std::uint8_t>> shared_ref_images;
  if (auto err = LoadImageList(body.find("reference_images"), binary_fields,
                               "reference_image_", 9U, &shared_ref_images);
      err.has_value()) {
    return std::move(*err);
  }
  std::vector<std::vector<std::uint8_t>> shared_ref_audios;
  if (auto err = LoadAudioList(body.find("reference_audios"), binary_fields,
                               "reference_audio_", 3U, &shared_ref_audios);
      err.has_value()) {
    return std::move(*err);
  }

  // Parse per-segment specs (each with its own prompt, negative_prompt,
  // seconds, optional keyframes, and additional image & audio references!).
  std::vector<LongVideoSegmentInput> segments;
  segments.reserve(segments_val->items().size());
  int total_frames = 0;

  for (std::size_t k = 0; k < segments_val->items().size(); ++k) {
    const json::Value& item = segments_val->items()[k];
    if (!item.is_object()) {
      return Error(400, "Bad Request",
                   "segment " + std::to_string(k) + " must be a JSON object",
                   "invalid_segment");
    }
    const json::Value* p_val = item.find("prompt");
    if (p_val == nullptr || !p_val->is_string() || p_val->str().empty()) {
      return Error(400, "Bad Request",
                   "segment " + std::to_string(k) +
                       " requires a non-empty 'prompt' string",
                   "invalid_segment_prompt");
    }
    const json::Value* sec_val = item.find("seconds");
    std::string sec_str;
    if (sec_val != nullptr && sec_val->is_string()) {
      sec_str = sec_val->str();
    } else if (sec_val != nullptr && sec_val->is_number()) {
      sec_str = sec_val->dump();
    } else {
      return Error(400, "Bad Request",
                   "segment " + std::to_string(k) +
                       " requires 'seconds' (5..14.375, or 1 for dev)",
                   "invalid_segment_seconds");
    }
    std::string dur_err;
    const auto seg_frames =
        ResolveDurationFrames(service.provider_id(), sec_str, &dur_err);
    if (!seg_frames.has_value()) {
      return Error(400, "Bad Request",
                   "segment " + std::to_string(k) + ": " + dur_err,
                   "invalid_segment_seconds");
    }

    LongVideoSegmentInput seg;
    seg.prompt = p_val->str();
    seg.seconds = sec_str;
    seg.frames = *seg_frames;

    if (const json::Value* neg = item.find("negative_prompt")) {
      if (!neg->is_string()) {
        return Error(400, "Bad Request",
                     "segment " + std::to_string(k) +
                         " 'negative_prompt' must be a string",
                     "invalid_segment_negative_prompt");
      }
      seg.negative_prompt = neg->str();
    }
    if (const json::Value* s_val = item.find("seed")) {
      const auto parsed = JsonUnsigned(s_val);
      if (!parsed.has_value()) {
        return Error(400, "Bad Request",
                     "segment " + std::to_string(k) +
                         " 'seed' must be a non-negative exact integer",
                     "invalid_segment_seed");
      }
      seg.seed = *parsed;
    }
    if (const json::Value* cut_val = item.find("cut_transition")) {
      if (!cut_val->is_bool()) {
        return Error(400, "Bad Request",
                     "segment " + std::to_string(k) +
                         " 'cut_transition' must be a boolean",
                     "invalid_segment_cut_transition");
      }
      seg.cut_transition = cut_val->as_bool();
    }

    const std::string seg_pfx = "seg_" + std::to_string(k) + "_";
    if (auto err =
            DecodeImageBytes(item.find("first_frame"), binary_fields,
                             seg_pfx + "first_frame", &seg.first_frame_bytes);
        err.has_value()) {
      return Error(400, "Bad Request", *err, "invalid_frame_image");
    }
    if (auto err =
            DecodeImageBytes(item.find("last_frame"), binary_fields,
                             seg_pfx + "last_frame", &seg.last_frame_bytes);
        err.has_value()) {
      return Error(400, "Bad Request", *err, "invalid_frame_image");
    }
    if (auto err = LoadImageList(item.find("reference_images"), binary_fields,
                                 seg_pfx + "reference_image_", 9U,
                                 &seg.reference_image_bytes);
        err.has_value()) {
      return std::move(*err);
    }
    if (auto err = LoadAudioList(item.find("reference_audios"), binary_fields,
                                 seg_pfx + "reference_audio_", 3U,
                                 &seg.reference_audio_bytes);
        err.has_value()) {
      return std::move(*err);
    }

    const std::size_t combined_imgs =
        shared_ref_images.size() + seg.reference_image_bytes.size();
    const std::size_t combined_auds =
        shared_ref_audios.size() + seg.reference_audio_bytes.size();
    if (combined_imgs > 9U) {
      return Error(400, "Bad Request",
                   "segment " + std::to_string(k) +
                       " exceeds 9 combined reference images",
                   "too_many_reference_images");
    }
    if (combined_auds > 3U) {
      return Error(400, "Bad Request",
                   "segment " + std::to_string(k) +
                       " exceeds 3 combined reference audios",
                   "too_many_reference_audios");
    }
    if (combined_imgs + combined_auds > 12U) {
      return Error(400, "Bad Request",
                   "segment " + std::to_string(k) +
                       " exceeds 12 total combined references",
                   "too_many_references");
    }
    total_frames += seg.frames;
    segments.push_back(std::move(seg));
  }
  if (total_frames > kMaxTotalFrames) {
    return Error(400, "Bad Request",
                 "total long-video duration exceeds the 10-minute (600 s / "
                 "14400 frames) limit",
                 "duration_exceeds_limit");
  }

  parameters->frames = segments.front().frames;
  std::string param_err;
  if (!ValidateGenerationParameters(service.provider_id(), *parameters,
                                    &param_err)) {
    return Error(400, "Bad Request", param_err, "invalid_parameters");
  }

  std::vector<ext::VideoLora> loras = service.default_loras();
  if (const json::Value* loras_val = body.find("loras")) {
    if (!loras_val->is_array()) {
      return Error(400, "Bad Request", "'loras' must be an array",
                   "invalid_loras");
    }
    loras.clear();
    for (const json::Value& entry : loras_val->items()) {
      if (!entry.is_object()) {
        return Error(400, "Bad Request", "each 'loras' entry must be an object",
                     "invalid_loras");
      }
      const json::Value* name = entry.find("name");
      if (name == nullptr || !name->is_string()) {
        return Error(400, "Bad Request", "LoRA 'name' must be a string",
                     "invalid_loras");
      }
      const auto path = service.FindLora(name->str());
      if (!path.has_value()) {
        return Error(400, "Bad Request",
                     "unknown video LoRA adapter: " + name->str(),
                     "unknown_lora");
      }
      float scale = 1.0F;
      if (const json::Value* s = entry.find("scale")) {
        if (!s->is_number() || !std::isfinite(s->as_double()) ||
            std::abs(s->as_double()) > 10.0) {
          return Error(400, "Bad Request",
                       "LoRA 'scale' must be within [-10, 10]",
                       "invalid_loras");
        }
        scale = static_cast<float>(s->as_double());
      }
      loras.push_back({.name = name->str(), .path = *path, .scale = scale});
    }
  }

  const LongVideoJobCreateResult created = service.Create({
      .model = model,
      .negative_prompt = std::move(negative_prompt),
      .size = size,
      .parameters = std::move(*parameters),
      .seed = seed,
      .lock_canvas_to_preset = lock_resolution,
      .loras = std::move(loras),
      .first_frame_bytes = std::move(shared_first),
      .last_frame_bytes = std::move(shared_last),
      .reference_image_bytes = std::move(shared_ref_images),
      .reference_audio_bytes = std::move(shared_ref_audios),
      .segments = std::move(segments),
      .audio_continuation = audio_continuation,
      .overlap_frames = overlap_frames,
      .ace_music = std::move(ace_music),
      .driving_audio_bytes = std::move(driving_audio_bytes),
      .pin_driven_audio_clean = pin_driven_audio_clean,
  });

  if (created.result == LongVideoJobResult::kQueueFull) {
    HttpResponse resp =
        Error(429, "Too Many Requests", created.error, "long_video_queue_full");
    resp.headers.emplace_back("Retry-After", "1");
    return resp;
  }
  if (created.result != LongVideoJobResult::kOk || !created.job.has_value()) {
    const int status =
        created.result == LongVideoJobResult::kIoError ? 503 : 400;
    return Error(status, status == 503 ? "Service Unavailable" : "Bad Request",
                 created.error,
                 status == 503 ? "long_video_service_unavailable"
                               : "invalid_long_video_request");
  }
  HttpResponse resp = SnapshotResponse(202, "Accepted", *created.job);
  resp.headers.emplace_back("Location", "/v1/long-videos/" + created.job->id);
  return resp;
}

struct ByteRange {
  std::uint64_t first{0};
  std::uint64_t last{0};
};

bool ParseUnsigned(std::string_view text, std::uint64_t* result) {
  if (text.empty() || result == nullptr) {
    return false;
  }
  const auto parsed =
      std::from_chars(text.data(), text.data() + text.size(), *result);
  return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
}

std::optional<ByteRange> ParseRange(std::string_view header,
                                    std::uint64_t bytes) {
  if (!header.starts_with("bytes=") || bytes == 0) {
    return std::nullopt;
  }
  const std::string_view val = header.substr(6);
  if (val.find(',') != std::string_view::npos) {
    return std::nullopt;
  }
  const std::size_t dash = val.find('-');
  if (dash == std::string_view::npos) {
    return std::nullopt;
  }
  const std::string_view first_s = val.substr(0, dash);
  const std::string_view last_s = val.substr(dash + 1);
  if (first_s.empty()) {
    std::uint64_t suffix = 0;
    if (!ParseUnsigned(last_s, &suffix) || suffix == 0) {
      return std::nullopt;
    }
    suffix = std::min(suffix, bytes);
    return ByteRange{.first = bytes - suffix, .last = bytes - 1};
  }
  std::uint64_t first = 0;
  if (!ParseUnsigned(first_s, &first) || first >= bytes) {
    return std::nullopt;
  }
  std::uint64_t last = bytes - 1;
  if (!last_s.empty() && (!ParseUnsigned(last_s, &last) || last < first)) {
    return std::nullopt;
  }
  return ByteRange{.first = first, .last = std::min(last, bytes - 1)};
}

HttpResponse LongVideoContent(std::string_view id, const HttpRequest& request,
                              LongVideoJobService& service) {
  const LongVideoJobContentResult res = service.Content(id);
  if (res.result == LongVideoJobResult::kNotFound) {
    return Error(404, "Not Found", "long-video job not found",
                 "long_video_not_found");
  }
  if (res.result == LongVideoJobResult::kNotReady) {
    return Error(409, "Conflict", "long-video content is not ready",
                 "long_video_not_ready");
  }
  if (res.result != LongVideoJobResult::kOk || !res.content.has_value()) {
    return Error(503, "Service Unavailable",
                 "long-video content is unavailable",
                 "long_video_content_unavailable");
  }
  const LongVideoJobContent& content = *res.content;
  ByteRange range{.first = 0,
                  .last = content.bytes == 0 ? 0 : content.bytes - 1};
  bool partial = false;
  const std::string range_hdr = request.header("range");
  if (!range_hdr.empty()) {
    const auto parsed = ParseRange(range_hdr, content.bytes);
    if (!parsed.has_value()) {
      HttpResponse r = Error(416, "Range Not Satisfiable", "invalid byte range",
                             "invalid_range");
      r.headers.emplace_back("Content-Range",
                             "bytes */" + std::to_string(content.bytes));
      r.headers.emplace_back("Accept-Ranges", "bytes");
      return r;
    }
    range = *parsed;
    partial = true;
  }
  const std::uint64_t count =
      content.bytes == 0 ? 0 : range.last - range.first + 1;
  std::ifstream in(content.path, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(range.first));
  std::string body(static_cast<std::size_t>(count), '\0');
  in.read(body.data(), static_cast<std::streamsize>(count));
  if (!in && in.gcount() != static_cast<std::streamsize>(count)) {
    return Error(503, "Service Unavailable",
                 "long-video content is unavailable",
                 "long_video_content_unavailable");
  }
  HttpResponse resp{
      .status = partial ? 206 : 200,
      .reason = partial ? "Partial Content" : "OK",
      .body = std::move(body),
      .headers =
          {
              {"Content-Type", content.media_type},
              {"Accept-Ranges", "bytes"},
              {"Content-Disposition",
               "attachment; filename=\"" + std::string(id) + ".mp4\""},
          },
      .streaming_body = {},
      .log_details = {},
  };
  if (partial) {
    resp.headers.emplace_back("Content-Range",
                              "bytes " + std::to_string(range.first) + "-" +
                                  std::to_string(range.last) + "/" +
                                  std::to_string(content.bytes));
  }
  return resp;
}

enum class LongVideoSubresource : std::uint8_t {
  kNone,
  kContent,
  kPause,
  kResume,
};

struct ParsedLongVideoPath {
  std::string_view id;
  LongVideoSubresource sub{LongVideoSubresource::kNone};
};

std::optional<ParsedLongVideoPath> ParseLongVideoPath(std::string_view path) {
  constexpr std::string_view prefix = "/v1/long-videos/";
  if (!path.starts_with(prefix)) {
    return std::nullopt;
  }
  std::string_view rem = path.substr(prefix.size());
  LongVideoSubresource sub = LongVideoSubresource::kNone;
  constexpr std::string_view kContent = "/content";
  constexpr std::string_view kPause = "/pause";
  constexpr std::string_view kResume = "/resume";
  if (rem.ends_with(kContent)) {
    rem.remove_suffix(kContent.size());
    sub = LongVideoSubresource::kContent;
  } else if (rem.ends_with(kPause)) {
    rem.remove_suffix(kPause.size());
    sub = LongVideoSubresource::kPause;
  } else if (rem.ends_with(kResume)) {
    rem.remove_suffix(kResume.size());
    sub = LongVideoSubresource::kResume;
  }
  if (rem.empty() || rem.find('/') != std::string_view::npos) {
    return std::nullopt;
  }
  return ParsedLongVideoPath{rem, sub};
}

}  // namespace

bool IsLongVideoApiPath(std::string_view path) noexcept {
  return path == kLongVideosPath || path.starts_with("/v1/long-videos/");
}

HttpResponse HandleLongVideoApiRequest(const HttpRequest& request,
                                       LongVideoJobService& service) {
  if (request.path == kLongVideosPath) {
    if (request.method == "POST") {
      return CreateLongVideo(request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  const auto parsed = ParseLongVideoPath(request.path);
  if (!parsed.has_value()) {
    return Error(404, "Not Found", "long-video job not found",
                 "long_video_not_found");
  }
  const auto [id, sub] = *parsed;
  if (sub == LongVideoSubresource::kContent) {
    if (request.method == "GET") {
      return LongVideoContent(id, request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (sub == LongVideoSubresource::kPause) {
    if (request.method == "POST") {
      const auto paused = service.Pause(id);
      if (paused.result == LongVideoJobResult::kNotFound) {
        return Error(404, "Not Found", "long-video job not found",
                     "long_video_not_found");
      }
      if (paused.result != LongVideoJobResult::kOk || !paused.job.has_value()) {
        return Error(409, "Conflict", paused.error, "long_video_cannot_pause");
      }
      return SnapshotResponse(200, "OK", *paused.job);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (sub == LongVideoSubresource::kResume) {
    if (request.method == "POST") {
      const auto resumed = service.Resume(id);
      if (resumed.result == LongVideoJobResult::kNotFound) {
        return Error(404, "Not Found", "long-video job not found",
                     "long_video_not_found");
      }
      if (resumed.result == LongVideoJobResult::kQueueFull) {
        HttpResponse resp = Error(429, "Too Many Requests", resumed.error,
                                  "long_video_queue_full");
        resp.headers.emplace_back("Retry-After", "1");
        return resp;
      }
      if (resumed.result != LongVideoJobResult::kOk ||
          !resumed.job.has_value()) {
        return Error(409, "Conflict", resumed.error,
                     "long_video_cannot_resume");
      }
      return SnapshotResponse(200, "OK", *resumed.job);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (request.method == "GET") {
    const auto lookup = service.Get(id);
    if (lookup.result != LongVideoJobResult::kOk || !lookup.job.has_value()) {
      return Error(404, "Not Found", "long-video job not found",
                   "long_video_not_found");
    }
    return SnapshotResponse(200, "OK", *lookup.job);
  }
  if (request.method == "DELETE") {
    const auto deleted = service.Delete(id);
    if (deleted.result != LongVideoJobResult::kOk || !deleted.job.has_value()) {
      return Error(404, "Not Found", "long-video job not found",
                   "long_video_not_found");
    }
    json::Value root = json::Value::object();
    root["id"] = deleted.job->id;
    root["object"] = "long_video.deleted";
    root["deleted"] = true;
    return {
        .status = 200,
        .reason = "OK",
        .body = root.dump(),
        .headers = {},
        .streaming_body = {},
        .log_details = {},
    };
  }
  return Error(405, "Method Not Allowed", "method is not allowed",
               "method_not_allowed");
}

}  // namespace gufo::server
