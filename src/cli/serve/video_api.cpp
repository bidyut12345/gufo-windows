#include "src/cli/serve/video_api.hpp"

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
#include <system_error>
#include <utility>
#include <vector>

#include "src/cli/serve/multipart.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/ext/video.hpp"

namespace gufo::server {
namespace {

std::optional<int> ResolveDurationFrames(std::string_view provider_id,
                                         std::string_view seconds,
                                         std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider && provider->resolve_duration_frames) {
    return provider->resolve_duration_frames(seconds, error);
  }
  if (error)
    *error = "video provider '" + std::string(provider_id) + "' not available";
  return std::nullopt;
}

std::optional<ext::VideoParameters> ResolveGenerationPreset(
    std::string_view provider_id, std::string_view preset,
    std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider && provider->resolve_preset) {
    return provider->resolve_preset(preset, error);
  }
  if (error)
    *error = "video provider '" + std::string(provider_id) + "' not available";
  return std::nullopt;
}

bool ValidateGenerationParameters(std::string_view provider_id,
                                  const ext::VideoParameters& parameters,
                                  std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider(provider_id);
  if (provider && provider->validate_parameters) {
    return provider->validate_parameters(parameters, error);
  }
  if (error)
    *error = "video provider '" + std::string(provider_id) + "' not available";
  return false;
}

constexpr std::string_view kVideosPath = "/v1/videos";
constexpr double kMaximumExactJsonInteger = 9007199254740991.0;
constexpr std::size_t kMaximumMultipartFields = 32;

bool IsReferenceMultipartField(std::string_view name) {
  return name.size() == 11 && name.starts_with("reference_") &&
         name[10] >= '0' && name[10] <= '8';
}

bool IsReferenceVideoMultipartField(std::string_view name) {
  return name.size() == 17 && name.starts_with("reference_video_") &&
         name[16] >= '0' && name[16] <= '2';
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

json::Value SnapshotValue(const VideoJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["id"] = snapshot.id;
  root["object"] = "video";
  root["schema"] = std::string(kVideoApiSchema);
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["model"] = snapshot.model;
  root["size"] = snapshot.size;
  if (!snapshot.checkpoint_stage.empty()) {
    root["checkpoint_stage"] = snapshot.checkpoint_stage;
    root["checkpoint_step"] = snapshot.checkpoint_step;
    root["checkpoint_total"] = snapshot.checkpoint_total;
  }
  root["seconds"] = snapshot.seconds;
  root["output_format"] = snapshot.output_format;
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
    json::Value error = json::Value::object();
    error["code"] = snapshot.error_code;
    error["message"] = snapshot.error_message;
    root["error"] = std::move(error);
  }
  return root;
}

HttpResponse SnapshotResponse(int status, std::string reason,
                              const VideoJobSnapshot& snapshot) {
  return {
      .status = status,
      .reason = std::move(reason),
      .body = SnapshotValue(snapshot).dump(),
      .headers = {},
      .streaming_body = {},
      .log_details = "job=" + snapshot.id +
                     " state=" + std::string(ToString(snapshot.status)) +
                     " model=" + snapshot.model + " size=" + snapshot.size,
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
  for (std::size_t index = 0; index < left.size(); ++index) {
    if (std::tolower(static_cast<unsigned char>(left[index])) !=
        std::tolower(static_cast<unsigned char>(right[index]))) {
      return false;
    }
  }
  return true;
}

// The form's fields as a JSON object; nullopt with *error when it is
// malformed, or with *form_data false when the body is not a form.
std::optional<json::Value> ParseMultipartBody(
    const HttpRequest& request,
    std::map<std::string, std::string>* binary_fields, std::string* error,
    bool* form_data) {
  *form_data = true;
  json::Value result = json::Value::object();
  MultipartResult form = ParseMultipart(
      request.header("content-type"), request.body,
      {.max_fields = kMaximumMultipartFields, .unique_names = true},
      [&](const MultipartField& field) {
        const std::string field_name(field.name);
        const std::string_view content = field.content;
        if (field_name == "gufo" && !field.has_filename) {
          try {
            json::Value extension = json::parse(std::string(content));
            if (!extension.is_object()) {
              *error = "multipart 'gufo' field must contain a JSON object";
              return false;
            }
            result[field_name] = std::move(extension);
          } catch (const std::exception&) {
            *error = "multipart 'gufo' field must contain valid JSON";
            return false;
          }
        } else if (field.has_filename && binary_fields != nullptr &&
                   (field_name == "first_frame" || field_name == "last_frame" ||
                    IsReferenceMultipartField(field_name) ||
                    IsReferenceVideoMultipartField(field_name))) {
          // Keyframe/reference images keep their raw bytes out of the JSON
          // value; the empty sentinel only marks presence for CreateVideo.
          (*binary_fields)[field_name] = std::string(content);
          result[field_name] = std::string();
        } else {
          result[field_name] =
              field.has_filename ? std::string() : std::string(content);
        }
        return true;
      });
  switch (form.status) {
    case MultipartStatus::kComplete:
      return result;
    case MultipartStatus::kStopped:
      break;
    case MultipartStatus::kNotFormData:
      *form_data = false;
      break;
    case MultipartStatus::kBadBoundary:
      *error = "multipart video request has an invalid boundary";
      break;
    case MultipartStatus::kTooManyFields:
      *error = "multipart video request contains too many fields";
      break;
    case MultipartStatus::kDuplicateField:
      *error = "multipart video request repeats a field";
      break;
    case MultipartStatus::kMalformed:
      *error = std::move(form.detail);
      break;
  }
  return std::nullopt;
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

std::optional<int> JsonFrame(const json::Value* value) {
  const auto parsed = JsonUnsigned(value);
  if (!parsed.has_value() ||
      *parsed > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    return std::nullopt;
  }
  return static_cast<int>(*parsed);
}

bool IsUnsupportedConditioning(const json::Value& body) {
  return body.contains("input_reference");
}

HttpResponse CreateVideo(const HttpRequest& request, VideoJobService& service) {
  json::Value body;
  std::map<std::string, std::string> binary_fields;
  const std::string content_type = request.header("content-type");
  std::string multipart_error;
  bool form_data = false;
  auto parsed =
      ParseMultipartBody(request, &binary_fields, &multipart_error, &form_data);
  if (form_data) {
    if (!parsed.has_value()) {
      return Error(400, "Bad Request", std::move(multipart_error),
                   "invalid_multipart_form");
    }
    body = std::move(*parsed);
  } else {
    if (!content_type.empty() &&
        !EqualCaseInsensitive(
            TrimAscii(content_type.substr(0, content_type.find(';'))),
            "application/json")) {
      return Error(415, "Unsupported Media Type",
                   "video requests must use application/json or "
                   "multipart/form-data",
                   "unsupported_media_type");
    }
    try {
      body = json::parse(request.body);
    } catch (const std::exception&) {
      return Error(400, "Bad Request", "request body must be valid JSON",
                   "parse_error");
    }
  }
  if (!body.is_object()) {
    return Error(400, "Bad Request", "request body must be a JSON object",
                 "invalid_body");
  }
  // Unknown members are ignored, as in the other OpenAI-compatible servers;
  // known conditioning fields are refused rather than silently dropped.
  if (IsUnsupportedConditioning(body)) {
    return Error(400, "Bad Request",
                 "ordered-reference conditioning is not supported",
                 "unsupported_input_reference");
  }

  const json::Value* model_value = body.find("model");
  const json::Value* prompt_value = body.find("prompt");
  const json::Value* size_value = body.find("size");
  if (model_value == nullptr || !model_value->is_string() ||
      prompt_value == nullptr || !prompt_value->is_string() ||
      (size_value != nullptr && !size_value->is_string())) {
    return Error(400, "Bad Request",
                 "'model', 'prompt', and optional 'size' must be strings",
                 "invalid_parameter_type");
  }
  // Alias names behave as the root model; preset-selecting variant names
  // stay canonical (#957).
  const std::string model = service.normalize_model(model_value->str());
  const std::string prompt = prompt_value->str();
  std::string negative_prompt;
  if (const json::Value* neg_value = body.find("negative_prompt")) {
    if (!neg_value->is_string()) {
      return Error(400, "Bad Request", "'negative_prompt' must be a string",
                   "invalid_parameter_type");
    }
    negative_prompt = neg_value->str();
  }
  const std::string size = body.member_str("size", "512x512");
  const json::Value* seconds_value = body.find("seconds");
  std::string seconds;
  if (seconds_value != nullptr && seconds_value->is_string()) {
    seconds = seconds_value->str();
  } else if (seconds_value != nullptr && seconds_value->is_number()) {
    seconds = seconds_value->dump();
  }
  if (model.empty() || prompt.empty() || seconds.empty()) {
    return Error(400, "Bad Request",
                 "'model', 'prompt', and 'seconds' are required",
                 "missing_required_parameter");
  }
  std::string duration_error;
  const auto duration_frames =
      ResolveDurationFrames(service.provider_id(), seconds, &duration_error);
  if (!duration_frames) {
    return Error(400, "Bad Request", duration_error, "invalid_seconds");
  }
  std::string preset = size == "1344x768" ? "exact-1344x768" : "exact";
  std::string model_preset;
  if (service.provider_id() == "ltx-25") {
    if (model == "ltx-2.5-distilled") {
      model_preset = "distilled-512";
    } else if (model == "ltx-2.5-dev") {
      model_preset = "dev-512";
    } else if (model == "ltx-2.5-768p") {
      model_preset = "exact-1344x768";
    } else if (model != "ltx-2.5" && model != "ltx-25") {
      return Error(400, "Bad Request", "unsupported video model",
                   "invalid_model");
    }
  } else {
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
      return Error(400, "Bad Request", "unsupported video model",
                   "invalid_model");
    }
  }
  if (!model_preset.empty()) {
    preset = model_preset;
  }
  std::string output_format = "mp4";
  std::uint64_t seed = 42;
  std::optional<int> frames;
  std::optional<int> selected_frame;
  std::optional<int> steps_evaluations;
  std::optional<int> active_blocks;
  std::optional<int> reuse_interval;
  bool lock_resolution = false;
  bool step_reuse = false;
  std::optional<bool> decode_audio;
  std::optional<float> cfg_scale;
  bool vae_fp32 = false;
  bool ref_token_upscale = true;
  std::optional<int> ref_min_long_edge;
  std::optional<int> ref_max_vision_tokens;
  bool disable_teacache = false;
  bool dense_attention = false;
  float hf_detail_boost = 0.0F;
  float hf_detail_start_ratio = 0.60F;
  bool face_refine = false;
  float face_refine_denoise = 0.35F;
  std::optional<int> face_refine_steps;
  std::optional<int> face_refine_size;
  float segment_seconds = 5.0F;
  std::optional<int> overlap_latents;
  std::vector<std::string> segment_prompts;
  bool preset_explicit = false;
  if (const json::Value* extension = body.find("gufo")) {
    if (!extension->is_object() ||
        !HasOnlyMembers(*extension, {"preset",
                                     "seed",
                                     "frames",
                                     "output_format",
                                     "selected_frame",
                                     "steps",
                                     "lock_resolution",
                                     "step_reuse",
                                     "decode_audio",
                                     "cfg_scale",
                                     "active_blocks",
                                     "reuse_interval",
                                     "vae_fp32",
                                     "ref_token_upscale",
                                     "ref_min_long_edge",
                                     "ref_max_vision_tokens",
                                     "disable_teacache",
                                     "dense_attention",
                                     "hf_detail_boost",
                                     "hf_detail_start_ratio",
                                     "face_refine",
                                     "face_refine_denoise",
                                     "face_refine_steps",
                                     "face_refine_size",
                                     "segment_seconds",
                                     "overlap_latents",
                                     "segment_prompts"})) {
      return Error(400, "Bad Request",
                   "'gufo' must contain only supported video options",
                   "invalid_strix_options");
    }
    const auto parse_bool = [&](const std::string& key, bool* out,
                                std::optional<HttpResponse>* err_out) {
      if (!extension->contains(key)) {
        return true;
      }
      const json::Value* val = extension->find(key);
      if (!val->is_bool()) {
        *err_out =
            Error(400, "Bad Request", "'gufo." + key + "' must be a boolean",
                  "invalid_" + key);
        return false;
      }
      *out = val->as_bool();
      return true;
    };
    const auto parse_bounded_int = [&](const std::string& key, int lo, int hi,
                                       std::optional<int>* out,
                                       std::optional<HttpResponse>* err_out) {
      if (!extension->contains(key)) {
        return true;
      }
      const auto parsed = JsonFrame(extension->find(key));
      if (!parsed.has_value() || *parsed < lo || *parsed > hi) {
        *err_out = Error(400, "Bad Request",
                         "'gufo." + key + "' must be an integer between " +
                             std::to_string(lo) + " and " + std::to_string(hi),
                         "invalid_" + key);
        return false;
      }
      *out = *parsed;
      return true;
    };
    const auto parse_bounded_float = [&](const std::string& key, double lo,
                                         double hi, float* out,
                                         std::optional<HttpResponse>* err_out) {
      if (!extension->contains(key)) {
        return true;
      }
      const json::Value* val = extension->find(key);
      if (!val->is_number() || !std::isfinite(val->as_double()) ||
          val->as_double() < lo || val->as_double() > hi) {
        *err_out = Error(400, "Bad Request",
                         "'gufo." + key + "' must be a number in range",
                         "invalid_" + key);
        return false;
      }
      *out = static_cast<float>(val->as_double());
      return true;
    };
    if (extension->contains("preset")) {
      if (!extension->find("preset")->is_string()) {
        return Error(400, "Bad Request", "'gufo.preset' must be a string",
                     "invalid_preset");
      }
      preset = extension->member_str("preset");
      preset_explicit = true;
    }
    if (extension->contains("output_format") &&
        !extension->find("output_format")->is_string()) {
      return Error(400, "Bad Request", "'gufo.output_format' must be a string",
                   "invalid_output_format");
    }
    output_format = extension->member_str("output_format", output_format);
    if (extension->contains("seed")) {
      const auto parsed = JsonUnsigned(extension->find("seed"));
      if (!parsed.has_value()) {
        return Error(400, "Bad Request",
                     "'gufo.seed' must be a non-negative exact integer",
                     "invalid_seed");
      }
      seed = *parsed;
    }
    if (extension->contains("frames")) {
      frames = JsonFrame(extension->find("frames"));
      if (!frames.has_value()) {
        return Error(400, "Bad Request",
                     "'gufo.frames' must be a positive legal frame count",
                     "invalid_frames");
      }
    }
    if (extension->contains("selected_frame")) {
      selected_frame = JsonFrame(extension->find("selected_frame"));
      if (!selected_frame.has_value()) {
        return Error(400, "Bad Request",
                     "'gufo.selected_frame' must be a non-negative integer",
                     "invalid_selected_frame");
      }
    }
    if (extension->contains("steps")) {
      const auto parsed_steps = JsonFrame(extension->find("steps"));
      if (service.provider_id() == "ltx-25") {
        if (!parsed_steps.has_value() || *parsed_steps < 1 ||
            *parsed_steps > 100) {
          return Error(400, "Bad Request",
                       "'gufo.steps' must be an integer between 1 and 100",
                       "invalid_steps");
        }
        steps_evaluations = *parsed_steps;
      } else {
        if (!parsed_steps.has_value() || *parsed_steps < 3 ||
            *parsed_steps > 1001) {
          return Error(400, "Bad Request",
                       "'gufo.steps' must be an integer between 3 and 1001",
                       "invalid_steps");
        }
        steps_evaluations = *parsed_steps - 1;
      }
    }
    if (extension->contains("lock_resolution")) {
      const json::Value* lock_val = extension->find("lock_resolution");
      if (!lock_val->is_bool()) {
        return Error(400, "Bad Request",
                     "'gufo.lock_resolution' must be a boolean",
                     "invalid_lock_resolution");
      }
      lock_resolution = lock_val->as_bool();
    }
    if (extension->contains("step_reuse")) {
      const json::Value* reuse_val = extension->find("step_reuse");
      if (!reuse_val->is_bool()) {
        return Error(400, "Bad Request", "'gufo.step_reuse' must be a boolean",
                     "invalid_step_reuse");
      }
      step_reuse = reuse_val->as_bool();
    }
    if (extension->contains("decode_audio")) {
      const json::Value* audio_val = extension->find("decode_audio");
      if (!audio_val->is_bool()) {
        return Error(400, "Bad Request",
                     "'gufo.decode_audio' must be a boolean",
                     "invalid_decode_audio");
      }
      decode_audio = audio_val->as_bool();
    }
    if (extension->contains("cfg_scale")) {
      const json::Value* cfg_val = extension->find("cfg_scale");
      if (!cfg_val->is_number() || !std::isfinite(cfg_val->as_double()) ||
          cfg_val->as_double() < 1.0 || cfg_val->as_double() > 20.0) {
        return Error(400, "Bad Request",
                     "'gufo.cfg_scale' must be a number between 1.0 and 20.0",
                     "invalid_cfg_scale");
      }
      cfg_scale = static_cast<float>(cfg_val->as_double());
    }
    if (extension->contains("active_blocks")) {
      const auto parsed_blocks = JsonFrame(extension->find("active_blocks"));
      if (!parsed_blocks.has_value() || *parsed_blocks < 3 ||
          *parsed_blocks > 50) {
        return Error(400, "Bad Request",
                     "'gufo.active_blocks' must be an integer between 3 and 50",
                     "invalid_active_blocks");
      }
      active_blocks = *parsed_blocks;
    }
    if (extension->contains("reuse_interval")) {
      const auto parsed_reuse = JsonFrame(extension->find("reuse_interval"));
      if (!parsed_reuse.has_value() || *parsed_reuse < 1 ||
          *parsed_reuse > 32) {
        return Error(
            400, "Bad Request",
            "'gufo.reuse_interval' must be an integer between 1 and 32",
            "invalid_reuse_interval");
      }
      reuse_interval = *parsed_reuse;
    }
    std::optional<HttpResponse> opt_err;
    if (!parse_bool("vae_fp32", &vae_fp32, &opt_err) ||
        !parse_bool("ref_token_upscale", &ref_token_upscale, &opt_err) ||
        !parse_bool("disable_teacache", &disable_teacache, &opt_err) ||
        !parse_bool("dense_attention", &dense_attention, &opt_err) ||
        !parse_bool("face_refine", &face_refine, &opt_err) ||
        !parse_bounded_int("ref_min_long_edge", 256, 2048, &ref_min_long_edge,
                           &opt_err) ||
        !parse_bounded_int("ref_max_vision_tokens", 256, 16384,
                           &ref_max_vision_tokens, &opt_err) ||
        !parse_bounded_int("face_refine_steps", 2, 32, &face_refine_steps,
                           &opt_err) ||
        !parse_bounded_int("face_refine_size", 128, 1024, &face_refine_size,
                           &opt_err) ||
        !parse_bounded_float("hf_detail_boost", 0.0, 2.0, &hf_detail_boost,
                             &opt_err) ||
        !parse_bounded_float("hf_detail_start_ratio", 0.0, 1.0,
                             &hf_detail_start_ratio, &opt_err) ||
        !parse_bounded_float("face_refine_denoise", 0.05, 0.95,
                             &face_refine_denoise, &opt_err) ||
        !parse_bounded_float("segment_seconds", 1.0, 14.375, &segment_seconds,
                             &opt_err) ||
        !parse_bounded_int("overlap_latents", 0, 22, &overlap_latents,
                           &opt_err)) {
      return *opt_err;
    }
    if (extension->contains("segment_prompts")) {
      const json::Value* seg_prompts_val = extension->find("segment_prompts");
      if (!seg_prompts_val->is_array() ||
          seg_prompts_val->items().size() > 128U) {
        return Error(400, "Bad Request",
                     "'gufo.segment_prompts' must be an array of at most 128 strings",
                     "invalid_segment_prompts");
      }
      for (const json::Value& item : seg_prompts_val->items()) {
        if (!item.is_string() || item.str().empty() ||
            item.str().size() > 8192U) {
          return Error(
              400, "Bad Request",
              "'gufo.segment_prompts' entries must be non-empty strings (<= 8192 bytes)",
              "invalid_segment_prompts");
        }
        segment_prompts.push_back(item.str());
      }
    }
  }
  if (preset_explicit && !model_preset.empty() && preset != model_preset) {
    return Error(400, "Bad Request",
                 "model alias and 'gufo.preset' must select the same preset",
                 "preset_model_mismatch");
  }

  std::string preset_error;
  auto parameters =
      ResolveGenerationPreset(service.provider_id(), preset, &preset_error);
  if (!parameters.has_value()) {
    return Error(400, "Bad Request", preset_error, "invalid_preset");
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
  if (decode_audio.has_value()) {
    parameters->decode_audio = *decode_audio;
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
  parameters->face_refine = face_refine;
  parameters->face_refine_denoise = face_refine_denoise;
  if (face_refine_steps.has_value()) {
    parameters->face_refine_steps = *face_refine_steps;
  }
  if (face_refine_size.has_value()) {
    parameters->face_refine_size = *face_refine_size;
  }
  parameters->segment_seconds = segment_seconds;
  if (overlap_latents.has_value()) {
    parameters->overlap_latents = *overlap_latents;
  }
  if (!segment_prompts.empty()) {
    parameters->segment_prompts = std::move(segment_prompts);
  }
  if (size_value != nullptr && output_format == "mp4" &&
      ((service.provider_id() == "ltx-25" &&
        (model == "ltx-2.5" || model == "ltx-25" ||
         model == "ltx-2.5-distilled" || model == "ltx-2.5-dev" ||
         model == "ltx-2.5-768p") &&
        (parameters->preset == "distilled-512" ||
         parameters->preset == "dev-512" ||
         parameters->preset == "fast-384" ||
         parameters->preset == "exact-1344x768")) ||
       (model == "minimax-h3" &&
        (parameters->preset == "exact-512" ||
         parameters->preset == "exact-1344x768")))) {
    int custom_w = 0;
    int custom_h = 0;
    if (!ParseSizeString(size, &custom_w, &custom_h)) {
      return Error(400, "Bad Request",
                   "'size' must be formatted as WIDTHxHEIGHT", "invalid_size");
    }
    if (custom_w < 32 || custom_h < 32 || custom_w > 4096 || custom_h > 4096 ||
        (custom_w % 32) != 0 || (custom_h % 32) != 0) {
      return Error(
          400, "Bad Request",
          "'size' width and height must be multiples of 32 between 32 and 4096",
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
  parameters->frames = frames.value_or(*duration_frames);
  if (output_format == "ppm") {
    if (parameters->preset != "development-256" || size != "256x256") {
      return Error(400, "Bad Request",
                   "PPM output requires preset 'dev' and size '256x256'",
                   "invalid_output_format");
    }
    parameters->selected_frames = {
        selected_frame.value_or(parameters->frames / 2)};
  } else if (output_format == "mp4") {
    if (!parameters->mux || selected_frame.has_value()) {
      return Error(400, "Bad Request",
                   "MP4 output requires a supported preset, duration, and "
                   "resolution combination",
                   "invalid_output_format");
    }
  } else {
    return Error(400, "Bad Request",
                 "'gufo.output_format' must be 'mp4' or 'ppm'",
                 "invalid_output_format");
  }
  std::string parameter_error;
  if (!ValidateGenerationParameters(service.provider_id(), *parameters,
                                    &parameter_error)) {
    return Error(400, "Bad Request", parameter_error, "invalid_frames");
  }
  if (parameters->frames != *duration_frames) {
    return Error(400, "Bad Request",
                 "'gufo.frames' must match the aligned 'seconds' duration",
                 "invalid_frames");
  }

  // Keyframe anchors (issue #177): multipart file parts or base64 data URLs,
  // validated to decodable PNG/JPEG/WebP (display orientation applied by
  // the shared decoder) before admission; raw bytes are staged into the
  // job directory by the service.
  std::vector<std::uint8_t> first_frame;
  std::vector<std::uint8_t> last_frame;
  const auto load_keyframe = [&](std::string_view field,
                                 std::vector<std::uint8_t>* out) {
    const json::Value* value = body.find(std::string(field));
    if (value == nullptr) {
      return std::optional<std::string>{};
    }
    const auto uploaded = binary_fields.find(std::string(field));
    if (uploaded != binary_fields.end()) {
      out->assign(uploaded->second.begin(), uploaded->second.end());
    } else if (value->is_string() && value->str().starts_with("data:")) {
      // Only inline data URLs: the video endpoint never fetches remote
      // imagery on the client's behalf.
      try {
        core::ImageReadBudget budget;
        const std::vector<std::uint8_t> bytes =
            core::ReadImageUrl(value->str(), budget);
        out->assign(bytes.begin(), bytes.end());
      } catch (const std::exception&) {
        out->clear();
        return std::optional<std::string>{
            "'" + std::string(field) +
            "' could not be read; provide an image data URL or file upload"};
      }
    } else {
      return std::optional<std::string>{
          "'" + std::string(field) +
          "' must be a base64 image data URL or file upload"};
    }
    if (out->empty() || out->size() > core::kMaxEncodedImageBytes) {
      return std::optional<std::string>{
          "'" + std::string(field) +
          "' is empty or exceeds the encoded image limit"};
    }
    try {
      const core::Image decoded =
          core::DecodeImage(std::span<const std::uint8_t>(*out));
      if (decoded.width == 0 || decoded.height == 0) {
        throw std::invalid_argument("empty decode");
      }
    } catch (const std::exception&) {
      return std::optional<std::string>{
          "'" + std::string(field) +
          "' is not a decodable PNG, JPEG, or WebP image"};
    }
    return std::optional<std::string>{};
  };
  const std::optional<std::string> first_error =
      load_keyframe("first_frame", &first_frame);
  const std::optional<std::string> last_error =
      load_keyframe("last_frame", &last_frame);
  if (first_error.has_value() || last_error.has_value()) {
    return Error(400, "Bad Request",
                 first_error.has_value() ? *first_error : *last_error,
                 "invalid_frame_image");
  }

  std::vector<std::vector<std::uint8_t>> reference_images;
  for (int i = 0; i < 9; ++i) {
    const std::string field = "reference_" + std::to_string(i);
    if (body.find(field) != nullptr || binary_fields.contains(field)) {
      std::vector<std::uint8_t> ref_bytes;
      const std::optional<std::string> ref_err =
          load_keyframe(field, &ref_bytes);
      if (ref_err.has_value()) {
        return Error(400, "Bad Request", *ref_err, "invalid_reference_image");
      }
      if (!ref_bytes.empty()) {
        reference_images.push_back(std::move(ref_bytes));
      }
    }
  }
  if (const json::Value* refs_value = body.find("references")) {
    if (!refs_value->is_array()) {
      return Error(400, "Bad Request",
                   "'references' must be an array of base64 image data URLs",
                   "invalid_reference_image");
    }
    if (!reference_images.empty()) {
      return Error(400, "Bad Request",
                   "cannot mix multipart 'reference_i' and JSON 'references'",
                   "invalid_reference_image");
    }
    if (refs_value->items().size() > 9U) {
      return Error(400, "Bad Request", "'references' accepts at most 9 images",
                   "invalid_reference_image");
    }
    for (const json::Value& item : refs_value->items()) {
      if (!item.is_string() || !item.str().starts_with("data:")) {
        return Error(400, "Bad Request",
                     "each 'references' entry must be a base64 image data URL",
                     "invalid_reference_image");
      }
      std::vector<std::uint8_t> ref_bytes;
      try {
        core::ImageReadBudget budget;
        ref_bytes = core::ReadImageUrl(item.str(), budget);
        const core::Image decoded =
            core::DecodeImage(std::span<const std::uint8_t>(ref_bytes));
        if (decoded.width == 0 || decoded.height == 0) {
          throw std::invalid_argument("empty decode");
        }
      } catch (const std::exception&) {
        return Error(400, "Bad Request",
                     "each 'references' entry must be a decodable PNG, JPEG, "
                     "or WebP image",
                     "invalid_reference_image");
      }
      reference_images.push_back(std::move(ref_bytes));
    }
  }

  std::vector<std::vector<std::uint8_t>> reference_videos;
  for (int i = 0; i < 3; ++i) {
    const std::string field = "reference_video_" + std::to_string(i);
    const auto uploaded = binary_fields.find(field);
    if (uploaded != binary_fields.end()) {
      if (uploaded->second.empty() ||
          uploaded->second.size() > (256ULL << 20U)) {
        return Error(400, "Bad Request",
                     "'" + field + "' is empty or exceeds 256 MiB",
                     "invalid_reference_video");
      }
      reference_videos.emplace_back(uploaded->second.begin(),
                                    uploaded->second.end());
    }
  }

  std::vector<ext::VideoLora> loras = service.default_loras();
  if (const json::Value* loras_value = body.find("loras")) {
    std::optional<json::Value> parsed_loras;
    const json::Value* array_value = loras_value;
    if (loras_value->is_string()) {
      try {
        parsed_loras = json::parse(loras_value->str());
      } catch (const std::exception&) {
        return Error(400, "Bad Request", "'loras' must be a JSON array",
                     "invalid_loras");
      }
      array_value = &*parsed_loras;
    }
    if (!array_value->is_array()) {
      return Error(400, "Bad Request", "'loras' must be an array",
                   "invalid_loras");
    }
    loras.clear();
    for (const json::Value& entry : array_value->items()) {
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
                       "LoRA 'scale' must be a finite number within [-10, 10]",
                       "invalid_loras");
        }
        scale = static_cast<float>(s->as_double());
      }
      loras.push_back({.name = name->str(), .path = *path, .scale = scale});
    }
  }

  const VideoJobCreateResult created = service.Create({
      .model = model,
      .prompt = prompt,
      .negative_prompt = negative_prompt,
      .size = size,
      .seconds = seconds,
      .output_format = output_format,
      .parameters = std::move(*parameters),
      .seed = seed,
      .first_frame_bytes = std::move(first_frame),
      .last_frame_bytes = std::move(last_frame),
      .reference_image_bytes = std::move(reference_images),
      .reference_video_bytes = std::move(reference_videos),
      .lock_canvas_to_preset = lock_resolution,
      .loras = std::move(loras),
  });
  if (created.result == VideoJobResult::kQueueFull) {
    HttpResponse response =
        Error(429, "Too Many Requests", created.error, "video_queue_full");
    response.headers.emplace_back("Retry-After", "1");
    return response;
  }
  if (created.result != VideoJobResult::kOk || !created.job.has_value()) {
    const int status = created.result == VideoJobResult::kIoError ? 503 : 400;
    return Error(
        status, status == 503 ? "Service Unavailable" : "Bad Request",
        created.error,
        status == 503 ? "video_service_unavailable" : "invalid_video_request");
  }
  HttpResponse response = SnapshotResponse(202, "Accepted", *created.job);
  response.headers.emplace_back("Location", "/v1/videos/" + created.job->id);
  return response;
}

HttpResponse LookupVideo(std::string_view id, VideoJobService& service) {
  const VideoJobLookupResult lookup = service.Get(id);
  if (lookup.result != VideoJobResult::kOk || !lookup.job.has_value()) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  return SnapshotResponse(200, "OK", *lookup.job);
}

struct ByteRange {
  std::uint64_t first{0};
  std::uint64_t last{0};
};

bool ParseUnsigned(std::string_view text, std::uint64_t* result) {
  if (text.empty() || result == nullptr) {
    return false;
  }
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto parsed = std::from_chars(begin, end, *result);
  return parsed.ec == std::errc() && parsed.ptr == end;
}

std::optional<ByteRange> ParseRange(std::string_view header,
                                    std::uint64_t bytes) {
  if (!header.starts_with("bytes=") || bytes == 0) {
    return std::nullopt;
  }
  const std::string_view value = header.substr(6);
  if (value.find(',') != std::string_view::npos) {
    return std::nullopt;
  }
  const std::size_t dash = value.find('-');
  if (dash == std::string_view::npos) {
    return std::nullopt;
  }
  const std::string_view first_text = value.substr(0, dash);
  const std::string_view last_text = value.substr(dash + 1);
  if (first_text.empty()) {
    std::uint64_t suffix = 0;
    if (!ParseUnsigned(last_text, &suffix) || suffix == 0) {
      return std::nullopt;
    }
    suffix = std::min(suffix, bytes);
    return ByteRange{.first = bytes - suffix, .last = bytes - 1};
  }
  std::uint64_t first = 0;
  if (!ParseUnsigned(first_text, &first) || first >= bytes) {
    return std::nullopt;
  }
  std::uint64_t last = bytes - 1;
  if (!last_text.empty() &&
      (!ParseUnsigned(last_text, &last) || last < first)) {
    return std::nullopt;
  }
  return ByteRange{.first = first, .last = std::min(last, bytes - 1)};
}

HttpResponse VideoContent(std::string_view id, const HttpRequest& request,
                          VideoJobService& service) {
  const VideoJobContentResult result = service.Content(id);
  if (result.result == VideoJobResult::kNotFound) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  if (result.result == VideoJobResult::kNotReady) {
    return Error(409, "Conflict", "video content is not ready",
                 "video_not_ready");
  }
  if (result.result != VideoJobResult::kOk || !result.content.has_value()) {
    return Error(503, "Service Unavailable", "video content is unavailable",
                 "video_content_unavailable");
  }

  const VideoJobContent& content = *result.content;
  const std::string range_header = request.header("range");
  ByteRange range{
      .first = 0,
      .last = content.bytes == 0 ? 0 : content.bytes - 1,
  };
  bool partial = false;
  if (!range_header.empty()) {
    const auto parsed = ParseRange(range_header, content.bytes);
    if (!parsed.has_value()) {
      HttpResponse response = Error(416, "Range Not Satisfiable",
                                    "invalid byte range", "invalid_range");
      response.headers.emplace_back("Content-Range",
                                    "bytes */" + std::to_string(content.bytes));
      response.headers.emplace_back("Accept-Ranges", "bytes");
      return response;
    }
    range = *parsed;
    partial = true;
  }

  const std::uint64_t count =
      content.bytes == 0 ? 0 : range.last - range.first + 1;
  if (count >
      static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    return Error(503, "Service Unavailable", "video content is too large",
                 "video_content_unavailable");
  }
  std::ifstream input(content.path, std::ios::binary);
  input.seekg(static_cast<std::streamoff>(range.first));
  std::string body(static_cast<std::size_t>(count), '\0');
  input.read(body.data(), static_cast<std::streamsize>(count));
  if (!input && input.gcount() != static_cast<std::streamsize>(count)) {
    return Error(503, "Service Unavailable", "video content is unavailable",
                 "video_content_unavailable");
  }

  HttpResponse response{
      .status = partial ? 206 : 200,
      .reason = partial ? "Partial Content" : "OK",
      .body = std::move(body),
      .headers =
          {
              {"Content-Type", content.media_type},
              {"Accept-Ranges", "bytes"},
              {"Content-Disposition",
               "attachment; filename=\"" + std::string(id) +
                   (content.media_type == "video/mp4" ? ".mp4\"" : ".ppm\"")},
          },
      .streaming_body = {},
  };
  if (partial) {
    response.headers.emplace_back("Content-Range",
                                  "bytes " + std::to_string(range.first) + "-" +
                                      std::to_string(range.last) + "/" +
                                      std::to_string(content.bytes));
  }
  return response;
}

HttpResponse DeleteVideo(std::string_view id, VideoJobService& service) {
  const VideoJobLookupResult deleted = service.Delete(id);
  if (deleted.result != VideoJobResult::kOk || !deleted.job.has_value()) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  json::Value root = json::Value::object();
  root["id"] = deleted.job->id;
  root["object"] = "video.deleted";
  root["deleted"] = true;
  return {
      .status = 200,
      .reason = "OK",
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

enum class VideoSubresource : std::uint8_t {
  kNone,
  kContent,
  kPause,
  kResume,
};

std::optional<std::pair<std::string_view, VideoSubresource>> ParseVideoPath(
    std::string_view path) {
  constexpr std::string_view prefix = "/v1/videos/";
  if (!path.starts_with(prefix)) {
    return std::nullopt;
  }
  std::string_view remainder = path.substr(prefix.size());
  VideoSubresource sub = VideoSubresource::kNone;
  constexpr std::string_view kContentSuffix = "/content";
  constexpr std::string_view kPauseSuffix = "/pause";
  constexpr std::string_view kResumeSuffix = "/resume";
  if (remainder.ends_with(kContentSuffix)) {
    remainder.remove_suffix(kContentSuffix.size());
    sub = VideoSubresource::kContent;
  } else if (remainder.ends_with(kPauseSuffix)) {
    remainder.remove_suffix(kPauseSuffix.size());
    sub = VideoSubresource::kPause;
  } else if (remainder.ends_with(kResumeSuffix)) {
    remainder.remove_suffix(kResumeSuffix.size());
    sub = VideoSubresource::kResume;
  }
  if (remainder.empty() || remainder.find('/') != std::string_view::npos) {
    return std::nullopt;
  }
  return std::pair{remainder, sub};
}

HttpResponse PauseVideo(std::string_view id, VideoJobService& service) {
  const VideoJobLookupResult paused = service.Pause(id);
  if (paused.result == VideoJobResult::kNotFound) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  if (paused.result != VideoJobResult::kOk || !paused.job.has_value()) {
    return Error(409, "Conflict", paused.error, "video_cannot_pause");
  }
  return SnapshotResponse(200, "OK", *paused.job);
}

HttpResponse ResumeVideo(std::string_view id, VideoJobService& service) {
  const VideoJobLookupResult resumed = service.Resume(id);
  if (resumed.result == VideoJobResult::kNotFound) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  if (resumed.result == VideoJobResult::kQueueFull) {
    return Error(503, "Service Unavailable", resumed.error,
                 "video_service_unavailable");
  }
  if (resumed.result != VideoJobResult::kOk || !resumed.job.has_value()) {
    return Error(409, "Conflict", resumed.error, "video_cannot_resume");
  }
  return SnapshotResponse(200, "OK", *resumed.job);
}

}  // namespace

bool IsVideoApiPath(std::string_view path) noexcept {
  return path == kVideosPath || path.starts_with("/v1/videos/");
}

HttpResponse HandleVideoApiRequest(const HttpRequest& request,
                                   VideoJobService& service) {
  if (request.path == kVideosPath) {
    if (request.method == "POST") {
      return CreateVideo(request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }

  if (request.path == "/v1/videos/loras") {
    if (request.method != "GET") {
      return Error(405, "Method Not Allowed", "method is not allowed",
                   "method_not_allowed");
    }
    auto body = json::Value::array();
    for (const auto& [name, path] : service.lora_files()) {
      auto item = json::Value::object();
      item["name"] = name;
      item["path"] = path.string();
      body.push_back(std::move(item));
    }
    return {
        .status = 200,
        .reason = "OK",
        .body = body.dump(),
        .headers = {},
        .streaming_body = {},
    };
  }
  if (request.path == "/v1/videos/analyze") {
    if (request.method != "POST") {
      return Error(405, "Method Not Allowed", "method is not allowed",
                   "method_not_allowed");
    }
    json::Value body;
    try {
      body = json::parse(request.body);
    } catch (const std::exception&) {
      return Error(400, "Bad Request", "request body must be valid JSON",
                   "parse_error");
    }
    if (!body.is_object()) {
      return Error(400, "Bad Request", "request body must be a JSON object",
                   "invalid_body");
    }
    const json::Value* images_val = body.find("images");
    const json::Value* prompt_val = body.find("prompt");
    if (images_val == nullptr || !images_val->is_array() ||
        images_val->items().empty() || prompt_val == nullptr ||
        !prompt_val->is_string() || prompt_val->str().empty()) {
      return Error(
          400, "Bad Request",
          "'images' (non-empty array) and 'prompt' (string) are required",
          "missing_required_parameter");
    }
    if (images_val->items().size() > 6U) {
      return Error(400, "Bad Request", "'images' accepts at most 6 frames",
                   "too_many_images");
    }
    std::vector<std::vector<std::uint8_t>> images;
    images.reserve(images_val->items().size());
    for (const json::Value& item : images_val->items()) {
      if (!item.is_string() || !item.str().starts_with("data:")) {
        return Error(400, "Bad Request",
                     "each 'images' entry must be a base64 image data URL",
                     "invalid_image");
      }
      try {
        core::ImageReadBudget budget;
        std::vector<std::uint8_t> bytes =
            core::ReadImageUrl(item.str(), budget);
        const core::Image decoded = core::DecodeImage(bytes);
        if (decoded.width == 0 || decoded.height == 0) {
          throw std::invalid_argument("empty decode");
        }
        images.push_back(std::move(bytes));
      } catch (const std::exception&) {
        return Error(
            400, "Bad Request",
            "each 'images' entry must be a decodable PNG, JPEG, or WebP image",
            "invalid_image");
      }
    }
    std::size_t max_tokens = 512;
    if (const json::Value* mt = body.find("max_tokens")) {
      const auto parsed = JsonUnsigned(mt);
      if (!parsed.has_value() || *parsed == 0 || *parsed > 1024) {
        return Error(400, "Bad Request",
                     "'max_tokens' must be an integer between 1 and 1024",
                     "invalid_max_tokens");
      }
      max_tokens = static_cast<std::size_t>(*parsed);
    }
    std::string output_text;
    std::string analyze_error;
    if (!service.AnalyzeFrames(images, prompt_val->str(), max_tokens,
                               &output_text, &analyze_error)) {
      HttpResponse err_resp = Error(
          500, "Internal Server Error",
          analyze_error.empty() ? "VLM frame analysis failed" : analyze_error,
          "vlm_analysis_failed");
      err_resp.log_details = "error=" + analyze_error;
      return err_resp;
    }
    json::Value resp = json::Value::object();
    resp["text"] = std::move(output_text);
    return {
        .status = 200,
        .reason = "OK",
        .body = resp.dump(),
        .headers = {},
        .streaming_body = {},
    };
  }
  const auto parsed = ParseVideoPath(request.path);
  if (!parsed.has_value()) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  const auto [id, sub] = *parsed;
  if (sub == VideoSubresource::kContent) {
    if (request.method == "GET") {
      return VideoContent(id, request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (sub == VideoSubresource::kPause) {
    if (request.method == "POST") {
      return PauseVideo(id, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (sub == VideoSubresource::kResume) {
    if (request.method == "POST") {
      return ResumeVideo(id, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (request.method == "GET") {
    return LookupVideo(id, service);
  }
  if (request.method == "DELETE") {
    return DeleteVideo(id, service);
  }
  return Error(405, "Method Not Allowed", "method is not allowed",
               "method_not_allowed");
}

}  // namespace gufo::server
