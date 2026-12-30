#include "src/cli/video/video.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/cli/arg_parser.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/platform/shutdown_signal.hpp"
#include "src/ext/video.hpp"

#ifndef GUFO_H3_SOURCE_MANIFEST
#define GUFO_H3_SOURCE_MANIFEST \
  "share/gufo/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
#endif
#ifndef GUFO_H3_INSTALLED_SOURCE_MANIFEST
#define GUFO_H3_INSTALLED_SOURCE_MANIFEST GUFO_H3_SOURCE_MANIFEST
#endif

namespace gufo::cli {

namespace {

volatile std::sig_atomic_t g_cancel_requested = 0;  // NOLINT

std::uint64_t NextReportNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
}

void HandleInterrupt(int) {
  g_cancel_requested = 1;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

template<typename Integer>
bool ParseInteger(std::string_view text, Integer* output) {
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), *output);
  return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

bool ParseFloatValue(std::string_view text, float* output) {
  std::string buffer(text);
  char* end = nullptr;
  const float val = std::strtof(buffer.c_str(), &end);
  if (end != buffer.c_str() + buffer.size() || !std::isfinite(val)) {
    return false;
  }
  *output = val;
  return true;
}

struct VideoOverrides {
  std::string preset = "exact";
  std::optional<std::string> selected_frames;
  std::string kernel = "row-parallel";
  std::optional<int> width, height, output_width, output_height;
  std::optional<int> frames, steps, blocks, reuse;
  std::optional<float> cfg_scale;
  bool vae_fp32 = false;
  std::optional<bool> ref_token_upscale;
  std::optional<int> ref_min_long_edge;
  std::optional<int> ref_max_vision_tokens;
  bool disable_teacache = false;
  bool dense_attention = false;
  std::optional<float> hf_detail_boost;
  std::optional<float> hf_detail_start_ratio;
  bool face_refine = false;
  std::optional<float> face_refine_denoise;
  std::optional<int> face_refine_steps;
  std::optional<int> face_refine_size;
  bool no_audio = false;
  bool no_mux = false;
  bool no_s3_corrector = false;
};

void RegisterVideoOptions(ArgParser& parser, VideoCliOptions& options,
                          VideoOverrides& overrides) {
  auto& request = options.request;
  parser.AddOption("-m", "--model", "DIR", "MiniMax H3 model directory",
                   "Model & Output", &request.model_root);
  parser.AddOption("-o", "--output", "MP4", "Destination MP4 path",
                   "Model & Output", &request.output_path);
  parser.AddOption(
      "", "--preset", "NAME",
      "exact, exact-1344x768, fast, aggressive, or dev (default: exact)",
      "Model & Output", &overrides.preset);
  parser.AddOption("", "--first-frame", "FILE",
                   "FL2VA first-frame anchor (PNG/JPEG/WebP, display "
                   "orientation)",
                   "Model & Output", &request.first_frame_path);
  parser.AddOption("", "--last-frame", "FILE",
                   "FL2VA last-frame anchor; with --first-frame the first "
                   "stretches to the canvas and the last is cover-cropped",
                   "Model & Output", &request.last_frame_path);
  parser.AddCustomOption(
      "", "--reference", "FILE",
      "Ref2VA reference image (up to 9, repeatable in packed order)",
      "Model & Output",
      [&request](std::string_view, std::string_view value, std::string* error) {
        if (request.reference_images.size() >= 9U) {
          SetError(error, "MiniMax H3 accepts at most 9 --reference images");
          return false;
        }
        request.reference_images.emplace_back(value);
        return true;
      });
  parser.AddCustomOption(
      "", "--reference-video", "FILE",
      "Ref2VA reference video (up to 3, repeatable in packed order)",
      "Model & Output",
      [&request](std::string_view, std::string_view value, std::string* error) {
        if (request.reference_videos.size() >= 3U) {
          SetError(error,
                   "MiniMax H3 accepts at most 3 --reference-video clips");
          return false;
        }
        request.reference_videos.emplace_back(value);
        return true;
      });
  parser.AddCustomOption(
      "", "--reference-audio", "FILE",
      "Ref2VA standalone reference audio clip (up to 3, repeatable in packed "
      "order)",
      "Model & Output",
      [&request](std::string_view, std::string_view value, std::string* error) {
        if (request.reference_audios.size() >= 3U) {
          SetError(error,
                   "MiniMax H3 accepts at most 3 --reference-audio clips");
          return false;
        }
        request.reference_audios.emplace_back(value);
        return true;
      });
  parser.AddFlag("", "--lock-resolution",
                 "Keep selected resolution when --first-frame or --last-frame "
                 "is set (cover-crop instead of matching image aspect)",
                 "Model & Output", &request.lock_canvas_to_preset);
  parser.AddOption("", "--seed", "N", "Noise RNG seed (default: 42)",
                   "Denoising", &request.seed);
  const auto integer_override = [&](std::string_view name,
                                    std::string_view description,
                                    std::optional<int>* target) {
    parser.AddCustomOption(
        "", name, "N", description, "Denoising",
        [target](std::string_view flag, std::string_view value,
                 std::string* error) {
          int parsed = 0;
          if (!ParseInteger(value, &parsed)) {
            SetError(error, "Invalid integer for " + std::string(flag));
            return false;
          }
          *target = parsed;
          return true;
        });
  };
  integer_override("--width", "Override preset internal canvas width",
                   &overrides.width);
  integer_override("--height", "Override preset internal canvas height",
                   &overrides.height);
  integer_override("--output-width", "Override preset encoded width",
                   &overrides.output_width);
  integer_override("--output-height", "Override preset encoded height",
                   &overrides.output_height);
  integer_override("--frames", "Override preset frame count (22+17n)",
                   &overrides.frames);
  integer_override("--steps", "Override preset denoising evaluations",
                   &overrides.steps);
  integer_override("--blocks", "Override preset active DiT prefix blocks",
                   &overrides.blocks);
  integer_override("--reuse",
                   "Override preset denoiser reuse interval (1 = off)",
                   &overrides.reuse);
  const auto float_override = [&](std::string_view name,
                                  std::string_view description,
                                  std::optional<float>* target) {
    parser.AddCustomOption(
        "", name, "F", description, "Denoising",
        [target](std::string_view flag, std::string_view value,
                 std::string* error) {
          float parsed = 0.0F;
          if (!ParseFloatValue(value, &parsed)) {
            SetError(error, "Invalid float for " + std::string(flag));
            return false;
          }
          *target = parsed;
          return true;
        });
  };
  float_override("--cfg", "Classifier-Free Guidance scale (default: 1.0)",
                 &overrides.cfg_scale);
  parser.AddOption("", "--negative-prompt", "TEXT",
                   "Negative prompt for CFG > 1.0", "Model & Output",
                   &request.negative_prompt);
  parser.AddCustomOption(
      "", "--lora", "PATH[:SCALE]",
      "Apply a LoRA adapter merged into base DiT weights (repeatable)",
      "Model & Output",
      [&request](std::string_view, std::string_view value, std::string* error) {
        const std::size_t last_colon = value.rfind(':');
        std::filesystem::path lora_path(value);
        float scale = 1.0F;
        if (last_colon != std::string_view::npos && last_colon > 1U) {
          float parsed_scale = 1.0F;
          if (ParseFloatValue(value.substr(last_colon + 1U), &parsed_scale)) {
            lora_path = std::filesystem::path(value.substr(0, last_colon));
            scale = parsed_scale;
          }
        }
        if (lora_path.empty()) {
          SetError(error, "--lora requires a file path");
          return false;
        }
        request.loras.push_back({.name = lora_path.stem().string(),
                                 .path = lora_path,
                                 .scale = scale});
        return true;
      });
  parser.AddFlag("", "--vae-fp32",
                 "Run 3D Video VAE decoder in full FP32 precision",
                 "Ref2VA & Quality", &overrides.vae_fp32);
  parser.AddCustomFlag(
      "", "--ref-token-upscale",
      "Preserve high-resolution reference latents (>= 768px long edge)",
      "Ref2VA & Quality",
      [&overrides](std::string_view, std::string_view, std::string*) {
        overrides.ref_token_upscale = true;
        return true;
      });
  parser.AddCustomFlag(
      "", "--no-ref-token-upscale",
      "Disable reference token upscaling (match output short edge)",
      "Ref2VA & Quality",
      [&overrides](std::string_view, std::string_view, std::string*) {
        overrides.ref_token_upscale = false;
        return true;
      });
  integer_override(
      "--ref-min-long-edge",
      "Minimum long edge for Ref2VA reference images (default: 768)",
      &overrides.ref_min_long_edge);
  integer_override("--ref-max-vision-tokens",
                   "Total vision token budget across all Ref2VA references",
                   &overrides.ref_max_vision_tokens);
  parser.AddFlag("", "--no-teacache",
                 "Disable TeaCache block skipping during denoising",
                 "Ref2VA & Quality", &overrides.disable_teacache);
  parser.AddFlag("", "--dense-attention",
                 "Bypass sparse attention screening for long sequences",
                 "Ref2VA & Quality", &overrides.dense_attention);
  parser.AddFlag("", "--no-s3-corrector",
                 "Disable Sulphur-3 S3 corrector velocity refinement "
                 "(default; also overrides --s3-corrector)",
                 "Ref2VA & Quality", &overrides.no_s3_corrector);
  parser.AddOption("", "--s3-corrector", "PATH",
                   "Path to s3_corrector.safetensors (enables S3 corrector "
                   "unless --no-s3-corrector is set)",
                   "Ref2VA & Quality", &request.s3_corrector_path);
  float_override("--hf-detail-boost",
                 "High-frequency velocity boost in late steps (default: 0.18)",
                 &overrides.hf_detail_boost);
  float_override("--hf-detail-start",
                 "Normalized step ratio where HF boost begins (default: 0.70)",
                 &overrides.hf_detail_start_ratio);
  parser.AddFlag("", "--face-refine",
                 "Run Face RoI refinement pass after decoding",
                 "Face Refine", &overrides.face_refine);
  float_override("--face-refine-denoise",
                 "Denoise strength for Face RoI pass (default: 0.45)",
                 &overrides.face_refine_denoise);
  integer_override("--face-refine-steps",
                   "Steps for Face RoI pass (default: 6)",
                   &overrides.face_refine_steps);
  integer_override("--face-refine-size",
                   "Crop resolution for Face RoI pass (default: 384)",
                   &overrides.face_refine_size);
  parser.AddOption("", "--input-video", "MP4",
                   "Refine faces in an existing MP4 without re-running DiT",
                   "Face Refine", &request.input_video_path);
  parser.AddOption("", "--decode-latents", "DIR",
                   "Decode saved F32 latents directly via VideoVAE",
                   "Diagnostics", &request.decode_latents_directory);
  parser.AddOption("", "--face-detector-onnx", "FILE",
                   "Path to YuNet/SCRFD face detector ONNX model",
                   "Face Refine", &request.face_detector_model);
  parser.AddOption("", "--face-embedder-onnx", "FILE",
                   "Path to SFace/ArcFace face embedder ONNX model",
                   "Face Refine", &request.face_embedder_model);
  parser.AddOption("", "--attention-kernel", "NAME",
                   "row-parallel or scalar (default: row-parallel)",
                   "Diagnostics", &overrides.kernel);
  parser.AddCustomOption(
      "", "--selected-frames", "LIST",
      "Frames to extract (first,middle,last or frame indices)", "Diagnostics",
      [&overrides](std::string_view, std::string_view value, std::string*) {
        overrides.selected_frames = value;
        return true;
      });
  parser.AddOption("", "--frames-dir", "DIR", "PPM frame dump directory",
                   "Diagnostics", &request.frames_directory);
  parser.AddOption("", "--latents-dir", "DIR",
                   "Final F32 latent dump directory", "Diagnostics",
                   &request.latents_directory);
  parser.AddOption("", "--checkpoint-dir", "DIR",
                   "Stage/step checkpoint directory", "Diagnostics",
                   &request.checkpoint_directory);
  parser.AddFlag("", "--resume", "Resume from existing checkpoint directory",
                 "Diagnostics", &request.resume_from_checkpoint);
  parser.AddFlag("", "--no-audio", "Skip AudioVAE (requires --no-mux)",
                 "Diagnostics", &overrides.no_audio);
  parser.AddFlag("", "--no-mux", "Skip MP4 composition (requires --frames-dir)",
                 "Diagnostics", &overrides.no_mux);
  parser.AddOption("", "--manifest", "PATH", "Pinned source manifest override",
                   "Diagnostics", &request.source_manifest);
  parser.AddOption("", "--parameters", "PATH", "Parameter report JSON path",
                   "Diagnostics", &options.parameters_path);
  parser.AddOption("", "--report", "PATH", "Timing and memory report JSON path",
                   "Diagnostics", &options.telemetry_path);
  parser.AddFlag("", "--profile", "Print phase progress and hardware metrics",
                 "General", &options.profile);
  parser.JoinPositionals(&request.prompt);
}

std::optional<std::vector<int>> ParseSelectedFrames(std::string_view text,
                                                    int frames,
                                                    std::string* error) {
  std::vector<int> result;
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t comma = text.find(',', begin);
    const std::size_t end =
        comma == std::string_view::npos ? text.size() : comma;
    const std::string_view item = text.substr(begin, end - begin);
    int frame = -1;
    if (item == "first") {
      frame = 0;
    } else if (item == "middle") {
      frame = frames / 2;
    } else if (item == "last") {
      frame = frames - 1;
    } else if (!ParseInteger(item, &frame)) {
      SetError(error,
               "invalid MiniMax H3 selected frame: " + std::string(item));
      return std::nullopt;
    }
    result.push_back(frame);
    if (comma == std::string_view::npos) {
      break;
    }
    begin = comma + 1;
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  std::error_code filesystem_error;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), filesystem_error);
  }
  if (filesystem_error) {
    SetError(error, "cannot create H3 report directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial = path.string() + ".gufo-partial-" +
                                        std::to_string(getpid()) + "-" +
                                        std::to_string(NextReportNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output << contents;
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      SetError(error, "cannot write H3 report");
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    SetError(error, "cannot publish H3 report: " + filesystem_error.message());
    return false;
  }
  return true;
}

std::string PromptSha256(std::string_view prompt) {
  return crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(prompt.data()), prompt.size()));
}

const ext::VideoProvider* SelectVideoProvider(std::string_view model_root,
                                              std::string* error = nullptr) {
  if (!model_root.empty()) {
    if (const auto* probed = ext::ProbeVideoProvider(model_root)) {
      return probed;
    }
  }
  if (const auto* fallback = ext::FindVideoProvider("minimax-h3")) {
    return fallback;
  }
  if (error != nullptr) {
    *error = "no video provider available";
  }
  return nullptr;
}

std::optional<ext::VideoParameters> ResolveGenerationPreset(
    std::string_view model_root, std::string_view preset,
    std::string* error = nullptr) {
  const auto* provider = SelectVideoProvider(model_root, error);
  if (provider && provider->resolve_preset) {
    return provider->resolve_preset(preset, error);
  }
  if (error != nullptr && error->empty()) {
    *error = "video provider does not support preset resolution";
  }
  return std::nullopt;
}

bool ValidateGenerationParameters(std::string_view model_root,
                                  const ext::VideoParameters& parameters,
                                  std::string* error = nullptr) {
  const auto* provider = SelectVideoProvider(model_root, error);
  if (provider && provider->validate_parameters) {
    return provider->validate_parameters(parameters, error);
  }
  if (error != nullptr && error->empty()) {
    *error = "video provider does not support parameter validation";
  }
  return false;
}

std::string GenerationParametersJson(std::string_view model_root,
                                     const ext::VideoParameters& parameters,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  const auto* provider = SelectVideoProvider(model_root);
  if (provider && provider->parameters_json) {
    return provider->parameters_json(parameters, seed, prompt_sha256);
  }
  return "{}";
}

std::string GenerationTelemetryJson(std::string_view model_root,
                                    const ext::VideoTelemetry& telemetry) {
  const auto* provider = SelectVideoProvider(model_root);
  if (provider && provider->telemetry_json) {
    return provider->telemetry_json(telemetry);
  }
  return "{}";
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
    return begin + (end - begin) *
                       (static_cast<double>(bounded) /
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
    return 0.02 + 0.95 *
                      (static_cast<double>(seg_index - 1) + f) /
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
  out << std::fixed << std::setprecision(1)
      << std::clamp(pct, 0.0, 100.0) << '%';
  return out.str();
}

struct CliProgress {
  std::atomic<bool>* cancellation{nullptr};
  bool profile{false};
  std::chrono::steady_clock::time_point start_time{
      std::chrono::steady_clock::now()};
  double progress_frac{0.0};
  std::string logged_phase;
  int logged_bucket{-1};
  std::chrono::steady_clock::time_point last_step_time{};
  bool has_last_step_time{false};
};

void PrintProgress(std::string_view phase, int completed, int total,
                   void* opaque) {
  auto* state = static_cast<CliProgress*>(opaque);
  if (state == nullptr) {
    return;
  }
  if (g_cancel_requested != 0 && state->cancellation != nullptr) {
    state->cancellation->store(true, std::memory_order_relaxed);
  }
  state->progress_frac =
      std::max(state->progress_frac,
               std::clamp(ProgressFraction(phase, completed, total), 0.01,
                          0.99));
  int seg_index = 1;
  int seg_count = 1;
  std::string_view subphase = phase;
  const bool multi_seg =
      ParseSegmentPhase(phase, &seg_index, &seg_count, &subphase);
  if (state->logged_phase != phase) {
    state->logged_bucket = -1;
    state->has_last_step_time = false;
  }
  const bool is_denoiser = (subphase == "denoiser" || subphase == "upscaling");
  const int step_marker =
      is_denoiser ? completed
                  : (total > 0 ? static_cast<int>(10LL * completed / total) : 0);
  const bool should_log = state->profile || state->logged_phase != phase ||
                          step_marker > state->logged_bucket;
  if (should_log) {
    const auto now = std::chrono::steady_clock::now();
    std::string step_suffix;
    if (is_denoiser) {
      if (completed > 0 && state->has_last_step_time) {
        const double step_sec =
            std::chrono::duration<double>(now - state->last_step_time).count();
        step_suffix = " | step " + FormatDuration(step_sec);
        if (step_sec < 2.0) {
          step_suffix += " [cached]";
        }
      }
      state->last_step_time = now;
      state->has_last_step_time = true;
    }
    state->logged_phase = std::string(phase);
    state->logged_bucket = step_marker;
    const double elapsed_sec =
        std::chrono::duration<double>(now - state->start_time).count();
    const double done_pct = state->progress_frac * 100.0;
    const double rem_pct = std::max(0.0, 100.0 - done_pct);
    const std::string eta_str =
        (state->progress_frac >= 0.015 && elapsed_sec >= 0.5)
            ? FormatDuration(elapsed_sec * (1.0 - state->progress_frac) /
                             state->progress_frac)
            : "--";
    std::cerr << "h3: ";
    if (multi_seg) {
      std::cerr << "seg " << seg_index << '/' << seg_count << ' ';
    }
    std::cerr << subphase << ' ' << completed << '/' << total << " | done "
              << FormatPercent1(done_pct) << " | rem "
              << FormatPercent1(rem_pct) << " | elapsed "
              << FormatDuration(elapsed_sec) << " | eta " << eta_str
              << step_suffix << '\n';
  }
}

}  // namespace

std::filesystem::path DefaultH3SourceManifest() {
  std::filesystem::path build_path = GUFO_H3_SOURCE_MANIFEST;
  std::error_code error;
  if (std::filesystem::is_regular_file(build_path, error)) {
    return build_path;
  }
  return GUFO_H3_INSTALLED_SOURCE_MANIFEST;
}

void PrintVideoHelp(std::string_view program_name) {
  VideoCliOptions options;
  VideoOverrides overrides;
  ArgParser parser(
      std::string(program_name) + " video",
      "Generate MiniMax H3 text-to-video on a Strix Halo gfx1151 GPU.\n"
      "Supply a model directory and a positional text prompt. Canvas, frame,\n"
      "and denoising defaults come from the selected preset.");
  RegisterVideoOptions(parser, options, overrides);
  parser.PrintHelp();
}

std::optional<VideoCliOptions> ParseVideoOptions(
    std::span<const char* const> args, std::string* error) {
  // The video subcommand resolves presets and validation through the model
  // provider registry; like every other entry point it must register the
  // built-in extensions first. Registration is idempotent per provider id.
  static std::once_flag extensions_once;
  std::call_once(extensions_once, [] {
    ext::Registry registry;
    ext::RegisterBuiltExtensions(registry);
  });
  VideoCliOptions options;
  options.request.seed = 42;
  options.request.source_manifest = DefaultH3SourceManifest();
  VideoOverrides overrides;
  ArgParser parser("gufo video");
  RegisterVideoOptions(parser, options, overrides);
  if (!parser.Parse(args, error) || parser.IsHelpRequested()) {
    return std::nullopt;
  }
  auto parameters = ResolveGenerationPreset(options.request.model_root.string(),
                                            overrides.preset, error);
  if (!parameters)
    return std::nullopt;
  auto& p = *parameters;
  p.internal_width = overrides.width.value_or(p.internal_width);
  p.internal_height = overrides.height.value_or(p.internal_height);
  p.output_width = overrides.output_width.value_or(p.output_width);
  p.output_height = overrides.output_height.value_or(p.output_height);
  p.frames = overrides.frames.value_or(p.frames);
  p.evaluations = overrides.steps.value_or(p.evaluations);
  p.active_blocks = overrides.blocks.value_or(p.active_blocks);
  p.reuse_interval = overrides.reuse.value_or(p.reuse_interval);
  if (overrides.kernel != "row-parallel" && overrides.kernel != "scalar") {
    SetError(error, "--attention-kernel must be row-parallel or scalar");
    return std::nullopt;
  }
  p.row_parallel_attention = overrides.kernel == "row-parallel";
  if (overrides.cfg_scale)
    p.cfg_scale = *overrides.cfg_scale;
  p.vae_fp32 = overrides.vae_fp32;
  if (overrides.ref_token_upscale)
    p.ref_token_upscale = *overrides.ref_token_upscale;
  if (overrides.ref_min_long_edge)
    p.ref_min_long_edge = *overrides.ref_min_long_edge;
  if (overrides.ref_max_vision_tokens)
    p.ref_max_vision_tokens = *overrides.ref_max_vision_tokens;
  p.disable_teacache = overrides.disable_teacache;
  p.dense_attention = overrides.dense_attention;
  if (overrides.hf_detail_boost)
    p.hf_detail_boost = *overrides.hf_detail_boost;
  if (overrides.hf_detail_start_ratio)
    p.hf_detail_start_ratio = *overrides.hf_detail_start_ratio;
  p.face_refine = overrides.face_refine;
  if (overrides.face_refine_denoise)
    p.face_refine_denoise = *overrides.face_refine_denoise;
  if (overrides.face_refine_steps)
    p.face_refine_steps = *overrides.face_refine_steps;
  if (overrides.face_refine_size)
    p.face_refine_size = *overrides.face_refine_size;
  if (overrides.no_audio)
    p.decode_audio = false;
  if (overrides.no_mux)
    p.mux = false;
  if (overrides.no_s3_corrector || options.request.s3_corrector_path.empty())
    p.s3_corrector = false;
  if (overrides.selected_frames) {
    auto frames =
        ParseSelectedFrames(*overrides.selected_frames, p.frames, error);
    if (!frames)
      return std::nullopt;
    p.selected_frames = std::move(*frames);
  }
  options.request.parameters = std::move(p);
  const bool has_standalone_input =
      !options.request.decode_latents_directory.empty() ||
      !options.request.input_video_path.empty();
  if (options.request.prompt.empty() && has_standalone_input) {
    options.request.prompt = " ";
  }
  if (options.request.model_root.empty() || options.request.prompt.empty()) {
    SetError(error, "MiniMax H3 video requires --model and a prompt");
    return std::nullopt;
  }
  if (!options.request.parameters.mux &&
      options.request.frames_directory.empty()) {
    SetError(error, "--no-mux requires --frames-dir");
    return std::nullopt;
  }
  if (!options.request.parameters.decode_audio &&
      options.request.parameters.mux) {
    SetError(error, "--no-audio requires --no-mux");
    return std::nullopt;
  }
  if (options.request.parameters.mux && options.request.output_path.empty()) {
    SetError(error, "the selected H3 preset requires --output");
    return std::nullopt;
  }
  if (!ValidateGenerationParameters(options.request.model_root.string(),
                                    options.request.parameters, error)) {
    return std::nullopt;
  }
  const std::filesystem::path report_base =
      options.request.parameters.mux ? options.request.output_path
                                     : options.request.frames_directory;
  if (options.parameters_path.empty()) {
    options.parameters_path = report_base.string() + ".parameters.json";
  }
  if (options.telemetry_path.empty()) {
    options.telemetry_path = report_base.string() + ".telemetry.json";
  }
  return options;
}

int RunVideo(std::span<const char* const> args) {
  std::string error;
  auto options = ParseVideoOptions(args, &error);
  if (!options.has_value()) {
    if (error.empty()) {
      PrintVideoHelp("gufo");
      return 0;
    }
    std::cerr << "Error: " << error << '\n';
    PrintVideoHelp("gufo");
    return 2;
  }
  if (!WriteAtomic(
          options->parameters_path,
          GenerationParametersJson(
              options->request.model_root.string(), options->request.parameters,
              options->request.seed, PromptSha256(options->request.prompt)),
          &error)) {
    std::cerr << "Error: " << error << '\n';
    return 1;
  }

  g_cancel_requested = 0;
  std::optional<platform::ShutdownSignalGuard> interrupt_guard;
  try {
    interrupt_guard.emplace(HandleInterrupt);
  } catch (const std::system_error&) {
  }
  std::atomic<bool> cancellation{false};
  std::jthread interrupt_watcher([&cancellation](const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      if (g_cancel_requested != 0) {
        cancellation.store(true, std::memory_order_relaxed);
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });
  CliProgress progress{&cancellation, options->profile};
  ext::VideoTelemetry telemetry;
  const auto* provider =
      SelectVideoProvider(options->request.model_root.string(), &error);
  if (!provider || !provider->create) {
    std::cerr << "Error: "
              << (error.empty() ? "video provider not registered" : error)
              << '\n';
    return 1;
  }
  auto runner = provider->create(options->request.model_root.string(), &error);
  if (!runner) {
    std::cerr << "Error: " << error << '\n';
    return 1;
  }
  const bool generated = runner->Generate(
      options->request,
      [&] { return cancellation.load(std::memory_order_relaxed); },
      PrintProgress, &progress, &telemetry, &error);
  interrupt_watcher.request_stop();
  interrupt_watcher.join();
  interrupt_guard.reset();
  if (!generated) {
    std::cerr << "Error: " << error << '\n';
    return cancellation.load(std::memory_order_relaxed) ? 130 : 1;
  }
  const std::string report =
      GenerationTelemetryJson(options->request.model_root.string(), telemetry);
  if (!WriteAtomic(options->telemetry_path, report, &error)) {
    std::cerr << "Error: " << error << '\n';
    return 1;
  }
  if (options->profile) {
    std::cerr << report;
  }
  return 0;
}

}  // namespace gufo::cli
