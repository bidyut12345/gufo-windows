#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <gufo/ext/generated/minimax_h3_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/video.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "src/models/minimax_h3/generation.hpp"
#include "src/models/minimax_h3/long_video.hpp"
#include "src/models/minimax_h3/probe.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/runtime.hpp"

namespace gufo::models::minimax_h3 {

class MinimaxH3RunnerImpl : public gufo::ext::VideoRunner {
public:
  explicit MinimaxH3RunnerImpl(std::filesystem::path model_root)
      : model_root_(std::move(model_root)) {}

  bool Generate(const gufo::ext::VideoRequest& request,
                const gufo::ext::CancellationCheck& is_cancelled,
                gufo::ext::VideoProgress progress, void* progress_opaque,
                gufo::ext::VideoTelemetry* telemetry,
                std::string* error) override {
#if defined(ENGINE_ENABLE_HIP)
    gufo::minimax_h3::GenerationRequest req{
        .model_root =
            request.model_root.empty() ? model_root_ : request.model_root,
        .source_manifest = request.source_manifest,
        .output_path = request.output_path,
        .frames_directory = request.frames_directory,
        .latents_directory = request.latents_directory,
        .prompt = request.prompt,
        .negative_prompt = request.negative_prompt,
        .seed = request.seed,
        .parameters =
            {
                .preset = request.parameters.preset,
                .internal_width = request.parameters.internal_width,
                .internal_height = request.parameters.internal_height,
                .output_width = request.parameters.output_width,
                .output_height = request.parameters.output_height,
                .frames = request.parameters.frames,
                .evaluations = request.parameters.evaluations,
                .active_blocks = request.parameters.active_blocks,
                .reuse_interval = request.parameters.reuse_interval,
                .row_parallel_attention =
                    request.parameters.row_parallel_attention,
                .decode_audio = request.parameters.decode_audio,
                .mux = request.parameters.mux,
                .cfg_scale = request.parameters.cfg_scale,
                .vae_fp32 = request.parameters.vae_fp32,
                .ref_token_upscale = request.parameters.ref_token_upscale,
                .ref_min_long_edge = request.parameters.ref_min_long_edge,
                .ref_max_vision_tokens =
                    request.parameters.ref_max_vision_tokens,
                .disable_teacache = request.parameters.disable_teacache,
                .dense_attention = request.parameters.dense_attention,
                .hf_detail_boost = request.parameters.hf_detail_boost,
                .hf_detail_start_ratio =
                    request.parameters.hf_detail_start_ratio,
                .face_refine = request.parameters.face_refine,
                .face_refine_denoise = request.parameters.face_refine_denoise,
                .face_refine_steps = request.parameters.face_refine_steps,
                .face_refine_size = request.parameters.face_refine_size,
                .selected_frames = request.parameters.selected_frames,
                .s3_corrector = request.parameters.s3_corrector,
            },
        .first_frame_path = request.first_frame_path,
        .last_frame_path = request.last_frame_path,
        .reference_images = request.reference_images,
        .reference_videos = request.reference_videos,
        .reference_audios = request.reference_audios,
        .lock_canvas_to_preset = request.lock_canvas_to_preset,
        .checkpoint_directory = request.checkpoint_directory,
        .resume_from_checkpoint = request.resume_from_checkpoint,
        .input_video_path = request.input_video_path,
        .decode_latents_directory = request.decode_latents_directory,
        .face_detector_model = request.face_detector_model,
        .face_embedder_model = request.face_embedder_model,
        .s3_corrector_path = request.s3_corrector_path,
    };
    req.loras.reserve(request.loras.size());
    for (const auto& lora : request.loras) {
      req.loras.push_back({
          .name = lora.name,
          .path = lora.path,
          .scale = lora.scale,
      });
    }
    gufo::minimax_h3::CancellationToken token;
    std::jthread watcher;
    if (is_cancelled) {
      watcher =
          std::jthread([&token, &is_cancelled](const std::stop_token& stop) {
            while (!stop.stop_requested()) {
              if (is_cancelled()) {
                token.Cancel();
                break;
              }
              std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
          });
    }
    gufo::minimax_h3::GenerationTelemetry internal_telem;
    const bool ok = gufo::minimax_h3::GenerateTextVideo(
        req, &token,
        reinterpret_cast<gufo::minimax_h3::GenerationProgress>(progress),
        progress_opaque, &internal_telem, error);
    if (is_cancelled) {
      watcher.request_stop();
      if (watcher.joinable()) {
        watcher.join();
      }
    }
    if (telemetry != nullptr) {
      telemetry->inventory_ms = internal_telem.inventory_ms;
      telemetry->tokenizer_ms = internal_telem.tokenizer_ms;
      telemetry->prompt_ms = internal_telem.prompt_ms;
      telemetry->denoise_ms = internal_telem.denoiser_ms;
      telemetry->video_vae_ms = internal_telem.video_vae_ms;
      telemetry->first_preview_ms = internal_telem.first_preview_ms;
      telemetry->audio_vae_ms = internal_telem.audio_vae_ms;
      telemetry->media_ms = internal_telem.media_ms;
      telemetry->total_ms = internal_telem.total_ms;
      telemetry->prompt_tokens = internal_telem.prompt_tokens;
      telemetry->extra_json =
          gufo::minimax_h3::GenerationTelemetryJson(internal_telem);
    }
    return ok;
#else
    (void)request;
    (void)is_cancelled;
    (void)progress;
    (void)progress_opaque;
    (void)telemetry;
    if (error != nullptr) {
      *error = "MiniMax H3 generation requires HIP support";
    }
    return false;
#endif
  }

  bool GenerateLongVideo(const gufo::ext::LongVideoRequest& request,
                         const gufo::ext::CancellationCheck& is_cancelled,
                         gufo::ext::VideoProgress progress,
                         void* progress_opaque,
                         gufo::ext::VideoTelemetry* telemetry,
                         std::string* error) override {
#if defined(ENGINE_ENABLE_HIP)
    gufo::minimax_h3::LongVideoRequest req{
        .model_root =
            request.model_root.empty() ? model_root_ : request.model_root,
        .source_manifest = request.source_manifest,
        .output_path = request.output_path,
        .negative_prompt = request.negative_prompt,
        .seed = request.seed,
        .parameters =
            {
                .preset = request.parameters.preset,
                .internal_width = request.parameters.internal_width,
                .internal_height = request.parameters.internal_height,
                .output_width = request.parameters.output_width,
                .output_height = request.parameters.output_height,
                .frames = request.parameters.frames,
                .evaluations = request.parameters.evaluations,
                .active_blocks = request.parameters.active_blocks,
                .reuse_interval = request.parameters.reuse_interval,
                .row_parallel_attention =
                    request.parameters.row_parallel_attention,
                .decode_audio = request.parameters.decode_audio,
                .mux = true,
                .cfg_scale = request.parameters.cfg_scale,
                .vae_fp32 = request.parameters.vae_fp32,
                .ref_token_upscale = request.parameters.ref_token_upscale,
                .ref_min_long_edge = request.parameters.ref_min_long_edge,
                .ref_max_vision_tokens =
                    request.parameters.ref_max_vision_tokens,
                .disable_teacache = request.parameters.disable_teacache,
                .dense_attention = request.parameters.dense_attention,
                .hf_detail_boost = request.parameters.hf_detail_boost,
                .hf_detail_start_ratio =
                    request.parameters.hf_detail_start_ratio,
                .face_refine = false,
                .s3_corrector = false,
            },
        .first_frame_path = request.first_frame_path,
        .last_frame_path = request.last_frame_path,
        .reference_images = request.reference_images,
        .reference_audios = request.reference_audios,
        .lock_canvas_to_preset = request.lock_canvas_to_preset,
        .checkpoint_directory = request.checkpoint_directory,
        .resume_from_checkpoint = request.resume_from_checkpoint,
        .audio_continuation = request.audio_continuation,
        .overlap_frames = request.overlap_frames,
        .ace_music =
            {
                .enabled = request.ace_music.enabled,
                .model_root = request.ace_music.model_root,
                .lyrics = request.ace_music.lyrics,
                .caption = request.ace_music.caption,
                .language = request.ace_music.language,
                .seed = request.ace_music.seed,
            },
        .driving_audio_path = request.driving_audio_path,
        .pin_driven_audio_clean = request.pin_driven_audio_clean,
    };
    req.loras.reserve(request.loras.size());
    for (const auto& lora : request.loras) {
      req.loras.push_back({
          .name = lora.name,
          .path = lora.path,
          .scale = lora.scale,
      });
    }
    req.segments.reserve(request.segments.size());
    for (const auto& seg : request.segments) {
      req.segments.push_back({
          .prompt = seg.prompt,
          .negative_prompt = seg.negative_prompt,
          .frames = seg.frames,
          .seed = seg.seed,
          .first_frame_path = seg.first_frame_path,
          .last_frame_path = seg.last_frame_path,
          .reference_images = seg.reference_images,
          .reference_audios = seg.reference_audios,
          .cut_transition = seg.cut_transition,
      });
    }
    gufo::minimax_h3::CancellationToken token;
    std::jthread watcher;
    if (is_cancelled) {
      watcher =
          std::jthread([&token, &is_cancelled](const std::stop_token& stop) {
            while (!stop.stop_requested()) {
              if (is_cancelled()) {
                token.Cancel();
                break;
              }
              std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
          });
    }
    gufo::minimax_h3::LongVideoTelemetry internal_telem;
    const bool ok = gufo::minimax_h3::GenerateLongVideo(
        req, &token,
        reinterpret_cast<gufo::minimax_h3::GenerationProgress>(progress),
        progress_opaque, &internal_telem, error);
    if (is_cancelled) {
      watcher.request_stop();
      if (watcher.joinable()) {
        watcher.join();
      }
    }
    if (telemetry != nullptr) {
      telemetry->inventory_ms = internal_telem.inventory_ms;
      telemetry->prompt_ms = internal_telem.prompt_batch_ms;
      telemetry->denoise_ms = internal_telem.denoiser_ms;
      telemetry->video_vae_ms = internal_telem.video_vae_ms;
      telemetry->audio_vae_ms = internal_telem.audio_vae_ms;
      telemetry->media_ms = internal_telem.media_ms;
      telemetry->total_ms = internal_telem.total_ms;
      std::size_t total_tok = 0;
      for (const auto& s : internal_telem.segments) {
        total_tok += s.prompt_tokens;
      }
      telemetry->prompt_tokens = total_tok;
      telemetry->extra_json =
          gufo::minimax_h3::LongVideoTelemetryJson(internal_telem);
    }
    return ok;
#else
    (void)request;
    (void)is_cancelled;
    (void)progress;
    (void)progress_opaque;
    (void)telemetry;
    if (error != nullptr) {
      *error = "MiniMax H3 long video generation requires HIP support";
    }
    return false;
#endif
  }

private:
  std::filesystem::path model_root_;
};

#if defined(ENGINE_ENABLE_HIP)
std::unique_ptr<ext::VideoRunner> CreateMinimaxH3Runner(
    const std::string& model_root, std::string*) {
  return std::make_unique<MinimaxH3RunnerImpl>(model_root);
}

bool AnalyzeMinimaxH3Frames(const ext::VideoAnalyzeRequest& request,
                            const ext::CancellationCheck& is_cancelled,
                            std::string* output_text, std::string* error) {
  auto inventory = gufo::minimax_h3::ModelInventory::Inspect(
      request.model_root, request.source_manifest, error);
  if (!inventory.has_value()) {
    return false;
  }
  gufo::minimax_h3::CancellationToken token;
  std::jthread watcher;
  if (is_cancelled) {
    watcher =
        std::jthread([&token, &is_cancelled](const std::stop_token& stop) {
          while (!stop.stop_requested()) {
            if (is_cancelled()) {
              token.Cancel();
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
          }
        });
  }
  const gufo::minimax_h3::VlmRequest vlm_req{
      .image_paths = request.image_paths,
      .prompt = request.prompt,
      .max_new_tokens = request.max_new_tokens,
  };
  const bool ok = gufo::minimax_h3::GenerateVlmText(*inventory, vlm_req, &token,
                                                    output_text, error);
  if (is_cancelled) {
    watcher.request_stop();
    if (watcher.joinable()) {
      watcher.join();
    }
  }
  return ok;
}
#endif

}  // namespace gufo::models::minimax_h3

void minimax_h3_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_minimax_h3::kProvider_minimax_h3);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::minimax_h3;
  registry.AddVideoProvider({
      .id = "minimax-h3",
      .probe = &ProbeMinimaxH3,
      .resolve = &ResolveMinimaxH3Artifacts,
      .create = &CreateMinimaxH3Runner,
      .resolve_preset = &ResolvePreset,
      .resolve_duration_frames = &ResolveDuration,
      .validate_parameters = &ValidateParameters,
      .parameters_json = &ParametersJson,
      .telemetry_json = &TelemetryJson,
      .analyze_frames = &AnalyzeMinimaxH3Frames,
  });
#endif
}
