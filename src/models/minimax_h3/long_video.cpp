#include "src/models/minimax_h3/long_video.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gufo/ext/platform/os_info.hpp>
#include <gufo/ext/tts.hpp>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <system_error>
#include <utility>

#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/media.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/sha256.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_vae.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

namespace gufo::minimax_h3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string EscapeJson(std::string_view value) {
  std::ostringstream output;
  for (const unsigned char byte : value) {
    switch (byte) {
      case '"':
        output << "\\\"";
        break;
      case '\\':
        output << "\\\\";
        break;
      case '\b':
        output << "\\b";
        break;
      case '\f':
        output << "\\f";
        break;
      case '\n':
        output << "\\n";
        break;
      case '\r':
        output << "\\r";
        break;
      case '\t':
        output << "\\t";
        break;
      default:
        if (byte < 0x20U) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<unsigned int>(byte) << std::dec;
        } else {
          output << static_cast<char>(byte);
        }
    }
  }
  return output.str();
}

int AudioLatentsForFrames(int video_frames) noexcept {
  return static_cast<int>(std::llround(static_cast<double>(video_frames) *
                                       kH3AudioLatentFramesPerSecond /
                                       kH3FramesPerSecond));
}

#if defined(ENGINE_ENABLE_HIP)
constexpr double kPi = 3.14159265358979323846;

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

std::string HashString(std::string_view text) {
  return Sha256(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(text.data()), text.size()));
}

std::string HashBytes(std::span<const std::uint8_t> bytes) {
  return Sha256(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size()));
}

using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::uint8_t QuantizeRgb(float source) {
  const float value =
      std::clamp(std::isfinite(source) ? source : 0.0F, 0.0F, 1.0F);
  const float scaled = value * 255.0F;
  const float lower = std::floor(scaled);
  const float fraction = scaled - lower;
  const bool round_up =
      fraction > 0.5F ||
      (fraction == 0.5F && static_cast<unsigned int>(lower) % 2U != 0U);
  return static_cast<std::uint8_t>(lower + (round_up ? 1.0F : 0.0F));
}

std::vector<std::uint8_t> ToRgb24(const VideoFrames& frames) {
  std::vector<std::uint8_t> result(frames.rgb.size());
  std::transform(frames.rgb.begin(), frames.rgb.end(), result.begin(),
                 [](float source) { return QuantizeRgb(source); });
  return result;
}

struct ProgressBridge {
  GenerationProgress callback{nullptr};
  void* opaque{nullptr};
  std::string phase;
};

void ForwardSubProgress(int completed, int total, void* opaque) {
  auto* bridge = static_cast<ProgressBridge*>(opaque);
  if (bridge != nullptr && bridge->callback != nullptr) {
    bridge->callback(bridge->phase, completed, total, bridge->opaque);
  }
}

void Report(GenerationProgress progress, void* opaque, std::string_view phase,
            int completed, int total) {
  if (progress != nullptr) {
    progress(phase, completed, total, opaque);
  }
}

bool LoadDitLorasForLongRequest(const LongVideoRequest& request,
                                const ModelInventory& inventory,
                                std::shared_ptr<DitLoras>* out,
                                std::string* error) {
  out->reset();
  if (request.loras.empty()) {
    return true;
  }
  auto dit_loras = std::make_shared<DitLoras>();
  const auto base_shape = [&](std::string_view name) -> std::vector<int> {
    const TensorDescriptor* desc = inventory.FindTensor(name);
    if (desc == nullptr) {
      return {};
    }
    std::vector<int> shape;
    shape.reserve(desc->shape.size());
    for (const std::uint64_t dim : desc->shape) {
      shape.push_back(static_cast<int>(dim));
    }
    return shape;
  };
  const auto dense_adaln_base_shape =
      [&](std::string_view name) -> std::vector<int> {
    std::vector<int> shape = base_shape(name);
    if (name.ends_with("adaln_proj.linear.weight") && shape.size() == 2U &&
        shape[1] != 2688) {
      shape[1] = 2688;
    }
    return shape;
  };
  for (const auto& req_lora : request.loras) {
    try {
      std::optional<LoadedAdapter> loaded;
      try {
        loaded = LoadMinimaxAdapter(req_lora.path, base_shape);
      } catch (const std::exception& exc) {
        const std::string_view msg(exc.what());
        if (inventory.has_adaln_curves() &&
            msg.find("adaln_proj") != std::string_view::npos &&
            msg.find("does not match base") != std::string_view::npos) {
          loaded = LoadMinimaxAdapter(req_lora.path, dense_adaln_base_shape);
        } else {
          throw;
        }
      }
      float effective_scale = req_lora.scale;
      if (loaded->hyperflow.has_value()) {
        if (dit_loras->hyperflow.has_value()) {
          SetError(error,
                   "failed to load MiniMax H3 LoRA '" + req_lora.name +
                       "': at most one HyperFlow LoRA can be active per "
                       "request");
          return false;
        }
        if (loaded->hyperflow->lora_rank > 0 &&
            loaded->hyperflow->lora_alpha > 0.0F) {
          effective_scale *= loaded->hyperflow->lora_alpha /
                             static_cast<float>(loaded->hyperflow->lora_rank);
        }
        dit_loras->hyperflow = loaded->hyperflow;
      }
      if (loaded->lora) {
        for (const auto& patch : loaded->lora->patches()) {
          dit_loras->terms[patch.target].push_back({&patch, effective_scale});
        }
        dit_loras->adapters.push_back(std::move(loaded->lora));
      }
      if (!loaded->lokr_patches.empty()) {
        const std::size_t base_idx = dit_loras->lokr_patches.size();
        for (auto& lp : loaded->lokr_patches) {
          dit_loras->lokr_patches.push_back(std::move(lp));
        }
        for (std::size_t idx = base_idx; idx < dit_loras->lokr_patches.size();
             ++idx) {
          const auto& lp = dit_loras->lokr_patches[idx];
          dit_loras->lokr_terms[lp.target].push_back({&lp, req_lora.scale});
        }
      }
    } catch (const std::exception& exc) {
      SetError(error, "failed to load MiniMax H3 LoRA '" + req_lora.name +
                          "': " + exc.what());
      return false;
    }
  }
  *out = std::move(dit_loras);
  return true;
}

// Appends channel-major stereo F32 PCM (`src_samples` per channel) to `dst`
// (maintained as two separate L/R vectors for O(1) append), applying an
// equal-power raised-cosine crossfade over `crossfade_samples` at the boundary.
void AppendStereoAudioWithCrossfade(std::vector<float>* dst_left,
                                    std::vector<float>* dst_right,
                                    std::span<const float> src_channel_major,
                                    int src_total_samples, int trim_samples,
                                    int keep_samples, int crossfade_samples) {
  if (keep_samples <= 0 || src_total_samples <= 0) {
    return;
  }
  const float* src_l = src_channel_major.data();
  const float* src_r = src_channel_major.data() + src_total_samples;
  const int safe_trim = std::clamp(trim_samples, 0, src_total_samples);
  const int available = src_total_samples - safe_trim;
  const int actual_keep = std::min(keep_samples, available);
  if (actual_keep <= 0) {
    return;
  }
  const int existing = static_cast<int>(dst_left->size());
  const int fade = std::min({crossfade_samples, existing, safe_trim});
  if (fade > 0) {
    const int dst_start = existing - fade;
    const int src_start = safe_trim - fade;
    for (int i = 0; i < fade; ++i) {
      const double t =
          fade > 1 ? static_cast<double>(i) / static_cast<double>(fade - 1)
                   : 1.0;
      const float w_old = static_cast<float>(std::cos(0.5 * kPi * t));
      const float w_new = static_cast<float>(std::sin(0.5 * kPi * t));
      (*dst_left)[static_cast<std::size_t>(dst_start + i)] =
          w_old * (*dst_left)[static_cast<std::size_t>(dst_start + i)] +
          w_new * src_l[src_start + i];
      (*dst_right)[static_cast<std::size_t>(dst_start + i)] =
          w_old * (*dst_right)[static_cast<std::size_t>(dst_start + i)] +
          w_new * src_r[src_start + i];
    }
  }
  dst_left->insert(dst_left->end(), src_l + safe_trim,
                   src_l + safe_trim + actual_keep);
  dst_right->insert(dst_right->end(), src_r + safe_trim,
                    src_r + safe_trim + actual_keep);
  // Zero-pad if the decoded waveform was slightly shorter than expected.
  if (actual_keep < keep_samples) {
    dst_left->resize(dst_left->size() + (keep_samples - actual_keep), 0.0F);
    dst_right->resize(dst_right->size() + (keep_samples - actual_keep), 0.0F);
  }
}

void FitStereoPcmLength(std::vector<float>* left, std::vector<float>* right,
                        int target_samples) {
  if (target_samples <= 0) {
    return;
  }
  const std::size_t target = static_cast<std::size_t>(target_samples);
  left->resize(target, 0.0F);
  right->resize(target, 0.0F);
}

// Extracts `[start_latent .. start_latent + count_latents)` from packed
// `[2, total_latents, 32]` audio rows into `[2, count_latents, 32]`.
std::vector<float> SlicePackedAudioRows(std::span<const float> all_rows,
                                        int total_latents, int start_latent,
                                        int count_latents) {
  std::vector<float> out(static_cast<std::size_t>(kH3AudioTracks) *
                             static_cast<std::size_t>(count_latents) *
                             kH3AudioLatentChannels,
                         0.0F);
  for (int track = 0; track < static_cast<int>(kH3AudioTracks); ++track) {
    for (int t = 0; t < count_latents; ++t) {
      const int src_t = start_latent + t;
      if (src_t < 0 || src_t >= total_latents) {
        continue;
      }
      const std::size_t src_off =
          (static_cast<std::size_t>(track) * total_latents + src_t) *
          kH3AudioLatentChannels;
      const std::size_t dst_off =
          (static_cast<std::size_t>(track) * count_latents + t) *
          kH3AudioLatentChannels;
      std::copy_n(all_rows.data() + src_off, kH3AudioLatentChannels,
                  out.data() + dst_off);
    }
  }
  return out;
}

bool SynthesizeAceMusicMaster(const LongVideoAceMusicSpec& spec,
                              double duration_seconds,
                              const CancellationToken* cancellation,
                              DecodedReferenceAudio* out_master_48k,
                              std::string* error) {
  if (out_master_48k == nullptr || !spec.enabled) {
    SetError(error, "invalid ACE-Music synthesis arguments");
    return false;
  }
  if (spec.model_root.empty()) {
    SetError(error,
             "ACE-Music audio replacement requires a configured "
             "--music-model directory");
    return false;
  }
  const ext::TtsProvider* provider = ext::FindTtsProvider("ace-music-v1-flash");
  if (provider == nullptr || provider->create == nullptr) {
    SetError(error,
             "ACE-Music V1 Flash provider ('ace-music-v1-flash') is not "
             "registered in this build");
    return false;
  }
  if (provider->resolve != nullptr &&
      !provider->resolve(spec.model_root.string(), error)) {
    return false;
  }

  // Scoped so ACE-Music runner and all its GPU allocations are destroyed
  // before MiniMax H3 allocates its weights on the GPU.
  ext::SynthesisResult synth_res;
  {
    auto runner = provider->create(spec.model_root.string(), 4096U, error);
    if (runner == nullptr) {
      if (error != nullptr && error->empty()) {
        SetError(error, "failed to create ACE-Music V1 Flash runner");
      }
      return false;
    }
    ext::SynthesisRequest req;
    req.text = spec.lyrics.empty() ? "[Instrumental]" : spec.lyrics;
    req.instruct =
        spec.caption.empty() ? "melodic expressive music" : spec.caption;
    req.language = spec.language.empty() ? "auto" : spec.language;
    // ACE-Music interprets max_new_tokens in [125, 15000] (excluding 3000)
    // as exact 25 Hz frame duration (5s .. 600s).
    std::size_t target_tokens = static_cast<std::size_t>(std::ceil(
        std::clamp(duration_seconds, 5.0, kH3LongVideoMaxSeconds) * 25.0));
    target_tokens = std::clamp<std::size_t>(target_tokens, 125U, 15000U);
    if (target_tokens == 3000U) {
      target_tokens = 3001U;
    }
    req.max_new_tokens = target_tokens;
    req.sampling.seed = spec.seed;
    const auto is_cancelled = [cancellation]() {
      return IsCancelled(cancellation);
    };
    if (!runner->Synthesize(req, is_cancelled, &synth_res, error)) {
      return false;
    }
  }

  if (synth_res.sample_rate == 0 || synth_res.sample_count == 0) {
    SetError(error, "ACE-Music synthesis returned empty audio");
    return false;
  }
  out_master_48k->sample_rate = static_cast<int>(synth_res.sample_rate);
  out_master_48k->channels = 2;
  out_master_48k->samples = static_cast<int>(synth_res.sample_count);
  out_master_48k->pcm.resize(synth_res.sample_count * 2U);
  if (synth_res.stereo_samples.size() == synth_res.sample_count * 2U) {
    for (std::size_t s = 0; s < synth_res.sample_count; ++s) {
      out_master_48k->pcm[s] = synth_res.stereo_samples[s * 2U];
      out_master_48k->pcm[synth_res.sample_count + s] =
          synth_res.stereo_samples[s * 2U + 1U];
    }
  } else {
    for (std::size_t s = 0; s < synth_res.sample_count; ++s) {
      const float v = synth_res.samples[s];
      out_master_48k->pcm[s] = v;
      out_master_48k->pcm[synth_res.sample_count + s] = v;
    }
  }
  return true;
}

bool WriteBinaryBlob(const std::filesystem::path& path, const void* data,
                     std::size_t bytes, std::string* error) {
  std::error_code ec;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    SetError(error, "cannot open staging file " + path.string());
    return false;
  }
  if (bytes > 0) {
    out.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(bytes));
  }
  if (!out) {
    SetError(error, "cannot write staging file " + path.string());
    return false;
  }
  return true;
}

bool ReadBinaryBlob(const std::filesystem::path& path, void* data,
                    std::size_t bytes) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    return false;
  }
  if (bytes == 0) {
    return true;
  }
  in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(bytes));
  return static_cast<bool>(in) &&
         static_cast<std::size_t>(in.gcount()) == bytes;
}

#endif

}  // namespace

bool ValidateLongVideoRequest(const LongVideoRequest& request,
                              std::string* error) {
  if (request.segments.empty()) {
    SetError(error, "MiniMax H3 long video requires at least one segment");
    return false;
  }
  if (request.segments.size() > kH3LongVideoMaxSegments) {
    SetError(error, "MiniMax H3 long video accepts at most " +
                        std::to_string(kH3LongVideoMaxSegments) + " segments");
    return false;
  }
  if (request.overlap_frames != 0 && request.overlap_frames != 17 &&
      request.overlap_frames != 34) {
    SetError(error,
             "MiniMax H3 long video overlap_frames must be 0, 17, or 34");
    return false;
  }
  if (request.ace_music.enabled && !request.driving_audio_path.empty()) {
    SetError(error,
             "MiniMax H3 long video cannot enable both ACE-Music synthesis and "
             "an external driving_audio file");
    return false;
  }
  if (request.reference_images.size() > 9U) {
    SetError(error,
             "MiniMax H3 long video accepts at most 9 shared reference images");
    return false;
  }
  if (request.reference_audios.size() > 3U) {
    SetError(error,
             "MiniMax H3 long video accepts at most 3 shared reference audios");
    return false;
  }
  const bool dev_preset = request.parameters.preset == "development-256";
  for (std::size_t i = 0; i < request.segments.size(); ++i) {
    const LongVideoSegmentSpec& seg = request.segments[i];
    if (seg.prompt.empty()) {
      SetError(error, "MiniMax H3 long video segment " + std::to_string(i) +
                          " prompt must be non-empty");
      return false;
    }
    if (seg.frames < 5 || seg.frames > kH3MaximumFrames ||
        (seg.frames - 5) % 17 != 0) {
      SetError(error, "MiniMax H3 long video segment " + std::to_string(i) +
                          " frame count must be aligned (17n+5) in 5..345");
      return false;
    }
    if (!dev_preset && seg.frames < 124 && seg.frames != 22) {
      SetError(error, "MiniMax H3 long video segment " + std::to_string(i) +
                          " must be 1 s (22 frames) or 5..14.375 s");
      return false;
    }
    const std::size_t total_imgs =
        request.reference_images.size() + seg.reference_images.size();
    const std::size_t total_auds =
        request.reference_audios.size() + seg.reference_audios.size();
    if (total_imgs > 9U) {
      SetError(error, "MiniMax H3 long video segment " + std::to_string(i) +
                          " exceeds 9 combined reference images");
      return false;
    }
    if (total_auds > 3U) {
      SetError(error, "MiniMax H3 long video segment " + std::to_string(i) +
                          " exceeds 3 combined reference audios");
      return false;
    }
    if (total_imgs + total_auds > 12U) {
      SetError(error, "MiniMax H3 long video segment " + std::to_string(i) +
                          " exceeds 12 total combined references");
      return false;
    }
  }
  // Check base parameters (using first segment's frame count for geometry).
  GenerationParameters check_params = request.parameters;
  check_params.frames = request.segments.front().frames;
  check_params.s3_corrector = false;
  if (!ValidateGenerationParameters(check_params, error)) {
    return false;
  }
  return PlanLongVideoSegments(request, error).has_value();
}

std::optional<std::vector<PlannedLongVideoSegment>> PlanLongVideoSegments(
    const LongVideoRequest& request, std::string* error) {
  if (request.segments.empty()) {
    SetError(error, "MiniMax H3 long video requires at least one segment");
    return std::nullopt;
  }
  const bool external_audio_drive =
      request.ace_music.enabled || !request.driving_audio_path.empty();
  std::vector<PlannedLongVideoSegment> plan;
  plan.reserve(request.segments.size());

  int output_cursor = 0;
  for (std::size_t i = 0; i < request.segments.size(); ++i) {
    const LongVideoSegmentSpec& seg = request.segments[i];
    if (seg.frames < 5 || seg.frames > kH3MaximumFrames ||
        (seg.frames - 5) % 17 != 0) {
      SetError(error,
               "invalid aligned frame count for segment " + std::to_string(i));
      return std::nullopt;
    }
    const bool chain_prev =
        (i > 0U) && !seg.cut_transition && seg.first_frame_path.empty();
    const bool explicit_first = (i > 0U) && !seg.first_frame_path.empty();
    int ov = 0;
    int v_ov = 0;
    int trim_frames = 0;
    int gen_frames = seg.frames;
    int out_frames = seg.frames;
    int a_ov = 0;
    if (i > 0U && !explicit_first) {
      const int prev_gen = plan.back().generate_frames;
      if (chain_prev) {
        ov = request.overlap_frames;
        // Phase-aligned video latent prefix (5M + 2 latents = 17M + 5 frames)
        // must be strictly shorter than the previous segment.
        while (ov > 0 && ov + 5 >= prev_gen) {
          ov -= 17;
        }
        if (ov < 0) {
          ov = 0;
        }
        if (ov > 0) {
          v_ov = (ov / 17) * 5 + 2;
          trim_frames = ov + 5;
          gen_frames = (seg.frames + ov <= kH3MaximumFrames) ? (seg.frames + ov)
                                                             : kH3MaximumFrames;
          out_frames = gen_frames - trim_frames;
          if (!external_audio_drive && request.audio_continuation) {
            a_ov = AudioLatentsForFrames(trim_frames);
          }
        } else {
          // overlap_frames == 0 fallback: anchor exact last frame of seg k-1
          // and trim the duplicate frame 0 from seg k.
          trim_frames = 1;
          gen_frames = seg.frames;
          out_frames = seg.frames - 1;
        }
      } else if (!external_audio_drive && request.audio_continuation &&
                 request.overlap_frames > 0) {
        // cut_transition == true: no video latent clamp, keep audio-only
        // continuation overlap.
        ov = request.overlap_frames;
        while (ov > 0 && ov >= prev_gen) {
          ov -= 17;
        }
        if (ov < 0) {
          ov = 0;
        }
        if (ov > 0) {
          trim_frames = ov;
          gen_frames = (seg.frames + ov <= kH3MaximumFrames) ? (seg.frames + ov)
                                                             : kH3MaximumFrames;
          out_frames = gen_frames - trim_frames;
          a_ov = AudioLatentsForFrames(ov);
        }
      }
    }
    if (out_frames < 5) {
      SetError(error, "segment " + std::to_string(i) +
                          " output frame count after overlap is too small");
      return std::nullopt;
    }
    if (output_cursor + out_frames > kH3LongVideoMaxFrames) {
      SetError(error,
               "MiniMax H3 long video total duration exceeds the 10-minute "
               "(14400 frames) limit");
      return std::nullopt;
    }
    const int gen_start_frame = output_cursor - trim_frames;
    PlannedLongVideoSegment entry;
    entry.index = i;
    entry.output_frames = out_frames;
    entry.generate_frames = gen_frames;
    entry.overlap_frames = ov;
    entry.video_overlap_latents = v_ov;
    entry.trim_leading_frames = trim_frames;
    entry.output_start_frame = output_cursor;
    entry.audio_gen_latents = AudioLatentsForFrames(gen_frames);
    entry.audio_overlap_latents = a_ov;
    entry.audio_start_latent =
        gen_start_frame > 0 ? AudioLatentsForFrames(gen_start_frame) : 0;
    entry.chain_from_previous = chain_prev;
    plan.push_back(entry);
    output_cursor += out_frames;
  }
  return plan;
}

std::uint64_t ResolveLongVideoSegmentSeed(const LongVideoRequest& request,
                                          std::size_t segment_index) noexcept {
  if (segment_index >= request.segments.size()) {
    return request.seed + static_cast<std::uint64_t>(segment_index);
  }
  const LongVideoSegmentSpec& seg = request.segments[segment_index];
  if (!seg.seed.has_value()) {
    return request.seed + static_cast<std::uint64_t>(segment_index);
  }
  if (request.segments.size() > 1U) {
    // Guard against clients repeating the same explicit seed on every segment
    // (e.g. copying the shared base seed 42 into each segment). Identical
    // seeds across same-length chained segments produce identical initial
    // noise streams and can lock segments 3+ into a repeating starting frame.
    const std::uint64_t repeated = *seg.seed;
    bool all_same_or_base = true;
    std::size_t explicit_count = 0;
    for (const LongVideoSegmentSpec& other : request.segments) {
      if (other.seed.has_value()) {
        ++explicit_count;
        if (*other.seed != repeated) {
          all_same_or_base = false;
          break;
        }
      } else if (repeated != request.seed) {
        all_same_or_base = false;
        break;
      }
    }
    if (all_same_or_base && explicit_count > 1U) {
      return repeated + static_cast<std::uint64_t>(segment_index);
    }
  }
  return *seg.seed;
}

bool GenerateLongVideo(const LongVideoRequest& request,
                       const CancellationToken* cancellation,
                       GenerationProgress progress, void* progress_opaque,
                       LongVideoTelemetry* telemetry, std::string* error) {
  if (telemetry != nullptr) {
    *telemetry = {};
  }
#if !defined(ENGINE_ENABLE_HIP)
  (void)request;
  (void)cancellation;
  (void)progress;
  (void)progress_opaque;
  SetError(error,
           "MiniMax H3 long video generation requires a ROCm HIP-enabled "
           "build; no CPU inference fallback is provided");
  return false;
#else
  if (request.model_root.empty() || request.source_manifest.empty() ||
      request.output_path.empty() || IsCancelled(cancellation)) {
    SetError(error, "invalid MiniMax H3 long video request paths");
    return false;
  }
  if (!ValidateLongVideoRequest(request, error)) {
    return false;
  }
  auto plan_opt = PlanLongVideoSegments(request, error);
  if (!plan_opt.has_value()) {
    return false;
  }
  const std::vector<PlannedLongVideoSegment>& plan = *plan_opt;
  const std::size_t num_segments = plan.size();
  const int total_output_frames =
      plan.back().output_start_frame + plan.back().output_frames;
  const double total_duration_seconds =
      static_cast<double>(total_output_frames) / kH3FramesPerSecond;
  const bool use_ace_music = request.ace_music.enabled;
  const bool use_driving_audio = !request.driving_audio_path.empty();
  const bool external_audio_drive = use_ace_music || use_driving_audio;

  LongVideoTelemetry local;
  local.total_output_frames = total_output_frames;
  local.audio_continuation = request.audio_continuation;
  local.used_ace_music = use_ace_music;
  local.used_driving_audio = use_driving_audio;
  local.segments.resize(num_segments);

  const auto total_begin = Clock::now();

  // Check whether any Ref2VA references exist across shared or per-segment.
  bool any_ref2va =
      !request.reference_images.empty() || !request.reference_audios.empty();
  for (const LongVideoSegmentSpec& seg : request.segments) {
    if (!seg.reference_images.empty() || !seg.reference_audios.empty()) {
      any_ref2va = true;
      break;
    }
  }

  // Decode segment 0's first_frame (or shared first_frame) to resolve canvas.
  GenerationParameters base_params = request.parameters;
  base_params.s3_corrector = false;  // Explicitly disabled for long video.
  base_params.mux = true;
  base_params.selected_frames.clear();

  const std::filesystem::path seg0_first =
      !request.segments.front().first_frame_path.empty()
          ? request.segments.front().first_frame_path
          : request.first_frame_path;
  if (!seg0_first.empty() && !request.lock_canvas_to_preset && !any_ref2va) {
    core::Image anchor;
    if (!DecodeKeyframe(seg0_first, &anchor, error)) {
      return false;
    }
    auto resolved =
        ResolveKeyframeParameters(base_params, static_cast<int>(anchor.width),
                                  static_cast<int>(anchor.height), error);
    if (!resolved.has_value()) {
      return false;
    }
    base_params = std::move(*resolved);
  }
  local.internal_width = base_params.internal_width;
  local.internal_height = base_params.internal_height;
  local.output_width = base_params.output_width;
  local.output_height = base_params.output_height;

  // Stage 0: Generate ACE-Music master OR load external driving audio BEFORE
  // loading H3 weights onto the GPU so there is zero VRAM contention.
  DecodedReferenceAudio master_audio_48k;
  if (use_ace_music) {
    Report(progress, progress_opaque, "ace_music", 0, 1);
    const auto ace_begin = Clock::now();
    if (!SynthesizeAceMusicMaster(request.ace_music, total_duration_seconds,
                                  cancellation, &master_audio_48k, error)) {
      return false;
    }
    local.ace_music_ms = Milliseconds(ace_begin, Clock::now());
    Report(progress, progress_opaque, "ace_music", 1, 1);
  } else if (use_driving_audio) {
    Report(progress, progress_opaque, "driving_audio", 0, 1);
    if (!DecodeAudioFileAtRate(request.driving_audio_path, 48000,
                               total_duration_seconds + 1.0, &master_audio_48k,
                               error)) {
      return false;
    }
    Report(progress, progress_opaque, "driving_audio", 1, 1);
  }

  // Fit 48 kHz master audio to the exact target video duration.
  if (external_audio_drive) {
    const int target_48k_samples = static_cast<int>(
        std::llround(total_duration_seconds * master_audio_48k.sample_rate));
    std::vector<float> left(
        master_audio_48k.pcm.begin(),
        master_audio_48k.pcm.begin() + master_audio_48k.samples);
    std::vector<float> right(
        master_audio_48k.pcm.begin() + master_audio_48k.samples,
        master_audio_48k.pcm.end());
    FitStereoPcmLength(&left, &right, target_48k_samples);
    master_audio_48k.samples = target_48k_samples;
    master_audio_48k.pcm.resize(static_cast<std::size_t>(target_48k_samples) *
                                2U);
    std::copy(left.begin(), left.end(), master_audio_48k.pcm.begin());
    std::copy(right.begin(), right.end(),
              master_audio_48k.pcm.begin() + target_48k_samples);
  }

  // Inspect H3 inventory.
  Report(progress, progress_opaque, "inventory", 0, 1);
  auto begin = Clock::now();
  auto inventory = ModelInventory::Inspect(request.model_root,
                                           request.source_manifest, error);
  local.inventory_ms = Milliseconds(begin, Clock::now());
  if (!inventory.has_value()) {
    return false;
  }
  if (any_ref2va && !inventory->is_ref2va()) {
    SetError(error,
             "MiniMax H3 reference images/audios require the Ref2VA model "
             "checkpoint");
    return false;
  }
  Report(progress, progress_opaque, "inventory", 1, 1);

  // Encode master driving audio (if active) into H3 40 Hz AudioVAE latents.
  std::vector<float> driven_audio_all_rows;
  int driven_audio_total_latents = 0;
  if (external_audio_drive) {
    if (!HasAudioVaeEncoderWeights(*inventory)) {
      SetError(error,
               "ACE-Music / driving-audio lip-sync requires AudioVAE encoder "
               "weights inside audio_vae/model.safetensors");
      return false;
    }
    Report(progress, progress_opaque, "audio_encode", 0, 1);
    const auto enc_begin = Clock::now();
    DecodedReferenceAudio audio_32k;
    if (!ResampleStereoPcm(master_audio_48k.pcm, master_audio_48k.samples,
                           master_audio_48k.sample_rate, kH3AudioVaeSampleRate,
                           &audio_32k, error)) {
      return false;
    }
    AudioWaveform wf32;
    wf32.channels = 2;
    wf32.sample_rate = kH3AudioVaeSampleRate;
    wf32.samples = audio_32k.samples;
    wf32.pcm = std::move(audio_32k.pcm);
    auto audio_encoder =
        AudioVaeEncoder::Create(*inventory, cancellation, nullptr, error);
    if (audio_encoder == nullptr) {
      return false;
    }
    constexpr int kAudioWindowLatents = 600;  // 15 seconds per chunk
    constexpr int kAudioContextLatents = 80;  // 2 seconds causal left context
    if (!audio_encoder->EncodeChunked(
            wf32, kAudioWindowLatents, kAudioContextLatents, cancellation,
            &driven_audio_all_rows, &driven_audio_total_latents, nullptr,
            error)) {
      return false;
    }
    audio_encoder.reset();
    local.audio_encode_ms = Milliseconds(enc_begin, Clock::now());
    Report(progress, progress_opaque, "audio_encode", 1, 1);
  }

  // Load LoRAs once if requested.
  std::shared_ptr<DitLoras> dit_loras;
  if (!LoadDitLorasForLongRequest(request, *inventory, &dit_loras, error)) {
    return false;
  }
  if (dit_loras != nullptr && dit_loras->hyperflow.has_value()) {
    base_params.evaluations = dit_loras->hyperflow->evaluations();
    base_params.reuse_interval = 1;
    base_params.disable_teacache = true;
  }

  // Helper caches for decoded static images and audio references across
  // segments so shared files are read/decoded/encoded only once.
  std::map<std::string, core::Image> decoded_image_cache;
  auto load_image_cached = [&](const std::filesystem::path& path,
                               const core::Image** out_img) -> bool {
    const std::string key = path.string();
    auto it = decoded_image_cache.find(key);
    if (it != decoded_image_cache.end()) {
      *out_img = &it->second;
      return true;
    }
    core::Image img;
    if (!DecodeKeyframe(path, &img, error)) {
      return false;
    }
    auto [ins, _] = decoded_image_cache.emplace(key, std::move(img));
    *out_img = &ins->second;
    return true;
  };

  std::map<std::string, DecodedReferenceAudio> decoded_audio_cache;
  auto load_audio_cached = [&](const std::filesystem::path& path,
                               const DecodedReferenceAudio** out_aud) -> bool {
    const std::string key = path.string();
    auto it = decoded_audio_cache.find(key);
    if (it != decoded_audio_cache.end()) {
      *out_aud = &it->second;
      return true;
    }
    constexpr double kMaxRefAudioSeconds = 15.0;
    DecodedReferenceAudio aud;
    if (!DecodeReferenceAudio(path, kMaxRefAudioSeconds, &aud, error)) {
      return false;
    }
    auto [ins, _] = decoded_audio_cache.emplace(key, std::move(aud));
    *out_aud = &ins->second;
    return true;
  };

  // Resolve per-segment static references & keyframes before batched prompt
  // encoding so all N segment prompts are encoded in ONE 50-layer Qwen3-VL
  // pass!
  struct ResolvedSegmentAssets {
    std::string effective_negative;
    std::vector<PreparedKeyframe> ref_images;
    std::vector<std::string> ref_image_keys;
    std::vector<const DecodedReferenceAudio*> ref_audios;
    std::vector<std::string> ref_audio_keys;
    std::optional<PreparedKeyframe> static_first_frame;
    std::optional<PreparedKeyframe> static_last_frame;
    bool has_ref2va{false};
  };
  std::vector<ResolvedSegmentAssets> seg_assets(num_segments);

  const std::string default_neg =
      !request.negative_prompt.empty()
          ? request.negative_prompt
          : std::string(
                "duplicate person, extra limbs, extra fingers, fused bodies, "
                "deformed anatomy, distorted face, waxy plastic skin");

  for (std::size_t k = 0; k < num_segments; ++k) {
    const LongVideoSegmentSpec& seg = request.segments[k];
    ResolvedSegmentAssets& assets = seg_assets[k];
    assets.effective_negative =
        !seg.negative_prompt.empty() ? seg.negative_prompt : default_neg;

    // 1. Merge shared + per-segment image references (separate from audio!).
    std::vector<std::filesystem::path> merged_img_paths =
        request.reference_images;
    merged_img_paths.insert(merged_img_paths.end(),
                            seg.reference_images.begin(),
                            seg.reference_images.end());
    if (!merged_img_paths.empty()) {
      assets.has_ref2va = true;
      std::vector<core::Image> decoded_refs;
      decoded_refs.reserve(merged_img_paths.size());
      for (const auto& p : merged_img_paths) {
        const core::Image* img = nullptr;
        if (!load_image_cached(p, &img)) {
          return false;
        }
        if (img->width > 4U * img->height || img->height > 4U * img->width) {
          SetError(error,
                   "MiniMax H3 reference image aspect ratio must be within "
                   "1:4 to 4:1");
          return false;
        }
        decoded_refs.push_back(*img);
      }
      const std::vector<ReferenceTargetSize> target_sizes =
          ComputeReferenceTargetSizes(
              decoded_refs, base_params.ref_token_upscale,
              base_params.ref_min_long_edge, base_params.ref_max_vision_tokens,
              base_params.internal_width, base_params.internal_height);
      assets.ref_images.resize(decoded_refs.size());
      assets.ref_image_keys.resize(decoded_refs.size());
      for (std::size_t i = 0; i < decoded_refs.size(); ++i) {
        if (!PrepareKeyframe(decoded_refs[i], target_sizes[i].width,
                             target_sizes[i].height, true,
                             &assets.ref_images[i], error)) {
          return false;
        }
        assets.ref_image_keys[i] = std::to_string(assets.ref_images[i].width) +
                                   "x" +
                                   std::to_string(assets.ref_images[i].height) +
                                   ":" + HashBytes(assets.ref_images[i].rgb);
      }
    }

    // 2. Merge shared + per-segment audio references (separate from images!).
    std::vector<std::filesystem::path> merged_aud_paths =
        request.reference_audios;
    merged_aud_paths.insert(merged_aud_paths.end(),
                            seg.reference_audios.begin(),
                            seg.reference_audios.end());
    for (const auto& p : merged_aud_paths) {
      assets.has_ref2va = true;
      const DecodedReferenceAudio* aud = nullptr;
      if (!load_audio_cached(p, &aud)) {
        return false;
      }
      assets.ref_audios.push_back(aud);
      assets.ref_audio_keys.push_back(p.string());
    }

    // 3. Static first/last keyframes for this segment.
    const std::filesystem::path first_path =
        !seg.first_frame_path.empty()
            ? seg.first_frame_path
            : (k == 0U ? request.first_frame_path : std::filesystem::path{});
    const std::filesystem::path last_path =
        !seg.last_frame_path.empty()
            ? seg.last_frame_path
            : (k + 1U == num_segments ? request.last_frame_path
                                      : std::filesystem::path{});
    const bool lock_fit = request.lock_canvas_to_preset || assets.has_ref2va;
    if (!first_path.empty()) {
      const core::Image* img = nullptr;
      if (!load_image_cached(first_path, &img)) {
        return false;
      }
      PreparedKeyframe kf;
      if (!PrepareKeyframe(*img, base_params.internal_width,
                           base_params.internal_height, lock_fit, &kf, error)) {
        return false;
      }
      assets.static_first_frame = std::move(kf);
    }
    if (!last_path.empty()) {
      const core::Image* img = nullptr;
      if (!load_image_cached(last_path, &img)) {
        return false;
      }
      const bool follower = lock_fit || assets.static_first_frame.has_value() ||
                            plan[k].chain_from_previous;
      PreparedKeyframe kf;
      if (!PrepareKeyframe(*img, base_params.internal_width,
                           base_params.internal_height, follower, &kf, error)) {
        return false;
      }
      assets.static_last_frame = std::move(kf);
    }
  }

  // Stage 1: Single-pass batched Qwen3-VL prompt encoding across ALL segments!
  // Every segment gets its own isolated PromptEmbedding (never reusing another
  // segment's prompt!), while all 50 Qwen3-VL layers stream from disk ONCE.
  Report(progress, progress_opaque, "prompt", 0, 1);
  begin = Clock::now();
  Tokenizer tokenizer;
  if (!Tokenizer::Load(request.model_root / inventory->variant_dir() /
                           "tokenizer/tokenizer.json",
                       &tokenizer, error)) {
    return false;
  }

  auto build_batch_item = [&](std::size_t seg_idx, std::string_view text,
                              PromptBatchItem* item) -> bool {
    const ResolvedSegmentAssets& assets = seg_assets[seg_idx];
    item->prompt = std::string(text);
    item->blocks.clear();
    item->visions.clear();
    std::vector<const PreparedKeyframe*> visual_kfs;
    for (const PreparedKeyframe& ref : assets.ref_images) {
      visual_kfs.push_back(&ref);
    }
    if (assets.static_first_frame.has_value()) {
      visual_kfs.push_back(&*assets.static_first_frame);
    }
    if (assets.static_last_frame.has_value()) {
      visual_kfs.push_back(&*assets.static_last_frame);
    }
    for (std::size_t i = 0; i < visual_kfs.size(); ++i) {
      KeyframeVision vision;
      if (!image_processor::BuildKeyframeVision(
              visual_kfs[i]->rgb, visual_kfs[i]->width, visual_kfs[i]->height,
              &vision, error)) {
        return false;
      }
      item->blocks.push_back(
          {.prefix_label = "<Picture " + std::to_string(i + 1U) + ">: ",
           .is_video = false,
           .grid_h = vision.grid_h,
           .grid_w = vision.grid_w});
      item->visions.push_back(std::move(vision));
    }
    for (std::size_t a = 0; a < assets.ref_audios.size(); ++a) {
      item->blocks.push_back(
          {.prefix_label = "<Audio " + std::to_string(a + 1U) + ">: ",
           .is_video = false,
           .is_audio = true});
    }
    return true;
  };

  std::vector<PromptBatchItem> batch_items;
  std::vector<std::size_t> pos_batch_index(num_segments, 0);
  std::vector<std::size_t> neg_batch_index(num_segments, 0);
  const bool use_cfg = base_params.cfg_scale > 1.0F;

  for (std::size_t k = 0; k < num_segments; ++k) {
    PromptBatchItem pos_item;
    if (!build_batch_item(k, request.segments[k].prompt, &pos_item)) {
      return false;
    }
    pos_batch_index[k] = batch_items.size();
    batch_items.push_back(std::move(pos_item));
  }
  if (use_cfg) {
    std::map<std::string, std::size_t> neg_dedup;
    for (std::size_t k = 0; k < num_segments; ++k) {
      std::ostringstream key_ss;
      key_ss << HashString(seg_assets[k].effective_negative);
      for (const std::string& ik : seg_assets[k].ref_image_keys) {
        key_ss << '|' << ik;
      }
      for (const std::string& ak : seg_assets[k].ref_audio_keys) {
        key_ss << "|A:" << ak;
      }
      if (seg_assets[k].static_first_frame.has_value()) {
        key_ss << "|F:" << HashBytes(seg_assets[k].static_first_frame->rgb);
      }
      if (seg_assets[k].static_last_frame.has_value()) {
        key_ss << "|L:" << HashBytes(seg_assets[k].static_last_frame->rgb);
      }
      const std::string neg_key = key_ss.str();
      auto it = neg_dedup.find(neg_key);
      if (it != neg_dedup.end()) {
        neg_batch_index[k] = it->second;
      } else {
        PromptBatchItem neg_item;
        if (!build_batch_item(k, seg_assets[k].effective_negative, &neg_item)) {
          return false;
        }
        const std::size_t idx = batch_items.size();
        neg_dedup.emplace(neg_key, idx);
        neg_batch_index[k] = idx;
        batch_items.push_back(std::move(neg_item));
      }
    }
  }

  std::vector<PromptEmbedding> batch_embeddings;
  PromptEncoderTelemetry prompt_tel{};
  if (!EncodePromptBatch(*inventory, tokenizer, batch_items, cancellation,
                         &batch_embeddings, &prompt_tel, error)) {
    return false;
  }
  local.prompt_batch_ms = Milliseconds(begin, Clock::now());
  for (std::size_t k = 0; k < num_segments; ++k) {
    const PromptEmbedding& emb = batch_embeddings[pos_batch_index[k]];
    local.segments[k].index = k;
    local.segments[k].prompt_sha256 = HashString(request.segments[k].prompt);
    local.segments[k].embedding_sha256 = Sha256(std::span<const unsigned char>(
        reinterpret_cast<const unsigned char*>(emb.values.data()),
        emb.values.size() * sizeof(std::uint16_t)));
    local.segments[k].prompt_tokens = emb.tokens;
    local.segments[k].output_frames = plan[k].output_frames;
    local.segments[k].generate_frames = plan[k].generate_frames;
  }
  Report(progress, progress_opaque, "prompt", 1, 1);

  // Stage 2: Pre-encode static VisualVAE reference images & AudioVAE reference
  // audios once (cached by content hash).
  std::map<std::string, std::vector<float>> vae_image_latent_cache;
  std::unique_ptr<VideoVaeEncoder> shared_vae_encoder;
  auto ensure_vae_encoder = [&]() -> VideoVaeEncoder* {
    if (shared_vae_encoder == nullptr) {
      shared_vae_encoder =
          VideoVaeEncoder::Create(*inventory, cancellation, nullptr, error);
    }
    return shared_vae_encoder.get();
  };
  auto encode_keyframe_cached = [&](PreparedKeyframe& kf) -> bool {
    const std::string key = std::to_string(kf.width) + "x" +
                            std::to_string(kf.height) + ":" + HashBytes(kf.rgb);
    auto it = vae_image_latent_cache.find(key);
    if (it != vae_image_latent_cache.end()) {
      kf.latent = it->second;
      return true;
    }
    VideoVaeEncoder* enc = ensure_vae_encoder();
    if (enc == nullptr) {
      return false;
    }
    if (!EncodeKeyframeLatent(*inventory, kf, cancellation, nullptr, error,
                              enc)) {
      return false;
    }
    vae_image_latent_cache.emplace(key, kf.latent);
    return true;
  };
  for (std::size_t k = 0; k < num_segments; ++k) {
    for (PreparedKeyframe& ref : seg_assets[k].ref_images) {
      if (!encode_keyframe_cached(ref)) {
        return false;
      }
    }
    if (seg_assets[k].static_first_frame.has_value() &&
        !encode_keyframe_cached(*seg_assets[k].static_first_frame)) {
      return false;
    }
    if (seg_assets[k].static_last_frame.has_value() &&
        !encode_keyframe_cached(*seg_assets[k].static_last_frame)) {
      return false;
    }
  }
  // Free static VisualVAE encoder before DiT loads; recreate only when needed
  // for a chained handoff frame.
  shared_vae_encoder.reset();

  struct EncodedRefAudio {
    std::vector<float> rows;
    int latent_frames{0};
  };
  std::map<std::string, EncodedRefAudio> vae_audio_ref_cache;
  {
    std::unique_ptr<AudioVaeEncoder> ref_audio_encoder;
    for (std::size_t k = 0; k < num_segments; ++k) {
      for (std::size_t a = 0; a < seg_assets[k].ref_audios.size(); ++a) {
        const std::string& key = seg_assets[k].ref_audio_keys[a];
        if (vae_audio_ref_cache.contains(key)) {
          continue;
        }
        if (ref_audio_encoder == nullptr) {
          ref_audio_encoder =
              AudioVaeEncoder::Create(*inventory, cancellation, nullptr, error);
          if (ref_audio_encoder == nullptr) {
            return false;
          }
        }
        const DecodedReferenceAudio& aud = *seg_assets[k].ref_audios[a];
        AudioWaveform wf;
        wf.channels = aud.channels;
        wf.samples = aud.samples;
        wf.sample_rate = aud.sample_rate;
        wf.pcm = aud.pcm;
        EncodedRefAudio encoded;
        if (!ref_audio_encoder->Encode(wf, cancellation, &encoded.rows,
                                       &encoded.latent_frames, nullptr,
                                       error)) {
          return false;
        }
        vae_audio_ref_cache.emplace(key, std::move(encoded));
      }
    }
  }

  // Compute global maximum row and latent capacities across all segments so
  // one resident 50-block DiT session is reused across segments even when
  // `generate_frames` differs (e.g. 124 -> 141).
  struct CapacityBucket {
    std::size_t max_rows{0};
    std::size_t max_cond_video_rows{0};
    std::size_t max_cond_audio_rows{0};
    std::size_t max_video_elements{0};
    std::size_t max_audio_elements{0};
  };
  CapacityBucket global_cap;
  for (std::size_t k = 0; k < num_segments; ++k) {
    const auto geom = ResolveGenerationGeometry(base_params.internal_width,
                                                base_params.internal_height,
                                                plan[k].generate_frames, error);
    if (!geom.has_value()) {
      return false;
    }
    const std::size_t frame_rows =
        static_cast<std::size_t>(geom->latent_height / 2) *
        static_cast<std::size_t>(geom->latent_width / 2);
    std::size_t cond_v_rows = 0;
    for (const PreparedKeyframe& ref : seg_assets[k].ref_images) {
      cond_v_rows +=
          static_cast<std::size_t>(ref.height / kH3VaeSpatialRatio / 2) *
          static_cast<std::size_t>(ref.width / kH3VaeSpatialRatio / 2);
    }
    if (seg_assets[k].static_first_frame.has_value()) {
      cond_v_rows += frame_rows;
    } else if (plan[k].chain_from_previous) {
      cond_v_rows +=
          static_cast<std::size_t>(std::max(1, plan[k].video_overlap_latents)) *
          frame_rows;
    }
    if (seg_assets[k].static_last_frame.has_value()) {
      cond_v_rows += frame_rows;
    }
    std::size_t cond_a_rows = 0;
    for (const std::string& ak : seg_assets[k].ref_audio_keys) {
      cond_a_rows +=
          static_cast<std::size_t>(vae_audio_ref_cache[ak].latent_frames) * 2U;
    }
    std::size_t max_text = batch_embeddings[pos_batch_index[k]].tokens;
    if (use_cfg) {
      max_text =
          std::max(max_text, batch_embeddings[neg_batch_index[k]].tokens);
    }
    const std::size_t target_rows =
        frame_rows *
            static_cast<std::size_t>(geom->temporal.video_latent_frames) +
        static_cast<std::size_t>(geom->temporal.audio_latent_frames) * 2U;
    const std::size_t v_elems =
        kH3VideoLatentChannels *
        static_cast<std::size_t>(geom->temporal.video_latent_frames) *
        static_cast<std::size_t>(geom->latent_height) *
        static_cast<std::size_t>(geom->latent_width);
    const std::size_t a_elems =
        kH3AudioLatentChannels * kH3AudioTracks *
        static_cast<std::size_t>(geom->temporal.audio_latent_frames);
    global_cap.max_cond_video_rows =
        std::max(global_cap.max_cond_video_rows, cond_v_rows);
    global_cap.max_cond_audio_rows =
        std::max(global_cap.max_cond_audio_rows, cond_a_rows);
    global_cap.max_rows =
        std::max(global_cap.max_rows,
                 max_text + cond_v_rows + cond_a_rows + target_rows);
    global_cap.max_video_elements =
        std::max(global_cap.max_video_elements, v_elems);
    global_cap.max_audio_elements =
        std::max(global_cap.max_audio_elements, a_elems);
  }

  // Staging directory for per-segment MP4s and resume handoff artifacts.
  const bool keep_checkpoint = !request.checkpoint_directory.empty();
  const std::filesystem::path work_dir =
      keep_checkpoint
          ? request.checkpoint_directory
          : (request.output_path.parent_path() /
             (".gufo-long-" + std::to_string(platform::ProcessId()) + "-" +
              HashString(request.output_path.string()).substr(0, 8)));
  std::error_code fs_err;
  std::filesystem::create_directories(work_dir, fs_err);
  if (fs_err) {
    SetError(error,
             "cannot create long-video staging directory: " + fs_err.message());
    return false;
  }

  // Stage 3: Segment generation loop (streaming video to disk per segment).
  std::unique_ptr<DenoiserSession> denoiser_session;
  std::unique_ptr<VideoVaeDecoder> video_decoder;

  std::vector<std::filesystem::path> segment_mp4_paths;
  segment_mp4_paths.reserve(num_segments);
  std::vector<float> stitched_audio_left;
  std::vector<float> stitched_audio_right;

  std::optional<PreparedKeyframe> prev_handoff_keyframe;
  std::vector<float> prev_audio_tail_rows;
  int prev_audio_tail_latents = 0;
  std::vector<float> prev_video_tail_rows;
  int prev_video_tail_latents = 0;

  for (std::size_t k = 0; k < num_segments; ++k) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 long video generation cancelled");
      return false;
    }
    const PlannedLongVideoSegment& seg_plan = plan[k];
    const ResolvedSegmentAssets& assets = seg_assets[k];
    const std::string seg_prefix = "seg " + std::to_string(k + 1U) + "/" +
                                   std::to_string(num_segments) + " ";

    std::ostringstream seg_tag_ss;
    seg_tag_ss << "seg_" << std::setw(3) << std::setfill('0') << k;
    const std::string seg_tag = seg_tag_ss.str();
    const std::filesystem::path seg_mp4 = work_dir / (seg_tag + ".mp4");
    const std::filesystem::path seg_done = work_dir / (seg_tag + ".done");
    const std::filesystem::path seg_handoff_path =
        work_dir / (seg_tag + "_handoff.rgb");
    const std::filesystem::path seg_audio_path =
        work_dir / (seg_tag + "_audio.f32");
    const std::filesystem::path seg_tail_path =
        work_dir / (seg_tag + "_tail.f32");
    const std::filesystem::path seg_vtail_path =
        work_dir / (seg_tag + "_vtail.f32");
    const std::size_t handoff_rgb_bytes =
        static_cast<std::size_t>(base_params.internal_width) *
        base_params.internal_height * 3U;
    const std::size_t frame_video_elems =
        static_cast<std::size_t>(base_params.internal_height /
                                 kH3VaeSpatialRatio / 2) *
        static_cast<std::size_t>(base_params.internal_width /
                                 kH3VaeSpatialRatio / 2) *
        kH3VideoPatchWidth;
    const int expected_out_audio_samples = static_cast<int>(
        std::llround(static_cast<double>(seg_plan.output_frames) /
                     kH3FramesPerSecond * kH3AudioVaeSampleRate));
    const int next_overlap_latents =
        (k + 1U < num_segments) ? plan[k + 1U].audio_overlap_latents : 0;
    const int next_video_overlap_latents =
        (k + 1U < num_segments) ? plan[k + 1U].video_overlap_latents : 0;

    // Resume shortcut: skip segments already published cleanly to disk.
    if (request.resume_from_checkpoint &&
        std::filesystem::is_regular_file(seg_done, fs_err) &&
        std::filesystem::is_regular_file(seg_mp4, fs_err)) {
      bool resume_ok = true;
      if (k + 1U < num_segments && plan[k + 1U].chain_from_previous) {
        if (next_video_overlap_latents > 0) {
          prev_handoff_keyframe.reset();
          prev_video_tail_rows.resize(
              static_cast<std::size_t>(next_video_overlap_latents) *
              frame_video_elems);
          if (!ReadBinaryBlob(seg_vtail_path, prev_video_tail_rows.data(),
                              prev_video_tail_rows.size() * sizeof(float))) {
            resume_ok = false;
          } else {
            prev_video_tail_latents = next_video_overlap_latents;
          }
        } else {
          prev_video_tail_rows.clear();
          prev_video_tail_latents = 0;
          PreparedKeyframe hf;
          hf.width = base_params.internal_width;
          hf.height = base_params.internal_height;
          hf.rgb.resize(handoff_rgb_bytes);
          if (!ReadBinaryBlob(seg_handoff_path, hf.rgb.data(), hf.rgb.size())) {
            resume_ok = false;
          } else {
            prev_handoff_keyframe = std::move(hf);
          }
        }
      }
      if (resume_ok && !external_audio_drive) {
        std::vector<float> seg_aud(
            static_cast<std::size_t>(expected_out_audio_samples) * 2U);
        if (!ReadBinaryBlob(seg_audio_path, seg_aud.data(),
                            seg_aud.size() * sizeof(float))) {
          resume_ok = false;
        } else {
          stitched_audio_left.insert(
              stitched_audio_left.end(), seg_aud.begin(),
              seg_aud.begin() + expected_out_audio_samples);
          stitched_audio_right.insert(
              stitched_audio_right.end(),
              seg_aud.begin() + expected_out_audio_samples, seg_aud.end());
        }
        if (resume_ok && next_overlap_latents > 0) {
          prev_audio_tail_rows.resize(
              static_cast<std::size_t>(kH3AudioTracks) *
              static_cast<std::size_t>(next_overlap_latents) *
              kH3AudioLatentChannels);
          if (!ReadBinaryBlob(seg_tail_path, prev_audio_tail_rows.data(),
                              prev_audio_tail_rows.size() * sizeof(float))) {
            resume_ok = false;
          } else {
            prev_audio_tail_latents = next_overlap_latents;
          }
        }
      }
      if (resume_ok) {
        segment_mp4_paths.push_back(seg_mp4);
        Report(progress, progress_opaque, seg_prefix + "denoiser",
               base_params.evaluations, base_params.evaluations);
        continue;
      }
    }

    const auto geometry = ResolveGenerationGeometry(
        base_params.internal_width, base_params.internal_height,
        seg_plan.generate_frames, error);
    if (!geometry.has_value()) {
      return false;
    }
    const std::size_t video_elements =
        kH3VideoLatentChannels *
        static_cast<std::size_t>(geometry->temporal.video_latent_frames) *
        static_cast<std::size_t>(geometry->latent_height) *
        static_cast<std::size_t>(geometry->latent_width);

    // Prepare dynamic chained first_frame latent ONLY when overlap_frames == 0.
    // When video_overlap_latents > 0, attach all v_ov clean overlap latents as
    // a multi-frame ConditionBlock at target_temporal_origin alongside
    // DrivenVideoConfig clamping so target[v_ov] sees clean adjacent seam
    // latents and motion trajectory even at high-sigma steps (sigma ~ 1.0).
    const bool seg_has_overlap_cond =
        k > 0U && seg_plan.chain_from_previous &&
        seg_plan.video_overlap_latents > 0 &&
        prev_video_tail_latents == seg_plan.video_overlap_latents &&
        prev_video_tail_rows.size() ==
            static_cast<std::size_t>(seg_plan.video_overlap_latents) *
                frame_video_elems;
    std::optional<PreparedKeyframe> overlap_cond_kf;
    if (seg_has_overlap_cond) {
      PreparedKeyframe kf;
      kf.width = base_params.internal_width;
      kf.height = base_params.internal_height;
      kf.latent.resize(
          kH3VideoLatentChannels *
          static_cast<std::size_t>(seg_plan.video_overlap_latents) *
          static_cast<std::size_t>(geometry->latent_height) *
          static_cast<std::size_t>(geometry->latent_width));
      if (!UnpatchifyVideo(prev_video_tail_rows, kH3VideoLatentChannels,
                           seg_plan.video_overlap_latents,
                           geometry->latent_height, geometry->latent_width,
                           kf.latent, error)) {
        return false;
      }
      overlap_cond_kf = std::move(kf);
    }
    std::optional<PreparedKeyframe> seg_first_kf;
    if (assets.static_first_frame.has_value()) {
      seg_first_kf = *assets.static_first_frame;
    } else if (seg_plan.chain_from_previous &&
               seg_plan.video_overlap_latents == 0 &&
               prev_handoff_keyframe.has_value()) {
      seg_first_kf = *prev_handoff_keyframe;
      if (seg_first_kf->latent.empty()) {
        auto vae_enc =
            VideoVaeEncoder::Create(*inventory, cancellation, nullptr, error);
        if (vae_enc == nullptr ||
            !EncodeKeyframeLatent(*inventory, *seg_first_kf, cancellation,
                                  nullptr, error, vae_enc.get())) {
          return false;
        }
      }
    }

    const std::uint64_t seg_seed = ResolveLongVideoSegmentSeed(request, k);

    // Build condition noise sizes in packed order: ref_images, first_kf or
    // multi-frame overlap_cond_kf, last_kf.
    struct VisualCondEntry {
      const PreparedKeyframe* keyframe{nullptr};
      int latent_frames{1};
    };
    std::vector<VisualCondEntry> all_visual_conds;
    for (const PreparedKeyframe& ref : assets.ref_images) {
      all_visual_conds.push_back({&ref, 1});
    }
    if (seg_first_kf.has_value()) {
      all_visual_conds.push_back({&*seg_first_kf, 1});
    }
    if (overlap_cond_kf.has_value()) {
      all_visual_conds.push_back(
          {&*overlap_cond_kf, seg_plan.video_overlap_latents});
    }
    if (assets.static_last_frame.has_value()) {
      all_visual_conds.push_back({&*assets.static_last_frame, 1});
    }
    std::vector<std::size_t> cond_latent_sizes;
    cond_latent_sizes.reserve(all_visual_conds.size());
    for (const VisualCondEntry& entry : all_visual_conds) {
      const std::size_t lh =
          static_cast<std::size_t>(entry.keyframe->height / kH3VaeSpatialRatio);
      const std::size_t lw =
          static_cast<std::size_t>(entry.keyframe->width / kH3VaeSpatialRatio);
      cond_latent_sizes.push_back(
          kH3VideoVaeLatentChannels *
          static_cast<std::size_t>(entry.latent_frames) * lh * lw);
    }
    auto noise =
        cond_latent_sizes.empty()
            ? BuildInitialNoise(seg_seed, video_elements,
                                kH3AudioLatentChannels,
                                geometry->temporal.audio_latent_frames, error)
            : BuildInitialNoise(seg_seed, cond_latent_sizes, video_elements,
                                kH3AudioLatentChannels,
                                geometry->temporal.audio_latent_frames, error);
    if (!noise.has_value()) {
      return false;
    }

    const PromptEmbedding& pos_emb = batch_embeddings[pos_batch_index[k]];
    const PromptEmbedding* neg_emb =
        use_cfg ? &batch_embeddings[neg_batch_index[k]] : nullptr;

    std::vector<float> condition_rows;
    std::vector<ConditionBlock> condition_blocks;
    std::vector<double> anchor_temporal;
    std::vector<float> audio_condition_rows;
    std::vector<AudioConditionBlock> audio_condition_blocks;
    double target_temporal_origin = 0.0;

    const std::size_t ref_img_count = assets.ref_images.size();
    const bool seg_has_first = seg_first_kf.has_value();
    const bool seg_has_last = assets.static_last_frame.has_value();
    const bool seg_has_ref2va = assets.has_ref2va;
    std::size_t noise_idx = 0;

    if (seg_has_ref2va || seg_has_overlap_cond) {
      double rotary_time = static_cast<double>(pos_emb.tokens);
      for (std::size_t i = 0; i < ref_img_count; ++i, ++noise_idx) {
        std::vector<float> mixed;
        if (!MixKeyframeNoise(assets.ref_images[i],
                              noise->conditions[noise_idx], &mixed, error)) {
          return false;
        }
        const int lh = assets.ref_images[i].height / kH3VaeSpatialRatio;
        const int lw = assets.ref_images[i].width / kH3VaeSpatialRatio;
        const std::size_t rows_for_cond =
            static_cast<std::size_t>(lh / 2) * static_cast<std::size_t>(lw / 2);
        const std::size_t offset = condition_rows.size();
        condition_rows.resize(offset + rows_for_cond * kH3VideoPatchWidth);
        if (!PatchifyVideo(mixed, kH3VideoLatentChannels, 1, lh, lw,
                           std::span<float>(condition_rows).subspan(offset),
                           error)) {
          return false;
        }
        condition_blocks.push_back({lh, lw, rotary_time, 1});
        rotary_time += 1.0;
      }
      for (const std::string& ak : assets.ref_audio_keys) {
        const EncodedRefAudio& ea = vae_audio_ref_cache[ak];
        audio_condition_rows.insert(audio_condition_rows.end(), ea.rows.begin(),
                                    ea.rows.end());
        audio_condition_blocks.push_back(
            {.latent_frames = ea.latent_frames, .temporal = rotary_time});
        rotary_time += static_cast<double>(ea.latent_frames);
      }
      target_temporal_origin = rotary_time;
      for (std::size_t i = ref_img_count; i < all_visual_conds.size();
           ++i, ++noise_idx) {
        const VisualCondEntry& entry = all_visual_conds[i];
        std::vector<float> mixed;
        if (!MixKeyframeNoise(*entry.keyframe, noise->conditions[noise_idx],
                              &mixed, error)) {
          return false;
        }
        const int lh = entry.keyframe->height / kH3VaeSpatialRatio;
        const int lw = entry.keyframe->width / kH3VaeSpatialRatio;
        const std::size_t rows_for_cond =
            static_cast<std::size_t>(entry.latent_frames) *
            static_cast<std::size_t>(lh / 2) * static_cast<std::size_t>(lw / 2);
        const std::size_t offset = condition_rows.size();
        condition_rows.resize(offset + rows_for_cond * kH3VideoPatchWidth);
        if (!PatchifyVideo(
                mixed, kH3VideoLatentChannels, entry.latent_frames, lh, lw,
                std::span<float>(condition_rows).subspan(offset), error)) {
          return false;
        }
      }
      if (seg_has_first) {
        condition_blocks.push_back({geometry->latent_height,
                                    geometry->latent_width,
                                    target_temporal_origin, 1});
      }
      if (seg_has_overlap_cond) {
        condition_blocks.push_back(
            {geometry->latent_height, geometry->latent_width,
             target_temporal_origin, seg_plan.video_overlap_latents});
      }
      if (seg_has_last) {
        auto anchors = KeyframeAnchorTimes(
            1, geometry->temporal.video_latent_frames, false, true, error);
        if (!anchors.has_value() || anchors->empty()) {
          return false;
        }
        condition_blocks.push_back(
            {geometry->latent_height, geometry->latent_width,
             target_temporal_origin + (anchors->back() - 1.0), 1});
      }
    } else if (seg_has_first || seg_has_last) {
      for (std::size_t i = 0; i < all_visual_conds.size(); ++i, ++noise_idx) {
        const VisualCondEntry& entry = all_visual_conds[i];
        std::vector<float> mixed;
        if (!MixKeyframeNoise(*entry.keyframe, noise->conditions[noise_idx],
                              &mixed, error)) {
          return false;
        }
        const int lh = entry.keyframe->height / kH3VaeSpatialRatio;
        const int lw = entry.keyframe->width / kH3VaeSpatialRatio;
        const std::size_t rows_for_cond =
            static_cast<std::size_t>(lh / 2) * static_cast<std::size_t>(lw / 2);
        const std::size_t offset = condition_rows.size();
        condition_rows.resize(offset + rows_for_cond * kH3VideoPatchWidth);
        if (!PatchifyVideo(mixed, kH3VideoLatentChannels, 1, lh, lw,
                           std::span<float>(condition_rows).subspan(offset),
                           error)) {
          return false;
        }
      }
      auto anchors = KeyframeAnchorTimes(pos_emb.tokens,
                                         geometry->temporal.video_latent_frames,
                                         seg_has_first, seg_has_last, error);
      if (!anchors.has_value()) {
        return false;
      }
      anchor_temporal = std::move(*anchors);
    }

    // Prepare unconditional (CFG) rotary offsets if cfg_scale > 1.0F.
    std::vector<double> uncond_anchor_temporal;
    std::vector<ConditionBlock> uncond_condition_blocks;
    std::vector<AudioConditionBlock> uncond_audio_condition_blocks;
    double uncond_target_temporal_origin = 0.0;
    if (use_cfg && neg_emb != nullptr) {
      if (!anchor_temporal.empty()) {
        auto anchors = KeyframeAnchorTimes(
            neg_emb->tokens, geometry->temporal.video_latent_frames,
            seg_has_first, seg_has_last, error);
        if (!anchors.has_value()) {
          return false;
        }
        uncond_anchor_temporal = std::move(*anchors);
      } else if (!condition_blocks.empty() || !audio_condition_blocks.empty()) {
        const double delta = static_cast<double>(neg_emb->tokens) -
                             static_cast<double>(pos_emb.tokens);
        uncond_condition_blocks = condition_blocks;
        for (ConditionBlock& blk : uncond_condition_blocks) {
          blk.temporal += delta;
        }
        uncond_audio_condition_blocks = audio_condition_blocks;
        for (AudioConditionBlock& ablk : uncond_audio_condition_blocks) {
          ablk.temporal += delta;
        }
        if (target_temporal_origin > 0.0) {
          uncond_target_temporal_origin = target_temporal_origin + delta;
        }
      }
    }

    std::vector<std::uint8_t> pos_tags =
        !pos_emb.tags.empty() ? pos_emb.tags
                              : std::vector<std::uint8_t>(pos_emb.tokens, 1U);
    std::vector<std::uint8_t> neg_tags;
    if (use_cfg && neg_emb != nullptr) {
      neg_tags = !neg_emb->tags.empty()
                     ? neg_emb->tags
                     : std::vector<std::uint8_t>(neg_emb->tokens, 1U);
    }

    const DenoiserConditioning conditioning{
        .layer50 = pos_emb.values,
        .tags = pos_tags,
        .uncond_layer50 = use_cfg && neg_emb != nullptr
                              ? std::span<const std::uint16_t>(neg_emb->values)
                              : std::span<const std::uint16_t>{},
        .uncond_tags = neg_tags,
        .condition_rows = condition_rows,
        .audio_condition_rows = audio_condition_rows,
        .anchor_temporal = anchor_temporal,
        .uncond_anchor_temporal = uncond_anchor_temporal,
        .condition_blocks = condition_blocks,
        .uncond_condition_blocks = uncond_condition_blocks,
        .audio_condition_blocks = audio_condition_blocks,
        .uncond_audio_condition_blocks = uncond_audio_condition_blocks,
        .target_temporal_origin = target_temporal_origin,
        .uncond_target_temporal_origin = uncond_target_temporal_origin,
    };

    // Reuse resident 50-block DiT session across ALL segments (even when
    // generate_frames changes, e.g. 124 -> 141) via global capacity sizing.
    bool reused_session = false;
    if (denoiser_session != nullptr) {
      std::string update_err;
      if (denoiser_session->UpdateGeometryAndConditioning(
              *geometry, pos_emb.tokens,
              condition_rows.size() / kH3VideoPatchWidth, conditioning,
              cancellation, &update_err)) {
        reused_session = true;
      } else if (update_err.find("timestep row count") == std::string::npos) {
        SetError(error, std::move(update_err));
        return false;
      } else {
        denoiser_session.reset();
      }
    }
    if (!reused_session) {
      DenoiserTelemetry setup_tel{};
      denoiser_session = DenoiserSession::Create(
          *inventory,
          {.geometry = *geometry,
           .evaluations = base_params.evaluations,
           .text_rows = pos_emb.tokens,
           .active_blocks = base_params.active_blocks,
           .reuse_interval = base_params.reuse_interval,
           .row_parallel_attention = base_params.row_parallel_attention,
           .condition_video_rows = condition_rows.size() / kH3VideoPatchWidth,
           .condition_audio_rows =
               audio_condition_rows.size() / kH3AudioLatentChannels,
           .cfg_scale = base_params.cfg_scale,
           .uncond_text_rows =
               use_cfg && neg_emb != nullptr ? neg_emb->tokens : 0U,
           .disable_teacache = base_params.disable_teacache,
           .dense_attention = base_params.dense_attention,
           .hf_detail_boost = base_params.hf_detail_boost,
           .hf_detail_start_ratio = base_params.hf_detail_start_ratio,
           .max_rows_capacity = global_cap.max_rows,
           .max_condition_rows_capacity = global_cap.max_cond_video_rows,
           .max_audio_condition_rows_capacity = global_cap.max_cond_audio_rows,
           .max_video_elements_capacity = global_cap.max_video_elements,
           .max_audio_elements_capacity = global_cap.max_audio_elements,
           .loras = dit_loras,
           .s3_corrector_path = {}},
          conditioning, cancellation, &setup_tel, error);
      if (denoiser_session == nullptr) {
        return false;
      }
    }
    local.segments[k].reused_dit_session = reused_session;

    // Configure driven audio: either full-segment ACE-Music/driving audio
    // lip-sync, OR partial overlap clamping for native H3 audio continuation.
    std::vector<float> driven_slice_storage;
    std::optional<DrivenAudioConfig> driven_cfg;
    if (external_audio_drive) {
      driven_slice_storage = SlicePackedAudioRows(
          driven_audio_all_rows, driven_audio_total_latents,
          seg_plan.audio_start_latent, seg_plan.audio_gen_latents);
      driven_cfg = DrivenAudioConfig{
          .clean_rows = driven_slice_storage,
          .clamp_latent_frames = seg_plan.audio_gen_latents,
          .pin_clean = request.pin_driven_audio_clean,
      };
    } else if (request.audio_continuation && k > 0U &&
               seg_plan.audio_overlap_latents > 0 &&
               prev_audio_tail_latents >= seg_plan.audio_overlap_latents) {
      if (prev_audio_tail_latents == seg_plan.audio_overlap_latents) {
        driven_cfg = DrivenAudioConfig{
            .clean_rows = prev_audio_tail_rows,
            .clamp_latent_frames = seg_plan.audio_overlap_latents,
            .pin_clean = false,
        };
      } else {
        driven_slice_storage = SlicePackedAudioRows(
            prev_audio_tail_rows, prev_audio_tail_latents,
            prev_audio_tail_latents - seg_plan.audio_overlap_latents,
            seg_plan.audio_overlap_latents);
        driven_cfg = DrivenAudioConfig{
            .clean_rows = driven_slice_storage,
            .clamp_latent_frames = seg_plan.audio_overlap_latents,
            .pin_clean = false,
        };
      }
    }

    // Configure latent-space video prefix clamping for seamless overlap.
    std::optional<DrivenVideoConfig> driven_video_cfg;
    if (k > 0U && seg_plan.chain_from_previous &&
        seg_plan.video_overlap_latents > 0 &&
        prev_video_tail_latents == seg_plan.video_overlap_latents &&
        prev_video_tail_rows.size() ==
            static_cast<std::size_t>(seg_plan.video_overlap_latents) *
                frame_video_elems) {
      driven_video_cfg = DrivenVideoConfig{
          .clean_rows = prev_video_tail_rows,
          .clamp_latent_frames = seg_plan.video_overlap_latents,
      };
    }

    ProgressBridge denoise_progress{progress, progress_opaque,
                                    seg_prefix + "denoiser"};
    DenoiserTelemetry denoise_tel{};
    begin = Clock::now();
    if (!denoiser_session->DenoiseWithCheckpoints(
            noise->video, noise->audio, 0, nullptr, cancellation,
            ForwardSubProgress, &denoise_progress, nullptr, nullptr,
            &denoise_tel, error,
            driven_cfg.has_value() ? &*driven_cfg : nullptr,
            driven_video_cfg.has_value() ? &*driven_video_cfg : nullptr)) {
      return false;
    }
    const double seg_denoise_ms = Milliseconds(begin, Clock::now());
    local.segments[k].denoiser_ms = seg_denoise_ms;
    local.denoiser_ms += seg_denoise_ms;

    // Save denoised video latent tail for the next chained segment's phase-
    // aligned latent prefix clamp (exact 5M+2 latents, start index % 5 == 0).
    if (next_video_overlap_latents > 0 &&
        geometry->temporal.video_latent_frames > next_video_overlap_latents) {
      std::vector<float> packed_video_all(video_elements);
      if (!PatchifyVideo(noise->video, kH3VideoLatentChannels,
                         geometry->temporal.video_latent_frames,
                         geometry->latent_height, geometry->latent_width,
                         packed_video_all, error)) {
        return false;
      }
      const std::size_t tail_elems =
          static_cast<std::size_t>(next_video_overlap_latents) *
          frame_video_elems;
      const std::size_t tail_offset = video_elements - tail_elems;
      prev_video_tail_rows.assign(packed_video_all.data() + tail_offset,
                                  packed_video_all.data() + video_elements);
      prev_video_tail_latents = next_video_overlap_latents;
      if (keep_checkpoint &&
          !WriteBinaryBlob(seg_vtail_path, prev_video_tail_rows.data(),
                           prev_video_tail_rows.size() * sizeof(float),
                           error)) {
        return false;
      }
    } else {
      prev_video_tail_rows.clear();
      prev_video_tail_latents = 0;
    }

    // Reuse loaded VisualVAE decoder weights across segments (tile buffers are
    // independent of frame count).
    begin = Clock::now();
    if (video_decoder == nullptr) {
      video_decoder = VideoVaeDecoder::Create(
          *inventory, {.geometry = *geometry, .fp32 = base_params.vae_fp32},
          cancellation, nullptr, error);
      if (video_decoder == nullptr) {
        return false;
      }
    } else if (!video_decoder->Reconfigure(*geometry, error)) {
      video_decoder.reset();
      video_decoder = VideoVaeDecoder::Create(
          *inventory, {.geometry = *geometry, .fp32 = base_params.vae_fp32},
          cancellation, nullptr, error);
      if (video_decoder == nullptr) {
        return false;
      }
    }
    VideoFrames frames;
    ProgressBridge vvae_progress{progress, progress_opaque,
                                 seg_prefix + "video_vae"};
    std::vector<int> decode_frame_indices(
        static_cast<std::size_t>(seg_plan.output_frames));
    std::iota(decode_frame_indices.begin(), decode_frame_indices.end(),
              seg_plan.trim_leading_frames);
    if (!video_decoder->DecodeSelected(noise->video, decode_frame_indices,
                                       cancellation, ForwardSubProgress,
                                       &vvae_progress, &frames, nullptr,
                                       error)) {
      return false;
    }
    const double seg_vvae_ms = Milliseconds(begin, Clock::now());
    local.segments[k].video_vae_ms = seg_vvae_ms;
    local.video_vae_ms += seg_vvae_ms;

    std::vector<std::uint8_t> rgb24 = ToRgb24(frames);
    frames = {};  // Free float RGB immediately.

    const std::size_t frame_stride_bytes =
        static_cast<std::size_t>(base_params.internal_width) *
        base_params.internal_height * 3U;

    // Extract handoff frame ONLY when overlap_frames == 0 (latent clamping
    // supersedes RGB keyframe handoff when video_overlap_latents > 0).
    // `rgb24` holds the kept slice [trim_leading_frames .. generate_frames - 1],
    // so the final frame of the segment is at index `output_frames - 1`.
    if (k + 1U < num_segments && plan[k + 1U].chain_from_previous &&
        next_video_overlap_latents == 0) {
      const int handoff_idx = seg_plan.output_frames - 1;
      PreparedKeyframe hf;
      hf.width = base_params.internal_width;
      hf.height = base_params.internal_height;
      hf.rgb.assign(rgb24.data() + static_cast<std::size_t>(handoff_idx) *
                                       frame_stride_bytes,
                    rgb24.data() + static_cast<std::size_t>(handoff_idx + 1) *
                                       frame_stride_bytes);
      if (keep_checkpoint && !WriteBinaryBlob(seg_handoff_path, hf.rgb.data(),
                                              hf.rgb.size(), error)) {
        return false;
      }
      prev_handoff_keyframe = std::move(hf);
    } else {
      prev_handoff_keyframe.reset();
    }

    // Write segment video frames to disk and immediately free rgb24.
    const std::size_t out_byte_count =
        static_cast<std::size_t>(seg_plan.output_frames) * frame_stride_bytes;
    if (!WriteVideoOnlySegmentMp4(
            seg_mp4,
            std::span<const std::uint8_t>(rgb24.data(), out_byte_count),
            seg_plan.output_frames,
            {.input_width = base_params.internal_width,
             .input_height = base_params.internal_height,
             .output_width = base_params.output_width,
             .output_height = base_params.output_height,
             .fps = kH3FramesPerSecond},
            cancellation, error)) {
      return false;
    }
    rgb24.clear();
    rgb24.shrink_to_fit();
    segment_mp4_paths.push_back(seg_mp4);

    // Decode native H3 audio (skipped completely when ACE-Music / driving
    // audio is active!).
    if (!external_audio_drive) {
      // Save trailing audio latents for next segment's overlap clamping.
      if (request.audio_continuation && next_overlap_latents > 0) {
        std::vector<float> packed_all(
            static_cast<std::size_t>(kH3AudioTracks) *
            static_cast<std::size_t>(geometry->temporal.audio_latent_frames) *
            kH3AudioLatentChannels);
        if (!PackAudio(noise->audio, kH3AudioLatentChannels,
                       geometry->temporal.audio_latent_frames, packed_all,
                       error)) {
          return false;
        }
        const int tail_start = std::max(
            0, geometry->temporal.audio_latent_frames - next_overlap_latents);
        prev_audio_tail_rows = SlicePackedAudioRows(
            packed_all, geometry->temporal.audio_latent_frames, tail_start,
            next_overlap_latents);
        prev_audio_tail_latents = next_overlap_latents;
        if (keep_checkpoint &&
            !WriteBinaryBlob(seg_tail_path, prev_audio_tail_rows.data(),
                             prev_audio_tail_rows.size() * sizeof(float),
                             error)) {
          return false;
        }
      } else {
        prev_audio_tail_rows.clear();
        prev_audio_tail_latents = 0;
      }

      begin = Clock::now();
      auto audio_decoder = AudioVaeDecoder::Create(
          *inventory, geometry->temporal.audio_latent_frames, cancellation,
          nullptr, error);
      if (audio_decoder == nullptr) {
        return false;
      }
      AudioWaveform seg_wf;
      ProgressBridge avae_progress{progress, progress_opaque,
                                   seg_prefix + "audio_vae"};
      if (!audio_decoder->Decode(noise->audio, cancellation, ForwardSubProgress,
                                 &avae_progress, &seg_wf, nullptr, error)) {
        return false;
      }
      audio_decoder.reset();
      const double seg_avae_ms = Milliseconds(begin, Clock::now());
      local.segments[k].audio_vae_ms = seg_avae_ms;
      local.audio_vae_ms += seg_avae_ms;

      const int trim_aud_samples = static_cast<int>(
          std::llround(static_cast<double>(seg_plan.trim_leading_frames) /
                       kH3FramesPerSecond * kH3AudioVaeSampleRate));
      const int crossfade_samples =
          (k > 0U && request.audio_continuation && trim_aud_samples > 0)
              ? std::min(trim_aud_samples, 1600)  // 50 ms smooth crossfade
              : (k > 0U ? 160 : 0);               // 5 ms anti-click blend
      const std::size_t before_len = stitched_audio_left.size();
      AppendStereoAudioWithCrossfade(
          &stitched_audio_left, &stitched_audio_right, seg_wf.pcm,
          seg_wf.samples, trim_aud_samples, expected_out_audio_samples,
          crossfade_samples);
      if (keep_checkpoint) {
        std::vector<float> seg_saved(
            static_cast<std::size_t>(expected_out_audio_samples) * 2U);
        std::copy_n(stitched_audio_left.data() + before_len,
                    expected_out_audio_samples, seg_saved.data());
        std::copy_n(stitched_audio_right.data() + before_len,
                    expected_out_audio_samples,
                    seg_saved.data() + expected_out_audio_samples);
        if (!WriteBinaryBlob(seg_audio_path, seg_saved.data(),
                             seg_saved.size() * sizeof(float), error)) {
          return false;
        }
      }
    }

    if (keep_checkpoint) {
      const std::string done_marker = "ok\n";
      if (!WriteBinaryBlob(seg_done, done_marker.data(), done_marker.size(),
                           error)) {
        return false;
      }
    }
  }

  // Release DiT & VisualVAE weights before final FFmpeg muxing.
  video_decoder.reset();
  denoiser_session.reset();

  // Stage 4: Concatenate streamed video segments & mux single continuous audio.
  Report(progress, progress_opaque, "media", 0, 1);
  begin = Clock::now();
  MediaMuxTelemetry mux_tel{};
  if (external_audio_drive) {
    if (!ConcatVideoSegmentsAndMuxAudioMp4(
            request.output_path, segment_mp4_paths, master_audio_48k.pcm,
            master_audio_48k.samples, master_audio_48k.channels,
            master_audio_48k.sample_rate, cancellation, &mux_tel, error)) {
      return false;
    }
  } else {
    const int target_32k_samples = static_cast<int>(
        std::llround(total_duration_seconds * kH3AudioVaeSampleRate));
    FitStereoPcmLength(&stitched_audio_left, &stitched_audio_right,
                       target_32k_samples);
    std::vector<float> final_pcm(static_cast<std::size_t>(target_32k_samples) *
                                 2U);
    std::copy(stitched_audio_left.begin(), stitched_audio_left.end(),
              final_pcm.begin());
    std::copy(stitched_audio_right.begin(), stitched_audio_right.end(),
              final_pcm.begin() + target_32k_samples);
    if (!ConcatVideoSegmentsAndMuxAudioMp4(
            request.output_path, segment_mp4_paths, final_pcm,
            target_32k_samples, 2, kH3AudioVaeSampleRate, cancellation,
            &mux_tel, error)) {
      return false;
    }
  }
  local.media_ms = Milliseconds(begin, Clock::now());
  Report(progress, progress_opaque, "media", 1, 1);

  std::error_code ignored;
  std::filesystem::remove_all(work_dir, ignored);

  local.total_ms = Milliseconds(total_begin, Clock::now());
  if (telemetry != nullptr) {
    *telemetry = std::move(local);
  }
  return true;
#endif
}

std::string LongVideoTelemetryJson(const LongVideoTelemetry& telemetry) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3) << "{\n"
      << "  \"schema\": \"" << kH3LongVideoSchema << "\",\n"
      << "  \"internal_width\": " << telemetry.internal_width << ",\n"
      << "  \"internal_height\": " << telemetry.internal_height << ",\n"
      << "  \"output_width\": " << telemetry.output_width << ",\n"
      << "  \"output_height\": " << telemetry.output_height << ",\n"
      << "  \"total_output_frames\": " << telemetry.total_output_frames << ",\n"
      << "  \"audio_continuation\": "
      << (telemetry.audio_continuation ? "true" : "false") << ",\n"
      << "  \"used_ace_music\": "
      << (telemetry.used_ace_music ? "true" : "false") << ",\n"
      << "  \"used_driving_audio\": "
      << (telemetry.used_driving_audio ? "true" : "false") << ",\n"
      << "  \"inventory_ms\": " << telemetry.inventory_ms << ",\n"
      << "  \"ace_music_ms\": " << telemetry.ace_music_ms << ",\n"
      << "  \"audio_encode_ms\": " << telemetry.audio_encode_ms << ",\n"
      << "  \"prompt_batch_ms\": " << telemetry.prompt_batch_ms << ",\n"
      << "  \"denoiser_ms\": " << telemetry.denoiser_ms << ",\n"
      << "  \"video_vae_ms\": " << telemetry.video_vae_ms << ",\n"
      << "  \"audio_vae_ms\": " << telemetry.audio_vae_ms << ",\n"
      << "  \"media_ms\": " << telemetry.media_ms << ",\n"
      << "  \"total_ms\": " << telemetry.total_ms << ",\n"
      << "  \"segments\": [";
  for (std::size_t i = 0; i < telemetry.segments.size(); ++i) {
    if (i > 0U) {
      out << ", ";
    }
    const LongVideoSegmentTelemetry& s = telemetry.segments[i];
    out << "{\"index\": " << s.index << ", \"prompt_sha256\": \""
        << EscapeJson(s.prompt_sha256) << "\""
        << ", \"embedding_sha256\": \"" << EscapeJson(s.embedding_sha256)
        << "\""
        << ", \"prompt_tokens\": " << s.prompt_tokens
        << ", \"output_frames\": " << s.output_frames
        << ", \"generate_frames\": " << s.generate_frames
        << ", \"denoiser_ms\": " << s.denoiser_ms
        << ", \"video_vae_ms\": " << s.video_vae_ms
        << ", \"audio_vae_ms\": " << s.audio_vae_ms
        << ", \"reused_dit_session\": "
        << (s.reused_dit_session ? "true" : "false") << "}";
  }
  out << "]\n}\n";
  return out.str();
}

}  // namespace gufo::minimax_h3
