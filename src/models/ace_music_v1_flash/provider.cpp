#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/tts.hpp>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "config.hpp"
#include "ear_vae2_decoder.hpp"
#include "flash_dit.hpp"
#include "qwen35_loop_lm.hpp"

namespace gufo::models::ace_music_v1_flash {

bool ProbeAceMusicV1Flash(std::string_view model_root);
bool ResolveAceMusicV1FlashArtifacts(std::string_view model_root,
                                     std::string* error);

namespace {

constexpr int kSampleRateFramesPerSec = 25;
constexpr int kRedoFrames = 16;
constexpr int kDecodeMarginFrames = 48;
constexpr int kCutFadeFrames = 5;  // 0.2s cosine blend before exact cut point
constexpr float kPeakCeiling = 0.966f;  // -0.3 dBFS headroom against ISP clip
constexpr double kPi = 3.1415926535897932384626433832795;
constexpr std::size_t kMaxStoredSessions = 16;
constexpr std::size_t kMaxSessionStoreBytes = 512ULL << 20U;

struct MusicSessionRecord {
  std::string id;
  std::string user_instruct;
  std::string caption;
  std::string lyrics;
  std::string resolved_plan;
  LmPlanMetadata metadata;
  bool use_abc = true;
  std::string abc_score;
  std::uint64_t seed = 42;
  std::vector<std::int32_t> music_tokens;
  std::vector<float> latents;     // [frames, 128]
  std::vector<float> raw_mono;    // [frames * samples_per_latent], un-normalized
  std::vector<float> raw_stereo;  // [frames * samples_per_latent * 2], stereo

  std::size_t ApproxBytes() const noexcept {
    return music_tokens.size() * sizeof(std::int32_t) +
           latents.size() * sizeof(float) + raw_mono.size() * sizeof(float) +
           raw_stereo.size() * sizeof(float) + resolved_plan.size() +
           abc_score.size() + user_instruct.size() + caption.size() +
           lyrics.size();
  }
};

std::string JsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20U) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string BuildMetadataJson(const std::string& session_id,
                              const std::string& parent_id,
                              const LmPlanMetadata& meta,
                              const std::string& effective_caption, int frames,
                              int cut_frame, bool extended) {
  std::ostringstream oss;
  const double dur = static_cast<double>(frames) /
                     static_cast<double>(kSampleRateFramesPerSec);
  oss << "{\"session_id\":\"" << JsonEscape(session_id) << "\"";
  if (!parent_id.empty()) {
    oss << ",\"parent_session_id\":\"" << JsonEscape(parent_id) << "\"";
  }
  oss << ",\"frames\":" << frames << ",\"cut_frame\":" << cut_frame
      << ",\"extended\":" << (extended ? "true" : "false")
      << ",\"duration_seconds\":" << dur
      << ",\"bpm\":" << (meta.has_bpm ? meta.bpm : 0) << ",\"keyscale\":\""
      << JsonEscape(meta.keyscale) << "\",\"timesignature\":\""
      << JsonEscape(meta.timesignature) << "\",\"language\":\""
      << JsonEscape(meta.language) << "\",\"caption\":\""
      << JsonEscape(effective_caption) << "\"}";
  return oss.str();
}

class AceMusicFlashRunner final : public gufo::ext::TtsRunner {
public:
  explicit AceMusicFlashRunner(ModelConfig cfg) : cfg_(std::move(cfg)) {}

  std::string ModelId() const override { return "ace-music-v1-flash"; }

  std::uint32_t SampleRate() const override {
    return static_cast<std::uint32_t>(cfg_.decoder.sample_rate);
  }

  gufo::ext::TtsConditioningCapabilities Conditioning() const override {
    return {
        .unconditioned = true,
        .require_voice = false,
        .default_voice = "default",
        .reference_audio = gufo::ext::TtsConditioningMode::kUnsupported,
        .reference_presets = false,
        .instructions = gufo::ext::TtsConditioningMode::kOptional,
        .continuation = true,
    };
  }

  bool Synthesize(const gufo::ext::SynthesisRequest& request,
                  const gufo::ext::CancellationCheck& is_cancelled,
                  gufo::ext::SynthesisResult* result,
                  std::string* error) override {
    if (result == nullptr) {
      if (error != nullptr)
        *error = "null SynthesisResult";
      return false;
    }

    std::shared_ptr<const MusicSessionRecord> src;
    int cut_frame = 0;
    bool is_extend = false;
    const bool has_continuation = !request.continuation_source_id.empty();
    if (has_continuation) {
      src = FindSession(request.continuation_source_id);
      if (!src) {
        if (error != nullptr) {
          *error = "unknown or expired continuation_id: " +
                   request.continuation_source_id;
        }
        return false;
      }
      const int src_frames = static_cast<int>(src->music_tokens.size());
      const int max_even = (src_frames / 2) * 2;
      const double src_sec =
          static_cast<double>(src_frames) / kSampleRateFramesPerSec;
      is_extend = (request.cut_seconds < 0.0);
      if (is_extend) {
        cut_frame = max_even;
      } else {
        if (request.cut_seconds > src_sec + 0.5) {
          if (error != nullptr) {
            *error = "cut_seconds exceeds source song duration";
          }
          return false;
        }
        const int raw_f = static_cast<int>(std::floor(
            std::min(request.cut_seconds, src_sec) * kSampleRateFramesPerSec +
            1e-6));
        cut_frame = std::clamp((raw_f / 2) * 2, 0, max_even);
      }
    }

    const auto emit_progress = [&](const char* stage, std::string detail,
                                   double overall, double stage_pct) {
      if (!request.on_progress)
        return;
      gufo::ext::TtsProgress p;
      p.stage = stage;
      p.detail = std::move(detail);
      p.progress = std::clamp(overall, 0.0, 1.0);
      p.stage_progress = std::clamp(stage_pct, 0.0, 1.0);
      request.on_progress(p);
    };

    const auto t0 = std::chrono::steady_clock::now();
    const bool cold_load = !loaded_;
    if (!EnsureLoaded(error,
                      cold_load
                          ? [&](const char* part, double frac) {
                              emit_progress("loading",
                                            std::string("loading ") + part,
                                            0.08 * frac, frac);
                            }
                          : std::function<void(const char*, double)>{})) {
      return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }
    const double base_off = cold_load ? 0.08 : 0.0;
    const double span = 1.0 - base_off;
    const auto map_overall = [&](double rel) {
      return base_off + span * std::clamp(rel, 0.0, 1.0);
    };

    LmRequest lm_req;
    if (has_continuation) {
      const bool instruct_unchanged = request.instruct.empty() ||
                                      request.instruct == src->user_instruct ||
                                      request.instruct == src->caption;
      lm_req.caption = instruct_unchanged ? src->caption : request.instruct;
    } else {
      lm_req.caption = request.instruct.empty() ? "melodic expressive music"
                                                : request.instruct;
    }
    lm_req.lyrics = request.text;

    const bool has_explicit_dur = request.max_new_tokens >= 125 &&
                                  request.max_new_tokens <= 15000 &&
                                  request.max_new_tokens != 3000;
    if (has_continuation) {
      const double cut_sec =
          static_cast<double>(cut_frame) / kSampleRateFramesPerSec;
      const double src_sec = static_cast<double>(src->music_tokens.size()) /
                             kSampleRateFramesPerSec;
      if (has_explicit_dur) {
        const float req_sec = static_cast<float>(request.max_new_tokens) /
                              static_cast<float>(kSampleRateFramesPerSec);
        if (req_sec <= cut_sec + 1.0) {
          if (error != nullptr) {
            *error = "requested total duration must exceed cut point";
          }
          return false;
        }
        lm_req.duration_seconds = std::min(600.0f, req_sec);
      } else if (is_extend) {
        lm_req.duration_seconds =
            std::min(600.0f, static_cast<float>(cut_sec + 30.0));
      } else {
        lm_req.duration_seconds =
            std::clamp(static_cast<float>(std::max(src_sec, cut_sec + 15.0)),
                       5.0f, 600.0f);
      }
      if (!request.language.empty() && request.language != "auto" &&
          request.language != "english") {
        lm_req.language = request.language;
      } else if (!src->metadata.language.empty()) {
        lm_req.language = src->metadata.language;
      }
      lm_req.use_abc = src->use_abc;
      lm_req.seed = request.sampling.seed;

      LmContinuationInput cont;
      cont.resolved_plan = src->resolved_plan;
      cont.metadata = src->metadata;
      cont.use_abc = src->use_abc;
      cont.abc_score = src->abc_score;
      cont.prefix_music_tokens.assign(src->music_tokens.begin(),
                                      src->music_tokens.begin() + cut_frame);
      const int target_frames = static_cast<int>(
          std::floor(*lm_req.duration_seconds * kSampleRateFramesPerSec));
      const int added_frames = std::max(25, target_frames - cut_frame);
      cont.min_new_tokens = std::max(25, (added_frames * 3) / 4);
      lm_req.continuation = std::move(cont);
    } else {
      // audio_tts_api defaults max_new_tokens to 32768 (HTTP) and gufo speak
      // to 3000. Values in [125, 15000] excluding sentinel 3000 specify 25 Hz
      // target duration.
      if (has_explicit_dur) {
        lm_req.duration_seconds = static_cast<float>(request.max_new_tokens) /
                                  static_cast<float>(kSampleRateFramesPerSec);
      } else if (IsInstrumentalLyric(request.text)) {
        lm_req.duration_seconds = 30.0f;
      }
      // audio_tts_api defaults omitted language to "english"; let LM/script
      // detect non-English lyrics (e.g. Bengali/Hindi/Japanese) unless explicit
      // ISO code given.
      if (!request.language.empty() && request.language != "auto" &&
          request.language != "english") {
        lm_req.language = request.language;
      }
      lm_req.use_abc = true;
      lm_req.seed = request.sampling.seed;
    }

    std::fprintf(
        stderr,
        "[ace-music-v1-flash] synth start mode=%s cut_frame=%d "
        "target_dur=%.1fs seed=%u\n",
        has_continuation ? (is_extend ? "extend" : "cut_regen") : "generate",
        cut_frame, lm_req.duration_seconds.value_or(0.0f),
        static_cast<unsigned>(lm_req.seed));
    std::fflush(stderr);

    LmResult lm_res;
    auto lm_progress = [&](const char* stage, int done, int total,
                           double tok_per_sec) {
      const double frac =
          (total > 0) ? std::clamp(static_cast<double>(done) / total, 0.0, 1.0)
                      : 0.0;
      char detail[128];
      double rel = 0.0;
      if (std::strcmp(stage, "plan") == 0) {
        std::snprintf(detail, sizeof(detail), "planning (%d tok, %.1f tok/s)",
                      done, tok_per_sec);
        rel = 0.05 * frac;
      } else if (std::strcmp(stage, "abc") == 0) {
        std::snprintf(detail, sizeof(detail),
                      "composing score (%d tok, %.1f tok/s)", done,
                      tok_per_sec);
        rel = 0.05 + 0.10 * frac;
      } else {
        std::snprintf(detail, sizeof(detail),
                      "%d/%d tokens (%.1fs/%.1fs, %.1f tok/s)", done, total,
                      static_cast<double>(done) / kSampleRateFramesPerSec,
                      static_cast<double>(total) / kSampleRateFramesPerSec,
                      tok_per_sec);
        rel = has_continuation ? (0.55 * frac) : (0.15 + 0.53 * frac);
      }
      emit_progress(stage, detail, map_overall(rel), frac);
    };
    if (!lm_.Generate(lm_req, &lm_res, error, is_cancelled, lm_progress))
      return false;
    const auto t2 = std::chrono::steady_clock::now();

    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }

    const int frames = static_cast<int>(lm_res.music_tokens.size());
    if (has_continuation && frames <= cut_frame) {
      if (error != nullptr) {
        *error =
            "continuation produced no frames beyond cut point (reached "
            "maximum context length)";
      }
      return false;
    }

    DitCondition cond;
    cond.caption = lm_res.metadata.caption.empty() ? lm_req.caption
                                                   : lm_res.metadata.caption;
    cond.lyrics =
        IsInstrumentalLyric(request.text) ? "[Instrumental]" : request.text;
    cond.duration_seconds = static_cast<float>(frames) /
                            static_cast<float>(kSampleRateFramesPerSec);
    cond.bpm = lm_res.metadata.has_bpm ? lm_res.metadata.bpm : 0;
    cond.keyscale = lm_res.metadata.keyscale;
    cond.timesignature = lm_res.metadata.timesignature;
    cond.vocal_language = lm_res.metadata.language;

    auto dit_progress = [&](int win_done, int total_wins, int step_done,
                            int total_steps) {
      const double win_frac =
          (total_steps > 0) ? (static_cast<double>(step_done) / total_steps)
                            : 0.0;
      const double frac =
          (total_wins > 0)
              ? std::clamp(
                    (static_cast<double>(std::min(win_done, total_wins - 1)) +
                     (win_done >= total_wins ? 1.0 : win_frac)) /
                        total_wins,
                    0.0, 1.0)
              : 1.0;
      char detail[96];
      const int cur_win = std::min(win_done + 1, std::max(1, total_wins));
      std::snprintf(detail, sizeof(detail), "window %d/%d (step %d/%d)",
                    cur_win, total_wins, step_done, total_steps);
      const double start_rel = has_continuation ? 0.55 : 0.68;
      const double end_rel = has_continuation ? 0.85 : 0.90;
      emit_progress("dit", detail,
                    map_overall(start_rel + (end_rel - start_rel) * frac),
                    frac);
    };

    std::vector<float> latents;
    if (!dit_.GenerateLatents(
            lm_res.music_tokens, cond, lm_req.seed, cfg_.dit.default_steps,
            &latents, error, is_cancelled,
            (has_continuation && cut_frame > 0) ? src->latents.data() : nullptr,
            has_continuation ? cut_frame : 0, has_continuation && is_extend,
            dit_progress)) {
      return false;
    }
    const auto t3 = std::chrono::steady_clock::now();

    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }

    auto dec_progress = [&](int done, int total) {
      const double frac =
          (total > 0) ? std::clamp(static_cast<double>(done) / total, 0.0, 1.0)
                      : 1.0;
      char detail[64];
      std::snprintf(detail, sizeof(detail), "chunk %d/%d", done, total);
      const double start_rel = has_continuation ? 0.85 : 0.90;
      emit_progress("decoder", detail,
                    map_overall(start_rel + (1.0 - start_rel) * frac), frac);
    };

    const int spl = cfg_.decoder.samples_per_latent;
    const std::size_t out_samples = static_cast<std::size_t>(frames) * spl;
    std::vector<float> raw_mono;
    std::vector<float> raw_stereo;
    if (has_continuation && cut_frame > 0) {
      const int redo = is_extend ? std::min(cut_frame, kRedoFrames) : 0;
      const int blend_start_frame = cut_frame - redo;
      const int decode_start =
          std::max(0, blend_start_frame - kDecodeMarginFrames);
      std::fprintf(stderr,
                   "[ace-music-v1-flash] decoding continuation slice "
                   "frames=[%d..%d) (cut=%d redo=%d)\n",
                   decode_start, frames, cut_frame, redo);
      std::fflush(stderr);
      std::vector<float> tail_stereo;
      if (!decoder_.Decode(
              latents.data() + static_cast<std::size_t>(decode_start) *
                                   cfg_.decoder.latent_channels,
              frames - decode_start, &tail_stereo, error, is_cancelled,
              dec_progress)) {
        return false;
      }
      const std::size_t tail_samples = tail_stereo.size() / 2;
      std::vector<float> tail_raw(tail_samples);
      for (std::size_t i = 0; i < tail_samples; ++i) {
        tail_raw[i] = 0.5f * (tail_stereo[i * 2] + tail_stereo[i * 2 + 1]);
      }

      std::size_t fade_beg = 0;
      std::size_t fade_end = 0;
      if (is_extend && redo > 0) {
        fade_beg = static_cast<std::size_t>(blend_start_frame) * spl;
        fade_end = static_cast<std::size_t>(cut_frame) * spl;
      } else {
        const std::size_t cut_sample =
            static_cast<std::size_t>(cut_frame) * spl;
        const std::size_t fade_len = std::min<std::size_t>(
            cut_sample, static_cast<std::size_t>(kCutFadeFrames) * spl);
        fade_beg = cut_sample - fade_len;
        fade_end = cut_sample;
      }

      raw_mono.resize(out_samples);
      std::memcpy(raw_mono.data(), src->raw_mono.data(),
                  fade_beg * sizeof(float));
      const bool have_src_stereo =
          src->raw_stereo.size() >= fade_end * 2 &&
          tail_stereo.size() >= (out_samples -
                                 static_cast<std::size_t>(decode_start) * spl) *
                                    2;
      if (have_src_stereo) {
        raw_stereo.resize(out_samples * 2);
        std::memcpy(raw_stereo.data(), src->raw_stereo.data(),
                    fade_beg * 2 * sizeof(float));
      }
      const std::size_t decode_sample_off =
          static_cast<std::size_t>(decode_start) * spl;
      const std::size_t fade_span = fade_end - fade_beg;
      for (std::size_t s = fade_beg; s < fade_end; ++s) {
        const double u =
            (fade_span > 1)
                ? static_cast<double>(s - fade_beg) /
                      static_cast<double>(fade_span - 1)
                : 1.0;
        const float alpha = static_cast<float>(0.5 * (1.0 - std::cos(kPi * u)));
        const float old_s = src->raw_mono[s];
        const float new_s = tail_raw[s - decode_sample_off];
        raw_mono[s] = old_s + alpha * (new_s - old_s);
        if (have_src_stereo) {
          const std::size_t ds = (s - decode_sample_off) * 2;
          const float old_l = src->raw_stereo[s * 2];
          const float old_r = src->raw_stereo[s * 2 + 1];
          raw_stereo[s * 2] = old_l + alpha * (tail_stereo[ds] - old_l);
          raw_stereo[s * 2 + 1] = old_r + alpha * (tail_stereo[ds + 1] - old_r);
        }
      }
      if (out_samples > fade_end) {
        std::memcpy(raw_mono.data() + fade_end,
                    tail_raw.data() + (fade_end - decode_sample_off),
                    (out_samples - fade_end) * sizeof(float));
        if (have_src_stereo) {
          std::memcpy(raw_stereo.data() + fade_end * 2,
                      tail_stereo.data() + (fade_end - decode_sample_off) * 2,
                      (out_samples - fade_end) * 2 * sizeof(float));
        }
      }
    } else {
      std::vector<float> stereo;
      if (!decoder_.Decode(latents.data(), frames, &stereo, error, is_cancelled,
                           dec_progress))
        return false;
      raw_mono.resize(out_samples);
      for (std::size_t i = 0; i < out_samples; ++i) {
        raw_mono[i] = 0.5f * (stereo[i * 2] + stereo[i * 2 + 1]);
      }
      raw_stereo = std::move(stereo);
    }
    const auto t4 = std::chrono::steady_clock::now();
    emit_progress("done", "complete", 1.0, 1.0);

    auto ms = [](auto a, auto b) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(b - a)
          .count();
    };
    std::fprintf(stderr,
                 "[ace-music-v1-flash] frames=%d cut=%d bpm=%d key=\"%s\" "
                 "lang=\"%s\" timing_ms load=%lld lm=%lld dit=%lld "
                 "decoder=%lld\n",
                 frames, cut_frame, lm_res.metadata.bpm,
                 lm_res.metadata.keyscale.c_str(),
                 lm_res.metadata.language.c_str(), ms(t0, t1), ms(t1, t2),
                 ms(t2, t3), ms(t3, t4));
    std::fflush(stderr);

    auto rec = std::make_shared<MusicSessionRecord>();
    rec->id = NextSessionId();
    rec->user_instruct =
        request.instruct.empty()
            ? (has_continuation ? src->user_instruct : std::string{})
            : request.instruct;
    rec->caption = cond.caption;
    rec->lyrics = lm_req.lyrics;
    rec->resolved_plan = std::move(lm_res.resolved_plan);
    rec->metadata = lm_res.metadata;
    rec->use_abc = !lm_res.abc_score.empty();
    rec->abc_score = std::move(lm_res.abc_score);
    rec->seed = lm_req.seed;
    rec->music_tokens = std::move(lm_res.music_tokens);
    rec->latents = std::move(latents);
    rec->raw_mono = raw_mono;
    rec->raw_stereo = raw_stereo;

    result->sample_rate = SampleRate();
    result->code_groups = 1;
    result->codes = rec->music_tokens;
    result->sample_count = out_samples;
    result->samples = std::move(raw_mono);
    result->stereo_samples = std::move(raw_stereo);
    result->session_id = rec->id;
    result->metadata_json = BuildMetadataJson(
        rec->id, has_continuation ? src->id : std::string{}, rec->metadata,
        rec->caption, frames, cut_frame, has_continuation && is_extend);

    float peak = 0.0f;
    for (float s : result->samples)
      peak = std::max(peak, std::abs(s));
    for (float s : result->stereo_samples)
      peak = std::max(peak, std::abs(s));
    if (peak > kPeakCeiling) {
      const float inv = kPeakCeiling / peak;
      for (float& s : result->samples)
        s *= inv;
      for (float& s : result->stereo_samples)
        s *= inv;
    }

    SaveSession(std::move(rec));
    return true;
  }

private:
  bool EnsureLoaded(std::string* error,
                    const std::function<void(const char*, double)>& on_load =
                        {}) {
    std::lock_guard<std::mutex> lock(mu_);
    if (loaded_)
      return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (on_load)
      on_load("decoder (1/3)", 0.05);
    if (!decoder_.Load(cfg_.decoder_dir, cfg_.decoder, error))
      return false;
    const auto t1 = std::chrono::steady_clock::now();
    if (on_load)
      on_load("LM (2/3)", 0.25);
    if (!lm_.Load(cfg_.lm_dir, cfg_.lm, cfg_.loop, error))
      return false;
    const auto t2 = std::chrono::steady_clock::now();
    if (on_load)
      on_load("DiT (3/3)", 0.65);
    if (!dit_.Load(cfg_.dit_dir, cfg_.dit, error))
      return false;
    const auto t3 = std::chrono::steady_clock::now();
    if (on_load)
      on_load("ready", 1.0);
    auto ms = [](auto a, auto b) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(b - a)
          .count();
    };
    std::fprintf(stderr,
                 "[ace-music-v1-flash] loaded model in %lld ms "
                 "(decoder=%lld lm=%lld dit=%lld)\n",
                 ms(t0, t3), ms(t0, t1), ms(t1, t2), ms(t2, t3));
    std::fflush(stderr);
    loaded_ = true;
    return true;
  }

  std::string NextSessionId() {
    const std::uint64_t seq = next_id_.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t now = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    char buf[40];
    std::snprintf(buf, sizeof(buf), "m%llu_%08llx",
                  static_cast<unsigned long long>(seq),
                  static_cast<unsigned long long>(now & 0xFFFFFFFFULL));
    return std::string(buf);
  }

  std::shared_ptr<const MusicSessionRecord> FindSession(const std::string& id) {
    std::lock_guard<std::mutex> lock(session_mu_);
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
      if ((*it)->id == id) {
        auto hit = *it;
        sessions_.erase(it);
        sessions_.push_back(hit);
        return hit;
      }
    }
    return nullptr;
  }

  void SaveSession(std::shared_ptr<const MusicSessionRecord> rec) {
    std::lock_guard<std::mutex> lock(session_mu_);
    sessions_.push_back(std::move(rec));
    std::size_t total_bytes = 0;
    for (const auto& s : sessions_)
      total_bytes += s->ApproxBytes();
    while (sessions_.size() > kMaxStoredSessions ||
           (sessions_.size() > 1 && total_bytes > kMaxSessionStoreBytes)) {
      total_bytes -= sessions_.front()->ApproxBytes();
      sessions_.erase(sessions_.begin());
    }
  }

  ModelConfig cfg_;
  std::mutex mu_;
  bool loaded_ = false;
  EarVae2Decoder decoder_;
  Qwen35LoopLm lm_;
  FlashDit dit_;

  std::mutex session_mu_;
  std::vector<std::shared_ptr<const MusicSessionRecord>> sessions_;
  std::atomic<std::uint64_t> next_id_{1};
};

}  // namespace

}  // namespace gufo::models::ace_music_v1_flash

void ace_music_v1_flash_provider_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::ace_music_v1_flash;
  registry.AddTtsProvider({
      .id = "ace-music-v1-flash",
      .probe = &ProbeAceMusicV1Flash,
      .resolve = &ResolveAceMusicV1FlashArtifacts,
      .create =
          [](const std::string& model_root, std::uint64_t,
             std::string* error) -> std::unique_ptr<gufo::ext::TtsRunner> {
        auto cfg = LoadModelConfigFromPath(model_root);
        if (!cfg.has_value() || !IsSupportedModelConfig(*cfg)) {
          if (error != nullptr)
            *error = "invalid ACE-Music-V1-Flash directory: " + model_root;
          return nullptr;
        }
        return std::make_unique<AceMusicFlashRunner>(std::move(*cfg));
      },
  });
}
