#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/tts.hpp>
#include <memory>
#include <mutex>
#include <optional>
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

    const auto t0 = std::chrono::steady_clock::now();
    if (!EnsureLoaded(error))
      return false;
    const auto t1 = std::chrono::steady_clock::now();
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }

    LmRequest lm_req;
    lm_req.caption = request.instruct.empty() ? "melodic expressive music"
                                              : request.instruct;
    lm_req.lyrics = request.text;
    // audio_tts_api defaults max_new_tokens to 32768 (HTTP) and gufo speak to
    // 3000. Values in [125, 15000] excluding sentinel 3000 specify 25 Hz target
    // duration.
    if (request.max_new_tokens >= 125 && request.max_new_tokens <= 15000 &&
        request.max_new_tokens != 3000) {
      lm_req.duration_seconds =
          static_cast<float>(request.max_new_tokens) / 25.0f;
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

    LmResult lm_res;
    if (!lm_.Generate(lm_req, &lm_res, error, is_cancelled))
      return false;
    const auto t2 = std::chrono::steady_clock::now();

    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }

    DitCondition cond;
    cond.caption = lm_res.metadata.caption.empty() ? lm_req.caption
                                                   : lm_res.metadata.caption;
    cond.lyrics =
        IsInstrumentalLyric(request.text) ? "[Instrumental]" : request.text;
    cond.duration_seconds =
        static_cast<float>(lm_res.music_tokens.size()) / 25.0f;
    cond.bpm = lm_res.metadata.has_bpm ? lm_res.metadata.bpm : 0;
    cond.keyscale = lm_res.metadata.keyscale;
    cond.timesignature = lm_res.metadata.timesignature;
    cond.vocal_language = lm_res.metadata.language;

    std::vector<float> latents;
    if (!dit_.GenerateLatents(lm_res.music_tokens, cond, lm_req.seed,
                              cfg_.dit.default_steps, &latents, error,
                              is_cancelled)) {
      return false;
    }
    const auto t3 = std::chrono::steady_clock::now();

    if (is_cancelled && is_cancelled()) {
      if (error != nullptr)
        *error = "cancelled";
      return false;
    }

    std::vector<float> stereo;
    const int frames = static_cast<int>(lm_res.music_tokens.size());
    if (!decoder_.Decode(latents.data(), frames, &stereo, error))
      return false;
    const auto t4 = std::chrono::steady_clock::now();

    auto ms = [](auto a, auto b) {
      return std::chrono::duration_cast<std::chrono::milliseconds>(b - a)
          .count();
    };
    std::fprintf(stderr,
                 "[ace-music-v1-flash] frames=%d bpm=%d key=\"%s\" lang=\"%s\" "
                 "timing_ms load=%lld lm=%lld dit=%lld decoder=%lld\n",
                 frames, lm_res.metadata.bpm, lm_res.metadata.keyscale.c_str(),
                 lm_res.metadata.language.c_str(), ms(t0, t1), ms(t1, t2),
                 ms(t2, t3), ms(t3, t4));

    const std::size_t out_samples = stereo.size() / 2;
    result->sample_rate = SampleRate();
    result->code_groups = 0;
    result->sample_count = out_samples;
    result->samples.resize(out_samples);

    float peak = 0.0f;
    for (std::size_t i = 0; i < out_samples; ++i) {
      const float mono = 0.5f * (stereo[i * 2] + stereo[i * 2 + 1]);
      result->samples[i] = mono;
      peak = std::max(peak, std::abs(mono));
    }
    if (peak > 1.0f) {
      const float inv = 1.0f / peak;
      for (float& s : result->samples)
        s *= inv;
    }
    return true;
  }

private:
  bool EnsureLoaded(std::string* error) {
    std::lock_guard<std::mutex> lock(mu_);
    if (loaded_)
      return true;
    if (!decoder_.Load(cfg_.decoder_dir, cfg_.decoder, error))
      return false;
    if (!lm_.Load(cfg_.lm_dir, cfg_.lm, cfg_.loop, error))
      return false;
    if (!dit_.Load(cfg_.dit_dir, cfg_.dit, error))
      return false;
    loaded_ = true;
    return true;
  }

  ModelConfig cfg_;
  std::mutex mu_;
  bool loaded_ = false;
  EarVae2Decoder decoder_;
  Qwen35LoopLm lm_;
  FlashDit dit_;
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
