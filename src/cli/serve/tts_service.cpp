#include "src/cli/serve/tts_service.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/cancellable_gate.hpp"

namespace gufo::server {
namespace {

constexpr std::uint32_t kMaximumSampleRate = 192000;
constexpr std::size_t kMaxRetainedJobs = 8;
constexpr std::size_t kMaxRetainedAudioBytes = 256ULL << 20U;

struct AsyncJobRecord {
  std::string id;
  std::chrono::steady_clock::time_point created_at{
      std::chrono::steady_clock::now()};
  std::chrono::steady_clock::time_point finished_at{};
  bool finished{false};
  std::atomic<bool> cancel_requested{false};
  std::string status{"queued"};
  std::string stage{"queued"};
  std::string detail{"waiting for GPU"};
  double progress{0.0};
  double stage_progress{0.0};
  std::string error;
  std::string session_id;
  std::string metadata_json;
  std::string wav_bytes;
  std::uint32_t sample_rate{0};
  std::size_t codec_steps{0};
  std::thread worker;
};

std::string ModelId(ext::TtsVariant variant) {
  switch (variant) {
    case ext::TtsVariant::kBase:
      return "qwen3-tts-12hz-1.7b-base";
    case ext::TtsVariant::kVoiceDesign:
      return "qwen3-tts-12hz-1.7b-voice-design";
    case ext::TtsVariant::kCustomVoice:
      return "qwen3-tts-12hz-1.7b-customvoice";
    case ext::TtsVariant::kUnsupported:
      break;
  }
  return {};
}

}  // namespace

struct TtsService::Impl {
  explicit Impl(TtsServiceOptions supplied) : options(std::move(supplied)) {
    const ext::TtsProvider* provider = nullptr;
    if (!options.model_root.empty()) {
      provider = ext::ProbeTtsProvider(options.model_root.string());
    }
    if (!provider && !options.model_id.empty()) {
      provider = ext::FindTtsProvider(options.model_id);
    }

    if (options.validate_model) {
      if (!provider || !provider->probe ||
          !provider->probe(options.model_root.string())) {
        initialization_error =
            "Qwen3-TTS service requires a supported 1.7B model";
        return;
      }
    }

    if (!options.runner) {
      if (!provider || (!provider->create && !provider->create_with_options)) {
        initialization_error = "TTS provider not available for model: " +
                               options.model_root.string();
        return;
      }
      if (provider->create_with_options)
        native_runtime = provider->create_with_options(
            {.model_root = options.model_root.string(),
             .maximum_context_tokens = options.native_context_tokens,
             .projector_path = options.projector_path.string(),
             .provider_options = options.provider_options},
            &initialization_error);
      else if (!options.projector_path.empty())
        initialization_error =
            "this TTS model does not take a projector sidecar";
      else
        native_runtime = provider->create(options.model_root.string(),
                                          options.native_context_tokens,
                                          &initialization_error);
      if (native_runtime == nullptr) {
        return;
      }
      options.sample_rate = native_runtime->SampleRate();
      options.variant = native_runtime->Variant();
      if (!options.conditioning.has_value()) {
        options.conditioning = native_runtime->Conditioning();
      }
      options.concurrent = options.concurrent || native_runtime->Concurrent();
      if (options.model_id.empty())
        options.model_id = native_runtime->ModelId();
      if (options.voices.empty()) {
        options.voices = native_runtime->Voices();
      }
      options.runner = [this](const ext::SynthesisRequest& request,
                              const ext::CancellationCheck& is_cancelled,
                              ext::SynthesisResult* result,
                              std::string* error) {
        return native_runtime->Synthesize(request, is_cancelled, result, error);
      };
    }

    if (options.sample_rate == 0 || options.sample_rate > kMaximumSampleRate) {
      initialization_error = "invalid TTS output sample rate";
      return;
    }
    if (!options.conditioning.has_value()) {
      options.conditioning =
          ext::DefaultTtsConditioningCapabilities(options.variant);
    }
    const auto& cond = *options.conditioning;
    if (!cond.unconditioned &&
        cond.reference_audio == ext::TtsConditioningMode::kUnsupported &&
        !cond.reference_presets) {
      initialization_error =
          "TTS provider does not support any synthesis conditioning mode";
      return;
    }
    if (cond.unconditioned &&
        cond.reference_audio == ext::TtsConditioningMode::kRequired) {
      initialization_error =
          "TTS provider cannot require reference audio when unconditioned "
          "synthesis is enabled";
      return;
    }

    if (options.model_id.empty()) {
      options.model_id = ModelId(options.variant);
    }
    if (options.voices.empty()) {
      if (!cond.default_voice.empty()) {
        options.voices.push_back(cond.default_voice);
      } else if (cond.instructions == ext::TtsConditioningMode::kRequired) {
        options.voices.push_back("voice-design");
      } else if (cond.reference_audio !=
                 ext::TtsConditioningMode::kUnsupported) {
        options.voices.push_back("voice-clone");
      }
    }
    if (!options.voice_presets.empty() && !cond.reference_presets) {
      initialization_error =
          "voice presets require a TTS model that supports reference "
          "presets";
      return;
    }
    for (const auto& [name, unused] : options.voice_presets) {
      (void)unused;
      if (std::ranges::find(options.voices, name) == options.voices.end()) {
        options.voices.push_back(name);
      }
    }
    std::ranges::sort(options.voices);
    ready = true;
  }

  ~Impl() {
    std::vector<std::shared_ptr<AsyncJobRecord>> to_join;
    {
      std::lock_guard<std::mutex> lock(jobs_mu);
      for (auto& j : jobs) {
        j->cancel_requested.store(true, std::memory_order_release);
        to_join.push_back(j);
      }
    }
    for (auto& j : to_join) {
      if (j->worker.joinable())
        j->worker.join();
    }
  }

  TtsJobSnapshot MakeSnapshot(const AsyncJobRecord& j) const {
    const auto end =
        j.finished ? j.finished_at : std::chrono::steady_clock::now();
    TtsJobSnapshot snap;
    snap.id = j.id;
    snap.status = j.status;
    snap.stage = j.stage;
    snap.detail = j.detail;
    snap.progress = j.progress;
    snap.stage_progress = j.stage_progress;
    snap.elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          end - j.created_at)
                          .count();
    snap.error = j.error;
    snap.session_id = j.session_id;
    snap.metadata_json = j.metadata_json;
    snap.audio_bytes = j.wav_bytes.size();
    snap.sample_rate = j.sample_rate;
    snap.codec_steps = j.codec_steps;
    return snap;
  }

  void PruneJobsLocked() {
    std::size_t total_audio = 0;
    for (const auto& j : jobs)
      total_audio += j->wav_bytes.size();
    for (auto it = jobs.begin();
         it != jobs.end() &&
         (jobs.size() > kMaxRetainedJobs || total_audio > kMaxRetainedAudioBytes);) {
      if ((*it)->finished) {
        total_audio -= (*it)->wav_bytes.size();
        if ((*it)->worker.joinable())
          (*it)->worker.join();
        it = jobs.erase(it);
      } else {
        ++it;
      }
    }
  }

  TtsServiceOptions options;
  std::unique_ptr<ext::TtsRunner> native_runtime;
  std::string initialization_error;
  core::CancellableGate generation_gate;
  bool ready{false};

  mutable std::mutex jobs_mu;
  std::deque<std::shared_ptr<AsyncJobRecord>> jobs;
  std::atomic<std::uint64_t> next_job_seq{1};
};

TtsService::TtsService(TtsServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

TtsService::~TtsService() = default;

bool TtsService::ready() const noexcept {
  return impl_->ready;
}

std::string TtsService::initialization_error() const {
  return impl_->initialization_error;
}

std::string TtsService::model_id() const {
  return impl_->options.model_id;
}

bool TtsService::serves_model(std::string_view name) const {
  return name == model_id() || name == "qwen3-tts" ||
         std::find(impl_->options.model_aliases.begin(),
                   impl_->options.model_aliases.end(),
                   name) != impl_->options.model_aliases.end();
}

const std::vector<std::string>& TtsService::model_aliases() const {
  return impl_->options.model_aliases;
}

std::string TtsService::backend_name() const {
  return "native-hip";
}

std::vector<std::string> TtsService::voices() const {
  return impl_->options.voices;
}

const TtsVoicePreset* TtsService::voice_preset(const std::string& name) const {
  const auto found = impl_->options.voice_presets.find(name);
  return found == impl_->options.voice_presets.end() ? nullptr : &found->second;
}

std::uint32_t TtsService::sample_rate() const noexcept {
  return impl_->options.sample_rate;
}

ext::TtsVariant TtsService::variant() const noexcept {
  return impl_->options.variant;
}

const ext::TtsConditioningCapabilities& TtsService::conditioning()
    const noexcept {
  // Construction always fills `conditioning` before the service can become
  // ready; the fallback only guards use on a service that failed to start.
  static const ext::TtsConditioningCapabilities kNoneSupported{
      /*unconditioned=*/false,
      /*require_voice=*/false,
      /*default_voice=*/{},
      /*reference_audio=*/ext::TtsConditioningMode::kUnsupported,
      /*reference_presets=*/false,
      /*instructions=*/ext::TtsConditioningMode::kUnsupported,
      /*continuation=*/false};
  return impl_->options.conditioning.has_value() ? *impl_->options.conditioning
                                                 : kNoneSupported;
}

bool TtsService::Synthesize(const ext::SynthesisRequest& request,
                            const ext::CancellationCheck& is_cancelled,
                            ext::SynthesisResult* result, std::string* error) {
  if (!impl_->ready) {
    if (error != nullptr) {
      *error = impl_->initialization_error;
    }
    return false;
  }
  const auto run = [&] {
    if (!impl_->options.runner(request, is_cancelled, result, error)) {
      return false;
    }
    if (result == nullptr ||
        result->sample_rate != impl_->options.sample_rate) {
      if (error != nullptr) {
        *error = kInvalidSynthesisResultError;
      }
      if (result)
        *result = {};
      return false;
    }
    return true;
  };
  if (impl_->options.concurrent)
    return run();
  auto lease = impl_->generation_gate.Acquire(is_cancelled, error);
  if (!lease) {
    if (result)
      *result = {};
    return false;
  }
  return run();
}

std::string TtsService::SubmitAsyncJob(
    ext::SynthesisRequest request,
    std::function<std::string(const ext::SynthesisResult&)> encode_wav) {
  auto job = std::make_shared<AsyncJobRecord>();
  const std::uint64_t seq =
      impl_->next_job_seq.fetch_add(1, std::memory_order_relaxed);
  const std::uint64_t now_tick = static_cast<std::uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  char buf[40];
  std::snprintf(buf, sizeof(buf), "mj%llu_%08llx",
                static_cast<unsigned long long>(seq),
                static_cast<unsigned long long>(now_tick & 0xFFFFFFFFULL));
  job->id = buf;
  job->created_at = std::chrono::steady_clock::now();

  {
    std::lock_guard<std::mutex> lock(impl_->jobs_mu);
    impl_->jobs.push_back(job);
    impl_->PruneJobsLocked();
  }

  job->worker = std::thread([this, job, req = std::move(request),
                             encode_wav = std::move(encode_wav)]() mutable {
    {
      std::lock_guard<std::mutex> lock(impl_->jobs_mu);
      job->status = "running";
      job->stage = "starting";
      job->detail = "initializing synthesis";
    }
    req.on_progress = [this, job](const ext::TtsProgress& p) {
      std::lock_guard<std::mutex> lock(impl_->jobs_mu);
      job->stage = p.stage;
      job->detail = p.detail;
      job->progress = p.progress;
      job->stage_progress = p.stage_progress;
    };
    const auto is_cancelled = [job] {
      return job->cancel_requested.load(std::memory_order_acquire);
    };
    ext::SynthesisResult result;
    std::string err;
    const bool ok = Synthesize(req, is_cancelled, &result, &err);
    if (!ok) {
      std::lock_guard<std::mutex> lock(impl_->jobs_mu);
      job->finished = true;
      job->finished_at = std::chrono::steady_clock::now();
      if (is_cancelled()) {
        job->status = "cancelled";
        job->stage = "cancelled";
        job->detail = "cancelled by user";
        job->error = "cancelled";
      } else {
        job->status = "failed";
        job->stage = "failed";
        job->detail = err.empty() ? "generation failed" : err;
        job->error = err.empty() ? "generation failed" : err;
      }
      return;
    }

    {
      std::lock_guard<std::mutex> lock(impl_->jobs_mu);
      job->stage = "encoding";
      job->detail = "encoding WAV audio";
      job->progress = 0.99;
      job->stage_progress = 0.5;
    }
    std::string wav = encode_wav ? encode_wav(result) : std::string{};
    std::lock_guard<std::mutex> lock(impl_->jobs_mu);
    job->finished = true;
    job->finished_at = std::chrono::steady_clock::now();
    if (wav.empty()) {
      job->status = "failed";
      job->stage = "failed";
      job->detail = "produced invalid audio";
      job->error = "produced invalid audio";
      return;
    }
    job->wav_bytes = std::move(wav);
    job->session_id = std::move(result.session_id);
    job->metadata_json = std::move(result.metadata_json);
    job->sample_rate = result.sample_rate;
    job->codec_steps =
        result.codes.size() / std::max<std::uint32_t>(1, result.code_groups);
    job->status = "completed";
    job->stage = "done";
    job->detail = "complete";
    job->progress = 1.0;
    job->stage_progress = 1.0;
    impl_->PruneJobsLocked();
  });

  return job->id;
}

std::optional<TtsJobSnapshot> TtsService::GetAsyncJob(
    std::string_view job_id) const {
  std::lock_guard<std::mutex> lock(impl_->jobs_mu);
  for (const auto& j : impl_->jobs) {
    if (j->id == job_id)
      return impl_->MakeSnapshot(*j);
  }
  return std::nullopt;
}

std::optional<std::pair<TtsJobSnapshot, std::string>>
TtsService::GetAsyncJobAudio(std::string_view job_id) const {
  std::lock_guard<std::mutex> lock(impl_->jobs_mu);
  for (const auto& j : impl_->jobs) {
    if (j->id == job_id) {
      if (j->status != "completed" || j->wav_bytes.empty())
        return std::nullopt;
      return std::make_pair(impl_->MakeSnapshot(*j), j->wav_bytes);
    }
  }
  return std::nullopt;
}

bool TtsService::CancelAsyncJob(std::string_view job_id, bool remove) {
  std::shared_ptr<AsyncJobRecord> target;
  {
    std::lock_guard<std::mutex> lock(impl_->jobs_mu);
    for (auto it = impl_->jobs.begin(); it != impl_->jobs.end(); ++it) {
      if ((*it)->id == job_id) {
        target = *it;
        target->cancel_requested.store(true, std::memory_order_release);
        if (remove && target->finished) {
          if (target->worker.joinable())
            target->worker.join();
          impl_->jobs.erase(it);
        }
        return true;
      }
    }
  }
  return false;
}

}  // namespace gufo::server
