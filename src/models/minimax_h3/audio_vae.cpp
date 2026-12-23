#include "src/models/minimax_h3/audio_vae.hpp"

#include <algorithm>
#include <utility>

namespace gufo::minimax_h3 {

bool HasAudioVaeEncoderWeights(const ModelInventory& inventory) noexcept {
  return inventory.FindTensor("encoder.block.0.weight_v") != nullptr &&
         inventory.FindTensor("mean_proj.weight") != nullptr;
}

bool AudioVaeEncoder::EncodeChunked(
    const AudioWaveform& waveform, int window_latent_frames,
    int left_context_latent_frames, const CancellationToken* cancellation,
    std::vector<float>* normalized_rows, int* out_latent_frames,
    AudioVaeTelemetry* telemetry, std::string* error) {
  if (normalized_rows == nullptr || out_latent_frames == nullptr ||
      waveform.sample_rate != kH3AudioVaeSampleRate ||
      (waveform.channels != 1 &&
       waveform.channels != kH3AudioVaeStereoChannels) ||
      waveform.samples < 1 || window_latent_frames < 16 ||
      left_context_latent_frames < 0) {
    if (error != nullptr) {
      *error = "invalid MiniMax H3 chunked AudioVAE encode arguments";
    }
    return false;
  }
  const int hop = kH3AudioVaeHopLength;
  const int total_latent_frames = (waveform.samples + hop - 1) / hop;
  if (total_latent_frames <= window_latent_frames) {
    return Encode(waveform, cancellation, normalized_rows, out_latent_frames,
                  telemetry, error);
  }
  normalized_rows->assign(
      static_cast<std::size_t>(kH3AudioVaeStereoChannels) *
          static_cast<std::size_t>(total_latent_frames) *
          static_cast<std::size_t>(kH3AudioVaeLatentChannels),
      0.0F);
  AudioVaeTelemetry accum{};
  int cursor = 0;
  while (cursor < total_latent_frames) {
    const int step_frames =
        std::min(window_latent_frames, total_latent_frames - cursor);
    const int ctx_frames = std::min(left_context_latent_frames, cursor);
    const int win_start_frame = cursor - ctx_frames;
    const int win_frames = ctx_frames + step_frames;
    const int start_sample = win_start_frame * hop;
    const int end_sample =
        std::min(waveform.samples, (win_start_frame + win_frames) * hop);
    const int chunk_samples = end_sample - start_sample;
    AudioWaveform chunk;
    chunk.channels = waveform.channels;
    chunk.sample_rate = waveform.sample_rate;
    chunk.samples = chunk_samples;
    chunk.pcm.resize(static_cast<std::size_t>(chunk.channels) * chunk_samples);
    for (int ch = 0; ch < chunk.channels; ++ch) {
      const float* src = waveform.pcm.data() +
                         static_cast<std::size_t>(ch) * waveform.samples +
                         start_sample;
      float* dst =
          chunk.pcm.data() + static_cast<std::size_t>(ch) * chunk_samples;
      std::copy_n(src, chunk_samples, dst);
    }
    std::vector<float> chunk_rows;
    int chunk_latents = 0;
    AudioVaeTelemetry chunk_tel{};
    if (!Encode(chunk, cancellation, &chunk_rows, &chunk_latents, &chunk_tel,
                error)) {
      normalized_rows->clear();
      return false;
    }
    if (chunk_latents != win_frames) {
      if (error != nullptr) {
        *error = "MiniMax H3 chunked AudioVAE latent frame mismatch";
      }
      normalized_rows->clear();
      return false;
    }
    for (int ch = 0; ch < kH3AudioVaeStereoChannels; ++ch) {
      const std::size_t src_off =
          (static_cast<std::size_t>(ch) * chunk_latents + ctx_frames) *
          kH3AudioVaeLatentChannels;
      const std::size_t dst_off =
          (static_cast<std::size_t>(ch) * total_latent_frames + cursor) *
          kH3AudioVaeLatentChannels;
      std::copy_n(
          chunk_rows.data() + src_off,
          static_cast<std::size_t>(step_frames) * kH3AudioVaeLatentChannels,
          normalized_rows->data() + dst_off);
    }
    accum.decode_ms += chunk_tel.decode_ms;
    accum.dispatches += chunk_tel.dispatches;
    accum.peak_live_bytes =
        std::max(accum.peak_live_bytes, chunk_tel.peak_live_bytes);
    cursor += step_frames;
  }
  *out_latent_frames = total_latent_frames;
  if (telemetry != nullptr) {
    *telemetry = accum;
  }
  return true;
}

#if !defined(ENGINE_ENABLE_HIP)

struct AudioVaeDecoder::Impl {};

AudioVaeDecoder::AudioVaeDecoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AudioVaeDecoder::~AudioVaeDecoder() = default;
AudioVaeDecoder::AudioVaeDecoder(AudioVaeDecoder&&) noexcept = default;
AudioVaeDecoder& AudioVaeDecoder::operator=(AudioVaeDecoder&&) noexcept =
    default;

std::unique_ptr<AudioVaeDecoder> AudioVaeDecoder::Create(
    const ModelInventory&, int, const CancellationToken*, AudioVaeTelemetry*,
    std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE requires a HIP-enabled build";
  }
  return nullptr;
}

bool AudioVaeDecoder::Decode(std::span<const float>, const CancellationToken*,
                             AudioVaeProgress, void*, AudioWaveform*,
                             AudioVaeTelemetry*, std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE requires a HIP-enabled build";
  }
  return false;
}

int AudioVaeDecoder::latent_frames() const noexcept {
  return 0;
}
int AudioVaeDecoder::samples() const noexcept {
  return 0;
}

struct AudioVaeEncoder::Impl {};

AudioVaeEncoder::AudioVaeEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AudioVaeEncoder::~AudioVaeEncoder() = default;
AudioVaeEncoder::AudioVaeEncoder(AudioVaeEncoder&&) noexcept = default;
AudioVaeEncoder& AudioVaeEncoder::operator=(AudioVaeEncoder&&) noexcept =
    default;

std::unique_ptr<AudioVaeEncoder> AudioVaeEncoder::Create(
    const ModelInventory&, const CancellationToken*, AudioVaeTelemetry*,
    std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE requires a HIP-enabled build";
  }
  return nullptr;
}

bool AudioVaeEncoder::Encode(const AudioWaveform&, const CancellationToken*,
                             std::vector<float>*, int*, AudioVaeTelemetry*,
                             std::string* error) {
  if (error != nullptr) {
    *error = "MiniMax H3 AudioVAE requires a HIP-enabled build";
  }
  return false;
}

#endif

}  // namespace gufo::minimax_h3
