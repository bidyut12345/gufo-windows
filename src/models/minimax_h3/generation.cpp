#include "src/models/minimax_h3/generation.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <gufo/ext/platform/os_info.hpp>
#include <iomanip>
#include <iostream>
#include <list>
#include <mutex>
#include <sstream>
#include <system_error>
#include <utility>

#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/face_refine.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/sha256.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

namespace gufo::minimax_h3 {

std::optional<int> ResolveDurationFrames(std::string_view seconds,
                                         std::string* error) {
  double duration = 0.0;
  const auto [end, status] = std::from_chars(
      seconds.data(), seconds.data() + seconds.size(), duration);
  if (status == std::errc{} && end == seconds.data() + seconds.size() &&
      std::isfinite(duration)) {
    if (duration == 1.0)
      return 22;
    if (duration >= 5.0 && duration <= 300.0) {
      const int frames = AlignFrameCount(
          static_cast<int>(std::ceil(duration * kH3FramesPerSecond)));
      if (frames <= kH3MaximumTotalFrames)
        return frames;
    }
  }
  if (error != nullptr)
    *error =
        "MiniMax H3 seconds must be 1 (diagnostic) or 5..300 with "
        "24-fps VAE alignment fitting within 7213 frames (300.542 seconds)";
  return std::nullopt;
}

namespace {

constexpr std::string_view kModelRevision =
    "42ed227ee7df40d41602854ae760620d6eb651fe";
constexpr std::string_view kReferenceRevision =
    "8974cc055ea9c02fcd14cc27dfda3e1027c05153";

std::uint64_t NextOutputNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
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

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

#if defined(ENGINE_ENABLE_HIP)
using Clock = std::chrono::steady_clock;

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

template<typename Value>
class BoundedCache {
public:
  explicit BoundedCache(std::size_t capacity) : capacity_(capacity) {}

  bool Get(const std::string& key, Value* out) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->first == key) {
        *out = it->second;
        entries_.splice(entries_.begin(), entries_, it);
        return true;
      }
    }
    return false;
  }

  void Put(std::string key, Value value) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->first == key) {
        it->second = std::move(value);
        entries_.splice(entries_.begin(), entries_, it);
        return;
      }
    }
    entries_.emplace_front(std::move(key), std::move(value));
    if (entries_.size() > capacity_) {
      entries_.pop_back();
    }
  }

private:
  std::size_t capacity_;
  std::mutex mutex_;
  std::list<std::pair<std::string, Value>> entries_;
};

BoundedCache<PromptEmbedding>& PromptCache() {
  static BoundedCache<PromptEmbedding> cache(4);
  return cache;
}

BoundedCache<std::vector<float>>& KeyframeLatentCache() {
  static BoundedCache<std::vector<float>> cache(16);
  return cache;
}

std::string HashBytes(std::span<const std::uint8_t> bytes) {
  return Sha256(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size()));
}

std::string HashString(std::string_view text) {
  return Sha256(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(text.data()), text.size()));
}
#endif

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

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  if (path.empty()) {
    SetError(error, "MiniMax H3 output path is empty");
    return false;
  }
  std::error_code filesystem_error;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), filesystem_error);
  }
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 output directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial = path.string() + ".gufo-partial-" +
                                        std::to_string(platform::ProcessId()) +
                                        "-" + std::to_string(NextOutputNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output.write(contents.data(),
                 static_cast<std::streamsize>(contents.size()));
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      SetError(error, "cannot write MiniMax H3 output file");
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    SetError(error, "cannot publish MiniMax H3 output file: " +
                        filesystem_error.message());
    return false;
  }
  return true;
}

bool WriteFramesAtomic(const std::filesystem::path& directory,
                       const VideoFrames& frames,
                       const CancellationToken* cancellation,
                       std::string* error) {
  if (directory.empty() || frames.width < 1 || frames.height < 1 ||
      frames.frame_indices.empty()) {
    SetError(error, "invalid MiniMax H3 frame output");
    return false;
  }
  const std::size_t frame_elements =
      static_cast<std::size_t>(frames.width) * frames.height * 3U;
  if (frames.rgb.size() != frame_elements * frames.frame_indices.size()) {
    SetError(error, "MiniMax H3 frame output geometry differs");
    return false;
  }
  std::error_code filesystem_error;
  const bool exists = std::filesystem::exists(directory, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot inspect MiniMax H3 frame directory: " +
                        filesystem_error.message());
    return false;
  }
  if (exists) {
    SetError(error,
             "MiniMax H3 frame directory already exists; refusing to replace "
             "it");
    return false;
  }
  const std::filesystem::path parent = directory.parent_path().empty()
                                           ? std::filesystem::path(".")
                                           : directory.parent_path();
  std::filesystem::create_directories(parent, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 frame parent directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial =
      parent / (directory.filename().string() + ".gufo-partial-" +
                std::to_string(platform::ProcessId()) + "-" +
                std::to_string(NextOutputNonce()));
  std::filesystem::remove_all(partial, filesystem_error);
  filesystem_error.clear();
  std::filesystem::create_directories(partial, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 partial frame directory: " +
                        filesystem_error.message());
    return false;
  }
  for (std::size_t frame = 0; frame < frames.frame_indices.size(); ++frame) {
    if (IsCancelled(cancellation)) {
      std::filesystem::remove_all(partial, filesystem_error);
      SetError(error, "MiniMax H3 frame publication cancelled");
      return false;
    }
    std::string ppm = "P6\n" + std::to_string(frames.width) + " " +
                      std::to_string(frames.height) + "\n255\n";
    ppm.resize(ppm.size() + frame_elements);
    unsigned char* pixels = reinterpret_cast<unsigned char*>(
        ppm.data() + ppm.size() - frame_elements);
    const float* source = frames.rgb.data() + frame * frame_elements;
    for (std::size_t index = 0; index < frame_elements; ++index) {
      pixels[index] = QuantizeRgb(source[index]);
    }
    std::ostringstream name;
    name << "frame-" << std::setw(4) << std::setfill('0')
         << frames.frame_indices[frame] << ".ppm";
    if (!WriteAtomic(partial / name.str(), ppm, error)) {
      std::filesystem::remove_all(partial, filesystem_error);
      return false;
    }
  }
  if (IsCancelled(cancellation)) {
    std::filesystem::remove_all(partial, filesystem_error);
    SetError(error, "MiniMax H3 frame publication cancelled");
    return false;
  }
  std::filesystem::rename(partial, directory, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove_all(partial, filesystem_error);
    SetError(error, "cannot publish MiniMax H3 frame directory: " +
                        filesystem_error.message());
    return false;
  }
  return true;
}

struct LatentManifestContext {
  const GenerationParameters* parameters{nullptr};
  std::uint64_t seed{0};
  std::string prompt_sha256;
  std::string conditioning_sha256;
};

bool WriteLatentsAtomic(const std::filesystem::path& directory,
                        const GenerationGeometry& geometry,
                        std::span<const float> video,
                        std::span<const float> audio,
                        const LatentManifestContext* context,
                        const CancellationToken* cancellation,
                        std::string* error) {
  const std::size_t expected_video =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(geometry.temporal.video_latent_frames) *
      static_cast<std::size_t>(geometry.latent_height) *
      static_cast<std::size_t>(geometry.latent_width);
  const std::size_t expected_audio =
      kH3AudioLatentChannels * kH3AudioTracks *
      static_cast<std::size_t>(geometry.temporal.audio_latent_frames);
  if (directory.empty() || video.size() != expected_video ||
      audio.size() != expected_audio) {
    SetError(error, "invalid MiniMax H3 latent output");
    return false;
  }
  std::error_code filesystem_error;
  const bool exists = std::filesystem::exists(directory, filesystem_error);
  if (filesystem_error || exists) {
    SetError(error, filesystem_error
                        ? "cannot inspect MiniMax H3 latent directory: " +
                              filesystem_error.message()
                        : "MiniMax H3 latent directory already exists; "
                          "refusing to replace it");
    return false;
  }
  const std::filesystem::path parent = directory.parent_path().empty()
                                           ? std::filesystem::path(".")
                                           : directory.parent_path();
  std::filesystem::create_directories(parent, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 latent parent directory: " +
                        filesystem_error.message());
    return false;
  }
  const std::filesystem::path partial =
      parent / (directory.filename().string() + ".gufo-partial-" +
                std::to_string(platform::ProcessId()) + "-" +
                std::to_string(NextOutputNonce()));
  std::filesystem::remove_all(partial, filesystem_error);
  filesystem_error.clear();
  std::filesystem::create_directories(partial, filesystem_error);
  if (filesystem_error) {
    SetError(error, "cannot create MiniMax H3 partial latent directory: " +
                        filesystem_error.message());
    return false;
  }
  const auto bytes = [](std::span<const float> values) {
    return std::span<const unsigned char>(
        reinterpret_cast<const unsigned char*>(values.data()),
        values.size_bytes());
  };
  const auto write = [&](std::string_view name, std::span<const float> values) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 latent publication cancelled");
      return false;
    }
    const auto payload = bytes(values);
    return WriteAtomic(
        partial / name,
        std::string_view(reinterpret_cast<const char*>(payload.data()),
                         payload.size()),
        error);
  };
  if (!write("video_final.f32", video) || !write("audio_final.f32", audio)) {
    std::filesystem::remove_all(partial, filesystem_error);
    return false;
  }
  std::ostringstream manifest;
  manifest << "{\n"
           << "  \"schema\": \"gufo.minimax-h3-final-latents.v1\",\n"
           << "  \"video\": {\"dtype\": \"F32\", \"shape\": ["
           << kH3VideoLatentChannels << ", "
           << geometry.temporal.video_latent_frames << ", "
           << geometry.latent_height << ", " << geometry.latent_width
           << "], \"bytes\": " << video.size_bytes() << ", \"sha256\": \""
           << Sha256(bytes(video)) << "\"},\n"
           << "  \"audio\": {\"dtype\": \"F32\", \"shape\": ["
           << kH3AudioLatentChannels << ", " << kH3AudioTracks << ", "
           << geometry.temporal.audio_latent_frames
           << "], \"bytes\": " << audio.size_bytes() << ", \"sha256\": \""
           << Sha256(bytes(audio)) << "\"}";
  if (context != nullptr && context->parameters != nullptr) {
    const GenerationParameters& parameters = *context->parameters;
    manifest << ",\n"
             << "  \"model_revision\": \"" << kModelRevision << "\",\n"
             << "  \"reference_revision\": \"" << kReferenceRevision << "\",\n"
             << "  \"seed\": " << context->seed << ",\n"
             << "  \"noise_mode\": \"seeded\",\n"
             << "  \"prompt_sha256\": \"" << EscapeJson(context->prompt_sha256)
             << "\",\n"
             << "  \"conditioning_sha256\": \""
             << EscapeJson(context->conditioning_sha256) << "\",\n"
             << "  \"geometry\": {\"width\": " << geometry.width
             << ", \"height\": " << geometry.height
             << ", \"frames\": " << geometry.temporal.frames << "},\n"
             << "  \"steps\": " << parameters.evaluations << ",\n"
             << "  \"blocks\": " << parameters.active_blocks << ",\n"
             << "  \"reuse_interval\": " << parameters.reuse_interval << ",\n"
             << "  \"attention_kernel\": \""
             << (parameters.row_parallel_attention ? "row_parallel" : "scalar")
             << "\"";
  }
  manifest << "\n}\n";
  if (IsCancelled(cancellation) ||
      !WriteAtomic(partial / "manifest.json", manifest.str(), error)) {
    std::filesystem::remove_all(partial, filesystem_error);
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 latent publication cancelled");
    }
    return false;
  }
  std::filesystem::rename(partial, directory, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove_all(partial, filesystem_error);
    SetError(error, "cannot publish MiniMax H3 latent directory: " +
                        filesystem_error.message());
    return false;
  }
  return true;
}

#if defined(ENGINE_ENABLE_HIP)
std::vector<std::uint8_t> ToRgb24(const VideoFrames& frames) {
  std::vector<std::uint8_t> result(frames.rgb.size());
  std::transform(frames.rgb.begin(), frames.rgb.end(), result.begin(),
                 [](float source) { return QuantizeRgb(source); });
  return result;
}

struct ProgressBridge {
  GenerationProgress callback{nullptr};
  void* opaque{nullptr};
  std::string_view phase;
};

void ForwardDenoiserProgress(int completed, int total, void* opaque) {
  auto* bridge = static_cast<ProgressBridge*>(opaque);
  if (bridge != nullptr && bridge->callback != nullptr) {
    bridge->callback(bridge->phase, completed, total, bridge->opaque);
  }
}

void ForwardVideoProgress(int completed, int total, void* opaque) {
  ForwardDenoiserProgress(completed, total, opaque);
}

void ForwardAudioProgress(int completed, int total, void* opaque) {
  ForwardDenoiserProgress(completed, total, opaque);
}

void Report(GenerationProgress progress, void* opaque, std::string_view phase,
            int completed, int total) {
  if (progress != nullptr) {
    progress(phase, completed, total, opaque);
  }
}

enum class CheckpointStage : std::uint8_t {
  kNone = 0,
  kPrompt = 1,
  kDenoise = 2,
  kVideoVae = 3,
  kAudioVae = 4,
};

std::string_view CheckpointStageName(CheckpointStage stage) noexcept {
  switch (stage) {
    case CheckpointStage::kNone:
      return "none";
    case CheckpointStage::kPrompt:
      return "prompt";
    case CheckpointStage::kDenoise:
      return "denoise";
    case CheckpointStage::kVideoVae:
      return "video_vae";
    case CheckpointStage::kAudioVae:
      return "audio_vae";
  }
  return "none";
}

struct CheckpointMeta {
  char magic[8]{'G', 'U', 'F', 'O', 'H', '3', 'C', 'P'};
  std::uint32_t version{1};
  std::uint8_t stage{0};
  std::uint8_t decode_audio{0};
  std::uint8_t mux{0};
  std::uint8_t row_parallel_attention{1};
  std::int32_t completed_steps{0};
  std::int32_t evaluations{0};
  std::int32_t internal_width{0};
  std::int32_t internal_height{0};
  std::int32_t output_width{0};
  std::int32_t output_height{0};
  std::int32_t frames{0};
  std::int32_t active_blocks{0};
  std::int32_t reuse_interval{0};
  std::uint64_t seed{0};
  char prompt_sha256[64]{};
};

CheckpointMeta MakeCheckpointMeta(const GenerationParameters& parameters,
                                  std::uint64_t seed,
                                  std::string_view prompt_sha256,
                                  CheckpointStage stage, int completed_steps) {
  CheckpointMeta meta;
  meta.stage = static_cast<std::uint8_t>(stage);
  meta.decode_audio = parameters.decode_audio ? 1U : 0U;
  meta.mux = parameters.mux ? 1U : 0U;
  meta.row_parallel_attention = parameters.row_parallel_attention ? 1U : 0U;
  meta.completed_steps = completed_steps;
  meta.evaluations = parameters.evaluations;
  meta.internal_width = parameters.internal_width;
  meta.internal_height = parameters.internal_height;
  meta.output_width = parameters.output_width;
  meta.output_height = parameters.output_height;
  meta.frames = parameters.frames;
  meta.active_blocks = parameters.active_blocks;
  meta.reuse_interval = parameters.reuse_interval;
  meta.seed = seed;
  const std::size_t n =
      std::min(prompt_sha256.size(), sizeof(meta.prompt_sha256));
  std::copy_n(prompt_sha256.data(), n, meta.prompt_sha256);
  return meta;
}

bool CheckpointMetaMatches(const CheckpointMeta& meta,
                           const GenerationParameters& parameters,
                           std::uint64_t seed, std::string_view prompt_sha256) {
  constexpr char kMagic[8]{'G', 'U', 'F', 'O', 'H', '3', 'C', 'P'};
  if (!std::equal(std::begin(meta.magic), std::end(meta.magic),
                  std::begin(kMagic)) ||
      meta.version != 1U) {
    return false;
  }
  const std::size_t n =
      std::min(prompt_sha256.size(), sizeof(meta.prompt_sha256));
  return meta.decode_audio == (parameters.decode_audio ? 1U : 0U) &&
         meta.mux == (parameters.mux ? 1U : 0U) &&
         meta.row_parallel_attention ==
             (parameters.row_parallel_attention ? 1U : 0U) &&
         meta.evaluations == parameters.evaluations &&
         meta.internal_width == parameters.internal_width &&
         meta.internal_height == parameters.internal_height &&
         meta.output_width == parameters.output_width &&
         meta.output_height == parameters.output_height &&
         meta.frames == parameters.frames &&
         meta.active_blocks == parameters.active_blocks &&
         meta.reuse_interval == parameters.reuse_interval &&
         meta.seed == seed &&
         std::equal(meta.prompt_sha256, meta.prompt_sha256 + n,
                    prompt_sha256.begin());
}

template<typename Fn>
bool WriteBinaryFileAtomic(const std::filesystem::path& path, Fn&& writer,
                           std::string* error) {
  std::error_code fs_err;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), fs_err);
    if (fs_err) {
      SetError(error,
               "cannot create checkpoint directory: " + fs_err.message());
      return false;
    }
  }
  const std::filesystem::path partial =
      path.parent_path() / (path.filename().string() + ".gufo-partial-" +
                            std::to_string(platform::ProcessId()) + "-" +
                            std::to_string(NextOutputNonce()));
  {
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      SetError(error, "cannot open checkpoint file " + partial.string());
      return false;
    }
    writer(out);
    out.flush();
    if (!out.good()) {
      out.close();
      std::filesystem::remove(partial, fs_err);
      SetError(error, "cannot write checkpoint file " + partial.string());
      return false;
    }
  }
  std::filesystem::rename(partial, path, fs_err);
  if (fs_err) {
    std::filesystem::remove(partial, fs_err);
    SetError(error, "cannot publish checkpoint file: " + fs_err.message());
    return false;
  }
  return true;
}

template<typename T>
void WritePod(std::ostream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template<typename T>
void WriteVec(std::ostream& out, const std::vector<T>& vec) {
  const std::uint64_t count = static_cast<std::uint64_t>(vec.size());
  WritePod(out, count);
  if (!vec.empty()) {
    out.write(reinterpret_cast<const char*>(vec.data()),
              static_cast<std::streamsize>(vec.size() * sizeof(T)));
  }
}

template<typename T>
bool ReadPod(std::istream& in, T* value) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(value), sizeof(T)));
}

template<typename T>
bool ReadVec(std::istream& in, std::vector<T>* vec) {
  std::uint64_t count = 0;
  if (!ReadPod(in, &count)) {
    return false;
  }
  vec->resize(static_cast<std::size_t>(count));
  if (count == 0U) {
    return true;
  }
  return static_cast<bool>(
      in.read(reinterpret_cast<char*>(vec->data()),
              static_cast<std::streamsize>(vec->size() * sizeof(T))));
}

bool SaveCheckpointMeta(const std::filesystem::path& dir,
                        const CheckpointMeta& meta, std::string* error) {
  if (!WriteBinaryFileAtomic(
          dir / "meta.bin", [&](std::ostream& out) { WritePod(out, meta); },
          error)) {
    return false;
  }
  std::ostringstream json;
  json << "{\n"
       << "  \"schema\": \"gufo.minimax-h3-checkpoint.v1\",\n"
       << "  \"stage\": \""
       << CheckpointStageName(static_cast<CheckpointStage>(meta.stage))
       << "\",\n"
       << "  \"step\": " << meta.completed_steps << ",\n"
       << "  \"total_steps\": " << meta.evaluations << "\n"
       << "}\n";
  return WriteAtomic(dir / "checkpoint.json", json.str(), error);
}

bool SavePromptCheckpoint(const std::filesystem::path& dir,
                          const PromptEmbedding& embedding,
                          const std::vector<float>& condition_rows,
                          const std::vector<ConditionBlock>& condition_blocks,
                          const std::vector<double>& anchor_temporal,
                          double target_temporal_origin,
                          const InitialNoise& noise, std::string* error) {
  return WriteBinaryFileAtomic(
      dir / "prompt.bin",
      [&](std::ostream& out) {
        WritePod(out, embedding.tokens);
        WriteVec(out, embedding.values);
        WriteVec(out, embedding.tags);
        WriteVec(out, condition_rows);
        WriteVec(out, condition_blocks);
        WriteVec(out, anchor_temporal);
        WritePod(out, target_temporal_origin);
        WriteVec(out, noise.video);
        WriteVec(out, noise.audio);
      },
      error);
}

bool LoadPromptCheckpoint(const std::filesystem::path& dir,
                          PromptEmbedding* embedding,
                          std::vector<float>* condition_rows,
                          std::vector<ConditionBlock>* condition_blocks,
                          std::vector<double>* anchor_temporal,
                          double* target_temporal_origin, InitialNoise* noise,
                          std::string* error) {
  std::ifstream in(dir / "prompt.bin", std::ios::binary);
  if (!in.is_open() || !ReadPod(in, &embedding->tokens) ||
      !ReadVec(in, &embedding->values) || !ReadVec(in, &embedding->tags) ||
      !ReadVec(in, condition_rows) || !ReadVec(in, condition_blocks) ||
      !ReadVec(in, anchor_temporal) || !ReadPod(in, target_temporal_origin) ||
      !ReadVec(in, &noise->video) || !ReadVec(in, &noise->audio)) {
    SetError(error, "cannot read MiniMax H3 prompt checkpoint");
    return false;
  }
  return true;
}

bool SaveDenoiseCheckpoint(const std::filesystem::path& dir,
                           const DenoiserCheckpointState& state,
                           std::string* error) {
  return WriteBinaryFileAtomic(
      dir / "denoise.bin",
      [&](std::ostream& out) {
        const std::uint8_t hv = state.have_velocity ? 1U : 0U;
        WritePod(out, state.completed_steps);
        WritePod(out, hv);
        WriteVec(out, state.video_latent);
        WriteVec(out, state.audio_latent);
        WriteVec(out, state.video_velocity);
        WriteVec(out, state.audio_velocity);
        WriteVec(out, state.previous_video_velocity);
        WriteVec(out, state.previous_audio_velocity);
      },
      error);
}

bool LoadDenoiseCheckpoint(const std::filesystem::path& dir,
                           DenoiserCheckpointState* state, std::string* error) {
  std::ifstream in(dir / "denoise.bin", std::ios::binary);
  std::uint8_t hv = 0;
  if (!in.is_open() || !ReadPod(in, &state->completed_steps) ||
      !ReadPod(in, &hv) || !ReadVec(in, &state->video_latent) ||
      !ReadVec(in, &state->audio_latent) ||
      !ReadVec(in, &state->video_velocity) ||
      !ReadVec(in, &state->audio_velocity) ||
      !ReadVec(in, &state->previous_video_velocity) ||
      !ReadVec(in, &state->previous_audio_velocity)) {
    SetError(error, "cannot read MiniMax H3 denoise checkpoint");
    return false;
  }
  state->have_velocity = hv != 0U;
  return true;
}

bool SaveVideoVaeCheckpoint(const std::filesystem::path& dir,
                            const VideoFrames& frames, std::string* error) {
  return WriteBinaryFileAtomic(
      dir / "video_vae.bin",
      [&](std::ostream& out) {
        WritePod(out, frames.width);
        WritePod(out, frames.height);
        WriteVec(out, frames.frame_indices);
        WriteVec(out, frames.rgb);
      },
      error);
}

bool LoadVideoVaeCheckpoint(const std::filesystem::path& dir,
                            VideoFrames* frames, std::string* error) {
  std::ifstream in(dir / "video_vae.bin", std::ios::binary);
  if (!in.is_open() || !ReadPod(in, &frames->width) ||
      !ReadPod(in, &frames->height) || !ReadVec(in, &frames->frame_indices) ||
      !ReadVec(in, &frames->rgb)) {
    SetError(error, "cannot read MiniMax H3 video VAE checkpoint");
    return false;
  }
  return true;
}

bool SaveAudioVaeCheckpoint(const std::filesystem::path& dir,
                            const AudioWaveform& waveform, std::string* error) {
  return WriteBinaryFileAtomic(
      dir / "audio_vae.bin",
      [&](std::ostream& out) {
        WritePod(out, waveform.sample_rate);
        WritePod(out, waveform.channels);
        WritePod(out, waveform.samples);
        WriteVec(out, waveform.pcm);
      },
      error);
}

bool LoadAudioVaeCheckpoint(const std::filesystem::path& dir,
                            AudioWaveform* waveform, std::string* error) {
  std::ifstream in(dir / "audio_vae.bin", std::ios::binary);
  if (!in.is_open() || !ReadPod(in, &waveform->sample_rate) ||
      !ReadPod(in, &waveform->channels) || !ReadPod(in, &waveform->samples) ||
      !ReadVec(in, &waveform->pcm)) {
    SetError(error, "cannot read MiniMax H3 audio VAE checkpoint");
    return false;
  }
  return true;
}

bool SaveTailLatentsCheckpoint(const std::filesystem::path& dir,
                               std::span<const float> video_tail,
                               std::span<const float> audio_tail,
                               std::string* error) {
  return WriteBinaryFileAtomic(
      dir / "tail_latents.bin",
      [&](std::ostream& out) {
        const std::uint64_t v_count = video_tail.size();
        const std::uint64_t a_count = audio_tail.size();
        WritePod(out, v_count);
        WritePod(out, a_count);
        if (!video_tail.empty()) {
          out.write(reinterpret_cast<const char*>(video_tail.data()),
                    static_cast<std::streamsize>(video_tail.size() *
                                                 sizeof(float)));
        }
        if (!audio_tail.empty()) {
          out.write(reinterpret_cast<const char*>(audio_tail.data()),
                    static_cast<std::streamsize>(audio_tail.size() *
                                                 sizeof(float)));
        }
      },
      error);
}

bool LoadTailLatentsCheckpoint(const std::filesystem::path& dir,
                               std::vector<float>* video_tail,
                               std::vector<float>* audio_tail,
                               std::string* error) {
  std::ifstream in(dir / "tail_latents.bin", std::ios::binary);
  std::uint64_t v_count = 0;
  std::uint64_t a_count = 0;
  if (!in.is_open() || !ReadPod(in, &v_count) || !ReadPod(in, &a_count)) {
    SetError(error, "cannot read MiniMax H3 tail latents checkpoint");
    return false;
  }
  video_tail->resize(static_cast<std::size_t>(v_count));
  audio_tail->resize(static_cast<std::size_t>(a_count));
  if (v_count > 0 &&
      !in.read(reinterpret_cast<char*>(video_tail->data()),
               static_cast<std::streamsize>(v_count * sizeof(float)))) {
    SetError(error, "truncated MiniMax H3 video tail latent checkpoint");
    return false;
  }
  if (a_count > 0 &&
      !in.read(reinterpret_cast<char*>(audio_tail->data()),
               static_cast<std::streamsize>(a_count * sizeof(float)))) {
    SetError(error, "truncated MiniMax H3 audio tail latent checkpoint");
    return false;
  }
  return true;
}

struct DenoiseCheckpointContext {
  std::filesystem::path dir;
  GenerationParameters parameters;
  std::uint64_t seed{0};
  std::string prompt_sha256;
};

bool OnDenoiseStepCheckpoint(const DenoiserCheckpointState& state, void* opaque,
                             std::string* error) {
  auto* ctx = static_cast<DenoiseCheckpointContext*>(opaque);
  if (ctx == nullptr || ctx->dir.empty()) {
    return true;
  }
  if (!SaveDenoiseCheckpoint(ctx->dir, state, error)) {
    return false;
  }
  return SaveCheckpointMeta(
      ctx->dir,
      MakeCheckpointMeta(ctx->parameters, ctx->seed, ctx->prompt_sha256,
                         CheckpointStage::kDenoise, state.completed_steps),
      error);
}
#endif

}  // namespace

std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error) {
  GenerationParameters parameters;
  if (name == "exact" || name == "exact-512") {
    parameters = {.preset = "exact-512",
                  .internal_width = 512,
                  .internal_height = 512,
                  .output_width = 512,
                  .output_height = 512,
                  .frames = 22,
                  .evaluations = 49,
                  .active_blocks = 50,
                  .reuse_interval = 1,
                  .selected_frames = {}};
  } else if (name == "exact-1344x768" || name == "fullres") {
    parameters = {.preset = "exact-1344x768",
                  .internal_width = 1344,
                  .internal_height = 768,
                  .output_width = 1344,
                  .output_height = 768,
                  .frames = 124,
                  .evaluations = 49,
                  .active_blocks = 50,
                  .reuse_interval = 1,
                  .selected_frames = {}};
  } else if (name == "fast" || name == "fast-384") {
    parameters = {.preset = "fast-384",
                  .internal_width = 384,
                  .internal_height = 384,
                  .output_width = 512,
                  .output_height = 512,
                  .frames = 22,
                  .evaluations = 19,
                  .active_blocks = 45,
                  .reuse_interval = 2,
                  .selected_frames = {}};
  } else if (name == "aggressive" || name == "aggressive-320") {
    parameters = {.preset = "aggressive-320",
                  .internal_width = 320,
                  .internal_height = 320,
                  .output_width = 512,
                  .output_height = 512,
                  .frames = 22,
                  .evaluations = 19,
                  .active_blocks = 40,
                  .reuse_interval = 3,
                  .selected_frames = {}};
  } else if (name == "dev" || name == "development-256") {
    parameters = {.preset = "development-256",
                  .internal_width = 256,
                  .internal_height = 256,
                  .output_width = 256,
                  .output_height = 256,
                  .frames = 22,
                  .evaluations = 4,
                  .active_blocks = 50,
                  .reuse_interval = 1,
                  .decode_audio = false,
                  .mux = false,
                  .selected_frames = {0, 11, 21}};
  } else {
    SetError(error,
             "unknown MiniMax H3 preset; expected exact, exact-1344x768, "
             "fast, aggressive, or dev");
    return std::nullopt;
  }
  return parameters;
}

std::optional<GenerationParameters> ResolveKeyframeParameters(
    const GenerationParameters& parameters, int keyframe_width,
    int keyframe_height, std::string* error) {
  if (parameters.internal_width < kH3CanvasMultiple ||
      parameters.internal_height < kH3CanvasMultiple ||
      parameters.output_width < 2 || parameters.output_height < 2 ||
      keyframe_width <= 0 || keyframe_height <= 0) {
    SetError(error, "invalid MiniMax H3 keyframe canvas request");
    return std::nullopt;
  }
  const int short_edge =
      std::min(parameters.internal_width, parameters.internal_height);
  const std::int64_t budget =
      static_cast<std::int64_t>(parameters.internal_width) *
      parameters.internal_height;
  const auto canvas = ResolveCanvasSize(keyframe_width, keyframe_height,
                                        short_edge, budget, error);
  if (!canvas.has_value()) {
    return std::nullopt;
  }
  // The released processor would upscale such a keyframe before the vision
  // tower; only the small `dev` budget and custom canvases reach this.
  if (static_cast<std::int64_t>(canvas->width) * canvas->height <
      image_processor::kVisionMinimumPixels) {
    SetError(error,
             "MiniMax H3 keyframe canvas " + std::to_string(canvas->width) +
                 "x" + std::to_string(canvas->height) +
                 " is below the 65536-pixel vision minimum; use a larger "
                 "preset or size, or a keyframe closer to square");
    return std::nullopt;
  }
  const auto scale_axis = [](int value, int preset_output,
                             int preset_internal) {
    if (preset_output == preset_internal) {
      return value;
    }
    const double scaled =
        static_cast<double>(value) * preset_output / (2.0 * preset_internal);
    return std::max(1, static_cast<int>(std::lround(scaled))) * 2;
  };
  GenerationParameters resolved = parameters;
  resolved.internal_width = canvas->width;
  resolved.internal_height = canvas->height;
  resolved.output_width = scale_axis(canvas->width, parameters.output_width,
                                     parameters.internal_width);
  resolved.output_height = scale_axis(canvas->height, parameters.output_height,
                                      parameters.internal_height);
  return resolved;
}

bool ValidateGenerationParameters(const GenerationParameters& parameters,
                                  std::string* error) {
  if (parameters.preset.empty() || parameters.output_width < 2 ||
      parameters.output_height < 2 || (parameters.output_width & 1) != 0 ||
      (parameters.output_height & 1) != 0 || parameters.evaluations < 2 ||
      parameters.evaluations > kH3MaximumEvaluations ||
      parameters.active_blocks < 3 || parameters.active_blocks > 50 ||
      parameters.reuse_interval < 1 || parameters.reuse_interval > 32 ||
      !std::isfinite(parameters.cfg_scale) || parameters.cfg_scale < 1.0F ||
      parameters.cfg_scale > 20.0F || parameters.ref_min_long_edge < 256 ||
      parameters.ref_min_long_edge > 2048 ||
      parameters.ref_max_vision_tokens < 256 ||
      parameters.ref_max_vision_tokens > 16384 ||
      !std::isfinite(parameters.hf_detail_boost) ||
      parameters.hf_detail_boost < 0.0F || parameters.hf_detail_boost > 2.0F ||
      !std::isfinite(parameters.hf_detail_start_ratio) ||
      parameters.hf_detail_start_ratio < 0.0F ||
      parameters.hf_detail_start_ratio > 1.0F ||
      !std::isfinite(parameters.face_refine_denoise) ||
      parameters.face_refine_denoise < 0.05F ||
      parameters.face_refine_denoise > 0.95F ||
      parameters.face_refine_steps < 2 || parameters.face_refine_steps > 32 ||
      parameters.face_refine_size < 128 || parameters.face_refine_size > 1024 ||
      parameters.face_refine_size % kH3CanvasMultiple != 0 ||
      !std::isfinite(parameters.segment_seconds) ||
      parameters.segment_seconds < 1.0F ||
      parameters.segment_seconds > 14.375F ||
      parameters.overlap_latents < kH3MinimumOverlapLatents ||
      parameters.overlap_latents > kH3MaximumOverlapLatents) {
    SetError(error, "invalid MiniMax H3 generation parameters");
    return false;
  }
  std::string geometry_error;
  const auto segments = PlanGenerationSegments(
      parameters.frames, &geometry_error, parameters.segment_seconds,
      parameters.overlap_latents);
  if (!segments.has_value() || segments->empty()) {
    SetError(error, geometry_error.empty()
                        ? "MiniMax H3 generation requires a legal frame count"
                        : geometry_error);
    return false;
  }
  if (segments->size() > 1U && !parameters.selected_frames.empty()) {
    SetError(error,
             "MiniMax H3 selected frames are only supported for single-segment "
             "generations (<= 345 frames)");
    return false;
  }
  for (const int seg_frames : *segments) {
    const auto geometry = ResolveGenerationGeometry(
        parameters.internal_width, parameters.internal_height, seg_frames,
        &geometry_error);
    if (!geometry.has_value() || geometry->temporal.frames != seg_frames) {
      SetError(error, geometry_error.empty()
                          ? "MiniMax H3 generation requires a legal frame count"
                          : geometry_error);
      return false;
    }
    if (!ResolveVideoVaePlan(*geometry, &geometry_error).has_value()) {
      SetError(error,
               geometry_error.empty()
                   ? "MiniMax H3 generation requires decodable VisualVAE "
                     "geometry"
                   : geometry_error);
      return false;
    }
  }
  int previous = -1;
  for (const int frame : parameters.selected_frames) {
    if (frame <= previous || frame < 0 || frame >= parameters.frames) {
      SetError(error,
               "MiniMax H3 selected frames must be increasing and in range");
      return false;
    }
    previous = frame;
  }
  if (parameters.mux && !parameters.selected_frames.empty()) {
    SetError(error, "MiniMax H3 MP4 output requires every video frame");
    return false;
  }
  return true;
}

std::string GenerationParametersJson(const GenerationParameters& parameters,
                                     std::uint64_t seed,
                                     std::string_view prompt_sha256) {
  std::ostringstream output;
  output << "{\n"
         << "  \"schema\": \"" << kH3GenerationSchema << "\",\n"
         << "  \"backend\": \"rocm-hip-gfx1151\",\n"
         << "  \"precision\": \"bf16-f32\",\n"
         << "  \"model_repository\": \"MiniMaxAI/MiniMax-H3\",\n"
         << "  \"model_revision\": \"" << kModelRevision << "\",\n"
         << "  \"reference_repository\": \"antirez/h3.c\",\n"
         << "  \"reference_revision\": \"" << kReferenceRevision << "\",\n"
         << "  \"preset\": \"" << EscapeJson(parameters.preset) << "\",\n"
         << "  \"prompt_sha256\": \"" << EscapeJson(prompt_sha256) << "\",\n"
         << "  \"seed\": " << seed << ",\n"
         << "  \"internal_width\": " << parameters.internal_width << ",\n"
         << "  \"internal_height\": " << parameters.internal_height << ",\n"
         << "  \"output_width\": " << parameters.output_width << ",\n"
         << "  \"output_height\": " << parameters.output_height << ",\n"
         << "  \"fps\": " << kH3FramesPerSecond << ",\n"
         << "  \"frames\": " << parameters.frames << ",\n"
         << "  \"evaluations\": " << parameters.evaluations << ",\n"
         << "  \"active_blocks\": " << parameters.active_blocks << ",\n"
         << "  \"reuse_interval\": " << parameters.reuse_interval << ",\n"
         << "  \"cfg_scale\": " << parameters.cfg_scale << ",\n"
         << "  \"vae_fp32\": " << (parameters.vae_fp32 ? "true" : "false")
         << ",\n"
         << "  \"ref_token_upscale\": "
         << (parameters.ref_token_upscale ? "true" : "false") << ",\n"
         << "  \"ref_min_long_edge\": " << parameters.ref_min_long_edge << ",\n"
         << "  \"ref_max_vision_tokens\": " << parameters.ref_max_vision_tokens
         << ",\n"
         << "  \"disable_teacache\": "
         << (parameters.disable_teacache ? "true" : "false") << ",\n"
         << "  \"dense_attention\": "
         << (parameters.dense_attention ? "true" : "false") << ",\n"
         << "  \"hf_detail_boost\": " << parameters.hf_detail_boost << ",\n"
         << "  \"hf_detail_start_ratio\": " << parameters.hf_detail_start_ratio
         << ",\n"
         << "  \"face_refine\": " << (parameters.face_refine ? "true" : "false")
         << ",\n"
         << "  \"face_refine_denoise\": " << parameters.face_refine_denoise
         << ",\n"
         << "  \"face_refine_steps\": " << parameters.face_refine_steps << ",\n"
         << "  \"face_refine_size\": " << parameters.face_refine_size << ",\n"
         << "  \"attention_kernel\": \""
         << (parameters.row_parallel_attention ? "row_parallel" : "scalar")
         << "\",\n"
         << "  \"token_reduction\": false,\n"
         << "  \"decode_audio\": "
         << (parameters.decode_audio ? "true" : "false") << ",\n"
         << "  \"mux\": " << (parameters.mux ? "true" : "false") << ",\n"
         << "  \"selected_frames\": [";
  for (std::size_t index = 0; index < parameters.selected_frames.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << parameters.selected_frames[index];
  }
  output << "]\n}\n";
  return output.str();
}

bool WriteDiagnosticFrames(const std::filesystem::path& directory,
                           const VideoFrames& frames,
                           const CancellationToken* cancellation,
                           std::string* error) {
  return WriteFramesAtomic(directory, frames, cancellation, error);
}

bool WriteDiagnosticLatents(const std::filesystem::path& directory,
                            const GenerationGeometry& geometry,
                            std::span<const float> video,
                            std::span<const float> audio,
                            const CancellationToken* cancellation,
                            std::string* error) {
  return WriteLatentsAtomic(directory, geometry, video, audio, nullptr,
                            cancellation, error);
}

void SpliceAudioWaveforms(std::span<const AudioSplicePiece> pieces,
                          AudioWaveform* out) {
  if (out == nullptr || pieces.empty()) {
    return;
  }
  *out = {};
  out->channels = pieces.front().waveform.channels;
  out->sample_rate = pieces.front().waveform.sample_rate;
  if (out->channels <= 0 || out->sample_rate <= 0) {
    return;
  }
  constexpr double kPi = 3.14159265358979323846;
  int total_samples = 0;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const AudioWaveform& seg = pieces[i].waveform;
    if (seg.channels != out->channels || seg.samples <= 0) {
      continue;
    }
    const int overlap =
        (i == 0 || total_samples == 0)
            ? 0
            : std::min({std::max(0, pieces[i].overlap_with_prev_samples),
                        total_samples, seg.samples});
    total_samples += seg.samples - overlap;
  }
  out->samples = total_samples;
  out->pcm.assign(static_cast<std::size_t>(out->channels) * total_samples,
                  0.0F);
  int cursor = 0;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const AudioWaveform& seg = pieces[i].waveform;
    if (seg.channels != out->channels || seg.samples <= 0) {
      continue;
    }
    const int overlap =
        (i == 0 || cursor == 0)
            ? 0
            : std::min({std::max(0, pieces[i].overlap_with_prev_samples),
                        cursor, seg.samples});
    for (int c = 0; c < out->channels; ++c) {
      const float* src =
          seg.pcm.data() + static_cast<std::size_t>(c) * seg.samples;
      float* dst =
          out->pcm.data() + static_cast<std::size_t>(c) * total_samples;
      for (int k = 0; k < overlap; ++k) {
        const double u =
            static_cast<double>(k + 1) / static_cast<double>(overlap + 1);
        const float alpha =
            static_cast<float>(0.5 * (1.0 - std::cos(kPi * u)));
        const int pos = cursor - overlap + k;
        dst[pos] = dst[pos] * (1.0F - alpha) + src[k] * alpha;
      }
      const int tail = seg.samples - overlap;
      if (tail > 0) {
        std::copy_n(src + overlap, tail, dst + cursor);
      }
    }
    cursor += seg.samples - overlap;
  }
}

namespace {

std::string_view TrimAscii(std::string_view s) noexcept {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' ||
                        s.front() == '\r' || s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' ||
                        s.back() == '\r' || s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    const unsigned char ca = static_cast<unsigned char>(a[i]);
    const unsigned char cb = static_cast<unsigned char>(b[i]);
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? ca + ('a' - 'A') : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? cb + ('a' - 'A') : cb;
    if (la != lb) {
      return false;
    }
  }
  return true;
}

bool ParseTimeToken(std::string_view sv, std::size_t* consumed,
                    double* seconds_out, bool* has_unit_or_colon) {
  std::size_t i = 0;
  if (i >= sv.size() || sv[i] < '0' || sv[i] > '9') {
    return false;
  }
  auto read_int = [&](int max_digits, int* digits_read) -> int {
    int val = 0;
    int cnt = 0;
    while (i < sv.size() && cnt < max_digits && sv[i] >= '0' && sv[i] <= '9') {
      val = val * 10 + (sv[i] - '0');
      ++i;
      ++cnt;
    }
    *digits_read = cnt;
    return val;
  };
  int d0 = 0;
  int p0 = read_int(4, &d0);
  double sec = static_cast<double>(p0);
  bool unit_or_colon = false;
  if (i < sv.size() && sv[i] == ':') {
    ++i;
    int d1 = 0;
    int p1 = read_int(2, &d1);
    if (d1 != 2 || p1 >= 60) {
      return false;
    }
    unit_or_colon = true;
    if (i < sv.size() && sv[i] == ':') {
      ++i;
      int d2 = 0;
      int p2 = read_int(2, &d2);
      if (d2 != 2 || p2 >= 60) {
        return false;
      }
      sec = static_cast<double>(p0) * 3600.0 + static_cast<double>(p1) * 60.0 +
            static_cast<double>(p2);
    } else {
      sec = static_cast<double>(p0) * 60.0 + static_cast<double>(p1);
    }
  }
  if (i < sv.size() && sv[i] == '.') {
    ++i;
    double frac = 0.0;
    double scale = 0.1;
    int fdigits = 0;
    while (i < sv.size() && sv[i] >= '0' && sv[i] <= '9') {
      frac += (sv[i] - '0') * scale;
      scale *= 0.1;
      ++i;
      ++fdigits;
    }
    if (fdigits == 0) {
      return false;
    }
    sec += frac;
  }
  while (i < sv.size() && (sv[i] == ' ' || sv[i] == '\t')) {
    ++i;
  }
  for (std::string_view unit :
       {"seconds", "second", "secs", "sec", "s"}) {
    if (sv.substr(i).starts_with(unit) ||
        (sv.size() - i >= unit.size() &&
         EqualsIgnoreCaseAscii(sv.substr(i, unit.size()), unit))) {
      const std::size_t after = i + unit.size();
      if (after >= sv.size() ||
          !((sv[after] >= 'a' && sv[after] <= 'z') ||
            (sv[after] >= 'A' && sv[after] <= 'Z'))) {
        i = after;
        unit_or_colon = true;
        break;
      }
    }
  }
  *consumed = i;
  *seconds_out = sec;
  *has_unit_or_colon = unit_or_colon;
  return true;
}

struct TimestampBeat {
  double start_sec{0.0};
  double end_sec{1e9};
  bool has_explicit_end{false};
  std::string text;
};

struct ParsedCue {
  std::size_t match_start{0};
  std::size_t content_start{0};
  double start_sec{0.0};
  double end_sec{1e9};
  bool has_explicit_end{false};
};

bool IsShotKeyword(std::string_view word) noexcept {
  for (std::string_view kw :
       {"shot", "scene", "segment", "seg", "clip", "part", "cut", "beat",
        "act", "frame", "take", "sequence", "seq", "camera", "cam", "panel",
        "chapter", "section"}) {
    if (EqualsIgnoreCaseAscii(word, kw)) {
      return true;
    }
  }
  return false;
}

bool IsAsciiAlpha(char ch) noexcept {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

bool IsAsciiDigit(char ch) noexcept { return ch >= '0' && ch <= '9'; }

std::size_t SkipSpaces(std::string_view sv, std::size_t p) noexcept {
  while (p < sv.size() && (sv[p] == ' ' || sv[p] == '\t')) {
    ++p;
  }
  return p;
}

std::size_t SkipDashOrColon(std::string_view sv, std::size_t p) noexcept {
  while (p < sv.size()) {
    if (sv[p] == ':' || sv[p] == '-' || sv[p] == ' ' || sv[p] == '\t' ||
        sv[p] == '*' || sv[p] == '_') {
      ++p;
    } else if (sv.substr(p).starts_with("\xE2\x80\x93") ||
               sv.substr(p).starts_with("\xE2\x80\x94")) {
      p += 3;
    } else {
      break;
    }
  }
  return p;
}

std::size_t SkipLineDecorators(std::string_view sv, std::size_t p) noexcept {
  p = SkipSpaces(sv, p);
  while (p < sv.size() && sv[p] == '#') {
    ++p;
  }
  p = SkipSpaces(sv, p);
  if (p < sv.size() && (sv[p] == '-' || sv[p] == '*')) {
    if (p + 1U < sv.size() && (sv[p + 1U] == ' ' || sv[p + 1U] == '\t')) {
      p = SkipSpaces(sv, p + 1U);
    }
  } else if (sv.substr(p).starts_with("\xE2\x80\xA2")) {
    p = SkipSpaces(sv, p + 3U);
  }
  // Optional numbered list prefix (`1. ` or `1) `).
  {
    std::size_t q = p;
    while (q < sv.size() && IsAsciiDigit(sv[q])) {
      ++q;
    }
    if (q > p && q + 1U < sv.size() && (sv[q] == '.' || sv[q] == ')') &&
        (sv[q + 1U] == ' ' || sv[q + 1U] == '\t')) {
      p = SkipSpaces(sv, q + 1U);
    }
  }
  while (p < sv.size() && (sv[p] == '*' || sv[p] == '_')) {
    ++p;
  }
  return SkipSpaces(sv, p);
}

bool TryParseShotNumberPrefix(std::string_view sv, std::size_t p,
                              std::size_t* after_num_out) noexcept {
  std::size_t w_end = p;
  while (w_end < sv.size() && IsAsciiAlpha(sv[w_end])) {
    ++w_end;
  }
  if (w_end == p || !IsShotKeyword(sv.substr(p, w_end - p))) {
    return false;
  }
  std::size_t q = SkipSpaces(sv, w_end);
  if (q < sv.size() && sv[q] == '#') {
    q = SkipSpaces(sv, q + 1U);
  }
  std::size_t d_end = q;
  while (d_end < sv.size() && IsAsciiDigit(sv[d_end])) {
    ++d_end;
  }
  if (d_end == q) {
    return false;
  }
  if (d_end < sv.size() && IsAsciiAlpha(sv[d_end])) {
    return false;
  }
  *after_num_out = d_end;
  return true;
}

bool TryParseRangeSep(std::string_view sv, std::size_t p,
                      std::size_t* next_p) noexcept {
  if (p >= sv.size()) {
    return false;
  }
  if (sv[p] == '-') {
    *next_p = p + 1U;
    return true;
  }
  if (sv.substr(p).starts_with("\xE2\x80\x93") ||
      sv.substr(p).starts_with("\xE2\x80\x94")) {
    *next_p = p + 3U;
    return true;
  }
  if (sv.size() - p >= 2U && EqualsIgnoreCaseAscii(sv.substr(p, 2U), "to") &&
      (p + 2U >= sv.size() || !IsAsciiAlpha(sv[p + 2U]))) {
    *next_p = p + 2U;
    return true;
  }
  return false;
}

bool TryParseTimeRange(std::string_view sv, std::size_t p,
                       std::size_t* end_p, double* t1, double* t2,
                       bool* has_end, bool* has_unit) {
  std::size_t c1 = 0;
  bool u1 = false;
  if (!ParseTimeToken(sv.substr(p), &c1, t1, &u1)) {
    return false;
  }
  p = SkipSpaces(sv, p + c1);
  *t2 = 1e9;
  *has_end = false;
  bool u2 = false;
  std::size_t after_sep = p;
  if (TryParseRangeSep(sv, p, &after_sep)) {
    const std::size_t p2 = SkipSpaces(sv, after_sep);
    std::size_t c2 = 0;
    if (ParseTimeToken(sv.substr(p2), &c2, t2, &u2)) {
      p = SkipSpaces(sv, p2 + c2);
      *has_end = true;
    }
  }
  *has_unit = u1 || u2;
  *end_p = p;
  return true;
}

bool TryParseTimestampCueAt(std::string_view prompt, std::size_t pos,
                            ParsedCue* cue) {
  const bool at_line_start = (pos == 0) || prompt[pos - 1] == '\n';

  // 1. Bracketed `[0-5s]`, `[Shot 1: 0-5s]`, `[Shot 1 (0-5s)]` anywhere.
  if (prompt[pos] == '[') {
    std::size_t p = SkipSpaces(prompt, pos + 1U);
    std::size_t after_shot = p;
    if (TryParseShotNumberPrefix(prompt, p, &after_shot)) {
      p = SkipSpaces(prompt, after_shot);
      if (p < prompt.size() && (prompt[p] == ':' || prompt[p] == '-')) {
        p = SkipSpaces(prompt, p + 1U);
      } else if (prompt.substr(p).starts_with("\xE2\x80\x93") ||
                 prompt.substr(p).starts_with("\xE2\x80\x94")) {
        p = SkipSpaces(prompt, p + 3U);
      }
      if (p < prompt.size() && prompt[p] == '(') {
        p = SkipSpaces(prompt, p + 1U);
      }
    }
    std::size_t end_p = p;
    double t1 = 0.0;
    double t2 = 1e9;
    bool has_end = false;
    bool has_unit = false;
    if (TryParseTimeRange(prompt, p, &end_p, &t1, &t2, &has_end, &has_unit) &&
        has_unit) {
      p = SkipSpaces(prompt, end_p);
      if (p < prompt.size() && prompt[p] == ')') {
        p = SkipSpaces(prompt, p + 1U);
      }
      if (p < prompt.size() && prompt[p] == ']') {
        p = SkipDashOrColon(prompt, p + 1U);
        *cue = {pos, p, t1, t2, has_end};
        return true;
      }
    }
    return false;
  }

  // 2. Parenthesized `(0-5s)` or `(00:00-00:05)` anywhere when explicit range/unit.
  if (prompt[pos] == '(') {
    const std::size_t p = SkipSpaces(prompt, pos + 1U);
    std::size_t end_p = p;
    double t1 = 0.0;
    double t2 = 1e9;
    bool has_end = false;
    bool has_unit = false;
    if (TryParseTimeRange(prompt, p, &end_p, &t1, &t2, &has_end, &has_unit) &&
        has_unit && (has_end || at_line_start)) {
      std::size_t close_p = SkipSpaces(prompt, end_p);
      if (close_p < prompt.size() && prompt[close_p] == ')') {
        close_p = SkipDashOrColon(prompt, close_p + 1U);
        *cue = {pos, close_p, t1, t2, has_end};
        return true;
      }
    }
    return false;
  }

  if (!at_line_start) {
    return false;
  }

  // 3. Line-start `<ShotKeyword> [#]N (0-5s):` / `[0-5s]:` / `0-5s:`
  std::size_t p = SkipLineDecorators(prompt, pos);
  std::size_t after_shot = p;
  if (TryParseShotNumberPrefix(prompt, p, &after_shot)) {
    std::size_t q = SkipSpaces(prompt, after_shot);
    if (q < prompt.size() && (prompt[q] == ':' || prompt[q] == '-')) {
      q = SkipSpaces(prompt, q + 1U);
    } else if (prompt.substr(q).starts_with("\xE2\x80\x93") ||
               prompt.substr(q).starts_with("\xE2\x80\x94")) {
      q = SkipSpaces(prompt, q + 3U);
    }
    if (q < prompt.size() && (prompt[q] == '[' || prompt[q] == '(')) {
      const char close_ch = (prompt[q] == '[') ? ']' : ')';
      const std::size_t inner = SkipSpaces(prompt, q + 1U);
      std::size_t end_p = inner;
      double t1 = 0.0;
      double t2 = 1e9;
      bool has_end = false;
      bool has_unit = false;
      if (TryParseTimeRange(prompt, inner, &end_p, &t1, &t2, &has_end,
                            &has_unit) &&
          has_unit) {
        std::size_t cp = SkipSpaces(prompt, end_p);
        if (cp < prompt.size() && prompt[cp] == close_ch) {
          cp = SkipDashOrColon(prompt, cp + 1U);
          *cue = {pos, cp, t1, t2, has_end};
          return true;
        }
      }
    } else {
      std::size_t end_p = q;
      double t1 = 0.0;
      double t2 = 1e9;
      bool has_end = false;
      bool has_unit = false;
      if (TryParseTimeRange(prompt, q, &end_p, &t1, &t2, &has_end, &has_unit) &&
          has_unit && (has_end || (end_p < prompt.size() && prompt[end_p] == ':'))) {
        end_p = SkipDashOrColon(prompt, end_p);
        *cue = {pos, end_p, t1, t2, has_end};
        return true;
      }
    }
    return false;
  }

  // 4. Line-start bare `0-5s:` / `00:00-00:05:`
  std::size_t end_p = p;
  double t1 = 0.0;
  double t2 = 1e9;
  bool has_end = false;
  bool has_unit = false;
  if (!TryParseTimeRange(prompt, p, &end_p, &t1, &t2, &has_end, &has_unit) ||
      !has_unit) {
    return false;
  }
  if (!has_end && (end_p >= prompt.size() || prompt[end_p] != ':')) {
    return false;
  }
  if (end_p >= prompt.size() ||
      (prompt[end_p] != ':' && prompt[end_p] != '-' && prompt[end_p] != ' ' &&
       prompt[end_p] != '\t' &&
       !prompt.substr(end_p).starts_with("\xE2\x80\x93") &&
       !prompt.substr(end_p).starts_with("\xE2\x80\x94"))) {
    return false;
  }
  end_p = SkipDashOrColon(prompt, end_p);
  *cue = {pos, end_p, t1, t2, has_end};
  return true;
}

std::vector<TimestampBeat> ParseTimestampedBeats(std::string_view prompt,
                                                 std::string* header_out) {
  std::vector<ParsedCue> cues;
  for (std::size_t pos = 0; pos < prompt.size();) {
    ParsedCue cue;
    if (TryParseTimestampCueAt(prompt, pos, &cue)) {
      cues.push_back(cue);
      pos = cue.content_start;
    } else {
      ++pos;
    }
  }
  if (cues.size() < 2U) {
    return {};
  }
  if (header_out != nullptr) {
    *header_out = std::string(TrimAscii(prompt.substr(0, cues.front().match_start)));
  }
  std::vector<TimestampBeat> beats;
  beats.reserve(cues.size());
  for (std::size_t i = 0; i < cues.size(); ++i) {
    const std::size_t end_pos =
        (i + 1U < cues.size()) ? cues[i + 1U].match_start : prompt.size();
    const std::string_view text =
        TrimAscii(prompt.substr(cues[i].content_start,
                                end_pos - cues[i].content_start));
    if (text.empty()) {
      continue;
    }
    double end_sec = cues[i].end_sec;
    if (!cues[i].has_explicit_end) {
      end_sec = (i + 1U < cues.size()) ? cues[i + 1U].start_sec : 1e9;
    }
    if (end_sec < cues[i].start_sec) {
      end_sec = cues[i].start_sec;
    }
    beats.push_back({cues[i].start_sec, end_sec, cues[i].has_explicit_end,
                     std::string(text)});
  }
  return beats;
}

std::vector<std::string> SplitDelimitedBeats(std::string_view prompt,
                                             std::string* header_out) {
  if (prompt.find("|||") != std::string_view::npos) {
    std::vector<std::string> parts;
    std::size_t start = 0;
    while (start <= prompt.size()) {
      const std::size_t sep = prompt.find("|||", start);
      const std::string_view chunk =
          (sep == std::string_view::npos)
              ? prompt.substr(start)
              : prompt.substr(start, sep - start);
      const std::string_view trimmed = TrimAscii(chunk);
      if (!trimmed.empty()) {
        parts.emplace_back(trimmed);
      }
      if (sep == std::string_view::npos) {
        break;
      }
      start = sep + 3U;
    }
    if (parts.size() >= 2U) {
      if (header_out != nullptr) {
        header_out->clear();
      }
      return parts;
    }
  }

  // Line-level `---` / `===` or `Segment N:` / `Shot N:` markers.
  std::vector<std::string> dash_parts;
  {
    std::string current;
    bool saw_dash_sep = false;
    std::size_t pos = 0;
    while (pos <= prompt.size()) {
      const std::size_t nl = prompt.find('\n', pos);
      const std::string_view line =
          (nl == std::string_view::npos) ? prompt.substr(pos)
                                         : prompt.substr(pos, nl - pos);
      const std::string_view trimmed = TrimAscii(line);
      if (trimmed == "---" || trimmed == "===") {
        saw_dash_sep = true;
        const std::string_view cur_trim = TrimAscii(current);
        if (!cur_trim.empty()) {
          dash_parts.emplace_back(cur_trim);
        }
        current.clear();
      } else {
        if (!current.empty()) {
          current.push_back('\n');
        }
        current.append(line);
      }
      if (nl == std::string_view::npos) {
        break;
      }
      pos = nl + 1U;
    }
    const std::string_view cur_trim = TrimAscii(current);
    if (!cur_trim.empty()) {
      dash_parts.emplace_back(cur_trim);
    }
    if (saw_dash_sep && dash_parts.size() >= 2U) {
      std::size_t tmp_end = 0;
      const std::size_t p0 = SkipLineDecorators(dash_parts[0], 0);
      const std::size_t p1 = SkipLineDecorators(dash_parts[1], 0);
      const bool first_is_shot =
          (p0 < dash_parts[0].size() &&
           (dash_parts[0][p0] == '[' || dash_parts[0][p0] == '(') &&
           TryParseShotNumberPrefix(dash_parts[0],
                                    SkipSpaces(dash_parts[0], p0 + 1U),
                                    &tmp_end)) ||
          TryParseShotNumberPrefix(dash_parts[0], p0, &tmp_end);
      const bool second_is_shot =
          (p1 < dash_parts[1].size() &&
           (dash_parts[1][p1] == '[' || dash_parts[1][p1] == '(') &&
           TryParseShotNumberPrefix(dash_parts[1],
                                    SkipSpaces(dash_parts[1], p1 + 1U),
                                    &tmp_end)) ||
          TryParseShotNumberPrefix(dash_parts[1], p1, &tmp_end);
      if (header_out != nullptr) {
        if (dash_parts.size() >= 3U && !first_is_shot && second_is_shot) {
          *header_out = std::move(dash_parts[0]);
          dash_parts.erase(dash_parts.begin());
        } else {
          header_out->clear();
        }
      }
      return dash_parts;
    }
  }

  std::vector<std::pair<std::size_t, std::size_t>> markers;
  for (std::size_t pos = 0; pos < prompt.size();) {
    // 1. Inline or line-start bracketed `[Shot 1]`, `[Shot 1: Wide]`, `[Scene #2]`, etc.
    if (prompt[pos] == '[') {
      const std::size_t inner = SkipSpaces(prompt, pos + 1U);
      std::size_t after_shot = inner;
      if (TryParseShotNumberPrefix(prompt, inner, &after_shot)) {
        const std::size_t close_br = prompt.find(']', after_shot);
        if (close_br != std::string_view::npos && close_br - after_shot <= 64U) {
          const std::size_t content_p = SkipDashOrColon(prompt, close_br + 1U);
          markers.emplace_back(pos, content_p);
          pos = content_p;
          continue;
        }
      }
      ++pos;
      continue;
    }
    const bool at_line_start = (pos == 0) || prompt[pos - 1] == '\n';
    if (!at_line_start) {
      ++pos;
      continue;
    }
    const std::size_t p = SkipLineDecorators(prompt, pos);
    // 2. Line-start parenthesized `(Shot 1)` / `(Shot 1: Wide)`.
    if (p < prompt.size() && prompt[p] == '(') {
      const std::size_t inner = SkipSpaces(prompt, p + 1U);
      std::size_t after_shot = inner;
      if (TryParseShotNumberPrefix(prompt, inner, &after_shot)) {
        const std::size_t close_par = prompt.find(')', after_shot);
        if (close_par != std::string_view::npos &&
            close_par - after_shot <= 64U) {
          const std::size_t content_p = SkipDashOrColon(prompt, close_par + 1U);
          markers.emplace_back(pos, content_p);
          pos = content_p;
          continue;
        }
      }
    }
    // 3. Line-start bare or markdown-decorated `Shot 1:`, `**Shot 1:**`,
    //    `### Shot 1 — Close-up`, `Shot 1 (Wide):`, `Scene 2\n...`
    std::size_t after_shot = p;
    if (TryParseShotNumberPrefix(prompt, p, &after_shot)) {
      std::size_t r = SkipSpaces(prompt, after_shot);
      if (r < prompt.size() && (prompt[r] == '(' || prompt[r] == '[')) {
        const char close_ch = (prompt[r] == '(') ? ')' : ']';
        const std::size_t close_sub = prompt.find(close_ch, r + 1U);
        if (close_sub != std::string_view::npos && close_sub - r <= 64U) {
          r = SkipSpaces(prompt, close_sub + 1U);
        }
      }
      while (r < prompt.size() && (prompt[r] == '*' || prompt[r] == '_')) {
        ++r;
      }
      r = SkipSpaces(prompt, r);
      const bool valid_sep =
          (r < prompt.size() &&
           (prompt[r] == ':' || prompt[r] == '-' || prompt[r] == '\n' ||
            prompt[r] == '\r' ||
            prompt.substr(r).starts_with("\xE2\x80\x93") ||
            prompt.substr(r).starts_with("\xE2\x80\x94"))) ||
          (r == prompt.size());
      if (valid_sep) {
        std::size_t content_p = SkipDashOrColon(prompt, r);
        if (content_p < prompt.size() && prompt[content_p] == '\r') {
          ++content_p;
        }
        if (content_p < prompt.size() && prompt[content_p] == '\n') {
          ++content_p;
        }
        markers.emplace_back(pos, content_p);
        pos = content_p;
        continue;
      }
    }
    ++pos;
  }
  if (markers.size() >= 2U) {
    if (header_out != nullptr) {
      *header_out =
          std::string(TrimAscii(prompt.substr(0, markers.front().first)));
    }
    std::vector<std::string> parts;
    for (std::size_t i = 0; i < markers.size(); ++i) {
      const std::size_t end_pos =
          (i + 1U < markers.size()) ? markers[i + 1U].first : prompt.size();
      const std::string_view body = TrimAscii(
          prompt.substr(markers[i].second, end_pos - markers[i].second));
      if (!body.empty()) {
        parts.emplace_back(body);
      }
    }
    if (parts.size() >= 2U) {
      return parts;
    }
  }
  return {};
}

std::vector<std::string> SplitSentences(std::string_view prompt) {
  std::vector<std::string> sentences;
  std::size_t start = 0;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    const char ch = prompt[i];
    bool split_here = false;
    if (ch == '\n') {
      split_here = true;
    } else if (ch == '.' || ch == '!' || ch == '?') {
      const bool prev_digit =
          (i > 0 && prompt[i - 1] >= '0' && prompt[i - 1] <= '9');
      const bool next_digit =
          (i + 1U < prompt.size() && prompt[i + 1U] >= '0' &&
           prompt[i + 1U] <= '9');
      const bool end_of_sentence =
          (i + 1U >= prompt.size() || prompt[i + 1U] == ' ' ||
           prompt[i + 1U] == '\t' || prompt[i + 1U] == '\r' ||
           prompt[i + 1U] == '\n' || prompt[i + 1U] == '"' ||
           prompt[i + 1U] == '\'');
      if (end_of_sentence && !(ch == '.' && prev_digit && next_digit)) {
        split_here = true;
      }
    }
    if (split_here) {
      std::size_t end = i + (ch == '\n' ? 0U : 1U);
      if (end < prompt.size() && (prompt[end] == '"' || prompt[end] == '\'')) {
        ++end;
      }
      const std::string_view piece = TrimAscii(prompt.substr(start, end - start));
      if (!piece.empty()) {
        sentences.emplace_back(piece);
      }
      start = (ch == '\n') ? (i + 1U) : end;
      if (start > i) {
        i = start - 1U;
      }
    }
  }
  if (start < prompt.size()) {
    const std::string_view tail = TrimAscii(prompt.substr(start));
    if (!tail.empty()) {
      sentences.emplace_back(tail);
    }
  }
  return sentences;
}

std::string JoinWithSpace(std::string_view a, std::string_view b) {
  if (a.empty()) {
    return std::string(b);
  }
  if (b.empty()) {
    return std::string(a);
  }
  std::string out(a);
  out.push_back(' ');
  out.append(b);
  return out;
}

}  // namespace

std::vector<std::string> ResolveSegmentPrompts(
    std::string_view full_prompt,
    std::span<const std::string> explicit_segment_prompts,
    std::span<const int> segment_frames, int overlap_pixel_frames) {
  if (segment_frames.empty()) {
    return {};
  }
  const std::size_t n = segment_frames.size();
  const std::string_view trimmed_full = TrimAscii(full_prompt);
  const std::string fallback_full =
      trimmed_full.empty() ? std::string(full_prompt) : std::string(trimmed_full);
  if (n == 1U) {
    if (!explicit_segment_prompts.empty()) {
      const std::string_view t = TrimAscii(explicit_segment_prompts.front());
      if (!t.empty()) {
        return {std::string(t)};
      }
    }
    return {fallback_full};
  }

  // 1. Explicit per-segment prompt overrides.
  if (!explicit_segment_prompts.empty()) {
    std::vector<std::string> result;
    result.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::string_view t = TrimAscii(
          explicit_segment_prompts[std::min(i, explicit_segment_prompts.size() - 1U)]);
      result.push_back(t.empty() ? fallback_full : std::string(t));
    }
    return result;
  }

  // 2. Timestamped beats ([0-5s] ... [5-10s] ..., 0:00-0:05: ..., etc.).
  std::string header;
  const std::vector<TimestampBeat> timed_beats =
      ParseTimestampedBeats(full_prompt, &header);
  if (timed_beats.size() >= 2U) {
    std::vector<std::string> result;
    result.reserve(n);
    int frame_cursor = 0;
    const int step_overlap = std::max(0, overlap_pixel_frames);
    for (std::size_t i = 0; i < n; ++i) {
      const int seg_f = std::max(1, segment_frames[i]);
      const double new_start =
          (i == 0U)
              ? 0.0
              : static_cast<double>(frame_cursor + step_overlap) /
                    kH3FramesPerSecond;
      const double seg_end =
          static_cast<double>(frame_cursor + seg_f) / kH3FramesPerSecond;
      const double new_dur = std::max(0.1, seg_end - new_start);
      const double new_mid = 0.5 * (new_start + seg_end);
      std::size_t primary_idx = timed_beats.size();
      double primary_ov = 0.0;
      std::vector<double> overlaps(timed_beats.size(), 0.0);
      for (std::size_t b = 0; b < timed_beats.size(); ++b) {
        const double ov = std::min(seg_end, timed_beats[b].end_sec) -
                          std::max(new_start, timed_beats[b].start_sec);
        overlaps[b] = ov;
        if (ov > primary_ov) {
          primary_ov = ov;
          primary_idx = b;
        }
      }
      std::string combined;
      if (primary_ov > 0.0) {
        for (std::size_t b = 0; b < timed_beats.size(); ++b) {
          if (b == primary_idx || overlaps[b] >= 0.40 * new_dur) {
            combined = JoinWithSpace(combined, timed_beats[b].text);
          }
        }
      } else {
        std::size_t best = 0;
        double best_dist = 1e18;
        for (std::size_t b = 0; b < timed_beats.size(); ++b) {
          const double b_end = std::min(timed_beats[b].end_sec, seg_end + 10.0);
          const double b_mid = 0.5 * (timed_beats[b].start_sec + b_end);
          const double dist = std::abs(b_mid - new_mid);
          if (dist < best_dist) {
            best_dist = dist;
            best = b;
          }
        }
        combined = timed_beats[best].text;
      }
      result.push_back(JoinWithSpace(header, combined));
      frame_cursor += std::max(1, seg_f - step_overlap);
    }
    return result;
  }

  // 3. Delimited segments (|||, ---, Segment K:, Shot K:).
  std::string delim_header;
  const std::vector<std::string> delim_parts =
      SplitDelimitedBeats(full_prompt, &delim_header);
  if (delim_parts.size() >= 2U) {
    std::vector<std::string> result;
    result.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t idx = (i * delim_parts.size()) / n;
      result.push_back(JoinWithSpace(delim_header, delim_parts[idx]));
    }
    return result;
  }

  // 4. Plain multi-sentence prompt: distribute sentences chronologically.
  const std::vector<std::string> sentences = SplitSentences(full_prompt);
  if (sentences.size() >= 2U) {
    std::vector<std::string> result;
    result.reserve(n);
    const std::size_t s_count = sentences.size();
    for (std::size_t i = 0; i < n; ++i) {
      std::string beat;
      if (s_count >= n) {
        const std::size_t begin_idx = (i * s_count) / n;
        const std::size_t end_idx = std::max(begin_idx + 1U, ((i + 1U) * s_count) / n);
        for (std::size_t j = begin_idx; j < std::min(s_count, end_idx); ++j) {
          beat = JoinWithSpace(beat, sentences[j]);
        }
      } else {
        const std::size_t idx = (i * s_count) / n;
        beat = sentences[idx];
      }
      if (i == 0U) {
        result.push_back(beat);
      } else if (i + 1U == n) {
        result.push_back(
            "Continuing smoothly from the previous scene, concluding the sequence: " +
            beat);
      } else {
        result.push_back(
            "Continuing smoothly from the previous scene (part " +
            std::to_string(i + 1U) + " of " + std::to_string(n) + "): " + beat);
      }
    }
    return result;
  }

  // 5. Short single-sentence prompt: add continuation framing on segments 2..N.
  std::vector<std::string> result;
  result.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (i == 0U) {
      result.push_back(fallback_full);
    } else if (i + 1U == n) {
      result.push_back(
          "Continuing seamlessly from the previous frame and concluding smoothly "
          "(final part " +
          std::to_string(n) + " of " + std::to_string(n) +
          "): " + fallback_full);
    } else {
      result.push_back(
          "Continuing seamlessly from the previous frame with the same subject, "
          "lighting, and ongoing motion (part " +
          std::to_string(i + 1U) + " of " + std::to_string(n) +
          "): " + fallback_full);
    }
  }
  return result;
}

namespace {

#if defined(ENGINE_ENABLE_HIP)
core::Image ExtractFrameImage(const VideoFrames& frames, int frame_index) {
  core::Image image;
  if (frames.width <= 0 || frames.height <= 0 || frames.frame_indices.empty()) {
    return image;
  }
  const int clamped_idx = std::clamp(
      frame_index, 0, static_cast<int>(frames.frame_indices.size()) - 1);
  const std::size_t frame_pixels = static_cast<std::size_t>(frames.width) *
                                   static_cast<std::size_t>(frames.height) * 3U;
  const std::size_t offset =
      static_cast<std::size_t>(clamped_idx) * frame_pixels;
  if (offset + frame_pixels > frames.rgb.size()) {
    return image;
  }
  image.width = static_cast<std::uint32_t>(frames.width);
  image.height = static_cast<std::uint32_t>(frames.height);
  image.pixels.resize(frame_pixels);
  for (std::size_t i = 0; i < frame_pixels; ++i) {
    image.pixels[i] = QuantizeRgb(frames.rgb[offset + i]);
  }
  return image;
}

void AppendSegmentRgb24WithCrossfade(const VideoFrames& frames, int start_frame,
                                     int frame_count, int crossfade_frames,
                                     std::vector<std::uint8_t>* out) {
  if (out == nullptr || frame_count <= 0 || frames.width <= 0 ||
      frames.height <= 0) {
    return;
  }
  const std::size_t frame_pixels = static_cast<std::size_t>(frames.width) *
                                   static_cast<std::size_t>(frames.height) * 3U;
  const int actual_xfade =
      (crossfade_frames > 0 && start_frame >= crossfade_frames &&
       out->size() >= static_cast<std::size_t>(crossfade_frames) * frame_pixels)
          ? crossfade_frames
          : 0;
  for (int f = 0; f < actual_xfade; ++f) {
    const float alpha =
        static_cast<float>(f + 1) / static_cast<float>(actual_xfade + 1);
    const std::size_t dst_offset =
        out->size() -
        static_cast<std::size_t>(actual_xfade - f) * frame_pixels;
    const std::size_t src_offset =
        static_cast<std::size_t>(start_frame - actual_xfade + f) * frame_pixels;
    if (src_offset + frame_pixels <= frames.rgb.size()) {
      for (std::size_t p = 0; p < frame_pixels; ++p) {
        const float prev_v = static_cast<float>((*out)[dst_offset + p]);
        const float next_v =
            static_cast<float>(QuantizeRgb(frames.rgb[src_offset + p]));
        const int blended =
            static_cast<int>(std::llround(prev_v * (1.0F - alpha) + next_v * alpha));
        (*out)[dst_offset + p] =
            static_cast<std::uint8_t>(std::clamp(blended, 0, 255));
      }
    }
  }
  const std::size_t src_offset =
      static_cast<std::size_t>(start_frame) * frame_pixels;
  const std::size_t copy_elems =
      static_cast<std::size_t>(frame_count) * frame_pixels;
  if (src_offset + copy_elems > frames.rgb.size()) {
    return;
  }
  const std::size_t dst_offset = out->size();
  out->resize(dst_offset + copy_elems);
  for (std::size_t i = 0; i < copy_elems; ++i) {
    (*out)[dst_offset + i] = QuantizeRgb(frames.rgb[src_offset + i]);
  }
}

std::vector<float> ExtractVideoLatentTail(std::span<const float> video_latent,
                                          const GenerationGeometry& geometry,
                                          int tail_latents) {
  const int total_t = geometry.temporal.video_latent_frames;
  if (tail_latents <= 0 || tail_latents >= total_t || video_latent.empty()) {
    return {};
  }
  const std::size_t hw = static_cast<std::size_t>(geometry.latent_height) *
                         static_cast<std::size_t>(geometry.latent_width);
  const int start_t = total_t - tail_latents;
  std::vector<float> tail(kH3VideoLatentChannels *
                          static_cast<std::size_t>(tail_latents) * hw);
  for (std::size_t c = 0; c < kH3VideoLatentChannels; ++c) {
    const float* src =
        video_latent.data() +
        (c * static_cast<std::size_t>(total_t) + start_t) * hw;
    float* dst =
        tail.data() + (c * static_cast<std::size_t>(tail_latents)) * hw;
    std::copy_n(src, static_cast<std::size_t>(tail_latents) * hw, dst);
  }
  return tail;
}

std::vector<float> ExtractAudioLatentTail(std::span<const float> audio_latent,
                                          const GenerationGeometry& geometry,
                                          int tail_latents) {
  const int total_t = geometry.temporal.audio_latent_frames;
  if (tail_latents <= 0 || tail_latents >= total_t || audio_latent.empty()) {
    return {};
  }
  const int start_t = total_t - tail_latents;
  std::vector<float> tail(kH3AudioLatentChannels * 2U *
                          static_cast<std::size_t>(tail_latents));
  for (std::size_t c = 0; c < kH3AudioLatentChannels; ++c) {
    for (std::size_t s = 0; s < 2U; ++s) {
      const float* src = audio_latent.data() +
                         (c * 2U + s) * static_cast<std::size_t>(total_t) +
                         start_t;
      float* dst = tail.data() +
                   (c * 2U + s) * static_cast<std::size_t>(tail_latents);
      std::copy_n(src, static_cast<std::size_t>(tail_latents), dst);
    }
  }
  return tail;
}

AudioWaveform SliceWaveformSamples(const AudioWaveform& waveform,
                                   int start_sample, int end_sample) {
  AudioWaveform out;
  out.sample_rate = waveform.sample_rate;
  out.channels = waveform.channels;
  if (waveform.samples <= 0 || waveform.channels <= 0) {
    return out;
  }
  const int clamped_start = std::clamp(start_sample, 0, waveform.samples);
  const int clamped_end =
      std::clamp(end_sample, clamped_start, waveform.samples);
  const int new_samples = clamped_end - clamped_start;
  out.samples = new_samples;
  out.pcm.assign(static_cast<std::size_t>(waveform.channels) * new_samples,
                 0.0F);
  for (int c = 0; c < waveform.channels; ++c) {
    const float* src = waveform.pcm.data() +
                       static_cast<std::size_t>(c) * waveform.samples +
                       clamped_start;
    float* dst = out.pcm.data() + static_cast<std::size_t>(c) * new_samples;
    std::copy_n(src, new_samples, dst);
  }
  return out;
}

struct SegmentProgressContext {
  GenerationProgress outer{nullptr};
  void* outer_opaque{nullptr};
  int segment_index{0};
  int segment_count{1};
};

void ForwardSegmentProgress(std::string_view phase, int completed, int total,
                            void* opaque) {
  auto* ctx = static_cast<SegmentProgressContext*>(opaque);
  if (ctx == nullptr || ctx->outer == nullptr) {
    return;
  }
  if (ctx->segment_count <= 1) {
    ctx->outer(phase, completed, total, ctx->outer_opaque);
    return;
  }
  const std::string tagged = "seg " + std::to_string(ctx->segment_index + 1) +
                             "/" + std::to_string(ctx->segment_count) + " " +
                             std::string(phase);
  ctx->outer(tagged, completed, total, ctx->outer_opaque);
}
#endif

}  // namespace

#if defined(ENGINE_ENABLE_HIP)
namespace {

bool LoadDitLorasForRequest(const GenerationRequest& request,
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
      if (loaded->lora) {
        for (const auto& patch : loaded->lora->patches()) {
          dit_loras->terms[patch.target].push_back({&patch, req_lora.scale});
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
      if (error != nullptr) {
        *error = "failed to load MiniMax H3 LoRA '" + req_lora.name +
                 "': " + exc.what();
      }
      return false;
    }
  }
  *out = std::move(dit_loras);
  return true;
}

void CopyRgb24IntoVideoFrames(std::span<const std::uint8_t> rgb24,
                              VideoFrames* frames) {
  if (frames == nullptr || frames->rgb.size() != rgb24.size()) {
    return;
  }
  for (std::size_t i = 0; i < rgb24.size(); ++i) {
    frames->rgb[i] = static_cast<float>(rgb24[i]) / 255.0F;
  }
}

bool WriteStandaloneDiagnosticFrames(const std::filesystem::path& directory,
                                     std::span<const std::uint8_t> rgb24,
                                     int frame_count, int width, int height,
                                     const CancellationToken* cancellation,
                                     std::string* error) {
  VideoFrames frames;
  frames.width = width;
  frames.height = height;
  frames.frame_indices.resize(static_cast<std::size_t>(frame_count));
  for (int i = 0; i < frame_count; ++i) {
    frames.frame_indices[static_cast<std::size_t>(i)] = i;
  }
  frames.rgb.resize(rgb24.size());
  CopyRgb24IntoVideoFrames(rgb24, &frames);
  return WriteDiagnosticFrames(directory, frames, cancellation, error);
}

bool DecodeLatentsDirectory(const GenerationRequest& request,
                            const ModelInventory& inventory,
                            std::span<const core::Image> ref_images,
                            const std::shared_ptr<const DitLoras>& dit_loras,
                            const CancellationToken* cancellation,
                            GenerationProgress progress, void* progress_opaque,
                            GenerationTelemetry* telemetry,
                            std::string* error) {
  const std::filesystem::path& dir = request.decode_latents_directory;
  const std::filesystem::path manifest_path = dir / "manifest.json";
  json::Value manifest;
  try {
    manifest = json::ParseFile(manifest_path, 1U << 20U);
  } catch (const std::exception& exc) {
    SetError(error, "failed to parse MiniMax H3 latent manifest '" +
                        manifest_path.string() + "': " + exc.what());
    return false;
  }
  int width = request.parameters.internal_width;
  int height = request.parameters.internal_height;
  int frames = request.parameters.frames;
  if (const json::Value* geom = manifest.Find("geometry")) {
    if (const json::Value* w = geom->Find("width"); w && w->IsInteger()) {
      width = static_cast<int>(w->AsInt64());
    }
    if (const json::Value* h = geom->Find("height"); h && h->IsInteger()) {
      height = static_cast<int>(h->AsInt64());
    }
    if (const json::Value* f = geom->Find("frames"); f && f->IsInteger()) {
      frames = static_cast<int>(f->AsInt64());
    }
  }
  const auto geometry = ResolveGenerationGeometry(width, height, frames, error);
  if (!geometry.has_value()) {
    return false;
  }
  const std::size_t video_elements =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(geometry->temporal.video_latent_frames) *
      static_cast<std::size_t>(geometry->latent_height) *
      static_cast<std::size_t>(geometry->latent_width);
  const std::size_t audio_elements =
      kH3AudioLatentChannels * kH3AudioTracks *
      static_cast<std::size_t>(geometry->temporal.audio_latent_frames);
  auto read_f32_file = [&](const std::filesystem::path& path,
                           std::size_t expected_elements,
                           std::vector<float>* out) -> bool {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
      SetError(error, "cannot open saved latent file: " + path.string());
      return false;
    }
    out->resize(expected_elements);
    in.read(reinterpret_cast<char*>(out->data()),
            static_cast<std::streamsize>(expected_elements * sizeof(float)));
    if (!in || in.gcount() != static_cast<std::streamsize>(expected_elements *
                                                           sizeof(float))) {
      SetError(error, "saved latent file size mismatch: " + path.string());
      return false;
    }
    return true;
  };
  std::vector<float> video_latent;
  if (!read_f32_file(dir / "video_final.f32", video_elements, &video_latent)) {
    return false;
  }
  auto begin = Clock::now();
  auto video_decoder = VideoVaeDecoder::Create(
      inventory, {.geometry = *geometry, .fp32 = request.parameters.vae_fp32},
      cancellation, &telemetry->video_vae, error);
  if (video_decoder == nullptr) {
    return false;
  }
  VideoFrames decoded_frames;
  if (!video_decoder->Decode(video_latent, cancellation, nullptr, nullptr,
                             &decoded_frames, &telemetry->video_vae, error)) {
    return false;
  }
  telemetry->video_vae_ms = Milliseconds(begin, Clock::now());
  video_decoder.reset();
  std::vector<std::uint8_t> rgb24 = ToRgb24(decoded_frames);
  if (request.parameters.face_refine && !ref_images.empty()) {
    if (!RefineRgb24VideoFaces(
            request, inventory, ref_images, dit_loras, request.parameters,
            static_cast<int>(decoded_frames.frame_indices.size()),
            decoded_frames.width, decoded_frames.height, &rgb24, cancellation,
            progress, progress_opaque, &telemetry->face_refine_ms, error,
            nullptr, &telemetry->face_refine)) {
      return false;
    }
    CopyRgb24IntoVideoFrames(rgb24, &decoded_frames);
  }
  if (!request.frames_directory.empty() &&
      !WriteDiagnosticFrames(request.frames_directory, decoded_frames,
                             cancellation, error)) {
    return false;
  }
  AudioWaveform waveform;
  const std::filesystem::path audio_path = dir / "audio_final.f32";
  std::error_code fs_err;
  if (request.parameters.decode_audio &&
      std::filesystem::is_regular_file(audio_path, fs_err)) {
    std::vector<float> audio_latent;
    if (!read_f32_file(audio_path, audio_elements, &audio_latent)) {
      return false;
    }
    begin = Clock::now();
    auto audio_decoder = AudioVaeDecoder::Create(
        inventory, geometry->temporal.audio_latent_frames, cancellation,
        &telemetry->audio_vae, error);
    if (audio_decoder == nullptr ||
        !audio_decoder->Decode(audio_latent, cancellation, nullptr, nullptr,
                               &waveform, &telemetry->audio_vae, error)) {
      return false;
    }
    telemetry->audio_vae_ms = Milliseconds(begin, Clock::now());
  } else if (request.parameters.mux) {
    constexpr int kSilentSampleRate = 44100;
    constexpr int kSilentChannels = 2;
    const int frame_count =
        static_cast<int>(decoded_frames.frame_indices.size());
    waveform.sample_rate = kSilentSampleRate;
    waveform.channels = kSilentChannels;
    waveform.samples =
        static_cast<int>(std::llround(static_cast<double>(frame_count) /
                                      kH3FramesPerSecond * kSilentSampleRate));
    waveform.pcm.assign(
        static_cast<std::size_t>(waveform.samples) * kSilentChannels, 0.0F);
  }
  if (request.parameters.mux) {
    begin = Clock::now();
    const int out_w = request.parameters.output_width > 0
                          ? request.parameters.output_width
                          : decoded_frames.width;
    const int out_h = request.parameters.output_height > 0
                          ? request.parameters.output_height
                          : decoded_frames.height;
    if (!WriteSynchronizedMp4(
            request.output_path, rgb24,
            static_cast<int>(decoded_frames.frame_indices.size()),
            {.input_width = decoded_frames.width,
             .input_height = decoded_frames.height,
             .output_width = out_w,
             .output_height = out_h,
             .fps = kH3FramesPerSecond},
            waveform.pcm, waveform.samples, waveform.channels,
            waveform.sample_rate, cancellation, &telemetry->media, error)) {
      return false;
    }
    telemetry->media_ms = Milliseconds(begin, Clock::now());
  }
  return true;
}

}  // namespace
#endif

bool GenerateTextVideo(const GenerationRequest& request,
                       const CancellationToken* cancellation,
                       GenerationProgress progress, void* progress_opaque,
                       GenerationTelemetry* telemetry, std::string* error) {
  if (telemetry != nullptr) {
    *telemetry = {};
  }
#if !defined(ENGINE_ENABLE_HIP)
  (void)request;
  (void)cancellation;
  (void)progress;
  (void)progress_opaque;
  SetError(error,
           "MiniMax H3 generation requires a ROCm HIP-enabled build; no CPU "
           "inference fallback is provided");
  return false;
#else
  const bool has_standalone_input = !request.decode_latents_directory.empty() ||
                                    !request.input_video_path.empty();
  if (request.model_root.empty() || request.source_manifest.empty() ||
      (!has_standalone_input && request.prompt.empty()) ||
      !ValidateGenerationParameters(request.parameters, error) ||
      (request.parameters.mux && request.output_path.empty()) ||
      (!request.parameters.mux && request.frames_directory.empty()) ||
      IsCancelled(cancellation)) {
    if (error != nullptr && error->empty()) {
      SetError(error, "invalid MiniMax H3 text generation request");
    }
    return false;
  }
  if (!request.input_video_path.empty() && request.reference_images.empty()) {
    SetError(error,
             "MiniMax H3 --input-video face refinement requires at least one "
             "--reference");
    return false;
  }
  const bool has_keyframes =
      !request.first_frame_path.empty() || !request.last_frame_path.empty();
  const bool has_references = !request.reference_images.empty();
  const bool has_videos = !request.reference_videos.empty();
  const bool has_ref2va = has_references || has_videos;
  if (request.reference_images.size() > 9U) {
    SetError(error, "MiniMax H3 Ref2VA accepts at most 9 reference images");
    return false;
  }
  if (request.reference_videos.size() > 3U) {
    SetError(error, "MiniMax H3 Ref2VA accepts at most 3 reference videos");
    return false;
  }
  if (request.reference_images.size() + request.reference_videos.size() > 12U) {
    SetError(error, "MiniMax H3 Ref2VA accepts at most 12 references in total");
    return false;
  }
  // The geometry anchor (packed index 0: the first keyframe, or a lone last
  // one) selects the canvas before any model work unless
  // lock_canvas_to_preset is set or Ref2VA references are present; Ref2VA
  // references never bind the output canvas.
  GenerationParameters parameters = request.parameters;
  core::Image first_image;
  core::Image last_image;
  if (has_keyframes) {
    if ((!request.first_frame_path.empty() &&
         !DecodeKeyframe(request.first_frame_path, &first_image, error)) ||
        (!request.last_frame_path.empty() &&
         !DecodeKeyframe(request.last_frame_path, &last_image, error))) {
      return false;
    }
    if (!request.lock_canvas_to_preset && !has_ref2va) {
      const core::Image& anchor =
          request.first_frame_path.empty() ? last_image : first_image;
      auto resolved = ResolveKeyframeParameters(
          request.parameters, static_cast<int>(anchor.width),
          static_cast<int>(anchor.height), error);
      if (!resolved.has_value() ||
          !ValidateGenerationParameters(*resolved, error)) {
        return false;
      }
      parameters = std::move(*resolved);
    }
  }
  std::vector<core::Image> ref_images;
  if (has_references) {
    ref_images.resize(request.reference_images.size());
    for (std::size_t i = 0; i < request.reference_images.size(); ++i) {
      if (!DecodeKeyframe(request.reference_images[i], &ref_images[i], error)) {
        return false;
      }
      const std::uint64_t w = ref_images[i].width;
      const std::uint64_t h = ref_images[i].height;
      if (w > 4U * h || h > 4U * w) {
        SetError(error,
                 "MiniMax H3 reference image aspect ratio must be within 1:4 "
                 "to 4:1");
        return false;
      }
    }
  }
  std::vector<DecodedReferenceVideo> ref_videos;
  if (has_videos) {
    ref_videos.resize(request.reference_videos.size());
    const int ref_vid_short = std::min(
        kH3CanvasShortEdge,
        std::min(parameters.internal_width, parameters.internal_height));
    const std::int64_t ref_vid_pixels = std::min<std::int64_t>(
        kH3CanvasPixelBudget,
        static_cast<std::int64_t>(parameters.internal_width) *
            parameters.internal_height);
    for (std::size_t i = 0; i < request.reference_videos.size(); ++i) {
      if (!DecodeReferenceVideo(request.reference_videos[i], parameters.frames,
                                &ref_videos[i], error, ref_vid_short,
                                ref_vid_pixels)) {
        return false;
      }
    }
  }
  GenerationTelemetry local;
  local.internal_width = parameters.internal_width;
  local.internal_height = parameters.internal_height;
  local.output_width = parameters.output_width;
  local.output_height = parameters.output_height;
  const auto total_begin = Clock::now();
  Report(progress, progress_opaque, "inventory", 0, 1);
  auto begin = Clock::now();
  auto inventory = ModelInventory::Inspect(request.model_root,
                                           request.source_manifest, error);
  local.inventory_ms = Milliseconds(begin, Clock::now());
  if (!inventory.has_value()) {
    return false;
  }
  if (has_ref2va && !inventory->is_ref2va()) {
    SetError(error,
             "MiniMax H3 reference images/videos require the Ref2VA model "
             "checkpoint");
    return false;
  }
  local.inventory = inventory->telemetry();
  Report(progress, progress_opaque, "inventory", 1, 1);

  std::shared_ptr<DitLoras> dit_loras;
  if (!request.loras.empty() &&
      (request.decode_latents_directory.empty() || parameters.face_refine)) {
    if (!LoadDitLorasForRequest(request, *inventory, &dit_loras, error)) {
      return false;
    }
  }

  if (!request.decode_latents_directory.empty()) {
    if (!DecodeLatentsDirectory(request, *inventory, ref_images, dit_loras,
                                cancellation, progress, progress_opaque, &local,
                                error)) {
      return false;
    }
    local.total_ms = Milliseconds(total_begin, Clock::now());
    if (telemetry != nullptr) {
      *telemetry = std::move(local);
    }
    return true;
  }

  if (!request.input_video_path.empty()) {
    DecodedInputVideo input_video;
    if (!DecodeVideoForRefinement(request.input_video_path, &input_video,
                                  error)) {
      return false;
    }
    local.internal_width = input_video.width;
    local.internal_height = input_video.height;
    local.output_width = input_video.width;
    local.output_height = input_video.height;
    if (!RefineRgb24VideoFaces(request, *inventory, ref_images, dit_loras,
                               parameters, input_video.frame_count,
                               input_video.width, input_video.height,
                               &input_video.rgb24, cancellation, progress,
                               progress_opaque, &local.face_refine_ms, error,
                               nullptr, &local.face_refine)) {
      return false;
    }
    if (!request.frames_directory.empty() &&
        !WriteStandaloneDiagnosticFrames(
            request.frames_directory, input_video.rgb24,
            input_video.frame_count, input_video.width, input_video.height,
            cancellation, error)) {
      return false;
    }
    if (parameters.mux) {
      begin = Clock::now();
      if (!WriteSynchronizedMp4(
              request.output_path, input_video.rgb24, input_video.frame_count,
              {.input_width = input_video.width,
               .input_height = input_video.height,
               .output_width = input_video.width,
               .output_height = input_video.height,
               .fps = input_video.fps},
              input_video.audio_pcm, input_video.audio_samples,
              input_video.audio_channels, input_video.audio_sample_rate,
              cancellation, &local.media, error)) {
        return false;
      }
      local.media_ms = Milliseconds(begin, Clock::now());
    }
    local.total_ms = Milliseconds(total_begin, Clock::now());
    if (telemetry != nullptr) {
      *telemetry = std::move(local);
    }
    return true;
  }

  const std::string prompt_sha256 = Sha256(std::span<const unsigned char>(
      reinterpret_cast<const unsigned char*>(request.prompt.data()),
      request.prompt.size()));
  const auto segments = PlanGenerationSegments(
      parameters.frames, error, parameters.segment_seconds,
      parameters.overlap_latents);
  if (!segments.has_value() || segments->empty()) {
    return false;
  }

  bool logged_ref_summary = false;
  const auto run_segment =
      [&](const GenerationParameters& seg_params, std::uint64_t seg_seed,
          std::string_view seg_prompt, const core::Image* seg_first_image,
          const core::Image* seg_last_image,
          const DenoiserPrefixContext* prefix_context, int tail_video_latents,
          int tail_audio_latents,
          const std::filesystem::path& seg_checkpoint_dir,
          GenerationProgress seg_progress, void* seg_progress_opaque,
          bool write_outputs, VideoFrames* out_frames,
          AudioWaveform* out_waveform, std::vector<float>* out_tail_video,
          std::vector<float>* out_tail_audio,
          GenerationTelemetry* seg_telemetry,
          PromptEmbedding* out_reusable_embedding = nullptr) -> bool {
    const std::string seg_prompt_str(seg_prompt);
    const std::string seg_prompt_sha256 = Sha256(std::span<const unsigned char>(
        reinterpret_cast<const unsigned char*>(seg_prompt.data()),
        seg_prompt.size()));
    const bool seg_has_first = seg_first_image != nullptr;
    const bool seg_has_last = seg_last_image != nullptr;
    const bool seg_has_keyframes = seg_has_first || seg_has_last;
    const bool seg_has_checkpoint = !seg_checkpoint_dir.empty();
    CheckpointStage resumed_stage = CheckpointStage::kNone;
    DenoiserCheckpointState denoise_cp;
    if (seg_has_checkpoint && request.resume_from_checkpoint) {
      std::ifstream meta_in(seg_checkpoint_dir / "meta.bin", std::ios::binary);
      CheckpointMeta meta;
      if (meta_in.is_open() && ReadPod(meta_in, &meta) &&
          CheckpointMetaMatches(meta, seg_params, seg_seed, seg_prompt_sha256)) {
        resumed_stage = static_cast<CheckpointStage>(meta.stage);
      }
    }

    const auto geometry = ResolveGenerationGeometry(seg_params.internal_width,
                                                    seg_params.internal_height,
                                                    seg_params.frames, error);
    if (!geometry.has_value()) {
      return false;
    }
    const std::size_t video_elements =
        kH3VideoLatentChannels *
        static_cast<std::size_t>(geometry->temporal.video_latent_frames) *
        static_cast<std::size_t>(geometry->latent_height) *
        static_cast<std::size_t>(geometry->latent_width);

    PromptEmbedding embedding;
    PromptEmbedding uncond_embedding;
    std::vector<float> condition_rows;
    std::vector<double> anchor_temporal;
    std::vector<ConditionBlock> condition_blocks;
    double target_temporal_origin = 0.0;
    std::optional<InitialNoise> noise;
    const float effective_cfg_scale =
        seg_params.decode_audio ? seg_params.cfg_scale : 1.0F;

    if (resumed_stage >= CheckpointStage::kPrompt) {
      InitialNoise loaded_noise;
      if (!LoadPromptCheckpoint(seg_checkpoint_dir, &embedding, &condition_rows,
                                &condition_blocks, &anchor_temporal,
                                &target_temporal_origin, &loaded_noise,
                                error)) {
        return false;
      }
      noise = std::move(loaded_noise);
      seg_telemetry->prompt_tokens = embedding.tokens;
      Report(seg_progress, seg_progress_opaque, "prompt", 1, 1);
    } else {
      begin = Clock::now();
      Tokenizer tokenizer;
      std::vector<std::uint32_t> tokens;
      if (!Tokenizer::Load(request.model_root / inventory->variant_dir() /
                               "tokenizer/tokenizer.json",
                           &tokenizer, error) ||
          !tokenizer.EncodePrompt(seg_prompt_str, &tokens, error) ||
          tokens.empty()) {
        return false;
      }
      local.tokenizer_ms += Milliseconds(begin, Clock::now());
      seg_telemetry->prompt_tokens = tokens.size();

      Report(seg_progress, seg_progress_opaque, "prompt", 0, 1);
      // Reference workflow order (modular_blocks_minimax_h3.py): resize onto
      // the canvas by the index rule, present keyframes/references to the
      // prompt encoder, then VisualVAE-encode. Anchor latents depend only on
      // pixels (fixed posterior seed), so their order against the prompt stream
      // is numerically neutral.
      std::vector<PreparedKeyframe> keyframes;
      if (has_references) {
        const std::vector<ReferenceTargetSize> target_sizes =
            ComputeReferenceTargetSizes(
                ref_images, request.parameters.ref_token_upscale,
                request.parameters.ref_min_long_edge,
                request.parameters.ref_max_vision_tokens,
                seg_params.internal_width, seg_params.internal_height);
        for (std::size_t i = 0; i < ref_images.size(); ++i) {
          keyframes.emplace_back();
          if (!PrepareKeyframe(ref_images[i], target_sizes[i].width,
                               target_sizes[i].height, true, &keyframes.back(),
                               error)) {
            return false;
          }
        }
        if (!logged_ref_summary) {
          logged_ref_summary = true;
          std::cerr << "h3: refs=" << ref_images.size() << " [";
          for (std::size_t i = 0; i < ref_images.size(); ++i) {
            if (i > 0U) {
              std::cerr << ", ";
            }
            const int vtokens =
                (target_sizes[i].width / kH3CanvasMultiple) *
                (target_sizes[i].height / kH3CanvasMultiple);
            std::cerr << "<Picture " << (i + 1U)
                      << ">: " << target_sizes[i].width << 'x'
                      << target_sizes[i].height << " (" << vtokens << "tok)";
          }
          std::cerr << "]\n";
        }
      }
      if (seg_has_keyframes) {
        const int canvas_width = seg_params.internal_width;
        const int canvas_height = seg_params.internal_height;
        const bool lock_fit = request.lock_canvas_to_preset || has_ref2va;
        if (seg_has_first) {
          keyframes.emplace_back();
          if (!PrepareKeyframe(*seg_first_image, canvas_width, canvas_height,
                               lock_fit, &keyframes.back(), error)) {
            return false;
          }
        }
        if (seg_has_last) {
          // A lone last keyframe is packed index 0: the released geometry
          // anchor stretches it (before_encoder.py), while a follower beside a
          // first keyframe (or a locked canvas / Ref2VA combined) takes
          // cover-crop.
          const bool follower = lock_fit || seg_has_first;
          keyframes.emplace_back();
          if (!PrepareKeyframe(*seg_last_image, canvas_width, canvas_height,
                               follower, &keyframes.back(), error)) {
            return false;
          }
        }
      }
      begin = Clock::now();
      std::string prompt_cache_key;
      {
        std::ostringstream key_stream;
        key_stream << inventory->variant_dir() << '|' << seg_prompt_sha256
                   << '|' << keyframes.size() << '|' << ref_videos.size();
        for (const PreparedKeyframe& kf : keyframes) {
          key_stream << '|' << kf.width << 'x' << kf.height << ':'
                     << HashBytes(kf.rgb);
        }
        for (const DecodedReferenceVideo& vid : ref_videos) {
          key_stream << '|' << vid.width << 'x' << vid.height << 'x'
                     << vid.frame_count << ':' << HashBytes(vid.rgb24);
        }
        prompt_cache_key = HashString(key_stream.str());
      }
      if (PromptCache().Get(prompt_cache_key, &embedding)) {
        seg_telemetry->prompt_tokens = embedding.tokens;
      } else if (keyframes.empty() && ref_videos.empty()) {
        if (!EncodePromptLayer50(*inventory, tokens, {}, cancellation,
                                 &embedding, &seg_telemetry->prompt_encoder,
                                 error)) {
          return false;
        }
        PromptCache().Put(prompt_cache_key, embedding);
      } else {
        std::vector<MultimodalBlock> vision_blocks;
        std::vector<KeyframeVision> visions;
        for (std::size_t i = 0; i < keyframes.size(); ++i) {
          KeyframeVision vision;
          if (!image_processor::BuildKeyframeVision(
                  keyframes[i].rgb, keyframes[i].width, keyframes[i].height,
                  &vision, error)) {
            return false;
          }
          vision_blocks.push_back(
              {.prefix_label = "<Picture " + std::to_string(i + 1) + ">: ",
               .is_video = false,
               .grid_h = vision.grid_h,
               .grid_w = vision.grid_w});
          visions.push_back(std::move(vision));
        }
        for (std::size_t v = 0; v < ref_videos.size(); ++v) {
          const DecodedReferenceVideo& vid = ref_videos[v];
          // Sample at 2 fps from 24 fps (stride = 12.0), merge in pairs.
          constexpr double kSampleFps = 2.0;
          constexpr double kStride = 24.0 / kSampleFps;
          std::vector<int> indices;
          double cursor = 0.0;
          while (static_cast<int>(std::llround(cursor)) < vid.frame_count) {
            const int idx = static_cast<int>(std::llround(cursor));
            if (indices.empty() || idx > indices.back()) {
              indices.push_back(idx);
            }
            cursor += kStride;
          }
          if (indices.size() < 2U) {
            SetError(
                error,
                "MiniMax H3 reference video is too short for 2 fps sampling");
            return false;
          }
          std::vector<double> timestamps;
          timestamps.reserve(indices.size() + 1U);
          for (std::size_t k = 0; k < indices.size(); ++k) {
            timestamps.push_back(static_cast<double>(k) / kSampleFps);
          }
          if (timestamps.size() % 2U != 0U) {
            indices.push_back(indices.back());
            timestamps.push_back(timestamps.back());
          }
          const std::size_t frame_bytes =
              static_cast<std::size_t>(vid.width) * vid.height * 3U;
          for (std::size_t p = 0; p < indices.size(); p += 2U) {
            KeyframeVision vision;
            const std::uint8_t* f0 =
                vid.rgb24.data() +
                static_cast<std::size_t>(indices[p]) * frame_bytes;
            const std::uint8_t* f1 =
                vid.rgb24.data() +
                static_cast<std::size_t>(indices[p + 1U]) * frame_bytes;
            if (!image_processor::BuildVideoPairVision(
                    f0, f1, vid.width, vid.height, &vision, error)) {
              if (error != nullptr && error->empty()) {
                SetError(error, "MiniMax H3 BuildVideoPairVision failed (" +
                                    std::to_string(vid.width) + "x" +
                                    std::to_string(vid.height) + ", frames=" +
                                    std::to_string(vid.frame_count) + ")");
              }
              return false;
            }
            const double mean_ts = (timestamps[p] + timestamps[p + 1U]) * 0.5;
            std::ostringstream label;
            if (p == 0U) {
              label << "<Video " << (v + 1) << ">: ";
            }
            label << "<" << std::fixed << std::setprecision(1) << mean_ts
                  << " seconds>";
            vision_blocks.push_back({.prefix_label = label.str(),
                                     .is_video = true,
                                     .grid_h = vision.grid_h,
                                     .grid_w = vision.grid_w});
            visions.push_back(std::move(vision));
          }
        }
        if (!EncodePromptWithVisions(*inventory, tokenizer, seg_prompt_str,
                                     vision_blocks, visions, cancellation,
                                     &embedding, &seg_telemetry->prompt_encoder,
                                     error)) {
          if (error != nullptr && error->empty()) {
            SetError(error, "MiniMax H3 EncodePromptWithVisions failed");
          }
          return false;
        }
        seg_telemetry->prompt_tokens = embedding.tokens;
        PromptCache().Put(prompt_cache_key, embedding);
      }
      if (effective_cfg_scale > 1.0F) {
        const std::string uncond_sha256 = Sha256(std::span<const unsigned char>(
            reinterpret_cast<const unsigned char*>(
                request.negative_prompt.data()),
            request.negative_prompt.size()));
        std::string uncond_cache_key;
        {
          std::ostringstream key_stream;
          key_stream << "uncond|" << inventory->variant_dir() << '|'
                     << uncond_sha256 << '|' << keyframes.size() << '|'
                     << ref_videos.size();
          for (const PreparedKeyframe& kf : keyframes) {
            key_stream << '|' << kf.width << 'x' << kf.height << ':'
                       << HashBytes(kf.rgb);
          }
          for (const DecodedReferenceVideo& vid : ref_videos) {
            key_stream << '|' << vid.width << 'x' << vid.height << 'x'
                       << vid.frame_count << ':' << HashBytes(vid.rgb24);
          }
          uncond_cache_key = HashString(key_stream.str());
        }
        if (!PromptCache().Get(uncond_cache_key, &uncond_embedding)) {
          if (keyframes.empty() && ref_videos.empty()) {
            std::vector<std::uint32_t> uncond_tokens;
            if (!tokenizer.EncodePrompt(request.negative_prompt, &uncond_tokens,
                                        error) ||
                uncond_tokens.empty() ||
                !EncodePromptLayer50(*inventory, uncond_tokens, {},
                                     cancellation, &uncond_embedding,
                                     &local.prompt_encoder, error)) {
              return false;
            }
          } else {
            std::vector<MultimodalBlock> vision_blocks;
            std::vector<KeyframeVision> visions;
            for (std::size_t i = 0; i < keyframes.size(); ++i) {
              KeyframeVision vision;
              if (!image_processor::BuildKeyframeVision(
                      keyframes[i].rgb, keyframes[i].width, keyframes[i].height,
                      &vision, error)) {
                return false;
              }
              vision_blocks.push_back(
                  {.prefix_label = "<Picture " + std::to_string(i + 1) + ">: ",
                   .is_video = false,
                   .grid_h = vision.grid_h,
                   .grid_w = vision.grid_w});
              visions.push_back(std::move(vision));
            }
            for (std::size_t v = 0; v < ref_videos.size(); ++v) {
              const DecodedReferenceVideo& vid = ref_videos[v];
              constexpr double kSampleFps = 2.0;
              constexpr double kStride = 24.0 / kSampleFps;
              std::vector<int> indices;
              double cursor = 0.0;
              while (static_cast<int>(std::llround(cursor)) < vid.frame_count) {
                const int idx = static_cast<int>(std::llround(cursor));
                if (indices.empty() || idx > indices.back()) {
                  indices.push_back(idx);
                }
                cursor += kStride;
              }
              std::vector<double> timestamps;
              timestamps.reserve(indices.size() + 1U);
              for (std::size_t k = 0; k < indices.size(); ++k) {
                timestamps.push_back(static_cast<double>(k) / kSampleFps);
              }
              if (timestamps.size() % 2U != 0U) {
                indices.push_back(indices.back());
                timestamps.push_back(timestamps.back());
              }
              const std::size_t frame_bytes =
                  static_cast<std::size_t>(vid.width) * vid.height * 3U;
              for (std::size_t p = 0; p < indices.size(); p += 2U) {
                KeyframeVision vision;
                const std::uint8_t* f0 =
                    vid.rgb24.data() +
                    static_cast<std::size_t>(indices[p]) * frame_bytes;
                const std::uint8_t* f1 =
                    vid.rgb24.data() +
                    static_cast<std::size_t>(indices[p + 1U]) * frame_bytes;
                if (!image_processor::BuildVideoPairVision(
                        f0, f1, vid.width, vid.height, &vision, error)) {
                  return false;
                }
                const double mean_ts =
                    (timestamps[p] + timestamps[p + 1U]) * 0.5;
                std::ostringstream label;
                if (p == 0U) {
                  label << "<Video " << (v + 1) << ">: ";
                }
                label << "<" << std::fixed << std::setprecision(1) << mean_ts
                      << " seconds>";
                vision_blocks.push_back({.prefix_label = label.str(),
                                         .is_video = true,
                                         .grid_h = vision.grid_h,
                                         .grid_w = vision.grid_w});
                visions.push_back(std::move(vision));
              }
            }
            if (!EncodePromptWithVisions(
                    *inventory, tokenizer, request.negative_prompt,
                    vision_blocks, visions, cancellation, &uncond_embedding,
                    &seg_telemetry->prompt_encoder, error)) {
              return false;
            }
          }
          PromptCache().Put(uncond_cache_key, uncond_embedding);
        }
      }
      seg_telemetry->prompt_ms = Milliseconds(begin, Clock::now());
      Report(seg_progress, seg_progress_opaque, "prompt", 1, 1);

      if (!seg_has_keyframes && !has_references && !has_videos) {
        noise =
            BuildInitialNoise(seg_seed, video_elements, kH3AudioLatentChannels,
                              geometry->temporal.audio_latent_frames, error);
        if (!noise.has_value()) {
          return false;
        }
      } else {
        const std::size_t ref_count = ref_images.size();
        std::vector<std::size_t> cond_latent_sizes;
        cond_latent_sizes.reserve(keyframes.size() + ref_videos.size());
        std::unique_ptr<VideoVaeEncoder> shared_vae_encoder;
        auto ensure_vae_encoder = [&]() -> VideoVaeEncoder* {
          if (shared_vae_encoder == nullptr) {
            shared_vae_encoder = VideoVaeEncoder::Create(
                *inventory, cancellation, nullptr, error);
          }
          return shared_vae_encoder.get();
        };
        auto encode_or_get_keyframe = [&](PreparedKeyframe& kf) -> bool {
          const std::string key =
              HashString(std::string(inventory->variant_dir()) + "|" +
                         std::to_string(kf.width) + "x" +
                         std::to_string(kf.height) + ":" + HashBytes(kf.rgb));
          if (KeyframeLatentCache().Get(key, &kf.latent)) {
            return true;
          }
          VideoVaeEncoder* enc = ensure_vae_encoder();
          if (enc == nullptr) {
            return false;
          }
          if (!EncodeKeyframeLatent(*inventory, kf, cancellation, nullptr,
                                    error, enc)) {
            return false;
          }
          KeyframeLatentCache().Put(key, kf.latent);
          return true;
        };
        for (std::size_t i = 0; i < ref_count; ++i) {
          if (!encode_or_get_keyframe(keyframes[i])) {
            return false;
          }
          const std::size_t lh = static_cast<std::size_t>(keyframes[i].height /
                                                          kH3VaeSpatialRatio);
          const std::size_t lw =
              static_cast<std::size_t>(keyframes[i].width / kH3VaeSpatialRatio);
          cond_latent_sizes.push_back(kH3VideoVaeLatentChannels * lh * lw);
        }
        struct EncodedVideoRef {
          std::vector<float> latent;
          int latent_frames{0};
          int latent_height{0};
          int latent_width{0};
        };
        std::vector<EncodedVideoRef> encoded_videos(ref_videos.size());
        for (std::size_t v = 0; v < ref_videos.size(); ++v) {
          Report(seg_progress, seg_progress_opaque, "video_ref_vae",
                 static_cast<int>(v), static_cast<int>(ref_videos.size()));
          const DecodedReferenceVideo& vid = ref_videos[v];
          VideoVaeEncoder* enc = ensure_vae_encoder();
          if (enc == nullptr) {
            return false;
          }
          if (!EncodeVideoReferenceLatent(
                  *inventory, vid.rgb24, vid.frame_count, vid.width, vid.height,
                  cancellation, nullptr, &encoded_videos[v].latent,
                  &encoded_videos[v].latent_frames, error, enc)) {
            return false;
          }
          Report(seg_progress, seg_progress_opaque, "video_ref_vae",
                 static_cast<int>(v + 1), static_cast<int>(ref_videos.size()));
          encoded_videos[v].latent_height = vid.height / kH3VaeSpatialRatio;
          encoded_videos[v].latent_width = vid.width / kH3VaeSpatialRatio;
          cond_latent_sizes.push_back(encoded_videos[v].latent.size());
        }
        for (std::size_t i = ref_count; i < keyframes.size(); ++i) {
          if (!encode_or_get_keyframe(keyframes[i])) {
            return false;
          }
          const std::size_t lh = static_cast<std::size_t>(keyframes[i].height /
                                                          kH3VaeSpatialRatio);
          const std::size_t lw =
              static_cast<std::size_t>(keyframes[i].width / kH3VaeSpatialRatio);
          cond_latent_sizes.push_back(kH3VideoVaeLatentChannels * lh * lw);
        }
        // Request-stream consumption order (before_denoise.py): one
        // augmentation tensor per condition in packed order, then video, then
        // audio.
        noise = BuildInitialNoise(
            seg_seed, cond_latent_sizes, video_elements, kH3AudioLatentChannels,
            geometry->temporal.audio_latent_frames, error);
        if (!noise.has_value()) {
          return false;
        }
        std::size_t noise_idx = 0;
        double rotary_time = static_cast<double>(embedding.tokens);
        // 1. Image references (distinct integer rotary times starting at
        //    text_rows, matching the upstream Ref2VA layout).
        for (std::size_t i = 0; i < ref_count; ++i, ++noise_idx) {
          std::vector<float> mixed;
          if (!MixKeyframeNoise(keyframes[i], noise->conditions[noise_idx],
                                &mixed, error)) {
            return false;
          }
          const int lh = keyframes[i].height / kH3VaeSpatialRatio;
          const int lw = keyframes[i].width / kH3VaeSpatialRatio;
          const std::size_t rows_for_cond = static_cast<std::size_t>(lh / 2) *
                                            static_cast<std::size_t>(lw / 2);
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
        // 2. Video references
        for (std::size_t v = 0; v < encoded_videos.size(); ++v, ++noise_idx) {
          const EncodedVideoRef& ev = encoded_videos[v];
          PreparedKeyframe tmp;
          tmp.latent = ev.latent;
          std::vector<float> mixed;
          if (!MixKeyframeNoise(tmp, noise->conditions[noise_idx], &mixed,
                                error)) {
            return false;
          }
          const std::size_t rows_for_cond =
              static_cast<std::size_t>(ev.latent_frames) *
              static_cast<std::size_t>(ev.latent_height / 2) *
              static_cast<std::size_t>(ev.latent_width / 2);
          const std::size_t offset = condition_rows.size();
          condition_rows.resize(offset + rows_for_cond * kH3VideoPatchWidth);
          if (!PatchifyVideo(mixed, kH3VideoLatentChannels, ev.latent_frames,
                             ev.latent_height, ev.latent_width,
                             std::span<float>(condition_rows).subspan(offset),
                             error)) {
            return false;
          }
          condition_blocks.push_back({ev.latent_height, ev.latent_width,
                                      rotary_time, ev.latent_frames});
          rotary_time += VideoConditionRotarySpan(ev.latent_frames);
        }
        // 3. Keyframes (FL2VA or combined with Ref2VA)
        if (has_ref2va) {
          target_temporal_origin = rotary_time;
          for (std::size_t i = ref_count; i < keyframes.size();
               ++i, ++noise_idx) {
            std::vector<float> mixed;
            if (!MixKeyframeNoise(keyframes[i], noise->conditions[noise_idx],
                                  &mixed, error)) {
              return false;
            }
            const int lh = keyframes[i].height / kH3VaeSpatialRatio;
            const int lw = keyframes[i].width / kH3VaeSpatialRatio;
            const std::size_t rows_for_cond = static_cast<std::size_t>(lh / 2) *
                                              static_cast<std::size_t>(lw / 2);
            const std::size_t offset = condition_rows.size();
            condition_rows.resize(offset + rows_for_cond * kH3VideoPatchWidth);
            if (!PatchifyVideo(mixed, kH3VideoLatentChannels, 1, lh, lw,
                               std::span<float>(condition_rows).subspan(offset),
                               error)) {
              return false;
            }
          }
          if (seg_has_keyframes) {
            if (seg_has_first) {
              condition_blocks.push_back({geometry->latent_height,
                                          geometry->latent_width,
                                          target_temporal_origin, 1});
            }
            if (seg_has_last) {
              auto anchors = KeyframeAnchorTimes(
                  1, geometry->temporal.video_latent_frames, false, true,
                  error);
              if (!anchors.has_value() || anchors->empty()) {
                return false;
              }
              condition_blocks.push_back(
                  {geometry->latent_height, geometry->latent_width,
                   target_temporal_origin + (anchors->back() - 1.0), 1});
            }
          }
        } else if (seg_has_keyframes) {
          for (std::size_t i = 0; i < keyframes.size(); ++i, ++noise_idx) {
            std::vector<float> mixed;
            if (!MixKeyframeNoise(keyframes[i], noise->conditions[noise_idx],
                                  &mixed, error)) {
              return false;
            }
            const int lh = keyframes[i].height / kH3VaeSpatialRatio;
            const int lw = keyframes[i].width / kH3VaeSpatialRatio;
            const std::size_t rows_for_cond = static_cast<std::size_t>(lh / 2) *
                                              static_cast<std::size_t>(lw / 2);
            const std::size_t offset = condition_rows.size();
            condition_rows.resize(offset + rows_for_cond * kH3VideoPatchWidth);
            if (!PatchifyVideo(mixed, kH3VideoLatentChannels, 1, lh, lw,
                               std::span<float>(condition_rows).subspan(offset),
                               error)) {
              return false;
            }
          }
          auto anchors = KeyframeAnchorTimes(
              embedding.tokens, geometry->temporal.video_latent_frames,
              seg_has_first, seg_has_last, error);
          if (!anchors.has_value()) {
            return false;
          }
          anchor_temporal = std::move(*anchors);
        }
      }
      if (seg_has_checkpoint) {
        if (!SavePromptCheckpoint(seg_checkpoint_dir, embedding, condition_rows,
                                  condition_blocks, anchor_temporal,
                                  target_temporal_origin, *noise, error) ||
            !SaveCheckpointMeta(
                seg_checkpoint_dir,
                MakeCheckpointMeta(seg_params, seg_seed, seg_prompt_sha256,
                                   CheckpointStage::kPrompt, 0),
                error)) {
          return false;
        }
      }
    }

    VideoFrames frames;
    if (resumed_stage >= CheckpointStage::kVideoVae) {
      if (!LoadVideoVaeCheckpoint(seg_checkpoint_dir, &frames, error)) {
        return false;
      }
      if (resumed_stage == CheckpointStage::kVideoVae && seg_has_checkpoint &&
          std::filesystem::exists(seg_checkpoint_dir / "denoise.bin")) {
        if (LoadDenoiseCheckpoint(seg_checkpoint_dir, &denoise_cp, error)) {
          noise->video = denoise_cp.video_latent;
          noise->audio = denoise_cp.audio_latent;
        } else {
          return false;
        }
      }
      Report(seg_progress, seg_progress_opaque, "denoiser",
             seg_params.evaluations, seg_params.evaluations);
      Report(seg_progress, seg_progress_opaque, "video_vae", 1, 1);
      if ((out_tail_video != nullptr || out_tail_audio != nullptr) &&
          seg_has_checkpoint &&
          std::filesystem::exists(seg_checkpoint_dir / "tail_latents.bin")) {
        std::vector<float> loaded_v_tail;
        std::vector<float> loaded_a_tail;
        if (!LoadTailLatentsCheckpoint(seg_checkpoint_dir, &loaded_v_tail,
                                       &loaded_a_tail, error)) {
          return false;
        }
        if (out_tail_video != nullptr) {
          *out_tail_video = std::move(loaded_v_tail);
        }
        if (out_tail_audio != nullptr) {
          *out_tail_audio = std::move(loaded_a_tail);
        }
      }
    } else {
      int start_step = 0;
      if (resumed_stage == CheckpointStage::kDenoise &&
          LoadDenoiseCheckpoint(seg_checkpoint_dir, &denoise_cp, error)) {
        start_step =
            std::clamp(denoise_cp.completed_steps, 0, seg_params.evaluations);
        if (start_step >= seg_params.evaluations) {
          noise->video = denoise_cp.video_latent;
          noise->audio = denoise_cp.audio_latent;
        }
      }
      if (start_step < seg_params.evaluations) {
        std::vector<std::uint8_t> tags =
            !embedding.tags.empty()
                ? embedding.tags
                : std::vector<std::uint8_t>(embedding.tokens, 1);
        std::vector<double> uncond_anchor_temporal;
        std::vector<ConditionBlock> uncond_condition_blocks;
        double uncond_target_temporal_origin = 0.0;
        if (effective_cfg_scale > 1.0F) {
          if (uncond_embedding.tokens == 0) {
            Tokenizer tokenizer;
            std::vector<std::uint32_t> uncond_tokens;
            if (!Tokenizer::Load(request.model_root / inventory->variant_dir() /
                                     "tokenizer/tokenizer.json",
                                 &tokenizer, error) ||
                !tokenizer.EncodePrompt(request.negative_prompt, &uncond_tokens,
                                        error) ||
                uncond_tokens.empty() ||
                !EncodePromptLayer50(*inventory, uncond_tokens, {},
                                     cancellation, &uncond_embedding,
                                     &seg_telemetry->prompt_encoder, error)) {
              return false;
            }
          }
          if (!anchor_temporal.empty()) {
            auto anchors = KeyframeAnchorTimes(
                uncond_embedding.tokens, geometry->temporal.video_latent_frames,
                seg_has_first, seg_has_last, error);
            if (!anchors.has_value()) {
              return false;
            }
            uncond_anchor_temporal = std::move(*anchors);
          } else if (!condition_blocks.empty()) {
            const double delta = static_cast<double>(uncond_embedding.tokens) -
                                 static_cast<double>(embedding.tokens);
            uncond_condition_blocks = condition_blocks;
            for (ConditionBlock& blk : uncond_condition_blocks) {
              blk.temporal += delta;
            }
            if (target_temporal_origin > 0.0) {
              uncond_target_temporal_origin = target_temporal_origin + delta;
            }
          }
        }
        auto denoiser = DenoiserSession::Create(
            *inventory,
            {.geometry = *geometry,
             .evaluations = seg_params.evaluations,
             .text_rows = embedding.tokens,
             .active_blocks = seg_params.active_blocks,
             .reuse_interval = seg_params.reuse_interval,
             .row_parallel_attention = seg_params.row_parallel_attention,
             .condition_video_rows = condition_rows.size() / kH3VideoPatchWidth,
             .cfg_scale = effective_cfg_scale,
             .uncond_text_rows = uncond_embedding.tokens,
             .disable_teacache = seg_params.disable_teacache,
             .dense_attention = seg_params.dense_attention,
             .hf_detail_boost = seg_params.hf_detail_boost,
             .hf_detail_start_ratio = seg_params.hf_detail_start_ratio,
             .loras = dit_loras},
            {.layer50 = embedding.values,
             .tags = tags,
             .uncond_layer50 = uncond_embedding.values,
             .uncond_tags = uncond_embedding.tags,
             .condition_rows = condition_rows,
             .anchor_temporal = anchor_temporal,
             .uncond_anchor_temporal = uncond_anchor_temporal,
             .condition_blocks = condition_blocks,
             .uncond_condition_blocks = uncond_condition_blocks,
             .target_temporal_origin = target_temporal_origin,
             .uncond_target_temporal_origin = uncond_target_temporal_origin},
            cancellation, &seg_telemetry->denoiser, error);
        if (denoiser == nullptr) {
          return false;
        }
        ProgressBridge denoiser_progress{seg_progress, seg_progress_opaque,
                                         "denoiser"};
        DenoiseCheckpointContext cp_ctx{seg_checkpoint_dir, seg_params,
                                        seg_seed, seg_prompt_sha256};
        begin = Clock::now();
        if (!denoiser->DenoiseWithCheckpoints(
                noise->video, noise->audio, start_step,
                start_step > 0 ? &denoise_cp : nullptr, cancellation,
                ForwardDenoiserProgress, &denoiser_progress,
                seg_has_checkpoint ? OnDenoiseStepCheckpoint : nullptr, &cp_ctx,
                &seg_telemetry->denoiser, error, prefix_context)) {
          return false;
        }
        seg_telemetry->denoiser_ms = Milliseconds(begin, Clock::now());
        denoiser.reset();
      } else {
        Report(seg_progress, seg_progress_opaque, "denoiser",
               seg_params.evaluations, seg_params.evaluations);
      }
      if (tail_video_latents > 0 || tail_audio_latents > 0) {
        std::vector<float> v_tail = ExtractVideoLatentTail(
            noise->video, *geometry, tail_video_latents);
        std::vector<float> a_tail =
            seg_params.decode_audio
                ? ExtractAudioLatentTail(noise->audio, *geometry,
                                         tail_audio_latents)
                : std::vector<float>{};
        if (seg_has_checkpoint &&
            !SaveTailLatentsCheckpoint(seg_checkpoint_dir, v_tail, a_tail,
                                       error)) {
          return false;
        }
        if (out_tail_video != nullptr) {
          *out_tail_video = std::move(v_tail);
        }
        if (out_tail_audio != nullptr) {
          *out_tail_audio = std::move(a_tail);
        }
      }
      if (write_outputs && !request.latents_directory.empty()) {
        Report(seg_progress, seg_progress_opaque, "latents", 0, 1);
        const std::span<const unsigned char> prompt_bytes(
            reinterpret_cast<const unsigned char*>(request.prompt.data()),
            request.prompt.size());
        const std::span<const unsigned char> conditioning_bytes(
            reinterpret_cast<const unsigned char*>(embedding.values.data()),
            embedding.values.size() * sizeof(std::uint16_t));
        const LatentManifestContext context{
            .parameters = &seg_params,
            .seed = seg_seed,
            .prompt_sha256 = seg_prompt_sha256,
            .conditioning_sha256 = Sha256(conditioning_bytes),
        };
        if (!WriteLatentsAtomic(request.latents_directory, *geometry,
                                noise->video, noise->audio, &context,
                                cancellation, error)) {
          return false;
        }
        Report(seg_progress, seg_progress_opaque, "latents", 1, 1);
      }

      begin = Clock::now();
      auto video_decoder = VideoVaeDecoder::Create(
          *inventory, {.geometry = *geometry, .fp32 = seg_params.vae_fp32},
          cancellation, &seg_telemetry->video_vae, error);
      if (video_decoder == nullptr) {
        return false;
      }
      ProgressBridge video_progress{seg_progress, seg_progress_opaque,
                                    "video_vae"};
      const bool video_ok =
          seg_params.selected_frames.empty()
              ? video_decoder->Decode(noise->video, cancellation,
                                      ForwardVideoProgress, &video_progress,
                                      &frames, &seg_telemetry->video_vae, error)
              : video_decoder->DecodeSelected(
                    noise->video, seg_params.selected_frames, cancellation,
                    ForwardVideoProgress, &video_progress, &frames,
                    &seg_telemetry->video_vae, error);
      if (!video_ok) {
        return false;
      }
      seg_telemetry->video_vae_ms = Milliseconds(begin, Clock::now());
      seg_telemetry->first_preview_ms = Milliseconds(total_begin, Clock::now());
      video_decoder.reset();
      if (seg_has_checkpoint) {
        if (!SaveVideoVaeCheckpoint(seg_checkpoint_dir, frames, error) ||
            !SaveCheckpointMeta(
                seg_checkpoint_dir,
                MakeCheckpointMeta(seg_params, seg_seed, seg_prompt_sha256,
                                   CheckpointStage::kVideoVae,
                                   seg_params.evaluations),
                error)) {
          return false;
        }
      }
    }

    std::vector<std::uint8_t> refined_rgb24;
    bool has_refined_rgb24 = false;
    const PromptEmbedding* single_ref_emb =
        (ref_images.size() == 1U && ref_videos.empty() && !seg_has_keyframes &&
         !seg_prompt_str.empty() && embedding.tokens > 0U)
            ? &embedding
            : nullptr;
    if (out_reusable_embedding != nullptr && single_ref_emb != nullptr) {
      *out_reusable_embedding = *single_ref_emb;
    }
    if (write_outputs && seg_params.face_refine && !ref_images.empty()) {
      refined_rgb24 = ToRgb24(frames);
      if (!RefineRgb24VideoFaces(
              request, *inventory, ref_images, dit_loras, seg_params,
              static_cast<int>(frames.frame_indices.size()), frames.width,
              frames.height, &refined_rgb24, cancellation, seg_progress,
              seg_progress_opaque, &seg_telemetry->face_refine_ms, error,
              single_ref_emb, &seg_telemetry->face_refine)) {
        return false;
      }
      has_refined_rgb24 = true;
      if (!request.frames_directory.empty() || out_frames != nullptr) {
        CopyRgb24IntoVideoFrames(refined_rgb24, &frames);
      }
    }

    if (write_outputs && !request.frames_directory.empty() &&
        !WriteDiagnosticFrames(request.frames_directory, frames, cancellation,
                               error)) {
      return false;
    }

    AudioWaveform waveform;
    if (seg_params.decode_audio) {
      if (resumed_stage >= CheckpointStage::kAudioVae) {
        if (!LoadAudioVaeCheckpoint(seg_checkpoint_dir, &waveform, error)) {
          return false;
        }
        Report(seg_progress, seg_progress_opaque, "audio_vae", 1, 1);
      } else {
        begin = Clock::now();
        auto audio_decoder = AudioVaeDecoder::Create(
            *inventory, geometry->temporal.audio_latent_frames, cancellation,
            &seg_telemetry->audio_vae, error);
        if (audio_decoder == nullptr) {
          return false;
        }
        ProgressBridge audio_progress{seg_progress, seg_progress_opaque,
                                      "audio_vae"};
        if (!audio_decoder->Decode(
                noise->audio, cancellation, ForwardAudioProgress,
                &audio_progress, &waveform, &seg_telemetry->audio_vae, error)) {
          return false;
        }
        seg_telemetry->audio_vae_ms = Milliseconds(begin, Clock::now());
        audio_decoder.reset();
        if (seg_has_checkpoint) {
          if (!SaveAudioVaeCheckpoint(seg_checkpoint_dir, waveform, error) ||
              !SaveCheckpointMeta(
                  seg_checkpoint_dir,
                  MakeCheckpointMeta(seg_params, seg_seed, seg_prompt_sha256,
                                     CheckpointStage::kAudioVae,
                                     seg_params.evaluations),
                  error)) {
            return false;
          }
        }
      }
    } else if (seg_params.mux) {
      constexpr int kSilentSampleRate = 44100;
      constexpr int kSilentChannels = 2;
      const int frame_count = static_cast<int>(frames.frame_indices.size());
      waveform.sample_rate = kSilentSampleRate;
      waveform.channels = kSilentChannels;
      waveform.samples = static_cast<int>(
          std::llround(static_cast<double>(frame_count) / kH3FramesPerSecond *
                       kSilentSampleRate));
      waveform.pcm.assign(
          static_cast<std::size_t>(waveform.samples) * kSilentChannels, 0.0F);
    }
    if (write_outputs && seg_params.mux) {
      begin = Clock::now();
      const std::vector<std::uint8_t> rgb24 =
          has_refined_rgb24 ? std::move(refined_rgb24) : ToRgb24(frames);
      if (!WriteSynchronizedMp4(request.output_path, rgb24,
                                static_cast<int>(frames.frame_indices.size()),
                                {.input_width = frames.width,
                                 .input_height = frames.height,
                                 .output_width = seg_params.output_width,
                                 .output_height = seg_params.output_height,
                                 .fps = kH3FramesPerSecond},
                                waveform.pcm, waveform.samples,
                                waveform.channels, waveform.sample_rate,
                                cancellation, &seg_telemetry->media, error)) {
        return false;
      }
      seg_telemetry->media_ms = Milliseconds(begin, Clock::now());
    }
    if (out_frames != nullptr) {
      *out_frames = std::move(frames);
    }
    if (out_waveform != nullptr) {
      *out_waveform = std::move(waveform);
    }
    return true;
  };

  const bool has_checkpoint = !request.checkpoint_directory.empty();
  if (segments->size() == 1U) {
    if (!run_segment(parameters, request.seed, request.prompt,
                     request.first_frame_path.empty() ? nullptr : &first_image,
                     request.last_frame_path.empty() ? nullptr : &last_image,
                     nullptr, 0, 0, request.checkpoint_directory, progress,
                     progress_opaque, true, nullptr, nullptr, nullptr, nullptr,
                     &local)) {
      return false;
    }
  } else {
    const int max_seg_frames = std::clamp(
        AlignFrameCount(static_cast<int>(
            std::ceil(parameters.segment_seconds * kH3FramesPerSecond))),
        5, kH3MaximumFrames);
    const SegmentOverlapPlan overlap =
        ResolveSegmentOverlap(max_seg_frames, parameters.overlap_latents);
    const std::vector<std::string> seg_prompts = ResolveSegmentPrompts(
        request.prompt, parameters.segment_prompts, *segments,
        overlap.pixel_frames);
    std::vector<std::uint8_t> combined_rgb24;
    std::vector<AudioSplicePiece> audio_pieces;
    audio_pieces.reserve(segments->size());
    core::Image prev_anchor_frame;
    std::vector<float> prev_video_tail;
    std::vector<float> prev_audio_tail;
    int total_kept_frames = 0;
    int frame_width = 0;
    int frame_height = 0;
    PromptEmbedding reusable_embedding;
    int seg_timeline_cursor = 0;

    for (std::size_t seg_idx = 0; seg_idx < segments->size(); ++seg_idx) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 multi-segment generation cancelled");
        return false;
      }
      GenerationParameters seg_params = parameters;
      seg_params.frames = (*segments)[seg_idx];
      seg_params.mux = false;
      const core::Image* seg_first =
          (seg_idx == 0)
              ? (request.first_frame_path.empty() ? nullptr : &first_image)
              : &prev_anchor_frame;
      const core::Image* seg_last =
          (seg_idx + 1U == segments->size() && !request.last_frame_path.empty())
              ? &last_image
              : nullptr;
      DenoiserPrefixContext prefix_ctx;
      const DenoiserPrefixContext* prefix_ptr = nullptr;
      if (seg_idx > 0U &&
          (!prev_video_tail.empty() || !prev_audio_tail.empty())) {
        prefix_ctx.video_latent = prev_video_tail;
        prefix_ctx.video_prefix_latents =
            prev_video_tail.empty() ? 0 : overlap.video_latents;
        prefix_ctx.video_feather_latents =
            std::min(2, std::max(0, prefix_ctx.video_prefix_latents - 1));
        prefix_ctx.audio_latent = prev_audio_tail;
        prefix_ctx.audio_prefix_latents =
            prev_audio_tail.empty() ? 0 : overlap.audio_latents;
        prefix_ctx.audio_feather_latents =
            std::min(5, std::max(0, prefix_ctx.audio_prefix_latents / 4));
        prefix_ptr = &prefix_ctx;
      }
      const bool need_tail = (seg_idx + 1U < segments->size());
      const std::filesystem::path seg_cp_dir =
          has_checkpoint ? (request.checkpoint_directory /
                            ("seg_" + std::to_string(seg_idx)))
                         : std::filesystem::path{};
      const std::uint64_t seg_seed =
          request.seed ^
          (static_cast<std::uint64_t>(seg_idx) * 0x9E3779B97F4A7C15ULL);
      SegmentProgressContext seg_prog{progress, progress_opaque,
                                      static_cast<int>(seg_idx),
                                      static_cast<int>(segments->size())};
      {
        const double t0 =
            static_cast<double>(seg_timeline_cursor) / kH3FramesPerSecond;
        const double t1 =
            static_cast<double>(seg_timeline_cursor + seg_params.frames) /
            kH3FramesPerSecond;
        std::string preview;
        preview.reserve(124);
        for (const char ch : seg_prompts[seg_idx]) {
          if (preview.size() >= 120) {
            preview.append("...");
            break;
          }
          preview.push_back((ch == '\n' || ch == '\r' || ch == '\t') ? ' ' : ch);
        }
        std::cerr << std::fixed << std::setprecision(1) << "h3: seg "
                  << (seg_idx + 1U) << '/' << segments->size() << " [" << t0
                  << "s-" << t1 << "s] prompt=\"" << preview << "\"\n";
      }
      seg_timeline_cursor +=
          std::max(1, seg_params.frames - overlap.pixel_frames);
      VideoFrames seg_frames;
      AudioWaveform seg_waveform;
      std::vector<float> next_video_tail;
      std::vector<float> next_audio_tail;
      GenerationTelemetry seg_local;
      if (!run_segment(seg_params, seg_seed, seg_prompts[seg_idx], seg_first,
                       seg_last, prefix_ptr,
                       need_tail ? overlap.video_latents : 0,
                       need_tail ? overlap.audio_latents : 0, seg_cp_dir,
                       ForwardSegmentProgress, &seg_prog, false, &seg_frames,
                       &seg_waveform, need_tail ? &next_video_tail : nullptr,
                       need_tail ? &next_audio_tail : nullptr, &seg_local,
                       seg_idx == 0U ? &reusable_embedding : nullptr)) {
        return false;
      }
      frame_width = seg_frames.width;
      frame_height = seg_frames.height;

      const int seg_frame_count =
          static_cast<int>(seg_frames.frame_indices.size());
      const int start_frame = (seg_idx == 0U) ? 0 : overlap.pixel_frames;
      const int available = std::max(0, seg_frame_count - start_frame);
      const int frames_to_keep =
          std::min(available, parameters.frames - total_kept_frames);
      const int video_xfade =
          (seg_idx > 0U && overlap.video_latents > 0)
              ? std::min(3, overlap.pixel_frames)
              : 0;
      AppendSegmentRgb24WithCrossfade(seg_frames, start_frame, frames_to_keep,
                                      video_xfade, &combined_rgb24);
      total_kept_frames += frames_to_keep;
      if (need_tail) {
        prev_anchor_frame = ExtractFrameImage(
            seg_frames, std::max(0, seg_frame_count - overlap.pixel_frames));
        prev_video_tail = std::move(next_video_tail);
        prev_audio_tail = std::move(next_audio_tail);
      }
      seg_frames.rgb.clear();
      seg_frames.rgb.shrink_to_fit();

      if (parameters.decode_audio && seg_waveform.samples > 0 &&
          seg_waveform.sample_rate > 0) {
        const int nom_start = static_cast<int>(std::llround(
            static_cast<double>(start_frame) * seg_waveform.samples /
            seg_frame_count));
        const int nom_end = static_cast<int>(std::llround(
            static_cast<double>(start_frame + frames_to_keep) *
            seg_waveform.samples / seg_frame_count));
        const int sr = seg_waveform.sample_rate;
        const int overlap_samps_nominal = static_cast<int>(std::llround(
            static_cast<double>(overlap.pixel_frames) * sr /
            kH3FramesPerSecond));
        const int boundary_fade =
            (overlap.audio_latents > 0)
                ? std::min(sr * 150 / 1000, overlap_samps_nominal / 2)
                : (sr / 50);
        const int boundary_margin =
            (overlap.audio_latents > 0)
                ? std::min(sr / 40,
                           std::max(0, (overlap_samps_nominal - boundary_fade) / 2))
                : 0;
        const bool is_first = (seg_idx == 0U);
        const bool is_last = (seg_idx + 1U == segments->size());
        const int slice_start =
            is_first ? 0
                     : std::max(0, nom_start - boundary_margin - boundary_fade);
        const int slice_end =
            is_last ? nom_end : std::max(slice_start, nom_end - boundary_margin);
        const int actual_overlap =
            is_first ? 0
                     : std::max(0, (nom_start - boundary_margin) - slice_start);
        audio_pieces.push_back(
            {SliceWaveformSamples(seg_waveform, slice_start, slice_end),
             actual_overlap});
      }

      if (seg_idx == 0U) {
        local.prompt_tokens = seg_local.prompt_tokens;
        local.prompt_encoder = std::move(seg_local.prompt_encoder);
        local.first_preview_ms = seg_local.first_preview_ms;
      }
      local.prompt_ms += seg_local.prompt_ms;
      local.denoiser_ms += seg_local.denoiser_ms;
      local.video_vae_ms += seg_local.video_vae_ms;
      local.audio_vae_ms += seg_local.audio_vae_ms;
      local.denoiser = seg_local.denoiser;
      local.video_vae = seg_local.video_vae;
      local.audio_vae = seg_local.audio_vae;
    }

    AudioWaveform combined_waveform;
    if (parameters.decode_audio) {
      SpliceAudioWaveforms(audio_pieces, &combined_waveform);
      audio_pieces.clear();
    } else if (parameters.mux) {
      constexpr int kSilentSampleRate = 44100;
      constexpr int kSilentChannels = 2;
      combined_waveform.sample_rate = kSilentSampleRate;
      combined_waveform.channels = kSilentChannels;
      combined_waveform.samples = static_cast<int>(
          std::llround(static_cast<double>(total_kept_frames) /
                       kH3FramesPerSecond * kSilentSampleRate));
      combined_waveform.pcm.assign(
          static_cast<std::size_t>(combined_waveform.samples) * kSilentChannels,
          0.0F);
    }

    if (parameters.mux) {
      if (parameters.face_refine && !ref_images.empty()) {
        const PromptEmbedding* single_ref_emb =
            (reusable_embedding.tokens > 0U) ? &reusable_embedding : nullptr;
        if (!RefineRgb24VideoFaces(
                request, *inventory, ref_images, dit_loras, parameters,
                total_kept_frames, frame_width, frame_height, &combined_rgb24,
                cancellation, progress, progress_opaque,
                &local.face_refine_ms, error, single_ref_emb,
                &local.face_refine)) {
          return false;
        }
      }
      Report(progress, progress_opaque, "media", 0, 1);
      begin = Clock::now();
      if (!WriteSynchronizedMp4(
              request.output_path, combined_rgb24, total_kept_frames,
              {.input_width = frame_width,
               .input_height = frame_height,
               .output_width = parameters.output_width,
               .output_height = parameters.output_height,
               .fps = kH3FramesPerSecond},
              combined_waveform.pcm, combined_waveform.samples,
              combined_waveform.channels, combined_waveform.sample_rate,
              cancellation, &local.media, error)) {
        return false;
      }
      local.media_ms = Milliseconds(begin, Clock::now());
      Report(progress, progress_opaque, "media", 1, 1);
    }
  }
  if (has_checkpoint) {
    std::error_code ignored;
    std::filesystem::remove_all(request.checkpoint_directory, ignored);
  }
  local.total_ms = Milliseconds(total_begin, Clock::now());
  if (telemetry != nullptr) {
    *telemetry = std::move(local);
  }
  return true;
#endif
}

std::string GenerationTelemetryJson(const GenerationTelemetry& telemetry) {
  std::uint64_t prompt_weight_bytes = 0;
  double prompt_load_ms = 0.0;
  double prompt_prefetch_wait_ms = 0.0;
  double prompt_submit_ms = 0.0;
  double prompt_gpu_ms = 0.0;
  for (const PromptEncoderLayerTelemetry& layer :
       telemetry.prompt_encoder.layers) {
    prompt_weight_bytes += layer.weight_bytes;
    prompt_load_ms += layer.load_ms;
    prompt_prefetch_wait_ms += layer.prefetch_wait_ms;
    prompt_submit_ms += layer.submit_ms;
    prompt_gpu_ms += layer.gpu_ms;
  }
  std::ostringstream output;
  output << std::fixed << std::setprecision(3) << "{\n"
         << "  \"schema\": \"gufo.minimax-h3-generation-telemetry.v1\",\n"
         << "  \"prompt_tokens\": " << telemetry.prompt_tokens << ",\n"
         << "  \"internal_width\": " << telemetry.internal_width << ",\n"
         << "  \"internal_height\": " << telemetry.internal_height << ",\n"
         << "  \"output_width\": " << telemetry.output_width << ",\n"
         << "  \"output_height\": " << telemetry.output_height << ",\n"
         << "  \"inventory_ms\": " << telemetry.inventory_ms << ",\n"
         << "  \"inventory_json_bytes\": "
         << telemetry.inventory.json_bytes_read << ",\n"
         << "  \"inventory_header_bytes\": "
         << telemetry.inventory.safetensors_header_bytes_read << ",\n"
         << "  \"inventory_payload_bytes\": "
         << telemetry.inventory.payload_bytes_read << ",\n"
         << "  \"tokenizer_ms\": " << telemetry.tokenizer_ms << ",\n"
         << "  \"prompt_ms\": " << telemetry.prompt_ms << ",\n"
         << "  \"prompt_weight_bytes\": " << prompt_weight_bytes << ",\n"
         << "  \"prompt_load_ms\": " << prompt_load_ms << ",\n"
         << "  \"prompt_prefetch_wait_ms\": " << prompt_prefetch_wait_ms
         << ",\n"
         << "  \"prompt_submit_ms\": " << prompt_submit_ms << ",\n"
         << "  \"prompt_gpu_ms\": " << prompt_gpu_ms << ",\n"
         << "  \"prompt_peak_device_bytes\": "
         << telemetry.prompt_encoder.peak_device_bytes << ",\n"
         << "  \"prompt_peak_registered_host_bytes\": "
         << telemetry.prompt_encoder.peak_registered_host_bytes << ",\n"
         << "  \"prompt_live_registered_host_bytes_after\": "
         << telemetry.prompt_encoder.live_registered_host_bytes_after << ",\n"
         << "  \"prompt_layers\": [";
  for (std::size_t index = 0; index < telemetry.prompt_encoder.layers.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    const PromptEncoderLayerTelemetry& layer =
        telemetry.prompt_encoder.layers[index];
    output << "{\"layer\": " << layer.layer
           << ", \"weight_bytes\": " << layer.weight_bytes
           << ", \"load_ms\": " << layer.load_ms
           << ", \"prefetch_wait_ms\": " << layer.prefetch_wait_ms
           << ", \"submit_ms\": " << layer.submit_ms
           << ", \"gpu_ms\": " << layer.gpu_ms
           << ", \"dispatches\": " << layer.dispatches << "}";
  }
  output << "],\n"
         << "  \"denoiser_ms\": " << telemetry.denoiser_ms << ",\n"
         << "  \"denoiser_setup_ms\": " << telemetry.denoiser.setup_ms << ",\n"
         << "  \"denoiser_text_refiner_ms\": "
         << telemetry.denoiser.text_refiner_ms << ",\n"
         << "  \"denoiser_adaln_precompute_ms\": "
         << telemetry.denoiser.adaln_precompute_ms << ",\n"
         << "  \"denoiser_core_load_ms\": " << telemetry.denoiser.core_load_ms
         << ",\n"
         << "  \"denoiser_lora_merge_ms\": " << telemetry.denoiser.lora_merge_ms
         << ",\n"
         << "  \"denoiser_sampler_ms\": " << telemetry.denoiser.sampler_ms
         << ",\n"
         << "  \"denoiser_evaluations\": "
         << telemetry.denoiser.forward_ms.size() << ",\n"
         << "  \"denoiser_forward_ms\": [";
  for (std::size_t index = 0; index < telemetry.denoiser.forward_ms.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << telemetry.denoiser.forward_ms[index];
  }
  output << "],\n"
         << "  \"denoiser_core_weight_bytes\": "
         << telemetry.denoiser.core_weight_bytes << ",\n"
         << "  \"denoiser_persistent_bytes\": "
         << telemetry.denoiser.persistent_bytes << ",\n"
         << "  \"denoiser_scratch_bytes\": " << telemetry.denoiser.scratch_bytes
         << ",\n"
         << "  \"denoiser_cumulative_allocation_bytes\": "
         << telemetry.denoiser.cumulative_allocation_bytes << ",\n"
         << "  \"denoiser_core_gemm_plan_validations\": "
         << telemetry.denoiser.core_gemm_plan_validations << ",\n"
         << "  \"video_vae_ms\": " << telemetry.video_vae_ms << ",\n"
         << "  \"face_refine_ms\": " << telemetry.face_refine_ms << ",\n"
         << "  \"face_refine_detail\": {\n"
         << "    \"track_ms\": " << telemetry.face_refine.track_ms << ",\n"
         << "    \"resize_up_ms\": " << telemetry.face_refine.resize_up_ms
         << ",\n"
         << "    \"vae_enc_ms\": " << telemetry.face_refine.vae_enc_ms << ",\n"
         << "    \"prompt_ms\": " << telemetry.face_refine.prompt_ms << ",\n"
         << "    \"dit_setup_ms\": " << telemetry.face_refine.dit_setup_ms
         << ",\n"
         << "    \"dit_denoise_ms\": " << telemetry.face_refine.dit_denoise_ms
         << ",\n"
         << "    \"vae_dec_ms\": " << telemetry.face_refine.vae_dec_ms << ",\n"
         << "    \"blend_ms\": " << telemetry.face_refine.blend_ms << ",\n"
         << "    \"tracks_total\": " << telemetry.face_refine.tracks_total
         << ",\n"
         << "    \"tracks_skipped_closeup\": "
         << telemetry.face_refine.tracks_skipped_closeup << ",\n"
         << "    \"chunks_processed\": "
         << telemetry.face_refine.chunks_processed << ",\n"
         << "    \"refine_size\": " << telemetry.face_refine.refine_size
         << ",\n"
         << "    \"refine_steps\": " << telemetry.face_refine.refine_steps
         << "\n"
         << "  },\n"
         << "  \"video_vae_load_ms\": " << telemetry.video_vae.load_ms << ",\n"
         << "  \"video_vae_decode_ms\": " << telemetry.video_vae.decode_ms
         << ",\n"
         << "  \"video_vae_tile_ms\": [";
  for (std::size_t index = 0; index < telemetry.video_vae.tile_ms.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << telemetry.video_vae.tile_ms[index];
  }
  output << "],\n"
         << "  \"first_preview_ms\": " << telemetry.first_preview_ms << ",\n"
         << "  \"audio_vae_ms\": " << telemetry.audio_vae_ms << ",\n"
         << "  \"audio_vae_load_ms\": " << telemetry.audio_vae.load_ms << ",\n"
         << "  \"audio_vae_decode_ms\": " << telemetry.audio_vae.decode_ms
         << ",\n"
         << "  \"audio_vae_stage_ms\": [";
  for (std::size_t index = 0; index < telemetry.audio_vae.stage_ms.size();
       ++index) {
    if (index != 0) {
      output << ", ";
    }
    output << telemetry.audio_vae.stage_ms[index];
  }
  output
      << "],\n"
      << "  \"media_ms\": " << telemetry.media_ms << ",\n"
      << "  \"media_maximum_audio_staging_bytes\": "
      << telemetry.media.maximum_audio_staging_bytes << ",\n"
      << "  \"media_child_status\": " << telemetry.media.child_status << ",\n"
      << "  \"media_cancelled\": "
      << (telemetry.media.cancelled ? "true" : "false") << ",\n"
      << "  \"total_ms\": " << telemetry.total_ms << ",\n"
      << "  \"peak_denoiser_bytes\": " << telemetry.denoiser.peak_live_bytes
      << ",\n"
      << "  \"peak_video_vae_bytes\": " << telemetry.video_vae.peak_live_bytes
      << ",\n"
      << "  \"peak_audio_vae_bytes\": " << telemetry.audio_vae.peak_live_bytes
      << ",\n"
      << "  \"prompt_dispatches\": "
      << telemetry.prompt_encoder.total_dispatches << ",\n"
      << "  \"denoiser_dispatches\": " << telemetry.denoiser.dispatches << ",\n"
      << "  \"denoiser_attention_kernel\": \""
      << (telemetry.denoiser.row_parallel_attention ? "row_parallel" : "scalar")
      << "\",\n"
      << "  \"video_vae_dispatches\": " << telemetry.video_vae.dispatches
      << ",\n"
      << "  \"audio_vae_dispatches\": " << telemetry.audio_vae.dispatches
      << ",\n"
      << "  \"media_video_bytes\": " << telemetry.media.video_bytes << ",\n"
      << "  \"media_audio_bytes\": " << telemetry.media.audio_bytes << ",\n"
      << "  \"minor_page_faults\": "
      << telemetry.denoiser.minor_page_faults +
             telemetry.video_vae.minor_page_faults +
             telemetry.audio_vae.minor_page_faults
      << ",\n"
      << "  \"major_page_faults\": "
      << telemetry.denoiser.major_page_faults +
             telemetry.video_vae.major_page_faults +
             telemetry.audio_vae.major_page_faults
      << ",\n"
      << "  \"swap_bytes\": "
      << std::max({telemetry.denoiser.swap_bytes,
                   telemetry.video_vae.swap_bytes,
                   telemetry.audio_vae.swap_bytes})
      << "\n}\n";
  return output.str();
}

}  // namespace gufo::minimax_h3
