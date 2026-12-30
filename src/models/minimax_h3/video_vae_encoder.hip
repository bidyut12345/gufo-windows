// Model-private VisualVAE encoder device graph using native FP32 Winograd
// F(4x4, 3x3) and direct causal 3D convolutions (video_vae_conv).
//
// The 3x3x3 convolutions of EncoderFCN3D are causal: conv.py's
// _apply_temporal_padding prepends two zero frames, so a still needs only the
// last temporal tap. GroupNorm (32 groups, eps 1e-6, affine) stays per-plane
// exactly as norm.py:get_group_norm_3d with use_t_isolated_gn=true;
// Downsample3D pre-pads right/bottom only (F.pad (0,1,0,1) reflect) before a
// stride-2 k3 conv with no conv-side spatial padding. Activations are
// [frame][position][channel] between kernels; only the public boundaries are
// planar.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/video_vae_conv.hip.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

#if defined(ENGINE_ENABLE_HIP)

namespace gufo::minimax_h3 {
namespace {

constexpr int kTemporalTaps = 3;
constexpr int kClipChunkFrames = 17;
constexpr std::array<int, kH3VaeEncoderLevels> kH3VaeEncoderTemporalDownsample{
    1, 2, 2, 1, 1, 1};
static_assert(video_vae_conv::kNormGroups == kH3VaeEncoderGroupNormGroups);

void EncSetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

bool EncCheckLaunch(std::string_view phase, std::string* error) {
  const hipError_t status = hipGetLastError();
  if (status == hipSuccess) {
    return true;
  }
  EncSetError(error, std::string("MiniMax H3 VisualVAE encoder ") +
                         std::string(phase) +
                         " launch: " + hipGetErrorString(status));
  return false;
}

bool EncSync(hipStream_t stream, std::string_view phase, std::string* error) {
  const hipError_t status = hipStreamSynchronize(stream);
  if (status == hipSuccess) {
    return true;
  }
  EncSetError(error, std::string("MiniMax H3 VisualVAE encoder ") +
                         std::string(phase) +
                         " synchronize: " + hipGetErrorString(status));
  return false;
}

class EncDeviceBuffer {
public:
  EncDeviceBuffer() = default;
  ~EncDeviceBuffer() { Reset(); }
  EncDeviceBuffer(const EncDeviceBuffer&) = delete;
  EncDeviceBuffer& operator=(const EncDeviceBuffer&) = delete;
  EncDeviceBuffer(EncDeviceBuffer&& other) noexcept
      : data_(other.data_), bytes_(other.bytes_) {
    other.data_ = nullptr;
    other.bytes_ = 0;
  }
  EncDeviceBuffer& operator=(EncDeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = other.data_;
      bytes_ = other.bytes_;
      other.data_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  [[nodiscard]] bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      EncSetError(error, std::string("allocate MiniMax H3 VisualVAE encoder "
                                     "buffer: ") +
                             hipGetErrorString(status));
      return false;
    }
    bytes_ = bytes;
    return true;
  }

  void Reset() noexcept {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
    }
    bytes_ = 0;
  }

  template<typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template<typename T>
  [[nodiscard]] const T* As() const noexcept {
    return static_cast<const T*>(data_);
  }
  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

struct ConvolutionWeights {
  EncDeviceBuffer packed;
  EncDeviceBuffer bias;
  video_vae_conv::Weights view;
};

struct NormWeights {
  EncDeviceBuffer weight;
  EncDeviceBuffer bias;
};

struct ResidualBlock {
  std::array<NormWeights, 2> norms;
  std::array<ConvolutionWeights, 2> convolutions;
  std::array<ConvolutionWeights, 2> convolutions_3d;
  // 1x1, where the block changes the number of channels (shared by 2D and 3D).
  std::optional<ConvolutionWeights> shortcut;
};

struct Level {
  std::array<ResidualBlock, kH3VaeEncoderResidualBlocks> blocks;
  std::optional<ConvolutionWeights> downsample;
  std::optional<ConvolutionWeights> downsample_3d;
};

bool LoadTensorHost(const ModelInventory& inventory, std::string_view name,
                    std::vector<float>& out, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    EncSetError(error, "MiniMax H3 VisualVAE encoder tensor is missing: " +
                           std::string(name));
    return false;
  }
  if (descriptor->dtype != DType::kFloat32) {
    EncSetError(error, "MiniMax H3 VisualVAE encoder tensor dtype differs: " +
                           std::string(name));
    return false;
  }
  if (descriptor->payload_bytes >
      std::numeric_limits<std::size_t>::max() - sizeof(float)) {
    EncSetError(error, "MiniMax H3 VisualVAE encoder tensor too large: " +
                           std::string(name));
    return false;
  }
  out.resize(static_cast<std::size_t>(descriptor->payload_bytes) /
             sizeof(float));
  const std::filesystem::path path = inventory.model_root() / descriptor->shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    EncSetError(error, "cannot open MiniMax H3 VisualVAE encoder shard " +
                           path.string() + ": " + open_error);
    return false;
  }
  std::size_t read_bytes = 0;
  while (read_bytes < out.size() * sizeof(float)) {
    const std::size_t result = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(out.data()) + read_bytes,
        out.size() * sizeof(float) - read_bytes,
        descriptor->file_offset + read_bytes);
    if (result == 0) {
      platform::CloseFile(file);
      EncSetError(error, "short read loading MiniMax H3 VisualVAE encoder "
                         "tensor " +
                             std::string(name));
      return false;
    }
    read_bytes += result;
  }
  platform::CloseFile(file);
  return true;
}

// Position-major -> planar transpose of a small host block.
void TransposeToPlanar(std::span<const float> source, int channels, int height,
                       int width, std::vector<float>& destination) {
  const std::size_t hw = static_cast<std::size_t>(height) * width;
  destination.assign(hw * static_cast<std::size_t>(channels), 0.0F);
  for (std::size_t pos = 0; pos < hw; ++pos) {
    const float* src_px = source.data() + pos * static_cast<std::size_t>(channels);
    for (int c = 0; c < channels; ++c) {
      destination[static_cast<std::size_t>(c) * hw + pos] = src_px[c];
    }
  }
}

}  // namespace

struct VideoVaeEncoder::Impl {
  const ModelInventory* inventory{nullptr};
  hipStream_t stream{nullptr};

  ConvolutionWeights conv_in;
  ConvolutionWeights conv_in_3d;
  std::array<Level, kH3VaeEncoderLevels> levels;
  NormWeights norm_out;
  ConvolutionWeights conv_out;
  ConvolutionWeights conv_out_3d;
  ConvolutionWeights quant;
  bool loaded_3d{false};
  std::uint64_t weight_bytes{0};

  std::array<EncDeviceBuffer, 3> activations;
  EncDeviceBuffer input_tile;
  EncDeviceBuffer scratch;
  EncDeviceBuffer statistics;
  EncDeviceBuffer factors;
  std::vector<float> gathered_tile_host;

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  [[nodiscard]] std::uint64_t PersistentBytes() const {
    std::uint64_t bytes = input_tile.bytes() + scratch.bytes() +
                          statistics.bytes() + factors.bytes();
    for (const EncDeviceBuffer& buffer : activations) {
      bytes += buffer.bytes();
    }
    return bytes;
  }

  bool UploadFloatBuffer(const float* host, std::size_t count,
                         EncDeviceBuffer* target, std::string* error) {
    if (!target->Allocate(count * sizeof(float), error)) {
      return false;
    }
    if (count == 0) {
      return true;
    }
    const hipError_t status = hipMemcpyAsync(
        target->data(), host, count * sizeof(float), hipMemcpyHostToDevice,
        stream);
    if (status != hipSuccess) {
      EncSetError(error,
                  std::string("upload MiniMax H3 VisualVAE encoder tensor: ") +
                      hipGetErrorString(status));
      return false;
    }
    return true;
  }

  bool LoadConvolution(const std::string& base, int outputs, int inputs,
                       int kernel, int taps, bool winograd,
                       ConvolutionWeights* target, const float* shared_bias,
                       std::string* error) {
    const video_vae_conv::Shape shape{.inputs = inputs,
                                      .outputs = outputs,
                                      .kernel = kernel,
                                      .taps = taps,
                                      .winograd = winograd};
    const std::size_t plane = static_cast<std::size_t>(kernel) * kernel;
    const std::size_t expected_taps = kernel == 1 ? 1U : kTemporalTaps;
    const std::size_t rows = static_cast<std::size_t>(outputs) * inputs;
    std::vector<float> weight_host;
    if (!LoadTensorHost(*inventory, base + ".weight", weight_host, error)) {
      return false;
    }
    if (weight_host.size() != rows * expected_taps * plane) {
      EncSetError(error, "MiniMax H3 VisualVAE encoder weight shape differs: " +
                             base + ".weight");
      return false;
    }
    std::vector<float> sliced;
    const float* upload_ptr = weight_host.data();
    std::size_t upload_count = weight_host.size();
    if (static_cast<std::size_t>(taps) < expected_taps) {
      // Causal 3D conv on a single frame uses only the last temporal tap.
      const std::size_t tap_offset = (expected_taps - taps) * plane;
      const std::size_t keep = static_cast<std::size_t>(taps) * plane;
      sliced.resize(rows * keep);
      for (std::size_t r = 0; r < rows; ++r) {
        std::copy_n(weight_host.data() + r * expected_taps * plane + tap_offset,
                    keep, sliced.data() + r * keep);
      }
      upload_ptr = sliced.data();
      upload_count = sliced.size();
    }
    EncDeviceBuffer source;
    if (!UploadFloatBuffer(upload_ptr, upload_count, &source, error)) {
      return false;
    }
    const float* bias_ptr = shared_bias;
    if (bias_ptr == nullptr) {
      std::vector<float> bias_host;
      if (!LoadTensorHost(*inventory, base + ".bias", bias_host, error)) {
        return false;
      }
      if (bias_host.size() != static_cast<std::size_t>(outputs)) {
        EncSetError(error, "MiniMax H3 VisualVAE encoder bias shape differs: " +
                               base + ".bias");
        return false;
      }
      if (!UploadFloatBuffer(bias_host.data(), bias_host.size(), &target->bias,
                             error)) {
        return false;
      }
      bias_ptr = target->bias.As<float>();
      weight_bytes += target->bias.bytes();
    }
    if (!target->packed.Allocate(video_vae_conv::PackedWeightBytes(shape),
                                 error)) {
      return false;
    }
    video_vae_conv::LaunchPackWeights(source.As<float>(), shape,
                                      target->packed.As<float>(), stream);
    if (!EncCheckLaunch("pack weights", error) ||
        !EncSync(stream, "pack weights", error)) {
      return false;
    }
    weight_bytes += target->packed.bytes();
    target->view = {
        .packed = target->packed.As<float>(), .bias = bias_ptr, .shape = shape};
    return true;
  }

  bool LoadNorm(const std::string& base, int channels, NormWeights* target,
                std::string* error) {
    std::vector<float> w_host, b_host;
    if (!LoadTensorHost(*inventory, base + ".weight", w_host, error) ||
        !LoadTensorHost(*inventory, base + ".bias", b_host, error)) {
      return false;
    }
    if (w_host.size() != static_cast<std::size_t>(channels) ||
        b_host.size() != static_cast<std::size_t>(channels)) {
      EncSetError(error,
                  "MiniMax H3 VisualVAE encoder norm shape differs: " + base);
      return false;
    }
    if (!UploadFloatBuffer(w_host.data(), w_host.size(), &target->weight,
                           error) ||
        !UploadFloatBuffer(b_host.data(), b_host.size(), &target->bias,
                           error) ||
        !EncSync(stream, "norm upload", error)) {
      return false;
    }
    weight_bytes += target->weight.bytes() + target->bias.bytes();
    return true;
  }

  bool AllocateWorkspace(int max_frames, std::string* error) {
    const std::size_t positions =
        static_cast<std::size_t>(max_frames) * kH3VaeEncoderTilePixels *
        kH3VaeEncoderTilePixels;
    const std::size_t elements =
        positions * static_cast<std::size_t>(kH3VaeEncoderLevelChannels[0]);
    for (EncDeviceBuffer& buffer : activations) {
      if (!buffer.Allocate(elements * sizeof(float), error)) {
        return false;
      }
    }
    const int max_channels =
        kH3VaeEncoderLevelChannels[kH3VaeEncoderLevels - 1];
    // Statistics cover sixteen positions of four channels (+ slack for small
    // non-multiple tiles).
    const std::size_t stat_elems = elements / 64U + 4096U;
    return input_tile.Allocate(positions * 4U * sizeof(float), error) &&
           (scratch.bytes() >= video_vae_conv::kScratchBytes ||
            scratch.Allocate(video_vae_conv::kScratchBytes, error)) &&
           statistics.Allocate(stat_elems * sizeof(float2), error) &&
           factors.Allocate(static_cast<std::size_t>(max_frames) * 2U *
                                static_cast<std::size_t>(max_channels) *
                                sizeof(float),
                            error);
  }

  bool Load(std::string* error) {
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
      EncSetError(error, "MiniMax H3 VisualVAE encoder stream creation failed");
      return false;
    }
    if (!LoadConvolution("encoder.conv_in", 128, 3, 3, 1, false, &conv_in,
                         nullptr, error)) {
      return false;
    }
    int channels = kH3VaeEncoderLevelChannels[0];
    for (int l = 0; l < kH3VaeEncoderLevels; ++l) {
      const auto index = static_cast<std::size_t>(l);
      Level& level = levels[index];
      const std::string base = "encoder.down." + std::to_string(l);
      const int outputs = kH3VaeEncoderLevelChannels[index];
      for (std::size_t b = 0; b < level.blocks.size(); ++b) {
        ResidualBlock& block = level.blocks[b];
        const std::string name = base + ".block." + std::to_string(b);
        if (!LoadNorm(name + ".norm1", channels, &block.norms[0], error) ||
            !LoadConvolution(name + ".conv1", outputs, channels, 3, 1, true,
                             &block.convolutions[0], nullptr, error) ||
            !LoadNorm(name + ".norm2", outputs, &block.norms[1], error) ||
            !LoadConvolution(name + ".conv2", outputs, outputs, 3, 1, true,
                             &block.convolutions[1], nullptr, error) ||
            (channels != outputs &&
             !LoadConvolution(name + ".nin_shortcut", outputs, channels, 1, 1,
                              false, &block.shortcut.emplace(), nullptr,
                              error))) {
          return false;
        }
        channels = outputs;
      }
      if (kH3VaeEncoderSpatialDownsample[index] > 1) {
        if (!LoadConvolution(base + ".downsample.conv", channels, channels, 3,
                             1, false, &level.downsample.emplace(), nullptr,
                             error)) {
          return false;
        }
      }
    }
    if (!LoadNorm("encoder.norm_out", channels, &norm_out, error) ||
        !LoadConvolution("encoder.conv_out", kH3VaeEncoderMomentChannels,
                         channels, 3, 1, false, &conv_out, nullptr, error) ||
        !LoadConvolution("quant_conv", kH3VaeEncoderMomentChannels,
                         kH3VaeEncoderMomentChannels, 1, 1, false, &quant,
                         nullptr, error)) {
      return false;
    }
    return AllocateWorkspace(1, error);
  }

  bool Ensure3DLoaded(std::string* error) {
    if (loaded_3d) {
      return true;
    }
    if (!LoadConvolution("encoder.conv_in", 128, 3, 3, kTemporalTaps, false,
                         &conv_in_3d, conv_in.view.bias, error)) {
      return false;
    }
    int channels = kH3VaeEncoderLevelChannels[0];
    for (int l = 0; l < kH3VaeEncoderLevels; ++l) {
      const auto index = static_cast<std::size_t>(l);
      Level& level = levels[index];
      const std::string base = "encoder.down." + std::to_string(l);
      const int outputs = kH3VaeEncoderLevelChannels[index];
      for (std::size_t b = 0; b < level.blocks.size(); ++b) {
        ResidualBlock& block = level.blocks[b];
        const std::string name = base + ".block." + std::to_string(b);
        if (!LoadConvolution(name + ".conv1", outputs, channels, 3,
                             kTemporalTaps, true, &block.convolutions_3d[0],
                             block.convolutions[0].view.bias, error) ||
            !LoadConvolution(name + ".conv2", outputs, outputs, 3,
                             kTemporalTaps, true, &block.convolutions_3d[1],
                             block.convolutions[1].view.bias, error)) {
          return false;
        }
        channels = outputs;
      }
      if (level.downsample.has_value()) {
        if (!LoadConvolution(base + ".downsample.conv", channels, channels, 3,
                             kTemporalTaps, false,
                             &level.downsample_3d.emplace(),
                             level.downsample->view.bias, error)) {
          return false;
        }
      }
    }
    if (!LoadConvolution("encoder.conv_out", kH3VaeEncoderMomentChannels,
                         channels, 3, kTemporalTaps, false, &conv_out_3d,
                         conv_out.view.bias, error) ||
        !AllocateWorkspace(kClipChunkFrames, error)) {
      return false;
    }
    loaded_3d = true;
    return true;
  }

  bool ReadHost(const float* device, std::size_t elements,
                std::vector<float>* host, std::string* error) {
    host->resize(elements);
    if (hipMemcpyAsync(host->data(), const_cast<float*>(device),
                       elements * sizeof(float), hipMemcpyDeviceToHost,
                       stream) != hipSuccess) {
      EncSetError(error, "MiniMax H3 VisualVAE encoder readback failed");
      return false;
    }
    return EncSync(stream, "readback", error);
  }

  // Appends a stage of a still. With `normalized`, applies the current
  // normalization factors, which no kernel stores the result of.
  bool Capture(VideoVaeEncoderTrace* trace, std::string name,
               const float* values, int channels,
               const video_vae_conv::Plane& plane, bool normalized,
               std::string* error) {
    if (trace == nullptr) {
      return true;
    }
    std::vector<float> host, factor;
    const auto width = static_cast<std::size_t>(channels);
    if (!ReadHost(values, width * plane.height * plane.width, &host, error) ||
        (normalized &&
         !ReadHost(factors.As<float>(), 2U * width, &factor, error))) {
      return false;
    }
    for (std::size_t i = 0; normalized && i < host.size(); ++i) {
      const float value =
          host[i] * factor[i % width] + factor[width + i % width];
      host[i] = value / (1.0F + std::exp(-value));
    }
    VideoVaeEncoderStage& stage = trace->stages.emplace_back();
    stage.name = std::move(name);
    stage.channels = channels;
    stage.height = trace->tile_height = plane.height;
    stage.width = trace->tile_width = plane.width;
    TransposeToPlanar(host, channels, plane.height, plane.width, stage.values);
    return true;
  }

  // Runs the full encoder on the uploaded frames of a tile in input_tile;
  // writes planar (48, lh, lw) moments for each latent frame.
  bool EncodeTile(video_vae_conv::Plane plane, bool use_3d,
                  const CancellationToken* cancellation,
                  VideoVaeEncoderTrace* trace,
                  std::vector<std::vector<float>>* planar, std::string* error) {
    using video_vae_conv::Convolution;
    float* x = activations[0].As<float>();
    float* y = activations[1].As<float>();
    float* shortcut = activations[2].As<float>();
    Convolution last;
    const auto convolve = [&](Convolution convolution) {
      convolution.plane = plane;
      convolution.statistics = statistics.As<float2>();
      video_vae_conv::LaunchConvolution(convolution, scratch.As<float>(),
                                        stream);
      last = convolution;
    };
    // The factors for the output of the last convolution.
    const auto normalize = [&](const NormWeights& norm) -> const float* {
      video_vae_conv::LaunchNormalization(
          last, norm.weight.As<float>(), norm.bias.As<float>(),
          kH3VaeEncoderGroupNormEpsilon, factors.As<float>(), stream);
      return factors.As<float>();
    };

    convolve({.weights = use_3d ? &conv_in_3d.view : &conv_in.view,
              .input = input_tile.As<float>(),
              .output = x});
    if (!Capture(trace, "conv_in", x, 128, plane, false, error)) {
      return false;
    }
    int channels = 0;
    for (std::size_t l = 0; l < levels.size(); ++l) {
      const Level& level = levels[l];
      channels = kH3VaeEncoderLevelChannels[l];
      if (IsCancelled(cancellation)) {
        EncSetError(error, "MiniMax H3 VisualVAE encoder cancelled");
        return false;
      }
      for (const ResidualBlock& block : level.blocks) {
        const auto& convs =
            use_3d ? block.convolutions_3d : block.convolutions;
        convolve({.weights = &convs[0].view,
                  .input = x,
                  .factors = normalize(block.norms[0]),
                  .output = y});
        const float* normalization = normalize(block.norms[1]);
        if (block.shortcut) {
          video_vae_conv::LaunchConvolution({.weights = &block.shortcut->view,
                                             .plane = plane,
                                             .input = x,
                                             .output = shortcut},
                                            scratch.As<float>(), stream);
          std::swap(x, shortcut);
        }
        convolve({.weights = &convs[1].view,
                  .input = y,
                  .factors = normalization,
                  .output = x,
                  .accumulate = true});
      }
      if (level.downsample) {
        const auto& ds = use_3d ? *level.downsample_3d : *level.downsample;
        convolve({.weights = &ds.view,
                  .time_stride = use_3d ? kH3VaeEncoderTemporalDownsample[l] : 1,
                  .stride = kH3VaeEncoderSpatialDownsample[l],
                  .input = x,
                  .output = y});
        plane = video_vae_conv::OutputPlane(last);
        std::swap(x, y);
      }
      if (!Capture(trace, "down." + std::to_string(l), x, channels, plane,
                   false, error)) {
        return false;
      }
    }
    const float* normalization = normalize(norm_out);
    if (!Capture(trace, "norm_out", x, channels, plane, true, error)) {
      return false;
    }
    convolve({.weights = use_3d ? &conv_out_3d.view : &conv_out.view,
              .input = x,
              .factors = normalization,
              .output = y});
    if (!Capture(trace, "pre_quant", y, 48, plane, false, error)) {
      return false;
    }
    convolve({.weights = &quant.view, .input = y, .output = x});
    if (!EncCheckLaunch("tile", error) ||
        !Capture(trace, "moments", x, 48, plane, false, error)) {
      return false;
    }
    const std::size_t elements =
        static_cast<std::size_t>(plane.height) * plane.width * 48U;
    std::vector<float> host;
    if (!ReadHost(x, static_cast<std::size_t>(plane.frames) * elements, &host,
                  error)) {
      return false;
    }
    planar->resize(static_cast<std::size_t>(plane.frames));
    for (std::size_t frame = 0; frame < planar->size(); ++frame) {
      TransposeToPlanar(
          std::span<const float>(host.data() + frame * elements, elements), 48,
          plane.height, plane.width, (*planar)[frame]);
    }
    return true;
  }
};

VideoVaeEncoder::VideoVaeEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VideoVaeEncoder::~VideoVaeEncoder() = default;
VideoVaeEncoder::VideoVaeEncoder(VideoVaeEncoder&&) noexcept = default;
VideoVaeEncoder& VideoVaeEncoder::operator=(VideoVaeEncoder&&) noexcept =
    default;

std::unique_ptr<VideoVaeEncoder> VideoVaeEncoder::Create(
    const ModelInventory& inventory, const CancellationToken* cancellation,
    VideoVaeTelemetry* telemetry, std::string* error) {
  const auto begin = std::chrono::steady_clock::now();
  if (IsCancelled(cancellation)) {
    EncSetError(error, "MiniMax H3 VisualVAE encoder creation cancelled");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  if (!impl->Load(error)) {
    return nullptr;
  }
  if (telemetry != nullptr) {
    telemetry->load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    telemetry->weight_bytes = impl->weight_bytes;
    telemetry->persistent_bytes = impl->PersistentBytes();
  }
  return std::unique_ptr<VideoVaeEncoder>(
      new VideoVaeEncoder(std::move(impl)));
}

bool VideoVaeEncoder::EncodeKeyframeMoments(
    const float* rgb_imagenet_f32, int height, int width,
    const CancellationToken* cancellation, std::vector<float>* moments,
    std::string* error) {
  return EncodeKeyframeMoments(rgb_imagenet_f32, height, width, cancellation,
                               moments, nullptr, nullptr, nullptr, nullptr,
                               error);
}

bool VideoVaeEncoder::EncodeKeyframeMoments(
    const float* rgb_imagenet_f32, int height, int width,
    const CancellationToken* cancellation, std::vector<float>* moments,
    VideoVaeEncoderTrace* trace, VideoVaeProgress progress,
    void* progress_opaque, VideoVaeTelemetry* telemetry, std::string* error) {
  if (moments == nullptr || impl_ == nullptr || rgb_imagenet_f32 == nullptr) {
    EncSetError(error, "invalid MiniMax H3 VisualVAE encoder request");
    return false;
  }
  auto plan = ResolveVideoVaeEncoderTilePlan(height, width, error);
  if (!plan) {
    return false;
  }
  if (trace != nullptr) {
    trace->stages.clear();
  }
  const int rows = static_cast<int>(plan->vertical.starts.size());
  const int columns_count = static_cast<int>(plan->horizontal.starts.size());
  std::vector<std::vector<float>> tile_moments(
      static_cast<std::size_t>(plan->tiles));
  int completed = 0;
  for (int row = 0; row < rows; ++row) {
    for (int column = 0; column < columns_count; ++column) {
      const auto tile_begin = std::chrono::steady_clock::now();
      if (IsCancelled(cancellation)) {
        EncSetError(error, "MiniMax H3 VisualVAE encoder cancelled");
        return false;
      }
      const int top = plan->vertical.starts[static_cast<std::size_t>(row)];
      const int left =
          plan->horizontal.starts[static_cast<std::size_t>(column)];
      const int tile_height =
          row + 1 < rows ? plan->vertical.length : height - top;
      const int tile_width =
          column + 1 < columns_count ? plan->horizontal.length : width - left;
      // Gather the planar canvas tile into 4-channel padded position-major
      // (RGB0, matching conv_in.shape.terms() == 4) and upload.
      impl_->gathered_tile_host.resize(
          static_cast<std::size_t>(tile_height) * tile_width * 4U);
      const std::size_t hw = static_cast<std::size_t>(height) * width;
      for (int y = 0; y < tile_height; ++y) {
        for (int x = 0; x < tile_width; ++x) {
          const std::size_t source =
              static_cast<std::size_t>(top + y) * width + (left + x);
          const std::size_t destination =
              (static_cast<std::size_t>(y) * tile_width + x) * 4U;
          impl_->gathered_tile_host[destination] = rgb_imagenet_f32[source];
          impl_->gathered_tile_host[destination + 1U] =
              rgb_imagenet_f32[hw + source];
          impl_->gathered_tile_host[destination + 2U] =
              rgb_imagenet_f32[2U * hw + source];
          impl_->gathered_tile_host[destination + 3U] = 0.0F;
        }
      }
      const hipError_t status = hipMemcpyAsync(
          impl_->input_tile.data(), impl_->gathered_tile_host.data(),
          impl_->gathered_tile_host.size() * sizeof(float),
          hipMemcpyHostToDevice, impl_->stream);
      if (status != hipSuccess ||
          !EncSync(impl_->stream, "tile upload", error)) {
        if (status != hipSuccess && error != nullptr && error->empty()) {
          EncSetError(error, "MiniMax H3 VisualVAE encoder tile upload failed");
        }
        return false;
      }
      std::vector<std::vector<float>> planar;
      if (!impl_->EncodeTile({1, tile_height, tile_width}, false, cancellation,
                             trace != nullptr && completed == 0 ? trace
                                                                : nullptr,
                             &planar, error) ||
          planar.size() != 1U) {
        return false;
      }
      tile_moments[static_cast<std::size_t>(row * columns_count + column)] =
          std::move(planar[0]);
      ++completed;
      if (telemetry != nullptr) {
        telemetry->tile_ms.push_back(
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tile_begin)
                .count());
      }
      if (progress != nullptr) {
        progress(completed, plan->tiles, progress_opaque);
      }
    }
  }
  if (!StitchVideoVaeEncoderTiles(*plan, tile_moments, moments, error)) {
    return false;
  }
  for (const float value : *moments) {
    if (!std::isfinite(value)) {
      if (telemetry != nullptr && telemetry->first_non_finite.empty()) {
        telemetry->first_non_finite = "moments";
      }
      EncSetError(error,
                  "MiniMax H3 VisualVAE encoder produced non-finite moments");
      return false;
    }
  }
  return true;
}

bool VideoVaeEncoder::EncodeVideoMoments(const float* rgb_imagenet_f32,
                                         int num_frames, int height, int width,
                                         const CancellationToken* cancellation,
                                         std::vector<float>* moments,
                                         std::string* error) {
  if (moments == nullptr || impl_ == nullptr || rgb_imagenet_f32 == nullptr ||
      num_frames < 5 || (num_frames - 5) % kClipChunkFrames != 0) {
    EncSetError(error,
                "invalid MiniMax H3 multi-frame VisualVAE encoder request");
    return false;
  }
  auto plan = ResolveVideoVaeEncoderTilePlan(height, width, error);
  if (!plan) {
    return false;
  }
  if (!impl_->Ensure3DLoaded(error)) {
    return false;
  }
  const int num_chunks = (num_frames - 5) / kClipChunkFrames + 1;
  const int out_latent_frames = (num_chunks - 1) * 5 + 2;
  const std::size_t frame_plane = static_cast<std::size_t>(height) * width;
  const std::size_t frame_elems = 3U * frame_plane;
  const int rows = static_cast<int>(plan->vertical.starts.size());
  const int columns_count = static_cast<int>(plan->horizontal.starts.size());
  const std::size_t lh = static_cast<std::size_t>(plan->latent_height);
  const std::size_t lw = static_cast<std::size_t>(plan->latent_width);
  const std::size_t out_plane = lh * lw;

  moments->assign(static_cast<std::size_t>(kH3VaeEncoderMomentChannels) *
                      out_latent_frames * out_plane,
                  0.0F);

  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    // 5 output latent frames per 17-frame chunk, each with `tiles` spatial
    // tiles.
    std::array<std::vector<std::vector<float>>, 5> chunk_tiles;
    for (int t = 0; t < 5; ++t) {
      chunk_tiles[static_cast<std::size_t>(t)].resize(
          static_cast<std::size_t>(plan->tiles));
    }
    for (int row = 0; row < rows; ++row) {
      for (int column = 0; column < columns_count; ++column) {
        if (IsCancelled(cancellation)) {
          EncSetError(error, "MiniMax H3 VisualVAE encoder cancelled");
          return false;
        }
        const int top = plan->vertical.starts[static_cast<std::size_t>(row)];
        const int left =
            plan->horizontal.starts[static_cast<std::size_t>(column)];
        const int tile_height =
            row + 1 < rows ? plan->vertical.length : height - top;
        const int tile_width =
            column + 1 < columns_count ? plan->horizontal.length : width - left;
        impl_->gathered_tile_host.resize(
            static_cast<std::size_t>(kClipChunkFrames) * tile_height *
            tile_width * 4U);
        float* gathered_data = impl_->gathered_tile_host.data();
        const std::size_t tile_stride =
            static_cast<std::size_t>(tile_height) * tile_width * 4U;
        for (int f = 0; f < kClipChunkFrames; ++f) {
          const int src_frame =
              std::min(chunk * kClipChunkFrames + f, num_frames - 1);
          const float* src_r = rgb_imagenet_f32 +
                               static_cast<std::size_t>(src_frame) * frame_elems;
          const float* src_g = src_r + frame_plane;
          const float* src_b = src_g + frame_plane;
          float* dst_base =
              gathered_data + static_cast<std::size_t>(f) * tile_stride;
          for (int y = 0; y < tile_height; ++y) {
            const std::size_t row_src =
                static_cast<std::size_t>(top + y) * width + left;
            float* dst_row =
                dst_base + static_cast<std::size_t>(y) * tile_width * 4U;
            for (int x = 0; x < tile_width; ++x) {
              const std::size_t src_pos = row_src + x;
              const std::size_t dst_pos = static_cast<std::size_t>(x) * 4U;
              dst_row[dst_pos] = src_r[src_pos];
              dst_row[dst_pos + 1U] = src_g[src_pos];
              dst_row[dst_pos + 2U] = src_b[src_pos];
              dst_row[dst_pos + 3U] = 0.0F;
            }
          }
        }
        const hipError_t status = hipMemcpyAsync(
            impl_->input_tile.data(), gathered_data,
            impl_->gathered_tile_host.size() * sizeof(float),
            hipMemcpyHostToDevice, impl_->stream);
        if (status != hipSuccess ||
            !EncSync(impl_->stream, "tile3d upload", error)) {
          if (status != hipSuccess && error != nullptr && error->empty()) {
            EncSetError(error, "MiniMax H3 VisualVAE 3D tile upload failed");
          }
          return false;
        }
        std::vector<std::vector<float>> tile_frames;
        if (!impl_->EncodeTile({kClipChunkFrames, tile_height, tile_width},
                               true, cancellation, nullptr, &tile_frames,
                               error) ||
            tile_frames.size() != 5U) {
          return false;
        }
        const std::size_t tile_idx =
            static_cast<std::size_t>(row * columns_count + column);
        for (std::size_t t = 0; t < 5U; ++t) {
          chunk_tiles[t][tile_idx] = std::move(tile_frames[t]);
        }
      }
    }
    // Stitch each of the 5 frames and copy into moments (dropping last 3 of
    // last chunk).
    for (int t = 0; t < 5; ++t) {
      const int out_t = chunk * 5 + t;
      if (out_t >= out_latent_frames) {
        break;
      }
      std::vector<float> stitched;
      if (!StitchVideoVaeEncoderTiles(
              *plan, chunk_tiles[static_cast<std::size_t>(t)], &stitched,
              error)) {
        return false;
      }
      for (int c = 0; c < kH3VaeEncoderMomentChannels; ++c) {
        const float* src =
            stitched.data() + static_cast<std::size_t>(c) * out_plane;
        float* dst = moments->data() +
                     (static_cast<std::size_t>(c) * out_latent_frames + out_t) *
                         out_plane;
        std::copy(src, src + out_plane, dst);
      }
    }
  }
  for (const float value : *moments) {
    if (!std::isfinite(value)) {
      EncSetError(error,
                  "MiniMax H3 VisualVAE 3D encoder produced non-finite moments");
      return false;
    }
  }
  return true;
}

std::uint64_t VideoVaeEncoder::weight_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->weight_bytes;
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
