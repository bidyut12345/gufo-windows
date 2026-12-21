#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/platform/os_info.hpp>
#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/audio_vae_ops.hip.hpp"
#include "src/models/minimax_h3/json.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kWeightStagingBytes = 16ULL << 20U;
constexpr std::uint32_t kLatentDimension = 2048;
constexpr std::uint32_t kDecoderDimension = 1024;
constexpr std::uint32_t kStages = 7;
constexpr std::uint32_t kResidualBlocks = 3;
constexpr std::uint32_t kResidualPairs = 3;
constexpr std::uint32_t kFilterSize = 12;
constexpr std::array<std::uint32_t, kStages> kUpsampleRates = {5, 5, 2, 2,
                                                               2, 2, 2};
constexpr std::array<std::uint32_t, kStages> kUpsampleKernels = {9, 9, 4, 4,
                                                                 4, 4, 4};
constexpr std::array<std::uint32_t, kResidualBlocks> kResidualKernels = {3, 7,
                                                                         11};
constexpr std::array<std::uint32_t, kResidualPairs> kResidualDilations = {1, 3,
                                                                          5};

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

bool CheckLaunch(std::string_view operation, std::string* error) {
  const hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, HipError(operation, status));
  return false;
}

bool ValidateTarget(int* device, std::string* error) {
  hipError_t status = hipGetDevice(device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDevice", status));
    return false;
  }
  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, *device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDeviceProperties", status));
    return false;
  }
  if (!std::string_view(properties.gcnArchName).starts_with("gfx1151") ||
      properties.integrated == 0) {
    SetError(error,
             "MiniMax H3 AudioVAE supports only integrated gfx1151 Gufo "
             "Halo; detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  return true;
}

using Faults = platform::PageFaults;
Faults ReadFaults() {
  return platform::ReadPageFaults();
}

std::uint64_t ReadSwapBytes() {
  std::ifstream status("/proc/self/status");
  std::string key;
  std::uint64_t kib = 0;
  std::string unit;
  while (status >> key) {
    if (key == "VmSwap:") {
      status >> kib >> unit;
      return kib * 1024ULL;
    }
    status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  return 0;
}

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      SetError(error, HipError("hipMalloc MiniMax H3 AudioVAE", status));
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

bool HasShape(const TensorDescriptor& descriptor, DType dtype,
              std::span<const std::uint64_t> shape) {
  return descriptor.dtype == dtype &&
         descriptor.shape ==
             std::vector<std::uint64_t>(shape.begin(), shape.end());
}

const TensorDescriptor* RequireTensor(const ModelInventory& inventory,
                                      std::string_view name,
                                      std::span<const std::uint64_t> shape,
                                      std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error,
             "MiniMax H3 AudioVAE tensor is missing: " + std::string(name));
    return nullptr;
  }
  if (!HasShape(*descriptor, DType::kFloat32, shape)) {
    SetError(error, "MiniMax H3 AudioVAE tensor contract differs: " +
                        std::string(name));
    return nullptr;
  }
  return descriptor;
}

bool LoadTensor(const ModelInventory& inventory,
                const TensorDescriptor& descriptor, int device,
                hipStream_t stream, void* staging, std::size_t staging_bytes,
                const CancellationToken* cancellation, DeviceBuffer* output,
                std::string* error) {
  if (descriptor.payload_bytes > std::numeric_limits<std::size_t>::max() ||
      !output->Allocate(static_cast<std::size_t>(descriptor.payload_bytes),
                        error)) {
    return false;
  }
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 AudioVAE shard " + path.string() +
                        ": " + open_error);
    output->Reset();
    return false;
  }
  std::size_t copied = 0;
  bool success = true;
  while (copied < output->bytes()) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 AudioVAE weight load cancelled");
      success = false;
      break;
    }
    const std::size_t chunk = std::min(staging_bytes, output->bytes() - copied);
    std::size_t read_bytes = 0;
    while (read_bytes < chunk) {
      const std::size_t result = platform::ReadFileAt(
          file, static_cast<std::byte*>(staging) + read_bytes,
          chunk - read_bytes, descriptor.file_offset + copied + read_bytes);
      if (result == 0) {
        SetError(error, "short read loading MiniMax H3 AudioVAE tensor " +
                            descriptor.name);
        success = false;
        break;
      }
      read_bytes += static_cast<std::size_t>(result);
    }
    if (!success) {
      break;
    }
    hipError_t status = hipSetDevice(device);
    if (status == hipSuccess) {
      status = hipMemcpyAsync(static_cast<std::byte*>(output->data()) + copied,
                              staging, chunk, hipMemcpyHostToDevice, stream);
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("copy MiniMax H3 AudioVAE tensor", status));
      success = false;
      break;
    }
    copied += chunk;
  }
  platform::CloseFile(file);
  if (!success) {
    output->Reset();
  }
  return success;
}

class F32ConvGemm {
public:
  F32ConvGemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
  }
  ~F32ConvGemm() {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
    }
  }
  F32ConvGemm(const F32ConvGemm&) = delete;
  F32ConvGemm& operator=(const F32ConvGemm&) = delete;

  bool Run(const float* weight, const float* columns, float* output,
           std::size_t batch_rows, std::size_t output_channels,
           std::size_t reduction, hipStream_t stream, std::string* error) {
    constexpr std::size_t kMaxInt =
        static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max());
    if (handle_ == nullptr || batch_rows == 0 || output_channels == 0 ||
        reduction == 0 || batch_rows > kMaxInt || output_channels > kMaxInt ||
        reduction > kMaxInt ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "invalid MiniMax H3 AudioVAE F32 convolution GEMM");
      return false;
    }
    if (output_channels == 1) {
      audio_vae_ops::LaunchSingleOutputConvGemm(
          weight, columns, output, batch_rows, reduction, stream);
      const hipError_t launch_status = hipGetLastError();
      if (launch_status != hipSuccess) {
        SetError(error,
                 HipError("MiniMax H3 AudioVAE single-output GEMM",
                          launch_status));
        return false;
      }
      return true;
    }
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    const rocblas_status status = rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(output_channels),
        static_cast<rocblas_int>(batch_rows),
        static_cast<rocblas_int>(reduction), &alpha, weight,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(reduction), columns,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(reduction), &beta,
        output, rocblas_datatype_f32_r,
        static_cast<rocblas_int>(output_channels), output,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(output_channels),
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 AudioVAE F32 convolution GEMM failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  rocblas_handle handle_{nullptr};
};

struct ConvWeights {
  DeviceBuffer weight;
  DeviceBuffer bias;
  std::uint32_t input_channels{0};
  std::uint32_t output_channels{0};
  std::uint32_t kernel{0};
  std::uint32_t padding{0};
  std::uint32_t dilation{1};
  std::uint32_t stride{1};
  bool transpose{false};
};

struct ActivationWeights {
  DeviceBuffer alpha;
  DeviceBuffer beta;
};

struct ResidualWeights {
  std::array<ActivationWeights, kResidualPairs * 2U> activations;
  std::array<ConvWeights, kResidualPairs> conv1;
  std::array<ConvWeights, kResidualPairs> conv2;
};

struct StageWeights {
  ConvWeights upsample;
  std::array<ResidualWeights, kResidualBlocks> residuals;
};

bool IsFinite(std::span<const float> values, std::string* first_non_finite) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (!std::isfinite(values[index])) {
      *first_non_finite = "audio_pcm[" + std::to_string(index) + "]";
      return false;
    }
  }
  return true;
}

}  // namespace

struct AudioVaeDecoder::Impl {
  const ModelInventory* inventory{nullptr};
  int latent_length{0};
  int sample_count{0};
  int device{0};
  hipStream_t stream{nullptr};
  void* staging{nullptr};

  DeviceBuffer latent_mean;
  DeviceBuffer latent_std;
  DeviceBuffer upsample_filter;
  DeviceBuffer downsample_filter;
  ConvWeights input_projection;
  ConvWeights pre;
  std::array<StageWeights, kStages> stages;
  ActivationWeights post_activation;
  ConvWeights post;

  DeviceBuffer normalized_latent;
  DeviceBuffer latent_rows;
  std::array<DeviceBuffer, 5> scratch;
  DeviceBuffer convolution_columns;
  DeviceBuffer activation_upsampled;
  DeviceBuffer channel_major_output;
  std::size_t scratch_elements{0};
  std::size_t convolution_column_elements{0};
  F32ConvGemm convolution_gemm;

  AudioVaeTelemetry base_telemetry;

  ~Impl() {
    if (staging != nullptr) {
      (void)hipHostFree(staging);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  bool CopyAsync(void* target, const void* source, std::size_t bytes,
                 hipMemcpyKind kind, std::string_view label,
                 std::string* error) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  }

  bool Load(const TensorDescriptor& descriptor, DeviceBuffer* output,
            const CancellationToken* cancellation, std::string* error,
            bool resident = true) {
    if (!LoadTensor(*inventory, descriptor, device, stream, staging,
                    kWeightStagingBytes, cancellation, output, error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
    if (resident) {
      base_telemetry.weight_bytes += descriptor.payload_bytes;
    }
    return true;
  }

  bool LoadNamed(std::string_view name,
                 std::initializer_list<std::uint64_t> shape,
                 DeviceBuffer* output, const CancellationToken* cancellation,
                 std::string* error, bool resident = true) {
    const std::vector<std::uint64_t> expected(shape);
    const TensorDescriptor* descriptor =
        RequireTensor(*inventory, name, expected, error);
    return descriptor != nullptr &&
           Load(*descriptor, output, cancellation, error, resident);
  }

  bool LoadActivation(std::string_view prefix, std::uint32_t channels,
                      ActivationWeights* activation,
                      const CancellationToken* cancellation,
                      std::string* error) {
    return LoadNamed(std::string(prefix) + ".act.alpha", {channels},
                     &activation->alpha, cancellation, error) &&
           LoadNamed(std::string(prefix) + ".act.beta", {channels},
                     &activation->beta, cancellation, error);
  }

  bool LoadPlainConv(std::string_view prefix, std::uint32_t input_channels,
                     std::uint32_t output_channels, std::uint32_t kernel,
                     std::uint32_t padding, std::uint32_t dilation,
                     bool has_bias, ConvWeights* conv,
                     const CancellationToken* cancellation,
                     std::string* error) {
    conv->input_channels = input_channels;
    conv->output_channels = output_channels;
    conv->kernel = kernel;
    conv->padding = padding;
    conv->dilation = dilation;
    if (!LoadNamed(std::string(prefix) + ".weight",
                   {output_channels, input_channels, kernel}, &conv->weight,
                   cancellation, error)) {
      return false;
    }
    return !has_bias ||
           LoadNamed(std::string(prefix) + ".bias", {output_channels},
                     &conv->bias, cancellation, error);
  }

  bool LoadNormalizedConv(std::string_view prefix, std::uint32_t input_channels,
                          std::uint32_t output_channels, std::uint32_t kernel,
                          std::uint32_t padding, std::uint32_t dilation,
                          std::uint32_t stride, bool transpose, bool has_bias,
                          ConvWeights* conv,
                          const CancellationToken* cancellation,
                          std::string* error) {
    conv->input_channels = input_channels;
    conv->output_channels = output_channels;
    conv->kernel = kernel;
    conv->padding = padding;
    conv->dilation = dilation;
    conv->stride = stride;
    conv->transpose = transpose;
    const std::uint32_t outer = transpose ? input_channels : output_channels;
    const std::uint32_t inner_channels =
        transpose ? output_channels : input_channels;
    DeviceBuffer vector;
    DeviceBuffer magnitude;
    if (!LoadNamed(std::string(prefix) + ".weight_v",
                   {outer, inner_channels, kernel}, &vector, cancellation,
                   error, false) ||
        !LoadNamed(std::string(prefix) + ".weight_g", {outer, 1, 1}, &magnitude,
                   cancellation, error, false) ||
        !conv->weight.Allocate(vector.bytes(), error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += vector.bytes();
    if (transpose) {
      audio_vae_ops::LaunchWeightNormTranspose(
          vector.As<float>(), magnitude.As<float>(), conv->weight.As<float>(),
          input_channels, output_channels, kernel, stream);
    } else {
      audio_vae_ops::LaunchWeightNorm(vector.As<float>(), magnitude.As<float>(),
                                      conv->weight.As<float>(), outer,
                                      inner_channels * kernel, stream);
    }
    if (!CheckLaunch("normalize MiniMax H3 AudioVAE convolution", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error,
               HipError("synchronize MiniMax H3 AudioVAE weight norm", status));
      return false;
    }
    base_telemetry.weight_bytes += conv->weight.bytes();
    return !has_bias ||
           LoadNamed(std::string(prefix) + ".bias", {output_channels},
                     &conv->bias, cancellation, error);
  }

  bool LoadWeights(const CancellationToken* cancellation, std::string* error) {
    const auto begin = Clock::now();
    if (!LoadNamed("decoder.activation_post.upsample.filter",
                   {1, 1, kFilterSize}, &upsample_filter, cancellation,
                   error) ||
        !LoadNamed("decoder.activation_post.downsample.lowpass.filter",
                   {1, 1, kFilterSize}, &downsample_filter, cancellation,
                   error) ||
        !LoadPlainConv("dec_in_proj", kH3AudioVaeLatentChannels,
                       kLatentDimension, 1, 0, 1, true, &input_projection,
                       cancellation, error) ||
        !LoadNormalizedConv("decoder.conv_pre", kLatentDimension,
                            kDecoderDimension, 7, 3, 1, 1, false, true, &pre,
                            cancellation, error)) {
      return false;
    }
    for (std::uint32_t stage = 0; stage < kStages; ++stage) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 AudioVAE load cancelled before stage " +
                            std::to_string(stage));
        return false;
      }
      const std::uint32_t input_channels = kDecoderDimension >> stage;
      const std::uint32_t output_channels = kDecoderDimension >> (stage + 1U);
      const std::uint32_t kernel = kUpsampleKernels[stage];
      const std::uint32_t stride = kUpsampleRates[stage];
      const std::uint32_t padding = (kernel - stride) / 2U;
      StageWeights& weights = stages[stage];
      const std::string upsample =
          "decoder.ups." + std::to_string(stage) + ".0";
      if (!LoadNormalizedConv(upsample, input_channels, output_channels, kernel,
                              padding, 1, stride, true, true, &weights.upsample,
                              cancellation, error)) {
        return false;
      }
      for (std::uint32_t block = 0; block < kResidualBlocks; ++block) {
        const std::uint32_t global = stage * kResidualBlocks + block;
        ResidualWeights& residual = weights.residuals[block];
        const std::uint32_t residual_kernel = kResidualKernels[block];
        for (std::uint32_t pair = 0; pair < kResidualPairs; ++pair) {
          for (std::uint32_t which = 0; which < 2; ++which) {
            const std::uint32_t activation = pair * 2U + which;
            const std::string prefix =
                "decoder.resblocks." + std::to_string(global) +
                ".activations." + std::to_string(activation);
            if (!LoadActivation(prefix, output_channels,
                                &residual.activations[activation], cancellation,
                                error)) {
              return false;
            }
          }
          const std::uint32_t dilation = kResidualDilations[pair];
          const std::uint32_t dilated_padding =
              dilation * (residual_kernel - 1U) / 2U;
          const std::string conv1 = "decoder.resblocks." +
                                    std::to_string(global) + ".convs1." +
                                    std::to_string(pair);
          const std::string conv2 = "decoder.resblocks." +
                                    std::to_string(global) + ".convs2." +
                                    std::to_string(pair);
          if (!LoadNormalizedConv(conv1, output_channels, output_channels,
                                  residual_kernel, dilated_padding, dilation, 1,
                                  false, true, &residual.conv1[pair],
                                  cancellation, error) ||
              !LoadNormalizedConv(conv2, output_channels, output_channels,
                                  residual_kernel, (residual_kernel - 1U) / 2U,
                                  1, 1, false, true, &residual.conv2[pair],
                                  cancellation, error)) {
            return false;
          }
        }
      }
    }
    if (!LoadActivation("decoder.activation_post", 8, &post_activation,
                        cancellation, error) ||
        !LoadNormalizedConv("decoder.conv_post", 8, 1, 7, 3, 1, 1, false, false,
                            &post, cancellation, error)) {
      return false;
    }
    base_telemetry.load_ms = Milliseconds(begin, Clock::now());
    return true;
  }

  bool ReadLatentNormalization(
      std::array<float, kH3AudioVaeLatentChannels>* mean,
      std::array<float, kH3AudioVaeLatentChannels>* deviation,
      std::string* error) {
    try {
      const json::Value config = json::ParseFile(
          inventory->model_root() / inventory->variant_dir() /
              "audio_vae/config.json",
          1U << 20U);
      const json::Value* mean_value = config.Find("latents_mean");
      const json::Value* std_value = config.Find("latents_std");
      if (mean_value == nullptr || std_value == nullptr ||
          !mean_value->IsArray() || !std_value->IsArray() ||
          mean_value->AsArray().size() != mean->size() ||
          std_value->AsArray().size() != deviation->size()) {
        throw json::Error("latent normalization shape differs");
      }
      for (std::size_t index = 0; index < mean->size(); ++index) {
        (*mean)[index] =
            static_cast<float>(mean_value->AsArray()[index].AsDouble());
        (*deviation)[index] =
            static_cast<float>(std_value->AsArray()[index].AsDouble());
        if (!std::isfinite((*mean)[index]) ||
            !std::isfinite((*deviation)[index]) ||
            (*deviation)[index] <= 0.0F) {
          throw json::Error("latent normalization contains invalid values");
        }
      }
      return true;
    } catch (const std::exception& exception) {
      SetError(error, "MiniMax H3 AudioVAE config failed: " +
                          std::string(exception.what()));
      return false;
    }
  }

  bool AllocateRuntime(
      const std::array<float, kH3AudioVaeLatentChannels>& mean,
      const std::array<float, kH3AudioVaeLatentChannels>& deviation,
      std::string* error) {
    std::uint64_t length = static_cast<std::uint64_t>(latent_length);
    const auto add_column_shape = [this](std::uint64_t output_length,
                                         std::uint64_t input_channels,
                                         std::uint64_t kernel) {
      const std::uint64_t elements =
          kH3AudioVaeStereoChannels * output_length * input_channels * kernel;
      if (elements <= std::numeric_limits<std::size_t>::max()) {
        convolution_column_elements = std::max(
            convolution_column_elements, static_cast<std::size_t>(elements));
      }
    };
    add_column_shape(length, kH3AudioVaeLatentChannels, 1);
    add_column_shape(length, kLatentDimension, 7);
    scratch_elements = static_cast<std::size_t>(kH3AudioVaeStereoChannels) *
                       latent_length * kLatentDimension;
    std::uint32_t channels = kDecoderDimension;
    for (std::uint32_t stage = 0; stage < kStages; ++stage) {
      const std::uint32_t input_channels = channels;
      length *= kUpsampleRates[stage];
      channels >>= 1U;
      add_column_shape(length, input_channels, kUpsampleKernels[stage]);
      for (std::uint32_t kernel : kResidualKernels) {
        add_column_shape(length, channels, kernel);
      }
      const std::uint64_t elements =
          static_cast<std::uint64_t>(kH3AudioVaeStereoChannels) * length *
          channels;
      if (elements > std::numeric_limits<std::size_t>::max()) {
        SetError(error, "MiniMax H3 AudioVAE scratch size overflows");
        return false;
      }
      scratch_elements =
          std::max(scratch_elements, static_cast<std::size_t>(elements));
    }
    add_column_shape(length, 8, 7);
    if (convolution_column_elements == 0) {
      SetError(error, "MiniMax H3 AudioVAE convolution workspace overflows");
      return false;
    }
    const auto f32 = [](std::size_t elements) {
      return elements * sizeof(float);
    };
    const std::size_t latent_elements =
        static_cast<std::size_t>(kH3AudioVaeLatentChannels) *
        kH3AudioVaeStereoChannels * latent_length;
    const std::size_t row_elements =
        static_cast<std::size_t>(kH3AudioVaeStereoChannels) * latent_length *
        kH3AudioVaeLatentChannels;
    if (!latent_mean.Allocate(f32(mean.size()), error) ||
        !latent_std.Allocate(f32(deviation.size()), error) ||
        !normalized_latent.Allocate(f32(latent_elements), error) ||
        !latent_rows.Allocate(f32(row_elements), error) ||
        !convolution_columns.Allocate(f32(convolution_column_elements),
                                      error) ||
        !activation_upsampled.Allocate(f32(scratch_elements * 2U), error) ||
        !channel_major_output.Allocate(
            f32(static_cast<std::size_t>(kH3AudioVaeStereoChannels) *
                sample_count),
            error)) {
      return false;
    }
    for (DeviceBuffer& buffer : scratch) {
      if (!buffer.Allocate(f32(scratch_elements), error)) {
        return false;
      }
    }
    if (!CopyAsync(latent_mean.data(), mean.data(), f32(mean.size()),
                   hipMemcpyHostToDevice, "copy H3 AudioVAE latent mean",
                   error) ||
        !CopyAsync(latent_std.data(), deviation.data(), f32(deviation.size()),
                   hipMemcpyHostToDevice, "copy H3 AudioVAE latent deviation",
                   error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 AudioVAE setup", status));
      return false;
    }
    const std::uint64_t runtime_bytes =
        latent_mean.bytes() + latent_std.bytes() + normalized_latent.bytes() +
        latent_rows.bytes() + convolution_columns.bytes() +
        activation_upsampled.bytes() + channel_major_output.bytes() +
        static_cast<std::uint64_t>(scratch.size()) * scratch.front().bytes();
    base_telemetry.persistent_bytes = base_telemetry.weight_bytes +
                                      latent_mean.bytes() + latent_std.bytes() +
                                      normalized_latent.bytes();
    base_telemetry.scratch_bytes = runtime_bytes - latent_mean.bytes() -
                                   latent_std.bytes() -
                                   normalized_latent.bytes();
    base_telemetry.peak_live_bytes =
        base_telemetry.persistent_bytes + base_telemetry.scratch_bytes;
    base_telemetry.cumulative_allocation_bytes += runtime_bytes;
    base_telemetry.scratch_address =
        reinterpret_cast<std::uintptr_t>(scratch.front().data());
    base_telemetry.swap_bytes = ReadSwapBytes();
    return true;
  }

  bool RunConv(const ConvWeights& conv, const float* input, float* output,
               std::uint32_t input_length, std::uint32_t output_length,
               std::string* error) {
    const std::size_t rows =
        static_cast<std::size_t>(kH3AudioVaeStereoChannels) * output_length;
    const std::size_t reduction =
        static_cast<std::size_t>(conv.input_channels) * conv.kernel;
    if (rows > std::numeric_limits<std::size_t>::max() / reduction ||
        rows * reduction > convolution_column_elements) {
      SetError(error, "MiniMax H3 AudioVAE convolution workspace is too small");
      return false;
    }
    if (conv.transpose) {
      audio_vae_ops::LaunchConvTranspose1dIm2Col(
          input, convolution_columns.As<float>(), kH3AudioVaeStereoChannels,
          input_length, conv.input_channels, output_length, conv.kernel,
          conv.stride, conv.padding, stream);
    } else {
      audio_vae_ops::LaunchConv1dIm2Col(
          input, convolution_columns.As<float>(), kH3AudioVaeStereoChannels,
          input_length, conv.input_channels, output_length, conv.kernel,
          conv.padding, conv.dilation, stream);
    }
    ++base_telemetry.dispatches;
    if (!CheckLaunch(conv.transpose ? "H3 AudioVAE transposed im2col"
                                    : "H3 AudioVAE im2col",
                     error) ||
        !convolution_gemm.Run(conv.weight.As<float>(),
                              convolution_columns.As<float>(), output, rows,
                              conv.output_channels, reduction, stream, error)) {
      return false;
    }
    ++base_telemetry.dispatches;
    if (conv.bias.bytes() != 0) {
      audio_vae_ops::LaunchAddConvBias(output, conv.bias.As<float>(), rows,
                                       conv.output_channels, stream);
      ++base_telemetry.dispatches;
      if (!CheckLaunch("H3 AudioVAE convolution bias", error)) {
        return false;
      }
    }
    return true;
  }

  bool RunActivation(const ActivationWeights& activation, const float* input,
                     float* output, std::uint32_t length,
                     std::uint32_t channels, std::string* error) {
    const std::size_t elements =
        static_cast<std::size_t>(kH3AudioVaeStereoChannels) * length * channels;
    if (elements > activation_upsampled.bytes() / (2U * sizeof(float))) {
      SetError(error, "MiniMax H3 AudioVAE activation workspace is too small");
      return false;
    }
    audio_vae_ops::LaunchAliasFreeSnakeUpsample(
        input, activation.alpha.As<float>(), activation.beta.As<float>(),
        upsample_filter.As<float>(), activation_upsampled.As<float>(),
        kH3AudioVaeStereoChannels, length, channels, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE alias-free SnakeBeta upsample", error)) {
      return false;
    }
    audio_vae_ops::LaunchAliasFreeSnakeDownsample(
        activation_upsampled.As<float>(), downsample_filter.As<float>(), output,
        kH3AudioVaeStereoChannels, length, channels, stream);
    ++base_telemetry.dispatches;
    return CheckLaunch("H3 AudioVAE alias-free SnakeBeta downsample", error);
  }

  bool RunStage(std::uint32_t stage_index, std::uint32_t* length,
                std::size_t* hidden_index,
                const CancellationToken* cancellation, std::string* error) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 AudioVAE cancelled before stage " +
                          std::to_string(stage_index));
      return false;
    }
    const auto begin = Clock::now();
    const StageWeights& weights = stages[stage_index];
    const std::uint32_t output_length = *length * kUpsampleRates[stage_index];
    const std::uint32_t channels = kDecoderDimension >> (stage_index + 1U);
    const std::size_t elements =
        static_cast<std::size_t>(kH3AudioVaeStereoChannels) * output_length *
        channels;

    std::array<std::size_t, 5> order{};
    std::size_t next = 0;
    for (std::size_t index = 0; index < scratch.size(); ++index) {
      if (index != *hidden_index) {
        order[next++] = index;
      }
    }
    order[next] = *hidden_index;
    const std::size_t upsample_index = order[0];
    const std::size_t sum_index = order[1];
    const std::size_t work_index = order[2];
    const std::size_t activated_index = order[3];
    const std::size_t branch_index = order[4];
    float* upsampled = scratch[upsample_index].As<float>();
    float* sum = scratch[sum_index].As<float>();
    float* work = scratch[work_index].As<float>();
    float* activated = scratch[activated_index].As<float>();
    float* branch = scratch[branch_index].As<float>();

    if (!RunConv(weights.upsample, scratch[*hidden_index].As<float>(),
                 upsampled, *length, output_length, error)) {
      return false;
    }
    for (std::uint32_t block = 0; block < kResidualBlocks; ++block) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 AudioVAE cancelled in stage " +
                            std::to_string(stage_index) + " block " +
                            std::to_string(block));
        return false;
      }
      float* target = block == 0 ? sum : work;
      audio_vae_ops::LaunchCopy(upsampled, target, elements, stream);
      ++base_telemetry.dispatches;
      const ResidualWeights& residual = weights.residuals[block];
      for (std::uint32_t pair = 0; pair < kResidualPairs; ++pair) {
        if (!RunActivation(residual.activations[pair * 2U], target, activated,
                           output_length, channels, error) ||
            !RunConv(residual.conv1[pair], activated, branch, output_length,
                     output_length, error) ||
            !RunActivation(residual.activations[pair * 2U + 1U], branch,
                           activated, output_length, channels, error) ||
            !RunConv(residual.conv2[pair], activated, branch, output_length,
                     output_length, error)) {
          return false;
        }
        audio_vae_ops::LaunchAddScaled(target, branch, target, elements, 1.0F,
                                       1.0F, stream);
        ++base_telemetry.dispatches;
      }
      if (block == 1) {
        audio_vae_ops::LaunchAddScaled(sum, work, sum, elements, 1.0F, 1.0F,
                                       stream);
        ++base_telemetry.dispatches;
      } else if (block == 2) {
        audio_vae_ops::LaunchAddScaled(sum, work, sum, elements, 1.0F / 3.0F,
                                       1.0F / 3.0F, stream);
        ++base_telemetry.dispatches;
      }
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error,
               HipError("synchronize MiniMax H3 AudioVAE stage", status));
      return false;
    }
    *hidden_index = sum_index;
    *length = output_length;
    base_telemetry.stage_ms.push_back(Milliseconds(begin, Clock::now()));
    return true;
  }

  bool Execute(std::span<const float> normalized,
               const CancellationToken* cancellation, AudioVaeProgress progress,
               void* progress_opaque, AudioWaveform* output,
               AudioVaeTelemetry* telemetry, std::string* error) {
    const std::size_t expected =
        static_cast<std::size_t>(kH3AudioVaeLatentChannels) *
        kH3AudioVaeStereoChannels * latent_length;
    if (normalized.size() != expected || output == nullptr) {
      SetError(error, "invalid MiniMax H3 AudioVAE decode arguments");
      return false;
    }
    *output = {};
    base_telemetry.stage_ms.clear();
    base_telemetry.first_non_finite.clear();
    base_telemetry.dispatches = 0;
    const Faults before_faults = ReadFaults();
    const auto begin = Clock::now();
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 AudioVAE cancelled before decode");
      return false;
    }
    if (!CopyAsync(normalized_latent.data(), normalized.data(),
                   normalized_latent.bytes(), hipMemcpyHostToDevice,
                   "copy H3 AudioVAE normalized latent", error)) {
      return false;
    }
    audio_vae_ops::LaunchPrepareLatent(
        normalized_latent.As<float>(), latent_mean.As<float>(),
        latent_std.As<float>(), latent_rows.As<float>(), latent_length, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("prepare H3 AudioVAE latent", error) ||
        !RunConv(input_projection, latent_rows.As<float>(),
                 scratch[0].As<float>(), latent_length, latent_length, error) ||
        !RunConv(pre, scratch[0].As<float>(), scratch[1].As<float>(),
                 latent_length, latent_length, error)) {
      return false;
    }
    std::size_t hidden_index = 1;
    std::uint32_t length = static_cast<std::uint32_t>(latent_length);
    for (std::uint32_t stage = 0; stage < kStages; ++stage) {
      if (!RunStage(stage, &length, &hidden_index, cancellation, error)) {
        return false;
      }
      if (progress != nullptr) {
        progress(static_cast<int>(stage + 1U), static_cast<int>(kStages),
                 progress_opaque);
      }
    }
    std::size_t activated_index = hidden_index == 0 ? 1 : 0;
    std::size_t waveform_index =
        hidden_index != 2 && activated_index != 2 ? 2 : 3;
    if (!RunActivation(post_activation, scratch[hidden_index].As<float>(),
                       scratch[activated_index].As<float>(), length, 8,
                       error) ||
        !RunConv(post, scratch[activated_index].As<float>(),
                 scratch[waveform_index].As<float>(), length, length, error)) {
      return false;
    }
    audio_vae_ops::LaunchClipAndReorder(scratch[waveform_index].As<float>(),
                                        channel_major_output.As<float>(),
                                        length, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("clip H3 AudioVAE waveform", error)) {
      return false;
    }
    output->pcm.resize(static_cast<std::size_t>(kH3AudioVaeStereoChannels) *
                       length);
    if (!CopyAsync(output->pcm.data(), channel_major_output.data(),
                   output->pcm.size() * sizeof(float), hipMemcpyDeviceToHost,
                   "read H3 AudioVAE waveform", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error,
               HipError("synchronize MiniMax H3 AudioVAE decode", status));
      return false;
    }
    output->channels = kH3AudioVaeStereoChannels;
    output->samples = static_cast<int>(length);
    output->sample_rate = kH3AudioVaeSampleRate;
    base_telemetry.decode_ms = Milliseconds(begin, Clock::now());
    const Faults after_faults = ReadFaults();
    base_telemetry.minor_page_faults =
        after_faults.minor >= before_faults.minor
            ? after_faults.minor - before_faults.minor
            : 0;
    base_telemetry.major_page_faults =
        after_faults.major >= before_faults.major
            ? after_faults.major - before_faults.major
            : 0;
    base_telemetry.swap_bytes =
        std::max(base_telemetry.swap_bytes, ReadSwapBytes());
    if (!IsFinite(output->pcm, &base_telemetry.first_non_finite)) {
      SetError(error, "MiniMax H3 AudioVAE produced non-finite PCM at " +
                          base_telemetry.first_non_finite);
      *output = {};
      return false;
    }
    if (telemetry != nullptr) {
      *telemetry = base_telemetry;
    }
    return true;
  }
};

AudioVaeDecoder::AudioVaeDecoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AudioVaeDecoder::~AudioVaeDecoder() = default;
AudioVaeDecoder::AudioVaeDecoder(AudioVaeDecoder&&) noexcept = default;
AudioVaeDecoder& AudioVaeDecoder::operator=(AudioVaeDecoder&&) noexcept =
    default;

std::unique_ptr<AudioVaeDecoder> AudioVaeDecoder::Create(
    const ModelInventory& inventory, int latent_frames,
    const CancellationToken* cancellation, AudioVaeTelemetry* telemetry,
    std::string* error) {
  const Faults faults_before = ReadFaults();
  if (latent_frames < 1 ||
      latent_frames > std::numeric_limits<int>::max() / kH3AudioVaeHopLength) {
    SetError(error, "invalid MiniMax H3 AudioVAE latent frame count");
    return nullptr;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 AudioVAE creation cancelled");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  impl->latent_length = latent_frames;
  impl->sample_count = latent_frames * kH3AudioVaeHopLength;
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  hipError_t status = hipSetDevice(impl->device);
  if (status == hipSuccess) {
    status = hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  }
  if (status == hipSuccess) {
    status = hipHostMalloc(&impl->staging, kWeightStagingBytes,
                           hipHostMallocDefault);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("initialize MiniMax H3 AudioVAE", status));
    return nullptr;
  }
  std::array<float, kH3AudioVaeLatentChannels> mean{};
  std::array<float, kH3AudioVaeLatentChannels> deviation{};
  if (!impl->ReadLatentNormalization(&mean, &deviation, error) ||
      !impl->LoadWeights(cancellation, error) ||
      !impl->AllocateRuntime(mean, deviation, error)) {
    return nullptr;
  }
  status = hipHostFree(impl->staging);
  if (status != hipSuccess) {
    SetError(error,
             HipError("release MiniMax H3 AudioVAE weight staging", status));
    return nullptr;
  }
  impl->staging = nullptr;
  const Faults faults_after = ReadFaults();
  impl->base_telemetry.minor_page_faults =
      faults_after.minor >= faults_before.minor
          ? faults_after.minor - faults_before.minor
          : 0;
  impl->base_telemetry.major_page_faults =
      faults_after.major >= faults_before.major
          ? faults_after.major - faults_before.major
          : 0;
  if (telemetry != nullptr) {
    *telemetry = impl->base_telemetry;
  }
  return std::unique_ptr<AudioVaeDecoder>(new AudioVaeDecoder(std::move(impl)));
}

bool AudioVaeDecoder::Decode(std::span<const float> normalized_latent,
                             const CancellationToken* cancellation,
                             AudioVaeProgress progress, void* progress_opaque,
                             AudioWaveform* output,
                             AudioVaeTelemetry* telemetry, std::string* error) {
  if (impl_ == nullptr) {
    SetError(error, "MiniMax H3 AudioVAE decoder is empty");
    return false;
  }
  return impl_->Execute(normalized_latent, cancellation, progress,
                        progress_opaque, output, telemetry, error);
}

int AudioVaeDecoder::latent_frames() const noexcept {
  return impl_ == nullptr ? 0 : impl_->latent_length;
}

int AudioVaeDecoder::samples() const noexcept {
  return impl_ == nullptr ? 0 : impl_->sample_count;
}

namespace {

constexpr std::uint32_t kEncoderInitialChannels = 64;
constexpr std::uint32_t kEncoderStages = 5;
constexpr std::uint32_t kEncoderResidualUnits = 3;
constexpr std::uint32_t kEncoderAttentionHeads = 8;
constexpr std::uint32_t kEncoderAttentionHeadDim = 256;
constexpr std::uint32_t kEncoderMlpHidden = 64;
constexpr std::array<std::uint32_t, kEncoderStages> kEncoderRates = {2, 4, 4,
                                                                     5, 5};
constexpr std::array<std::uint32_t, kEncoderResidualUnits>
    kEncoderResidualDilations = {1, 3, 9};
constexpr std::size_t kMaxEncoderColElements = 16ULL << 20U;

struct EncoderResidualWeights {
  DeviceBuffer alpha1;
  ConvWeights conv1;
  DeviceBuffer alpha2;
  ConvWeights conv2;
};

struct EncoderStageWeights {
  std::array<EncoderResidualWeights, kEncoderResidualUnits> residuals;
  DeviceBuffer down_alpha;
  ConvWeights down;
};

struct LayerNormWeights {
  DeviceBuffer weight;
  DeviceBuffer bias;
};

struct LinearWeights {
  DeviceBuffer weight;
  DeviceBuffer bias;
};

bool ReadAudioLatentNormalization(
    const ModelInventory& inventory,
    std::array<float, kH3AudioVaeLatentChannels>* mean,
    std::array<float, kH3AudioVaeLatentChannels>* deviation,
    std::string* error) {
  try {
    const json::Value config = json::ParseFile(
        inventory.model_root() / inventory.variant_dir() /
            "audio_vae/config.json",
        1U << 20U);
    const json::Value* mean_value = config.Find("latents_mean");
    const json::Value* std_value = config.Find("latents_std");
    if (mean_value == nullptr || std_value == nullptr ||
        !mean_value->IsArray() || !std_value->IsArray() ||
        mean_value->AsArray().size() != mean->size() ||
        std_value->AsArray().size() != deviation->size()) {
      throw json::Error("latent normalization shape differs");
    }
    for (std::size_t index = 0; index < mean->size(); ++index) {
      (*mean)[index] =
          static_cast<float>(mean_value->AsArray()[index].AsDouble());
      (*deviation)[index] =
          static_cast<float>(std_value->AsArray()[index].AsDouble());
      if (!std::isfinite((*mean)[index]) ||
          !std::isfinite((*deviation)[index]) || (*deviation)[index] <= 0.0F) {
        throw json::Error("latent normalization contains invalid values");
      }
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, "MiniMax H3 AudioVAE config failed: " +
                        std::string(exception.what()));
    return false;
  }
}

}  // namespace

struct AudioVaeEncoder::Impl {
  const ModelInventory* inventory{nullptr};
  int device{0};
  hipStream_t stream{nullptr};
  void* staging{nullptr};

  DeviceBuffer latent_mean;
  DeviceBuffer latent_std;

  ConvWeights input_conv;
  std::array<EncoderStageWeights, kEncoderStages> stages;
  DeviceBuffer out_alpha;
  ConvWeights out_conv;

  LayerNormWeights pre_norm1;
  LayerNormWeights pre_norm3;
  LinearWeights pre_proj;
  DeviceBuffer pre_qkv_weight;
  DeviceBuffer pre_q_bias;
  DeviceBuffer pre_v_bias;
  LinearWeights pre_attn_proj;
  LayerNormWeights pre_norm2;
  LayerNormWeights pre_mlp_norm;
  LinearWeights pre_mlp_w0;
  LinearWeights pre_mlp_w1;
  LinearWeights pre_mlp_w2;

  ConvWeights mean_proj;

  F32ConvGemm gemm;
  DeviceBuffer col_scratch;
  std::array<DeviceBuffer, 3> feat_scratch;
  DeviceBuffer pre_buf_a;
  DeviceBuffer pre_buf_b;
  DeviceBuffer pre_qkv;
  DeviceBuffer pre_heads;
  DeviceBuffer pre_mlp_g;
  DeviceBuffer pre_mlp_u;
  DeviceBuffer pre_out;
  std::size_t col_elements{0};
  std::size_t feat_capacity_elements{0};
  std::size_t attn_capacity_frames{0};

  AudioVaeTelemetry base_telemetry;

  ~Impl() {
    if (staging != nullptr) {
      (void)hipHostFree(staging);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  bool CopyAsync(void* target, const void* source, std::size_t bytes,
                 hipMemcpyKind kind, std::string_view label,
                 std::string* error) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  }

  bool Load(const TensorDescriptor& descriptor, DeviceBuffer* output,
            const CancellationToken* cancellation, std::string* error,
            bool resident = true) {
    if (!LoadTensor(*inventory, descriptor, device, stream, staging,
                    kWeightStagingBytes, cancellation, output, error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
    if (resident) {
      base_telemetry.weight_bytes += descriptor.payload_bytes;
    }
    return true;
  }

  bool LoadNamed(std::string_view name,
                 std::initializer_list<std::uint64_t> shape,
                 DeviceBuffer* output, const CancellationToken* cancellation,
                 std::string* error, bool resident = true) {
    const std::vector<std::uint64_t> expected(shape);
    const TensorDescriptor* descriptor =
        RequireTensor(*inventory, name, expected, error);
    return descriptor != nullptr &&
           Load(*descriptor, output, cancellation, error, resident);
  }

  bool LoadNormalizedConv(std::string_view prefix, std::uint32_t input_channels,
                          std::uint32_t output_channels, std::uint32_t kernel,
                          std::uint32_t stride, std::uint32_t padding,
                          std::uint32_t dilation, ConvWeights* conv,
                          const CancellationToken* cancellation,
                          std::string* error) {
    conv->input_channels = input_channels;
    conv->output_channels = output_channels;
    conv->kernel = kernel;
    conv->stride = stride;
    conv->padding = padding;
    conv->dilation = dilation;
    conv->transpose = false;
    DeviceBuffer vector;
    DeviceBuffer magnitude;
    if (!LoadNamed(std::string(prefix) + ".weight_v",
                   {output_channels, input_channels, kernel}, &vector,
                   cancellation, error, false) ||
        !LoadNamed(std::string(prefix) + ".weight_g", {output_channels, 1, 1},
                   &magnitude, cancellation, error, false) ||
        !conv->weight.Allocate(vector.bytes(), error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += vector.bytes();
    audio_vae_ops::LaunchWeightNorm(vector.As<float>(), magnitude.As<float>(),
                                    conv->weight.As<float>(), output_channels,
                                    input_channels * kernel, stream);
    if (!CheckLaunch("normalize MiniMax H3 AudioVAE encoder conv", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize AudioVAE encoder weight norm",
                               status));
      return false;
    }
    base_telemetry.weight_bytes += conv->weight.bytes();
    return LoadNamed(std::string(prefix) + ".bias", {output_channels},
                     &conv->bias, cancellation, error);
  }

  bool LoadLayerNorm(std::string_view prefix, std::uint32_t dim,
                     LayerNormWeights* norm,
                     const CancellationToken* cancellation,
                     std::string* error) {
    return LoadNamed(std::string(prefix) + ".weight", {dim}, &norm->weight,
                     cancellation, error) &&
           LoadNamed(std::string(prefix) + ".bias", {dim}, &norm->bias,
                     cancellation, error);
  }

  bool LoadLinear(std::string_view prefix, std::uint32_t in_dim,
                  std::uint32_t out_dim, LinearWeights* linear,
                  const CancellationToken* cancellation, std::string* error) {
    return LoadNamed(std::string(prefix) + ".weight", {out_dim, in_dim},
                     &linear->weight, cancellation, error) &&
           LoadNamed(std::string(prefix) + ".bias", {out_dim}, &linear->bias,
                     cancellation, error);
  }

  bool LoadWeights(const CancellationToken* cancellation, std::string* error) {
    const auto begin = Clock::now();
    std::array<float, kH3AudioVaeLatentChannels> mean{};
    std::array<float, kH3AudioVaeLatentChannels> deviation{};
    if (!ReadAudioLatentNormalization(*inventory, &mean, &deviation, error) ||
        !latent_mean.Allocate(mean.size() * sizeof(float), error) ||
        !latent_std.Allocate(deviation.size() * sizeof(float), error) ||
        !CopyAsync(latent_mean.data(), mean.data(), latent_mean.bytes(),
                   hipMemcpyHostToDevice, "copy H3 AudioVAE enc mean", error) ||
        !CopyAsync(latent_std.data(), deviation.data(), latent_std.bytes(),
                   hipMemcpyHostToDevice, "copy H3 AudioVAE enc std", error)) {
      return false;
    }
    const hipError_t norm_sync = hipStreamSynchronize(stream);
    if (norm_sync != hipSuccess) {
      SetError(error,
               HipError("synchronize H3 AudioVAE enc normalization", norm_sync));
      return false;
    }
    base_telemetry.weight_bytes += latent_mean.bytes() + latent_std.bytes();
    base_telemetry.cumulative_allocation_bytes +=
        latent_mean.bytes() + latent_std.bytes();

    if (!LoadNormalizedConv("encoder.block.0", 1, kEncoderInitialChannels, 7, 1,
                            3, 1, &input_conv, cancellation, error)) {
      return false;
    }
    std::uint32_t channels = kEncoderInitialChannels;
    for (std::uint32_t stage = 0; stage < kEncoderStages; ++stage) {
      if (IsCancelled(cancellation)) {
        SetError(error,
                 "MiniMax H3 AudioVAE encoder load cancelled before stage " +
                     std::to_string(stage));
        return false;
      }
      const std::uint32_t out_channels = channels * 2U;
      const std::uint32_t stride = kEncoderRates[stage];
      const std::uint32_t down_kernel = 2U * stride;
      const std::uint32_t down_pad = (stride + 1U) / 2U;
      const std::string sp = "encoder.block." + std::to_string(stage + 1U);
      EncoderStageWeights& sw = stages[stage];
      for (std::uint32_t u = 0; u < kEncoderResidualUnits; ++u) {
        const std::uint32_t dil = kEncoderResidualDilations[u];
        const std::string rp = sp + ".block." + std::to_string(u) + ".block";
        EncoderResidualWeights& rw = sw.residuals[u];
        if (!LoadNamed(rp + ".0.alpha", {1, channels, 1}, &rw.alpha1,
                       cancellation, error) ||
            !LoadNormalizedConv(rp + ".1", channels, channels, 7, 1, 3U * dil,
                                dil, &rw.conv1, cancellation, error) ||
            !LoadNamed(rp + ".2.alpha", {1, channels, 1}, &rw.alpha2,
                       cancellation, error) ||
            !LoadNormalizedConv(rp + ".3", channels, channels, 1, 1, 0, 1,
                                &rw.conv2, cancellation, error)) {
          return false;
        }
      }
      if (!LoadNamed(sp + ".block.3.alpha", {1, channels, 1}, &sw.down_alpha,
                     cancellation, error) ||
          !LoadNormalizedConv(sp + ".block.4", channels, out_channels,
                              down_kernel, stride, down_pad, 1, &sw.down,
                              cancellation, error)) {
        return false;
      }
      channels = out_channels;
    }
    if (!LoadNamed("encoder.block.6.alpha", {1, kLatentDimension, 1},
                   &out_alpha, cancellation, error) ||
        !LoadNormalizedConv("encoder.block.7", kLatentDimension,
                            kLatentDimension, 3, 1, 1, 1, &out_conv,
                            cancellation, error) ||
        !LoadLayerNorm("pre_block.norm1", kLatentDimension, &pre_norm1,
                       cancellation, error) ||
        !LoadLayerNorm("pre_block.norm3", kLatentDimension, &pre_norm3,
                       cancellation, error) ||
        !LoadLinear("pre_block.proj", kLatentDimension,
                    kH3AudioVaeLatentChannels, &pre_proj, cancellation,
                    error) ||
        !LoadNamed("pre_block.attn.qkv.weight",
                   {kLatentDimension * 3U, kLatentDimension}, &pre_qkv_weight,
                   cancellation, error) ||
        !LoadNamed("pre_block.attn.q_bias", {kLatentDimension}, &pre_q_bias,
                   cancellation, error) ||
        !LoadNamed("pre_block.attn.v_bias", {kLatentDimension}, &pre_v_bias,
                   cancellation, error) ||
        !LoadLinear("pre_block.attn.proj", kH3AudioVaeLatentChannels,
                    kH3AudioVaeLatentChannels, &pre_attn_proj, cancellation,
                    error) ||
        !LoadLayerNorm("pre_block.norm2", kH3AudioVaeLatentChannels, &pre_norm2,
                       cancellation, error) ||
        !LoadLayerNorm("pre_block.mlp.norm", kH3AudioVaeLatentChannels,
                       &pre_mlp_norm, cancellation, error) ||
        !LoadLinear("pre_block.mlp.w0", kH3AudioVaeLatentChannels,
                    kEncoderMlpHidden, &pre_mlp_w0, cancellation, error) ||
        !LoadLinear("pre_block.mlp.w1", kH3AudioVaeLatentChannels,
                    kEncoderMlpHidden, &pre_mlp_w1, cancellation, error) ||
        !LoadLinear("pre_block.mlp.w2", kEncoderMlpHidden,
                    kH3AudioVaeLatentChannels, &pre_mlp_w2, cancellation,
                    error) ||
        !LoadNamed("mean_proj.weight",
                   {kH3AudioVaeLatentChannels, kH3AudioVaeLatentChannels, 1},
                   &mean_proj.weight, cancellation, error) ||
        !LoadNamed("mean_proj.bias", {kH3AudioVaeLatentChannels},
                   &mean_proj.bias, cancellation, error)) {
      return false;
    }
    mean_proj.input_channels = kH3AudioVaeLatentChannels;
    mean_proj.output_channels = kH3AudioVaeLatentChannels;
    mean_proj.kernel = 1;
    mean_proj.stride = 1;
    mean_proj.padding = 0;
    mean_proj.dilation = 1;
    base_telemetry.load_ms = Milliseconds(begin, Clock::now());
    base_telemetry.persistent_bytes = base_telemetry.weight_bytes;
    base_telemetry.peak_live_bytes = base_telemetry.weight_bytes;
    return true;
  }

  bool EnsureScratch(std::size_t max_feat_elements, std::size_t latent_frames,
                     std::string* error) {
    if (col_scratch.bytes() == 0) {
      col_elements = kMaxEncoderColElements;
      if (!col_scratch.Allocate(col_elements * sizeof(float), error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes += col_scratch.bytes();
    }
    if (max_feat_elements > feat_capacity_elements) {
      for (DeviceBuffer& buf : feat_scratch) {
        if (!buf.Allocate(max_feat_elements * sizeof(float), error)) {
          return false;
        }
        base_telemetry.cumulative_allocation_bytes += buf.bytes();
      }
      feat_capacity_elements = max_feat_elements;
    }
    if (latent_frames > attn_capacity_frames) {
      const std::size_t rows =
          static_cast<std::size_t>(kH3AudioVaeStereoChannels) * latent_frames;
      if (!pre_buf_a.Allocate(rows * kLatentDimension * sizeof(float), error) ||
          !pre_buf_b.Allocate(rows * kH3AudioVaeLatentChannels * sizeof(float),
                              error) ||
          !pre_qkv.Allocate(rows * kLatentDimension * 3U * sizeof(float),
                            error) ||
          !pre_heads.Allocate(rows * kLatentDimension * sizeof(float), error) ||
          !pre_mlp_g.Allocate(rows * kEncoderMlpHidden * sizeof(float),
                              error) ||
          !pre_mlp_u.Allocate(rows * kEncoderMlpHidden * sizeof(float),
                              error) ||
          !pre_out.Allocate(rows * kH3AudioVaeLatentChannels * sizeof(float),
                            error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes +=
          pre_buf_a.bytes() + pre_buf_b.bytes() + pre_qkv.bytes() +
          pre_heads.bytes() + pre_mlp_g.bytes() + pre_mlp_u.bytes() +
          pre_out.bytes();
      attn_capacity_frames = latent_frames;
    }
    const std::uint64_t scratch =
        col_scratch.bytes() +
        static_cast<std::uint64_t>(feat_scratch.size()) *
            feat_scratch[0].bytes() +
        pre_buf_a.bytes() + pre_buf_b.bytes() + pre_qkv.bytes() +
        pre_heads.bytes() + pre_mlp_g.bytes() + pre_mlp_u.bytes() +
        pre_out.bytes();
    base_telemetry.scratch_bytes = scratch;
    base_telemetry.peak_live_bytes =
        std::max(base_telemetry.peak_live_bytes,
                 base_telemetry.weight_bytes + scratch);
    base_telemetry.scratch_address =
        reinterpret_cast<std::uintptr_t>(feat_scratch[0].data());
    return true;
  }

  bool RunConv(const ConvWeights& conv, const float* input, float* output,
               std::uint32_t input_length, std::uint32_t output_length,
               std::string* error) {
    const std::size_t reduction =
        static_cast<std::size_t>(conv.input_channels) * conv.kernel;
    if (conv.kernel == 1 && conv.stride == 1 && conv.padding == 0) {
      const std::size_t rows =
          static_cast<std::size_t>(kH3AudioVaeStereoChannels) * output_length;
      if (!gemm.Run(conv.weight.As<float>(), input, output, rows,
                    conv.output_channels, reduction, stream, error)) {
        return false;
      }
      ++base_telemetry.dispatches;
      if (conv.bias.bytes() != 0) {
        audio_vae_ops::LaunchAddConvBias(output, conv.bias.As<float>(), rows,
                                         conv.output_channels, stream);
        ++base_telemetry.dispatches;
        if (!CheckLaunch("H3 AudioVAE encoder conv1x1 bias", error)) {
          return false;
        }
      }
      return true;
    }
    if (static_cast<std::size_t>(kH3AudioVaeStereoChannels) * output_length *
            reduction <=
        col_elements) {
      const std::size_t rows =
          static_cast<std::size_t>(kH3AudioVaeStereoChannels) * output_length;
      audio_vae_ops::LaunchConv1dStridedIm2Col(
          input, col_scratch.As<float>(), kH3AudioVaeStereoChannels,
          input_length, conv.input_channels, 0, output_length, conv.kernel,
          conv.stride, conv.padding, conv.dilation, stream);
      ++base_telemetry.dispatches;
      if (!CheckLaunch("H3 AudioVAE encoder im2col", error) ||
          !gemm.Run(conv.weight.As<float>(), col_scratch.As<float>(), output,
                    rows, conv.output_channels, reduction, stream, error)) {
        return false;
      }
      ++base_telemetry.dispatches;
      if (conv.bias.bytes() != 0) {
        audio_vae_ops::LaunchAddConvBias(output, conv.bias.As<float>(), rows,
                                         conv.output_channels, stream);
        ++base_telemetry.dispatches;
        if (!CheckLaunch("H3 AudioVAE encoder conv bias", error)) {
          return false;
        }
      }
      return true;
    }
    const std::uint32_t max_chunk = static_cast<std::uint32_t>(
        std::max<std::size_t>(1U, col_elements / reduction));
    for (std::uint32_t b = 0; b < kH3AudioVaeStereoChannels; ++b) {
      const float* b_in =
          input + static_cast<std::size_t>(b) * input_length *
                      conv.input_channels;
      float* b_out = output + static_cast<std::size_t>(b) * output_length *
                                  conv.output_channels;
      for (std::uint32_t offset = 0; offset < output_length;
           offset += max_chunk) {
        const std::uint32_t chunk = std::min(max_chunk, output_length - offset);
        float* c_out =
            b_out + static_cast<std::size_t>(offset) * conv.output_channels;
        audio_vae_ops::LaunchConv1dStridedIm2Col(
            b_in, col_scratch.As<float>(), 1, input_length, conv.input_channels,
            offset, chunk, conv.kernel, conv.stride, conv.padding,
            conv.dilation, stream);
        ++base_telemetry.dispatches;
        if (!CheckLaunch("H3 AudioVAE encoder chunked im2col", error) ||
            !gemm.Run(conv.weight.As<float>(), col_scratch.As<float>(), c_out,
                      chunk, conv.output_channels, reduction, stream, error)) {
          return false;
        }
        ++base_telemetry.dispatches;
        if (conv.bias.bytes() != 0) {
          audio_vae_ops::LaunchAddConvBias(c_out, conv.bias.As<float>(), chunk,
                                           conv.output_channels, stream);
          ++base_telemetry.dispatches;
          if (!CheckLaunch("H3 AudioVAE encoder chunked conv bias", error)) {
            return false;
          }
        }
      }
    }
    return true;
  }

  bool RunLinear(const LinearWeights& linear, const float* input, float* output,
                 std::size_t rows, std::size_t in_dim, std::size_t out_dim,
                 std::string* error) {
    if (!gemm.Run(linear.weight.As<float>(), input, output, rows, out_dim,
                  in_dim, stream, error)) {
      return false;
    }
    ++base_telemetry.dispatches;
    audio_vae_ops::LaunchAddConvBias(output, linear.bias.As<float>(), rows,
                                     static_cast<std::uint32_t>(out_dim),
                                     stream);
    ++base_telemetry.dispatches;
    return CheckLaunch("H3 AudioVAE encoder linear bias", error);
  }

  bool Execute(const AudioWaveform& waveform,
               const CancellationToken* cancellation,
               std::vector<float>* normalized_rows, int* out_latent_frames,
               AudioVaeTelemetry* telemetry, std::string* error) {
    if (normalized_rows == nullptr || out_latent_frames == nullptr ||
        waveform.sample_rate != kH3AudioVaeSampleRate ||
        (waveform.channels != 1 &&
         waveform.channels != kH3AudioVaeStereoChannels) ||
        waveform.samples < 1 ||
        waveform.pcm.size() !=
            static_cast<std::size_t>(waveform.channels) * waveform.samples) {
      SetError(error, "invalid MiniMax H3 AudioVAE encode arguments");
      return false;
    }
    *out_latent_frames = 0;
    normalized_rows->clear();
    base_telemetry.stage_ms.clear();
    base_telemetry.first_non_finite.clear();
    base_telemetry.dispatches = 0;
    const Faults before_faults = ReadFaults();
    const auto begin = Clock::now();
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 AudioVAE encode cancelled");
      return false;
    }

    const int hop = kH3AudioVaeHopLength;
    const int latent_frames = (waveform.samples + hop - 1) / hop;
    const std::uint32_t padded_samples =
        static_cast<std::uint32_t>(latent_frames * hop);
    std::vector<float> host_input(
        static_cast<std::size_t>(kH3AudioVaeStereoChannels) * padded_samples,
        0.0F);
    for (int ch = 0; ch < kH3AudioVaeStereoChannels; ++ch) {
      const int src_ch = waveform.channels == 1 ? 0 : ch;
      const float* src =
          waveform.pcm.data() +
          static_cast<std::size_t>(src_ch) * waveform.samples;
      float* dst =
          host_input.data() + static_cast<std::size_t>(ch) * padded_samples;
      std::copy_n(src, waveform.samples, dst);
    }

    const std::size_t max_feat_elements =
        static_cast<std::size_t>(kH3AudioVaeStereoChannels) * padded_samples *
        kEncoderInitialChannels;
    if (!EnsureScratch(max_feat_elements,
                       static_cast<std::size_t>(latent_frames), error) ||
        !CopyAsync(feat_scratch[1].data(), host_input.data(),
                   host_input.size() * sizeof(float), hipMemcpyHostToDevice,
                   "copy H3 AudioVAE encoder waveform", error) ||
        !RunConv(input_conv, feat_scratch[1].As<float>(),
                 feat_scratch[0].As<float>(), padded_samples, padded_samples,
                 error)) {
      return false;
    }

    std::uint32_t length = padded_samples;
    std::uint32_t channels = kEncoderInitialChannels;
    for (std::uint32_t stage = 0; stage < kEncoderStages; ++stage) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 AudioVAE encode cancelled at stage " +
                            std::to_string(stage));
        return false;
      }
      const auto stage_begin = Clock::now();
      const EncoderStageWeights& sw = stages[stage];
      const std::size_t elements =
          static_cast<std::size_t>(kH3AudioVaeStereoChannels) * length *
          channels;
      for (std::uint32_t u = 0; u < kEncoderResidualUnits; ++u) {
        const EncoderResidualWeights& rw = sw.residuals[u];
        audio_vae_ops::LaunchSnake1d(feat_scratch[0].As<float>(),
                                     rw.alpha1.As<float>(),
                                     feat_scratch[1].As<float>(),
                                     kH3AudioVaeStereoChannels, length,
                                     channels, stream);
        ++base_telemetry.dispatches;
        if (!CheckLaunch("H3 AudioVAE encoder Snake1d", error) ||
            !RunConv(rw.conv1, feat_scratch[1].As<float>(),
                     feat_scratch[2].As<float>(), length, length, error)) {
          return false;
        }
        audio_vae_ops::LaunchSnake1d(feat_scratch[2].As<float>(),
                                     rw.alpha2.As<float>(),
                                     feat_scratch[1].As<float>(),
                                     kH3AudioVaeStereoChannels, length,
                                     channels, stream);
        ++base_telemetry.dispatches;
        if (!CheckLaunch("H3 AudioVAE encoder Snake1d", error) ||
            !RunConv(rw.conv2, feat_scratch[1].As<float>(),
                     feat_scratch[2].As<float>(), length, length, error)) {
          return false;
        }
        audio_vae_ops::LaunchAddScaled(feat_scratch[0].As<float>(),
                                       feat_scratch[2].As<float>(),
                                       feat_scratch[0].As<float>(), elements,
                                       1.0F, 1.0F, stream);
        ++base_telemetry.dispatches;
      }
      const std::uint32_t out_length = length / kEncoderRates[stage];
      const std::uint32_t out_channels = channels * 2U;
      audio_vae_ops::LaunchSnake1d(feat_scratch[0].As<float>(),
                                   sw.down_alpha.As<float>(),
                                   feat_scratch[1].As<float>(),
                                   kH3AudioVaeStereoChannels, length, channels,
                                   stream);
      ++base_telemetry.dispatches;
      if (!CheckLaunch("H3 AudioVAE encoder down Snake1d", error) ||
          !RunConv(sw.down, feat_scratch[1].As<float>(),
                   feat_scratch[2].As<float>(), length, out_length, error)) {
        return false;
      }
      std::swap(feat_scratch[0], feat_scratch[2]);
      length = out_length;
      channels = out_channels;
      base_telemetry.stage_ms.push_back(Milliseconds(stage_begin, Clock::now()));
    }
    if (length != static_cast<std::uint32_t>(latent_frames) ||
        channels != kLatentDimension) {
      SetError(error, "MiniMax H3 AudioVAE encoder shape mismatch");
      return false;
    }

    audio_vae_ops::LaunchSnake1d(feat_scratch[0].As<float>(),
                                 out_alpha.As<float>(),
                                 feat_scratch[1].As<float>(),
                                 kH3AudioVaeStereoChannels, length, channels,
                                 stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE encoder final Snake1d", error) ||
        !RunConv(out_conv, feat_scratch[1].As<float>(),
                 feat_scratch[0].As<float>(), length, length, error)) {
      return false;
    }

    // pre_block: AttnProjection(2048 -> 32, 8 heads, GeGLU ratio 2)
    const std::uint32_t rows = kH3AudioVaeStereoChannels * length;
    audio_vae_ops::LaunchLayerNorm(feat_scratch[0].As<float>(),
                                   pre_norm3.weight.As<float>(),
                                   pre_norm3.bias.As<float>(),
                                   pre_buf_a.As<float>(), rows,
                                   kLatentDimension, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE encoder pre_norm3", error) ||
        !RunLinear(pre_proj, pre_buf_a.As<float>(), pre_buf_b.As<float>(), rows,
                   kLatentDimension, kH3AudioVaeLatentChannels, error)) {
      return false;
    }
    audio_vae_ops::LaunchLayerNorm(feat_scratch[0].As<float>(),
                                   pre_norm1.weight.As<float>(),
                                   pre_norm1.bias.As<float>(),
                                   pre_buf_a.As<float>(), rows,
                                   kLatentDimension, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE encoder pre_norm1", error) ||
        !gemm.Run(pre_qkv_weight.As<float>(), pre_buf_a.As<float>(),
                  pre_qkv.As<float>(), rows, kLatentDimension * 3U,
                  kLatentDimension, stream, error)) {
      return false;
    }
    ++base_telemetry.dispatches;
    audio_vae_ops::LaunchAddQkvBias(pre_qkv.As<float>(),
                                    pre_q_bias.As<float>(),
                                    pre_v_bias.As<float>(), rows,
                                    kLatentDimension, stream);
    ++base_telemetry.dispatches;
    audio_vae_ops::LaunchAudioCausalAttention(
        pre_qkv.As<float>(), pre_heads.As<float>(), pre_out.As<float>(),
        kH3AudioVaeStereoChannels, length, kEncoderAttentionHeads,
        kEncoderAttentionHeadDim, kH3AudioVaeLatentChannels, stream);
    base_telemetry.dispatches += 2;
    if (!CheckLaunch("H3 AudioVAE encoder causal attention", error) ||
        !RunLinear(pre_attn_proj, pre_out.As<float>(), pre_buf_a.As<float>(),
                   rows, kH3AudioVaeLatentChannels, kH3AudioVaeLatentChannels,
                   error)) {
      return false;
    }
    const std::size_t latent_elements =
        static_cast<std::size_t>(rows) * kH3AudioVaeLatentChannels;
    audio_vae_ops::LaunchAddScaled(pre_buf_b.As<float>(), pre_buf_a.As<float>(),
                                   pre_buf_b.As<float>(), latent_elements, 1.0F,
                                   1.0F, stream);
    ++base_telemetry.dispatches;

    // pre_norm2 + GeGLU MLP residual
    audio_vae_ops::LaunchLayerNorm(pre_buf_b.As<float>(),
                                   pre_norm2.weight.As<float>(),
                                   pre_norm2.bias.As<float>(),
                                   pre_buf_a.As<float>(), rows,
                                   kH3AudioVaeLatentChannels, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE encoder pre_norm2", error)) {
      return false;
    }
    audio_vae_ops::LaunchLayerNorm(pre_buf_a.As<float>(),
                                   pre_mlp_norm.weight.As<float>(),
                                   pre_mlp_norm.bias.As<float>(),
                                   pre_out.As<float>(), rows,
                                   kH3AudioVaeLatentChannels, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE encoder mlp norm", error) ||
        !RunLinear(pre_mlp_w0, pre_out.As<float>(), pre_mlp_g.As<float>(), rows,
                   kH3AudioVaeLatentChannels, kEncoderMlpHidden, error) ||
        !RunLinear(pre_mlp_w1, pre_out.As<float>(), pre_mlp_u.As<float>(), rows,
                   kH3AudioVaeLatentChannels, kEncoderMlpHidden, error)) {
      return false;
    }
    audio_vae_ops::LaunchGeGlu(pre_mlp_g.As<float>(), pre_mlp_u.As<float>(),
                               pre_mlp_g.As<float>(),
                               static_cast<std::size_t>(rows) *
                                   kEncoderMlpHidden,
                               stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE encoder GeGLU", error) ||
        !RunLinear(pre_mlp_w2, pre_mlp_g.As<float>(), pre_out.As<float>(), rows,
                   kEncoderMlpHidden, kH3AudioVaeLatentChannels, error)) {
      return false;
    }
    audio_vae_ops::LaunchAddScaled(pre_buf_b.As<float>(), pre_out.As<float>(),
                                   pre_buf_b.As<float>(), latent_elements, 1.0F,
                                   1.0F, stream);
    ++base_telemetry.dispatches;

    // mean_proj (1x1 Conv1d -> deterministic posterior mode) + normalize
    if (!RunConv(mean_proj, pre_buf_b.As<float>(), pre_out.As<float>(), length,
                 length, error)) {
      return false;
    }
    audio_vae_ops::LaunchNormalizeAudioLatentRows(
        pre_out.As<float>(), latent_mean.As<float>(), latent_std.As<float>(),
        pre_buf_b.As<float>(), rows, kH3AudioVaeLatentChannels, stream);
    ++base_telemetry.dispatches;
    if (!CheckLaunch("H3 AudioVAE encoder normalize", error)) {
      return false;
    }

    normalized_rows->resize(latent_elements);
    if (!CopyAsync(normalized_rows->data(), pre_buf_b.data(),
                   latent_elements * sizeof(float), hipMemcpyDeviceToHost,
                   "read H3 AudioVAE encoder latents", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error,
               HipError("synchronize MiniMax H3 AudioVAE encode", status));
      return false;
    }
    base_telemetry.decode_ms = Milliseconds(begin, Clock::now());
    const Faults after_faults = ReadFaults();
    base_telemetry.minor_page_faults =
        after_faults.minor >= before_faults.minor
            ? after_faults.minor - before_faults.minor
            : 0;
    base_telemetry.major_page_faults =
        after_faults.major >= before_faults.major
            ? after_faults.major - before_faults.major
            : 0;
    base_telemetry.swap_bytes =
        std::max(base_telemetry.swap_bytes, ReadSwapBytes());
    if (!IsFinite(*normalized_rows, &base_telemetry.first_non_finite)) {
      SetError(error, "MiniMax H3 AudioVAE encoder produced non-finite latent "
                      "at " +
                          base_telemetry.first_non_finite);
      normalized_rows->clear();
      return false;
    }
    *out_latent_frames = latent_frames;
    if (telemetry != nullptr) {
      *telemetry = base_telemetry;
    }
    return true;
  }
};

AudioVaeEncoder::AudioVaeEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
AudioVaeEncoder::~AudioVaeEncoder() = default;
AudioVaeEncoder::AudioVaeEncoder(AudioVaeEncoder&&) noexcept = default;
AudioVaeEncoder& AudioVaeEncoder::operator=(AudioVaeEncoder&&) noexcept =
    default;

std::unique_ptr<AudioVaeEncoder> AudioVaeEncoder::Create(
    const ModelInventory& inventory, const CancellationToken* cancellation,
    AudioVaeTelemetry* telemetry, std::string* error) {
  const Faults faults_before = ReadFaults();
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 AudioVAE encoder creation cancelled");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  hipError_t status = hipSetDevice(impl->device);
  if (status == hipSuccess) {
    status = hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  }
  if (status == hipSuccess) {
    status = hipHostMalloc(&impl->staging, kWeightStagingBytes,
                           hipHostMallocDefault);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("initialize MiniMax H3 AudioVAE encoder", status));
    return nullptr;
  }
  if (!impl->LoadWeights(cancellation, error)) {
    return nullptr;
  }
  status = hipHostFree(impl->staging);
  if (status != hipSuccess) {
    SetError(error, HipError("release MiniMax H3 AudioVAE encoder staging",
                             status));
    return nullptr;
  }
  impl->staging = nullptr;
  const Faults faults_after = ReadFaults();
  impl->base_telemetry.minor_page_faults =
      faults_after.minor >= faults_before.minor
          ? faults_after.minor - faults_before.minor
          : 0;
  impl->base_telemetry.major_page_faults =
      faults_after.major >= faults_before.major
          ? faults_after.major - faults_before.major
          : 0;
  if (telemetry != nullptr) {
    *telemetry = impl->base_telemetry;
  }
  return std::unique_ptr<AudioVaeEncoder>(new AudioVaeEncoder(std::move(impl)));
}

bool AudioVaeEncoder::Encode(const AudioWaveform& waveform,
                             const CancellationToken* cancellation,
                             std::vector<float>* normalized_rows,
                             int* out_latent_frames,
                             AudioVaeTelemetry* telemetry, std::string* error) {
  if (impl_ == nullptr) {
    SetError(error, "MiniMax H3 AudioVAE encoder is empty");
    return false;
  }
  return impl_->Execute(waveform, cancellation, normalized_rows,
                        out_latent_frames, telemetry, error);
}

}  // namespace gufo::minimax_h3

#endif
