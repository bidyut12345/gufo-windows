#include "src/models/minimax_h3/conditioning.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <gufo/ext/image.hpp>
#include <memory>
#include <utility>

#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/json.hpp"
#include "src/models/minimax_h3/sampling.hpp"
#include "src/models/minimax_h3/video_vae_encoder.hpp"

namespace gufo::minimax_h3 {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// Reference pixel contract: uint8 -> f32 / 255 -> ImageNet normalize
// (FL2VA/video_vae/normalize.py; encoders.py:129 keeps the two eager steps).
constexpr float kPixelMean[3] = {0.485F, 0.456F, 0.406F};
constexpr float kPixelStd[3] = {0.229F, 0.224F, 0.225F};

}  // namespace

bool DecodeKeyframe(const std::filesystem::path& path, core::Image* out,
                    std::string* error) {
  if (out == nullptr) {
    SetError(error, "MiniMax H3 keyframe output is missing");
    return false;
  }
  std::error_code filesystem_error;
  const std::uintmax_t encoded_bytes =
      std::filesystem::file_size(path, filesystem_error);
  if (filesystem_error || encoded_bytes == 0 ||
      encoded_bytes > core::kMaxEncodedImageBytes) {
    SetError(error,
             "MiniMax H3 keyframe file is empty, unreadable, or over "
             "the encoded image limit");
    return false;
  }
  core::Image decoded;
  try {
    decoded = core::DecodeImage(core::ReadImageFile(path));
  } catch (const std::exception& exception) {
    SetError(error, std::string("MiniMax H3 keyframe decode failed: ") +
                        exception.what());
    return false;
  }
  if (decoded.width == 0 || decoded.height == 0 ||
      decoded.pixels.size() !=
          static_cast<std::size_t>(decoded.width) * decoded.height * 3U) {
    SetError(error, "MiniMax H3 keyframe decoded to an invalid RGB image");
    return false;
  }
  *out = std::move(decoded);
  return true;
}

bool PrepareKeyframe(const core::Image& decoded, int canvas_width,
                     int canvas_height, bool follower, PreparedKeyframe* out,
                     std::string* error) {
  if (out == nullptr || canvas_width < kH3VideoVaeSpatialRatio ||
      canvas_height < kH3VideoVaeSpatialRatio ||
      canvas_width % kH3VideoVaeSpatialRatio != 0 ||
      canvas_height % kH3VideoVaeSpatialRatio != 0) {
    SetError(error, "invalid MiniMax H3 keyframe preparation request");
    return false;
  }
  out->rgb.clear();
  const bool resized = image_processor::PrepareKeyframe(
      decoded, canvas_width, canvas_height,
      follower ? image_processor::KeyframeFit::kCoverCrop
               : image_processor::KeyframeFit::kStretch,
      &out->rgb, error);
  if (!resized) {
    return false;
  }
  out->width = canvas_width;
  out->height = canvas_height;
  out->latent.clear();
  return true;
}

std::vector<ReferenceTargetSize> ComputeReferenceTargetSizes(
    std::span<const core::Image> ref_images, bool ref_token_upscale,
    int ref_min_long_edge, int ref_max_vision_tokens, int fallback_width,
    int fallback_height) {
  auto snap_dim = [](double value) {
    return std::max(kH3CanvasMultiple,
                    static_cast<int>(std::llround(
                        std::nearbyint(value / kH3CanvasMultiple))) *
                        kH3CanvasMultiple);
  };
  auto snap_aspect_locked = [&](double target_w_f, double target_h_f,
                                double aspect) -> ReferenceTargetSize {
    int tw = 0;
    int th = 0;
    if (aspect >= 1.0) {
      tw = snap_dim(target_w_f);
      th = snap_dim(static_cast<double>(tw) / aspect);
    } else {
      th = snap_dim(target_h_f);
      tw = snap_dim(static_cast<double>(th) * aspect);
    }
    while (static_cast<std::int64_t>(tw) * th <
           image_processor::kVisionMinimumPixels) {
      if (aspect >= 1.0) {
        tw += kH3CanvasMultiple;
        th = std::max(kH3CanvasMultiple,
                      snap_dim(static_cast<double>(tw) / aspect));
      } else {
        th += kH3CanvasMultiple;
        tw = std::max(kH3CanvasMultiple,
                      snap_dim(static_cast<double>(th) * aspect));
      }
    }
    return {tw, th};
  };
  const double max_total_tokens = static_cast<double>(
      ref_token_upscale ? std::max(2048, ref_max_vision_tokens) : 2048);
  std::vector<ReferenceTargetSize> target_sizes;
  target_sizes.reserve(ref_images.size());
  double total_vision_tokens = 0.0;
  for (const core::Image& ref : ref_images) {
    const double w =
        static_cast<double>(std::max<std::uint32_t>(1U, ref.width));
    const double h =
        static_cast<double>(std::max<std::uint32_t>(1U, ref.height));
    const double aspect = w / h;
    double target_w_f = w;
    double target_h_f = h;
    if (ref_token_upscale) {
      const double long_edge = std::max(w, h);
      const double min_long = static_cast<double>(ref_min_long_edge);
      const double max_long = std::max(min_long, 1280.0);
      const double desired_long = std::clamp(long_edge, min_long, max_long);
      const double scale = desired_long / long_edge;
      target_w_f = w * scale;
      target_h_f = h * scale;
      if (std::min(target_w_f, target_h_f) > 1024.0) {
        const double cap = 1024.0 / std::min(target_w_f, target_h_f);
        target_w_f *= cap;
        target_h_f *= cap;
      }
    } else {
      constexpr double kMaxReferenceShortEdge = 768.0;
      const double short_edge = std::min(w, h);
      const double desired_short = std::min(
          kMaxReferenceShortEdge,
          static_cast<double>(std::min(fallback_width, fallback_height)));
      const double target_short =
          std::min(kMaxReferenceShortEdge, std::max(short_edge, desired_short));
      const double scale = target_short / short_edge;
      target_w_f = w * scale;
      target_h_f = h * scale;
    }
    const ReferenceTargetSize snapped =
        snap_aspect_locked(target_w_f, target_h_f, aspect);
    total_vision_tokens +=
        static_cast<double>(snapped.width / kH3CanvasMultiple) *
        static_cast<double>(snapped.height / kH3CanvasMultiple);
    target_sizes.push_back(snapped);
  }
  if (total_vision_tokens > max_total_tokens) {
    const double budget_scale =
        std::sqrt(max_total_tokens / total_vision_tokens);
    for (std::size_t i = 0; i < ref_images.size(); ++i) {
      const double aspect = static_cast<double>(std::max<std::uint32_t>(
                                1U, ref_images[i].width)) /
                            static_cast<double>(std::max<std::uint32_t>(
                                1U, ref_images[i].height));
      target_sizes[i] =
          snap_aspect_locked(target_sizes[i].width * budget_scale,
                             target_sizes[i].height * budget_scale, aspect);
    }
  }
  return target_sizes;
}

bool ReadKeyframeNormalization(const ModelInventory& inventory,
                               KeyframeLatentNormalization* mean,
                               KeyframeLatentNormalization* deviation,
                               std::string* error) {
  if (mean == nullptr || deviation == nullptr) {
    SetError(error, "invalid MiniMax H3 keyframe normalization output");
    return false;
  }
  try {
    const json::Value config =
        json::ParseFile(inventory.model_root() / inventory.variant_dir() /
                            "video_vae/config.json",
                        1U << 20U);
    const json::Value* mean_value = config.Find("latents_mean");
    const json::Value* deviation_value = config.Find("latents_std");
    if (mean_value == nullptr || deviation_value == nullptr ||
        !mean_value->IsArray() || !deviation_value->IsArray() ||
        mean_value->AsArray().size() != mean->size() ||
        deviation_value->AsArray().size() != deviation->size()) {
      throw json::Error("latent normalization shape differs");
    }
    for (std::size_t index = 0; index < mean->size(); ++index) {
      (*mean)[index] =
          static_cast<float>(mean_value->AsArray()[index].AsDouble());
      (*deviation)[index] =
          static_cast<float>(deviation_value->AsArray()[index].AsDouble());
      if (!std::isfinite((*mean)[index]) ||
          !std::isfinite((*deviation)[index]) || (*deviation)[index] <= 0.0F) {
        throw json::Error("latent normalization contains invalid values");
      }
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, "MiniMax H3 keyframe config failed: " +
                        std::string(exception.what()));
    return false;
  }
}

bool EncodeKeyframeLatent(const ModelInventory& inventory,
                          PreparedKeyframe& keyframe,
                          const CancellationToken* cancellation,
                          VideoVaeTelemetry* telemetry, std::string* error,
                          VideoVaeEncoder* shared_encoder) {
  const int latent_height = keyframe.height / kH3VideoVaeSpatialRatio;
  const int latent_width = keyframe.width / kH3VideoVaeSpatialRatio;
  if (keyframe.width % kH3VideoVaeSpatialRatio != 0 ||
      keyframe.height % kH3VideoVaeSpatialRatio != 0 || latent_height < 2 ||
      latent_width < 2 ||
      keyframe.rgb.size() !=
          static_cast<std::size_t>(keyframe.width) * keyframe.height * 3U) {
    SetError(error, "MiniMax H3 keyframe canvas is not VAE-aligned");
    return false;
  }
  KeyframeLatentNormalization mean{};
  KeyframeLatentNormalization deviation{};
  if (!ReadKeyframeNormalization(inventory, &mean, &deviation, error)) {
    return false;
  }
  std::unique_ptr<VideoVaeEncoder> owned_encoder;
  VideoVaeEncoder* encoder = shared_encoder;
  if (encoder == nullptr) {
    owned_encoder =
        VideoVaeEncoder::Create(inventory, cancellation, telemetry, error);
    encoder = owned_encoder.get();
  }
  if (encoder == nullptr) {
    return false;
  }
  const std::size_t plane =
      static_cast<std::size_t>(keyframe.width) * keyframe.height;
  std::vector<float> pixels(3U * plane);
  for (std::size_t index = 0; index < plane; ++index) {
    for (std::size_t channel = 0; channel < 3U; ++channel) {
      const float scaled =
          static_cast<float>(keyframe.rgb[index * 3U + channel]) / 255.0F;
      pixels[channel * plane + index] =
          (scaled - kPixelMean[channel]) / kPixelStd[channel];
    }
  }
  std::vector<float> moments;
  if (!encoder->EncodeKeyframeMoments(pixels.data(), keyframe.height,
                                      keyframe.width, cancellation, &moments,
                                      error)) {
    return false;
  }
  const std::size_t latent_elements =
      static_cast<std::size_t>(kH3VideoVaeLatentChannels) * latent_height *
      latent_width;
  if (moments.size() != latent_elements * 2U) {
    SetError(error,
             "MiniMax H3 keyframe encoder returned an unexpected "
             "moment count");
    return false;
  }
  std::vector<float>& latent = keyframe.latent;
  latent.resize(latent_elements);
  NormalRng posterior(kH3KeyframePosteriorSeed);
  const std::size_t spatial =
      static_cast<std::size_t>(latent_height) * latent_width;
  for (std::size_t element = 0; element < latent_elements; ++element) {
    const float logvar =
        std::clamp(moments[latent_elements + element], -30.0F, 20.0F);
    const float sigma = std::exp(0.5F * logvar);
    latent[element] = moments[element] + sigma * posterior.NextNormal();
  }
  for (std::size_t element = 0; element < latent_elements; ++element) {
    latent[element] =
        static_cast<float>(static_cast<_Float16>(latent[element]));
    const std::size_t channel = element / spatial;
    latent[element] = (latent[element] - mean[channel]) / deviation[channel];
  }
  return true;
}

bool EncodeVideoReferenceLatent(const ModelInventory& inventory,
                                std::span<const std::uint8_t> rgb24,
                                int num_frames, int width, int height,
                                const CancellationToken* cancellation,
                                VideoVaeTelemetry* telemetry,
                                std::vector<float>* latent,
                                int* out_latent_frames, std::string* error,
                                VideoVaeEncoder* shared_encoder) {
  if (latent == nullptr || out_latent_frames == nullptr || num_frames < 5 ||
      width % kH3VideoVaeSpatialRatio != 0 ||
      height % kH3VideoVaeSpatialRatio != 0 ||
      rgb24.size() !=
          static_cast<std::size_t>(num_frames) * width * height * 3U) {
    SetError(error, "invalid MiniMax H3 video reference encode arguments");
    return false;
  }
  // Snap down to 17 * n + 5 (encoders.py:744-746).
  const int aligned_frames = ((num_frames - 5) / 17) * 17 + 5;
  const int latent_frames = ((aligned_frames - 5) / 17) * 5 + 2;
  const int latent_height = height / kH3VideoVaeSpatialRatio;
  const int latent_width = width / kH3VideoVaeSpatialRatio;
  if (latent_height < 2 || latent_width < 2) {
    SetError(error, "MiniMax H3 video reference canvas is too small");
    return false;
  }
  KeyframeLatentNormalization mean{};
  KeyframeLatentNormalization deviation{};
  if (!ReadKeyframeNormalization(inventory, &mean, &deviation, error)) {
    return false;
  }
  std::unique_ptr<VideoVaeEncoder> owned_encoder;
  VideoVaeEncoder* encoder = shared_encoder;
  if (encoder == nullptr) {
    owned_encoder =
        VideoVaeEncoder::Create(inventory, cancellation, telemetry, error);
    encoder = owned_encoder.get();
  }
  if (encoder == nullptr) {
    return false;
  }
  const std::size_t plane = static_cast<std::size_t>(width) * height;
  std::vector<float> pixels(static_cast<std::size_t>(aligned_frames) * 3U *
                            plane);
  for (int f = 0; f < aligned_frames; ++f) {
    const std::uint8_t* src_frame =
        rgb24.data() + static_cast<std::size_t>(f) * plane * 3U;
    float* dst_frame = pixels.data() + static_cast<std::size_t>(f) * 3U * plane;
    for (std::size_t index = 0; index < plane; ++index) {
      for (std::size_t channel = 0; channel < 3U; ++channel) {
        const float scaled =
            static_cast<float>(src_frame[index * 3U + channel]) / 255.0F;
        dst_frame[channel * plane + index] =
            (scaled - kPixelMean[channel]) / kPixelStd[channel];
      }
    }
  }
  std::vector<float> moments;
  if (!encoder->EncodeVideoMoments(pixels.data(), aligned_frames, height, width,
                                   cancellation, &moments, error)) {
    return false;
  }
  const std::size_t per_channel =
      static_cast<std::size_t>(latent_frames) * latent_height * latent_width;
  const std::size_t latent_elements =
      static_cast<std::size_t>(kH3VideoVaeLatentChannels) * per_channel;
  if (moments.size() != latent_elements * 2U) {
    SetError(error,
             "MiniMax H3 video reference encoder returned unexpected moments");
    return false;
  }
  latent->resize(latent_elements);
  NormalRng posterior(kH3KeyframePosteriorSeed);
  for (std::size_t element = 0; element < latent_elements; ++element) {
    const float logvar =
        std::clamp(moments[latent_elements + element], -30.0F, 20.0F);
    const float sigma = std::exp(0.5F * logvar);
    (*latent)[element] = moments[element] + sigma * posterior.NextNormal();
  }
  for (std::size_t element = 0; element < latent_elements; ++element) {
    (*latent)[element] =
        static_cast<float>(static_cast<_Float16>((*latent)[element]));
    const std::size_t channel = element / per_channel;
    (*latent)[element] =
        ((*latent)[element] - mean[channel]) / deviation[channel];
  }
  *out_latent_frames = latent_frames;
  return true;
}

bool MixKeyframeNoise(const PreparedKeyframe& keyframe,
                      std::span<const float> augmentation,
                      std::vector<float>* mixed, std::string* error) {
  if (mixed == nullptr || keyframe.latent.empty() ||
      augmentation.size() != keyframe.latent.size()) {
    SetError(error, "invalid MiniMax H3 keyframe noise mix");
    return false;
  }
  mixed->resize(keyframe.latent.size());
  // Reference scale_noise with the t=0.999 fp32 tensor: (1 - t) is evaluated
  // in float32 and the products keep eager float32 rounding boundaries
  // (scheduling_minimax_h3.py; before_denoise.py:958-959). Contraction into
  // FMA would shift ~1e-8 of the anchor and is amplified downstream.
  {
#pragma clang fp contract(off)
    const float clean = kH3KeyframeConditionTimestep;
    const float noisy = 1.0F - kH3KeyframeConditionTimestep;
    for (std::size_t element = 0; element < mixed->size(); ++element) {
      (*mixed)[element] =
          clean * keyframe.latent[element] + noisy * augmentation[element];
    }
  }
  return true;
}

}  // namespace gufo::minimax_h3
