#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gufo/ext/image.hpp>
#include <gufo/ext/sha256.hpp>
#include <numbers>
#include <stdexcept>

#include "src/models/ming_image_02/model.hpp"

namespace gufo::models::ming_image_02 {
namespace {

void CheckImage(const Image& image) {
  if (image.width <= 0 || image.height <= 0 ||
      static_cast<std::uint64_t>(image.width) * image.height >
          core::kMaxImagePixels ||
      image.rgba.size() !=
          static_cast<std::size_t>(image.width) * image.height * 4)
    throw std::invalid_argument("invalid RGBA image dimensions");
}

struct Filter {
  int begin{0};
  std::vector<std::int32_t> weights;
};

std::vector<Filter> LanczosFilters(int input, int output) {
  std::vector<Filter> result(output);
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(scale, 1.0);
  const double support = filter_scale * 3.0;
  for (int dst = 0; dst < output; ++dst) {
    const double center = (dst + 0.5) * scale;
    const int start = std::max(0, static_cast<int>(center - support + 0.5));
    const int end = std::min(input, static_cast<int>(center + support + 0.5));
    auto& f = result[dst];
    f.begin = start;
    std::vector<double> values;
    double sum = 0;
    for (int i = start; i < end; ++i) {
      const double x = (i - center + 0.5) / filter_scale;
      const auto sinc = [](double z) {
        return z == 0 ? 1.0
                      : std::sin(z * std::numbers::pi) / (z * std::numbers::pi);
      };
      const double w = (x >= -3.0 && x < 3.0) ? sinc(x) * sinc(x / 3.0) : 0.0;
      values.push_back(w);
      sum += w;
    }
    for (double value : values)
      f.weights.push_back(static_cast<std::int32_t>(
          value / sum * (1 << 22) + (value < 0 ? -0.5 : 0.5)));
  }
  return result;
}

std::uint64_t HashSeed(std::span<const std::uint8_t> domain, std::uint64_t seed,
                       std::span<const Image> images) {
  crypto::Sha256Hasher hash;
  hash.Update(domain);
  const auto append = [&](std::uint64_t value) {
    std::array<std::uint8_t, 8> bytes{};
    for (int i = 0; i < 8; ++i)
      bytes[i] = static_cast<std::uint8_t>(value >> (8 * i));
    hash.Update(bytes);
  };
  append(seed);
  append(images.size());
  for (const auto& image : images) {
    CheckImage(image);
    append(image.width);
    append(image.height);
    hash.Update(image.rgba);
  }
  const auto digest = hash.Finish();
  std::uint64_t result = 0;
  for (int i = 0; i < 8; ++i)
    result |= static_cast<std::uint64_t>(digest[i]) << (8 * i);
  return result;
}

}  // namespace

std::uint64_t InitialNoiseSeed(std::uint64_t seed,
                               std::span<const Image> images,
                               const Image* init_image) {
  if (init_image) {
    constexpr std::uint8_t domain[] = "Ming-Image-0.2 img2img noise v1";
    return HashSeed(domain, InitialNoiseSeed(seed, images),
                    std::span(init_image, 1));
  }
  if (images.empty())
    return seed;
  constexpr std::uint8_t domain[] = "Ming-Image-0.2 edit noise v1";
  return HashSeed(domain, seed, images);
}

Image ResizeImage(const Image& image, int width, int height) {
  CheckImage(image);
  if (width <= 0 || height <= 0 ||
      static_cast<std::uint64_t>(width) * height > core::kMaxImagePixels)
    throw std::invalid_argument("invalid resize target dimensions");
  if (image.width == width && image.height == height)
    return image;
  Image source = image;
  for (std::size_t i = 0; i < source.rgba.size(); i += 4) {
    const int alpha = source.rgba[i + 3];
    for (int c = 0; c < 3; ++c) {
      const int v = source.rgba[i + c] * alpha + 128;
      source.rgba[i + c] = static_cast<std::uint8_t>((v + (v >> 8)) >> 8);
    }
  }
  Image horizontal{
      width,
      source.height,
      std::vector<std::uint8_t>(static_cast<std::size_t>(width) *
                                source.height * 4)};
  Image output{
      width, height,
      std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height * 4)};
  const auto x_filters = LanczosFilters(source.width, width);
  for (int y = 0; y < source.height; ++y)
    for (int x = 0; x < width; ++x) {
      const auto& f = x_filters[x];
      std::array<double, 4> acc{1 << 21, 1 << 21, 1 << 21, 1 << 21};
      for (std::size_t k = 0; k < f.weights.size(); ++k) {
        const auto* src =
            source.rgba.data() +
            (static_cast<std::size_t>(y) * source.width + f.begin + k) * 4;
        for (int c = 0; c < 4; ++c)
          acc[c] += static_cast<double>(src[c]) * f.weights[k];
      }
      auto* dst =
          horizontal.rgba.data() + (static_cast<std::size_t>(y) * width + x) * 4;
      for (int c = 0; c < 4; ++c)
        dst[c] = static_cast<std::uint8_t>(
            std::clamp(static_cast<int>(acc[c]) >> 22, 0, 255));
    }
  const auto y_filters = LanczosFilters(source.height, height);
  for (int y = 0; y < height; ++y) {
    const auto& f = y_filters[y];
    for (int x = 0; x < width; ++x) {
      std::array<double, 4> acc{1 << 21, 1 << 21, 1 << 21, 1 << 21};
      for (std::size_t k = 0; k < f.weights.size(); ++k) {
        const auto* src =
            horizontal.rgba.data() +
            (static_cast<std::size_t>(f.begin + k) * width + x) * 4;
        for (int c = 0; c < 4; ++c)
          acc[c] += static_cast<double>(src[c]) * f.weights[k];
      }
      auto* dst =
          output.rgba.data() + (static_cast<std::size_t>(y) * width + x) * 4;
      for (int c = 0; c < 4; ++c)
        dst[c] = static_cast<std::uint8_t>(
            std::clamp(static_cast<int>(acc[c]) >> 22, 0, 255));
      if (const int alpha = dst[3]; alpha > 0 && alpha < 255)
        for (int c = 0; c < 3; ++c)
          dst[c] = static_cast<std::uint8_t>(
              std::min(255, (dst[c] * 255 + alpha / 2) / alpha));
    }
  }
  return output;
}

void ValidateRequest(const Request& request) {
  if (request.prompt.size() > (64U << 10U))
    throw std::invalid_argument("image prompt exceeds 64 KiB");
  if (request.width < 32 || request.height < 32 || request.width % 32 ||
      request.height % 32 || request.width > 4096 || request.height > 4096 ||
      static_cast<std::uint64_t>(request.width) * request.height > 4194304)
    throw std::invalid_argument(
        "image size must be multiples of 32, at most 4096 per side and 4 "
        "megapixels");
  if (request.steps != 0 && (request.steps < 2 || request.steps > 100))
    throw std::invalid_argument("image steps must be between 2 and 100");
  if (!request.images.empty())
    throw std::invalid_argument(
        "Ming-Image-0.2-Design image edits with reference images are not yet "
        "enabled");
  if (request.negative_prompt.size() > (64U << 10U))
    throw std::invalid_argument("negative_prompt exceeds 64 KiB");
  if (request.guidance_scale &&
      !(*request.guidance_scale >= 0 && *request.guidance_scale <= 100))
    throw std::invalid_argument("guidance_scale must be from 0 to 100");
  if (!(request.strength >= 0.01 && request.strength <= 1.0))
    throw std::invalid_argument("strength must be from 0.01 to 1");
  if (request.strength < 1.0 && !request.init_image)
    throw std::invalid_argument("strength below 1 requires an input image");
  if (request.init_image)
    CheckImage(*request.init_image);
  if (request.loras.size() > 16)
    throw std::invalid_argument("image requests apply at most 16 LoRAs");
  for (std::size_t i = 0; i < request.loras.size(); ++i) {
    const auto& lora = request.loras[i];
    if (lora.name.empty())
      throw std::invalid_argument("LoRA name must not be empty");
    for (std::size_t j = 0; j < i; ++j)
      if (request.loras[j].name == lora.name)
        throw std::invalid_argument("duplicate LoRA " + lora.name);
    if (!std::isfinite(lora.scale) || std::abs(lora.scale) > 10.0F)
      throw std::invalid_argument(
          "LoRA scale must be finite and at most 10 in magnitude");
  }
}

float ResolveGuidance(const Request& request) {
  return request.guidance_scale ? static_cast<float>(*request.guidance_scale)
                                : 1.0F;
}

std::vector<float> FlowSigmas(int steps, int image_tokens) {
  if (steps < 2 || steps > 100 || image_tokens <= 0)
    throw std::invalid_argument("invalid flow schedule parameters");
  // Match inclusionAI/Ming-Image diffusion/pipeline.py dynamic shift:
  //   if image_seq_len >= 4096: max_seq = image_seq_len, max_shift = 1.35
  //   else: max_seq = 4096, max_shift = 1.15
  //   base_seq = 256, base_shift = 0.5
  const double max_seq =
      image_tokens >= 4096 ? static_cast<double>(image_tokens) : 4096.0;
  const double max_shift = image_tokens >= 4096 ? 1.35 : 1.15;
  constexpr double base_seq = 256.0;
  constexpr double base_shift = 0.5;
  const double slope = (max_shift - base_shift) / (max_seq - base_seq);
  const double intercept = base_shift - slope * base_seq;
  const double mu = static_cast<double>(image_tokens) * slope + intercept;
  const double exp_mu = std::exp(mu);

  // Use `steps` active nonzero points evenly spaced from 1.0 down to 1/steps
  // (matching ComfyUI ModelSamplingFlux simple_scheduler and avoiding a wasted
  // sigma=0.0 final step), followed by terminal 0.0.
  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
    const double shifted =
        (t >= 1.0) ? 1.0 : exp_mu / (exp_mu + (1.0 / t - 1.0));
    sigmas[static_cast<std::size_t>(i)] = static_cast<float>(shifted);
  }
  sigmas[static_cast<std::size_t>(steps)] = 0.0F;
  return sigmas;
}

std::vector<float> StrengthTail(std::vector<float> sigmas, double strength) {
  if (sigmas.size() < 2 || !(strength >= 0.01 && strength <= 1.0))
    throw std::invalid_argument("invalid image-to-image strength");
  if (strength >= 1.0)
    return sigmas;
  const int steps = static_cast<int>(sigmas.size()) - 1;
  const int keep = std::min(steps, static_cast<int>(steps * strength));
  const int start = std::max(steps - keep, 0);
  sigmas.erase(sigmas.begin(), sigmas.begin() + std::min(start, steps - 1));
  return sigmas;
}

int SamplingConfig::ResolveSteps(int requested) const {
  return requested == 0 ? default_steps : requested;
}

std::vector<float> SamplingConfig::DenoiseSigmas(int requested, double strength,
                                                 int image_tokens) const {
  return StrengthTail(FlowSigmas(ResolveSteps(requested), image_tokens),
                      strength);
}

}  // namespace gufo::models::ming_image_02
