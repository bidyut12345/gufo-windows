#include <cmath>
#include <gufo/ext/generated/qwen_image_21_constants.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <stdexcept>

#include "model.hpp"
#include "probe.hpp"

namespace gufo::models::qwen_image_21 {

#if defined(ENGINE_ENABLE_HIP)
class QwenImage21RunnerImpl : public ext::ImageRunner {
public:
  explicit QwenImage21RunnerImpl(std::unique_ptr<Model> model)
      : model_(std::move(model)) {}

  ext::ImageResult Generate(
      const ext::ImageRequest& request,
      const ext::CancellationCheck& is_cancelled) override {
    Request req{
        .prompt = ConditionPrompt(request.prompt, request.background),
        .width = request.width,
        .height = request.height,
        .steps = request.steps,
        .seed = request.seed,
        .background = request.background,
        .loras = request.loras,
        .negative_prompt = request.negative_prompt,
        .guidance_scale = request.guidance_scale,
        .init_image = request.init_image,
        .strength = request.strength,
    };
    req.images.reserve(request.images.size());
    for (const auto& img : request.images) {
      req.images.push_back(Image{img.width, img.height, img.rgba});
    }
    auto result = model_->Generate(req, is_cancelled);
    return ext::ImageResult{
        .image =
            ext::ImageBuffer{
                .width = result.image.width,
                .height = result.image.height,
                .rgba = std::move(result.image.rgba),
            },
        .metrics =
            ext::ImageMetrics{
                .prompt_ms = result.metrics.prompt_ms,
                .denoise_ms = result.metrics.denoise_ms,
                .vae_ms = result.metrics.vae_ms,
                .total_ms = result.metrics.total_ms,
                .resident_weight_bytes = result.metrics.resident_weight_bytes,
                .steps = result.metrics.steps,
                .lora_ms = result.metrics.lora_ms,
                .guidance_scale = result.metrics.guidance_scale,
            },
    };
  }

  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return kCapabilities;
  }

  ext::ImageLoraInfo AddLora(const std::string& name,
                             const std::string& path) override {
    return model_->AddLora(name, path);
  }

  std::vector<ext::ImageLora> ActiveLoras() const override {
    return model_->ActiveLoras();
  }

  bool DeviceLost() const override { return model_->DeviceLost(); }

private:
  std::unique_ptr<Model> model_;
};

std::unique_ptr<ext::ImageRunner> CreateQwenImage21RunnerWithOptions(
    const ext::ImageRunnerOptions& options, std::string* error) {
  (void)error;
  TeaCacheConfig teacache;
  if (const auto* flag =
          ext::FindOption<bool>(options.options, "--teacache")) {
    teacache.enabled = *flag;
  }
  if (const auto* thresh =
          ext::FindOption<double>(options.options, "--teacache-threshold")) {
    if (!std::isfinite(*thresh) || *thresh < 0.0 || *thresh > 1.0) {
      throw std::invalid_argument(
          "--teacache-threshold must be between 0 and 1");
    }
    teacache.threshold = static_cast<float>(*thresh);
    if (teacache.threshold == 0.0F) {
      teacache.enabled = false;
    } else {
      // Explicit threshold tuning allows activating TeaCache on shorter
      // schedules (down to 6 steps) while default keeps 8-step Turbo exact.
      teacache.min_steps = 6;
    }
  }
  auto model = std::make_unique<Model>(options.model_root, teacache);
  return std::make_unique<QwenImage21RunnerImpl>(std::move(model));
}

std::unique_ptr<ext::ImageRunner> CreateQwenImage21Runner(
    const std::string& model_root, std::string* error) {
  return CreateQwenImage21RunnerWithOptions(
      {.model_root = model_root, .options = {}}, error);
}
#endif

}  // namespace gufo::models::qwen_image_21

void qwen_image_21_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen_image_21::kProvider_qwen_image_21);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::qwen_image_21;
  registry.AddImageProvider({
      .id = "qwen-image-21",
      .probe = &ProbeQwenImage21,
      .resolve = &ResolveQwenImage21Artifacts,
      .create = &CreateQwenImage21Runner,
      .create_with_options = &CreateQwenImage21RunnerWithOptions,
  });
#endif
}
