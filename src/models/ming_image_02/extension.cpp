#include <filesystem>
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>
#include <string>
#include <string_view>

#include "probe.hpp"
#include "weights.hpp"

namespace gufo::models::ming_image_02 {

bool ProbeMingImage02(std::string_view model_root) {
  try {
    const auto root = std::filesystem::path(model_root);
    const auto dit_cfg = root / "transformer/config.json";
    if (std::filesystem::exists(dit_cfg)) {
      const auto cfg = ReadJson(dit_cfg);
      if (cfg.member_str("_class_name") == "DiffusionTransformer" &&
          cfg.find("dim") && cfg.find("dim")->as_double() == 3840.0 &&
          cfg.find("n_layers") && cfg.find("n_layers")->as_double() == 30.0) {
        return true;
      }
    }
    const auto root_cfg = root / "config.json";
    if (std::filesystem::exists(root_cfg)) {
      const auto cfg = ReadJson(root_cfg);
      if (cfg.member_str("model_type") == "bailingmm_moe_v2_lite") {
        return true;
      }
    }
    return false;
  } catch (...) {
    return false;
  }
}

bool ResolveMingImage02Artifacts(std::string_view model_root,
                                 std::string* error) {
  try {
    const auto root = std::filesystem::path(model_root);
    if (!ProbeMingImage02(model_root)) {
      if (error != nullptr)
        *error = "not a Ming-Image-0.2-Design directory: " + root.string();
      return false;
    }
    if (!std::filesystem::exists(root / "vae/config.json")) {
      if (error != nullptr)
        *error = "missing vae/config.json in " + root.string();
      return false;
    }
    if (!std::filesystem::exists(root / "mllm/tokenizer.json") &&
        !std::filesystem::exists(root / "tokenizer.json")) {
      if (error != nullptr)
        *error = "missing mllm/tokenizer.json in " + root.string();
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return false;
  }
}

}  // namespace gufo::models::ming_image_02

void ming_image_02_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::ming_image_02;
  registry.AddImageProvider({
      .id = "ming-image-02",
      .probe = &ProbeMingImage02,
      .resolve = &ResolveMingImage02Artifacts,
      .create = nullptr,
  });
}
