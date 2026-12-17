#include <gufo/ext/registry.hpp>
#include <gufo/ext/tts.hpp>
#include <string>
#include <string_view>

#include "config.hpp"

namespace gufo::models::ace_music_v1_flash {

bool ProbeAceMusicV1Flash(std::string_view model_root) {
  return LooksLikeAceMusicV1Flash(std::string(model_root));
}

bool ResolveAceMusicV1FlashArtifacts(std::string_view model_root,
                                     std::string* error) {
  const auto config = LoadModelConfigFromPath(std::string(model_root));
  if (!config.has_value()) {
    if (error != nullptr) {
      *error =
          "cannot load lm/dit/decoder configs from " + std::string(model_root);
    }
    return false;
  }
  if (!IsSupportedModelConfig(*config)) {
    if (error != nullptr) {
      *error =
          "unsupported ACE-Music-V1-Flash model in " + std::string(model_root);
    }
    return false;
  }
  return true;
}

}  // namespace gufo::models::ace_music_v1_flash

void ace_music_v1_flash_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::ace_music_v1_flash;
  registry.AddTtsProvider({
      .id = "ace-music-v1-flash",
      .probe = &ProbeAceMusicV1Flash,
      .resolve = &ResolveAceMusicV1FlashArtifacts,
      .create = nullptr,
  });
}
