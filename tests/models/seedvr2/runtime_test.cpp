#include <cassert>
#include <filesystem>
#include <iostream>
#include <string>

#include "src/models/seedvr2/generation.hpp"
#include "src/models/seedvr2/probe.hpp"
#include "src/models/seedvr2/weights.hpp"

int main() {
  using namespace gufo::models::seedvr2;

  assert(!ProbeSeedVr2("nonexistent_seedvr2_dir"));

  auto p2 = ResolvePreset("2x");
  assert(p2.has_value());
  assert(p2->preset == "2x");
  assert(p2->evaluations == 1);

  auto p3 = ResolvePreset("3x");
  assert(p3.has_value());
  assert(p3->preset == "3x");

  auto dur = ResolveDuration("5");
  assert(dur.has_value());
  assert(*dur == 120);

  std::string err;
  assert(ValidateParameters(*p2, &err));

  const auto json = ParametersJson(*p3, 42, "abc");
  assert(json.find("\"3x\"") != std::string::npos);

  const std::filesystem::path weights_dir("C:/AI/gufo-upscaler-seedvr");
  if (ProbeSeedVr2(weights_dir.string())) {
    std::string inv_err;
    auto inv = gufo::seedvr2::ModelInventory::Inspect(weights_dir.string(),
                                                      "3b", &inv_err);
    if (inv.has_value()) {
      assert(inv->config().variant == gufo::seedvr2::Variant::k3B);
      assert(inv->gguf() != nullptr);
      assert(!inv->vae_tensors().empty());
      std::cout << "Verified live SeedVR2 3B GGUF + VAE inventory\n";
    } else {
      std::cout << "SeedVR2 weights present but incomplete (" << inv_err
                << ")\n";
    }
  }

  std::cout << "seedvr2_runtime_test passed\n";
  return 0;
}
