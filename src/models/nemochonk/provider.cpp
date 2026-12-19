#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/nemochonk/probe.hpp"
#include "src/models/nemochonk/runner.hpp"

void nemochonk_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk::kProvider_nemochonk);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &gufo::models::nemochonk::ProbeNemoChonk,
      .probe_gguf = &gufo::models::nemochonk::ProbeNemoChonkGguf,
      .create = &gufo::models::nemochonk::CreateNemoChonkTextRunner,
      .accepts_unsized_tensors = true,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 3,
                                .min_draft_tokens = 1,
                                .draft_policy = {},
                                .draft_policies = {}}},
  });
#endif
}
