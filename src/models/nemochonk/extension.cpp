#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/nemochonk/tool_calls.hpp"

void nemochonk_register(gufo::ext::Registry&) {
  gufo::ext::RegisterToolDialect(gufo::models::nemochonk::MakeToolDialect());
}
