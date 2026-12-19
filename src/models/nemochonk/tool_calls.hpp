#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/core/json_constraint.hpp"

namespace gufo::models::nemochonk {

inline constexpr std::string_view kToolDialectId = "nemochonk";
inline constexpr std::string_view kStreamCallOpen = "<[TOOL_CALLS]>";
inline constexpr std::string_view kArgsDelimiter = "[ARGS]";

/// Returns the JsonConstraint ToolSyntax for Mistral v15 / NemoChonk native
/// tool calls (`<[TOOL_CALLS]>name[ARGS]{...}`).
[[nodiscard]] sampling::JsonConstraint::ToolSyntax ToolGrammarSyntax();

/// Scans NemoChonk native tool calls from streamed or complete model output.
void ScanToolCalls(std::string_view text,
                   std::span<const std::string_view> markers,
                   std::vector<ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial);

/// Builds the ext::ToolDialect descriptor registered for NemoChonk runners.
[[nodiscard]] ext::ToolDialect MakeToolDialect();

}  // namespace gufo::models::nemochonk
