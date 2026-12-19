#include "src/models/nemochonk/tool_calls.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <string>

#include "src/models/nemochonk/text/json.hpp"

namespace gufo::models::nemochonk {
namespace {

enum class ScanStatus { kOk, kIncomplete, kMalformed };

[[nodiscard]] bool IsJsonWhitespace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

void SkipJsonWhitespace(std::string_view text, std::size_t* pos) noexcept {
  while (*pos < text.size() && IsJsonWhitespace(text[*pos])) {
    ++(*pos);
  }
}

[[nodiscard]] bool IsHexDigit(char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
         (c >= 'A' && c <= 'F');
}

[[nodiscard]] int HexValue(char c) noexcept {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return 10 + (c - 'a');
  return 10 + (c - 'A');
}

[[nodiscard]] std::uint16_t ParseHex4(std::string_view hex) noexcept {
  std::uint16_t value = 0;
  for (int k = 0; k < 4; ++k) {
    value = static_cast<std::uint16_t>((value << 4) | HexValue(hex[k]));
  }
  return value;
}

[[nodiscard]] bool IsValidEscape(char e) noexcept {
  switch (e) {
    case '"':
    case '\\':
    case '/':
    case 'b':
    case 'f':
    case 'n':
    case 'r':
    case 't':
    case 'u':
      return true;
    default:
      return false;
  }
}

[[nodiscard]] ScanStatus ExpectLiteral(std::string_view text, std::size_t* pos,
                                       std::string_view literal) noexcept {
  const std::size_t avail = text.size() - *pos;
  if (avail >= literal.size()) {
    if (text.compare(*pos, literal.size(), literal) != 0)
      return ScanStatus::kMalformed;
    *pos += literal.size();
    return ScanStatus::kOk;
  }
  return text.compare(*pos, avail, literal.substr(0, avail)) == 0
             ? ScanStatus::kIncomplete
             : ScanStatus::kMalformed;
}

[[nodiscard]] ScanStatus SkipString(std::string_view text,
                                    std::size_t* pos) noexcept {
  if (*pos >= text.size() || text[*pos] != '"')
    return ScanStatus::kMalformed;
  std::size_t i = *pos + 1;
  while (i < text.size()) {
    const char c = text[i];
    if (c == '"') {
      *pos = i + 1;
      return ScanStatus::kOk;
    }
    if (static_cast<unsigned char>(c) < 0x20)
      return ScanStatus::kMalformed;
    if (c != '\\') {
      ++i;
      continue;
    }
    if (i + 1 >= text.size())
      return ScanStatus::kIncomplete;
    const char esc = text[i + 1];
    if (!IsValidEscape(esc))
      return ScanStatus::kMalformed;
    if (esc == 'u') {
      if (i + 6 > text.size()) {
        for (std::size_t k = i + 2; k < text.size(); ++k) {
          if (!IsHexDigit(text[k]))
            return ScanStatus::kMalformed;
        }
        return ScanStatus::kIncomplete;
      }
      for (std::size_t k = i + 2; k < i + 6; ++k) {
        if (!IsHexDigit(text[k]))
          return ScanStatus::kMalformed;
      }
      i += 6;
    } else {
      i += 2;
    }
  }
  return ScanStatus::kIncomplete;
}

[[nodiscard]] ScanStatus SkipValue(std::string_view text, std::size_t* pos,
                                   int depth = 0) noexcept;

// NOLINTNEXTLINE(misc-no-recursion)
[[nodiscard]] ScanStatus SkipContainer(std::string_view text, std::size_t* pos,
                                       char close, int depth) noexcept {
  if (depth > 128)
    return ScanStatus::kMalformed;
  const char open = text[*pos];
  std::size_t i = *pos + 1;
  bool first = true;
  for (;;) {
    SkipJsonWhitespace(text, &i);
    if (i >= text.size())
      return ScanStatus::kIncomplete;
    if (text[i] == close) {
      *pos = i + 1;
      return ScanStatus::kOk;
    }
    if (!first) {
      if (text[i] != ',')
        return ScanStatus::kMalformed;
      ++i;
      SkipJsonWhitespace(text, &i);
      if (i >= text.size())
        return ScanStatus::kIncomplete;
    }
    first = false;
    if (open == '{') {
      if (text[i] != '"')
        return ScanStatus::kMalformed;
      if (const auto status = SkipString(text, &i); status != ScanStatus::kOk)
        return status;
      SkipJsonWhitespace(text, &i);
      if (i >= text.size())
        return ScanStatus::kIncomplete;
      if (text[i] != ':')
        return ScanStatus::kMalformed;
      ++i;
      SkipJsonWhitespace(text, &i);
      if (i >= text.size())
        return ScanStatus::kIncomplete;
    }
    if (const auto status = SkipValue(text, &i, depth + 1);
        status != ScanStatus::kOk) {
      return status;
    }
  }
}

// NOLINTNEXTLINE(misc-no-recursion)
[[nodiscard]] ScanStatus SkipValue(std::string_view text, std::size_t* pos,
                                   int depth) noexcept {
  if (*pos >= text.size())
    return ScanStatus::kIncomplete;
  const char c = text[*pos];
  if (c == '"')
    return SkipString(text, pos);
  if (c == '{')
    return SkipContainer(text, pos, '}', depth);
  if (c == '[')
    return SkipContainer(text, pos, ']', depth);
  for (const std::string_view lit :
       {std::string_view("true"), std::string_view("false"),
        std::string_view("null")}) {
    if (c == lit[0])
      return ExpectLiteral(text, pos, lit);
  }
  if (c != '-' && (c < '0' || c > '9'))
    return ScanStatus::kMalformed;
  std::size_t i = *pos;
  while (i < text.size() &&
         (text[i] == '-' || text[i] == '+' || text[i] == '.' ||
          text[i] == 'e' || text[i] == 'E' ||
          (text[i] >= '0' && text[i] <= '9'))) {
    ++i;
  }
  if (i >= text.size())
    return ScanStatus::kIncomplete;
  *pos = i;
  return ScanStatus::kOk;
}

[[nodiscard]] bool IsPartialUnicodePrefix(std::string_view rest) noexcept {
  if (rest.empty())
    return true;
  if (rest[0] != '\\')
    return false;
  if (rest.size() == 1)
    return true;
  if (rest[1] != 'u')
    return false;
  for (std::size_t k = 2; k < std::min<std::size_t>(rest.size(), 6); ++k) {
    if (!IsHexDigit(rest[k]))
      return false;
  }
  return rest.size() < 6;
}

// Decodes a possibly truncated JSON string body into UTF-8, holding back an
// incomplete trailing escape or unpaired high surrogate awaiting its low half.
[[nodiscard]] std::string DecodePartialString(std::string_view body) {
  std::string out;
  for (std::size_t i = 0; i < body.size();) {
    const char c = body[i];
    if (c != '\\') {
      out.push_back(c);
      ++i;
      continue;
    }
    if (i + 1 >= body.size())
      break;
    const char esc = body[i + 1];
    if (!IsValidEscape(esc))
      break;
    if (esc == 'u') {
      if (i + 6 > body.size())
        break;
      bool valid_hex = true;
      for (std::size_t k = i + 2; k < i + 6; ++k) {
        if (!IsHexDigit(body[k])) {
          valid_hex = false;
          break;
        }
      }
      if (!valid_hex)
        break;
      const std::uint16_t cp = ParseHex4(body.substr(i + 2, 4));
      if (cp >= 0xD800 && cp <= 0xDBFF) {
        const std::string_view rest = body.substr(i + 6);
        if (IsPartialUnicodePrefix(rest))
          break;
        if (rest.size() >= 6 && rest[0] == '\\' && rest[1] == 'u') {
          text::json::Value v;
          if (text::json::Parse("\"" + std::string(body.substr(i, 12)) + "\"",
                                &v) &&
              v.IsString()) {
            out += v.str();
            i += 12;
            continue;
          }
        }
        break;
      }
      text::json::Value v;
      if (text::json::Parse("\"" + std::string(body.substr(i, 6)) + "\"", &v) &&
          v.IsString()) {
        out += v.str();
      }
      i += 6;
      continue;
    }
    switch (esc) {
      case 'n':
        out.push_back('\n');
        break;
      case 't':
        out.push_back('\t');
        break;
      case 'r':
        out.push_back('\r');
        break;
      case 'b':
        out.push_back('\b');
        break;
      case 'f':
        out.push_back('\f');
        break;
      default:
        out.push_back(esc);
        break;
    }
    i += 2;
  }
  return out;
}

[[nodiscard]] bool IsForbiddenNameChar(char c) noexcept {
  const auto uc = static_cast<unsigned char>(c);
  return uc < 0x20 || c == '<' || c == '[' || c == '"';
}

// Finds the earliest marker occurrence in `text` at or after `cursor`.
[[nodiscard]] std::pair<std::size_t, std::size_t> FindNextMarker(
    std::string_view text, std::size_t cursor,
    std::span<const std::string_view> markers) noexcept {
  static constexpr std::array<std::string_view, 1> kDefaultMarkers{
      kStreamCallOpen};
  const auto active =
      markers.empty() ? std::span<const std::string_view>(kDefaultMarkers)
                      : markers;
  std::size_t best_pos = std::string_view::npos;
  std::size_t best_len = 0;
  for (const auto marker : active) {
    if (marker.empty())
      continue;
    const auto found = text.find(marker, cursor);
    if (found != std::string_view::npos &&
        (best_pos == std::string_view::npos || found < best_pos)) {
      best_pos = found;
      best_len = marker.size();
    }
  }
  return {best_pos, best_len};
}

[[nodiscard]] ScanStatus ParseCall(std::string_view text,
                                   std::size_t marker_pos,
                                   std::size_t marker_len, bool partial,
                                   ext::ScannedToolCall* call,
                                   std::size_t* end_pos) {
  std::size_t i = marker_pos + marker_len;
  const std::size_t name_begin = i;
  bool saw_args = false;
  while (i < text.size()) {
    const std::size_t avail = text.size() - i;
    if (avail >= kArgsDelimiter.size()) {
      if (text.compare(i, kArgsDelimiter.size(), kArgsDelimiter) == 0) {
        call->name = std::string(text.substr(name_begin, i - name_begin));
        i += kArgsDelimiter.size();
        saw_args = true;
        break;
      }
    } else if (kArgsDelimiter.starts_with(text.substr(i))) {
      return ScanStatus::kIncomplete;
    }
    if (IsForbiddenNameChar(text[i]))
      return ScanStatus::kMalformed;
    ++i;
  }
  if (!saw_args)
    return ScanStatus::kIncomplete;
  if (call->name.empty())
    return ScanStatus::kMalformed;

  SkipJsonWhitespace(text, &i);
  if (i >= text.size())
    return ScanStatus::kIncomplete;
  if (text[i] != '{')
    return ScanStatus::kMalformed;
  ++i;

  bool first = true;
  for (;;) {
    SkipJsonWhitespace(text, &i);
    if (i >= text.size())
      return ScanStatus::kIncomplete;
    if (text[i] == '}') {
      ++i;
      break;
    }
    if (!first) {
      if (text[i] != ',')
        return ScanStatus::kMalformed;
      ++i;
      SkipJsonWhitespace(text, &i);
      if (i >= text.size())
        return ScanStatus::kIncomplete;
    }
    first = false;

    if (text[i] != '"')
      return ScanStatus::kMalformed;
    const std::size_t key_begin = i;
    if (const auto status = SkipString(text, &i); status != ScanStatus::kOk)
      return status;
    text::json::Value key;
    if (!text::json::Parse(text.substr(key_begin, i - key_begin), &key) ||
        !key.IsString()) {
      return ScanStatus::kMalformed;
    }

    SkipJsonWhitespace(text, &i);
    if (i >= text.size())
      return ScanStatus::kIncomplete;
    if (text[i] != ':')
      return ScanStatus::kMalformed;
    ++i;
    SkipJsonWhitespace(text, &i);
    if (i >= text.size())
      return ScanStatus::kIncomplete;

    const std::size_t v_begin = i;
    const auto status = SkipValue(text, &i);
    if (status == ScanStatus::kMalformed)
      return ScanStatus::kMalformed;
    if (status == ScanStatus::kIncomplete) {
      if (partial && text[v_begin] == '"') {
        call->unfinished = ext::ScannedToolArgument{
            .name = key.str(),
            .value = DecodePartialString(text.substr(v_begin + 1)),
            .is_string = true,
        };
      }
      return ScanStatus::kIncomplete;
    }

    const std::string_view raw = text.substr(v_begin, i - v_begin);
    ext::ScannedToolArgument arg;
    arg.name = key.str();
    if (text[v_begin] == '"') {
      text::json::Value parsed;
      if (!text::json::Parse(raw, &parsed) || !parsed.IsString())
        return ScanStatus::kMalformed;
      arg.value = parsed.str();
      arg.is_string = true;
    } else {
      text::json::Value parsed;
      if (!text::json::Parse(raw, &parsed))
        return ScanStatus::kMalformed;
      arg.value = std::string(raw);
      arg.is_string = false;
    }

    const auto existing = std::ranges::find(
        call->arguments, arg.name, &ext::ScannedToolArgument::name);
    if (existing == call->arguments.end()) {
      call->arguments.push_back(std::move(arg));
    } else if (existing->value != arg.value ||
               existing->is_string != arg.is_string) {
      return ScanStatus::kMalformed;
    }
  }

  *end_pos = i;
  call->valid = true;
  call->complete = true;
  return ScanStatus::kOk;
}

}  // namespace

sampling::JsonConstraint::ToolSyntax ToolGrammarSyntax() {
  sampling::JsonConstraint::ToolSyntax syntax;
  syntax.open = std::string(kStreamCallOpen);
  syntax.name_suffix = std::string(kArgsDelimiter);
  syntax.name_delimiters = "[<\"";
  syntax.reasoning_header = true;
  return syntax;
}

void ScanToolCalls(std::string_view text,
                   std::span<const std::string_view> markers,
                   std::vector<ext::ScannedToolCall>* calls,
                   std::vector<std::pair<std::size_t, std::size_t>>* spans,
                   bool partial) {
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    const auto [marker_pos, marker_len] = FindNextMarker(text, cursor, markers);
    if (marker_pos == std::string_view::npos)
      break;
    ext::ScannedToolCall call;
    std::size_t end_pos = 0;
    const auto status =
        ParseCall(text, marker_pos, marker_len, partial, &call, &end_pos);
    if (status == ScanStatus::kOk) {
      if (calls != nullptr)
        calls->push_back(std::move(call));
      if (spans != nullptr)
        spans->emplace_back(marker_pos, end_pos);
      cursor = end_pos;
    } else if (status == ScanStatus::kIncomplete) {
      if (partial && !call.name.empty() && calls != nullptr) {
        call.valid = true;
        call.complete = false;
        calls->push_back(std::move(call));
      }
      return;
    } else {
      cursor = marker_pos + marker_len;
    }
  }
}

ext::ToolDialect MakeToolDialect() {
  return {
      .markers = {kStreamCallOpen},
      .reasoning_markers = {kStreamCallOpen},
      .closers = {},
      .scan_tool_calls = &ScanToolCalls,
      .id = std::string(kToolDialectId),
      .syntax = ToolGrammarSyntax(),
  };
}

}  // namespace gufo::models::nemochonk
