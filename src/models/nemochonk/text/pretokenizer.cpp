#include "src/models/nemochonk/text/pretokenizer.hpp"

#include <cstdint>
#include <vector>

#include "src/models/nemochonk/text/unicode.hpp"

namespace gufo::models::nemochonk::text {
namespace {

namespace uc = unicode;

struct Scanner {
  std::string_view s;
  std::vector<std::uint32_t> run;
  std::vector<std::uint32_t> digit_pos;

  [[nodiscard]] bool More(std::size_t p) const { return p < s.size(); }
  [[nodiscard]] uc::Decoded At(std::size_t p) const {
    return uc::DecodeUtf8(s, p);
  }

  static bool IsLetter(std::uint8_t code) {
    const auto c = uc::CategoryOf(code);
    return c >= uc::kLu && c <= uc::kLl;
  }
  static bool IsMark(std::uint8_t code) {
    return uc::CategoryOf(code) == uc::kMark;
  }
  static bool IsNumber(std::uint8_t code) {
    return uc::CategoryOf(code) == uc::kNumber;
  }
  static bool IsNewline(char32_t cp) { return cp == '\r' || cp == '\n'; }

  // (?=[\p{L}\p{M}])([^a-z])
  static bool IsFirst(char32_t cp, std::uint8_t code) {
    return (IsLetter(code) || IsMark(code)) && !(cp >= U'a' && cp <= U'z');
  }
  // (?=[\p{L}\p{M}])([^A-Z])
  static bool IsSecond(char32_t cp, std::uint8_t code) {
    return (IsLetter(code) || IsMark(code)) && !(cp >= U'A' && cp <= U'Z');
  }

  // First* Second+
  [[nodiscard]] std::size_t Body1(std::size_t j) {
    run.clear();
    std::size_t p = j;
    while (More(p)) {
      const auto d = At(p);
      if (!IsFirst(d.cp, uc::Lookup(d.cp)))
        break;
      run.push_back(static_cast<std::uint32_t>(p));
      p += d.len;
    }
    run.push_back(static_cast<std::uint32_t>(p));
    for (std::size_t k = run.size(); k-- > 0;) {
      std::size_t q = run[k];
      if (!More(q))
        continue;
      const auto dq = At(q);
      if (!IsSecond(dq.cp, uc::Lookup(dq.cp)))
        continue;
      while (More(q)) {
        const auto d = At(q);
        if (!IsSecond(d.cp, uc::Lookup(d.cp)))
          break;
        q += d.len;
      }
      return q;
    }
    return std::string_view::npos;
  }

  // First+ Second*
  [[nodiscard]] std::size_t Body2(std::size_t j) const {
    std::size_t p = j;
    while (More(p)) {
      const auto d = At(p);
      if (!IsFirst(d.cp, uc::Lookup(d.cp)))
        break;
      p += d.len;
    }
    if (p == j)
      return std::string_view::npos;
    while (More(p)) {
      const auto d = At(p);
      if (!IsSecond(d.cp, uc::Lookup(d.cp)))
        break;
      p += d.len;
    }
    return p;
  }

  [[nodiscard]] std::size_t Word(std::size_t i) {
    const auto d = At(i);
    const auto code = uc::Lookup(d.cp);
    const bool can_prefix =
        !IsNewline(d.cp) && !IsLetter(code) && !IsNumber(code);
    if (can_prefix) {
      const auto e = Body1(i + d.len);
      if (e != std::string_view::npos)
        return e;
    }
    auto e = Body1(i);
    if (e != std::string_view::npos)
      return e;
    if (can_prefix) {
      e = Body2(i + d.len);
      if (e != std::string_view::npos)
        return e;
    }
    return Body2(i);
  }

  std::size_t EmitNext(
      std::size_t i,
      std::vector<std::pair<std::uint32_t, std::uint32_t>>* out) {
    const auto d = At(i);
    const auto code = uc::Lookup(d.cp);
    // 1 and 2: words.
    if (!IsNumber(code)) {
      const auto e = Word(i);
      if (e != std::string_view::npos) {
        out->emplace_back(static_cast<std::uint32_t>(i),
                          static_cast<std::uint32_t>(e));
        return e;
      }
    }
    // 3 and 4: right-aligned 3-digit groups: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
    if (IsNumber(code)) {
      digit_pos.clear();
      std::size_t p = i;
      while (More(p)) {
        const auto x = At(p);
        if (!IsNumber(uc::Lookup(x.cp)))
          break;
        digit_pos.push_back(static_cast<std::uint32_t>(p));
        p += x.len;
      }
      const std::size_t count = digit_pos.size();
      digit_pos.push_back(static_cast<std::uint32_t>(p));
      const std::size_t first = ((count - 1) % 3) + 1;
      out->emplace_back(digit_pos[0], digit_pos[first]);
      for (std::size_t idx = first; idx < count; idx += 3) {
        out->emplace_back(digit_pos[idx], digit_pos[idx + 3]);
      }
      return p;
    }
    // 5: ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    {
      std::size_t p = i + (d.cp == ' ' ? 1 : 0);
      const std::size_t start = p;
      while (More(p)) {
        const auto x = At(p);
        const auto c = uc::Lookup(x.cp);
        if (uc::IsSpaceCode(c) || IsLetter(c) || IsNumber(c))
          break;
        p += x.len;
      }
      if (p > start) {
        while (More(p) && (s[p] == '\r' || s[p] == '\n' || s[p] == '/'))
          ++p;
        out->emplace_back(static_cast<std::uint32_t>(i),
                          static_cast<std::uint32_t>(p));
        return p;
      }
    }
    // 6, 7, 8: whitespace.
    std::size_t p = i;
    std::size_t last_start = i;
    std::size_t after_last_newline = std::string_view::npos;
    while (More(p)) {
      const auto x = At(p);
      if (!uc::IsSpaceCode(uc::Lookup(x.cp)))
        break;
      last_start = p;
      p += x.len;
      if (IsNewline(x.cp))
        after_last_newline = p;
    }
    std::size_t e = p;
    if (after_last_newline != std::string_view::npos) {
      e = after_last_newline;
    } else if (!More(p)) {
      e = p;
    } else if (last_start > i) {
      e = last_start;
    } else if (p == i) {
      e = i + d.len;
    }
    out->emplace_back(static_cast<std::uint32_t>(i),
                      static_cast<std::uint32_t>(e));
    return e;
  }
};

}  // namespace

void SplitPieces(std::string_view text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* out) {
  Scanner sc{text, {}, {}};
  sc.run.reserve(32);
  sc.digit_pos.reserve(32);
  std::size_t i = 0;
  while (i < text.size()) {
    i = sc.EmitNext(i, out);
  }
}

}  // namespace gufo::models::nemochonk::text
