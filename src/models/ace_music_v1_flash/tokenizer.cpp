#include "tokenizer.hpp"

#include <unicode/normalizer2.h>
#include <unicode/stringpiece.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <cstddef>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace gufo::models::ace_music_v1_flash {
namespace {

namespace json = gufo::json;
constexpr char kPairSep = '\0';

struct Codepoint {
  std::uint32_t value = 0;
  std::size_t begin = 0;
  std::size_t end = 0;
};

void SetError(std::string* err, std::string msg) {
  if (err != nullptr)
    *err = std::move(msg);
}

std::string AppendCodepoint(std::uint32_t cp) {
  std::string out;
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
  return out;
}

bool DecodeUtf8(std::string_view text, std::vector<Codepoint>* out,
                std::string* err) {
  out->clear();
  for (std::size_t i = 0; i < text.size();) {
    const std::size_t begin = i;
    const auto c0 = static_cast<unsigned char>(text[i++]);
    std::uint32_t cp = 0;
    std::size_t cont = 0;
    if (c0 <= 0x7FU) {
      cp = c0;
    } else if (c0 >= 0xC2U && c0 <= 0xDFU) {
      cp = c0 & 0x1FU;
      cont = 1;
    } else if (c0 >= 0xE0U && c0 <= 0xEFU) {
      cp = c0 & 0x0FU;
      cont = 2;
    } else if (c0 >= 0xF0U && c0 <= 0xF4U) {
      cp = c0 & 0x07U;
      cont = 3;
    } else {
      SetError(err, "invalid UTF-8 lead byte");
      return false;
    }
    if (cont > text.size() - i) {
      SetError(err, "truncated UTF-8 sequence");
      return false;
    }
    for (std::size_t k = 0; k < cont; ++k) {
      const auto ck = static_cast<unsigned char>(text[i++]);
      if ((ck & 0xC0U) != 0x80U) {
        SetError(err, "invalid UTF-8 continuation byte");
        return false;
      }
      cp = (cp << 6U) | (ck & 0x3FU);
    }
    if ((cont == 1 && cp < 0x80U) ||
        (cont == 2 && (cp < 0x800U || (cp >= 0xD800U && cp <= 0xDFFFU))) ||
        (cont == 3 && (cp < 0x10000U || cp > 0x10FFFFU))) {
      SetError(err, "invalid Unicode scalar value");
      return false;
    }
    out->push_back({cp, begin, i});
  }
  return true;
}

bool IsLetter(std::uint32_t cp, bool allow_marks) {
  const std::int8_t cat = u_charType(static_cast<UChar32>(cp));
  if (cat == U_UPPERCASE_LETTER || cat == U_LOWERCASE_LETTER ||
      cat == U_TITLECASE_LETTER || cat == U_MODIFIER_LETTER ||
      cat == U_OTHER_LETTER) {
    return true;
  }
  if (allow_marks) {
    return cat == U_NON_SPACING_MARK || cat == U_COMBINING_SPACING_MARK ||
           cat == U_ENCLOSING_MARK;
  }
  return false;
}

bool IsMark(std::uint32_t cp) {
  const std::int8_t cat = u_charType(static_cast<UChar32>(cp));
  return cat == U_NON_SPACING_MARK || cat == U_COMBINING_SPACING_MARK ||
         cat == U_ENCLOSING_MARK;
}

bool IsNumber(std::uint32_t cp) {
  const std::int8_t cat = u_charType(static_cast<UChar32>(cp));
  return cat == U_DECIMAL_DIGIT_NUMBER || cat == U_LETTER_NUMBER ||
         cat == U_OTHER_NUMBER;
}

bool IsSpace(std::uint32_t cp) {
  return u_isUWhiteSpace(static_cast<UChar32>(cp)) != 0 ||
         (cp >= 0x1CU && cp <= 0x1FU);
}

std::size_t ContractionLen(const std::vector<Codepoint>& pts, std::size_t idx) {
  static constexpr std::array<std::string_view, 7> kContractions = {
      "'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
  if (pts[idx].value != '\'')
    return 0;
  for (std::string_view cand : kContractions) {
    if (cand.size() > pts.size() - idx)
      continue;
    bool ok = true;
    for (std::size_t off = 1; off < cand.size(); ++off) {
      std::uint32_t got = pts[idx + off].value;
      if (got >= 'A' && got <= 'Z')
        got += 'a' - 'A';
      if (got != static_cast<unsigned char>(cand[off])) {
        ok = false;
        break;
      }
    }
    if (ok)
      return cand.size();
  }
  return 0;
}

std::string SlicePts(std::string_view text, const std::vector<Codepoint>& pts,
                     std::size_t begin, std::size_t end) {
  return std::string(
      text.substr(pts[begin].begin, pts[end - 1].end - pts[begin].begin));
}

bool NormalizeNfc(std::string_view input, std::string* output,
                  std::string* err) {
  UErrorCode status = U_ZERO_ERROR;
  const icu::Normalizer2* norm = icu::Normalizer2::getNFCInstance(status);
  if (U_FAILURE(status) || norm == nullptr) {
    SetError(err, "ICU NFC normalizer unavailable");
    return false;
  }
  const icu::UnicodeString src = icu::UnicodeString::fromUTF8(
      icu::StringPiece(input.data(), static_cast<std::int32_t>(input.size())));
  icu::UnicodeString dst;
  norm->normalize(src, dst, status);
  if (U_FAILURE(status)) {
    SetError(err, "failed NFC normalization");
    return false;
  }
  output->clear();
  dst.toUTF8String(*output);
  return true;
}

bool PretokenizeQwen35(std::string_view input, bool allow_marks,
                       std::vector<std::string>* pieces, std::string* err) {
  std::string text;
  if (!NormalizeNfc(input, &text, err))
    return false;
  std::vector<Codepoint> pts;
  if (!DecodeUtf8(text, &pts, err))
    return false;
  pieces->clear();

  // Matches both Qwen3.5 regex variants:
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
  // ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  auto is_lm_or_mark = [&](std::uint32_t cp) { return IsLetter(cp, true); };
  auto is_word_body = [&](std::uint32_t cp) {
    return IsLetter(cp, allow_marks);
  };
  auto is_punct = [&](std::uint32_t cp) {
    return !IsSpace(cp) && !is_word_body(cp) && !IsNumber(cp) &&
           (!allow_marks || !IsMark(cp));
  };

  std::size_t i = 0;
  while (i < pts.size()) {
    if (const std::size_t clen = ContractionLen(pts, i); clen != 0) {
      pieces->push_back(SlicePts(text, pts, i, i + clen));
      i += clen;
      continue;
    }

    const std::uint32_t v = pts[i].value;
    std::optional<std::size_t> word_start;
    if (is_word_body(v)) {
      word_start = i;
    } else if (v != '\r' && v != '\n' && !is_lm_or_mark(v) && !IsNumber(v) &&
               i + 1 < pts.size() && is_word_body(pts[i + 1].value)) {
      word_start = i + 1;
    } else if (!allow_marks && v != '\r' && v != '\n' && !IsNumber(v) &&
               i + 1 < pts.size() && is_word_body(pts[i + 1].value)) {
      // LM variant allows non-\p{L} prefix such as a preceding \p{M} before
      // \p{L}+.
      word_start = i + 1;
    }
    if (word_start.has_value()) {
      std::size_t stop = *word_start;
      while (stop < pts.size() && is_word_body(pts[stop].value))
        ++stop;
      pieces->push_back(SlicePts(text, pts, i, stop));
      i = stop;
      continue;
    }

    if (IsNumber(v)) {
      // Qwen3.5 splits each \p{N} character individually.
      pieces->push_back(SlicePts(text, pts, i, i + 1));
      ++i;
      continue;
    }

    const std::size_t p_start =
        i +
        (v == ' ' && i + 1 < pts.size() && is_punct(pts[i + 1].value) ? 1 : 0);
    std::size_t stop = p_start;
    while (stop < pts.size() && is_punct(pts[stop].value))
      ++stop;
    if (stop > p_start) {
      while (stop < pts.size() &&
             (pts[stop].value == '\r' || pts[stop].value == '\n')) {
        ++stop;
      }
      pieces->push_back(SlicePts(text, pts, i, stop));
      i = stop;
      continue;
    }

    if (IsSpace(v)) {
      std::size_t ws_end = i + 1;
      while (ws_end < pts.size() && IsSpace(pts[ws_end].value))
        ++ws_end;
      std::optional<std::size_t> nl_end;
      for (std::size_t c = i; c < ws_end; ++c) {
        if (pts[c].value == '\r' || pts[c].value == '\n')
          nl_end = c + 1;
      }
      std::size_t end = 0;
      if (nl_end.has_value()) {
        end = *nl_end;
      } else if (ws_end == pts.size()) {
        end = ws_end;
      } else if (ws_end - i > 1) {
        end = ws_end - 1;
      } else {
        end = i + 1;
      }
      pieces->push_back(SlicePts(text, pts, i, end));
      i = end;
      continue;
    }

    // Fallback single codepoint as UTF-8 bytes so we never fail on unusual
    // input.
    pieces->push_back(SlicePts(text, pts, i, i + 1));
    ++i;
  }
  return true;
}

std::string PairKey(std::string_view left, std::string_view right) {
  std::string key;
  key.reserve(left.size() + right.size() + 1);
  key.append(left);
  key.push_back(kPairSep);
  key.append(right);
  return key;
}

}  // namespace

bool FlashTokenizer::Load(const std::string& tokenizer_json_path,
                          Options options, std::string* error) {
  options_ = options;
  vocab_.clear();
  merge_ranks_.clear();
  added_tokens_.clear();
  added_lookup_.clear();
  for (auto& vec : lengths_by_first_)
    vec.clear();
  added_id_to_str_.clear();
  id_to_token_.clear();
  byte_decoder_.clear();

  std::string map_err;
  auto mapped =
      gufo::platform::ReadOnlyMappedFile::Open(tokenizer_json_path, &map_err);
  if (!mapped.valid()) {
    SetError(error, "cannot open tokenizer.json: " + tokenizer_json_path +
                        (map_err.empty() ? "" : " (" + map_err + ")"));
    return false;
  }
  const std::string_view raw(reinterpret_cast<const char*>(mapped.data()),
                             mapped.size());
  json::Value root;
  try {
    root = json::parse(raw);
  } catch (const std::exception& e) {
    SetError(error, "failed parsing tokenizer.json: " + std::string(e.what()));
    return false;
  }
  mapped.Close();
  const json::Value* model = root.find("model");
  if (!model || !model->is_object()) {
    SetError(error, "tokenizer.json missing model object");
    return false;
  }
  const json::Value* vocab = model->find("vocab");
  const json::Value* merges = model->find("merges");
  if (!vocab || !vocab->is_object() || !merges || !merges->is_array()) {
    SetError(error, "tokenizer.json missing model.vocab or model.merges");
    return false;
  }

  vocab_.reserve(vocab->members().size());
  std::int32_t max_id = -1;
  for (const auto& [tok, id_val] : vocab->members()) {
    const auto id = static_cast<std::int32_t>(id_val.as_double(-1));
    if (id < 0)
      continue;
    vocab_.emplace(tok, id);
    if (id > max_id)
      max_id = id;
  }

  merge_ranks_.reserve(merges->items().size());
  std::uint32_t rank = 0;
  for (const auto& item : merges->items()) {
    if (item.is_string()) {
      const std::string_view line = item.str();
      const auto sp = line.find(' ');
      if (sp != std::string_view::npos && sp > 0 && sp + 1 < line.size()) {
        merge_ranks_.emplace(PairKey(line.substr(0, sp), line.substr(sp + 1)),
                             rank++);
      }
    } else if (item.is_array() && item.items().size() == 2 &&
               item.items()[0].is_string() && item.items()[1].is_string()) {
      merge_ranks_.emplace(
          PairKey(item.items()[0].str(), item.items()[1].str()), rank++);
    }
  }

  if (const json::Value* added = root.find("added_tokens");
      added && added->is_array()) {
    const std::size_t n_added = added->items().size();
    added_tokens_.reserve(n_added);
    added_lookup_.reserve(n_added);
    added_id_to_str_.reserve(n_added);
    for (const auto& entry : added->items()) {
      if (!entry.is_object())
        continue;
      const std::string content = entry.member_str("content");
      const auto id =
          static_cast<std::int32_t>(entry.member_double("id", -1.0));
      if (content.empty() || id < 0)
        continue;
      added_tokens_.push_back({content, id});
      added_lookup_.emplace(content, id);
      lengths_by_first_[static_cast<unsigned char>(content[0])].push_back(
          content.size());
      added_id_to_str_.emplace(id, content);
      if (id > max_id)
        max_id = id;
    }
  }
  for (auto& vec : lengths_by_first_) {
    if (vec.empty())
      continue;
    std::sort(vec.begin(), vec.end(), std::greater<std::size_t>());
    vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
  }

  id_to_token_.resize(static_cast<std::size_t>(max_id + 1));
  for (const auto& [tok, id] : vocab_) {
    if (id >= 0 && static_cast<std::size_t>(id) < id_to_token_.size()) {
      id_to_token_[static_cast<std::size_t>(id)] = tok;
    }
  }
  for (const auto& at : added_tokens_) {
    if (at.id >= 0 && static_cast<std::size_t>(at.id) < id_to_token_.size()) {
      id_to_token_[static_cast<std::size_t>(at.id)] = at.content;
    }
  }

  std::uint32_t extra = 0;
  for (std::uint32_t byte = 0; byte < 256; ++byte) {
    const bool visible = (byte >= '!' && byte <= '~') ||
                         (byte >= 0xA1U && byte <= 0xACU) ||
                         (byte >= 0xAEU && byte <= 0xFFU);
    const std::string s = AppendCodepoint(visible ? byte : 256U + extra++);
    byte_encoder_[byte] = s;
    byte_decoder_[s] = static_cast<std::uint8_t>(byte);
  }
  return true;
}

std::optional<std::int32_t> FlashTokenizer::FindToken(
    std::string_view content) const {
  const std::string key(content);
  for (const auto& at : added_tokens_) {
    if (at.content == content)
      return at.id;
  }
  const auto it = vocab_.find(key);
  if (it != vocab_.end())
    return it->second;
  return std::nullopt;
}

bool FlashTokenizer::ApplyBpe(std::string_view piece,
                              std::vector<std::int32_t>* ids,
                              std::string* error) const {
  std::string encoded;
  encoded.reserve(piece.size() * 2);
  for (const unsigned char b : piece)
    encoded.append(byte_encoder_[b]);

  std::vector<Codepoint> pts;
  if (!DecodeUtf8(encoded, &pts, error))
    return false;
  std::vector<std::string> syms;
  syms.reserve(pts.size());
  for (const Codepoint& p : pts)
    syms.emplace_back(encoded.substr(p.begin, p.end - p.begin));

  while (syms.size() > 1) {
    std::optional<std::uint32_t> best_rank;
    std::size_t best_idx = 0;
    for (std::size_t i = 0; i + 1 < syms.size(); ++i) {
      const auto it = merge_ranks_.find(PairKey(syms[i], syms[i + 1]));
      if (it != merge_ranks_.end() &&
          (!best_rank.has_value() || it->second < *best_rank)) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (!best_rank.has_value())
      break;
    const std::string left = syms[best_idx];
    const std::string right = syms[best_idx + 1];
    std::vector<std::string> merged;
    merged.reserve(syms.size() - 1);
    for (std::size_t i = 0; i < syms.size();) {
      if (i + 1 < syms.size() && syms[i] == left && syms[i + 1] == right) {
        merged.push_back(left + right);
        i += 2;
      } else {
        merged.push_back(std::move(syms[i++]));
      }
    }
    syms = std::move(merged);
  }

  for (const std::string& sym : syms) {
    const auto it = vocab_.find(sym);
    if (it == vocab_.end()) {
      SetError(error, "BPE symbol missing from vocabulary: " + sym);
      return false;
    }
    ids->push_back(it->second);
  }
  return true;
}

bool FlashTokenizer::EncodePlain(std::string_view text,
                                 std::vector<std::int32_t>* ids,
                                 std::string* error) const {
  std::vector<std::string> pieces;
  if (!PretokenizeQwen35(text, options_.letter_allows_marks, &pieces, error)) {
    return false;
  }
  for (const std::string& piece : pieces) {
    if (!ApplyBpe(piece, ids, error))
      return false;
  }
  return true;
}

bool FlashTokenizer::Encode(std::string_view text,
                            std::vector<std::int32_t>* ids,
                            std::string* error) const {
  if (ids == nullptr) {
    SetError(error, "null output vector");
    return false;
  }
  ids->clear();

  std::size_t plain_start = 0;
  for (std::size_t pos = 0; pos < text.size();) {
    const auto fc = static_cast<unsigned char>(text[pos]);
    const auto& lens = lengths_by_first_[fc];
    bool matched = false;
    for (std::size_t len : lens) {
      if (pos + len > text.size())
        continue;
      const std::string sub(text.substr(pos, len));
      const auto it = added_lookup_.find(sub);
      if (it != added_lookup_.end()) {
        if (pos > plain_start) {
          if (!EncodePlain(text.substr(plain_start, pos - plain_start), ids,
                           error)) {
            ids->clear();
            return false;
          }
        }
        ids->push_back(it->second);
        pos += len;
        plain_start = pos;
        matched = true;
        break;
      }
    }
    if (!matched)
      ++pos;
  }
  if (plain_start < text.size()) {
    if (!EncodePlain(text.substr(plain_start), ids, error)) {
      ids->clear();
      return false;
    }
  }
  return true;
}

std::string FlashTokenizer::Decode(const std::vector<std::int32_t>& ids) const {
  std::string out;
  for (std::int32_t id : ids) {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size())
      continue;
    if (const auto ait = added_id_to_str_.find(id);
        ait != added_id_to_str_.end()) {
      out.append(ait->second);
      continue;
    }
    const std::string& tok = id_to_token_[static_cast<std::size_t>(id)];
    std::vector<Codepoint> pts;
    if (!DecodeUtf8(tok, &pts, nullptr)) {
      out.append(tok);
      continue;
    }
    for (const Codepoint& p : pts) {
      const std::string sub = tok.substr(p.begin, p.end - p.begin);
      const auto bit = byte_decoder_.find(sub);
      if (bit != byte_decoder_.end()) {
        out.push_back(static_cast<char>(bit->second));
      } else {
        out.append(sub);
      }
    }
  }
  return out;
}

}  // namespace gufo::models::ace_music_v1_flash
