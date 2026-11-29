#include "src/models/ltx_25/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "src/core/json.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace gufo::ltx_25 {
namespace {

std::size_t Utf8CharLength(std::string_view text, std::size_t pos) {
  const auto lead = static_cast<unsigned char>(text[pos]);
  std::size_t length = 1;
  std::uint32_t minimum = 0;
  std::uint32_t code = lead;
  if (lead < 0x80) {
    return 1;
  }
  if (lead >= 0xC2 && lead <= 0xDF) {
    length = 2;
    code = lead & 0x1FU;
    minimum = 0x80;
  } else if (lead >= 0xE0 && lead <= 0xEF) {
    length = 3;
    code = lead & 0x0FU;
    minimum = 0x800;
  } else if (lead >= 0xF0 && lead <= 0xF4) {
    length = 4;
    code = lead & 0x07U;
    minimum = 0x10000;
  } else {
    return 1;
  }
  if (pos + length > text.size()) {
    return 1;
  }
  for (std::size_t i = 1; i < length; ++i) {
    const auto next = static_cast<unsigned char>(text[pos + i]);
    if ((next & 0xC0U) != 0x80U) {
      return 1;
    }
    code = (code << 6U) | (next & 0x3FU);
  }
  if (code < minimum || code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) {
    return 1;
  }
  return length;
}

struct Symbol {
  std::uint32_t id;
  std::int32_t prev;
  std::int32_t next;
  bool alive;
};

struct PendingMerge {
  std::uint32_t rank;
  std::uint32_t position;
  std::uint32_t new_id;
  std::uint32_t left_id;
  std::uint32_t right_id;
};

bool MergeAfter(const PendingMerge& a, const PendingMerge& b) {
  return a.rank != b.rank ? a.rank > b.rank : a.position > b.position;
}

}  // namespace

std::optional<Gemma4Tokenizer> Gemma4Tokenizer::Load(
    const ModelInventory& inventory, std::string* error) {
  if (!inventory.files().tokenizer_json.empty()) {
    std::ifstream in(inventory.files().tokenizer_json, std::ios::binary);
    if (in.good()) {
      std::ostringstream ss;
      ss << in.rdbuf();
      return Parse(ss.str(), error);
    }
  }
  const TensorDescriptor* desc =
      inventory.FindComponentTensor(ComponentKind::kTextEncoder, "tokenizer_json");
  if (desc == nullptr || desc->payload_bytes == 0) {
    if (error != nullptr) {
      *error = "missing tokenizer.json and bundled tokenizer_json tensor";
    }
    return std::nullopt;
  }
  const auto path = inventory.model_root() / desc->shard;
  std::string open_err;
  platform::PlatformFile file = platform::OpenReadFile(path, &open_err);
  if (!platform::FileValid(file)) {
    if (error != nullptr) {
      *error = "cannot open text encoder for tokenizer_json: " + open_err;
    }
    return std::nullopt;
  }
  std::string raw(static_cast<std::size_t>(desc->payload_bytes), '\0');
  std::size_t read_total = 0;
  while (read_total < raw.size()) {
    const std::size_t chunk = platform::ReadFileAt(
        file, reinterpret_cast<std::byte*>(raw.data()) + read_total,
        raw.size() - read_total, desc->file_offset + read_total);
    if (chunk == 0) break;
    read_total += chunk;
  }
  platform::CloseFile(file);
  if (read_total != raw.size()) {
    if (error != nullptr) {
      *error = "short read reading bundled tokenizer_json";
    }
    return std::nullopt;
  }
  return Parse(raw, error);
}

std::optional<Gemma4Tokenizer> Gemma4Tokenizer::Parse(
    std::string_view json_bytes, std::string* error) {
  json::Value root;
  try {
    root = json::parse(json_bytes);
  } catch (const std::exception& exc) {
    if (error != nullptr) {
      *error = std::string("failed to parse tokenizer.json: ") + exc.what();
    }
    return std::nullopt;
  }
  const json::Value* model = root.find("model");
  if (model == nullptr || !model->is_object()) {
    if (error != nullptr) *error = "tokenizer.json missing model object";
    return std::nullopt;
  }
  const json::Value* vocab = model->find("vocab");
  const json::Value* merges = model->find("merges");
  if (vocab == nullptr || !vocab->is_object() || merges == nullptr ||
      !merges->is_array()) {
    if (error != nullptr) *error = "tokenizer.json missing vocab/merges";
    return std::nullopt;
  }

  Gemma4Tokenizer tok;
  std::size_t max_id = 0;
  for (const auto& [piece, id_val] : vocab->members()) {
    const auto id = id_val.as_size();
    if (id > max_id) max_id = id;
  }
  tok.tokens_.resize(max_id + 1);
  for (const auto& [piece, id_val] : vocab->members()) {
    const auto id = id_val.as_size();
    tok.tokens_[id] = piece;
  }
  tok.ids_.reserve(tok.tokens_.size());
  for (std::size_t i = 0; i < tok.tokens_.size(); ++i) {
    if (!tok.tokens_[i].empty()) {
      tok.ids_.emplace(tok.tokens_[i], static_cast<std::uint32_t>(i));
    }
  }

  if (const auto bos = tok.TokenId("<bos>")) tok.bos_id_ = *bos;
  if (const auto eos = tok.TokenId("<eos>")) tok.eos_id_ = *eos;
  if (const auto pad = tok.TokenId("<pad>")) tok.pad_id_ = *pad;

  for (unsigned int b = 0; b < 256; ++b) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
    if (const auto id = tok.TokenId(buf)) {
      tok.byte_tokens_[b] = *id;
    }
  }

  tok.merges_.reserve(merges->items().size());
  std::uint32_t rank = 0;
  for (const auto& entry : merges->items()) {
    std::string_view left_sv;
    std::string_view right_sv;
    if (entry.is_array() && entry.items().size() == 2) {
      left_sv = entry.items()[0].str();
      right_sv = entry.items()[1].str();
    } else if (entry.is_string()) {
      const std::string_view s = entry.str();
      const std::size_t sp = s.find(' ');
      if (sp == std::string_view::npos) {
        ++rank;
        continue;
      }
      left_sv = s.substr(0, sp);
      right_sv = s.substr(sp + 1);
    } else {
      ++rank;
      continue;
    }
    const auto it_l = tok.ids_.find(left_sv);
    const auto it_r = tok.ids_.find(right_sv);
    if (it_l != tok.ids_.end() && it_r != tok.ids_.end()) {
      std::string merged;
      merged.reserve(left_sv.size() + right_sv.size());
      merged.append(left_sv);
      merged.append(right_sv);
      const auto it_m = tok.ids_.find(merged);
      if (it_m != tok.ids_.end()) {
        tok.merges_.emplace(PairKey(it_l->second, it_r->second),
                            Merge{rank, it_m->second});
      }
    }
    ++rank;
  }

  if (const json::Value* added = root.find("added_tokens");
      added != nullptr && added->is_array()) {
    for (const auto& item : added->items()) {
      if (!item.is_object()) continue;
      const std::string content = item.member_str("content");
      const auto id = static_cast<std::uint32_t>(item.member_size("id"));
      if (!content.empty()) {
        tok.added_.push_back({content, id});
        tok.added_first_byte_[static_cast<unsigned char>(content[0])] = true;
      }
    }
    std::sort(tok.added_.begin(), tok.added_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                return a.content.size() > b.content.size();
              });
  }

  return tok;
}

std::optional<std::uint32_t> Gemma4Tokenizer::TokenId(
    std::string_view token) const {
  const auto it = ids_.find(token);
  if (it == ids_.end()) {
    return std::nullopt;
  }
  return it->second;
}

const Gemma4Tokenizer::Merge* Gemma4Tokenizer::FindMerge(
    std::uint32_t left, std::uint32_t right) const {
  const auto it = merges_.find(PairKey(left, right));
  return it != merges_.end() ? &it->second : nullptr;
}

std::size_t Gemma4Tokenizer::MatchAddedToken(std::string_view text,
                                             std::size_t pos,
                                             std::uint32_t* id) const {
  for (const AddedToken& token : added_) {
    if (text.compare(pos, token.content.size(), token.content) == 0) {
      *id = token.id;
      return token.content.size();
    }
  }
  return 0;
}

void Gemma4Tokenizer::EncodeSegment(std::string_view text,
                                    std::vector<std::uint32_t>* out) const {
  if (text.empty()) return;
  std::string word;
  word.reserve(text.size() + text.size() / 4);
  for (const char c : text) {
    if (c == ' ') {
      word.append(kSpaceSymbol);
    } else {
      word.push_back(c);
    }
  }

  std::vector<Symbol> symbols;
  symbols.reserve(word.size());
  auto add_symbol = [&symbols](std::uint32_t id) {
    const auto index = static_cast<std::int32_t>(symbols.size());
    if (index > 0) symbols.back().next = index;
    symbols.push_back({id, index - 1, -1, true});
  };
  for (std::size_t i = 0; i < word.size();) {
    const std::size_t length = Utf8CharLength(word, i);
    const std::string_view piece = std::string_view(word).substr(i, length);
    i += length;
    const auto it = ids_.find(piece);
    if (it != ids_.end()) {
      add_symbol(it->second);
      continue;
    }
    for (const char byte : piece) {
      add_symbol(byte_tokens_[static_cast<unsigned char>(byte)]);
    }
  }

  std::vector<PendingMerge> heap;
  heap.reserve(symbols.size());
  for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
    if (const Merge* merge = FindMerge(symbols[i].id, symbols[i + 1].id)) {
      heap.push_back({merge->rank, static_cast<std::uint32_t>(i), merge->new_id,
                      symbols[i].id, symbols[i + 1].id});
    }
  }
  std::make_heap(heap.begin(), heap.end(), MergeAfter);
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), MergeAfter);
    const PendingMerge top = heap.back();
    heap.pop_back();
    Symbol& left = symbols[top.position];
    if (!left.alive || left.next < 0) continue;
    const auto right_index = static_cast<std::size_t>(left.next);
    const Symbol right = symbols[right_index];
    if (left.id != top.left_id || right.id != top.right_id) {
      const Merge* current = FindMerge(left.id, right.id);
      if (current == nullptr || current->new_id != top.new_id) continue;
    }
    left.id = top.new_id;
    left.next = right.next;
    symbols[right_index].alive = false;
    if (right.next >= 0) {
      symbols[static_cast<std::size_t>(right.next)].prev =
          static_cast<std::int32_t>(top.position);
    }
    if (left.prev >= 0) {
      const Symbol& before = symbols[static_cast<std::size_t>(left.prev)];
      if (const Merge* merge = FindMerge(before.id, left.id)) {
        heap.push_back({merge->rank, static_cast<std::uint32_t>(left.prev),
                        merge->new_id, before.id, left.id});
        std::push_heap(heap.begin(), heap.end(), MergeAfter);
      }
    }
    if (left.next >= 0) {
      const Symbol& after = symbols[static_cast<std::size_t>(left.next)];
      if (const Merge* merge = FindMerge(left.id, after.id)) {
        heap.push_back(
            {merge->rank, top.position, merge->new_id, left.id, after.id});
        std::push_heap(heap.begin(), heap.end(), MergeAfter);
      }
    }
  }
  for (const Symbol& symbol : symbols) {
    if (symbol.alive) out->push_back(symbol.id);
  }
}

std::vector<std::uint32_t> Gemma4Tokenizer::Encode(std::string_view text,
                                                   bool add_bos) const {
  std::vector<std::uint32_t> ids;
  ids.reserve(text.size() / 3 + 4);
  if (add_bos) {
    ids.push_back(bos_id_);
  }
  std::size_t segment_start = 0;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::uint32_t id = 0;
    const std::size_t length =
        added_first_byte_[static_cast<unsigned char>(text[pos])]
            ? MatchAddedToken(text, pos, &id)
            : 0;
    if (length == 0) {
      ++pos;
      continue;
    }
    EncodeSegment(text.substr(segment_start, pos - segment_start), &ids);
    ids.push_back(id);
    pos += length;
    segment_start = pos;
  }
  EncodeSegment(text.substr(segment_start), &ids);
  return ids;
}

}  // namespace gufo::ltx_25
