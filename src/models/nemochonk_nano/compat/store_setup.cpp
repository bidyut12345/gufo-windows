#include "src/models/nemochonk_nano/compat/store_setup.hpp"

namespace gufo::expert_stream {

bool FindPiece(const Shard* shards, uint32_t n_shards, uint64_t abs_offset,
               uint64_t bytes, uint32_t experts, Piece* piece) {
  if (!piece || !experts || !bytes || bytes % experts)
    return false;
  Piece found;
  found.bytes = bytes / experts;
  for (uint32_t s = 0; s < n_shards; ++s) {
    const uint64_t start = shards[s].offset;
    if (abs_offset >= start && abs_offset - start <= shards[s].size &&
        bytes <= shards[s].size - (abs_offset - start)) {
      found.file = shards[s].file;
      found.offset = abs_offset - start;
      break;
    }
  }
  if (found.file == platform::kInvalidFile)
    return false;
  *piece = found;
  return true;
}

bool FitAvailable(Store* store, uint64_t available, uint64_t headroom) {
  if (!store)
    return false;
  const uint64_t cached = store->GetStats().cache_bytes;
  return store->Fit(cached + (available > headroom ? available - headroom : 0));
}

}  // namespace gufo::expert_stream
