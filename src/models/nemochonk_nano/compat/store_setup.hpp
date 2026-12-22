#pragma once

#include <cstdint>

#include "src/core/hip/expert_stream/store.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace gufo::expert_stream {

struct Shard {
  platform::PlatformFile file = platform::kInvalidFile;
  uint64_t offset = 0;
  uint64_t size = 0;
};

bool FindPiece(const Shard* shards, uint32_t n_shards, uint64_t abs_offset,
               uint64_t bytes, uint32_t experts, Piece* piece);

bool FitAvailable(Store* store, uint64_t available, uint64_t headroom);

}  // namespace gufo::expert_stream
