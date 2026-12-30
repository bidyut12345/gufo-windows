#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/experimental/heap_placement.hpp>
#include <gufo/ext/host_budget.hpp>
#include <optional>
#include <string>
#include <vector>

#include "src/core/platform/mapped_file.hpp"

namespace gufo::expert_stream {

struct Shard {
  platform::PlatformFile file = platform::kInvalidFile;
  uint64_t offset = 0;
  uint64_t size = 0;
};

bool FindPiece(const Shard* shards, uint32_t n_shards, uint64_t abs_offset,
               uint64_t bytes, uint32_t experts, Piece* piece);

std::vector<Ranked> RankingFromOrder(const uint16_t* order, size_t n,
                                     uint32_t stride);

bool FitAvailable(Store* store, uint64_t available, uint64_t headroom);

enum class Residency { kResident, kStreamed, kRefused };

struct ResidencyDecision {
  Residency residency = Residency::kResident;
  uint64_t needed_bytes = 0;
  uint64_t available_bytes = 0;
  bool limit_unproven = false;
};

[[nodiscard]] ResidencyDecision DecideResidency(std::optional<bool> stream,
                                                uint64_t weights,
                                                uint64_t reserve,
                                                uint64_t host_reserve = 0);

[[nodiscard]] std::string DescribeResidency(const ResidencyDecision& decision);

[[nodiscard]] std::optional<uint64_t> SmallHeapFreeBytes();

}  // namespace gufo::expert_stream
