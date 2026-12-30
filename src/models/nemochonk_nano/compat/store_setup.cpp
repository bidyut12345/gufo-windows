#include "src/models/nemochonk_nano/compat/store_setup.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <gufo/ext/experimental/state_memory.hpp>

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

std::vector<Ranked> RankingFromOrder(const uint16_t* order, size_t n,
                                     uint32_t stride) {
  std::vector<Ranked> ranked;
  ranked.reserve(n);
  for (size_t i = 0; i < n; ++i)
    ranked.push_back(
        {order[i] / stride, order[i] % stride, static_cast<uint64_t>(n - i)});
  return ranked;
}

bool FitAvailable(Store* store, uint64_t available, uint64_t headroom) {
  if (!store)
    return false;
  const uint64_t cached = store->GetStats().cache_bytes;
  return store->Fit(cached + (available > headroom ? available - headroom : 0));
}

ResidencyDecision DecideResidency(std::optional<bool> stream, uint64_t weights,
                                  uint64_t reserve, uint64_t host_reserve) {
  if (stream == true)
    return {.residency = Residency::kStreamed};
  const uint64_t eff_reserve = std::max(reserve, host_reserve);
  const uint64_t host_available = ext::HostAvailableBytes();
  size_t heap_free = 0, heap_total = 0;
  uint64_t gpu_free = 0;
  if (mem::MemGetInfo(&heap_free, &heap_total) == hipSuccess) {
    gpu_free = heap_free;
  } else {
    (void)hipGetLastError();
  }
  const uint64_t available = std::max(host_available, gpu_free);
  ResidencyDecision d{.needed_bytes = weights + eff_reserve,
                      .available_bytes = available};
  if (available == 0 || d.needed_bytes <= available)
    return d;
  d.residency = stream.has_value() ? Residency::kRefused : Residency::kStreamed;
  return d;
}

std::string DescribeResidency(const ResidencyDecision& d) {
  auto gib = [](uint64_t b) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f GiB",
                  static_cast<double>(b) / static_cast<double>(1ull << 30));
    return std::string(buf);
  };
  if (d.residency == Residency::kRefused)
    return "model needs " + gib(d.needed_bytes) + ", only " +
           gib(d.available_bytes) +
           " available (drop --stream-experts=false to stream routed experts)";
  if (d.residency == Residency::kStreamed)
    return "streaming routed experts (" + gib(d.needed_bytes) + " needed, " +
           gib(d.available_bytes) + " available)";
  return "resident weights";
}

std::optional<uint64_t> SmallHeapFreeBytes() { return std::nullopt; }

}  // namespace gufo::expert_stream
