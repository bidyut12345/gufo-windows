#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "tp_plan.h"

namespace gufo::distributed {

class TpCommunicator {
public:
  virtual ~TpCommunicator() = default;
  [[nodiscard]] std::uint32_t world_size() const noexcept { return 1; }
  [[nodiscard]] std::uint32_t rank() const noexcept { return 0; }
  [[nodiscard]] std::uint64_t MaxPartialBytes() const noexcept { return 0; }
  [[nodiscard]] bool CheckQueued(std::string*) { return false; }
  [[nodiscard]] bool TransferBulk(const void*, std::size_t, bool, void*,
                                  std::size_t, bool, void*, std::string*) {
    return false;
  }
};

struct GatherBlock {
  std::size_t offset{0};
  void* out{nullptr};
  std::uint64_t rows{0};
  std::uint64_t cols0{0};
  std::uint64_t cols1{0};
  std::size_t element_bytes{0};
};

struct StartedGather {};

[[nodiscard]] inline std::uint64_t GatherBlockBytes(std::uint64_t,
                                                    std::uint64_t,
                                                    std::uint64_t,
                                                    std::size_t) {
  return 0;
}

[[nodiscard]] inline bool QueueGather(TpCommunicator&, const void*,
                                      std::span<const GatherBlock>, void*,
                                      std::string*) {
  return false;
}

[[nodiscard]] inline bool StartGather(TpCommunicator&, const void*,
                                      const GatherBlock&, void*,
                                      StartedGather*, std::string*) {
  return false;
}

inline void FinishGather(StartedGather&, void*) {}

}  // namespace gufo::distributed

/* An engine that runs as one rank of a TP2 pair (ds41_engine_options::tp):
 * it holds rank `rank`'s rows of every split weight (ds41_tp_split) and the
 * decoder gathers each split output from both ranks. */
struct ds41_tp {
  std::shared_ptr<gufo::distributed::TpCommunicator> communicator;
  uint32_t rank = 0;
  /* The rank that holds the pair's DSpark drafter
   * (ds41_tp_place_drafter), -1 without one. The other rank's sessions
   * verify the blocks it drafts. */
  int drafter_rank = -1;
  /* The first failure of a gather this evaluation, for its caller. */
  std::string error;
};

/* Rank `rank`'s first attention head. */
inline uint32_t ds41_tp_head0(const ds41_tp* tp) {
  return tp ? tp->rank * ds41_tp_split::kHeads : 0;
}

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_TP_H_
