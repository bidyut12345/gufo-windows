#include "src/models/nemochonk/state_layout.hpp"

#include <algorithm>
#include <stdexcept>

namespace gufo::models::nemochonk {

StateLayout::StateLayout(const NemoChonkConfig& cfg, std::uint32_t max_context,
                         std::size_t gdp_conv_bytes, std::size_t gdp_ssm_bytes,
                         bool has_mtp)
    : max_context_(max_context) {
  if (max_context == 0 || cfg.n_vocab == 0 || cfg.n_layer == 0) {
    throw std::invalid_argument("nemochonk: invalid state layout configuration");
  }
  const auto add = [&](StateComponentKind kind, std::size_t row_bytes,
                       std::size_t state_bytes, std::uint32_t mqa_slot = 0,
                       std::uint32_t layout_version = 1) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    const cache::ComponentDescriptor desc{
        .id = {id},
        .layout_version = layout_version,
        .kind = row_bytes ? cache::ComponentKind::kAppendRows
                          : cache::ComponentKind::kPrivateState,
        .row_bytes = row_bytes,
        .rows_per_chunk = row_bytes ? kRowsPerChunk : 0,
        .state_bytes = state_bytes,
    };
    components_.push_back({desc, kind, mqa_slot});
    descriptors_.push_back(desc);
  };

  add(StateComponentKind::kMeta, 0, sizeof(StateMeta));
  add(StateComponentKind::kLogits, 0,
      std::size_t{cfg.n_vocab} * sizeof(float));
  add(StateComponentKind::kGdpConv, 0, std::max<std::size_t>(1, gdp_conv_bytes));
  add(StateComponentKind::kGdpSsm, 0, std::max<std::size_t>(1, gdp_ssm_bytes),
      0, 2);

  for (std::uint32_t m = 0; m < cfg.n_mqa_layers; ++m) {
    add(StateComponentKind::kMqaKey, std::size_t{cfg.head_dim_k} * 2, 0, m);
    add(StateComponentKind::kMqaValue, std::size_t{cfg.head_dim_v} * 2, 0, m);
    add(StateComponentKind::kMqaIdxKey, std::size_t{cfg.indexer_head_size} * 2,
        0, m);
  }
  if (has_mtp) {
    add(StateComponentKind::kMtpLastH, 0,
        std::size_t{cfg.n_embd} * sizeof(float));
    add(StateComponentKind::kMtpKey, std::size_t{cfg.head_dim_k} * 2, 0);
    add(StateComponentKind::kMtpValue, std::size_t{cfg.head_dim_v} * 2, 0);
    add(StateComponentKind::kMtpIdxKey, std::size_t{cfg.indexer_head_size} * 2,
        0);
  }
}

std::vector<cache::ComponentPosition> StateLayout::Positions(
    std::size_t pos) const {
  if (pos > max_context_) {
    throw std::invalid_argument("nemochonk: frontier exceeds max_context");
  }
  const std::size_t mtp_pos = pos > 0 ? (pos - 1) : 0;
  std::vector<cache::ComponentPosition> out;
  out.reserve(components_.size());
  for (const auto& comp : components_) {
    out.push_back(
        {comp.descriptor.id,
         IsMtpAppendComponent(comp.kind) ? mtp_pos : pos});
  }
  return out;
}

std::vector<cache::BackingClass> StateLayout::BackingPlan(
    std::size_t ram_bytes) const {
  constexpr std::size_t kPage = 65536;
  constexpr std::size_t kPerBlock = 1024;
  constexpr std::size_t kHeader = 4096;
  const std::size_t budget =
      ram_bytes > (4ULL << 20) ? (ram_bytes - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= kHeader) {
    return {};
  }
  const std::size_t blocks = (budget - kHeader) / (kPage + kPerBlock);
  if (blocks == 0) {
    return {};
  }
  return {{kPage, blocks, kHeader + blocks * kPerBlock}};
}

}  // namespace gufo::models::nemochonk
