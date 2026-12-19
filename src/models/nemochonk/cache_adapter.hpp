#pragma once

#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "gufo/ext/transfer_pool.hpp"
#include "src/cache/adapter.hpp"
#include "src/models/nemochonk/engine.hpp"
#include "src/models/nemochonk/state_layout.hpp"

namespace gufo::models::nemochonk {

class NemoChonkCacheAdapter final : public cache::Adapter {
public:
  NemoChonkCacheAdapter(std::shared_ptr<Engine> engine, bool durable,
                        cache::Identity identity);
  ~NemoChonkCacheAdapter() override;

  [[nodiscard]] Session& GetSession(cache::Slot& slot);
  [[nodiscard]] const Session& GetSession(const cache::Slot& slot) const;

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot& slot, cache::Rows first,
      cache::Rows end) const override;

  void BeginRestore(cache::Slot& slot,
                    std::span<const cache::ComponentPosition> positions)
      override;

  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot& slot,
                                                 cache::ComponentId id,
                                                 std::span<std::byte> bytes,
                                                 cache::Stream& stream)
      override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, cache::Stream& stream) override;

  [[nodiscard]] cache::Completion LoadPrivate(
      cache::Slot& slot, cache::ComponentId id,
      std::span<const std::byte> bytes, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream& stream) override;

  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot& slot,
                                              cache::ComponentId id,
                                              cache::Rows first,
                                              cache::Rows end,
                                              std::span<std::byte> bytes,
                                              cache::Stream& stream) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
      cache::Rows end) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(
      cache::Slot& slot, cache::ComponentId id, cache::Rows first,
      cache::Rows end, std::span<const std::byte> bytes,
      cache::Stream& stream) override;

  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override;
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override;

private:
  class SlotState;

  [[nodiscard]] SlotState& As(cache::Slot& slot) const;
  [[nodiscard]] const SlotState& As(const cache::Slot& slot) const;
  [[nodiscard]] const StateComponent& Component(cache::ComponentId id) const;
  [[nodiscard]] void* DeviceBuffer(SlotState& state,
                                   const StateComponent& comp) const;
  [[nodiscard]] cache::Completion Transfer(
      SlotState& state, bool load, cache::Stream& stream,
      const std::function<void(gufo::hip::TransferStream&)>& submit);

  std::shared_ptr<Engine> engine_;
  bool durable_{false};
  StateLayout layout_;
  cache::Identity identity_;
};

}  // namespace gufo::models::nemochonk
