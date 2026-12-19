#include "src/models/nemochonk/cache_adapter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/hip/snapshot_copy.hpp"
#include "src/core/hip/transfer_pool.hpp"

namespace gufo::models::nemochonk {
namespace {

using cache::Rows;
using cache::TransferResult;
using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;

void CheckHip(hipError_t st) {
  if (st != hipSuccess) {
    throw std::runtime_error(std::string("nemochonk cache HIP error: ") +
                             hipGetErrorString(st));
  }
}

bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier) {
      return false;
    }
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

}  // namespace

class NemoChonkCacheAdapter::SlotState final : public cache::Slot,
                                             public SessionHooks {
public:
  struct Job {
    SlotState* owner{nullptr};
    bool load{false};
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;

    [[nodiscard]] bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    [[nodiscard]] bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value() || completion->Ready();
    }
    [[nodiscard]] TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed) {
          owner->failed = true;
        }
        --owner->pending;
      }
      return *result;
    }
  };

  class Signal final : public cache::CompletionSignal {
  public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

  private:
    std::shared_ptr<Job> job_;
  };

  struct CaptureDuringGuard {
    explicit CaptureDuringGuard(SlotState& s)
        : state(s), previous(std::exchange(s.guarding, true)) {}
    ~CaptureDuringGuard() { state.guarding = previous; }
    SlotState& state;
    bool previous;
  };

  SlotState(NemoChonkCacheAdapter& adapter, cache::MutationGuard& guard,
            std::unique_ptr<Session> session)
      : adapter(adapter), guard(guard), session(std::move(session)) {
    SessionStateAccess::SetHooks(*this->session, this);
  }

  ~SlotState() override {
    {
      const std::lock_guard lock(jobs_mutex);
      for (const auto& job : jobs) {
        (void)job->Wait();
      }
    }
    BeforeRelease();
    SessionStateAccess::SetHooks(*session, nullptr);
  }

  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed &&
           (guarding || SessionStateAccess::Valid(*session));
  }

  void BeforeExecution() const {
    if (!IsValid() || pending) {
      throw std::logic_error("nemochonk slot is not ready for execution");
    }
  }

  void BeforeWrite(bool draft, std::uint32_t first_row,
                   std::uint32_t end_row) override {
    if (restoring || failed || pending) {
      throw std::logic_error("nemochonk slot is not ready for mutation");
    }
    if (first_row >= end_row) {
      return;
    }
    CaptureDuringGuard readable(*this);
    for (const auto& comp : adapter.layout_.Components()) {
      if (comp.descriptor.kind == cache::ComponentKind::kAppendRows &&
          IsMtpAppendComponent(comp.kind) == draft) {
        guard.BeforeOverwrite(comp.descriptor.id, first_row, end_row);
      }
    }
  }

  void GuardAll() {
    CaptureDuringGuard readable(*this);
    const Rows cap = adapter.engine_->max_context();
    for (const auto& comp : adapter.layout_.Components()) {
      if (comp.descriptor.kind == cache::ComponentKind::kAppendRows) {
        guard.BeforeOverwrite(comp.descriptor.id, 0, cap);
      }
    }
  }

  void BeforeRelease() noexcept {
    CaptureDuringGuard readable(*this);
    const Rows cap = adapter.engine_->max_context();
    for (const auto& comp : adapter.layout_.Components()) {
      if (comp.descriptor.kind == cache::ComponentKind::kAppendRows) {
        guard.BeforeRelease(comp.descriptor.id, 0, cap);
      }
    }
  }

  NemoChonkCacheAdapter& adapter;
  cache::MutationGuard& guard;
  std::unique_ptr<Session> session;
  std::array<std::byte, sizeof(StateMeta)> metadata{};
  bool restoring{false};
  bool guarding{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
};

NemoChonkCacheAdapter::NemoChonkCacheAdapter(std::shared_ptr<Engine> engine,
                                             bool durable,
                                             cache::Identity identity)
    : engine_(std::move(engine)),
      durable_(durable),
      layout_(engine_->config(), engine_->max_context(),
              engine_->gdp_conv_bytes(), engine_->gdp_ssm_bytes(),
              engine_->has_mtp()),
      identity_(std::move(identity)) {}

NemoChonkCacheAdapter::~NemoChonkCacheAdapter() = default;

NemoChonkCacheAdapter::SlotState& NemoChonkCacheAdapter::As(
    cache::Slot& slot) const {
  auto* state = dynamic_cast<SlotState*>(&slot);
  if (state == nullptr || &state->adapter != this) {
    throw std::invalid_argument("slot does not belong to this NemoChonk adapter");
  }
  return *state;
}

const NemoChonkCacheAdapter::SlotState& NemoChonkCacheAdapter::As(
    const cache::Slot& slot) const {
  return As(const_cast<cache::Slot&>(slot));
}

const StateComponent& NemoChonkCacheAdapter::Component(
    cache::ComponentId id) const {
  if (id.value == 0 || id.value > layout_.Components().size()) {
    throw std::invalid_argument("invalid NemoChonk component ID");
  }
  return layout_.Components()[id.value - 1];
}

void* NemoChonkCacheAdapter::DeviceBuffer(SlotState& state,
                                          const StateComponent& comp) const {
  auto& mem_state = SessionStateAccess::State(*state.session);
  const auto& ids = SessionStateAccess::Ids(*state.session);
  switch (comp.kind) {
    case StateComponentKind::kGdpConv:
      return mem_state.data(ids.gdp_conv);
    case StateComponentKind::kGdpSsm:
      return mem_state.data(ids.gdp_ssm);
    case StateComponentKind::kMqaKey:
      return mem_state.data(ids.MqaKey(comp.mqa_slot));
    case StateComponentKind::kMqaValue:
      return mem_state.data(ids.MqaValue(comp.mqa_slot));
    case StateComponentKind::kMqaIdxKey:
      return mem_state.data(ids.MqaIdxKey(comp.mqa_slot));
    case StateComponentKind::kMtpLastH:
      return mem_state.data(ids.mtp_last_h);
    case StateComponentKind::kMtpKey:
      return mem_state.data(ids.mtp_key);
    case StateComponentKind::kMtpValue:
      return mem_state.data(ids.mtp_value);
    case StateComponentKind::kMtpIdxKey:
      return mem_state.data(ids.mtp_idx_key);
    default:
      throw std::invalid_argument("component has no device buffer");
  }
}

Session& NemoChonkCacheAdapter::GetSession(cache::Slot& slot) {
  auto& state = As(slot);
  state.BeforeExecution();
  return *state.session;
}

const Session& NemoChonkCacheAdapter::GetSession(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  state.BeforeExecution();
  return *state.session;
}

std::vector<cache::BackingClass> NemoChonkCacheAdapter::BackingPlan(
    std::size_t ram_bytes) const {
  return layout_.BackingPlan(ram_bytes);
}

cache::Capabilities NemoChonkCacheAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = durable_};
}

std::span<const cache::ComponentDescriptor>
NemoChonkCacheAdapter::Components() const {
  return layout_.Descriptors();
}

cache::Identity NemoChonkCacheAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> NemoChonkCacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string err;
  auto session = engine_->NewSession(&err);
  if (!session) {
    throw std::runtime_error(err);
  }
  return std::make_unique<SlotState>(*this, guard, std::move(session));
}

std::vector<cache::ComponentPosition> NemoChonkCacheAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.IsValid()) {
    throw std::logic_error("cannot query an invalid NemoChonk slot");
  }
  return layout_.Positions(SessionStateAccess::Position(*state.session));
}

std::vector<Rows> NemoChonkCacheAdapter::PlanPrefill(const cache::Slot& slot,
                                                     Rows first,
                                                     Rows end) const {
  const auto& state = As(slot);
  if (!state.IsValid() || first > end || end > engine_->max_context()) {
    throw std::invalid_argument("invalid NemoChonk prefill plan");
  }
  std::vector<Rows> out;
  while (first < end) {
    first += std::min<Rows>(end - first, Engine::kMaxChunk);
    out.push_back(first);
  }
  return out;
}

cache::Completion NemoChonkCacheAdapter::Transfer(
    SlotState& state, bool load, cache::Stream& stream,
    const std::function<void(gufo::hip::TransferStream&)>& submit) {
  auto& hip_stream = dynamic_cast<gufo::hip::TransferStream&>(stream);
  auto job = std::make_shared<SlotState::Job>();
  job->owner = &state;
  job->load = load;
  auto signal = std::make_unique<SlotState::Signal>(job);
  {
    const std::lock_guard lock(state.jobs_mutex);
    std::erase_if(state.jobs,
                  [](const auto& prev) { return prev->Settled(); });
    state.jobs.push_back(job);
  }
  ++state.pending;
  try {
    submit(hip_stream);
    job->completion.emplace(hip_stream.Complete());
  } catch (...) {
    (void)hip_stream.Synchronize();
    job->result = TransferResult::kFailed;
    --state.pending;
    if (load) {
      state.failed = true;
    }
    throw;
  }
  return cache::Completion(std::move(signal));
}

void NemoChonkCacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  state.BeforeExecution();
  if (positions.size() != layout_.Descriptors().size()) {
    throw std::invalid_argument("incomplete NemoChonk restore positions");
  }
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(layout_.Descriptors().size());
  for (const auto& desc : layout_.Descriptors()) {
    if (std::ranges::count(positions, desc.id,
                           &cache::ComponentPosition::id) != 1) {
      throw std::invalid_argument("missing or duplicate NemoChonk frontier");
    }
    ordered.push_back(*std::ranges::find(positions, desc.id,
                                         &cache::ComponentPosition::id));
  }
  const Rows target_pos = ordered.front().valid_rows;
  if (target_pos > engine_->max_context() ||
      ordered != layout_.Positions(target_pos)) {
    throw std::invalid_argument("inconsistent NemoChonk component frontiers");
  }

  SessionStateAccess::LogitsVec(*state.session)
      .reserve(engine_->config().n_vocab);
  std::vector<Coverage> coverage(layout_.Descriptors().size());
  state.GuardAll();
  std::string err;
  if (!engine_->Synchronize(&err)) {
    throw std::runtime_error(err);
  }
  SessionStateAccess::PrepareRestore(*state.session, target_pos,
                                     target_pos > 0 ? target_pos - 1 : 0, &err);

  state.expected = std::move(ordered);
  state.coverage = std::move(coverage);
  state.metadata.fill(std::byte{});
  state.restoring = true;
  SessionStateAccess::SetFrontier(*state.session, 0, false);
  SessionStateAccess::LogitsVec(*state.session)
      .assign(engine_->config().n_vocab, 0.0F);
}

cache::Completion NemoChonkCacheAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    throw std::invalid_argument("incorrect NemoChonk private buffer size");
  }
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion NemoChonkCacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  if (!state.IsValid()) {
    throw std::logic_error("cannot capture invalid NemoChonk frontier");
  }
  const auto& comp = Component(id);
  const auto total = comp.descriptor.state_bytes;
  if (comp.descriptor.kind != cache::ComponentKind::kPrivateState ||
      offset > total || bytes.size() > total - offset) {
    throw std::invalid_argument("invalid NemoChonk private piece");
  }

  std::array<std::byte, sizeof(StateMeta)> meta_buf{};
  const std::byte* host_src = nullptr;
  const void* dev_src = nullptr;
  std::size_t avail_bytes = total;

  if (comp.kind == StateComponentKind::kMeta) {
    const auto& cfg = engine_->config();
    const StateMeta meta{
        .magic = kStateMetaMagic,
        .version = kStateMetaVersion,
        .n_layer = cfg.n_layer,
        .n_gdp = cfg.n_gdp_layers,
        .n_mqa = cfg.n_mqa_layers,
        .n_vocab = cfg.n_vocab,
        .head_dim_k = cfg.head_dim_k,
        .head_dim_v = cfg.head_dim_v,
        .indexer_head_size = cfg.indexer_head_size,
        .has_mtp = SessionStateAccess::HasMtp(*state.session) ? 1u : 0u,
        .pos = SessionStateAccess::Position(*state.session),
        .gdp_conv_bytes = SessionStateAccess::GdpConvBytes(*state.session),
        .gdp_ssm_bytes = SessionStateAccess::GdpSsmBytes(*state.session),
    };
    std::memcpy(meta_buf.data(), &meta, sizeof(meta));
    host_src = meta_buf.data();
  } else if (comp.kind == StateComponentKind::kLogits) {
    const auto logits = SessionStateAccess::Logits(*state.session);
    avail_bytes = logits.size() * sizeof(float);
    host_src = reinterpret_cast<const std::byte*>(logits.data());
  } else if (comp.kind == StateComponentKind::kGdpConv) {
    avail_bytes = SessionStateAccess::GdpConvBytes(*state.session);
    dev_src = DeviceBuffer(state, comp);
  } else if (comp.kind == StateComponentKind::kGdpSsm) {
    avail_bytes = SessionStateAccess::GdpSsmBytes(*state.session);
    dev_src = DeviceBuffer(state, comp);
  } else if (comp.kind == StateComponentKind::kMtpLastH) {
    avail_bytes = SessionStateAccess::HasMtp(*state.session)
                      ? SessionStateAccess::MtpLastHBytes(*state.session)
                      : 0;
    dev_src = DeviceBuffer(state, comp);
  } else {
    throw std::invalid_argument("invalid NemoChonk private component");
  }

  return Transfer(state, false, stream, [&](gufo::hip::TransferStream& t) {
    if (offset >= avail_bytes) {
      std::fill(bytes.begin(), bytes.end(), std::byte{});
      return;
    }
    const std::size_t copy_bytes = std::min(bytes.size(), avail_bytes - offset);
    if (copy_bytes < bytes.size()) {
      std::fill(bytes.begin() + copy_bytes, bytes.end(), std::byte{});
    }
    if (host_src != nullptr) {
      std::memcpy(bytes.data(), host_src + offset, copy_bytes);
    } else if (dev_src != nullptr && copy_bytes > 0) {
      CheckHip(hip::CopySnapshotToHost(
          bytes.data(), static_cast<const std::byte*>(dev_src) + offset,
          copy_bytes, t.Native()));
    }
  });
}

cache::Completion NemoChonkCacheAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("nemochonk load requires an unfailed restore");
  }
  try {
    if (bytes.size() != Component(id).descriptor.state_bytes) {
      throw std::invalid_argument("incorrect NemoChonk private buffer size");
    }
    return LoadPrivatePiece(slot, id, 0, bytes, stream);
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion NemoChonkCacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("nemochonk load requires an unfailed restore");
  }
  try {
    const auto& comp = Component(id);
    const auto total = comp.descriptor.state_bytes;
    if (comp.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || bytes.size() > total - offset) {
      throw std::invalid_argument("invalid NemoChonk private piece");
    }

    std::byte* host_dst = nullptr;
    void* dev_dst = nullptr;
    std::size_t copy_limit = total;
    if (comp.kind == StateComponentKind::kMeta) {
      host_dst = state.metadata.data();
    } else if (comp.kind == StateComponentKind::kLogits) {
      auto& logits = SessionStateAccess::LogitsVec(*state.session);
      host_dst = reinterpret_cast<std::byte*>(logits.data());
    } else if (comp.kind == StateComponentKind::kGdpConv) {
      copy_limit = SessionStateAccess::GdpConvBytes(*state.session);
      dev_dst = DeviceBuffer(state, comp);
    } else if (comp.kind == StateComponentKind::kGdpSsm) {
      copy_limit = SessionStateAccess::GdpSsmBytes(*state.session);
      dev_dst = DeviceBuffer(state, comp);
    } else if (comp.kind == StateComponentKind::kMtpLastH) {
      copy_limit = SessionStateAccess::HasMtp(*state.session)
                       ? SessionStateAccess::MtpLastHBytes(*state.session)
                       : 0;
      dev_dst = DeviceBuffer(state, comp);
    } else {
      throw std::invalid_argument("invalid NemoChonk private component");
    }

    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }

    return Transfer(state, true, stream, [&](gufo::hip::TransferStream& t) {
      if (offset >= copy_limit || bytes.empty()) {
        return;
      }
      const std::size_t n = std::min(bytes.size(), copy_limit - offset);
      if (host_dst != nullptr) {
        std::memcpy(host_dst + offset, bytes.data(), n);
      } else if (dev_dst != nullptr && n > 0) {
        CheckHip(hip::CopySnapshotToDevice(
            static_cast<std::byte*>(dev_dst) + offset, bytes.data(), n,
            t.Native()));
      }
    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion NemoChonkCacheAdapter::CopyRowsOut(const cache::Slot& slot,
                                                     cache::ComponentId id,
                                                     Rows first, Rows end,
                                                     std::span<std::byte> bytes,
                                                     cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& comp = Component(id);
  if (!state.IsValid() ||
      comp.descriptor.kind != cache::ComponentKind::kAppendRows) {
    throw std::logic_error("cannot read invalid NemoChonk append rows");
  }
  const Rows rows = IsMtpAppendComponent(comp.kind)
                        ? SessionStateAccess::MtpPosition(*state.session)
                        : SessionStateAccess::Position(*state.session);
  const auto row_bytes = comp.descriptor.row_bytes;
  if (!row_bytes || first > end || end > rows ||
      bytes.size() != (end - first) * row_bytes) {
    throw std::invalid_argument("invalid NemoChonk row capture range");
  }
  const void* src =
      bytes.empty()
          ? nullptr
          : static_cast<const std::byte*>(DeviceBuffer(state, comp)) +
                first * row_bytes;
  return Transfer(state, false, stream, [&](gufo::hip::TransferStream& t) {
    if (!bytes.empty()) {
      CheckHip(hip::CopySnapshotToHost(bytes.data(), src, bytes.size(),
                                       t.Native()));
    }
  });
}

std::span<const std::byte> NemoChonkCacheAdapter::BorrowRowsView(
    const cache::Slot& slot, cache::ComponentId id, Rows first,
    Rows end) const {
  auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& comp = Component(id);
  if (!state.IsValid() ||
      comp.descriptor.kind != cache::ComponentKind::kAppendRows) {
    throw std::logic_error("cannot borrow invalid NemoChonk rows");
  }
  const Rows valid = IsMtpAppendComponent(comp.kind)
                         ? SessionStateAccess::MtpPosition(*state.session)
                         : SessionStateAccess::Position(*state.session);
  const auto row_bytes = comp.descriptor.row_bytes;
  if (first >= end || end > valid) {
    throw std::invalid_argument("invalid NemoChonk borrowed row range");
  }
  const auto* base = static_cast<const std::byte*>(DeviceBuffer(state, comp));
  return {base + first * row_bytes, (end - first) * row_bytes};
}

cache::Completion NemoChonkCacheAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("nemochonk load requires an unfailed restore");
  }
  try {
    const auto& comp = Component(id);
    const auto row_bytes = comp.descriptor.row_bytes;
    if (comp.descriptor.kind != cache::ComponentKind::kAppendRows ||
        !row_bytes || first > end || end > state.expected[id.value - 1].valid_rows ||
        bytes.size() != (end - first) * row_bytes) {
      throw std::invalid_argument("invalid NemoChonk row restore");
    }
    void* dst = bytes.empty()
                    ? nullptr
                    : static_cast<std::byte*>(DeviceBuffer(state, comp)) +
                          first * row_bytes;
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(first * row_bytes,
                                                end * row_bytes);
    }
    return Transfer(state, true, stream, [&](gufo::hip::TransferStream& t) {
      if (!bytes.empty()) {
        CheckHip(hip::CopySnapshotToDevice(dst, bytes.data(), bytes.size(),
                                           t.Native()));
      }
    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

bool NemoChonkCacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring) {
    throw std::logic_error("nemochonk Validate requires an active restore");
  }
  const auto refuse = [&] {
    state.failed = true;
    return false;
  };
  if (state.failed || state.pending ||
      positions.size() != state.expected.size()) {
    return refuse();
  }
  for (std::size_t i = 0; i < state.expected.size(); ++i) {
    const auto& exp = state.expected[i];
    if (std::ranges::count(positions, exp) != 1) {
      return refuse();
    }
    const auto& desc = layout_.Descriptors()[i];
    const auto total =
        desc.row_bytes ? exp.valid_rows * desc.row_bytes : desc.state_bytes;
    if (!Covered(state.coverage[i], total)) {
      return refuse();
    }
  }

  StateMeta meta{};
  std::memcpy(&meta, state.metadata.data(), sizeof(meta));
  const auto& cfg = engine_->config();
  const Rows target_pos = state.expected.front().valid_rows;
  if (meta.magic != kStateMetaMagic || meta.version != kStateMetaVersion ||
      meta.n_layer != cfg.n_layer || meta.n_gdp != cfg.n_gdp_layers ||
      meta.n_mqa != cfg.n_mqa_layers || meta.n_vocab != cfg.n_vocab ||
      meta.head_dim_k != cfg.head_dim_k || meta.head_dim_v != cfg.head_dim_v ||
      meta.indexer_head_size != cfg.indexer_head_size ||
      meta.has_mtp != (SessionStateAccess::HasMtp(*state.session) ? 1u : 0u) ||
      meta.pos != target_pos ||
      meta.gdp_conv_bytes != SessionStateAccess::GdpConvBytes(*state.session) ||
      meta.gdp_ssm_bytes != SessionStateAccess::GdpSsmBytes(*state.session)) {
    return refuse();
  }

  SessionStateAccess::SetFrontier(*state.session,
                                  static_cast<std::size_t>(target_pos), true);
  state.restoring = false;
  state.coverage.clear();
  state.expected.clear();
  return true;
}

bool NemoChonkCacheAdapter::Invalidate(cache::Slot& slot) noexcept {
  SlotState* resetting = nullptr;
  try {
    auto& state = As(slot);
    if (state.pending) {
      return false;
    }
    resetting = &state;
    state.BeforeRelease();
    std::string err;
    if (!engine_->Reset(*state.session, &err)) {
      state.failed = true;
      return false;
    }
    state.failed = false;
    state.restoring = false;
    state.expected.clear();
    state.coverage.clear();
    state.guard.AfterReset();
    return true;
  } catch (...) {
    if (resetting != nullptr) {
      resetting->failed = true;
    }
    return false;
  }
}

}  // namespace gufo::models::nemochonk
