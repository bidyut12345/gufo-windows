#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/cache/types.hpp"
#include "src/core/hip/session_state.hpp"
#include "src/models/nemochonk/engine.hpp"

namespace gufo::models::nemochonk {

inline constexpr cache::Rows kRowsPerChunk = 256;
inline constexpr std::string_view kStateAbi = "nemochonk-rocm-session-v1";
inline constexpr std::uint32_t kStateMetaMagic = 0x4E43484Bu;  // "NCHK"
inline constexpr std::uint32_t kStateMetaVersion = 1;

struct alignas(8) StateMeta {
  std::uint32_t magic{0};
  std::uint32_t version{0};
  std::uint32_t n_layer{0};
  std::uint32_t n_gdp{0};
  std::uint32_t n_mqa{0};
  std::uint32_t n_vocab{0};
  std::uint32_t head_dim_k{0};
  std::uint32_t head_dim_v{0};
  std::uint32_t indexer_head_size{0};
  std::uint32_t has_mtp{0};
  std::uint64_t pos{0};
  std::uint64_t gdp_conv_bytes{0};
  std::uint64_t gdp_ssm_bytes{0};
};
static_assert(sizeof(StateMeta) == 64);

enum class StateComponentKind {
  kMeta,
  kLogits,
  kGdpConv,
  kGdpSsm,
  kMqaKey,
  kMqaValue,
  kMqaIdxKey,
  kMtpLastH,
  kMtpKey,
  kMtpValue,
  kMtpIdxKey,
};

inline constexpr bool IsMtpAppendComponent(StateComponentKind kind) noexcept {
  return kind == StateComponentKind::kMtpKey ||
         kind == StateComponentKind::kMtpValue ||
         kind == StateComponentKind::kMtpIdxKey;
}

struct StateComponent {
  cache::ComponentDescriptor descriptor;
  StateComponentKind kind{StateComponentKind::kMeta};
  std::uint32_t mqa_slot{0};
};

class StateLayout {
public:
  StateLayout(const NemoChonkConfig& cfg, std::uint32_t max_context,
              std::size_t gdp_conv_bytes, std::size_t gdp_ssm_bytes,
              bool has_mtp = false);

  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  [[nodiscard]] const std::vector<StateComponent>& Components() const noexcept {
    return components_;
  }
  [[nodiscard]] const std::vector<cache::ComponentDescriptor>& Descriptors()
      const noexcept {
    return descriptors_;
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      std::size_t pos) const;
  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const;

private:
  std::uint32_t max_context_{0};
  std::vector<StateComponent> components_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

struct SessionStateAccess {
  static std::size_t Position(const Session& s) noexcept { return s.pos_; }
  static std::size_t MtpPosition(const Session& s) noexcept {
    return s.mtp_pos_;
  }
  static bool HasMtp(const Session& s) noexcept { return s.has_mtp_; }
  static std::size_t MtpLastHBytes(const Session& s) noexcept {
    return s.mtp_last_h_bytes_;
  }
  static bool Valid(const Session& s) noexcept { return s.valid_; }
  static const mem::SessionState& State(const Session& s) noexcept {
    return *s.state_;
  }
  static mem::SessionState& State(Session& s) noexcept { return *s.state_; }
  static const StateIds& Ids(const Session& s) noexcept { return s.ids_; }
  static std::span<const float> Logits(const Session& s) noexcept {
    return s.logits_;
  }
  static std::vector<float>& LogitsVec(Session& s) noexcept {
    return s.logits_;
  }
  static std::uint32_t VocabSize(const Session& s) noexcept {
    return s.n_vocab_;
  }
  static std::size_t GdpConvBytes(const Session& s) noexcept {
    return s.gdp_conv_bytes_;
  }
  static std::size_t GdpSsmBytes(const Session& s) noexcept {
    return s.gdp_ssm_bytes_;
  }
  static void SetHooks(Session& s, SessionHooks* hooks) noexcept {
    s.hooks_ = hooks;
  }
  static void SetFrontier(Session& s, std::size_t pos, bool valid) noexcept {
    s.pos_ = pos;
    s.mtp_pos_ = (s.has_mtp_ && pos > 0) ? (pos - 1) : 0;
    s.valid_ = valid;
    s.logits_stale_ = s.logits_.empty();
  }
  static void PrepareRestore(Session& s, std::size_t rows, std::string* error) {
    s.PrepareRestore(rows, error);
  }
  static void PrepareRestore(Session& s, std::size_t trunk_rows,
                             std::size_t mtp_rows, std::string* error) {
    s.PrepareRestore(trunk_rows, mtp_rows, error);
  }
};

}  // namespace gufo::models::nemochonk
