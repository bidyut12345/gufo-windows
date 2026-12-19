#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <span>
#include <stdexcept>
#include <utility>

namespace gufo::models::nemochonk {

enum class DraftDecision { kAccept, kReject, kStop };

inline constexpr std::size_t kMtpCandidates = 64;

struct MtpCandidateLogits {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> logits{};
  std::size_t size{0};
};

struct MtpProposal {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> probabilities{};
  std::size_t size{0};
  sampling::TokenId token{0};
  float probability{0.0F};
};

[[nodiscard]] inline MtpCandidateLogits ExtractTopKCandidates(
    std::span<const float> logits) {
  std::array<std::pair<float, sampling::TokenId>, kMtpCandidates> top{};
  std::size_t filled = 0;
  std::size_t min_pos = 0;
  float min_val = 0.0F;
  const auto update_min = [&] {
    min_pos = 0;
    min_val = top[0].first;
    for (std::size_t j = 1; j < filled; ++j) {
      if (top[j].first < min_val ||
          (top[j].first == min_val && top[j].second > top[min_pos].second)) {
        min_pos = j;
        min_val = top[j].first;
      }
    }
  };
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (!std::isfinite(v)) {
      continue;
    }
    const auto tok = static_cast<sampling::TokenId>(i);
    if (filled < kMtpCandidates) {
      top[filled++] = {v, tok};
      if (filled == kMtpCandidates) {
        update_min();
      }
      continue;
    }
    if (v > min_val || (v == min_val && tok < top[min_pos].second)) {
      top[min_pos] = {v, tok};
      update_min();
    }
  }
  std::sort(top.begin(), top.begin() + static_cast<std::ptrdiff_t>(filled),
            [](const auto& a, const auto& b) {
              return a.first != b.first ? a.first > b.first
                                        : a.second < b.second;
            });
  MtpCandidateLogits out;
  out.size = filled;
  for (std::size_t i = 0; i < filled; ++i) {
    out.logits[i] = top[i].first;
    out.ids[i] = top[i].second;
  }
  return out;
}

/// The proposal has bounded support; the target distribution stays complete.
/// Integer probability masses sum to 2^24, so the exported F32 q sums to
/// exactly one and is exactly the distribution used to draw the proposal.
[[nodiscard]] inline MtpProposal SampleMtpProposal(
    const MtpCandidateLogits& candidates, const sampling::SamplerState& sampler,
    std::uint64_t* rng) {
  if (candidates.size == 0 || candidates.size > kMtpCandidates) {
    throw std::invalid_argument("nemochonk: invalid MTP candidate count");
  }
  const auto distribution =
      sampler.Distribution(std::span(candidates.logits).first(candidates.size),
                           std::span(candidates.ids).first(candidates.size));
  constexpr std::uint32_t kUnits = 1U << 24;
  std::array<std::uint32_t, kMtpCandidates> mass{};
  MtpProposal proposal;
  proposal.size = distribution.entries().size();
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    const auto& entry = distribution.entries()[i];
    proposal.ids[i] = candidates.ids[entry.token];
    mass[i] = static_cast<std::uint32_t>(std::floor(entry.value * kUnits));
    total += mass[i];
  }
  mass[0] += kUnits - total;
  const auto draw = static_cast<std::uint32_t>(sampling::Uniform(rng) * kUnits);
  std::uint32_t cumulative = 0;
  bool selected = false;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    proposal.probabilities[i] = static_cast<float>(mass[i]) / kUnits;
    cumulative += mass[i];
    if (!selected && draw < cumulative) {
      proposal.token = proposal.ids[i];
      proposal.probability = proposal.probabilities[i];
      selected = true;
    }
  }
  return proposal;
}

struct MtpVerification {
  sampling::TokenId token{0};
  bool accepted{false};
};

/// The same FP64 target distribution drives AR draws, support, acceptance,
/// and residual correction. Only proposal q uses the compact F32 masses.
[[nodiscard]] inline MtpVerification VerifyMtpProposal(
    std::span<const float> logits, const MtpProposal& proposal,
    sampling::SamplerState& sampler) {
  const std::size_t vocab = logits.size();
  if (proposal.size == 0 || proposal.size > kMtpCandidates ||
      proposal.token >= vocab || !std::isfinite(proposal.probability) ||
      proposal.probability <= 0.0F || proposal.probability > 1.0F) {
    throw std::invalid_argument("nemochonk: invalid MTP proposal");
  }
  double total = 0.0;
  double selected = 0.0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    if (proposal.ids[i] >= vocab ||
        !std::isfinite(proposal.probabilities[i]) ||
        proposal.probabilities[i] < 0.0F) {
      throw std::invalid_argument("nemochonk: invalid MTP proposal mass");
    }
    total += proposal.probabilities[i];
    if (proposal.ids[i] == proposal.token) {
      selected += proposal.probabilities[i];
    }
  }
  if (total != 1.0 || selected != proposal.probability) {
    throw std::invalid_argument(
        "nemochonk: MTP proposal masses do not match the draw");
  }
  const auto target = sampler.Distribution(logits);
  if (sampler.Uniform() * proposal.probability <
      target.probability(proposal.token)) {
    return {proposal.token, true};
  }
  return {target.SampleResidual(
              std::span(proposal.ids).first(proposal.size),
              std::span(proposal.probabilities).first(proposal.size),
              sampler.mutable_rng_state()),
          false};
}

/// The draft is deterministic, so an exact target sample decides acceptance.
/// A rejected draw is deferred to the next cycle: restore its RNG so that
/// stopping at this prefix consumes exactly the draws made by ordinary decode.
template<typename IsStop>
[[nodiscard]] DraftDecision VerifyDraft(std::span<const float> logits,
                                        std::int32_t draft,
                                        sampling::SamplerState& sampler,
                                        IsStop is_stop) {
  const auto rng = sampler.rng_state();
  const auto token = sampler.Sample(logits);
  if (is_stop(static_cast<std::int32_t>(token))) {
    return DraftDecision::kStop;
  }
  if (token != static_cast<sampling::TokenId>(draft)) {
    sampler.SetRngState(rng);
    return DraftDecision::kReject;
  }
  sampler.Accept(token);
  return DraftDecision::kAccept;
}

}  // namespace gufo::models::nemochonk
