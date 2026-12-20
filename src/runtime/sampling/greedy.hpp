#pragma once

#include "core/tensor/checked.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>

namespace inference::sampling {

struct Choice {
    std::uint32_t id;
    bool stop;
};

inline Choice greedy(std::span<const float> scores, std::span<const std::uint8_t> valid,
                     std::span<const std::uint32_t> stops) {
    if (valid.size() != scores.size()) throw std::invalid_argument("ID mask size");
    std::size_t best = scores.size();
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (!std::isfinite(scores[i])) throw std::domain_error("nonfinite raw score");
        if (valid[i] && (best == scores.size() || scores[i] > scores[best])) best = i;
    }
    if (best == scores.size()) throw std::invalid_argument("empty valid ID set");
    const auto id = checked::narrow<std::uint32_t>(best);
    return {id, std::ranges::find(stops, id) != stops.end()};
}

} // namespace inference::sampling
