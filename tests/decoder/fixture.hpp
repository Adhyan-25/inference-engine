#pragma once

#include "../fixtures/read.hpp"
#include "models/qwen2/decoder.hpp"

namespace fixture {
inline inference::qwen2::Model model(const std::string& name) {
    Weights source(name == "asymmetric" ? name : "identity");
    auto table = source.take(64,32);
    if (name == "tie" || name == "masked") std::ranges::fill(table.row(4),2.f);
    if (name == "masked") std::ranges::fill(table.row(63),3.f);
    std::vector<inference::qwen2::Block> blocks;
    for (int i=0; i<2; ++i)
        blocks.push_back({source.take(1,32), source.take(32,32), source.take(1,32),
                          source.take(16,32), source.take(1,16), source.take(16,32),
                          source.take(1,16), source.take(32,32), source.take(1,32),
                          source.take(48,32), source.take(48,32), source.take(32,48)});
    auto gain = source.take(1,32);
    source.finish();
    return {std::move(table), std::move(blocks), std::move(gain), 8};
}

constexpr std::array<std::uint32_t,6> prefix{3,17,5,29,17,61};
constexpr std::array<std::uint32_t,2> stops{62,63};
} // namespace fixture
