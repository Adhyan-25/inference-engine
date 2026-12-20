#pragma once

#include <cstdint>
#include <cstddef>
#include <stdexcept>

namespace inference::text {

inline void check_budget(std::size_t prompt_tokens, std::int32_t requested) {
    if (!prompt_tokens || requested <= 0 || prompt_tokens > 4096 ||
        static_cast<std::size_t>(requested) > 4096 - prompt_tokens)
        throw std::invalid_argument("request exceeds the context or has no output");
}

} // namespace inference::text
