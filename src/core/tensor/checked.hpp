#pragma once

#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace inference::checked {

inline std::size_t add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("byte offset overflow");
    return a + b;
}

inline std::size_t multiply(std::size_t a, std::size_t b) {
    if (a && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error("size overflow");
    return a * b;
}

inline std::size_t align_up(std::size_t value, std::size_t alignment) {
    if (!alignment || (alignment & (alignment - 1)))
        throw std::invalid_argument("expected power-of-two alignment");
    return add(value, alignment - 1) & ~(alignment - 1);
}

template<std::integral To, std::integral From>
To narrow(From value) {
    if (!std::in_range<To>(value)) throw std::overflow_error("integer out of range");
    return static_cast<To>(value);
}

} // namespace inference::checked
