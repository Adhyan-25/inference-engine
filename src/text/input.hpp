#pragma once

#include "core/tensor/checked.hpp"
#include "text/stream/utf8.hpp"

namespace inference::text {

inline constexpr std::size_t input_limit = 64 * 1024;
inline constexpr std::size_t rendered_limit = 128 * 1024;
// Fixed LF-delimited single-user template, excluding user bytes.
inline constexpr std::size_t chat_overhead = 148;

inline std::size_t rendered_bytes(std::size_t input, std::size_t framing) {
    if (input > input_limit || framing > rendered_limit - input)
        throw std::invalid_argument("request exceeds the byte limit");
    return input + framing;
}

// This allowance budgets private tokenizer work before the adapter is called.
// It is an estimate for the pinned vocabulary, not allocator enforcement.
inline std::size_t tokenization_bytes(std::size_t rendered) {
    if (rendered > rendered_limit) throw std::invalid_argument("rendered request too large");
    return checked::add(1u << 20,checked::multiply(rendered,256));
}

inline bool valid_utf8(std::string_view input) {
    // Invalid maximal subparts are replaced by the stream decoder. A valid
    // sequence (including a literal replacement character) round-trips exactly.
    Utf8 decoder;
    auto match = [&](std::string_view scalar) {
        if (!input.starts_with(scalar)) return false;
        input.remove_prefix(scalar.size());
        return true;
    };
    return decoder.append(input,match) && decoder.finish(match) && input.empty();
}

} // namespace inference::text
