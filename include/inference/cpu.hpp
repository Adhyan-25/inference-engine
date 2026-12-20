#pragma once

#include "session.hpp"
#include <vector>

namespace inference {

inline constexpr std::uint64_t default_memory_bytes = 1536ull << 20;
inline constexpr std::size_t context_limit = 4096;

struct Inspection {
    Status status;
    std::size_t layers, vocabulary;
    std::uint64_t weight_bytes, planned_load_bytes, memory_limit_bytes;
};

// Read and verify the external snapshot without materializing weights.
[[nodiscard]] Inspection inspect(const OpenOptions&) noexcept;

struct Report {
    std::vector<std::uint32_t> ids; // Committed non-stop IDs, including invisible bytes.
    std::vector<float> scores;    // Optional final raw projection, before masking.
    std::size_t prompt_tokens = 0;
    std::size_t chunk = 0;
    Status terminal = Status::ok;
};

// The caller owns the report. Read it only after generate returns.
[[nodiscard]] Status generate(Session&, const Request&, const Output&,
                              Report&, bool save_scores = false) noexcept;
void close(Session&) noexcept; // Idempotent logical close. Retain the handle through all calls.

} // namespace inference
