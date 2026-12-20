#pragma once

#include <bit>
#include <chrono>
#include <climits>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace inference::platform {

struct Representation {
    unsigned address_bits = sizeof(void*) * CHAR_BIT;
    unsigned byte_bits = CHAR_BIT;
    bool little = std::endian::native == std::endian::little;
    bool binary32 = sizeof(float) == 4 && std::numeric_limits<float>::is_iec559;
    bool supported() const { return address_bits == 64 && byte_bits == 8 && little && binary32; }
};

using Bytes = std::optional<std::uint64_t>;
struct Host {
    std::string_view build_target;
    std::string_view os;
    std::string_view host_cpu = "unknown";
    std::string_view process_cpu = "unknown";
    Representation representation;
    bool steady_clock = std::chrono::steady_clock::is_steady;
    std::optional<bool> avx2;
    Bytes available_ram;
    Bytes available_commit;
    Bytes process_headroom;
    Bytes job_limit;
    Bytes cap;

    // A preliminary upper bound. Reservation can still fail, especially for
    // shared job limits whose current aggregate usage is unavailable.
    Bytes budget() const;
    std::optional<bool> fits(std::uint64_t required) const;
};

struct ProbeOptions {
    Bytes cap = {};
    bool counters = true;
    bool optional_features = true;
};

Host probe(ProbeOptions options = {}, Representation representation = {});

} // namespace inference::platform
