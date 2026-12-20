#pragma once

#include "store/weights/model.hpp"
#include <optional>

namespace inference::planning {

// Already live on entry. Include the tokenizer's actual reservation if loaded.
struct Live {
    std::size_t tokenizer_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::size_t other_bytes = 0;
};

struct LoadPlan {
    std::size_t weight_bytes;
    std::size_t incremental_bytes;
    std::size_t peak_bytes;
};

// The source is already open. Reserve 1 MiB for its 290 tensor records,
// strings, shapes, 1173 tile digests and allocator overhead. Allow another
// 64 KiB for hash state, visitor and allocator overhead during conversion.
// These are explicit allowances for the pinned profile, not measured RSS.
inline constexpr std::size_t source_metadata = 1 << 20;
inline constexpr std::size_t load_overhead = 64 << 10;
inline constexpr std::size_t conversion_bytes = sizeof(float); // scalar straight into final storage

inline LoadPlan plan_bytes(std::size_t weights, Live live) {
    auto incremental = checked::add(weights, sizeof(weights::Model));
    incremental = checked::add(incremental, safetensors::tile_bytes);
    incremental = checked::add(incremental, conversion_bytes);
    incremental = checked::add(incremental, load_overhead);
    auto peak = checked::add(incremental, source_metadata);
    peak = checked::add(peak, live.tokenizer_bytes);
    peak = checked::add(peak, live.scratch_bytes);
    peak = checked::add(peak, live.other_bytes);
    return {weights, incremental, peak};
}

inline LoadPlan estimate(const safetensors::Source& source, Live live) {
    return plan_bytes(weights::detail::Directory(source.tensors()).bytes, live);
}

namespace detail {

struct Materializer {
    template<class Source>
    auto operator()(const Source& source, Live live, std::size_t cap,
                    std::optional<std::size_t> headroom, std::pmr::memory_resource& memory) const {
        return weights::detail::Storage<Source>(source, memory, [&](std::size_t bytes) {
            const auto plan = plan_bytes(bytes, live);
            if (plan.peak_bytes > cap || (headroom && plan.incremental_bytes > *headroom))
                throw std::length_error("insufficient capacity for weight load");
        });
    }
};
inline constexpr Materializer materialize;

} // namespace detail

// The explicit cap is required even if process headroom is unavailable.
inline weights::Model load(const safetensors::Source& source, Live live, std::size_t cap_bytes,
                           std::optional<std::size_t> headroom_bytes,
                           std::pmr::memory_resource& memory = *std::pmr::new_delete_resource()) {
    return detail::materialize(source, live, cap_bytes, headroom_bytes, memory);
}

} // namespace inference::planning
