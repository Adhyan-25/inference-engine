#pragma once

#include "core/tensor/checked.hpp"
#include "runtime/output/queue.hpp"
#include <mutex>
#include <span>

namespace inference::planning {

inline constexpr std::size_t kv_position_bytes = 2 * 24 * 2 * 64 * sizeof(std::uint16_t);

struct RequestShape {
    std::size_t prompt;
    std::size_t output;
    std::size_t id_capacity; // Already allocated, in uint32_t elements.
    std::size_t staging_bytes = 0; // Additional live host staging, zero on CPU.
    std::size_t overhead_bytes = 0; // Request metadata, alignment and allocator allowance.
};

struct Bucket {
    std::size_t chunk;
    std::size_t scratch_bytes; // Simultaneous decoder, sampling and other transient buffers.
};

struct RequestPlan {
    std::size_t prompt, output, positions, chunk;
    std::size_t kv_bytes, id_bytes, queue_bytes, scratch_bytes, staging_bytes;
    std::size_t incremental_bytes, total_bytes;
    bool reduced_chunk;
};

inline RequestPlan request_plan(RequestShape shape, Bucket bucket) {
    if (!shape.prompt || !shape.output || shape.prompt > 4096 ||
        shape.output > 4096 - shape.prompt || shape.id_capacity < shape.prompt ||
        !bucket.chunk || bucket.chunk > 4096 || !bucket.scratch_bytes)
        throw std::invalid_argument("invalid request shape or scratch bucket");
    const auto aligned = [](std::size_t bytes) { return checked::align_up(bytes,64); };
    const auto positions = shape.prompt + shape.output;
    const auto cache = aligned(checked::multiply(positions,kv_position_bytes));
    const auto ids = aligned(checked::multiply(shape.id_capacity,sizeof(std::uint32_t)));
    const auto queue = aligned(sizeof(output::Queue));
    const auto scratch = aligned(bucket.scratch_bytes);
    const auto staging = aligned(shape.staging_bytes);
    auto added = checked::add(cache,queue);
    added = checked::add(added,scratch);
    added = checked::add(added,staging);
    added = checked::add(added,aligned(shape.overhead_bytes));
    return {shape.prompt,shape.output,positions,bucket.chunk,cache,ids,queue,scratch,staging,
            added,checked::add(added,ids),false};
}

// A single physical CPU pool shared by every session using the same budget.
// Both limits use the same fixed baseline until all claims on this pool retire.
// Sum each live input vector's capacity rounded up separately to 64 bytes,
// including waiting requests. Recreate the pool before adding new input IDs.
// The process headroom snapshot already excludes these and resident storage.
class CpuPool {
    std::mutex mutex_;
    const std::size_t cap_, baseline_, id_budget_;
    const std::optional<std::size_t> headroom_;
    std::size_t active_ids_ = 0, incremental_ = 0;

    RequestPlan acquire(RequestShape shape, std::span<const Bucket> choices) {
        if (choices.empty()) throw std::invalid_argument("missing scratch plan");
        for (std::size_t i = 1; i < choices.size(); ++i)
            if (choices[i].chunk >= choices[i-1].chunk)
                throw std::invalid_argument("fallback must reduce chunk");
        std::lock_guard lock(mutex_);
        for (auto bucket : choices) {
            auto plan = request_plan(shape,bucket);
            if (plan.id_bytes > id_budget_ - active_ids_ ||
                plan.incremental_bytes > cap_ - baseline_ - incremental_ ||
                (headroom_ && plan.incremental_bytes > *headroom_ - incremental_)) continue;
            plan.reduced_chunk = bucket.chunk != choices.front().chunk;
            active_ids_ += plan.id_bytes;
            incremental_ += plan.incremental_bytes;
            return plan;
        }
        throw std::length_error("request exceeds CPU memory budget");
    }

    void release(const RequestPlan& plan) {
        std::lock_guard lock(mutex_);
        active_ids_ -= plan.id_bytes;
        incremental_ -= plan.incremental_bytes;
    }

public:
    CpuPool(std::size_t cap, std::size_t resident, std::size_t live_id_bytes,
            std::optional<std::size_t> headroom)
        : cap_(cap), baseline_(checked::add(resident,live_id_bytes)),
          id_budget_(live_id_bytes), headroom_(headroom) {
        if (baseline_ > cap) throw std::length_error("resident state exceeds CPU budget");
    }

    // Active claims include IDs that are also in baseline(). Never sum these.
    std::size_t claimed() {
        std::lock_guard lock(mutex_);
        return active_ids_ + incremental_;
    }

    std::size_t baseline() const noexcept { return baseline_; }

    // Construct this member before the actual request buffers. If allocation
    // fails, normal unwinding releases each buffer before returning its credits.
    class Reservation {
        CpuPool& pool_;
    public:
        const RequestPlan plan;
        Reservation(CpuPool& pool, RequestShape shape, std::span<const Bucket> choices)
            : pool_(pool), plan(pool.acquire(shape,choices)) {}
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
        ~Reservation() { pool_.release(plan); }
    };
};

} // namespace inference::planning
