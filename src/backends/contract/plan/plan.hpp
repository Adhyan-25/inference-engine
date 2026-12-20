#pragma once

#include "core/tensor/checked.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace inference::plan {

enum class Op { embedding, block, final_norm, head };
enum class Owner { cpu, device };

struct Operation {
    Op op;
    std::size_t width; // dense FP32 output columns, head emits the last row only
    Owner owner = Owner::cpu;
    std::size_t temporary_bytes = 0; // worst case for the whole row bucket
    std::size_t alignment = alignof(float);
};

struct Step {
    std::uint64_t generation;
    std::span<const std::uint32_t> ids;
    std::size_t past = 0;
};

struct Interval {
    std::size_t begin, end; // half-open byte range relative to aligned scratch
};

struct BoundOp : Operation {
    Interval input, output, temporary; // empty input means external token IDs
};

struct Segment {
    Owner owner;
    std::span<const BoundOp> ops;
};

class Plan {
    std::uint64_t generation_;
    std::size_t max_rows_;
    std::size_t bytes_ = 0;
    std::size_t alignment_ = alignof(float);
    std::vector<BoundOp> ops_;
    std::vector<Segment> segments_;
    mutable std::atomic_flag active_{};

public:
    template<class Supports>
    Plan(std::uint64_t generation, std::span<const Operation> operations,
         std::size_t max_rows, Supports supports)
        : generation_(generation), max_rows_(max_rows) {
        if (operations.empty() || !max_rows || max_rows > 4096)
            throw std::invalid_argument("invalid execution bucket");
        // A provider can mutate the caller's operation array during a probe.
        const std::vector<Operation> snapshot(operations.begin(), operations.end());
        for (const auto& op : snapshot) {
            if (op.op < Op::embedding || op.op > Op::head ||
                (op.owner != Owner::cpu && op.owner != Owner::device) ||
                !op.width || op.alignment < alignof(float) || !supports(op))
                throw std::invalid_argument("unsupported operation");
            checked::align_up(0, op.alignment);
            alignment_ = std::max(alignment_, op.alignment);
        }

        // Each operation can have outstanding readers until its segment retires.
        // Keep intervals disjoint through the step, including internal temporaries.
        ops_.reserve(snapshot.size());
        auto reserve = [&](std::size_t bytes) {
            if (!bytes) return Interval{bytes_, bytes_};
            const auto begin = checked::align_up(bytes_, alignment_);
            bytes_ = checked::add(begin, bytes);
            return Interval{begin, bytes_};
        };
        Interval input{};
        for (const auto& op : snapshot) {
            const auto rows = op.op == Op::head ? 1 : max_rows_;
            const auto output = reserve(checked::multiply(checked::multiply(rows, op.width), sizeof(float)));
            ops_.push_back({op, input, output, reserve(op.temporary_bytes)});
            input = output;
        }
        std::span<const BoundOp> rest{ops_};
        while (!rest.empty()) {
            const auto owner = rest.front().owner;
            std::size_t count = 1;
            while (count < rest.size() && rest[count].owner == owner) ++count;
            segments_.push_back({owner, rest.first(count)});
            rest = rest.subspan(count);
        }
    }

    std::size_t scratch_bytes() const noexcept { return bytes_; }
    std::size_t alignment() const noexcept { return alignment_; }

    // A synchronous callback drains all readers before returning. An asynchronous
    // callback returns one fence callable for the segment, including side streams.
    // Either must drain before throwing. IDs and scratch stay live until run exits.
    template<class Dispatch>
    void run(const Step step, Dispatch&& dispatch) const {
        if (step.generation != generation_ || step.ids.empty() ||
            step.ids.size() > max_rows_ || step.past > 4096 - step.ids.size())
            throw std::invalid_argument("step outside bound plan");
        if (active_.test_and_set()) throw std::logic_error("plan still in use");
        struct Retire {
            std::atomic_flag& flag;
            ~Retire() { flag.clear(); }
        } retire{active_};
        for (const auto& segment : segments_) {
            if constexpr (std::is_void_v<decltype(dispatch(segment, step))>)
                dispatch(segment, step);
            else
                dispatch(segment, step)();
        }
    }
};

} // namespace inference::plan
