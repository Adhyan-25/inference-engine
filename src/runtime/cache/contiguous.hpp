#pragma once

#include "core/numeric/precision.hpp"
#include "core/tensor/matrix.hpp"
#include "runtime/planning/request.hpp"
#include <memory_resource>

namespace inference::cache {

enum class Plane : unsigned { key, value };

struct Interval {
    std::uint64_t epoch, operation;
    std::size_t first, count;
    bool operator==(const Interval&) const = default;
};

// One allocation per admitted request. The commit owner serializes writes,
// publication and cancellation. Its pool and memory resource outlive the cache.
class Contiguous {
    static constexpr std::size_t layers = 24, heads = 2, channels = 64;
    static_assert(2*layers*heads*channels*sizeof(std::uint16_t) == planning::kv_position_bytes);

    static std::uint64_t next_epoch() {
        static std::atomic<std::uint64_t> last{0};
        auto old = last.load();
        do {
            if (old == UINT64_MAX) throw std::overflow_error("request epoch exhausted");
        } while (!last.compare_exchange_weak(old,old+1));
        return old+1;
    }

    struct Free {
        std::pmr::memory_resource& memory;
        std::size_t bytes;
        void operator()(std::uint16_t* data) const { memory.deallocate(data,bytes,64); }
    };

    planning::CpuPool::Reservation reservation_;
    const std::uint64_t epoch_ = next_epoch();
    std::unique_ptr<std::uint16_t[],Free> storage_;
    std::uint64_t serial_ = 0;
    std::size_t valid_ = 0, written_layers_ = 0;
    std::optional<std::uint32_t> pending_;
    std::optional<Interval> active_;

    std::size_t offset(Plane plane, std::size_t layer, std::size_t head, std::size_t pos) const {
        const auto p = static_cast<unsigned>(plane);
        if (p > 1 || layer >= layers || head >= heads || pos >= capacity())
            throw std::out_of_range("invalid cache location");
        return (((p*layers + layer)*heads + head)*capacity() + pos)*channels;
    }
    void require(Interval interval) const {
        if (active_ != interval) throw std::logic_error("stale cache interval");
    }

public:
    Contiguous(planning::CpuPool& pool, planning::RequestShape shape,
               std::span<const planning::Bucket> buckets,
               std::pmr::memory_resource& memory = *std::pmr::new_delete_resource())
        : reservation_(pool,shape,buckets),
          storage_(static_cast<std::uint16_t*>(memory.allocate(plan().kv_bytes,64)),
                   Free{memory,plan().kv_bytes}) {}

    const planning::RequestPlan& plan() const noexcept { return reservation_.plan; }
    std::uint64_t epoch() const noexcept { return epoch_; }
    std::size_t capacity() const noexcept { return plan().positions; }
    std::size_t valid() const noexcept { return valid_; }
    std::optional<std::uint32_t> pending() const noexcept { return pending_; }

    Interval begin(std::size_t count) {
        if (active_) throw std::logic_error("cache write in flight");
        if (!count || count > plan().chunk || count > capacity()-valid_)
            throw std::out_of_range("write exceeds cache interval");
        if (serial_ == UINT64_MAX) throw std::overflow_error("operation exhausted");
        written_layers_ = 0;
        active_ = Interval{epoch_,++serial_,valid_,count};
        return *active_;
    }

    // Rotated K and unrotated V arrive in [position, KV head * channel] order.
    // Publish no part of a layer until every FP16 conversion has succeeded.
    void stage(Interval interval, std::size_t layer, const tensor::Matrix& rotated_keys,
               const tensor::Matrix& values) {
        require(interval);
        if (layer != written_layers_ || layer >= layers)
            throw std::logic_error("unexpected cache layer");
        if (rotated_keys.rows() != interval.count || values.rows() != interval.count ||
            rotated_keys.cols() != heads*channels || values.cols() != heads*channels)
            throw std::invalid_argument("cache tile dimensions");
        for (auto plane : {Plane::key,Plane::value}) {
            const auto& matrix = plane == Plane::key ? rotated_keys : values;
            for (std::size_t h = 0; h < heads; ++h)
                for (std::size_t r = 0; r < interval.count; ++r) {
                    auto input = matrix.row(r).subspan(h*channels,channels);
                    auto dest = storage_.get()+offset(plane,layer,h,interval.first+r);
                    std::ranges::transform(input,dest,numeric::to_half);
                }
        }
        ++written_layers_;
    }

    // Borrow only for the current operation. No alias survives retirement.
    std::span<const std::uint16_t> read(std::uint64_t epoch, Plane plane, std::size_t layer,
                                        std::size_t head, std::size_t position) const {
        if (epoch != epoch_ || position >= valid_) throw std::out_of_range("uncommitted cache row");
        return {storage_.get()+offset(plane,layer,head,position),channels};
    }

    std::span<const std::uint16_t> working(Interval interval, Plane plane, std::size_t layer,
                                           std::size_t head, std::size_t position) const {
        require(interval);
        if (layer >= written_layers_ || position >= interval.first+interval.count)
            throw std::out_of_range("unwritten cache row");
        return {storage_.get()+offset(plane,layer,head,position),channels};
    }

    bool ready(Interval interval) const noexcept { return active_ == interval && written_layers_ == layers; }

    bool commit(Interval interval, std::optional<std::uint32_t> pending) noexcept {
        if (!ready(interval)) return false;
        valid_ += interval.count;
        pending_ = pending;
        active_.reset();
        return true;
    }

    bool discard(Interval interval) noexcept {
        if (active_ != interval) return false;
        active_.reset();
        return true;
    }
};

} // namespace inference::cache
