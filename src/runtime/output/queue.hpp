#pragma once

#include "inference/session.hpp"
#include "text/stream/utf8.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <stdexcept>
#include <utility>

namespace inference::output {

struct NumberedEvent {
    std::uint64_t sequence;
    Event event;
};

// One queue per request. Serialize operations under the session's commit lock.
// Invoke client callbacks on the owned pop result after releasing the lock.
class Queue {
public:
    static constexpr std::size_t capacity = 16;
    static constexpr std::size_t slot_bytes = 4096;

    class Prepared {
        friend class Queue;
        std::uint64_t owner_;
        std::uint64_t serial_;
        std::size_t bytes_;
        Prepared(std::uint64_t owner, std::uint64_t serial, std::size_t bytes)
            : owner_(owner), serial_(serial), bytes_(bytes) {}
    public:
        std::size_t rendered_bytes() const noexcept { return bytes_; }
    };

    Queue() = default;
    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;

    std::size_t size() const noexcept { return size_; }
    std::size_t available() const noexcept { return capacity - size_; }
    std::size_t queued_bytes() const noexcept { return slot_lengths(0,size_); }
    bool has_carry() const noexcept {
        // Probe a copy. A stop would flush one replacement before its terminal.
        auto copy = decoder_;
        return !copy.finish([](std::string_view){ return false; });
    }
    std::uint64_t committed_ids() const noexcept { return ids_; }
    Status status() const noexcept { return status_; }

    // Stage one non-stop ID in unused slots. A new preparation supersedes any
    // earlier one. Lack of credit leaves the committed bytes and decoder intact.
    std::optional<Prepared> prepare(std::string_view bytes, Status after = Status::ok) {
        if (after != Status::ok && after != Status::length_limit)
            throw std::invalid_argument("expected non-stop ID or output limit");
        return stage(bytes, after, true);
    }

    std::optional<Prepared> prepare_finish(Status reason) {
        if (reason == Status::ok) throw std::invalid_argument("terminal status required");
        return stage({}, reason, false);
    }

    bool publish(Prepared&& prepared) noexcept {
        if (prepared.owner_ != owner_ || prepared.serial_ != serial_ || status_ != Status::ok)
            return false;
        ++serial_;
        if (pending_status_ == Status::cancelled) {
            // Preserve already delivered bytes and drop any queued text.
            size_ = 0;
            pending_size_ = 0;
        }
        if (pending_status_ != Status::ok) {
            auto& terminal = slot(pending_size_++);
            terminal.length = 0;
            terminal.status = pending_status_;
        }
        for (std::size_t i = 0; i < pending_size_; ++i)
            slot(i).sequence = ++sequence_;
        size_ += pending_size_;
        ids_ += pending_id_;
        decoder_ = pending_decoder_;
        status_ = pending_status_;
        return true;
    }

    bool finish(Status reason) {
        auto end = prepare_finish(reason);
        return end && publish(std::move(*end));
    }

    void discard_terminal_backlog() noexcept {
        if (status_ != Status::ok) size_ = 0;
    }

    std::optional<NumberedEvent> pop() {
        if (!size_) return std::nullopt;
        const auto& front = slots_[head_];
        NumberedEvent result{front.sequence, {front.status, {front.bytes.data(), front.length}}};
        head_ = (head_ + 1) % capacity;
        --size_;
        return result;
    }

private:
    struct Slot {
        std::array<char, slot_bytes> bytes;
        std::size_t length;
        std::uint64_t sequence;
        Status status;
    };
    // A new request can occupy the same address as a retired queue.
    inline static std::atomic<std::uint64_t> next_owner_{0};
    const std::uint64_t owner_ = next_owner_.fetch_add(1, std::memory_order_relaxed);
    std::array<Slot, capacity> slots_;
    std::size_t head_ = 0, size_ = 0, pending_size_ = 0;
    std::uint64_t ids_ = 0, sequence_ = 0, serial_ = 0;
    text::Utf8 decoder_, pending_decoder_;
    Status status_ = Status::ok, pending_status_ = Status::ok;
    bool pending_id_ = false;

    std::size_t slot_lengths(std::size_t offset, std::size_t count) const noexcept {
        std::size_t total = 0;
        for (std::size_t i = 0; i < count; ++i)
            total += slots_[(head_ + offset + i) % capacity].length;
        return total;
    }

    Slot& slot(std::size_t offset) noexcept {
        return slots_[(head_ + size_ + offset) % capacity];
    }

    std::optional<Prepared> stage(std::string_view bytes, Status after, bool id) noexcept {
        ++serial_;
        if (status_ != Status::ok || bytes.size() > capacity * slot_bytes) return std::nullopt;
        pending_decoder_ = decoder_;
        pending_size_ = 0;
        pending_id_ = id;
        pending_status_ = after;
        auto emit = [&](std::string_view scalar) {
            if (!pending_size_ || slot(pending_size_ - 1).length + scalar.size() > slot_bytes) {
                if (pending_size_ == available()) return false;
                auto& next = slot(pending_size_++);
                next.status = Status::ok;
                next.length = 0;
            }
            auto& next = slot(pending_size_ - 1);
            std::copy(scalar.begin(), scalar.end(), next.bytes.begin() + next.length);
            next.length += scalar.size();
            return true;
        };
        if (!pending_decoder_.append(bytes, emit)) return std::nullopt;
        if (after == Status::stopped || after == Status::length_limit) {
            if (!pending_decoder_.finish(emit)) return std::nullopt;
        } else if (after != Status::ok) {
            pending_decoder_ = {};
        }
        if (after != Status::ok && after != Status::cancelled && pending_size_ == available())
            return std::nullopt;
        return Prepared(owner_,serial_,slot_lengths(size_,pending_size_));
    }
};

} // namespace inference::output
