#pragma once

#include "runtime/output/credits.hpp"
#include "runtime/prefill/chunks.hpp"
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace inference::runtime {

// One owner for one admitted request. Keep the object and pool alive until
// execute() has returned, including when cancellation wins during computation.
class Generation {
    using Interval = cache::Interval;
    using Id = std::uint32_t;
    const std::vector<Id> prompt_;
    cache::Contiguous cache_;
    output::Queue queue_;
    const output::Credits credits_;
    Status delivery_ = Status::ok;
    mutable std::mutex mutex_;
    std::optional<Interval> active_;
    bool ready_ = false;
    std::optional<Id> selected_;
    std::optional<output::Queue::Prepared> staged_;

    void retire() noexcept {
        active_.reset();
        staged_.reset();
        selected_.reset();
        ready_ = false;
    }

    void fail(Status reason) {
        cache_.discard(*active_);
        retire();
        // Every dispatch reserves at least one slot for a possible failure.
        if (queue_.status() == Status::ok) queue_.finish(reason);
    }

    bool cancel_locked() {
        if (!queue_.finish(Status::cancelled)) return false;
        if (ready_) {
            cache_.discard(*active_);
            retire();
        }
        return true;
    }

    void disconnect_locked() {
        delivery_ = Status::output_failure;
        cancel_locked(); // A committed terminal wins even if still queued.
        queue_.discard_terminal_backlog();
    }

public:
    Generation(planning::CpuPool& pool, std::vector<Id>&& prompt, std::size_t output,
               std::span<const planning::Bucket> choices, std::size_t overhead,
               output::Credits credits = output::Credits{})
        : prompt_(std::move(prompt)),
          cache_(pool,{prompt_.size(),output,prompt_.capacity(),0,overhead},choices),
          credits_(credits) {}

    struct State {
        std::size_t valid;
        std::optional<Id> pending;
        std::uint64_t committed_ids;
        Status status;
        bool active;
        bool operator==(const State&) const = default;
    };
    State state() const {
        std::lock_guard lock(mutex_);
        return {cache_.valid(),cache_.pending(),queue_.committed_ids(),queue_.status(),active_.has_value()};
    }

    // Dispatch writes only the private interval. Selection and conversion to
    // token bytes also finish before this operation becomes eligible to commit.
    // Both callbacks run outside the lock and must not publish or consume state.
    template<class Decoder, class Backend, class Select, class Decode>
    std::optional<Interval> execute(const Decoder& decoder, Backend backend,
                                    Select select, Decode decode) {
        Interval interval;
        std::optional<Id> input;
        bool predict;
        {
            std::lock_guard lock(mutex_);
            if (active_ || queue_.status() != Status::ok) return {};
            // A normal ID or stop needs one slot. The last ID or a stop
            // flushing a partial scalar may need text plus a terminal.
            // active_ excludes a second producer until commit or discard.
            const bool final = queue_.committed_ids()+1 == cache_.plan().output;
            if (!credits_.permits(queue_.available(),queue_.queued_bytes(),
                                  final || queue_.has_carry())) return {};
            const auto first = cache_.valid();
            input = cache_.pending();
            if ((first >= prompt_.size()) != input.has_value())
                throw std::logic_error("inconsistent pending token");
            const auto count = input ? 1 : std::min(cache_.plan().chunk,prompt_.size()-first);
            predict = input || count == prompt_.size()-first;
            interval = cache_.begin(count);
            active_ = interval;
        }

        std::optional<Id> selected;
        std::string bytes;
        bool stopped = false;
        Status error = Status::ok;
        try {
            // Check the two components without overflowing their sum. The
            // interval is private and will be discarded on any failure.
            const auto budget = cache_.plan().scratch_bytes;
            const auto prefix = prefill::scratch(0,cache_.capacity());
            if (prefix > budget || decoder.scratch_bytes() > budget-prefix)
                throw std::bad_alloc{};
            const auto ids = input ? prefill::Tokens(&*input,1)
                                   : prefill::Tokens(prompt_).subspan(interval.first,interval.count);
            prefill::Cached<Backend> ops(std::move(backend),cache_,interval);
            auto scores = decoder.step(ids,ops,interval.first,predict);
            if (!cache_.ready(interval) || predict != scores.has_value())
                throw std::logic_error("incomplete step");
            if (scores) {
                const Id id = checked::narrow<Id>(select(scores->data()));
                stopped = id == 151643 || id == 151645;
                if (!stopped) {
                    if (id > 151642) throw std::domain_error("invalid output ID");
                    selected = id;
                    bytes = decode(id);
                }
            }
        } catch (const std::bad_alloc&) {
            error = Status::out_of_memory;
        } catch (...) {
            error = Status::backend_failure;
        }

        std::lock_guard lock(mutex_);
        if (queue_.status() != Status::ok || error != Status::ok) {
            fail(error);
            return {};
        }
        if (predict) {
            const auto limit = queue_.committed_ids()+1 == cache_.plan().output;
            staged_ = stopped ? queue_.prepare_finish(Status::stopped)
                              : queue_.prepare(bytes,limit ? Status::length_limit : Status::ok);
            if (!staged_ || !credits_.covers(staged_->rendered_bytes())) {
                fail(Status::output_failure);
                return {};
            }
            // The final ID still counts and its bytes are staged, but no
            // subsequent forward pass can consume it.
            if (limit) selected.reset();
        }
        selected_ = selected;
        ready_ = true;
        return interval;
    }

    bool commit(Interval interval) {
        std::lock_guard lock(mutex_);
        if (!ready_ || active_ != interval || queue_.status() != Status::ok ||
            !cache_.ready(interval)) return false;
        // No allocations or callbacks occur during the commit. A prepared
        // ticket stays private and valid until this lock publishes or cancels it.
        if (staged_ && !queue_.publish(std::move(*staged_))) {
            fail(Status::output_failure);
            return false;
        }
        cache_.commit(interval,selected_);
        retire();
        return true;
    }

    bool cancel() {
        std::lock_guard lock(mutex_);
        return cancel_locked();
    }

    void disconnect() {
        std::lock_guard lock(mutex_);
        disconnect_locked();
    }

    Status delivery() const {
        std::lock_guard lock(mutex_);
        return delivery_;
    }

    std::optional<output::NumberedEvent> pop() {
        std::lock_guard lock(mutex_);
        try {
            return queue_.pop();
        } catch (const std::bad_alloc&) {
            disconnect_locked();
            return {};
        }
    }
};

} // namespace inference::runtime
