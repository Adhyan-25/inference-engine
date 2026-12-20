#pragma once

#include "runtime/session/generation.hpp"
#include <mutex>
#include <utility>

namespace inference::runtime {

// One per synchronous CPU session. The caller keeps the session and pool
// alive through all calls. Logical close seals admission without waiting for
// a decoder or an output callback (which can itself request close).
class Lifecycle {
public:
    struct Result {
        Status terminal;
        Status delivery = Status::ok;
        std::uint64_t committed_ids = 0;

        Status status() const noexcept {
            return delivery == Status::ok ? terminal : delivery;
        }
    };

    // One producer and one ordered reader. Finish all access to the borrowed
    // request before drive returns. Only owned events may outlive the request.
    class Request : private Generation {
        friend class Lifecycle;
    public:
        using Generation::Generation;
        using Generation::execute;
        using Generation::commit;
        using Generation::state;
        using Generation::disconnect;
        using Generation::delivery;

        // Transfer the result to a writer before doing any blocking I/O.
        std::optional<output::NumberedEvent> try_pull() { return pop(); }

        // Synchronous convenience for a serial, nonblocking sink only.
        template<class Sink>
        bool deliver_one(Sink&& sink) {
            const auto event = try_pull();
            if (!event) return false;
            try {
                if (sink(*event)) return true;
            } catch (...) {
                // A refused or throwing sink has already claimed the event.
            }
            disconnect();
            return false;
        }
    };

private:
    // Lock order is slot then generation. Only run() can release the slot.
    std::mutex mutex_;
    Request* active_ = nullptr; // Borrowed only under mutex_.
    bool closed_ = false;

public:
    bool cancel() {
        std::lock_guard lock(mutex_);
        return active_ && active_->cancel();
    }

    void close() {
        std::lock_guard lock(mutex_);
        closed_ = true;
        if (active_) active_->cancel();
    }

    template<class Drive>
    Result run(planning::CpuPool& pool, std::vector<std::uint32_t>&& prompt,
               std::size_t output, std::span<const planning::Bucket> choices,
               std::size_t overhead, Drive&& drive, output::Credits credits = output::Credits{}) {
        std::unique_lock lock(mutex_);
        if (active_) return {Status::busy};
        if (closed_) return {Status::cancelled};
        // Construct on the driver stack, avoiding a queue-sized heap
        // allocation before the pool admits the request. Declared after
        // lock so destruction returns all credits before the slot unlocks.
        Request request(pool,std::move(prompt),output,choices,overhead,credits);
        active_ = &request;
        lock.unlock();
        try {
            drive(request);
        } catch (...) {
            lock.lock();
            active_ = nullptr;
            throw;
        }
        lock.lock();
        active_ = nullptr;
        // An early return abandons any still-private step. Publication,
        // cancellation and final status are serialized by Generation.
        if (request.state().status == Status::ok) request.cancel();
        const auto state = request.state();
        return {state.status,request.delivery(),state.committed_ids};
    }
};

} // namespace inference::runtime
