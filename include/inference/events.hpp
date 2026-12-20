#pragma once

#include "session.hpp"
#include <utility>

namespace inference {

// Synchronous delivery of a single committed stream. The session chooses the
// winning terminal decision before calling finish, outside the session lock.
class Delivery {
    Output sink_;
    Status status_ = Status::ok;
    bool delivering_ = false;

    Status send(const Event& event) noexcept {
        delivering_ = true;
        try {
            if (!sink_ || !sink_(event)) status_ = Status::output_failure;
        } catch (...) {
            status_ = Status::output_failure;
        }
        delivering_ = false;
        return status_;
    }

public:
    explicit Delivery(Output sink) : sink_(std::move(sink)) {}
    Delivery(const Delivery&) = delete;
    Delivery& operator=(const Delivery&) = delete;
    Status status() const noexcept { return status_; }

    Status text(std::string bytes) noexcept {
        if (delivering_) return Status::busy;
        if (status_ != Status::ok || bytes.empty()) return status_;
        return send({Status::ok,std::move(bytes)});
    }

    Status finish(Status reason) noexcept {
        if (delivering_) return Status::busy;
        if (status_ != Status::ok) return status_;
        if (reason == Status::ok) return Status::invalid_input;
        status_ = reason;
        return send({reason,{}});
    }
};

} // namespace inference
