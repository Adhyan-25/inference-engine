#pragma once

#include "runtime/output/queue.hpp"

namespace inference::output {

// One CPU selection emits at most one slot of rendered text, including
// UTF-8 repair and any carry. A terminal may need its own additional slot.
class Credits {
    std::size_t byte_limit_, step_bytes_;
public:
    explicit Credits(std::size_t byte_limit = Queue::capacity * Queue::slot_bytes,
                     std::size_t step_bytes = Queue::slot_bytes)
        : byte_limit_(byte_limit), step_bytes_(step_bytes) {
        if (!step_bytes || step_bytes > Queue::slot_bytes || step_bytes > byte_limit ||
            byte_limit > Queue::capacity * Queue::slot_bytes)
            throw std::invalid_argument("unusable output credits");
    }

    bool permits(std::size_t free_slots, std::size_t queued_bytes,
                 bool text_and_terminal) const noexcept {
        return free_slots >= (text_and_terminal ? 2u : 1u) &&
               queued_bytes <= byte_limit_ - step_bytes_;
    }

    bool covers(std::size_t rendered_bytes) const noexcept {
        return rendered_bytes <= step_bytes_;
    }
};

} // namespace inference::output
