#pragma once

#include "runtime/session/request.hpp"
#include "text/input.hpp"
#include <atomic>

namespace inference::runtime {

// One instance per session. The callback retains the request slot through
// generation and retirement. No client code is called with a mutex held.
class Admission {
    std::atomic_flag busy_{};
public:
    template<class Run>
    Status submit(const Request& request, const text::Codec& codec,
                  std::size_t available_bytes, Run&& run) noexcept {
        if (busy_.test_and_set()) return Status::busy;
        struct Release {
            std::atomic_flag& busy;
            ~Release() { busy.clear(); }
        } release{busy_};

        std::vector<std::uint32_t> ids;
        try {
            if ((request.input != Input::raw && request.input != Input::single_user)
                    || (request.input == Input::raw && request.prompt.empty())
                    || request.max_output_tokens <= 0 || request.max_output_tokens >= 4096)
                return Status::invalid_input;
            const auto size = text::rendered_bytes(request.prompt.size(),
                request.input == Input::single_user ? text::chat_overhead : 0);
            if (!text::valid_utf8(request.prompt)) return Status::invalid_input;
            text::reject_controls(request.prompt);
            if (text::tokenization_bytes(size) > available_bytes) return Status::out_of_memory;
            auto prompt = admit(request,codec);
            if (prompt.rendered.size() != size) return Status::backend_failure;
            ids = std::move(prompt.ids);
        } catch (const std::invalid_argument&) {
            return Status::invalid_input;
        } catch (const std::bad_alloc&) {
            return Status::out_of_memory;
        } catch (...) {
            return Status::backend_failure;
        }
        try {
            return run(std::move(ids),static_cast<std::size_t>(request.max_output_tokens));
        } catch (const std::bad_alloc&) {
            return Status::out_of_memory;
        } catch (...) {
            return Status::backend_failure;
        }
    }
};

} // namespace inference::runtime
