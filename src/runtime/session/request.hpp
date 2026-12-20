#pragma once

#include "inference/events.hpp"
#include "text/limits.hpp"
#include "text/prompt.hpp"

namespace inference::runtime {

inline text::Prompt admit(const Request& request, const text::Codec& codec) {
    if (request.max_output_tokens <= 0 || request.max_output_tokens > 4096)
        throw std::invalid_argument("invalid output limit");
    text::Format format;
    switch (request.input) {
        case Input::raw: format = text::Format::raw; break;
        case Input::single_user: format = text::Format::single_user; break;
        default: throw std::invalid_argument("invalid prompt format");
    }
    auto prompt = text::prepare(codec, request.prompt, format);
    text::check_budget(prompt.ids.size(),request.max_output_tokens);
    return prompt;
}

// The caller supplies only committed tokens. Stop IDs never reach detokenization.
template<class Decode>
Status deliver(Delivery& out, std::uint32_t id, bool limit_reached, Decode&& decode) noexcept {
    if (out.status() != Status::ok) return out.status();
    if (id == 151643 || id == 151645) return out.finish(Status::stopped);
    if (id > 151642) return out.finish(Status::backend_failure);
    try {
        auto state = out.text(decode(id));
        if (state != Status::ok) return state;
    } catch (const std::bad_alloc&) {
        return out.finish(Status::out_of_memory);
    } catch (...) {
        return out.finish(Status::backend_failure);
    }
    return limit_reached ? out.finish(Status::length_limit) : Status::ok;
}

} // namespace inference::runtime
