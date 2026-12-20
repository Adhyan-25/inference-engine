#pragma once

#include "backends/contract/module.hpp"

namespace inference::bridge {

enum class Reason { skipped, missing, incompatible, allocation, startup, ready };

struct Probe {
    Reason reason;
    contract::Device device{nullptr, nullptr};
};

// The caller keeps the provider loaded for the lifetime of any returned device.
// finish_startup must retire all startup work before returning, even on failure.
template<class Provider>
[[nodiscard]] Probe probe(Provider& provider, bool enabled, std::uint32_t ordinal) {
    if (!enabled) return {Reason::skipped};
    const auto query = provider.discover();
    if (!query) return {Reason::missing};

    auto opened = contract::open_device(query, ordinal);
    auto status = opened.status;
    if (opened.device) status = provider.finish_startup(opened.device.get());
    switch (status) {
        case IE_OK: return {Reason::ready, std::move(opened.device)};
        case IE_INCOMPATIBLE: return {Reason::incompatible};
        case IE_OUT_OF_MEMORY: return {Reason::allocation};
        default: return {Reason::startup};
    }
}

} // namespace inference::bridge
