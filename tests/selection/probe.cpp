#include "../check.hpp"
#include "backends/bridge/probe.hpp"
#include "inference/session.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>

using inference::Backend;
using inference::bridge::Reason;
using namespace std::chrono_literals;

struct ie_device { std::atomic<int> releases{0}; };

enum class Fault { none, missing, malformed, allocation, delayed_failure };

struct Fake {
    Fault fault;
    ie_device device;
    int discoveries = 0, queries = 0, opens = 0, startups = 0;
    std::promise<void> started, complete;

    explicit Fake(Fault fault) : fault(fault) {}
    ie_query_fn discover();
    std::int32_t finish_startup(ie_device* handle) {
        CHECK(handle == &device);
        ++startups;
        if (fault != Fault::delayed_failure) return IE_OK;
        started.set_value();
        complete.get_future().wait();
        return IE_FAILURE;
    }
};

// The C module query has no context argument. Bind this fake on the probing thread.
static thread_local Fake* module;

extern "C" std::int32_t IE_CALL fake_open(std::uint32_t ordinal, ie_device** out) noexcept {
    ++module->opens;
    if (ordinal != 3) return IE_FAILURE;
    *out = &module->device;
    return module->fault == Fault::allocation ? IE_OUT_OF_MEMORY : IE_OK;
}

extern "C" void IE_CALL fake_release(ie_device* handle) noexcept {
    ++handle->releases;
}

extern "C" std::int32_t IE_CALL ie_module_query(std::uint32_t version, std::uint32_t capacity,
                                              void* out) noexcept {
    ++module->queries;
    if (version != IE_MODULE_V1 || capacity < sizeof(ie_module_v1) || !out) return IE_FAILURE;
    auto& table = *static_cast<ie_module_v1*>(out);
    table = {IE_MODULE_V1, sizeof(table), fake_open, fake_release};
    if (module->fault == Fault::malformed) --table.size_bytes;
    return IE_OK;
}

ie_query_fn Fake::discover() {
    ++discoveries;
    module = this;
    return fault == Fault::missing ? nullptr : ie_module_query;
}

// One candidate, with policy kept outside the bridge.
struct Selection {
    inference::bridge::Probe probe;
    bool cpu;
};

static Selection select_backend(Fake& provider, Backend request, bool cpu_fits = true) {
    auto result = inference::bridge::probe(provider, request != Backend::cpu, 3);
    const bool cpu = !result.device && request != Backend::cuda && cpu_fits;
    return {std::move(result), cpu};
}

static void check_failure(Fault fault, Reason reason, int queries, int opens) {
    for (auto request : {Backend::automatic, Backend::cuda}) {
        Fake provider(fault);
        auto result = select_backend(provider, request);
        CHECK(result.probe.reason == reason && !result.probe.device);
        CHECK(result.cpu == (request == Backend::automatic));
        CHECK(provider.discoveries == 1 && provider.queries == queries);
        CHECK(provider.opens == opens && provider.startups == 0);
        CHECK(provider.device.releases == opens);
    }
}

static void check_delayed_failure(Backend request) {
    Fake provider(Fault::delayed_failure);
    auto started = provider.started.get_future();
    auto opening = std::async(std::launch::async, [&]{ return select_backend(provider, request); });
    const auto entered = started.wait_for(5s);
    const auto busy = opening.wait_for(0s);
    const auto releases = provider.device.releases.load();
    provider.complete.set_value(); // unblock before checking, even if the test fails
    auto result = opening.get();
    CHECK(entered == std::future_status::ready && busy == std::future_status::timeout);
    CHECK(releases == 0 && provider.device.releases == 1);
    CHECK(result.probe.reason == Reason::startup && !result.probe.device);
    CHECK(result.cpu == (request == Backend::automatic));
}

int main() {
    Fake bypass(Fault::none);
    auto cpu = select_backend(bypass, Backend::cpu);
    CHECK(cpu.cpu && cpu.probe.reason == Reason::skipped && !cpu.probe.device);
    CHECK(bypass.discoveries == 0 && bypass.queries == 0 && bypass.opens == 0);
    Fake missing(Fault::missing);
    CHECK(!select_backend(missing, Backend::automatic, false).cpu);

    check_failure(Fault::missing, Reason::missing, 0, 0);
    check_failure(Fault::malformed, Reason::incompatible, 1, 0);
    check_failure(Fault::allocation, Reason::allocation, 1, 1);
    for (auto request : {Backend::automatic, Backend::cuda}) {
        check_delayed_failure(request);
        Fake provider(Fault::none);
        {
            auto result = select_backend(provider, request);
            CHECK(!result.cpu && result.probe.reason == Reason::ready);
            CHECK(result.probe.device.get() == &provider.device);
            CHECK(provider.startups == 1 && provider.device.releases == 0);
        }
        CHECK(provider.device.releases == 1);
    }
    std::puts("PASS simulated provider: CPU bypass, missing, malformed, partial allocation, "
              "delayed completion, fallback and forced device. CUDA hardware probe pending.");
}
