#include "script.hpp"
#include "../check.hpp"
#include <cstdio>
#include <cstdlib>
#include <new>

// This hook belongs only to the single-threaded fault-injection executable.
// Arm it for one allocation, then disarm before unwinding or checking results.
namespace {
std::size_t fail_at = 0;
}

void* operator new(std::size_t size) {
    if (fail_at && size >= fail_at) {
        fail_at = 0;
        throw std::bad_alloc{};
    }
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc{};
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() try {
    using namespace inference;
    using namespace lifecycle_fixture;
    runtime::Lifecycle life;
    constexpr std::array buckets{planning::Bucket{1,2u << 20}};
    planning::CpuPool tiny(1024,0,64,std::nullopt);
    fail_at = sizeof(output::Queue);
    rejects<std::length_error>([&] {
        life.run(tiny,{9707},1,buckets,65536,[](auto&){ CHECK(false); });
    });
    CHECK(fail_at && !tiny.claimed());
    fail_at = 0;

    planning::CpuPool pool(16u << 20,0,64,std::nullopt);
    unsigned callbacks = 0;
    const auto result = life.run(pool,{9707},1,buckets,65536,[&](auto& request) {
        auto ticket = request.execute(Decoder{},ScriptBackend{},[](auto){ return 32u; },
                                      [](auto){ return std::string(4096,'A'); });
        CHECK(ticket && request.commit(*ticket));
        CHECK(request.state().status == Status::length_limit);
        // Force the owned text copy in Queue::pop to fail after final commit.
        auto sink = [&](const auto&){ ++callbacks; return true; };
        fail_at = 4096;
        const bool delivered = request.deliver_one(sink);
        const bool injected = !fail_at;
        fail_at = 0;
        CHECK(injected && !delivered && !request.deliver_one(sink));
    });
    CHECK(!callbacks && !pool.claimed() && result.committed_ids == 1);
    CHECK(result.terminal == Status::length_limit && result.delivery == Status::output_failure);
    std::puts("PASS admission precedes queue heap allocation and failed output copy preserves terminal");
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
