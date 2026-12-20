#include "runtime/planning/request.hpp"
#include "../check.hpp"
#include <cstdio>
#include <thread>
#include <vector>

using namespace inference::planning;
using Claim = CpuPool::Reservation;

int main() {
    constexpr auto weights = 988'065'536u;
    constexpr std::array fixed{Bucket{32,5'000'003}};
    constexpr RequestShape request{17,3,21,65,127};
    auto plan = request_plan(request,fixed[0]);
    CHECK(plan.prompt == 17 && plan.output == 3 && plan.positions == 20);
    CHECK(plan.id_bytes == 128 && plan.staging_bytes == 128);
    CHECK(plan.queue_bytes >= 16*4096 && plan.queue_bytes % 64 == 0);
    CHECK(plan.scratch_bytes == 5'000'064 && plan.kv_bytes == 245'760);
    CHECK(plan.incremental_bytes == plan.queue_bytes + 245'760 + 5'000'064 + 128 + 128);
    CHECK(plan.total_bytes == plan.incremental_bytes + 128);
    auto cap = weights + plan.total_bytes;
    CpuPool short_cap(cap-1,weights,plan.id_bytes,std::nullopt);
    CpuPool short_ram(cap,weights,plan.id_bytes,plan.incremental_bytes-1);
    for (auto* pool : {&short_cap,&short_ram}) {
        rejects<std::length_error>([&]{ Claim hold(*pool,request,fixed); });
        CHECK(pool->claimed() == 0);
    }

    CpuPool pool(cap,weights,plan.id_bytes,plan.incremental_bytes);
    {
        Claim first(pool,request,fixed);
        CHECK(!first.plan.reduced_chunk && pool.claimed() == plan.total_bytes);
        bool refused = false;
        std::thread second([&] {
            try { Claim other(pool,request,fixed); }
            catch (const std::length_error&) { refused = true; }
        });
        second.join();
        CHECK(refused && pool.claimed() == plan.total_bytes);
    }
    CHECK(pool.claimed() == 0);
    // Waiting requests keep their IDs live, even on a failed submission.
    const auto both_ids = 2*plan.id_bytes;
    CpuPool waiting(cap+plan.id_bytes-1,weights,both_ids,plan.incremental_bytes);
    rejects<std::length_error>([&]{ Claim hold(waiting,request,fixed); });
    CHECK(waiting.claimed() == 0 && waiting.baseline() == weights+both_ids);
    CpuPool exact(cap+plan.id_bytes,weights,both_ids,plan.incremental_bytes);
    {
        Claim hold(exact,request,fixed);
        CHECK(exact.baseline()+hold.plan.incremental_bytes == cap+plan.id_bytes);
    }
    CHECK(exact.baseline() == weights+both_ids);
    auto pair_cap = weights+2*plan.total_bytes;
    auto pair_ram = 2*plan.incremental_bytes;
    CpuPool cap_only(pair_cap-1,weights,both_ids,pair_ram);
    CpuPool ram_only(pair_cap,weights,both_ids,pair_ram-1);
    CpuPool ids_only(pair_cap,weights,plan.id_bytes,pair_ram);
    for (auto* limited : {&cap_only,&ram_only,&ids_only}) {
        Claim first(*limited,request,fixed);
        rejects<std::length_error>([&]{ Claim second(*limited,request,fixed); });
        CHECK(limited->claimed() == plan.total_bytes);
    }
    CpuPool both(pair_cap,weights,both_ids,pair_ram);
    {
        Claim first(both,request,fixed), second(both,request,fixed);
        CHECK(both.claimed() == 2*plan.total_bytes);
    }
    CHECK(both.claimed() == 0 && both.baseline() == weights+both_ids);
    std::puts("PASS waiting IDs stay charged, two exact claims, independent cap, headroom and ID limits");
    struct Buffers {
        Claim reservation;
        std::vector<std::byte> cache;
        inference::output::Queue queue;
        std::vector<std::byte> scratch;
        Buffers(CpuPool& pool, RequestShape shape, Bucket bucket, bool fail)
            : reservation(pool,shape,{&bucket,1}), cache(reservation.plan.kv_bytes),
              scratch(fail ? throw std::bad_alloc{} : reservation.plan.scratch_bytes) {}
    };
    rejects<std::bad_alloc>([&]{ Buffers failed(pool,request,fixed[0],true); });
    CHECK(pool.claimed() == 0);
    {
        Buffers retry(pool,request,fixed[0],false);
        CHECK(retry.scratch.size() == plan.scratch_bytes);
    }
    CHECK(pool.claimed() == 0);

    constexpr std::array fallback{fixed[0],Bucket{16,2'500'000},Bucket{1,1'000'000}};
    CpuPool small(weights+request_plan(request,fallback.back()).total_bytes,weights,plan.id_bytes,std::nullopt);
    rejects<std::length_error>([&]{ Claim unchanged(small,request,fixed); });
    Claim reported(small,request,fallback);
    CHECK(reported.plan.chunk == 1 && reported.plan.reduced_chunk);
    CHECK(reported.plan.positions == 20 && reported.plan.output == 3);
    CHECK(request_plan({4095,1,4095},fixed[0]).positions == 4096);
    rejects<std::invalid_argument>([&]{ request_plan({4095,2,4095},fixed[0]); });
    rejects<std::invalid_argument>([&]{ request_plan({17,1,16},fixed[0]); });
    rejects<std::overflow_error>([&]{ request_plan({17,1,SIZE_MAX},fixed[0]); });
    rejects<std::overflow_error>([&]{ request_plan({17,1,17,SIZE_MAX},fixed[0]); });

    // Fix the entire non-KV request cost at 64 MiB, including the real queue.
    constexpr std::size_t limit = 1u << 30, other = 64u << 20;
    CpuPool tight(limit,weights,inference::checked::align_up(1512*4,64),std::nullopt);
    for (std::size_t positions : {1511u,1512u}) {
        RequestShape shape{positions-1,1,1512};
        const auto sample = request_plan(shape,fixed[0]);
        const std::array bucket{Bucket{32,other-sample.queue_bytes-sample.id_bytes}};
        auto budget = request_plan(shape,bucket[0]);
        const auto slack = std::int64_t(limit) - weights - std::int64_t(budget.total_bytes);
        std::printf("cpu_exact positions=%zu slack=%lld bytes\n",positions,static_cast<long long>(slack));
        if (positions == 1511) {
            CHECK(slack == 256);
            Claim fits(tight,shape,bucket);
        } else {
            CHECK(slack == -12032);
            rejects<std::length_error>([&]{ Claim too_large(tight,shape,bucket); });
        }
    }
    std::printf("PASS cap=%zu incremental=%zu exact, one-byte short, rollback, double claim, explicit 32->1 and unchanged output\n",
                cap,plan.incremental_bytes);
}
