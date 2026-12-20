#include "runtime/cache/contiguous.hpp"
#include "models/qwen2/rotary.hpp"
#include "../check.hpp"
#include <cstdio>

using namespace inference;
using namespace inference::cache;
using tensor::Matrix;

// Reuse one poisoned allocation without clearing it between requests.
class Guarded : public std::pmr::memory_resource {
public:
    static constexpr std::uint16_t poison = 0x7e01;
    static constexpr std::size_t guard = 32, words = 20*6144;
    alignas(64) std::array<std::uint16_t,words+2*guard> raw;
    bool fail = false, live = false;
    unsigned attempts = 0;
    Guarded() { raw.fill(poison); }
    auto snapshot() const { return std::vector<std::uint16_t>(raw.begin(),raw.end()); }
    void preserved(const std::vector<std::uint16_t>& before, std::size_t count) const {
        for (std::size_t slab = 0; slab < 96; ++slab) {
            const auto begin = guard+slab*20*64;
            for (std::size_t i = 0; i < count*64; ++i)
                CHECK(before[begin+i] == raw[begin+i]);
        }
    }
    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        ++attempts;
        CHECK(!live && alignment == 64 && bytes == 2*words);
        if (fail) throw std::bad_alloc{};
        live = true;
        return raw.data()+guard;
    }
    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        CHECK(live && p == raw.data()+guard && bytes == 2*words && alignment == 64);
        live = false;
    }
    bool do_is_equal(const memory_resource& other) const noexcept override { return this == &other; }
    void untouched(std::size_t start) const {
        for (unsigned i = 0; i < guard; ++i)
            CHECK(raw[i] == poison && raw[guard+words+i] == poison);
        for (std::size_t row = 0; row < 96; ++row)
            for (std::size_t i = start*64; i < 20*64; ++i)
                CHECK(raw[guard+row*20*64+i] == poison);
    }
};

static void fill(Contiguous& cache, Interval interval) {
    Matrix q(interval.count,128), v(interval.count,128);
    for (unsigned layer = 0; layer < 24; ++layer) {
        for (std::size_t i = 0; i < interval.count; ++i)
            for (std::size_t j = 0; j < 128; ++j) {
                q.row(i)[j] = float(layer+1) + j/128.f;
                v.row(i)[j] = float(1000*(j/64) + 32*layer + interval.first + i);
            }
        auto k = qwen2::rotate(q,64,interval.first);
        cache.stage(interval,layer,k,v);
        for (std::size_t row = 0; row < interval.count; ++row) {
            for (unsigned h = 0; h < 2; ++h) {
                auto keys = cache.working(interval,Plane::key,layer,h,interval.first+row);
                auto values = cache.working(interval,Plane::value,layer,h,interval.first+row);
                for (unsigned j = 0; j < 64; ++j) {
                    CHECK(keys[j] == numeric::to_half(k.row(row)[64*h+j]));
                    CHECK(values[j] == numeric::to_half(v.row(row)[64*h+j]));
                }
            }
        }
    }
}

int main() {
    Guarded memory;
    constexpr planning::RequestShape shape{17,3,17};
    constexpr std::array choices{planning::Bucket{16,4096}};
    const auto plan = planning::request_plan(shape,choices[0]);
    planning::CpuPool pool(plan.total_bytes,0,plan.id_bytes,std::nullopt);
    memory.fail = true;
    rejects<std::bad_alloc>([&]{ Contiguous cache(pool,shape,choices,memory); });
    CHECK(!memory.live && pool.claimed() == 0);
    memory.fail = false;
    Interval old{};
    {
        Contiguous cache(pool,shape,choices,memory);
        CHECK(memory.live && memory.attempts == 2 && cache.capacity() == 20);
        CHECK(!cache.pending() && cache.valid() == 0);
        rejects<std::out_of_range>([&]{ cache.begin(17); });
        auto first = cache.begin(16);
        rejects<std::logic_error>([&]{ cache.begin(1); });
        CHECK(!cache.commit(first,1));
        fill(cache,first);
        memory.untouched(16);
        rejects<std::out_of_range>([&]{ cache.read(cache.epoch(),Plane::value,0,0,0); });
        CHECK(cache.commit(first,{}) && cache.valid() == 16 && !cache.pending());
        CHECK(cache.read(cache.epoch(),Plane::key,1,0,0).data() ==
              memory.raw.data()+Guarded::guard+2*20*64);
        CHECK(cache.read(cache.epoch(),Plane::value,0,1,0).data() ==
              memory.raw.data()+Guarded::guard+49*20*64);
        auto saved = memory.snapshot();
        auto second = cache.begin(1);
        fill(cache,second);
        memory.preserved(saved,16);
        memory.untouched(17);
        CHECK(cache.commit(second,42) && cache.valid() == 17 && cache.pending() == 42);
        CHECK(!cache.commit(second,43));
        saved = memory.snapshot();
        old = cache.begin(1);
        fill(cache,old);
        memory.preserved(saved,17);
        memory.untouched(18);
        CHECK(cache.commit(old,43) && cache.valid() == 18 && cache.pending() == 43);
        memory.preserved(saved,17);
        for (unsigned p : {15,16,17}) {
            auto v = cache.read(cache.epoch(),Plane::value,23,1,p);
            CHECK(v.data() == memory.raw.data()+Guarded::guard+(95*20+p)*64);
            CHECK(numeric::from_half(v[63]) == 1736+p);
        }
        rejects<std::out_of_range>([&]{ cache.begin(3); });
        memory.untouched(18);
        auto next = cache.begin(1);
        CHECK(cache.discard(next) && cache.valid() == 18 && cache.pending() == 43);
    }
    CHECK(!memory.live && pool.claimed() == 0);
    {
        Contiguous cache(pool,shape,choices,memory);
        CHECK(cache.epoch() != old.epoch && !cache.valid() && !cache.pending());
        auto current = cache.begin(1);
        CHECK(!cache.commit(old,1) && !cache.discard(old));
        rejects<std::out_of_range>([&]{ cache.read(old.epoch,Plane::key,0,0,0); });
        rejects<std::out_of_range>([&]{ cache.read(cache.epoch(),Plane::key,0,0,0); });
        rejects<std::out_of_range>([&]{ cache.working(current,Plane::key,0,0,0); });
        Matrix bad(1,128);
        bad.row(0).back() = INFINITY;
        rejects<std::domain_error>([&]{ cache.stage(current,0,bad,bad); });
        CHECK(!cache.commit(current,1) && cache.discard(current));
        auto retry = cache.begin(1);
        fill(cache,retry);
        CHECK(cache.commit(retry,7));
        rejects<std::out_of_range>([&]{ cache.read(old.epoch,Plane::value,0,0,0); });
        rejects<std::out_of_range>([&]{ cache.read(cache.epoch(),Plane::value,0,0,1); });
    }
    CHECK(!memory.live && !pool.claimed());
    std::puts("PASS 245760 bytes, contiguous FP16 K/V, 24 layers, positions 15/16/17, guards, rollback and isolated epochs");
}
