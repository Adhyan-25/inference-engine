#include "backends/cpu/half.hpp"
#include "models/qwen2/checkpoint.hpp"
#include "runtime/planning/load.hpp"
#include "runtime/prefill/chunks.hpp"
#include "runtime/sampling/greedy.hpp"
#include "../check.hpp"
#include <cstdio>
#include <iostream>

using namespace inference;
using prefill::Tokens;

struct Counted : cpu::Half {
    unsigned* projections;
    explicit Counted(unsigned& count) : projections(&count) {}
    template<class Table>
    tensor::Matrix head(const tensor::Matrix& x, const Table& table,
                        std::span<const std::uint32_t> rows) const {
        ++*projections;
        CHECK(rows.size() == 1 && rows[0]+1 == x.rows());
        return Half::head(x,table,rows);
    }
};

static auto read_ids(unsigned size) {
    std::vector<std::uint32_t> ids(size);
    for (auto& id : ids) CHECK(std::cin >> id && id < 151665);
    return ids;
}

static auto load() {
    safetensors::Source source("assets/weights/qwen2.5-0.5b/model.safetensors");
    weights::Resident storage(planning::load(source,{},1u << 30,std::nullopt));
    return qwen2::bind_checkpoint(storage);
}

static void compare(const qwen2::BasicModel<weights::HalfMatrix>& model,
                    Tokens ids, std::initializer_list<std::size_t> sizes) {
    cpu::Half cpu;
    auto full = qwen2::CheckpointDecoder(model,ids.size()).forward(ids,cpu);
    CHECK(full.data().size() == 151936);
    std::vector<std::uint8_t> valid(151936);
    std::fill_n(valid.begin(),151644,1);
    valid[151645] = 1;
    constexpr std::array stops{151643u,151645u};
    const auto expected = sampling::greedy(full.data(),valid,stops).id;
    for (auto chunk : sizes) {
        qwen2::CheckpointDecoder decoder(model,chunk);
        const planning::RequestShape shape{ids.size(),3,ids.size(),0,64u << 10};
        const auto scratch = prefill::scratch(decoder.scratch_bytes(),ids.size()+3);
        const std::array buckets{planning::Bucket{chunk,scratch}};
        const auto plan = planning::request_plan(shape,buckets[0]);
        planning::CpuPool pool(1280u << 20,988065536+(8u << 20),plan.id_bytes,std::nullopt);
        cache::Contiguous cache(pool,shape,buckets);
        unsigned heads = 0;
        rejects<std::invalid_argument>([&]{ prefill::next(decoder,cpu,cache,ids.first(1)); });
        CHECK(!cache.valid());
        std::printf("CPU prefix=%zu chunk=%zu scratch=%zu intervals=",ids.size(),chunk,scratch);
        while (cache.valid() < ids.size()) {
            const auto start = cache.valid();
            const auto count = std::min(chunk,ids.size()-start);
            auto result = prefill::next(decoder,Counted(heads),cache,ids);
            CHECK(cache.valid() == start && !cache.pending());
            CHECK(result.interval.first == start && result.interval.count == count);
            std::printf("[%zu,%zu)",start,start+count);
            if (start+count < ids.size()) {
                CHECK(!result.scores && !heads);
                CHECK(cache.commit(result.interval,{}));
            } else {
                CHECK(result.scores && heads == 1);
                const auto raw = result.scores->data();
                CHECK(std::ranges::equal(full.data(),raw));
                const auto chosen = sampling::greedy(raw,valid,stops);
                CHECK(chosen.id == expected);
                CHECK(cache.commit(result.interval,chosen.id));
            }
        }
        CHECK(cache.pending() == expected && heads == 1);
        rejects<std::invalid_argument>([&]{ prefill::next(decoder,cpu,cache,ids); });
        std::printf(" scores=151936 max_abs=0 heads=%u id=%u\n",heads,expected);
    }
}

int main() try {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    const auto uneven = read_ids(17), chat = read_ids(33);
    const auto model = load();
    compare(model,uneven,{1,7,16,32,17});
    compare(model,chat,{32});
    std::puts("PASS cached prefixes match full recomputation and only the final row predicts");
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
