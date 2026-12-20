#include "backends/cpu/half.hpp"
#include "models/qwen2/checkpoint.hpp"
#include "runtime/planning/load.hpp"
#include "runtime/sampling/greedy.hpp"
#include "runtime/session/generation.hpp"
#include "../check.hpp"
#include <cstdio>
#include <iostream>

using namespace inference;

int main() try {
    // The first fixture from prefixes.py is the pinned, uneven 17-ID prompt.
    std::vector<std::uint32_t> prompt(17);
    for (auto& id : prompt) CHECK(std::cin >> id && id < 151665);
    auto prefix = prompt;
    safetensors::Source source("assets/weights/qwen2.5-0.5b/model.safetensors");
    weights::Resident storage(planning::load(source,{},1u << 30,std::nullopt));
    const auto model = qwen2::bind_checkpoint(storage);
    qwen2::CheckpointDecoder decoder(model,16), reference(model,19);
    cpu::Half cpu;
    std::vector<std::uint8_t> valid(151936);
    std::fill_n(valid.begin(),151644,1);
    valid[151645] = 1;
    constexpr std::array stops{151643u,151645u};
    auto greedy = [&](std::span<const float> row) {
        return sampling::greedy(row,valid,stops);
    };
    const std::array buckets{planning::Bucket{16,prefill::scratch(decoder.scratch_bytes(),20)}};
    planning::CpuPool pool(1280u << 20,988065536+(8u << 20),
                           checked::align_up(prompt.capacity()*sizeof(std::uint32_t),64),
                           std::nullopt);
    runtime::Generation gen(pool,std::move(prompt),3,buckets,65536);
    // ID strings make publication observable independently of text decoding.
    auto bytes = [](std::uint32_t id){ return std::to_string(id); };
    auto first = gen.execute(decoder,cpu,[](auto) -> unsigned {
        throw std::logic_error("intermediate chunk selected an ID");
    },bytes);
    CHECK(first && first->count == 16 && gen.commit(*first) && !gen.pop());
    for (unsigned step = 0; step < 3; ++step) {
        const auto full = reference.forward(prefix,cpu);
        const auto expected = greedy(full.data());
        CHECK(!expected.stop);
        auto ticket = gen.execute(decoder,cpu,[&](std::span<const float> row) {
            CHECK(row.size() == 151936 && std::ranges::equal(row,full.data()));
            return greedy(row).id;
        },bytes);
        CHECK(ticket && ticket->first == 16+step && ticket->count == 1);
        CHECK(!gen.pop() && gen.commit(*ticket));
        const auto state = gen.state();
        CHECK(state.valid == prefix.size() && state.committed_ids == step+1);
        CHECK(step == 2 ? !state.pending : state.pending == expected.id);
        auto event = gen.pop();
        CHECK(event && event->sequence == step+1 && event->event.status == Status::ok);
        CHECK(event->event.text == bytes(expected.id));
        std::printf("valid=%zu scores=%zu max_abs=0 id=%u\n",
                    state.valid,full.data().size(),expected.id);
        prefix.push_back(expected.id);
    }
    const auto end = gen.pop();
    CHECK(end && end->sequence == 4 && end->event.status == Status::length_limit && !gen.pop());
    std::puts("PASS real generation matches uncached CPU scores at all three positions");
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
