#include "backends/contract/plan/plan.hpp"
#include "../check.hpp"
#include <array>
#include <cstdio>
#include <cstring>

using namespace inference::plan;

constexpr std::uint32_t ids[]{3};
constexpr Step step{17, ids};
constexpr auto supports = [](const Operation&) { return true; };

static void check_mutation_during_probe() {
    std::array ops{Operation{Op::embedding, 3}, Operation{Op::block, 3}};
    const Plan plan(17, ops, 2, [&](const Operation& op) {
        if (op.op == Op::block) ops[0].op = Op::head;
        return op.op != Op::head;
    });
    CHECK(ops[0].op == Op::head);
    int calls = 0;
    plan.run(step, [&](const Segment& segment, Step) {
        ++calls;
        CHECK(segment.ops.front().op == Op::embedding);
    });
    CHECK(calls == 1);
}

static void check_binding() {
    std::array ops{Operation{Op::embedding, 3, Owner::cpu, 2, 8},
                   Operation{Op::head, 5, Owner::device, 4, 16}};
    bool loaded = false;
    rejects<std::invalid_argument>([&] {
        Plan unsupported(17, ops, 2, [](const Operation& op) { return op.op != Op::head; });
        loaded = true;
    });
    CHECK(!loaded);
    int probes = 0;
    const Plan plan(17, ops, 2, [&](const auto&) { ++probes; return true; });
    ops[0].width = 99; // the plan owns the definition
    CHECK(plan.alignment() == 16 && plan.scratch_bytes() == 84);
    int calls = 0;
    auto execute = [&](const Segment& segment, Step current) {
        CHECK(current.ids[0] == 3);
        CHECK(segment.ops.size() == 1);
        const auto& op = segment.ops.front();
        if (++calls == 1) {
            CHECK(segment.owner == Owner::cpu && op.width == 3);
            CHECK(op.input.begin == op.input.end);
            CHECK(op.output.begin == 0 && op.output.end == 24);
            CHECK(op.temporary.begin == 32 && op.temporary.end == 34);
        } else {
            CHECK(segment.owner == Owner::device);
            CHECK(op.input.begin == 0 && op.input.end == 24);
            CHECK(op.output.begin == 48 && op.output.end == 68);
            CHECK(op.temporary.begin == 80 && op.temporary.end == 84);
        }
    };
    rejects<std::invalid_argument>([&] { plan.run({18, ids}, execute); });
    rejects<std::invalid_argument>([&] { plan.run({17, {}}, execute); });
    rejects<std::invalid_argument>([&] { plan.run({17, ids, SIZE_MAX}, execute); });
    const std::uint32_t many[]{3, 4, 5};
    rejects<std::invalid_argument>([&] { plan.run({17, many}, execute); });
    CHECK(calls == 0);
    plan.run({17, ids, 4095}, execute);
    CHECK(calls == 2 && probes == 2);
    rejects<std::invalid_argument>([&] { Plan p(17, ops, 4097, supports); });
    ops[0].alignment = 12;
    rejects<std::invalid_argument>([&] { Plan p(17, ops, 2, supports); });
    ops[0].alignment = 4;
    ops[1].temporary_bytes = SIZE_MAX;
    rejects<std::overflow_error>([&] { Plan p(17, ops, 2, supports); });
    ops[0].width = SIZE_MAX;
    rejects<std::overflow_error>([&] { Plan p(17, ops, 2, supports); });
}

// Eager scalar oracle for a toy chain. ID 3 with two blocks gives (3 + 2) * 2 - 1.
static float eager(std::uint32_t id, std::size_t layers) {
    float value = static_cast<float>(id);
    for (std::size_t i = 0; i < layers; ++i) value += 1;
    return value * 2 - 1;
}

static void check_reader(std::size_t layers) {
    std::vector<Operation> ops{{Op::embedding, 1, Owner::device, 4}};
    ops.insert(ops.end(), layers, {Op::block, 1, Owner::device, 4});
    ops.push_back({Op::final_norm, 1, Owner::device, 4});
    ops.push_back({Op::head, 1, Owner::cpu});
    const Plan plan(17, ops, 1, supports);
    CHECK(plan.scratch_bytes() == (layers + 2) * 8 + 4);
    std::vector<std::byte> scratch(plan.scratch_bytes());
    int launches = 0, waits = 0;
    float result = 0;
    auto dispatch = [&](const Segment& segment, Step current) {
        ++launches;
        if (segment.owner == Owner::cpu) CHECK(waits == 1);
        for (const auto& op : segment.ops) {
            float value{};
            if (op.op != Op::embedding)
                std::memcpy(&value, scratch.data() + op.input.begin, sizeof value);
            switch (op.op) {
                case Op::embedding: value = static_cast<float>(current.ids[0]); break;
                case Op::block: ++value; break;
                case Op::final_norm: value *= 2; break;
                case Op::head: value -= 1; result = value; break;
            }
            std::memcpy(scratch.data() + op.output.begin, &value, sizeof value);
            const auto tmp = op.temporary;
            std::fill(scratch.begin() + tmp.begin, scratch.begin() + tmp.end,
                      op.op == Op::embedding ? std::byte{0x33} : std::byte{0xAA});
        }
        return [&, segment] {
            ++waits;
            // The late reader is still live even after all local launches.
            rejects<std::logic_error>([&] {
                plan.run(step, [&](const Segment&, Step) { std::fill(scratch.begin(), scratch.end(), std::byte{0xFF}); });
            });
            if (segment.owner == Owner::device) {
                const auto delayed = segment.ops.front().temporary;
                for (auto i = delayed.begin; i < delayed.end; ++i) CHECK(scratch[i] == std::byte{0x33});
            }
        };
    };
    plan.run(step, dispatch);
    CHECK(launches == 2 && waits == 2 && result == eager(3, layers));
    rejects<std::runtime_error>([&] {
        plan.run(step, [](const Segment&, Step) { return [] { throw std::runtime_error("drained failure"); }; });
    });
    plan.run(step, [&](const Segment&, Step) { std::fill(scratch.begin(), scratch.end(), std::byte{0xFF}); });
    CHECK(scratch[4] == std::byte{0xFF});
}

int main() {
    check_mutation_during_probe();
    check_binding();
    CHECK(eager(3, 2) == 9);
    check_reader(2);
    check_reader(64);
    std::puts("PASS preflight, step bounds, delayed reader, eager parity and two waits for 2 or 64 layers");
}
