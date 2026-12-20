#include "runtime/planning/load.hpp"
#include "../check.hpp"
#include <cstdio>
#include <fstream>
#include <optional>
#include <type_traits>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

using namespace inference;
namespace fs = std::filesystem;

class Tracked : public std::pmr::memory_resource {
    void* do_allocate(std::size_t size, std::size_t alignment) override {
        ++attempts;
        if (fail) throw std::bad_alloc{};
        void* data = std::pmr::new_delete_resource()->allocate(size, alignment);
        live += size;
        return data;
    }
    void do_deallocate(void* data, std::size_t size, std::size_t alignment) override {
        live -= size;
        std::pmr::new_delete_resource()->deallocate(data, size, alignment);
    }
    bool do_is_equal(const memory_resource& other) const noexcept override { return this == &other; }
public:
    bool fail = false;
    std::size_t live = 0, attempts = 0;
};

struct Fixture {
    std::array<safetensors::Tensor, 2> entries{{
        {"model.embed_tokens.weight", {tensor::Type::bf16, {1, 3}, {6, 2}}},
        {"model.norm.weight", {tensor::Type::bf16, {1}, {2}, 6}}
    }};
    std::array<std::uint16_t, 4> values{0x3f80, 0x4000, 0x8000, 0xc000};
    bool truncate = false, fail = false;
    auto tensors() const { return std::span{entries}; }
    void visit(const safetensors::Source::Visitor& send) const {
        const auto words = std::span{values};
        send(entries[0], 0, words.first(2));
        send(entries[0], 2, words.subspan(2, 1));
        if (truncate) return;
        send(entries[1], 0, words.last(1));
        if (fail) throw std::runtime_error("late source failure");
    }
};

static void check_synthetic() {
    using Bypass = decltype([](std::size_t) {});
    static_assert(!std::is_constructible_v<weights::Model, const safetensors::Source&,
                                           std::pmr::memory_resource&, Bypass>);
    static_assert(!std::is_constructible_v<weights::Model, const Fixture&,
                                           std::pmr::memory_resource&, Bypass>);
    static_assert(std::is_move_constructible_v<weights::Model>);
    Fixture source;
    Tracked memory;
    const planning::Live live{123, 456, 789};
    const auto plan = planning::plan_bytes(66, live); // 6 bytes, 58 padding, 2 bytes
    CHECK(plan.peak_bytes == 66 + sizeof(weights::Model) + planning::load_overhead +
          safetensors::tile_bytes + sizeof(float) + planning::source_metadata + 123 + 456 + 789);
    rejects<std::overflow_error>([] { planning::plan_bytes(1, {0, SIZE_MAX}); });
    rejects<std::overflow_error>([] { planning::plan_bytes(SIZE_MAX, {}); });
    const auto attempt = [&](std::size_t cap, std::size_t headroom) {
        return planning::detail::materialize(source, live, cap, headroom, memory);
    };
    const auto load = [&] { return attempt(plan.peak_bytes, plan.incremental_bytes); };
    static_assert(!std::is_convertible_v<decltype(load()), weights::Model>);
    rejects<std::length_error>([&] { attempt(plan.peak_bytes - 1, plan.incremental_bytes); });
    rejects<std::length_error>([&] { attempt(plan.peak_bytes, plan.incremental_bytes - 1); });
    CHECK(memory.attempts == 0);
    memory.fail = true;
    rejects<std::bad_alloc>(load);
    CHECK(memory.live == 0 && memory.attempts == 1);
    memory.fail = false;
    {
        auto model = load();
        CHECK(memory.live == 66);
        auto embed = model.at("lm_head.weight");
        CHECK(embed.words.data() == model.at("model.embed_tokens.weight").words.data());
        CHECK(embed.shape.size() == 2 && embed.shape[0] == 1 && embed.shape[1] == 3);
        CHECK(embed.words[0] == 0x3c00 && embed.words[1] == 0x4000 && embed.words[2] == 0x8000);
        auto norm = model.at("model.norm.weight");
        CHECK(reinterpret_cast<std::uintptr_t>(norm.words.data()) % 64 == 0);
        CHECK(norm.words[0] == 0xc000);
        rejects<std::out_of_range>([&] { model.at("other"); });
    }
    CHECK(memory.live == 0);
    source.truncate = true;
    rejects<std::runtime_error>(load);
    CHECK(memory.live == 0);
    source.truncate = false;
    source.fail = true;
    rejects<std::runtime_error>(load);
    CHECK(memory.live == 0);
    source.fail = false;
    for (auto bad : {0x7f80, 0x7fc0, 0x4780}) {
        source.values[2] = static_cast<std::uint16_t>(bad);
        try {
            load();
            CHECK(false);
        } catch (const std::domain_error& error) {
            CHECK(std::string_view(error.what()).starts_with("model.embed_tokens.weight at element 2 "));
        }
        CHECK(memory.live == 0);
    }
}

static void cpu_exact() {
    constexpr auto cap = 1'073'741'824;
    auto bytes = [](std::size_t positions) {
        const auto other = checked::add(67'108'864, checked::multiply(positions, 12'288));
        return checked::add(safetensors::value_count * 2, other);
    };
    CHECK(bytes(1511) == cap - 256);
    CHECK(bytes(1512) == cap + 12032);
}

struct Temporary {
    fs::path dir = fs::temp_directory_path() / ("inference-load-" + std::to_string(GetCurrentProcessId()));
    fs::path path = dir / "copy.safetensors";
    Temporary() { CHECK(fs::create_directory(dir)); }
    ~Temporary() {
        std::error_code ignored;
        fs::remove(path, ignored);
        fs::remove(dir, ignored);
    }
};

static void check_real(const fs::path& original) {
    Temporary copy;
    CHECK(fs::copy_file(original, copy.path));
    const safetensors::Source source(copy.path);
    const planning::Live live{}; // only the source and weights are loaded by this test
    const auto plan = planning::estimate(source, live);
    CHECK(plan.weight_bytes == 988'065'536);
    Tracked memory;
    rejects<std::length_error>([&] {
        planning::load(source, live, plan.peak_bytes - 1, std::nullopt, memory);
    });
    CHECK(memory.attempts == 0);
    memory.fail = true;
    const auto load = [&] { return planning::load(source, live, plan.peak_bytes, std::nullopt, memory); };
    rejects<std::bad_alloc>(load);
    CHECK(memory.live == 0);
    memory.fail = false;
    {
        const auto model = load();
        CHECK(memory.live == plan.weight_bytes);
        CHECK(model.at("lm_head.weight").words.data() == model.at("model.embed_tokens.weight").words.data());
        for (const auto& tensor : source.tensors()) {
            const auto view = model.at(tensor.name);
            CHECK(std::ranges::equal(view.shape, tensor.layout.dimensions));
            CHECK(view.words.size_bytes() == tensor.layout.end() - tensor.layout.origin);
            CHECK(reinterpret_cast<std::uintptr_t>(view.words.data()) % 64 == 0);
        }
        const auto norm = model.at("model.norm.weight");
        CHECK(numeric::from_half(norm.words.back()) == 9.375f);
    }
    CHECK(memory.live == 0);
    {
        std::fstream file(copy.path, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(file.seekp(-1, std::ios::end).put('\0'));
    }
    rejects<std::runtime_error>(load);
    CHECK(memory.attempts == 3 && memory.live == 0);
    std::printf("PASS 290 aligned tensors, %zu weight bytes, %zu planned peak, final-tile mutation rollback\n",
                plan.weight_bytes, plan.peak_bytes);
}

int main(int argc, char** argv) {
    check_synthetic();
    cpu_exact();
    std::puts("PASS exact and short caps, process headroom, cpu_exact, conversion errors and rollback");
    if (argc > 1) {
        CHECK(std::string_view(argv[1]) == "--real");
        check_real(argc > 2 ? argv[2] : "assets/weights/qwen2.5-0.5b/model.safetensors");
    }
}
