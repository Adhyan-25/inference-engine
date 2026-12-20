#include "inference/session.hpp"
#include "backends/contract/module.hpp"
#include "../check.hpp"
#include <cstdio>
#include <type_traits>

using namespace inference::contract;

struct ie_device { int releases = 0; };
static ie_device devices[4];
static int opens = 0;

extern "C" std::int32_t IE_CALL fake_open(std::uint32_t ordinal, ie_device** out) noexcept {
    return guard([&] {
        ++opens;
        if (ordinal == 4) return IE_OK; // broken success with no handle
        if (ordinal == 5) throw std::bad_alloc{};
        *out = &devices[ordinal];
        if (ordinal == 2) return IE_OUT_OF_MEMORY;
        if (ordinal == 3) throw 42;
        return IE_OK;
    });
}

extern "C" void IE_CALL fake_release(ie_device* device) noexcept {
    ++device->releases;
}

static constexpr ie_module_v1 valid{IE_MODULE_V1, sizeof(ie_module_v1), fake_open, fake_release};
static ie_module_v1 offered = valid;

extern "C" std::int32_t IE_CALL ie_module_query(std::uint32_t version, std::uint32_t capacity,
                                               void* out) noexcept {
    return publish(offered, version, capacity, out);
}

// Simulate a provider that returns success without validating its own table.
extern "C" std::int32_t IE_CALL unchecked_query(std::uint32_t, std::uint32_t, void* out) noexcept {
    *static_cast<ie_module_v1*>(out) = offered;
    return IE_OK;
}

static void reject_table(ie_module_v1 malformed) {
    offered = malformed;
    CHECK(open_device(ie_module_query, 0).status == IE_INCOMPATIBLE);
    CHECK(open_device(unchecked_query, 0).status == IE_INCOMPATIBLE);
    CHECK(opens == 0);
}

int main() {
    static_assert(!std::is_copy_constructible_v<inference::SessionHandle>);
    static_assert(std::is_same_v<decltype(inference::Event::text), std::string>);
    static_assert(!std::is_copy_constructible_v<Device>);
    static_assert(std::is_same_v<ie_query_fn, decltype(&ie_module_query)>);
    static_assert(sizeof(ie_module_v1) == 24);
    ie_module_v1 table{};
    CHECK(ie_module_query(2, sizeof(table), &table) == IE_INCOMPATIBLE);
    CHECK(ie_module_query(1, sizeof(table) - 1, &table) == IE_INCOMPATIBLE);
    CHECK(ie_module_query(1, sizeof(table), nullptr) == IE_INCOMPATIBLE);
    CHECK(!table.open && !table.release);
    CHECK(open_device(nullptr, 0).status == IE_INCOMPATIBLE);
    reject_table({2, sizeof(table), fake_open, fake_release});
    reject_table({1, sizeof(table) - 1, fake_open, fake_release});
    reject_table({1, sizeof(table) + 1, fake_open, fake_release});
    reject_table({1, sizeof(table), nullptr, fake_release});
    reject_table({1, sizeof(table), fake_open, nullptr});
    offered = valid;
    {
        auto a = open_device(ie_module_query, 0);
        auto b = open_device(ie_module_query, 1);
        CHECK(a.status == IE_OK && a.device.get() == &devices[0]);
        CHECK(b.status == IE_OK && b.device.get() == &devices[1]);
        a.device = std::move(b.device);
        CHECK(!b.device && devices[0].releases == 1 && devices[1].releases == 0);
        auto partial = open_device(ie_module_query, 2);
        CHECK(partial.status == IE_OUT_OF_MEMORY && !partial.device && devices[2].releases == 1);
        auto thrown = open_device(ie_module_query, 3);
        CHECK(thrown.status == IE_FAILURE && !thrown.device && devices[3].releases == 1);
        CHECK(open_device(ie_module_query, 4).status == IE_FAILURE);
        CHECK(open_device(ie_module_query, 5).status == IE_OUT_OF_MEMORY);
        CHECK(devices[1].releases == 0);
    }
    CHECK(opens == 6);
    for (auto& device : devices) CHECK(device.releases == 1);
    std::puts("PASS module negotiation, failure containment and exactly one release per handle");
}
