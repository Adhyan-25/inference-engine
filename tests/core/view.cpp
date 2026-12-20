#include "../check.hpp"
#include "core/tensor/view.hpp"
#include <array>
#include <cstdio>

using namespace inference;
using namespace inference::tensor;

template<class Make>
void check_metadata_is_private(Make make) {
    Layout layout{Type::f32, {2}, {4}};
    auto* size = layout.dimensions.data();
    auto* stride = layout.byte_strides.data();
    auto view = make(std::move(layout));
    *size = 3;
    *stride = 8;
    CHECK(view.layout().dimensions[0] == 2);
    CHECK(view.layout().byte_strides[0] == 4);
    CHECK(view.element({1}).size() == 4);
    rejects<std::out_of_range>([&]{ view.element({2}); });
}

int main() {
    static_assert(!std::is_copy_assignable_v<Weights> && !std::is_copy_assignable_v<Scratch>);
    check_metadata_is_private([](Layout&& l){ return Scratch::allocate(8, std::move(l)); });
    check_metadata_is_private([](Layout&& l){
        return Weights::freeze(std::array<std::byte, 8>{}, std::move(l));
    });
    constexpr auto max = SIZE_MAX;
    CHECK(checked::multiply(max, 0) == 0);
    CHECK(checked::add(max - 1, 1) == max);
    CHECK(checked::align_up(17, 16) == 32);
    CHECK(checked::narrow<std::uint32_t>(UINT32_MAX) == UINT32_MAX);
    rejects<std::overflow_error>([&]{ checked::narrow<std::uint32_t>(max); });
    rejects<std::overflow_error>([]{ checked::narrow<std::size_t>(-1); });
    rejects<std::overflow_error>([&]{ checked::align_up(max, 8); });
    rejects<std::invalid_argument>([]{ checked::align_up(4, 0); });
    rejects<std::invalid_argument>([]{ checked::align_up(4, 3); });

    // [4, 12) then [20, 28), with an eight-byte inter-row gap.
    Layout layout{Type::f32, {2, 2}, {16, 4}, 4};
    CHECK(layout.end() == 28);
    auto scratch = Scratch::allocate(28, layout);
    auto tail = scratch.slice(0, 1, 1);
    auto copy = tail;
    auto moved = std::move(copy);
    CHECK(moved.element({0, 1}).data() == tail.element({0, 1}).data());
    rejects<std::invalid_argument>([&]{ copy.element({0, 1}); });
    tail.element({0, 1})[3] = std::byte{17};
    CHECK(scratch.element({1, 1})[3] == std::byte{17});
    CHECK(scratch.element({0, 1})[3] == std::byte{0});
    rejects<std::out_of_range>([&]{ Scratch::allocate(27, layout); });
    rejects<std::out_of_range>([&]{ scratch.slice(1, 1, 2); });
    rejects<std::out_of_range>([&]{ tail.slice(0, 0, 2); });
    rejects<std::out_of_range>([&]{ tail.slice(0, max, 1); });
    rejects<std::out_of_range>([&]{ tail.element({1, 0}); });
    rejects<std::invalid_argument>([&]{ tail.element({1}); });
    rejects<std::invalid_argument>([]{ Layout{Type::f32, {1}, {4}, 1}.end(); });
    rejects<std::invalid_argument>([]{ Layout{Type::f16, {1}, {3}}.end(); });
    rejects<std::invalid_argument>([]{ Layout{Type::bf16, {0}, {2}}.end(); });
    rejects<std::overflow_error>([&]{ Layout{Type::f32, {max}, {4}}.end(); });
    rejects<std::overflow_error>([&]{ Layout{Type::f32, {1}, {4}, max - 3}.end(); });
    rejects<std::overflow_error>([&]{ Layout{Type::f32, {2, 2}, {max - 7, 4}}.end(); });

    auto weights = [&] {
        std::array<std::byte, 28> source{};
        source.back() = std::byte{42};
        auto view = Weights::freeze(source, layout);
        source.back() = std::byte{0};
        return view.slice(0, 1, 1);
    }();
    static_assert(std::same_as<decltype(weights.element({0, 1})), std::span<const std::byte>>);
    CHECK(weights.element({0, 1}).back() == std::byte{42});
    std::puts("PASS checked arithmetic, exact byte 28, short buffer 27, padded slices and frozen storage");
}
