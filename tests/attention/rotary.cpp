#include "models/qwen2/rotary.hpp"
#include "backends/cpu/scalar.hpp"
#include "../fixtures/read.hpp"
#include <array>
#include <cstdio>

using namespace inference;
using namespace inference::qwen2;

static void check_positions() {
    Matrix hand(1, 4);
    std::ranges::copy(std::array{1,2,3,4}, hand.data().begin());
    const auto first = rotate(hand, 4, 1);
    constexpr std::array expected{-1.984111, 1.995999, 2.462378, 4.001998};
    for (unsigned i = 0; i < 4; ++i) fixture::close(first.row(0)[i], expected[i]);

    Matrix x(2, 8);
    for (auto row : {0,1}) std::ranges::copy(std::array{1,2,3,4,5,6,7,8}, x.row(row).begin());
    // Independent tools/reference/fp64.py results for row 1 at three past offsets.
    auto check = [&](std::size_t past, std::array<double, 8> reference) {
        auto out = rotate(x, 8, past);
        for (unsigned i = 0; i < 8; ++i) fixture::close(out.row(1)[i], reference[i]);
    };
    check(0, {-3.66705262, 1.80929504, 2.99299850, 3.99974702,
               3.54298251, 6.06023526, 7.00299650, 8.00012649});
    check(16, {4.53182412, -1.35449674, 2.88057224, 3.99569872,
              -2.33721418,  6.17781018, 7.04998607, 8.00214919});
    check(4094, {4.92313006,  2.27656223,  3.97102503, 2.93343955,
                -1.32770119, -5.90061560, -6.49853523, 8.44955220});

    Matrix wide(1, 64);
    wide.row(0)[1] = wide.row(0)[31] = 1;
    wide.row(0)[33] = wide.row(0)[63] = -2;
    auto last = rotate(wide, 64, 4095);
    // tools/reference/fp32.py, including a pair sensitive to angle rounding.
    CHECK(std::abs(last.row(0)[33] - 0.71026510f) < 1e-6f);
    fixture::close(last.row(0)[31], 1.01259196);
    fixture::close(last.row(0)[63], -1.99365425);

    for (unsigned bad : {0, 3, 6})
        rejects<std::invalid_argument>([&]{ rotate(x, bad, 0); });
    rejects<std::overflow_error>([&]{ rotate(x, 8, SIZE_MAX); });
    x.row(0)[0] = std::numeric_limits<float>::infinity();
    rejects<std::domain_error>([&]{ rotate(x, 8, 0); });
}

static void check_cache_bits() {
    std::ifstream input(fixture::root / "golden" / "rounding.txt");
    std::uint32_t bits;
    std::uint16_t expected;
    unsigned count = 0;
    while (input >> std::hex >> bits >> expected) {
        const auto rounded = stored(Matrix(1, 1, std::bit_cast<float>(bits)));
        CHECK(std::bit_cast<std::uint32_t>(rounded.data()[0]) ==
              std::bit_cast<std::uint32_t>(numeric::from_half(expected)));
        ++count;
    }
    CHECK(count == 13);
}

static void check_asymmetric() {
    cpu::Scalar backend;
    fixture::Weights data("asymmetric");
    data.take(64, 32); // embedding
    data.take(1, 32);  // attention norm gain
    const auto x = fixture::golden("b0.attn_norm", 6);
    auto project = [&](std::size_t cols) {
        auto weights = data.take(cols, 32);
        auto bias = data.take(1, cols);
        return backend.project(x, weights, bias.data());
    };
    const auto q = project(32);
    const auto k = project(16);
    const auto v = project(16);
    fixture::match(q, fixture::golden("b0.q", 6));
    fixture::match(k, fixture::golden("b0.k", 6));
    fixture::match(v, fixture::golden("b0.v", 6));
    const auto qr = rotate(q, 8, 0);
    const auto kr = rotate(k, 8, 0);
    CHECK(std::ranges::equal(qr.row(0), q.row(0)));
    CHECK(std::ranges::equal(kr.row(0), k.row(0)));
    fixture::match(qr, fixture::golden("b0.q_rot", 6));
    fixture::match(kr, fixture::golden("b0.k_rot", 6));
    CHECK(std::ranges::equal(stored(kr).data(), fixture::golden("b0.k_store", 6).data()));
    CHECK(std::ranges::equal(stored(v).data(), fixture::golden("b0.v_store", 6).data()));
}

int main() {
    numeric::ScopedFp32 guard;
    check_positions();
    check_cache_bits();
    check_asymmetric();
    std::puts("PASS biased QKV, positions 0/1/17/4095, split halves, last pair, "
              "unrotated V and FP16 KV storage");
}
