#include "backends/cpu/scalar.hpp"
#include "core/numeric/precision.hpp"
#include "../fixtures/read.hpp"
#include <array>
#include <cstdio>

using namespace inference;
using tensor::Matrix;

int main() {
    numeric::ScopedFp32 guard;
    cpu::Scalar op;
    Matrix x(2, 3), w(2, 3);
    std::ranges::copy(std::array{1,2,3,-1,0,2}, x.data().begin());
    std::ranges::copy(std::array{2,0,1,-1,3,0}, w.data().begin());
    auto y = op.project(x, w, std::array{1.f, -2.f});
    CHECK(std::ranges::equal(y.data(), std::array{6,3,1,-1}));
    CHECK(std::ranges::equal(op.add(y,y).data(), std::array{12,6,2,-2}));
    rejects<std::invalid_argument>([&]{ op.project(x, y); });
    rejects<std::invalid_argument>([&]{ op.project(x, w, std::array{1.f}); });
    rejects<std::out_of_range>([&]{ op.embed(w, std::array{2u}); });
    for (auto width : {1,7,8,9,63,64,65}) {
        Matrix input(2, width, 2), weight(3, width, -0.5f);
        weight.row(2).back() = 1;
        auto out = op.project(input, weight);
        CHECK(out.row(0)[0] == -width && out.row(1)[2] == 3-width);
        auto one = op.head(input, weight, std::array{1u});
        CHECK(std::ranges::equal(one.row(0), out.row(1)));
    }
    fixture::Weights data("asymmetric");
    const auto table = data.take(64,32);
    const auto* address = table.data().data();
    auto rows = op.embed(table, std::array{3u,17u,5u,29u,17u,61u});
    fixture::match(rows, fixture::golden("embedding", 6));
    data.take(1,32);
    auto q = data.take(32,32);
    auto bias = data.take(1,32);
    fixture::match(op.project(fixture::golden("b0.attn_norm",6), q, bias.data()),
                   fixture::golden("b0.q",6));
    auto logits = op.head(fixture::golden("final_norm",6), table, std::array{5u,0u});
    auto reference = fixture::golden("logits",6);
    CHECK(address == table.data().data());
    for (unsigned i = 0; i < 64; ++i) {
        fixture::close(logits.row(0)[i], reference.row(5)[i]);
        fixture::close(logits.row(1)[i], reference.row(0)[i]);
    }
    std::puts("PASS nonsquare projection, bias, residual, 7 widths, embedding, Q and selected tied logits");
}
