#include "backends/cpu/attention.hpp"
#include "core/numeric/precision.hpp"
#include "../fixtures/read.hpp"
#include <array>
#include <cstdio>

using namespace inference;
using tensor::Matrix;
int main() {
    numeric::ScopedFp32 guard;
    auto q = fixture::golden("b0.q_rot",6);
    auto k = fixture::golden("b0.k_store",6);
    auto v = fixture::golden("b0.v_store",6);
    auto y = cpu::causal(q,k,v,8);
    fixture::match(y, fixture::golden("b0.attention",6));
    Matrix suffix(2,q.cols());
    for (unsigned row = 0; row < 2; ++row)
        std::ranges::copy(q.row(4+row),suffix.row(row).begin());
    const auto tail = cpu::causal(suffix,k,v,8,4);
    CHECK(std::ranges::equal(y.data().last(2*q.cols()),tail.data()));
    rejects<std::invalid_argument>([&]{ cpu::causal(suffix,k,v,8,3); });
    rejects<std::invalid_argument>([&]{ cpu::causal(suffix,k,v,8,SIZE_MAX); });
    std::puts("PASS absolute suffix [4,6), mismatched lengths and invalid past");
    std::ranges::fill(k.row(5), 0.f);
    std::ranges::fill(v.row(5), 1e4f);
    auto changed = cpu::causal(q,k,v,8);
    for (unsigned i = 0; i < 5; ++i) CHECK(std::ranges::equal(y.row(i), changed.row(i)));
    CHECK(!std::ranges::equal(y.row(5), changed.row(5)));
    rejects<std::invalid_argument>([&]{ cpu::causal(q,k,v,7); });
    rejects<std::invalid_argument>([&]{ cpu::causal(q,k,Matrix(5,16),8); });

    Matrix values(1,128);
    for (unsigned j = 0; j < 64; ++j) {
        values.data()[j] = 1 + j / 128.f;
        values.data()[j+64] = -values.data()[j];
    }
    auto wide = cpu::causal(Matrix(1,896),Matrix(1,128),values,64);
    for (unsigned h = 0; h < 14; ++h)
        CHECK(std::ranges::equal(wide.data().subspan(h*64,64),
                                 values.data().subspan(h < 7 ? 0 : 64,64)));

    std::array<float,3> large{1e20f,1e20f,-1e20f};
    cpu::softmax(large);
    CHECK(large[0] == .5f && large[1] == .5f && large[2] == 0);
    for (auto peak : {0, 4095}) {
        std::array<float,4096> long_row;
        long_row.fill(983.f);
        long_row[peak] = 1000.f;
        cpu::softmax(long_row);
        double sum = 0;
        for (float p : long_row) sum += p;
        std::printf("peak %d, probability sum %.10f\n",peak,sum);
        CHECK(std::abs(sum-1) <= 1e-6);
        fixture::close(long_row[peak],1 / (1 + 4095 * std::exp(-17.)));
    }
    std::array<float,2> scores{std::log(3.f),0};
    cpu::softmax(scores);
    fixture::close(scores[0]+scores[1],1);
    fixture::close(scores[0]*2+scores[1]*10,4);
    fixture::close(scores[0]*6-scores[1]*2,4);
    std::puts("PASS causal mask, current key, all 14 query heads, stable normalized softmax and oracle");
}
