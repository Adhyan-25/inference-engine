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
    Matrix gains(1,4,1);
    Matrix x(1,4);
    std::ranges::copy(std::array{3,4,0,0}, x.data().begin());
    const auto norm = op.norm(x,gains);
    fixture::close(norm.data()[0], 1.1999999);
    fixture::close(norm.data()[1], 1.5999999);
    CHECK(norm.data()[2] == 0 && norm.data()[3] == 0);
    for (float v : {0.f, -4.f, 1.f, 1e30f, -1e30f}) {
        const Matrix input(1,4,v);
        const auto y = op.norm(input,gains);
        const double expected = v / std::sqrt(double(v)*v + 1e-6);
        for (float value : y.data()) fixture::close(value, expected);
        fixture::close(op.gated(input,gains).data()[0], v / (1 + std::exp(-double(v))));
    }
    rejects<std::invalid_argument>([&]{ op.norm(x,Matrix(2,4)); });
    rejects<std::invalid_argument>([&]{ op.gated(x,Matrix(1,3)); });

    fixture::Weights weights("asymmetric");
    weights.take(1,2048+3168);
    auto gain = weights.take(1,32);
    auto gate = weights.take(48,32), up = weights.take(48,32), down = weights.take(32,48);
    auto residual = fixture::golden("b0.residual",6);
    auto h = op.norm(residual,gain);
    fixture::match(h, fixture::golden("b0.ffn_norm",6));
    auto product = op.gated(op.project(h,gate),op.project(h,up));
    fixture::match(product, fixture::golden("b0.gated",6));
    auto projected = op.project(product, down);
    auto output = fixture::golden("b0.output",6);
    fixture::match(op.add(residual,projected), output);
    rejects<std::runtime_error>([&]{ fixture::match(op.add(h,projected), output); });
    std::puts("PASS RMSNorm, stable SiLU, gate, down projection and residual order control");
}
