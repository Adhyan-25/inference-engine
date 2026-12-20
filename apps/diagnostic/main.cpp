#include "backends/cpu/scalar.hpp"
#include "models/qwen2/decoder.hpp"
#include "runtime/sampling/greedy.hpp"
#include <bit>
#include <climits>
#include <cstdio>
#include <limits>

static_assert(sizeof(void*) == 8 && CHAR_BIT == 8);
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

using namespace inference;

static qwen2::Model identity() {
    using tensor::Matrix;
    Matrix table(64,32);
    std::ranges::fill(table.row(3),1.f);
    std::ranges::fill(table.row(5),2.f);
    qwen2::Block zero{
        Matrix(1,32,1), Matrix(32,32), Matrix(1,32), Matrix(16,32), Matrix(1,16),
        Matrix(16,32), Matrix(1,16), Matrix(32,32), Matrix(1,32,1),
        Matrix(48,32), Matrix(48,32), Matrix(32,48)
    };
    return {std::move(table), {zero,zero}, Matrix(1,32,1), 8};
}

int main() try {
    qwen2::Decoder decoder(identity(),1);
    cpu::Scalar cpu;
    const auto scores = decoder.forward(std::array{3u},cpu);
    std::array<std::uint8_t,64> valid;
    valid.fill(1);
    const auto token = sampling::greedy(scores.data(), valid, std::array{62u,63u});
    std::printf("Synthetic CPU diagnostic | input 3 | score[3] %.6f | score[5] %.6f | token %u\n",
                scores.data()[3], scores.data()[5], static_cast<unsigned>(token.id));
    return token.id == 5 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "CPU diagnostic failed: %s\n",e.what());
    return 1;
}
