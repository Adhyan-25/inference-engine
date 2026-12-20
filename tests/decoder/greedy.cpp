#include "fixture.hpp"
#include "backends/cpu/scalar.hpp"
#include "runtime/sampling/greedy.hpp"
#include <cstdio>

using namespace inference;
int main() {
    using sampling::greedy;
    auto model = fixture::model("asymmetric");
    CHECK(&model.embedding == &model.head());
    qwen2::Decoder decoder(model, 6);
    cpu::Scalar backend;
    const auto actual = decoder.forward(fixture::prefix, backend);
    CHECK(actual.rows() == 1 && actual.cols() == 64);
    const auto golden = fixture::golden("logits",6);
    for (unsigned i=0; i<64; ++i) fixture::close(actual.data()[i], golden.row(5)[i]);
    rejects<std::invalid_argument>([&]{ decoder.forward({},backend); });
    rejects<std::invalid_argument>([&]{ decoder.step(fixture::prefix,backend,1,true); });
    struct WrongPrefix : cpu::Scalar {
        std::size_t prefix_length() const { return 2; }
    } mismatched;
    rejects<std::invalid_argument>([&]{ decoder.step(fixture::prefix,mismatched,1,true); });
    CHECK(!decoder.step(fixture::prefix,backend,0,false));
    std::puts("PASS reject uncached offset, prefix mismatch and suppress intermediate scores");
    rejects<std::out_of_range>([&]{ decoder.forward(std::array{64u},backend); });
    model.blocks[0].v = tensor::Matrix(16,16);
    rejects<std::invalid_argument>([&]{ qwen2::Decoder bad(model,6); });
    CHECK(std::ranges::equal(actual.data(),decoder.forward(fixture::prefix,backend).data()));

    std::array<float,64> scores{};
    std::array<std::uint8_t,64> valid{};
    rejects<std::invalid_argument>([&]{ greedy(scores,valid,fixture::stops); });
    valid.fill(1);
    CHECK(greedy(actual.data(),valid,fixture::stops).id == 61);
    // Binding an rvalue must not keep writable aliases to the source vectors.
    auto original = fixture::model("identity");
    auto retained = original.embedding.row(5);
    qwen2::Decoder snapshot(std::move(original),1);
    std::ranges::fill(retained,0.f);
    auto prediction = snapshot.forward(std::array{3u},backend);
    CHECK(greedy(prediction.data(),valid,fixture::stops).id == 5);
    std::puts("PASS decoder binding isolates retained writable rows");
    scores[5] = scores[4] = 2;
    scores[63] = 3;
    valid[63] = 0;
    auto chosen = greedy(scores,valid,fixture::stops);
    CHECK(chosen.id == 4 && !chosen.stop);
    valid[63] = 1;
    chosen = greedy(scores,valid,fixture::stops);
    CHECK(chosen.id == 63 && chosen.stop);
    scores[62] = 4;
    chosen = greedy(scores,valid,fixture::stops);
    CHECK(chosen.id == 62 && chosen.stop);
    valid[63] = 0;
    for (auto bad : {INFINITY,-INFINITY,NAN}) {
        scores[63] = bad;
        rejects<std::domain_error>([&]{ greedy(scores,valid,fixture::stops); });
    }
    std::puts("PASS raw 64 logits, repeat, tied head, invalid mask, ties, both stops and nonfinite rejection");
}
