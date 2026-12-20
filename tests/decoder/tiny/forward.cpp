#include "../fixture.hpp"
#include "../../negative/faults.hpp"
#include "runtime/sampling/greedy.hpp"
#include <cstdio>

using namespace inference;
using faults::Fault;
using tensor::Matrix;

struct Checkpoint {
    std::string name;
    std::vector<float> values;
};

static auto read_trace(const std::string& name) {
    std::ifstream input(fixture::root / "golden" / (name+".fp32.txt"));
    std::vector<Checkpoint> trace;
    std::string label;
    std::size_t size;
    while (input >> label >> size) {
        auto& entry = trace.emplace_back(label,std::vector<float>(size));
        for (float& x : entry.values) CHECK(input >> x && std::isfinite(x));
    }
    CHECK(input.eof() && trace.size() == 37);
    return trace;
}

struct Difference {
    std::string name;
    std::size_t row, column;
};

static void compare_scores(std::span<const float> scores, std::span<const float> reference) {
    CHECK(scores.size() == 64 && reference.size() == 64);
    double squared = 0, ref_norm = 0, norm = 0, dot = 0, max_error = 0;
    for (unsigned i=0; i<64; ++i) {
        const double a = scores[i], b = reference[i], diff = a-b;
        CHECK(std::isfinite(diff));
        squared += diff*diff;
        ref_norm += b*b;
        norm += a*a;
        dot += a*b;
        max_error = std::max(max_error,std::abs(diff));
    }
    CHECK(max_error <= .05);
    if (ref_norm) {
        CHECK(norm > 0 && std::sqrt(squared/ref_norm) <= .001);
        CHECK(dot/std::sqrt(norm*ref_norm) >= .9999);
    }
    std::printf(" max_abs=%.8g relative_l2=%.8g cosine=%.10f",max_error,
                ref_norm ? std::sqrt(squared/ref_norm) : 0,
                norm && ref_norm ? dot/std::sqrt(norm*ref_norm) : 0);
}

static void check_case(const std::string& name, std::span<const std::uint32_t> expected_ids,
                       Fault fault=Fault::none, std::string expected_failure={}) {
    const auto trace = read_trace(name);
    const auto rows = expected_ids.size();
    const qwen2::Decoder decoder(fixture::model(name),rows);
    std::array<std::uint8_t,64> valid;
    valid.fill(1);
    if (name == "masked") valid[63] = 0;
    for (std::size_t n = fault == Fault::none ? 1 : rows; n <= rows; ++n) {
        std::size_t next = 0;
        auto observer = [&](std::size_t layer, std::string_view label, const Matrix& current) {
            auto key = std::string(label);
            if (label != "embedding" && label != "final_norm" && label != "logits")
                key = "b" + std::to_string(layer) + "." + key;
            const auto& expected = trace.at(next++);
            CHECK(expected.name == key && expected.values.size() == rows*current.cols());
            CHECK(current.rows() == (label == "logits" ? 1 : n));
            if (label == "logits") return; // Full raw-row checks use the fidelity thresholds below.
            for (std::size_t i=0; i<current.data().size(); ++i) {
                auto ref = expected.values[i];
                auto x = current.data()[i];
                if (!std::isfinite(x) || std::abs(x-ref) > 1e-5 + 1e-4*std::abs(ref))
                    throw Difference{key,i/current.cols(),i%current.cols()};
            }
        };
        faults::Backend backend(fault);
        const auto prefix = std::span(fixture::prefix).first(n);
        try {
            const auto logits = decoder.forward(prefix,backend,observer,faults::Rotary{fault==Fault::rotation});
            CHECK(fault == Fault::none && next == trace.size());
            std::printf("%s prefix=%zu",name.c_str(),n);
            auto reference = std::span(trace.back().values).subspan((n-1)*64,64);
            compare_scores(logits.data(),reference);
            auto choice = sampling::greedy(logits.data(),valid,fixture::stops);
            const auto expected = expected_ids[n-1];
            float runner_up = -INFINITY;
            for (unsigned j=0; j<reference.size(); ++j)
                if (valid[j] && j != expected) runner_up = std::max(runner_up,reference[j]);
            const double margin = double(reference[expected])-runner_up;
            CHECK(valid[expected] && margin >= 0);
            if (name != "asymmetric" || margin > .10) CHECK(choice.id == expected);
            else std::printf(" near-tie reference=%u %s",static_cast<unsigned>(expected),
                             choice.id == expected ? "match" : "mismatch");
            std::printf(" margin=%.8f",margin);
            CHECK(choice.stop == (choice.id == 62 || choice.id == 63));
            if (name=="tie" || name=="masked") CHECK(logits.data()[4] == logits.data()[5]);
            if (name=="masked") CHECK(logits.data()[63] > logits.data()[4]);
            cpu::Scalar clean;
            CHECK(std::ranges::equal(logits.data(),decoder.forward(prefix,clean).data()));
            std::printf(" token=%u\n",static_cast<unsigned>(choice.id));
        } catch (const Difference& failure) {
            std::printf("first difference %s[%zu,%zu]\n",failure.name.c_str(),failure.row,failure.column);
            CHECK(fault != Fault::none && expected_failure == failure.name);
            CHECK(failure.row == (fault==Fault::rotation ? 1u : 0u));
            CHECK(failure.column == (fault==Fault::group ? 8u : 0u));
        }
    }
}

int main() {
    constexpr std::array ids{62u,17u,5u,29u,17u,61u};
    check_case("identity",std::array{5u});
    check_case("tie",std::array{4u});
    check_case("masked",std::array{4u});
    check_case("asymmetric",ids);
    check_case("asymmetric",ids,Fault::bias,"b0.q");
    check_case("asymmetric",ids,Fault::rotation,"b0.q_rot");
    check_case("asymmetric",ids,Fault::future,"b0.attention");
    check_case("asymmetric",ids,Fault::group,"b0.attention");
}
