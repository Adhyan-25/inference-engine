#pragma once

#include "runtime/session/lifecycle.hpp"
#include <latch>

namespace lifecycle_fixture {
using inference::tensor::Matrix;
using inference::prefill::Tokens;

struct Gate {
    std::latch entered{1}, resume{1};
    void pause() {
        entered.count_down();
        resume.wait();
    }
};

struct ScriptBackend {
    Matrix attention_suffix(const Matrix& q, const Matrix&, const Matrix&,
                            std::size_t, std::size_t) const { return q; }
};

struct Decoder {
    Gate* gate;
    unsigned* steps;
    std::size_t scratch_bytes() const { return 1u << 20; }
    template<class Ops>
    std::optional<Matrix> step(Tokens ids, Ops& ops, std::size_t, bool predict) const {
        if (steps) ++*steps;
        Matrix k(ids.size(),128), v(ids.size(),128), q(ids.size(),896);
        for (unsigned layer = 0; layer < 24; ++layer) {
            ops.attention(q,k,v,64);
            if (gate && layer == 3) gate->pause();
        }
        if (!predict) return {};
        return Matrix(1,1,1.f);
    }
};

} // namespace lifecycle_fixture
