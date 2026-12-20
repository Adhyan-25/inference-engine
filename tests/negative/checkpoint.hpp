#pragma once

#include "faults.hpp"
#include "backends/cpu/half.hpp"

namespace faults {

// Linked only by the checkpoint verification executable.
struct Checkpoint : inference::cpu::Half {
    Fault fault;
    explicit Checkpoint(Fault test) : fault(test) {}

    template<class Table>
    Matrix project(const Matrix& x, const Table& weight, std::span<const float> bias = {}) {
        if (fault == Fault::bias && !bias.empty()) {
            fault = Fault::none;
            return Half::project(x,weight);
        }
        return Half::project(x,weight,bias);
    }

    Matrix attention(const Matrix& q, const Matrix& k, const Matrix& v, std::size_t width) {
        if (fault == Fault::future && q.rows() > 1)
            return Backend(Fault::future).attention(q,k,v,width);
        if (fault == Fault::group) {
            // Interleave two KV heads 0,1,0,1,... instead of two groups of seven.
            auto interleave = [&](const Matrix& kv) {
                Matrix expanded(kv.rows(),q.cols());
                if (kv.cols() != 2*width || q.cols() != 7*kv.cols())
                    throw std::logic_error("expected Qwen 0.5B head groups");
                for (std::size_t r = 0; r < kv.rows(); ++r)
                    for (std::size_t j = 0; j < expanded.cols(); j += kv.cols())
                        std::ranges::copy(kv.row(r),expanded.row(r).subspan(j).begin());
                return expanded;
            };
            return Scalar::attention(q,interleave(k),interleave(v),width);
        }
        return Scalar::attention(q,k,v,width);
    }
};

} // namespace faults
