#pragma once

#include "backends/cpu/scalar.hpp"
#include "models/qwen2/rotary.hpp"

namespace faults {
using inference::tensor::Matrix;
using inference::cpu::Scalar;

enum class Fault { none, bias, rotation, future, group };

// Test-only operators. Change one operation in the first block.
struct Backend : Scalar {
    Fault fault;
    explicit Backend(Fault value) : fault(value) {}

    Matrix project(const Matrix& x, const Matrix& w, std::span<const float> bias = {}) {
        if (fault == Fault::bias && !bias.empty()) {
            fault = Fault::none;
            return Scalar::project(x,w);
        }
        return Scalar::project(x,w,bias);
    }

    Matrix attention(const Matrix& q, const Matrix& k, const Matrix& v, std::size_t width) {
        if (fault == Fault::future) {
            fault = Fault::none;
            auto changed = q;
            std::ranges::copy(q.row(0),changed.row(1).begin());
            const auto leaked = Scalar::attention(changed,k,v,width);
            auto out = Scalar::attention(q,k,v,width);
            std::ranges::copy(leaked.row(1),out.row(0).begin());
            return out;
        }
        if (fault == Fault::group) {
            fault = Fault::none;
            // Expand [0,1] to [0,1,0,1] instead of [0,0,1,1].
            auto expand = [&](const Matrix& kv) {
                Matrix out(q.rows(),q.cols());
                if (q.cols() != kv.cols()*2) throw std::logic_error("expected tiny groups");
                for (std::size_t i=0; i<q.rows(); ++i) {
                    auto middle = std::ranges::copy(kv.row(i),out.row(i).begin()).out;
                    std::ranges::copy(kv.row(i),middle);
                }
                return out;
            };
            return Scalar::attention(q,expand(k),expand(v),width);
        }
        return Scalar::attention(q,k,v,width);
    }
};

struct Rotary {
    bool swapped;
    Matrix operator()(const Matrix& x, std::size_t width, std::size_t past) {
        if (!swapped) return inference::qwen2::rotate(x,width,past);
        swapped = false;
        auto swap_halves = [=](Matrix& m) {
            for (auto values = m.data(); !values.empty(); values = values.subspan(width)) {
                auto head = values.first(width);
                std::ranges::rotate(head,head.begin()+width/2);
            }
        };
        auto q = x;
        swap_halves(q);
        auto out = inference::qwen2::rotate(q,width,past);
        swap_halves(out);
        return out;
    }
};
} // namespace faults
