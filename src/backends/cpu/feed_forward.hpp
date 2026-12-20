#pragma once

#include "core/tensor/matrix.hpp"
#include <cmath>

namespace inference::cpu {
using tensor::Matrix;

inline Matrix rms_norm(const Matrix& x, const Matrix& gains) {
    if (gains.rows() != 1 || gains.cols() != x.cols())
        throw std::invalid_argument("normalization dimensions");
    Matrix result(x.rows(), x.cols());
    for (std::size_t i = 0; i < x.rows(); ++i) {
        const auto row = x.row(i);
        float peak = 0;
        for (float v : row) {
            if (!std::isfinite(v)) throw std::domain_error("nonfinite activation");
            peak = std::max(peak, std::abs(v));
        }
        // Scale before squaring only when the sum might exceed binary32.
        const auto n = static_cast<float>(x.cols());
        const float divisor = peak >= std::sqrt(std::numeric_limits<float>::max() / n) * .5f
                            ? peak : 1.f;
        float sum = 0;
        for (float v : row) {
            const float u = v / divisor;
            sum += u * u;
        }
        const float scale = 1.f / std::sqrt(sum / n + 1e-6f / divisor / divisor);
        auto out = result.row(i);
        for (std::size_t j = 0; j < x.cols(); ++j)
            out[j] = (row[j] / divisor) * scale * gains.data()[j];
    }
    return result;
}

inline Matrix silu_product(const Matrix& gate, const Matrix& up) {
    if (gate.rows() != up.rows() || gate.cols() != up.cols())
        throw std::invalid_argument("incompatible gate and up");
    Matrix result(gate.rows(), gate.cols());
    for (std::size_t i = 0; i < gate.data().size(); ++i) {
        const float g = gate.data()[i];
        const float silu = g < -80.f ? g * std::exp(g) / (1.f + std::exp(g))
                                     : g / (1.f + std::exp(-g));
        result.data()[i] = silu * up.data()[i];
    }
    return result;
}
} // namespace inference::cpu
