#pragma once

#include "core/numeric/precision.hpp"
#include "core/tensor/matrix.hpp"
#include <cmath>

namespace inference::qwen2 {
using tensor::Matrix;

// Each contiguous head pairs its first half with its second half.
inline Matrix rotate(const Matrix& x, std::size_t width, std::size_t past) {
    if (!x.rows() || !width || width % 2 || x.cols() % width)
        throw std::invalid_argument("invalid rotary dimensions");
    checked::add(past, x.rows() - 1);
    const auto half = width / 2;
    Matrix out(x.rows(), x.cols());
    for (std::size_t i = 0; i < half; ++i) {
        const auto frequency = static_cast<float>(std::pow(1'000'000.0, -2.0 * i / width));
        for (std::size_t row = 0; row < x.rows(); ++row) {
            const auto position = past + row;
            const float angle = static_cast<float>(position) * frequency;
            const auto c = static_cast<float>(std::cos(static_cast<double>(angle)));
            const auto s = static_cast<float>(std::sin(static_cast<double>(angle)));
            const auto input = x.row(row);
            auto output = out.row(row);
            for (auto j = i; j < x.cols(); j += width) {
                const float a = input[j], b = input[j + half];
                output[j] = position ? a * c - b * s : a;
                output[j + half] = position ? b * c + a * s : b;
                if (!std::isfinite(output[j]) || !std::isfinite(output[j + half]))
                    throw std::domain_error("nonfinite rotary result");
            }
        }
    }
    return out;
}

// Widen the FP16 cache representation for subsequent scalar arithmetic.
inline Matrix stored(const Matrix& x) {
    Matrix result(x.rows(), x.cols());
    std::ranges::transform(x.data(), result.data().begin(), [](float value) {
        return numeric::from_half(numeric::to_half(value));
    });
    return result;
}

} // namespace inference::qwen2
