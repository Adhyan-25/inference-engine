#pragma once

#include "core/tensor/matrix.hpp"
#include <cmath>

namespace inference::cpu {
using tensor::Matrix;

inline void softmax(std::span<float> scores) {
    if (scores.empty()) throw std::invalid_argument("empty attention");
    const float peak = *std::ranges::max_element(scores);
    float total = 0, correction = 0;
    for (auto& score : scores) {
        score = std::exp(score - peak);
        // Compensate tiny contributions that individually round away after the maximum.
        const float increment = score - correction;
        const float next = total + increment;
        correction = (next - total) - increment;
        total = next;
    }
    if (!std::isfinite(total) || total <= 0) throw std::domain_error("invalid softmax");
    for (auto& score : scores) score /= total;
}

// Queries occupy the suffix [past, past + q.rows()) of the visible K/V prefix.
inline Matrix causal(const Matrix& q, const Matrix& k, const Matrix& v,
                     std::size_t width, std::size_t past = 0) {
    if (!width || !q.rows() || past > k.rows() || q.rows() != k.rows()-past || k.rows() != v.rows() ||
        k.cols() != v.cols() || k.cols() % width || q.cols() % k.cols())
        throw std::invalid_argument("grouped attention dimensions");
    const auto queries_per_kv = q.cols() / k.cols();
    const float scale = 1.f / std::sqrt(static_cast<float>(width));
    Matrix output(q.rows(),q.cols());
    std::vector<float> scratch(k.rows());
    for (std::size_t i = 0; i < q.rows(); ++i) {
        auto scores = std::span(scratch).first(past + i + 1);
        for (std::size_t h = 0; h < q.cols() / width; ++h) {
            const auto offset = (h / queries_per_kv) * width;
            const auto query = q.row(i).subspan(h * width, width);
            auto out = output.row(i).subspan(h * width, width);
            for (std::size_t j = 0; j < scores.size(); ++j) {
                const auto key = k.row(j).subspan(offset, width);
                float sum = 0;
                for (std::size_t t = 0; t < width; ++t) sum += query[t] * key[t];
                scores[j] = sum * scale;
            }
            softmax(scores);
            for (std::size_t t = 0; t < width; ++t) {
                float correction = 0;
                for (std::size_t j = 0; j < scores.size(); ++j) {
                    const float increment = scores[j] * v.row(j)[offset+t] - correction;
                    const float next = out[t] + increment;
                    correction = (next - out[t]) - increment;
                    out[t] = next;
                }
            }
        }
    }
    return output;
}

} // namespace inference::cpu
