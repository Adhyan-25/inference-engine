#pragma once

#include "core/tensor/matrix.hpp"
#include "backends/cpu/feed_forward.hpp"
#include "backends/cpu/attention.hpp"
#include <cstdint>

namespace inference::cpu {
using tensor::Matrix;

struct Scalar {
    Matrix attention(const Matrix& q, const Matrix& k, const Matrix& v, std::size_t width) const {
        return causal(q, k, v, width);
    }

    Matrix norm(const Matrix& x, const Matrix& gains) const { return rms_norm(x, gains); }
    Matrix gated(const Matrix& gate, const Matrix& up) const { return silu_product(gate, up); }

    Matrix embed(const Matrix& table, std::span<const std::uint32_t> ids) const {
        for (auto id : ids)
            if (id >= table.rows()) throw std::out_of_range("embedding ID");
        Matrix result(ids.size(), table.cols());
        for (std::size_t i = 0; i < ids.size(); ++i)
            std::ranges::copy(table.row(ids[i]), result.row(i).begin());
        return result;
    }

    Matrix project(const Matrix& x, const Matrix& weights,
                   std::span<const float> bias = {}) const {
        if (x.cols() != weights.cols() || (!bias.empty() && bias.size() != weights.rows()))
            throw std::invalid_argument("projection dimensions");
        Matrix result(x.rows(), weights.rows());
        for (std::size_t i = 0; i < x.rows(); ++i) {
            const auto input = x.row(i);
            auto output = result.row(i);
            for (std::size_t j = 0; j < weights.rows(); ++j) {
                const auto w = weights.row(j);
                float sum = 0;
                for (std::size_t k = 0; k < input.size(); ++k) sum += input[k] * w[k];
                output[j] = bias.empty() ? sum : sum + bias[j];
            }
        }
        return result;
    }

    Matrix add(const Matrix& a, const Matrix& b) const {
        if (a.rows() != b.rows() || a.cols() != b.cols())
            throw std::invalid_argument("residual dimensions");
        Matrix result(a.rows(), a.cols());
        for (std::size_t i = 0; i < a.data().size(); ++i)
            result.data()[i] = a.data()[i] + b.data()[i];
        return result;
    }

    Matrix head(const Matrix& x, const Matrix& table, std::span<const std::uint32_t> rows) const {
        return project(embed(x, rows), table);
    }
};

} // namespace inference::cpu
