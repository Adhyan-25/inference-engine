#pragma once

#include "backends/cpu/scalar.hpp"

namespace inference::cpu {

struct Half : Scalar {
    Matrix attention_suffix(const Matrix& q, const Matrix& k, const Matrix& v,
                            std::size_t width, std::size_t past) const {
        return causal(q,k,v,width,past);
    }

    template<class Table>
    Matrix embed(const Table& table, std::span<const std::uint32_t> ids) const {
        Matrix out(ids.size(),table.cols());
        for (std::size_t i = 0; i < ids.size(); ++i) table.widen(ids[i],out.row(i));
        return out;
    }

    template<class Table>
    Matrix project(const Matrix& x, const Table& table, std::span<const float> bias = {}) const {
        if (table.cols() != x.cols() || (!bias.empty() && bias.size() != table.rows()))
            throw std::invalid_argument("projection dimensions");
        Matrix out(x.rows(),table.rows());
        // Reuse each widened row across every token, in increasing channel order.
        std::vector<float> weight(table.cols());
        for (std::size_t j = 0; j < table.rows(); ++j) {
            table.widen(j,weight);
            for (std::size_t i = 0; i < x.rows(); ++i) {
                const auto input = x.row(i);
                float sum = 0;
                for (std::size_t k = 0; k < input.size(); ++k) sum += input[k] * weight[k];
                out.row(i)[j] = bias.empty() ? sum : sum + bias[j];
            }
        }
        return out;
    }

    template<class Table>
    Matrix head(const Matrix& x, const Table& table, std::span<const std::uint32_t> rows) const {
        return project(Scalar::embed(x,rows),table);
    }
};

} // namespace inference::cpu
