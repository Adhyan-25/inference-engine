#pragma once

#include "core/tensor/checked.hpp"
#include <algorithm>
#include <span>
#include <vector>

namespace inference::tensor {

// Dense FP32 working storage. Dimensions never change independently of storage.
class Matrix {
    std::size_t width_;
    std::vector<float> values_;

    static std::size_t count(std::size_t rows, std::size_t width) {
        if (!rows || !width) throw std::invalid_argument("empty matrix");
        const auto n = checked::multiply(rows, width);
        checked::multiply(n, sizeof(float));
        return n;
    }

public:
    Matrix(std::size_t rows, std::size_t width, float value = 0)
        : width_(width), values_(count(rows, width), value) {}
    Matrix(const Matrix&) = default;
    Matrix(Matrix&&) noexcept = default;
    Matrix& operator=(const Matrix&) = delete;
    Matrix& operator=(Matrix&&) noexcept = default;
    std::size_t rows() const { return values_.size() / width_; }
    std::size_t cols() const { return width_; }
    std::span<const float> data() const { return values_; }
    std::span<float> data() { return values_; }
    std::span<const float> row(std::size_t i) const {
        if (i >= rows()) throw std::out_of_range("matrix row");
        return data().subspan(i * width_, width_);
    }
    std::span<float> row(std::size_t i) {
        if (i >= rows()) throw std::out_of_range("matrix row");
        return data().subspan(i * width_, width_);
    }
};

} // namespace inference::tensor
