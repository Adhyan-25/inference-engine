#pragma once

#include "../check.hpp"
#include "core/tensor/matrix.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace fixture {
using inference::tensor::Matrix;
inline const std::filesystem::path root(FIXTURE_DIR);

class Weights {
    std::ifstream stream;
public:
    explicit Weights(const std::string& name)
        : stream(root / "tiny" / (name + ".bin"), std::ios::binary) { CHECK(stream); }
    Matrix take(std::size_t rows, std::size_t cols) {
        Matrix out(rows, cols);
        CHECK(stream.read(reinterpret_cast<char*>(out.data().data()),
                          inference::checked::narrow<std::streamsize>(out.data().size_bytes())));
        return out;
    }
    void finish() { CHECK(stream.peek() == EOF); }
};

inline Matrix golden(std::string label, std::size_t rows, std::string file = "asymmetric.fp32") {
    std::ifstream stream(root / "golden" / (file + ".txt"));
    std::string name;
    std::size_t count;
    while (stream >> name >> count) {
        if (name == label) {
            CHECK(rows && count % rows == 0);
            Matrix out(rows, count / rows);
            for (auto& x : out.data()) CHECK(stream >> x);
            return out;
        }
        stream.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    throw std::runtime_error("missing golden checkpoint " + label);
}

inline void close(float x, double ref) {
    CHECK(std::isfinite(x) && std::abs(x - ref) <= 1e-5 + 1e-4 * std::abs(ref));
}

inline void match(const Matrix& actual, const Matrix& expected) {
    CHECK(actual.rows() == expected.rows() && actual.cols() == expected.cols());
    for (std::size_t i = 0; i < actual.data().size(); ++i)
        close(actual.data()[i], expected.data()[i]);
}
} // namespace fixture
