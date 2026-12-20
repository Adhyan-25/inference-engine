#pragma once

#include "core/tensor/view.hpp"
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace inference::safetensors {

inline constexpr std::size_t tile_bytes = 1 << 20;
inline constexpr std::size_t header_limit = 1 << 20;
inline constexpr std::size_t value_count = 494'032'768;
inline constexpr std::size_t file_bytes = 988'097'824;
inline constexpr std::string_view sha256 =
    "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe";

struct Tensor {
    std::string name;
    tensor::Layout layout; // dense BF16 with byte origin relative to payload start
};

class Source {
    struct State;
    std::unique_ptr<const State> state_;

public:
    explicit Source(const std::filesystem::path& path);
    ~Source();
    std::span<const Tensor> tensors() const;
    const Tensor& at(std::string_view name) const;

    // first_element is relative to this tensor. Words are borrowed until return.
    // Publish the converted generation only after the whole visit succeeds.
    using Visitor = std::function<void(const Tensor&, std::size_t first_element,
                                       std::span<const std::uint16_t> words)>;
    void visit(const Visitor& consume) const;
};

} // namespace inference::safetensors
