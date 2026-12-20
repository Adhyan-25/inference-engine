#pragma once

#include "core/numeric/precision.hpp"
#include "store/safetensors/source.hpp"
#include <algorithm>
#include <array>
#include <memory_resource>

namespace inference::planning::detail { struct Materializer; }

namespace inference::weights {

inline constexpr std::size_t alignment = 64;

struct View {
    std::span<const std::uint16_t> words;
    std::span<const std::size_t> shape;
};

namespace detail {

// Fixed metadata for the pinned profile. The model outlives the source handle.
struct Entry {
    std::array<char, 96> name{};
    std::array<std::size_t, 2> shape{};
    std::size_t rank, offset, count;
};

struct Directory {
    std::array<Entry, 290> entries{};
    std::size_t size = 0;
    std::size_t bytes = 0;

    explicit Directory(std::span<const safetensors::Tensor> tensors) {
        if (tensors.empty() || tensors.size() > entries.size())
            throw std::invalid_argument("invalid weight count");
        for (const auto& [name, layout] : tensors) {
            auto& entry = entries[size++];
            const auto& shape = layout.dimensions;
            if (layout.type != tensor::Type::bf16 || shape.empty() || shape.size() > 2 ||
                name.empty() || name.size() >= entry.name.size())
                throw std::invalid_argument("invalid BF16 directory");
            std::copy(name.begin(), name.end(), entry.name.begin());
            std::copy(shape.begin(), shape.end(), entry.shape.begin());
            entry.rank = shape.size();
            entry.count = (layout.end() - layout.origin) / 2;
            if (entry.count != checked::multiply(shape.front(), shape.size() == 2 ? shape[1] : 1))
                throw std::invalid_argument("expected dense weights");
            const auto start = checked::align_up(bytes, alignment);
            entry.offset = start / 2;
            bytes = checked::add(start, checked::multiply(entry.count, 2));
        }
    }
};

struct Release {
    std::pmr::memory_resource* resource;
    std::size_t bytes;
    void operator()(std::uint16_t* data) const noexcept {
        resource->deallocate(data, bytes, alignment);
    }
};

inline void convert(std::span<std::uint16_t> dest, std::span<const std::uint16_t> src,
                    std::string_view name, std::size_t first) {
    const auto input = std::as_bytes(src);
    std::size_t i = 0;
    try {
        for (; i < src.size(); ++i)
            dest[i] = numeric::to_half(numeric::read_bf16_le(input.subspan(2 * i, 2)));
    } catch (const std::exception& error) {
        throw std::domain_error(std::string(name) + " at element " + std::to_string(first + i)
                                + " (zero-based): " + error.what());
    }
}

// Fixture sources exercise the same converter but cannot produce a Model.
template<class Source>
class Storage {
    friend struct planning::detail::Materializer;
    Directory directory_;
    std::unique_ptr<std::uint16_t[], Release> storage_;

    // The resource must outlive the model. Admission runs before the sole
    // weight allocation. Any failure during construction releases it.
    template<class Admit>
    Storage(const Source& source, std::pmr::memory_resource& resource, Admit admit)
        : directory_(source.tensors()), storage_(nullptr, {&resource, directory_.bytes}) {
        admit(directory_.bytes);
        storage_.reset(static_cast<std::uint16_t*>(resource.allocate(directory_.bytes, alignment)));
        std::size_t index = 0, next = 0;
        source.visit([&](const safetensors::Tensor& tensor, std::size_t first,
                         std::span<const std::uint16_t> words) {
            if (index >= directory_.size) throw std::runtime_error("unexpected tile");
            const auto& entry = directory_.entries[index];
            if (tensor.name != entry.name.data() || first != next || words.empty() ||
                words.size_bytes() > safetensors::tile_bytes || words.size() > entry.count - next)
                throw std::runtime_error("inconsistent weight stream");
            detail::convert({storage_.get() + entry.offset + first, words.size()}, words, tensor.name, first);
            next += words.size();
            if (next == entry.count) {
                next = 0;
                ++index;
            }
        });
        if (index != directory_.size) throw std::runtime_error("incomplete weight stream");
    }

public:
    View at(std::string_view name) const {
        if (!storage_) throw std::logic_error("empty model");
        if (name == "lm_head.weight") name = "model.embed_tokens.weight";
        for (std::size_t i = 0; i < directory_.size; ++i) {
            const auto& entry = directory_.entries[i];
            if (entry.name.data() == name)
                return {{storage_.get() + entry.offset, entry.count}, {entry.shape.data(), entry.rank}};
        }
        throw std::out_of_range("unknown weight");
    }
};

} // namespace detail

using Model = detail::Storage<safetensors::Source>;

} // namespace inference::weights
