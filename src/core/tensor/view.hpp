#pragma once

#include "core/tensor/checked.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <vector>

namespace inference::tensor {

enum class Type { f32, f16, bf16 };
using Shape = std::vector<std::size_t>;

struct Layout {
    Type type;
    Shape dimensions;
    Shape byte_strides;
    std::size_t origin = 0;

    std::size_t width() const {
        switch (type) {
            case Type::f32: return 4;
            case Type::f16:
            case Type::bf16: return 2;
        }
        throw std::invalid_argument("unknown tensor type");
    }

    // All axes have positive extents and strides. End is exclusive.
    std::size_t end() const {
        const auto bytes = width();
        if (dimensions.empty() || dimensions.size() != byte_strides.size() || origin % bytes)
            throw std::invalid_argument("invalid tensor rank or origin");
        auto limit = checked::add(origin, bytes);
        for (std::size_t i = 0; i < dimensions.size(); ++i) {
            if (!dimensions[i] || !byte_strides[i] || byte_strides[i] % bytes)
                throw std::invalid_argument("invalid dimension or stride");
            limit = checked::add(limit, checked::multiply(dimensions[i] - 1, byte_strides[i]));
        }
        return limit;
    }
};

template<bool Writable>
class View {
    using Byte = std::conditional_t<Writable, std::byte, const std::byte>;
    using Buffer = std::vector<std::byte>;
    using Owner = std::conditional_t<Writable, Buffer, const Buffer>;
    std::shared_ptr<Owner> owner_;
    Layout layout_;

    View(std::shared_ptr<Owner> owner, Layout layout)
        : owner_(std::move(owner)), layout_(std::move(layout)) {
        if (!owner_ || layout_.end() > owner_->size())
            throw std::out_of_range("view exceeds storage");
    }

public:
    View(const View&) = default;
    View(View&&) noexcept = default;
    View& operator=(const View&) = delete;
    View& operator=(View&&) noexcept = default;

    // Copy the layout too. Moving a caller's vectors would preserve writable aliases.
    static View freeze(std::span<const std::byte> bytes, const Layout& layout) requires (!Writable) {
        if (layout.end() > bytes.size()) throw std::out_of_range("short weight buffer");
        return View(std::make_shared<const Buffer>(bytes.begin(), bytes.end()), layout);
    }

    static View allocate(std::size_t bytes, const Layout& layout) requires Writable {
        if (layout.end() > bytes) throw std::out_of_range("short scratch buffer");
        return View(std::make_shared<Buffer>(bytes), layout);
    }

    const Layout& layout() const { return layout_; }

    View slice(std::size_t axis, std::size_t start, std::size_t count) const {
        auto sub = layout_;
        const auto size = sub.dimensions.at(axis);
        if (!count || start >= size || count > size - start)
            throw std::out_of_range("slice outside parent");
        sub.origin = checked::add(sub.origin, checked::multiply(start, sub.byte_strides[axis]));
        sub.dimensions[axis] = count;
        return View(owner_, std::move(sub));
    }

    std::span<Byte> element(std::initializer_list<std::size_t> indices) const {
        if (!owner_ || indices.size() != layout_.dimensions.size())
            throw std::invalid_argument("invalid view or index rank");
        auto offset = layout_.origin;
        std::size_t axis = 0;
        for (auto i : indices) {
            if (i >= layout_.dimensions[axis]) throw std::out_of_range("index outside view");
            offset = checked::add(offset, checked::multiply(i, layout_.byte_strides[axis]));
            ++axis;
        }
        return std::span<Byte>(*owner_).subspan(offset, layout_.width());
    }
};

using Weights = View<false>;
using Scratch = View<true>;

} // namespace inference::tensor
