#pragma once

#include "store/weights/model.hpp"

namespace inference::weights {

// Taking the move-only model prevents a mutable shared owner from subsequently
// moving out the directory underneath existing views.
class Resident {
    friend class HalfMatrix;
    std::shared_ptr<const Model> storage_;
public:
    explicit Resident(Model&& model) : storage_(std::make_shared<const Model>(std::move(model))) {}
    Resident(const Resident&) = default;
    Resident& operator=(const Resident&) = default;
    View at(std::string_view name) const { return storage_->at(name); }
};

// Keep the immutable allocation and its directory alive with every matrix view.
class HalfMatrix {
    std::shared_ptr<const Model> owner_;
    View view_;
public:
    HalfMatrix(const Resident& owner, std::string_view name)
        : owner_(owner.storage_) {
        if (!owner_) throw std::invalid_argument("missing checkpoint");
        view_ = owner_->at(name);
        if (view_.shape.size() != 2) throw std::invalid_argument("expected a weight matrix");
    }

    // Rvalues copy shared ownership so neither view can outlive its backing.
    HalfMatrix(const HalfMatrix&) = default;
    HalfMatrix& operator=(const HalfMatrix&) = default;

    std::size_t rows() const { return view_.shape[0]; }
    std::size_t cols() const { return view_.shape[1]; }

    void widen(std::size_t row, std::span<float> dest) const {
        if (row >= rows()) throw std::out_of_range("weight row");
        if (dest.size() != cols()) throw std::invalid_argument("weight row width");
        const auto words = view_.words.subspan(row*cols(), cols());
        std::ranges::transform(words,dest.begin(),numeric::from_half);
    }
};

} // namespace inference::weights
