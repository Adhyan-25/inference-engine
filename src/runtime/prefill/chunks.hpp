#pragma once

#include "runtime/cache/contiguous.hpp"

namespace inference::prefill {

using tensor::Matrix;
using Tokens = std::span<const std::uint32_t>;

// In addition to the decoder's per-chunk bound, allow one layer of widened
// K/V prefix rows and one attention score for every visible position.
inline std::size_t scratch(std::size_t decoder_bytes, std::size_t positions) {
    if (!positions || positions > 4096) throw std::invalid_argument("invalid prefix capacity");
    return checked::add(decoder_bytes,checked::multiply(positions,(2*128+1)*sizeof(float)));
}

template<class Backend>
class Cached : public Backend {
    cache::Contiguous& cache_;
    cache::Interval step_;
    std::size_t layer_ = 0;

    Matrix prefix(cache::Plane plane) const {
        Matrix result(step_.first+step_.count,128);
        for (std::size_t p = 0; p < result.rows(); ++p)
            for (std::size_t h = 0; h < 2; ++h) {
                const auto row = cache_.working(step_,plane,layer_,h,p);
                std::ranges::transform(row,result.row(p).subspan(h*64).begin(),numeric::from_half);
            }
        return result;
    }

public:
    Cached(Backend backend, cache::Contiguous& cache, cache::Interval step)
        : Backend(std::move(backend)), cache_(cache), step_(step) {}
    std::size_t prefix_length() const noexcept { return cache_.valid(); }

    Matrix attention(const Matrix& q, const Matrix& rotated_keys, const Matrix& values,
                     std::size_t width) {
        cache_.stage(step_,layer_,rotated_keys,values);
        const auto keys = prefix(cache::Plane::key);
        const auto vals = prefix(cache::Plane::value);
        ++layer_;
        return this->attention_suffix(q,keys,vals,width,step_.first);
    }
};

struct Result {
    cache::Interval interval;
    std::optional<Matrix> scores;
};

// The caller owns publication. A successful operation is private until commit.
template<class Decoder, class Backend>
Result execute(const Decoder& decoder, Backend backend, cache::Contiguous& cache,
               Tokens ids, bool predict) {
    if (scratch(decoder.scratch_bytes(),cache.capacity()) > cache.plan().scratch_bytes)
        throw std::length_error("cached scratch exceeds reservation");
    const auto interval = cache.begin(ids.size());
    try {
        Cached<Backend> ops(std::move(backend),cache,interval);
        auto scores = decoder.step(ids,ops,interval.first,predict);
        if (!cache.ready(interval) || scores.has_value() != predict)
            throw std::logic_error("incomplete decoder step");
        return {interval,std::move(scores)};
    } catch (...) {
        cache.discard(interval);
        throw;
    }
}

template<class Decoder, class Backend>
Result next(const Decoder& decoder, Backend backend, cache::Contiguous& cache, Tokens prompt) {
    const auto past = cache.valid();
    if (prompt.size() != cache.plan().prompt || past >= prompt.size() || cache.pending())
        throw std::invalid_argument("expected the reserved prompt during prefill");
    const auto remaining = prompt.size()-past;
    const auto count = std::min(remaining,cache.plan().chunk);
    return execute(decoder,std::move(backend),cache,prompt.subspan(past,count),count == remaining);
}

} // namespace inference::prefill
