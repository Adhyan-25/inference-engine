#pragma once

#include "backends/contract/plan/plan.hpp"
#include "models/qwen2/rotary.hpp"
#include <array>
#include <optional>
#include <string_view>

namespace inference::qwen2 {

template<class Weight>
struct BasicBlock {
    Matrix attn_norm;
    Weight q;
    Matrix q_bias;
    Weight k;
    Matrix k_bias;
    Weight v;
    Matrix v_bias;
    Weight o;
    Matrix ffn_norm;
    Weight gate, up, down;
};

template<class Weight>
struct BasicModel {
    Weight embedding;
    std::vector<BasicBlock<Weight>> blocks;
    Matrix final_norm;
    std::size_t head_width;

    const Weight& head() const { return embedding; }
};

using Block = BasicBlock<Matrix>;
using Model = BasicModel<Matrix>;

struct NoTrace {
    void operator()(std::size_t, std::string_view, const Matrix&) const {}
};

template<class Weight>
class BasicDecoder {
    using Weights = BasicModel<Weight>;
    const Weights model_;
    const std::uint64_t generation_;
    const plan::Plan execution_;

    static std::vector<plan::Operation> describe(const Weights& model, std::size_t rows) {
        using namespace plan;
        auto width = model.embedding.cols();
        auto d = model.head_width;
        if (model.blocks.empty() || !d || d % 2 || width % d || !rows || rows > 4096)
            throw std::invalid_argument("decoder dimensions");
        auto expect = [](const auto& m, std::size_t n, std::size_t w) {
            if (!n || m.rows() != n || m.cols() != w)
                throw std::invalid_argument("weight dimensions");
        };
        expect(model.embedding, model.embedding.rows(), width);
        expect(model.final_norm, 1, width);
        std::vector<Operation> ops{{Op::embedding, width}};
        for (const auto& b : model.blocks) {
            auto kv = b.k.rows(), hidden = b.gate.rows();
            if (!kv || kv % d || width % kv) throw std::invalid_argument("KV groups");
            expect(b.attn_norm,1,width);
            expect(b.q,width,width); expect(b.q_bias,1,width);
            expect(b.k,kv,width); expect(b.k_bias,1,kv);
            expect(b.v,kv,width); expect(b.v_bias,1,kv);
            expect(b.o,width,width);
            expect(b.ffn_norm,1,width);
            expect(b.gate,hidden,width); expect(b.up,hidden,width); expect(b.down,width,hidden);
            // Dense temporaries, one row of scores and one widened projection row.
            auto channels = checked::add(checked::multiply(8,width), checked::multiply(5,kv));
            channels = checked::add(channels, checked::multiply(3,hidden));
            auto floats = checked::multiply(rows, checked::add(channels,1));
            floats = checked::add(floats, std::max(width,hidden));
            ops.push_back({Op::block,width,Owner::cpu,checked::multiply(floats,sizeof(float))});
        }
        ops.push_back({Op::final_norm, width});
        ops.push_back({Op::head,model.head().rows(),Owner::cpu,checked::multiply(width,2*sizeof(float))});
        return ops;
    }

    template<class Backend, class Trace, class Rotation>
    Matrix block(Backend& ops, const Matrix& x, std::size_t layer, std::size_t past,
                 Trace& trace, Rotation& rot) const {
        const auto& b = model_.blocks[layer];
        auto record = [&](std::string_view name, Matrix value) {
            trace(layer, name, std::as_const(value));
            return value;
        };
        auto h = record("attn_norm", ops.norm(x,b.attn_norm));
        auto q = record("q", ops.project(h,b.q,b.q_bias.data()));
        auto k = record("k", ops.project(h,b.k,b.k_bias.data()));
        auto v = record("v", ops.project(h,b.v,b.v_bias.data()));
        auto qr = record("q_rot", rot(q,model_.head_width,past));
        auto kr = record("k_rot", rot(k,model_.head_width,past));
        auto keys = record("k_store", stored(kr));
        auto values = record("v_store", stored(v));
        auto context = record("attention", ops.attention(qr,keys,values,model_.head_width));
        auto projected = record("o", ops.project(context,b.o));
        auto residual = record("residual", ops.add(x,projected));
        auto norm = record("ffn_norm", ops.norm(residual,b.ffn_norm));
        auto gate = record("gate", ops.project(norm,b.gate));
        auto up = record("up", ops.project(norm,b.up));
        auto product = record("gated", ops.gated(gate,up));
        auto down = record("down", ops.project(product,b.down));
        return record("output", ops.add(residual,down));
    }

public:
    // Own either the dense fixture or immutable views retaining the checkpoint.
    BasicDecoder(const Weights& model, std::size_t max_rows, std::uint64_t generation = 1)
        : model_(model), generation_(generation),
          execution_(generation_, describe(model_,max_rows), max_rows,
                     [](const auto& op){ return op.owner == plan::Owner::cpu; }) {}

    std::size_t scratch_bytes() const noexcept { return execution_.scratch_bytes(); }

    template<class Backend, class Trace = NoTrace, class Rotation = decltype(&rotate)>
    Matrix forward(std::span<const std::uint32_t> ids, Backend& ops,
                   Trace&& trace = {}, Rotation rot = &rotate) const {
        auto scores = step(ids,ops,0,true,trace,std::move(rot));
        return std::move(scores.value());
    }

    // Cache-aware callers supply a backend that exposes the committed prefix
    // to attention. Intermediate prefill has no final norm or vocabulary head.
    template<class Backend, class Trace = NoTrace, class Rotation = decltype(&rotate)>
    std::optional<Matrix> step(std::span<const std::uint32_t> ids, Backend& ops,
                               std::size_t past, bool predict,
                               Trace&& trace = {}, Rotation rot = &rotate) const {
        if constexpr (requires { ops.prefix_length(); }) {
            if (ops.prefix_length() != past)
                throw std::invalid_argument("decoder position differs from backend prefix");
        } else if (past) {
            throw std::invalid_argument("a nonzero position requires cached attention");
        }
        numeric::ScopedFp32 guard;
        std::optional<Matrix> state;
        std::size_t layer = 0;
        execution_.run({generation_,ids,past}, [&](const plan::Segment& segment, plan::Step step) {
            for (auto& op : segment.ops) {
                switch (op.op) {
                case plan::Op::embedding:
                    state = ops.embed(model_.embedding, step.ids);
                    trace(layer, "embedding", std::as_const(*state));
                    break;
                case plan::Op::block:
                    state = block(ops, *state, layer++, step.past, trace, rot);
                    break;
                case plan::Op::final_norm:
                    if (!predict) { state.reset(); break; }
                    state = ops.norm(*state,model_.final_norm);
                    trace(layer, "final_norm", std::as_const(*state));
                    break;
                case plan::Op::head:
                    if (!predict) break;
                    state = ops.head(*state,model_.head(),
                                     std::array{checked::narrow<std::uint32_t>(step.ids.size()-1)});
                    for (float score : state->data())
                        if (!std::isfinite(score)) throw std::domain_error("nonfinite raw score");
                    trace(layer, "logits", std::as_const(*state));
                    break;
                }
            }
        });
        return state;
    }
};

using Decoder = BasicDecoder<Matrix>;

} // namespace inference::qwen2
