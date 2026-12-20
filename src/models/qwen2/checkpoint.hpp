#pragma once

#include "models/qwen2/decoder.hpp"
#include "store/weights/half_matrix.hpp"

namespace inference::qwen2 {

using CheckpointDecoder = BasicDecoder<weights::HalfMatrix>;

// Bind the exact single-shard 0.5B layout already checked by the source reader.
inline BasicModel<weights::HalfMatrix> bind_checkpoint(const weights::Resident& storage) {
    auto matrix = [&](const std::string& name) {
        return weights::HalfMatrix(storage,name);
    };
    auto vector = [&](const std::string& name) {
        const auto view = storage.at(name);
        if (view.shape.size() != 1) throw std::invalid_argument("expected a gain or bias vector");
        Matrix result(1,view.words.size());
        std::ranges::transform(view.words,result.data().begin(),numeric::from_half);
        return result;
    };
    BasicModel<weights::HalfMatrix> result{
        matrix("model.embed_tokens.weight"),{},vector("model.norm.weight"),64
    };
    result.blocks.reserve(24);
    for (unsigned i = 0; i < 24; ++i) {
        const auto layer = "model.layers." + std::to_string(i) + ".";
        const auto attn = layer + "self_attn.";
        result.blocks.push_back({
            vector(layer+"input_layernorm.weight"),
            matrix(attn+"q_proj.weight"), vector(attn+"q_proj.bias"),
            matrix(attn+"k_proj.weight"), vector(attn+"k_proj.bias"),
            matrix(attn+"v_proj.weight"), vector(attn+"v_proj.bias"),
            matrix(attn+"o_proj.weight"),
            vector(layer+"post_attention_layernorm.weight"),
            matrix(layer+"mlp.gate_proj.weight"), matrix(layer+"mlp.up_proj.weight"),
            matrix(layer+"mlp.down_proj.weight")
        });
    }
    return result;
}

} // namespace inference::qwen2
