#include "../../check.hpp"
#include "../../negative/checkpoint.hpp"
#include "models/qwen2/checkpoint.hpp"
#include "runtime/planning/load.hpp"
#include "runtime/sampling/greedy.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>

using namespace inference;
using tensor::Matrix;
using qwen2::CheckpointDecoder;
using faults::Fault;
using Tokens = std::span<const std::uint32_t>;

static CheckpointDecoder load_decoder() {
    // Reserve decoder scratch independently from 4 MiB for gains, biases,
    // metadata, test references, mask and retained repeat scores.
    constexpr planning::Live live{0,70u << 20,4u << 20};
    constexpr std::size_t cap = 1u << 30;
    safetensors::Source source("assets/weights/qwen2.5-0.5b/model.safetensors");
    auto plan = planning::estimate(source,live);
    auto model = planning::load(source,live,cap,std::nullopt);
    std::printf("CPU weight_bytes=%zu peak_with_reserves=%zu cap=%zu scratch_reserve=%zu\n",
                plan.weight_bytes,plan.peak_bytes,cap,live.scratch_bytes);
    weights::Resident resident(std::move(model));
    {
        auto copy = std::move(resident);
        CHECK(copy.at("model.norm.weight").words.size() == 896);
    }
    CHECK(resident.at("model.norm.weight").words.size() == 896);
    return CheckpointDecoder(qwen2::bind_checkpoint(resident),30);
}

static void check_ownership() {
    auto table = [] {
        safetensors::Source source("assets/weights/qwen2.5-0.5b/model.safetensors");
        weights::Resident owner(planning::load(source,{},1u << 30,std::nullopt));
        weights::HalfMatrix view(owner,"model.embed_tokens.weight");
        {
            auto copy = std::move(view);
            CHECK(copy.rows() == 151936 && copy.cols() == 896);
        }
        return weights::HalfMatrix(view);
    }();
    std::array<float,896> row;
    table.widen(9707,row);
    CHECK(std::ranges::any_of(row,[](float x){ return x != 0; }));
    rejects<std::out_of_range>([&]{ table.widen(table.rows(),row); });
    std::puts("PASS moved views retain the allocation after source and owner destruction");
}

static Matrix reference(const std::string& name, const std::string& key,
                        std::size_t rows, std::size_t cols) {
    std::ifstream file("build/qwen-references/stored/"+name+"/"+key+".f32",std::ios::binary);
    Matrix result(rows,cols);
    auto bytes = std::as_writable_bytes(result.data());
    CHECK(file.read(reinterpret_cast<char*>(bytes.data()),bytes.size()));
    return result;
}

struct Peak {
    double error = -1;
    std::string key;
    std::size_t row = 0, col = 0;

    void update(std::string_view label, std::size_t i, std::size_t cols, double absolute) {
        CHECK(std::isfinite(absolute));
        if (absolute > error) {
            error = absolute;
            key = label;
            row = i/cols;
            col = i%cols;
        }
    }
};

static void scores(std::span<const float> actual, std::span<const float> expected) {
    CHECK(actual.size() == 151936 && expected.size() == actual.size());
    double squared = 0, ref_squared = 0, norm_squared = 0, dot = 0;
    Peak worst;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i], b = expected[i], diff = a - b;
        worst.update("logits",i,actual.size(),std::abs(diff));
        squared += diff*diff;
        ref_squared += b*b;
        norm_squared += a*a;
        dot += a*b;
    }
    const double relative = ref_squared ? std::sqrt(squared/ref_squared) : 0;
    const double cosine = ref_squared && norm_squared ? dot/std::sqrt(ref_squared*norm_squared) : 0;
    std::printf("raw=%zu worst=%zu max_abs=%.10g relative_l2=%.10g cosine=%.12g\n",
                actual.size(),worst.col,worst.error,relative,cosine);
    CHECK(worst.error <= .05);
    if (ref_squared) CHECK(norm_squared > 0 && relative <= .001 && cosine >= .9999);

    std::vector<std::uint8_t> valid(actual.size());
    std::fill_n(valid.begin(),151644,1);
    valid[151645] = 1;
    constexpr std::array stops{151643u,151645u};
    const auto chosen = sampling::greedy(actual,valid,stops);
    const auto top = sampling::greedy(expected,valid,stops);
    valid[top.id] = 0;
    const auto runner = sampling::greedy(expected,valid,stops);
    const double margin = double(expected[top.id]) - expected[runner.id];
    std::printf("expected=%u second=%u margin=%.10g chosen=%u %s %s\n",
                top.id,runner.id,margin,chosen.id,margin > .10 ? "decisive" : "near-tie",
                top.id == chosen.id ? "match" : "mismatch");
    if (margin > .10) CHECK(chosen.id == top.id);
}

static void anchor(const CheckpointDecoder& decoder, const std::string& name, Tokens ids,
                   const std::string& logits = "logits") {
    std::printf("anchor=%s prefix=%zu ids=",name.c_str(),ids.size());
    for (auto id : ids) std::printf("%u ",id);
    std::puts("");
    cpu::Half cpu;
    std::array<Peak,3> peaks;
    unsigned checked = 0, layers = 0;
    auto trace = [&](std::size_t layer, std::string_view label, const Matrix& value) {
        if (label == "output") ++layers;
        if (label == "logits") return;
        auto key = std::string(label);
        if (label != "embedding" && label != "final_norm") {
            if (layer != 0 && layer != 12 && layer != 23) return;
            key = "b" + std::to_string(layer) + "." + key;
        }
        CHECK(value.rows() == ids.size());
        const auto ref = reference(name,key,ids.size(),value.cols());
        auto& peak = peaks[layer == 0 ? 0 : layer == 12 ? 1 : 2];
        for (std::size_t i = 0; i < value.data().size(); ++i)
            peak.update(key,i,value.cols(),std::abs(double(value.data()[i])-ref.data()[i]));
        ++checked;
    };
    const auto actual = decoder.forward(ids,cpu,trace);
    CHECK(layers == 24 && checked == 53 && actual.rows() == 1);
    for (const auto& p : peaks)
        std::printf("intermediate worst=%s[%zu,%zu] abs=%.10g\n",p.key.c_str(),p.row,p.col,p.error);
    const auto expected = reference(name,logits,1,151936);
    scores(actual.data(),expected.data());
    const auto again = decoder.forward(ids,cpu);
    CHECK(std::ranges::equal(again.data(),actual.data()));
    std::puts("PASS 24 layers, 53 checkpoints and deterministic repeat");
}

struct EndProbe {};
struct Difference {
    std::string key;
    std::size_t row, col, width;
    double error;
};

static void probe(const CheckpointDecoder& decoder, Tokens ids, Fault fault,
                  std::string_view expected = {}) {
    // Inspect the shortest prefix that can expose each fault, in decoder order.
    faults::Checkpoint backend(fault);
    auto trace = [&](std::size_t layer, std::string_view label, const Matrix& value) {
        CHECK(layer == 0);
        const auto key = label == "embedding" ? std::string(label) : "b0."+std::string(label);
        const auto ref = reference("uneven",key,ids.size(),value.cols());
        Peak peak;
        std::size_t first = value.data().size();
        for (std::size_t i = 0; i < value.data().size(); ++i) {
            const auto error = std::abs(double(value.data()[i]) - ref.data()[i]);
            peak.update(key,i,value.cols(),error);
            if (error > 1e-5 + 1e-4*std::abs(ref.data()[i])) first = std::min(first,i);
        }
        if (first != value.data().size())
            throw Difference{key,first/value.cols(),first%value.cols(),value.cols(),peak.error};
        if (label == "attention") throw EndProbe{};
    };
    try {
        decoder.forward(ids,backend,trace,faults::Rotary{fault == Fault::rotation});
        CHECK(false);
    } catch (const EndProbe&) {
        CHECK(expected.empty());
    } catch (const Difference& d) {
        std::printf("CPU fault=%s prefix=%zu first=%s[%zu,%zu] shape=%zux%zu worst_abs=%.10g\n",
                    fault == Fault::bias ? "bias" : fault == Fault::rotation ? "rotation" :
                    fault == Fault::future ? "future" : "group",
                    ids.size(),d.key.c_str(),d.row,d.col,ids.size(),d.width,d.error);
        CHECK(d.key == expected && d.row == (fault == Fault::rotation ? 1u : 0u));
        CHECK(d.col == (fault == Fault::group ? 64u : 0u));
    }
}

static std::vector<std::uint32_t> read_ids(unsigned count) {
    unsigned n;
    CHECK(std::cin >> n && n == count);
    std::vector<std::uint32_t> result(n);
    for (auto& id : result) CHECK(std::cin >> id && id < 151665);
    return result;
}

int main() try {
    std::setvbuf(stdout,nullptr,_IONBF,0);
    auto raw = read_ids(1), uneven = read_ids(17), chat = read_ids(30);
    check_ownership();
    const auto decoder = load_decoder();
    std::printf("uncached_plan_scratch=%zu\n",decoder.scratch_bytes());
    CHECK(decoder.scratch_bytes() <= (70u << 20));
    cpu::Half backend;
    rejects<std::invalid_argument>([&]{ decoder.forward(std::array<std::uint32_t,31>{},backend); });
    auto one = Tokens(uneven).first(1), two = Tokens(uneven).first(2);
    probe(decoder,one,Fault::none);
    probe(decoder,two,Fault::none);
    probe(decoder,one,Fault::bias,"b0.q");
    probe(decoder,one,Fault::rotation);
    probe(decoder,two,Fault::rotation,"b0.q_rot");
    probe(decoder,one,Fault::future);
    probe(decoder,two,Fault::future,"b0.attention");
    probe(decoder,one,Fault::group,"b0.attention");
    anchor(decoder,"raw",raw);
    anchor(decoder,"uneven",Tokens(uneven).first(9),"logits.p8");
    anchor(decoder,"uneven",uneven);
    anchor(decoder,"chat",chat);
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
