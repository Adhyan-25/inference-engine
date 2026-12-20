#include "runtime/session/generation.hpp"
#include "../check.hpp"
#include <cstdio>
#include <latch>
#include <limits>
#include <thread>

using namespace inference;
using runtime::Generation;
using tensor::Matrix;

struct ScriptBackend {
    Matrix attention_suffix(const Matrix& q, const Matrix& k, const Matrix& v,
                            std::size_t width, std::size_t past) const {
        CHECK(q.rows()+past == k.rows() && k.rows() == v.rows() && width == 64);
        return q;
    }
};

struct Script {
    std::vector<std::vector<std::uint32_t>>& calls;
    bool fail = false;
    std::size_t scratch = 1u << 20;
    std::size_t scratch_bytes() const { return scratch; }

    template<class Ops>
    std::optional<Matrix> step(prefill::Tokens ids, Ops& ops, std::size_t past, bool predict) const {
        calls.emplace_back(ids.begin(),ids.end());
        CHECK(ops.prefix_length() == past);
        Matrix k(ids.size(),128), v(ids.size(),128), q(ids.size(),896);
        for (unsigned layer = 0; layer < 24; ++layer) {
            ops.attention(q,k,v,64);
            if (fail && layer == 3) throw std::runtime_error("injected failure");
        }
        if (!predict) return {};
        return Matrix(1,1,1.f);
    }
};

static constexpr std::array choices{planning::Bucket{16,2u << 20}};
static auto choose_a = [](auto){ return 32u; };
static auto letter = [](auto id){ return std::string(1,char('A'+id-32)); };

static void terminal(Generation& gen, Status expected, std::uint64_t sequence = 1) {
    const auto event = gen.pop();
    CHECK(event && event->sequence == sequence && event->event.status == expected);
    CHECK(event->event.text.empty() && !gen.pop() && !gen.cancel());
    CHECK(gen.state().status == expected && !gen.state().active);
}

static auto prompt() {
    std::vector<std::uint32_t> ids(17);
    for (unsigned i = 0; i < ids.size(); ++i) ids[i] = 100+i;
    return ids;
}

static void trace(planning::CpuPool& pool, std::size_t chunk) {
    const std::array buckets{planning::Bucket{chunk,2u << 20}};
    Generation gen(pool,prompt(),3,buckets,65536);
    std::vector<std::vector<std::uint32_t>> calls;
    unsigned selected = 0;
    const auto issue = [&] {
        return gen.execute(Script{calls},ScriptBackend{},[&](auto){
            ++selected;
            return 32u+static_cast<unsigned>(gen.state().committed_ids);
        },letter);
    };
    std::optional<cache::Interval> old;
    std::string delivered;
    while (gen.state().status == Status::ok) {
        auto before = gen.state();
        auto ticket = issue();
        CHECK(ticket && ticket->first == before.valid && gen.state().active);
        before.active = true;
        CHECK(!issue() && !gen.pop() && gen.state() == before);
        const auto claim = pool.claimed();
        const auto reject = [&](cache::Interval wrong) {
            CHECK(!gen.commit(wrong) && gen.state() == before);
            CHECK(!gen.pop() && pool.claimed() == claim);
        };
        const auto [epoch,op,first,count] = *ticket;
        reject({epoch+1,op,first,count});
        reject({epoch,op+1,first,count});
        reject({epoch,op,first+1,count});
        reject({epoch,op,first,count+1});
        if (old) reject(*old);
        CHECK(gen.commit(*ticket));
        const auto after = gen.state();
        CHECK(!after.active && !gen.commit(*ticket) && gen.state() == after);
        old = ticket;
        CHECK(after.valid == before.valid+ticket->count);
        if (after.valid < 17) {
            CHECK(!selected && !after.pending && !after.committed_ids && !gen.pop());
        } else {
            auto event = gen.pop();
            CHECK(event && event->sequence == selected && event->event.status == Status::ok);
            delivered += event->event.text;
            CHECK(after.valid == 16+selected && after.committed_ids == selected);
            if (selected == 3) CHECK(!after.pending && after.status == Status::length_limit);
            else CHECK(after.pending == 31+selected && after.status == Status::ok);
            std::printf("chunk=%zu valid=%zu pending=%s delivered=%s\n",chunk,after.valid,
                        after.pending ? std::to_string(*after.pending).c_str() : "none",delivered.c_str());
        }
    }
    CHECK(!issue() && delivered == "ABC" && selected == 3 && gen.state().valid == 19);
    CHECK(calls.size() == (17+chunk-1)/chunk+2);
    CHECK(calls[calls.size()-2] == std::vector<std::uint32_t>{32});
    CHECK(calls.back() == std::vector<std::uint32_t>{33});
    std::vector<std::uint32_t> seen;
    for (std::size_t i = 0; i < calls.size()-2; ++i)
        seen.insert(seen.end(),calls[i].begin(),calls[i].end());
    CHECK(seen == prompt());
    terminal(gen,Status::length_limit,4);
}

static void failed_private_write(planning::CpuPool& pool) {
    Generation gen(pool,prompt(),3,choices,65536);
    std::vector<std::vector<std::uint32_t>> calls;
    auto first = gen.execute(Script{calls},ScriptBackend{},choose_a,letter);
    CHECK(first && gen.commit(*first) && gen.state().valid == 16);
    const auto claim = pool.claimed();
    CHECK(!gen.execute(Script{calls,true},ScriptBackend{},choose_a,letter));
    const auto failed = gen.state();
    CHECK(calls.size() == 2 && calls.back().size() == 1);
    CHECK(failed.valid == 16 && !failed.pending && !failed.committed_ids && !failed.active);
    CHECK(!gen.commit({first->epoch,first->operation+1,16,1}));
    CHECK(!gen.commit(*first) && gen.state() == failed && pool.claimed() == claim);
    terminal(gen,Status::backend_failure);
}

static void rejected_step(planning::CpuPool& pool, std::size_t scratch,
                          std::uint32_t id, std::size_t bytes, Status expected) {
    Generation gen(pool,{9707},1,choices,65536);
    std::vector<std::vector<std::uint32_t>> calls;
    auto ticket = gen.execute(Script{calls,false,scratch},ScriptBackend{},
                              [=](auto){return id;},[=](auto){return std::string(bytes,'x');});
    CHECK(!ticket && !gen.state().valid && !gen.state().pending && !gen.state().committed_ids);
    CHECK(calls.empty() == (expected == Status::out_of_memory));
    terminal(gen,expected);
}

static void cancel_during_selection(planning::CpuPool& pool) {
    Generation gen(pool,{9707},1,choices,65536);
    std::vector<std::vector<std::uint32_t>> calls;
    std::latch selecting{1}, resume{1};
    const auto claim = pool.claimed();
    std::optional<cache::Interval> ticket;
    std::jthread worker([&] {
        ticket = gen.execute(Script{calls},ScriptBackend{},[&](auto) {
            selecting.count_down();
            resume.wait();
            return 32u;
        },letter);
    });
    selecting.wait();
    const bool cancelled = gen.cancel();
    const auto held = gen.state();
    const auto held_bytes = pool.claimed();
    resume.count_down();
    worker.join();
    CHECK(cancelled && held.active && held.status == Status::cancelled && held_bytes == claim);
    CHECK(!ticket && !gen.state().valid && !gen.state().pending && !gen.state().committed_ids);
    terminal(gen,Status::cancelled);
}

int main() try {
    planning::CpuPool pool(16u << 20,0,256,std::nullopt);
    for (unsigned chunk : {1,7,16,32}) trace(pool,chunk);
    CHECK(pool.claimed() == 0);
    std::vector<std::vector<std::uint32_t>> calls;
    auto decode = [](auto) -> std::string { throw std::logic_error("unexpected decode"); };
    for (unsigned stop : {151643u,151645u}) {
        Generation gen(pool,{9707},3,choices,65536);
        auto ticket = gen.execute(Script{calls},ScriptBackend{},[&](auto){ return stop; },decode);
        CHECK(ticket && gen.commit(*ticket) && gen.state().valid == 1);
        CHECK(!gen.state().committed_ids && !gen.state().pending);
        const auto stopped = gen.state();
        CHECK(!gen.commit(*ticket) && gen.state() == stopped);
        terminal(gen,Status::stopped);
    }
    {
        Generation gen(pool,{9707},3,choices,65536);
        const auto ticket = gen.execute(Script{calls},ScriptBackend{},choose_a,letter);
        CHECK(ticket && gen.cancel() && !gen.commit(*ticket));
        CHECK(!gen.state().valid && !gen.state().pending && !gen.state().committed_ids);
        terminal(gen,Status::cancelled);
    }
    failed_private_write(pool);
    rejected_step(pool,std::numeric_limits<std::size_t>::max(),32,1,Status::out_of_memory);
    rejected_step(pool,1u<<20,151644,1,Status::backend_failure);
    rejected_step(pool,1u<<20,32,65537,Status::output_failure);
    cancel_during_selection(pool);
    CHECK(!pool.claimed());
    std::puts("PASS 17+3, stale and duplicate tickets, both first stops, failed private write, "
              "scratch/ID/queue rejection, cancelled during selection and before commit");
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
