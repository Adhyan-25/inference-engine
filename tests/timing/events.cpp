#include "benchmarks/events/client.hpp"
#include "../check.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>

using namespace inference::timing;
using namespace std::chrono_literals;

constexpr Limits limits{750, 50, 90, 64};

static Sink bursts(Diagnostics* trace) {
    Sink sink({1, 0, Time{}, Work::fixed, false});
    sink.submit({0, Time{}});
    sink.commit({1, Time{} + 75ms}, 1);
    std::array<Token, 16> ids;
    std::size_t sequence = 2;
    Token start = 1;
    for (auto time : {90ms, 390ms, 690ms, 990ms}) {
        std::iota(ids.begin(), ids.end(), start);
        if (trace) trace->push(start);
        sink.fragment({sequence++, Time{} + time}, ids, "abcdefghijklmnop");
        start += 16;
    }
    sink.finish({sequence, Time{} + 1s}, Finish::length, 64);
    return sink;
}

static void invisible_gap() {
    Diagnostics ring(2);
    const auto traced = bursts(&ring), plain = bursts(nullptr);
    CHECK(ring.size() == 2 && ring.dropped() == 2);
    CHECK(ring.oldest(0) == 33 && ring.oldest(1) == 49);
    CHECK(std::ranges::equal(traced.ids(), plain.ids()) && traced.text() == plain.text());
    CHECK(plain.ids().size() == 64 && plain.ids().back() == 64);
    CHECK(plain.first_commit() == 1 && plain.events()[1].stamp.at == Time{} + 75ms);
    CHECK(plain.events()[2].count == 16 && plain.events()[2].bytes == 16);
    auto m = plain.metrics();
    CHECK(m.ttft == 90ms && m.first_to_last == 900ms && m.terminal == 1s);
    CHECK(std::abs(m.tpot_ms.value() - 14.285714285714286) < 1e-12);
    CHECK(std::abs(m.ids_per_second.value() - 70) < 1e-12);
    CHECK(m.max_gap == 300ms && milliseconds(*m.max_gap) > limits.gap_ms);
    std::printf("invisible_gap ttft=90ms tpot=%.12fms max_gap=300ms gap_pass=false "
                "ids=64 dropped_diagnostics=%zu\n", *m.tpot_ms, ring.dropped());
}

static Sink attempt(Arrival a, std::size_t index) {
    Sink s(a);
    const auto first = a.scheduled + (index < 60 ? 751ms : 90ms);
    s.submit({0, a.scheduled});
    s.commit({1, first - 1ms}, 0);
    auto at = first;
    for (std::size_t i = 0; i < 64; ++i) {
        if (i) {
            if (index >= 60 && index < 120) at += 51ms;
            else if (index >= 120 && index < 180 && i == 1) at += 91ms;
            else at += 10ms;
        }
        s.fragment({i + 2, at}, std::array{static_cast<Token>(i)}, "x");
    }
    s.finish({66, at + 1ms}, Finish::length, 64);
    return s;
}

static void disjoint_misses() {
    std::vector<Time> schedule;
    for (int i = 0; i < 10000; ++i) schedule.push_back(Time{} + i * 5ms);
    Trial trial(2, std::move(schedule), limits, 0ms);
    rejects<std::logic_error>([&]{ trial.counts(); });
    // Accept out-of-order completions. No next arrival depends on completion.
    for (int i = 9999; i >= 0; --i) trial.observe(attempt(trial.offer(i), i));
    const auto c = trial.counts();
    CHECK(c.offered == 10000 && c.ttft == 9940 && c.tpot == 9940 && c.gap == 9940);
    CHECK(c.joint == 9820 && c.joint * 100 < 99 * c.offered && c.drain == 721ms);
    std::printf("disjoint_misses offered=%zu individual=%zu/%zu/%zu joint=%zu "
                "fraction=%.3f gate_pass=false drain=721ms\n",
                c.offered, c.ttft, c.tpot, c.gap, c.joint, double(c.joint) / c.offered);
}

static void edges() {
    const Arrival local{3, 0, Time{}, Work::natural, false};
    Sink single(local);
    single.submit({0, Time{} + 5ms});
    single.commit({1, Time{} + 6ms}, 0);
    single.fragment({2, Time{} + 20ms}, std::array{0u}, "a");
    single.finish({3, Time{} + 30ms}, Finish::stopped, 1);
    auto m = single.metrics();
    CHECK(m.lag == 5ms && m.ttft == 15ms && m.max_gap == 0ms);
    CHECK(!m.tpot_ms && !m.ids_per_second);

    Sink partial({3, 1, Time{}, Work::natural, true});
    partial.submit({0, Time{} + 5ms});
    partial.commit({1, Time{} + 6ms}, 2);
    partial.fragment({2, Time{} + 8ms}, std::array{2u}, "");
    partial.fragment({3, Time{} + 20ms}, std::array{3u}, "x");
    partial.finish({4, Time{} + 25ms}, Finish::stopped, 2);
    m = partial.metrics();
    CHECK(m.ttft == 20ms && m.tpot_ms == 12 && m.max_gap == 0ms);

    Trial unsuccessful(4, {Time{}, Time{}, Time{}, Time{}}, limits, 0ms);
    std::size_t index = 0;
    for (auto reason : {Finish::timeout, Finish::rejected, Finish::cancelled, Finish::error}) {
        Sink s(unsuccessful.offer(index++));
        s.submit({0, Time{}});
        s.finish({1, Time{} + 1s}, reason, 0);
        CHECK(!s.metrics().ttft && !s.metrics().max_gap && !s.metrics().tpot_ms);
        unsuccessful.observe(s);
    }
    CHECK(unsuccessful.counts().offered == 4 && unsuccessful.counts().joint == 0);

    Trial deadline(5, {Time{}, Time{}, Time{}}, limits, 0ms);
    for (std::size_t i = 0; i < 3; ++i) {
        Sink s(deadline.offer(i));
        s.submit({0, Time{}});
        s.commit({1, Time{}}, 0);
        const std::array<Token, 64> ids{};
        const auto n = i == 2 ? 63u : 64u;
        s.fragment({2, Time{} + 750ms}, std::span(ids).first(n), "all");
        CHECK(s.events().back().count == n);
        s.finish({3, Time{} + (i == 1 ? 4151ms : 4150ms)}, Finish::length, n);
        CHECK(s.metrics().tpot_ms == 0 && !s.metrics().ids_per_second);
        deadline.observe(s);
    }
    CHECK(deadline.counts().ttft == 3 && deadline.counts().joint == 1);
}

static void invalid_events() {
    Trial trial(6, {Time{}}, limits, 0ms);
    Sink gap(trial.offer(0));
    gap.submit({0, Time{}});
    rejects<std::invalid_argument>([&]{ gap.finish({2, Time{}}, Finish::rejected, 0); });
    rejects<std::logic_error>([&]{ gap.metrics(); });
    Sink missing(trial.offer(0));
    missing.submit({0, Time{}});
    rejects<std::logic_error>([&]{ missing.metrics(); });
    auto lost = bursts(nullptr);
    lost.dropped_required();
    rejects<std::logic_error>([&]{ lost.metrics(); });
    Sink reversed(trial.offer(0));
    reversed.submit({0, Time{} + 1ms});
    rejects<std::invalid_argument>([&]{ reversed.commit({1, Time{}}, 1); });
    Sink lag(trial.offer(0));
    lag.submit({0, Time{} + 1ms});
    lag.finish({1, Time{} + 2ms}, Finish::rejected, 0);
    rejects<std::invalid_argument>([&]{ trial.observe(lag); });
    rejects<std::logic_error>([&]{ trial.counts(); });
    Trial duplicate(7, {Time{}}, limits, 0ms);
    auto s = attempt(duplicate.offer(0), 200);
    duplicate.observe(s);
    rejects<std::invalid_argument>([&]{ duplicate.observe(s); });
    rejects<std::logic_error>([&]{ duplicate.counts(); });
}

int main() {
    invisible_gap();
    disjoint_misses();
    edges();
    invalid_events();
    std::puts("PASS synthetic client timing, empty/single, deadlines, lags and required event loss");
}
