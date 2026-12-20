#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace inference::timing {

using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Duration = Clock::duration;
using Token = std::uint32_t;

inline double milliseconds(Duration value) {
    return std::chrono::duration<double, std::milli>(value).count();
}

enum class Work : std::uint8_t { replay = 1, fixed = 2, natural = 3 };
enum class Finish : std::uint8_t {
    stopped = 1, length = 2, timeout = 3, rejected = 4, cancelled = 5, error = 6
};
enum class Kind : std::uint8_t { submit = 1, first_commit = 2, fragment = 3, terminal = 4 };

struct Arrival {
    std::uint64_t run, request;
    Time scheduled;
    Work work;
    bool open_load;
};

struct Stamp {
    std::size_t sequence;
    Time at;
};

struct Event {
    Kind kind;
    Stamp stamp;
    std::size_t count;
    std::size_t bytes;
};

// Optional diagnostics have no ownership of delivered tokens or text.
class Diagnostics {
    std::vector<std::uint64_t> ring_;
    std::size_t next_ = 0, used_ = 0, dropped_ = 0;
public:
    explicit Diagnostics(std::size_t capacity) : ring_(capacity) {}
    void push(std::uint64_t value) noexcept {
        if (used_ == ring_.size()) ++dropped_;
        else ++used_;
        if (ring_.empty()) return;
        ring_[next_] = value;
        next_ = (next_ + 1) % ring_.size();
    }
    std::size_t dropped() const { return dropped_; }
    std::size_t size() const { return used_; }
    std::uint64_t oldest(std::size_t i) const {
        if (i >= used_) throw std::out_of_range("diagnostic record");
        return ring_[(next_ + ring_.size() - used_ + i) % ring_.size()];
    }
};

struct Metrics {
    Duration lag, terminal;
    std::optional<Duration> ttft, max_gap, first_to_last;
    std::optional<double> tpot_ms, ids_per_second;
};

// One serialized producer per attempt. Number required events before delivery
// to this sink so that a lost event cannot silently shorten an interval.
class Sink {
    Arrival arrival_;
    std::vector<Event> events_;
    std::vector<Token> ids_;
    std::string text_;
    std::optional<Token> first_commit_;
    std::optional<Time> first_text_, last_text_, first_id_, last_id_;
    std::optional<Finish> reason_;
    Duration max_gap_{};
    bool valid_ = true;

    void require(bool condition) {
        if (!condition) {
            valid_ = false;
            throw std::invalid_argument("invalid client event stream");
        }
    }

    void record(Kind kind, Stamp stamp, std::size_t count, std::size_t bytes = 0) {
        require(valid_ && !reason_ && stamp.sequence == events_.size() &&
                (events_.empty() == (kind == Kind::submit)) &&
                stamp.at >= (events_.empty() ? arrival_.scheduled : events_.back().stamp.at));
        events_.push_back({kind, stamp, count, bytes});
    }

public:
    explicit Sink(Arrival arrival) : arrival_(arrival) {}
    const Arrival& arrival() const { return arrival_; }
    std::span<const Event> events() const { return events_; }
    std::span<const Token> ids() const { return ids_; }
    std::string_view text() const { return text_; }
    std::optional<Token> first_commit() const { return first_commit_; }
    std::optional<Finish> reason() const { return reason_; }
    void dropped_required() noexcept { valid_ = false; }

    void submit(Stamp stamp) { record(Kind::submit, stamp, 0); }
    void commit(Stamp stamp, Token first) {
        require(!first_commit_);
        record(Kind::first_commit, stamp, 1);
        first_commit_ = first;
    }
    void fragment(Stamp stamp, std::span<const Token> tokens, std::string_view bytes) {
        require(first_commit_ && (!tokens.empty() || !bytes.empty()));
        if (!tokens.empty() && ids_.empty()) require(tokens.front() == *first_commit_);
        record(Kind::fragment, stamp, tokens.size(), bytes.size());
        if (!tokens.empty()) {
            if (!first_id_) first_id_ = stamp.at;
            last_id_ = stamp.at;
            ids_.insert(ids_.end(), tokens.begin(), tokens.end());
        }
        if (!bytes.empty()) {
            if (!first_text_) first_text_ = stamp.at;
            if (last_text_) max_gap_ = std::max(max_gap_, stamp.at - *last_text_);
            last_text_ = stamp.at;
            text_.append(bytes);
        }
    }
    void finish(Stamp stamp, Finish reason, std::size_t emitted) {
        require(emitted == ids_.size());
        record(Kind::terminal, stamp, emitted);
        reason_ = reason;
    }

    Metrics metrics() const {
        if (!valid_ || !reason_) throw std::logic_error("incomplete client measurement");
        const Time submitted = events_.front().stamp.at;
        const Time start = arrival_.open_load ? arrival_.scheduled : submitted;
        Metrics result{};
        result.lag = submitted - arrival_.scheduled;
        result.terminal = events_.back().stamp.at - start;
        if (first_text_) {
            result.ttft = *first_text_ - start;
            result.max_gap = max_gap_;
            result.first_to_last = *last_text_ - *first_text_;
        }
        if (ids_.size() > 1) {
            const auto elapsed = milliseconds(*last_id_ - *first_id_);
            result.tpot_ms = elapsed / static_cast<double>(ids_.size() - 1);
            if (elapsed > 0) result.ids_per_second = 1000 / *result.tpot_ms;
        }
        return result;
    }
};

struct Limits {
    double ttft_ms, tpot_ms, gap_ms;
    std::size_t fixed_ids;
};

struct Counts {
    std::size_t offered = 0, ttft = 0, tpot = 0, gap = 0, joint = 0;
    Duration drain{};
};

// A fixed-length open-load trial. Schedule every offer before handling any
// completion. Record rejected attempts too and require a complete drain.
class Trial {
    std::uint64_t run_;
    std::vector<Time> schedule_;
    std::vector<bool> seen_;
    Limits limits_;
    Duration max_lag_;
    Counts counts_;
    bool valid_ = true;
public:
    Trial(std::uint64_t run, std::vector<Time> schedule, Limits limits, Duration max_lag)
        : run_(run), schedule_(std::move(schedule)), seen_(schedule_.size()),
          limits_(limits), max_lag_(max_lag) {
        if (schedule_.empty() || !std::ranges::is_sorted(schedule_) || limits.fixed_ids < 2)
            throw std::invalid_argument("invalid timing profile");
        counts_.offered = schedule_.size();
    }
    Arrival offer(std::size_t i) const { return {run_, i, schedule_.at(i), Work::fixed, true}; }
    void observe(const Sink& sink) {
        const auto& a = sink.arrival();
        if (!valid_ || a.run != run_ || a.request >= schedule_.size() || seen_[a.request] ||
            a.work != Work::fixed || !a.open_load || a.scheduled != schedule_[a.request]) {
            valid_ = false;
            throw std::invalid_argument("unmatched offer");
        }
        valid_ = false;
        const auto m = sink.metrics();
        if (m.lag > max_lag_) throw std::invalid_argument("arrival generator lagged");
        seen_[a.request] = true;
        counts_.drain = std::max(counts_.drain, sink.events().back().stamp.at - schedule_.back());
        const bool first = m.ttft && milliseconds(*m.ttft) <= limits_.ttft_ms;
        const bool pace = m.tpot_ms && *m.tpot_ms <= limits_.tpot_ms;
        const bool pause = m.max_gap && milliseconds(*m.max_gap) <= limits_.gap_ms;
        counts_.ttft += first;
        counts_.tpot += pace;
        counts_.gap += pause;
        const double deadline = limits_.ttft_ms + limits_.tpot_ms * (limits_.fixed_ids - 1) + 250;
        counts_.joint += first && pace && pause && sink.reason() == Finish::length &&
                         sink.ids().size() == limits_.fixed_ids && milliseconds(m.terminal) <= deadline;
        valid_ = true;
    }
    Counts counts() const {
        if (!valid_ || std::ranges::find(seen_, false) != seen_.end())
            throw std::logic_error("invalid or undrained trial");
        return counts_;
    }
};

} // namespace inference::timing
