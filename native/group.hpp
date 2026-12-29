// Single-writer state machine for one frozen-policy prompt. No clocks, network,
// model code, or worker threads are hidden here. The caller supplies monotonic
// dispatch times, receives completions, and drains every physical attempt.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hedge {
using Id = std::uint64_t;
using Index = std::uint32_t;
using Payload = std::vector<int>;

struct Ticket {
    Id version;
    Id group;
    Index slot;
    Index attempt;
    Index worker;
    bool operator==(const Ticket &) const = default;
};

enum class Mode { uniform, replica, race, audit };
enum class Status { accepted, ignored, duplicate, stale, unknown, failed, conflict };

class Group {
    struct Attempt {
        Ticket id;
        Id sent_us;
        bool active = true;
    };
    struct Slot {
        bool planned = false;
        bool hedged = false;
        std::vector<Attempt> attempts;
        std::optional<Payload> result;
        [[nodiscard]] Index live() const {
            return static_cast<Index>(std::count_if(attempts.begin(), attempts.end(),
                                                    [](const auto &a) { return a.active; }));
        }
    };

    Id version_, group_, delay_us_;
    Mode mode_;
    Index k_, limit_, spare_;
    std::vector<Slot> slots_;
    std::vector<Index> order_, early_;
    Id last_us_ = 0;
    bool conflict_ = false;

    [[nodiscard]] bool needs_plan() const { return mode_ != Mode::race; }
    [[nodiscard]] bool competing() const { return mode_ == Mode::race || mode_ == Mode::audit; }
    [[nodiscard]] bool wanted(const Slot &s) const {
        if (s.result || conflict_)
            return false;
        if (competing() && early_.size() < k_)
            return true;
        return needs_plan() && s.planned;
    }
    [[nodiscard]] bool eligible(const Slot &s) const {
        return wanted(s) && s.attempts.size() < limit_;
    }
    [[nodiscard]] bool can_duplicate(const Slot &s) const {
        return mode_ == Mode::replica && spare_ && eligible(s) && !s.hedged && s.live() == 1;
    }
    Ticket dispatch(Index worker, Index index, Id now) {
        auto &a = slots_[index].attempts;
        const Ticket t{version_, group_, index, static_cast<Index>(a.size()), worker};
        a.push_back({t, now, true});
        return t;
    }

  public:
    Group(Id version, Id group, Mode mode, const std::vector<Index> &planned,
          std::vector<Index> order, Id delay_us, Index max_attempts, Index spare)
        : version_(version), group_(group), delay_us_(delay_us), mode_(mode),
          k_(static_cast<Index>(planned.size())), limit_(max_attempts), spare_(spare),
          slots_(order.size()), order_(std::move(order)) {
        if (!k_ || !limit_ || order_.size() > 4096 || k_ > order_.size())
            throw std::invalid_argument("invalid group capacity or attempt limit");
        std::vector<bool> seen(slots_.size());
        for (const auto i : order_) {
            if (i >= slots_.size() || seen[i])
                throw std::invalid_argument("invalid launch order");
            seen[i] = true;
        }
        for (const auto i : planned) {
            if (i >= slots_.size() || slots_[i].planned)
                throw std::invalid_argument("invalid planned sample set");
            slots_[i].planned = true;
        }
    }

    [[nodiscard]] const std::vector<Index> &early() const { return early_; }

    [[nodiscard]] bool done() const {
        if (conflict_ || early_.size() < k_)
            return false;
        return std::none_of(slots_.begin(), slots_.end(),
                            [this](const auto &s) { return wanted(s); });
    }
    [[nodiscard]] bool drained() const {
        return std::none_of(slots_.begin(), slots_.end(),
                            [](const auto &s) { return s.live() != 0; });
    }
    [[nodiscard]] bool impossible() const {
        if (conflict_)
            return true;
        Index available = 0;
        for (const auto &s : slots_) {
            if (s.result || s.live() || eligible(s)) {
                ++available;
            } else if (s.planned && needs_plan()) {
                return true;
            }
        }
        return available < k_;
    }

    // Never launch a speculative copy ahead of a missing original. A budget
    // credit is consumed on launch, even if the duplicate loses or fails.
    std::optional<Ticket> assign(Index worker, Id now) {
        if (now < last_us_)
            throw std::invalid_argument("clock moved backwards");
        last_us_ = now;
        if (impossible() || done())
            return std::nullopt;
        for (const auto &s : slots_)
            for (const auto &a : s.attempts)
                if (a.active && a.id.worker == worker)
                    throw std::logic_error("worker is busy");
        for (const auto i : order_) {
            const auto &s = slots_[i];
            if (eligible(s) && !s.live())
                return dispatch(worker, i, now);
        }
        std::optional<Index> candidate;
        Id longest = 0;
        for (const auto i : order_) {
            const auto &s = slots_[i];
            if (!can_duplicate(s))
                continue;
            for (const auto &a : s.attempts) {
                if (a.active && now - a.sent_us >= delay_us_ &&
                    (!candidate || now - a.sent_us > longest)) {
                    candidate = i;
                    longest = now - a.sent_us;
                }
            }
        }
        if (!candidate)
            return std::nullopt;
        slots_[*candidate].hedged = true;
        --spare_;
        return dispatch(worker, *candidate, now);
    }

    [[nodiscard]] std::optional<Id> next_hedge() const {
        std::optional<Id> deadline;
        for (const auto &s : slots_) {
            if (!can_duplicate(s))
                continue;
            for (const auto &a : s.attempts) {
                if (!a.active || a.sent_us > std::numeric_limits<Id>::max() - delay_us_)
                    continue;
                const Id when = a.sent_us + delay_us_;
                if (!deadline || when < *deadline)
                    deadline = when;
            }
        }
        return deadline;
    }

    // A cancellation is advisory until an acknowledgement or explicit worker
    // retirement. This prevents a late physical result from freeing a new job.
    [[nodiscard]] std::vector<Ticket> cancel() const {
        std::vector<Ticket> requests;
        const bool stop = impossible();
        for (const auto &s : slots_) {
            if (wanted(s) && !stop)
                continue;
            for (const auto &a : s.attempts)
                if (a.active)
                    requests.push_back(a.id);
        }
        return requests;
    }

    // A missing payload retires exactly this physical attempt. A tombstoned
    // attempt can never win. Simultaneous successes for the same logical
    // sample must agree on the complete action sequence.
    Status resolve(const Ticket &id, std::optional<Payload> value) {
        if (id.version != version_ || id.group != group_)
            return Status::stale;
        if (id.slot >= slots_.size())
            return Status::unknown;
        auto &s = slots_[id.slot];
        if (id.attempt >= s.attempts.size())
            return Status::unknown;
        auto &a = s.attempts[id.attempt];
        if (a.id != id)
            return Status::unknown;
        if (!a.active)
            return Status::duplicate;
        a.active = false;
        if (!value)
            return wanted(s) ? Status::failed : Status::ignored;
        if (s.result && *s.result != *value) {
            conflict_ = true;
            return Status::conflict;
        }
        if (!wanted(s))
            return Status::ignored;
        s.result = std::move(value);
        if (early_.size() < k_)
            early_.push_back(id.slot);
        return Status::accepted;
    }
};
} // namespace hedge
