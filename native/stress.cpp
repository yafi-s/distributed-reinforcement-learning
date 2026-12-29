// Build with -fsanitize=address,undefined. A stand-alone, deterministic check
// of the attempt lifecycle, including paths that do not reach an update.
#include "group.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>

#ifdef NDEBUG
#error This executable needs assertions enabled
#endif

using namespace hedge;
int main() {
    std::mt19937 rng(202612);
    std::uint64_t completed = 0, dropped = 0, events = 0, retired = 0;
    constexpr int runs = 50000;
    for (Id seed = 0; seed < runs; ++seed) {
        const Index n = 2 + rng() % 12, k = 1 + rng() % n, workers = 1 + rng() % 6;
        const Mode mode = static_cast<Mode>(seed % 4);
        std::vector<Index> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<Index> planned(order.begin(), order.begin() + k);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<std::optional<Ticket>> inflight(workers);
        std::vector<bool> winners(n);
        constexpr Index limit = 3;
        Group g(7, seed, mode, planned, order, 1, limit, 3);

        // Reference state sees only launch IDs and delivered outcomes. In
        // particular, an exhausted planned slot matters to Audit even when
        // k other samples can still finish. A live copy can still win.
        std::vector<Index> launches(n), failures(n), first;
        std::vector<bool> required(n);
        if (mode != Mode::race)
            for (auto j : planned)
                required[j] = true;
        const auto needed = [&](Index j) {
            const bool racing = mode == Mode::race || mode == Mode::audit;
            return !winners[j] && (required[j] || (racing && first.size() < k));
        };
        const auto verify_state = [&]() {
            Index viable = 0;
            bool lost = false, complete = first.size() == k;
            for (Index j = 0; j < n; ++j) {
                if (failures[j] < limit)
                    ++viable;
                else if (required[j])
                    lost = true;
                if (required[j] && !winners[j])
                    complete = false;
            }
            const bool impossible = lost || viable < k;
            assert(g.impossible() == impossible);
            assert(g.done() == complete);
            assert(g.early() == first);
            auto cancelled = g.cancel();
            Index count = 0, active = 0;
            for (const auto &attempt : inflight) {
                if (!attempt)
                    continue;
                ++active;
                const bool stop = impossible || !needed(attempt->slot);
                assert(std::count(cancelled.begin(), cancelled.end(), *attempt) == int(stop));
                count += stop;
            }
            assert(cancelled.size() == count);
            assert(g.drained() == (active == 0));
        };
        verify_state();
        for (Id tick = 0; tick <= n * limit && !g.impossible(); ++tick) {
            std::vector<Index> active;
            for (Index i = 0; i < workers; ++i) {
                if (!inflight[i]) {
                    inflight[i] = g.assign(i, tick);
                    if (inflight[i]) {
                        const Ticket &id = *inflight[i];
                        assert(id.version == 7 && id.group == seed && id.worker == i);
                        assert(id.slot < n && needed(id.slot));
                        assert(id.attempt == launches[id.slot] && id.attempt < limit);
                        ++launches[id.slot];
                    }
                }
                if (inflight[i])
                    active.push_back(i);
            }
            verify_state();
            if (active.empty()) {
                assert(g.done());
                break;
            }
            const Index worker = active[rng() % active.size()];
            Ticket id = *inflight[worker];
            inflight[worker].reset();
            Ticket wrong = id;
            wrong.version++;
            assert(g.resolve(wrong, std::nullopt) == Status::stale);
            const bool fail = rng() % 6 == 0;
            std::optional<Payload> value;
            if (!fail)
                value = Payload{static_cast<int>(id.slot)};
            const auto expected = !needed(id.slot) ? Status::ignored
                                  : fail            ? Status::failed
                                                    : Status::accepted;
            assert(g.resolve(id, value) == expected);
            if (fail)
                ++failures[id.slot];
            if (expected == Status::accepted) {
                winners[id.slot] = true;
                if (first.size() < k)
                    first.push_back(id.slot);
            }
            assert(g.resolve(id, value) == Status::duplicate);
            verify_state();
            ++events;
        }
        if (g.impossible()) {
            for (auto &attempt : inflight) {
                if (!attempt)
                    continue;
                const Ticket id = *attempt;
                assert(!g.assign(workers, n * limit + 1));
                const auto result = g.resolve(id, std::nullopt);
                assert(result == Status::ignored || result == Status::failed);
                assert(g.resolve(id, Payload{static_cast<int>(id.slot)}) == Status::duplicate);
                ++failures[id.slot];
                ++retired;
                attempt.reset();
                verify_state();
            }
            assert(g.drained() && !g.done() && g.impossible());
            ++dropped;
        } else {
            assert(g.done() && g.drained());
            assert(g.early().size() == k);
            std::vector<bool> expected(n);
            for (auto i : g.early())
                expected[i] = true;
            if (mode != Mode::race)
                for (auto i : planned)
                    expected[i] = true;
            assert(winners == expected);
            ++completed;
        }
    }
    std::cout << "groups=" << runs << " completed=" << completed << " exhausted=" << dropped
              << " events=" << events << " retired_on_abort=" << retired << '\n';
}
