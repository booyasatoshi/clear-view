// SPDX-License-Identifier: Apache-2.0
#include "cadence.hpp"

#include <cassert>
#include <sstream>
#include <utility>

using namespace motion;

int main() {
    std::vector<int> phase;
    for (int i = 0; i < 2; ++i) {
        interval(i, [&](Index j, int remainder) {
            assert(j == Index(phase.size()));
            phase.push_back(remainder);
        });
    }
    assert((phase == std::vector<int>{0, 2, 4, 1, 3}));

    // Pointwise correspondence for every output sample across 1000 odd,
    // even and short checkpoints. No duplicates, omissions or drift.
    Index next = 0, start = 0;
    for (int segment = 0; segment < 1000; ++segment) {
        const Index end = start + 1 + ((segment * 293) % 240);
        assert(next == first_output(start));
        for (Index i = start; i < end; ++i) {
            interval(i, [&](Index j, int rem) {
                assert(j == next);
                assert(2 * j / 5 == i && 2 * j % 5 == rem);
                assert(rem == 0 ? i % 2 == 0 : rem >= 1 && rem <= 4);
                ++next;
            });
        }
        assert(next == first_output(end));
        start = end;
    }
    assert(first_output(3) == 8 && first_output(4) == 10);
    assert(first_output(2'000'000'001) == 5'000'000'003);

    std::istringstream list("5\n2\r\n5\n1283");
    assert((cuts(list) == std::set<Index>{2,5,1283}));
    for (auto token : {"", "2a", "5.0", "-1", "2000000000000000000"}) {
        bool refused = false;
        try { (void)number(token); }
        catch (const std::invalid_argument&) { refused = true; }
        assert(refused);
    }

    Bytes all(65536 * 2), small(65536), roundtrip(all.size());
    for (unsigned i = 0; i < small.size(); ++i) {
        all[2*i] = i & 255;
        all[2*i+1] = i >> 8;
    }
    narrow(all, small);
    expand(small, roundtrip);
    for (unsigned i = 0; i < small.size(); ++i) {
        assert(std::abs(int(i) - int(small[i])*257) <= 128);
        assert(roundtrip[2*i] == small[i] && roundtrip[2*i+1] == small[i]);
        if (i % 257 == 0) assert(small[i] == i / 257);
    }
    Bytes a(48*48*3, 0), b(a.size(), 255), dark(a.size(), 7);
    assert(!strong_cut(a, a, 48, 48));
    assert(!strong_cut(a, dark, 48, 48));
    assert(strong_cut(a, b, 48, 48));
    // A displaced pattern retaining the same histogram should not be a cut.
    for (std::size_t i = 0; i < a.size()/2; ++i)
        std::swap(a[i], b[i]);
    assert(!strong_cut(a, b, 48, 48));
}
