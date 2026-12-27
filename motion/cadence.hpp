// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <istream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace motion {
using Index = std::int64_t;
using Bytes = std::vector<unsigned char>;
constexpr int width = 3840, height = 2160;
constexpr std::size_t samples = std::size_t(width) * height * 3;

inline Index number(std::string_view token) {
    Index n = 0;
    const auto result = std::from_chars(token.data(), token.data()+token.size(), n);
    if (result.ec != std::errc() || result.ptr != token.data()+token.size() ||
        n < 0 || n > (std::numeric_limits<Index>::max()-1)/5)
        throw std::invalid_argument("expected unsigned source frame or GPU index");
    return n;
}

inline std::set<Index> cuts(std::istream& in) {
    std::set<Index> result;
    std::string item;
    while (in >> item)
        result.insert(number(item));
    if (!in.eof() || in.bad())
        throw std::runtime_error("cut list could not be read");
    return result;
}

// The two streams share a 120000/1001 Hz integer clock. In these units
// a source sample occupies 5 ticks and an output sample occupies 2 ticks.
// Do not reset the phase on a checkpoint starting at an odd source index.
constexpr Index first_output(Index source) { return (source * 5 + 1) / 2; }

template<class Emit>
inline void interval(Index i, Emit emit) {
    for (Index j = first_output(i); j < first_output(i + 1); ++j) {
        // Remainders alternate [0,2,4] and [1,3] in fifths of a frame.
        emit(j, int(j * 2 - i * 5));
    }
}

// RGB48LE samples span 0..65535. Round to nearest for the RIFE network.
// The original 16-bit frame is retained separately for copies and cuts.
inline void narrow(const Bytes& input, Bytes& output) {
    for (std::size_t j = 0; j < output.size(); ++j) {
        const unsigned v = input[2*j] | (unsigned(input[2*j+1]) << 8);
        output[j] = static_cast<unsigned char>((v + 128) / 257);
    }
}

inline void expand(const Bytes& input, Bytes& output) {
    for (std::size_t j = 0; j < input.size(); ++j)
        output[2*j] = output[2*j+1] = input[j]; // v * 257, not v << 8
}

// Secondary guard for large unmarked discontinuities. A pan can have
// large pointwise differences but retain a similar color distribution.
// Require both a high mean color change and poor histogram overlap.
// Explicit frame-index cuts always win, including dark-to-dark edits.
inline bool strong_cut(const Bytes& a, const Bytes& b, int w, int h) {
    constexpr int stride = 24;
    std::array<int, 64> histogram{};
    int delta = 0, count = 0;
    for (int y = stride/2; y < h; y += stride) {
        for (int x = stride/2; x < w; x += stride) {
            const auto p = (std::size_t(y) * w + x) * 3;
            auto bin = [p](const Bytes& rgb) {
                return (rgb[p] >> 6) * 16 + (rgb[p+1] >> 6) * 4 + (rgb[p+2] >> 6);
            };
            ++histogram[bin(a)];
            --histogram[bin(b)];
            for (int c = 0; c < 3; ++c)
                delta += std::abs(int(a[p+c]) - b[p+c]);
            ++count;
        }
    }
    int distance = 0;
    for (int v : histogram)
        distance += std::abs(v);
    return count > 0 && delta >= 40 * 3 * count && distance >= count;
}
} // namespace motion
