// SPDX-License-Identifier: Apache-2.0
#include "cadence.hpp"
#include <rife.h>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace {
using namespace motion;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point then) {
    return std::chrono::duration<double>(Clock::now() - then).count();
}

struct Frame {
    Bytes rgb, full;
    explicit Frame(bool wide) : rgb(samples), full(wide ? 2*samples : 0) {}
    Bytes& pixels() { return full.empty() ? rgb : full; }

    void read() {
        Bytes& bytes = pixels();
        if (std::fread(bytes.data(), 1, bytes.size(), stdin) != bytes.size())
            throw std::runtime_error("incomplete input frame, including required lookahead");
        if (!full.empty())
            narrow(full, rgb);
    }

    void write() {
        Bytes& bytes = pixels();
        if (std::fwrite(bytes.data(), 1, bytes.size(), stdout) != bytes.size())
            throw std::runtime_error("failed to write complete output frame");
    }

    ncnn::Mat view() {
        return ncnn::Mat(width, height, static_cast<void*>(rgb.data()), std::size_t(3), 3);
    }
};

void run(Index start, Index end, int index, const std::set<Index>& boundaries, bool wide) {
    const auto started = Clock::now();
    const char* model = std::getenv("RIFEMODEL");
    if (!model || !*model)
        throw std::invalid_argument("set RIFEMODEL to the rife-v4.26 model directory");
    const std::filesystem::path path(model);
    for (auto name : {"flownet.param", "flownet.bin"}) {
        if (!std::filesystem::is_regular_file(path/name) || !std::filesystem::file_size(path/name))
            throw std::runtime_error(std::string("missing RIFE model file ") + name);
    }

    // Same parameters as the full-resolution 4.26 previews: no half-scale
    // flow or test-time ensemble, two host threads, v4 model, 128 padding.
    RIFE net(index, false, false, false, 2, false, true, 128);
    // Video2X 6.4.0 does not expose a backend query. Its process_v4()
    // silently delegates to process_cpu() for a null vkdev.
    if (!net.vkdev)
        throw std::runtime_error("no Vulkan device, refusing CPU inference");
    if (net.load(path) != 0)
        throw std::runtime_error("RIFE model failed to load");

    Frame a(wide), b(wide), prediction(wide);
    a.read();
    Index frames = 0, generated = 0, cut_count = 0;
    double inference = 0;
    for (Index i = start; i < end; ++i) {
        b.read();
        const bool cut = boundaries.count(i + 1) || strong_cut(a.rgb, b.rgb, width, height);
        const bool hold = cut || (a.pixels() == b.pixels());
        if (cut) ++cut_count;
        auto A = a.view(), B = b.view();
        interval(i, [&](Index, int fraction) {
            if (!fraction || hold) {
                a.write();
            } else {
                auto C = prediction.view();
                const auto before = Clock::now();
                if (net.process_v4(A, B, fraction / 5.0f, C) != 0 ||
                    C.data != prediction.rgb.data())
                    throw std::runtime_error("RIFE failed to produce a frame");
                inference += elapsed(before);
                if (wide)
                    expand(prediction.rgb, prediction.full);
                prediction.write();
                ++generated;
            }
            ++frames;
        });
        std::swap(a,b);
        std::fprintf(stderr,
            "progress {\"through_frame\":%lld,\"output_frames\":%lld,\"generated\":%lld,"
            "\"cuts\":%lld,\"inference_s\":%.6f,\"elapsed_s\":%.6f}\n",
            static_cast<long long>(i+1), static_cast<long long>(frames),
            static_cast<long long>(generated), static_cast<long long>(cut_count),
            inference, elapsed(started));
    }
    if (std::fflush(stdout) || frames != first_output(end)-first_output(start))
        throw std::runtime_error("output stream incomplete");
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 5 && argc != 6)
        throw std::invalid_argument("usage: rife59 START END VULKAN_INDEX CUTS_FILE [rgb24|rgb48le]");
    const auto start = motion::number(argv[1]), end = motion::number(argv[2]);
    const auto device = motion::number(argv[3]);
    const std::string_view format = argc == 6 ? argv[5] : "rgb24";
    if (end <= start || device > std::numeric_limits<int>::max() ||
        (format != "rgb24" && format != "rgb48le"))
        throw std::invalid_argument("bad source range, Vulkan index or pixel format");
    std::ifstream list(argv[4]);
    if (!list)
        throw std::runtime_error("cannot open cut list");
    run(start, end, static_cast<int>(device), motion::cuts(list), format == "rgb48le");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "rife59: %s\n", error.what());
    return 1;
}
