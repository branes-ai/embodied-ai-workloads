// The measurements every dispatch-latency back end reports, in one format.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace dl {

inline double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

struct stats {
    double p10, median, p99;
};

inline stats summarize(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[static_cast<size_t>(q * double(v.size() - 1) + 0.5)]; };
    return {at(0.10), at(0.50), at(0.99)};
}

struct options {
    int samples = 2000;   // round trips timed, after the warm-up
    int warmup = 200;
    int chain = 1000;     // dependent operations in one submission
    int chains = 20;      // chained submissions timed; the median is reported
};

inline options parse(int argc, char** argv) {
    options o;
    for (int i = 1; i < argc; ++i) {
        auto num = [&](int& out) {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a number\n", argv[i]); std::exit(2); }
            out = std::atoi(argv[++i]);
            if (out <= 0) { std::fprintf(stderr, "%s takes a positive number\n", argv[i - 1]); std::exit(2); }
        };
        if (!std::strcmp(argv[i], "--samples")) num(o.samples);
        else if (!std::strcmp(argv[i], "--warmup")) num(o.warmup);
        else if (!std::strcmp(argv[i], "--chain")) num(o.chain);
        else if (!std::strcmp(argv[i], "--chains")) num(o.chains);
        else {
            std::fprintf(stderr, "usage: %s [--samples N] [--warmup N] [--chain N] [--chains N]\n", argv[0]);
            std::exit(2);
        }
    }
    return o;
}

inline void header(const char* api, const std::string& device, const options& o) {
    std::printf("api: %s\ndevice: %s\n", api, device.c_str());
    std::printf("operation: one invocation adds 1 to one 32-bit word; %d samples after %d warm-up, "
                "chains of %d\n", o.samples, o.warmup, o.chain);
}

inline void row(const char* what, const stats& s) {
    std::printf("  %-48s median %9.2f us   p10 %9.2f   p99 %9.2f\n", what, s.median, s.p10, s.p99);
}

inline void row1(const char* what, double us) {
    std::printf("  %-48s        %9.3f us\n", what, us);
}

}  // namespace dl
