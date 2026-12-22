#pragma once
// The timing loop and the result: what every workload shares.
//
// A workload builds its problem, then calls run() with one update. run() warms
// up, then times updates one by one, either a fixed number of them or for a
// fixed duration, optionally paced to a loop rate. It writes "eaw: timed begin"
// and "eaw: timed end" to stderr around the timed updates, so power/run.py can
// take the power samples of exactly that window.
//
// result() then writes an embodied_schemas BenchmarkResult (embodied-ai-schemas
// 0.39.0) as JSON. power/run.py adds what only the machine knows: the power,
// the OS, the governor, the power mode and this repository's commit.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(EAW_HALF_FORMATS)
#include <stdfloat>
#endif

#if defined(_WIN32)
#  define NOMINMAX
#  include <windows.h>
#elif defined(__APPLE__)
#  include <sys/resource.h>
#  include <sys/sysctl.h>
#else
#  include <set>
#  include <sys/resource.h>
#endif

#include <eaw/json.hpp>
#include <eaw/options.hpp>
#include <eaw/space.hpp>

#ifndef EAW_MTL5_COMMIT
#define EAW_MTL5_COMMIT "unknown"
#endif
#ifndef EAW_CXX_FLAGS
#define EAW_CXX_FLAGS ""
#endif
#ifndef EAW_COMPILER
#define EAW_COMPILER "unknown"
#endif
#ifndef EAW_VERSION
#define EAW_VERSION "0.0.0"
#endif

namespace eaw {

/// How the timed updates are run.
struct schedule {
    long long warmup = 100;   ///< untimed updates first
    long long updates = 1000; ///< timed updates, when duration_s is 0
    double duration_s = 0.0;  ///< time updates for this long instead, if > 0
    double rate_hz = 0.0;     ///< pace the updates to this loop rate, if > 0

    static schedule from(options& o) {
        schedule s;
        s.warmup = o.integer("warmup", s.warmup);
        s.updates = o.integer("updates", s.updates);
        s.duration_s = o.real("duration", s.duration_s);
        s.rate_hz = o.real("rate", s.rate_hz);
        if (s.warmup < 0 || s.updates < 1)
            throw std::invalid_argument("--warmup >= 0 and --updates >= 1");
        // Finite and within what the clock represents: at most a week, and a
        // period of at most a day (0 is the default: no duration, no pacing).
        if (!std::isfinite(s.duration_s) || s.duration_s < 0 || s.duration_s > 7 * 86400.0)
            throw std::invalid_argument("--duration: 0 to 604800 seconds");
        if (!std::isfinite(s.rate_hz) || s.rate_hz < 0 || (s.rate_hz > 0 && s.rate_hz < 1.0 / 86400))
            throw std::invalid_argument("--rate: 0 (unpaced), or 1/86400 Hz or more");
        return s;
    }
};

/// The timed updates: each one's wall time, and the deadlines missed.
struct timing {
    std::vector<double> ms;      ///< per update, in milliseconds
    double wall_s = 0.0;         ///< the whole timed window, pacing included
    long long missed = 0;        ///< updates that overran their period (paced runs)
    double cpu_s = 0.0;          ///< the process's CPU time (user + system) over the window
};

/// The process's CPU time so far, user and system, all threads, in seconds.
inline double process_cpu_seconds() {
#if defined(_WIN32)
    FILETIME created, exited, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) return 0.0;
    auto s = [](const FILETIME& f) {
        return static_cast<double>((static_cast<unsigned long long>(f.dwHighDateTime) << 32) |
                                   f.dwLowDateTime) * 1e-7;
    };
    return s(kernel) + s(user);
#else
    rusage u{};
    if (getrusage(RUSAGE_SELF, &u) != 0) return 0.0;
    auto s = [](const timeval& t) { return static_cast<double>(t.tv_sec) + 1e-6 * static_cast<double>(t.tv_usec); };
    return s(u.ru_utime) + s(u.ru_stime);
#endif
}

/// The machine's physical CPU cores, every kind (P and E, big and LITTLE): the
/// CPU server of a utilization. SMT siblings count once.
inline int physical_cores() {
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    auto* p = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, p, &len)) return 0;
    int cores = 0;
    for (DWORD off = 0; off < len; ++cores)
        off += reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off)->Size;
    return cores;
#elif defined(__APPLE__)
    int cores = 0;
    std::size_t size = sizeof cores;
    return sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) == 0 ? cores : 0;
#else
    // One core per distinct set of SMT siblings.
    std::set<std::string> cores;
    for (unsigned cpu = 0;; ++cpu) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                        "/topology/thread_siblings_list");
        if (!f) break;
        std::string siblings;
        std::getline(f, siblings);
        cores.insert(siblings);
    }
    return static_cast<int>(cores.size());
#endif
}

/// With EAW_SYNC set (power/run.py sets it), wait after a marker until the parent
/// has taken its snapshot of the counters and answers with a line on stdin, so no
/// device work of the window starts before its begin snapshot, and none after it
/// (the precision check) runs before its end snapshot.
inline void sync_with_parent() {
    if (!std::getenv("EAW_SYNC")) return;
    std::string ack;
    std::getline(std::cin, ack);
}

/// Warm up, then time updates per `s`. `update` runs one update, and returns
/// only when its result is complete (device work included).
/// before_timed, if given, runs after the warmup and before the timed window opens, as a
/// GPU profile's start does, so it counts the timed updates only.
inline timing run(const schedule& s, const std::function<void()>& update,
                  const std::function<void()>& before_timed = {}) {
    using clock = std::chrono::steady_clock;
    for (long long i = 0; i < s.warmup; ++i) update();
    if (before_timed) before_timed();

    timing t;
    if (s.duration_s <= 0) t.ms.reserve(static_cast<std::size_t>(s.updates));
    const auto period = s.rate_hz > 0
        ? std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(1.0 / s.rate_hz))
        : clock::duration::zero();

    std::cerr << "eaw: timed begin" << std::endl;
    sync_with_parent();
    const double cpu0 = process_cpu_seconds();
    const auto start = clock::now();
    const auto deadline = start + std::chrono::duration_cast<clock::duration>(
                                      std::chrono::duration<double>(s.duration_s));
    auto next = start;
    for (long long i = 0;; ++i) {
        // A duration run always times at least one update, and starts none after its deadline.
        if (s.duration_s > 0) {
            if (i > 0 && (clock::now() >= deadline || (s.rate_hz > 0 && next >= deadline))) break;
        } else if (i >= s.updates) {
            break;
        }
        if (s.rate_hz > 0) {
            std::this_thread::sleep_until(next);
            next += period;
            // sleep_until may return late: still start no update after the deadline.
            if (s.duration_s > 0 && i > 0 && clock::now() >= deadline) break;
        }
        const auto t0 = clock::now();
        update();
        const auto t1 = clock::now();
        t.ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (s.rate_hz > 0 && t1 > next) ++t.missed;
    }
    t.wall_s = std::chrono::duration<double>(clock::now() - start).count();
    t.cpu_s = process_cpu_seconds() - cpu0;
    // The window's length as the workload measured it: power/run.py uses it for
    // the energy, so a delay in reading the markers cannot shorten the window.
    std::cerr << "eaw: timed end " << t.wall_s << std::endl;
    sync_with_parent();
    return t;
}

/// The p-th percentile (0..100) of sorted values, by linear interpolation
/// between closest ranks (numpy's default).
inline double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return std::nan("");
    const double r = p / 100.0 * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(r));
    const auto hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (r - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
}

inline json::object latency_of(const timing& t) {
    if (t.ms.empty()) throw std::logic_error("no timed updates");
    std::vector<double> v = t.ms;
    std::sort(v.begin(), v.end());
    const double n = static_cast<double>(v.size());
    const double mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double ss = 0.0;
    for (double x : v) ss += (x - mean) * (x - mean);
    return {
        {"mean_ms", mean},
        {"std_ms", v.size() > 1 ? std::sqrt(ss / (n - 1)) : 0.0},
        {"min_ms", v.front()},
        {"max_ms", v.back()},
        {"p50_ms", percentile(v, 50)},
        {"p90_ms", percentile(v, 90)},
        {"p95_ms", percentile(v, 95)},
        {"p99_ms", percentile(v, 99)},
    };
}

/// The error of a run against its higher-precision reference.
struct precision {
    std::string number_format;
    std::string reference_format;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    std::string norm;
    /// Of the output with the reference's, for a workload whose output is an embedding
    /// (the transformer); NaN, and left out of the result, otherwise.
    double cosine_similarity = std::numeric_limits<double>::quiet_NaN();
    /// KL(reference || this) of the next-token distributions, in nats, for a workload
    /// whose output is logits (the decoder step); NaN, and left out, otherwise.
    double kl_divergence = std::numeric_limits<double>::quiet_NaN();
};

/// The number formats a workload computes in (--format): f64 and f32, and the half
/// formats f16 and bf16 where the build has C++23's std::float16_t and std::bfloat16_t
/// (EAW_HALF_FORMATS; CMakeLists.txt). The half formats run on the host only: no MTL5
/// device backend computes in them.
#if defined(EAW_HALF_FORMATS)
inline constexpr const char* format_names = "f64, f32, f16 or bf16";
#else
inline constexpr const char* format_names = "f64 or f32 (f16 and bf16 need a C++23 compiler with <stdfloat>, "
                                            "GCC 13 or later)";
#endif

#if defined(EAW_HALF_FORMATS)
namespace detail {
/// y = a y in bf16, kept out of line so it is compiled as a workload's loops are.
[[gnu::noinline]] inline void bf16_scale(std::bfloat16_t a, std::bfloat16_t* y, int n) {
    for (int i = 0; i < n; ++i) y[i] = a * y[i];
}
}  // namespace detail

/// Whether this build loads bf16 constants correctly. GCC 13 on AArch64 with +fp16 in
/// -march (13.3 and 13.4; GCC 15 is right) loads a bf16 constant that fits FMOV's
/// immediate with the f16 encoding: bf16 1.5 arrives as 0.125, the bf16 value of f16
/// 1.5's bits. A workload's T(1.5) or T(2) is then wrong, and its failure would pass for
/// the format's own. 1.5 (1 + i/16) has 7 significant bits, so bf16 holds every product
/// exactly.
inline bool bf16_arithmetic_ok() {
    std::bfloat16_t y[16];
    for (int i = 0; i < 16; ++i) y[i] = std::bfloat16_t(1.0f + 0.0625f * static_cast<float>(i));
    detail::bf16_scale(std::bfloat16_t(1.5f), y, 16);  // a constant, as in the workloads
    for (int i = 0; i < 16; ++i)
        if (static_cast<float>(y[i]) != 1.5f * (1.0f + 0.0625f * static_cast<float>(i))) return false;
    return true;
}
#endif

/// Call run.template operator()<T>() with T the number format named by format.
template <typename Run>
int dispatch_format(const std::string& format, Run&& run) {
    if (format == "f64") return run.template operator()<double>();
    if (format == "f32") return run.template operator()<float>();
#if defined(EAW_HALF_FORMATS)
    if (format == "f16") return run.template operator()<std::float16_t>();
    if (format == "bf16") {
        if (!bf16_arithmetic_ok())
            throw std::runtime_error("--format bf16: this build loads bf16 constants wrongly, as GCC 13 "
                                     "does on AArch64 with +fp16 in -march; build without +fp16, or with GCC 15");
        return run.template operator()<std::bfloat16_t>();
    }
#endif
    throw std::invalid_argument("--format: " + std::string(format_names) + ", not '" + format + "'");
}

/// The format of a workload's precision reference: double for f32 and the half
/// formats, long double for f64.
template <typename T>
using reference_t = std::conditional_t<std::is_same_v<T, double>, long double, double>;

/// The name of long double's format, for a reference computed in it.
inline const char* long_double_format() {
    switch (std::numeric_limits<long double>::digits) {
    case 64:  return "f80";
    case 113: return "f128";
    case 106: return "double-double";
    case 53:  return "f64";
    default:  return "long double";
    }
}

inline std::string utc_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

/// Everything a result needs besides the timing.
struct description {
    std::string workload;     ///< BenchmarkResult.model_id: gemm, ekf15, ...
    std::string machine;      ///< BenchmarkResult.hardware_id
    std::string format;       ///< BenchmarkResult.variant: f32, f64, ...
    space where = space::host;
    json::object parameters;  ///< the workload's sizes, by name
    std::vector<std::size_t> input_shape;
    std::string command;
    /// The bottleneck operator's work in one update, in flops (an FMA counts two);
    /// 0 when the workload does not count it. The operator is the FMA.
    double work_per_update = 0.0;
    /// The threads a run used, where the workload knows it better than MTL5's pool
    /// size (synapse's session takes a team of the pool); 0: the pool's size.
    int threads = 0;
    /// Libraries measured besides MTL5, each with its commit: {"synapse": "53a81d3..."}.
    json::object dependencies;
    /// BenchmarkResult.memory (model_mb, allocated_mb), or null for none.
    json::value memory;
    /// The result's utilization, when the workload measured it itself (a GPU's own
    /// timestamps); null: from the process's CPU time, for a host run (utilization_of).
    /// A device run's "eaw: device work" line is printed either way.
    json::value utilization;
    /// Appended to the result's notes: what the timing alone does not say.
    std::string notes;
};

/// The CPU's matrix units: on Apple silicon one AMX unit per CPU cluster, the cores
/// that share an L2 cache. 0 where there are none this code knows of.
inline int matrix_units() {
#if defined(__APPLE__) && defined(__aarch64__)
    auto get = [](const std::string& name) {
        int v = 0;
        std::size_t size = sizeof v;
        return sysctlbyname(name.c_str(), &v, &size, nullptr, 0) == 0 ? v : 0;
    };
    int units = 0;
    for (int level = 0, n = get("hw.nperflevels"); level < n; ++level) {
        const std::string p = "hw.perflevel" + std::to_string(level) + ".";
        const int cores = get(p + "physicalcpu"), per = get(p + "cpusperl2");
        if (cores > 0 && per > 0) units += (cores + per - 1) / per;
    }
    return units;
#else
    return 0;
#endif
}

/// The server of a host run: the matrix units for a BLAS that runs on them
/// (Accelerate on Apple silicon runs on AMX), else the cores' FP and vector pipes.
/// {name, units}; units 0 when they cannot be counted, and the run then records no
/// utilization rather than one against the wrong server.
inline std::pair<std::string, int> host_server(const std::string& runtime) {
#if defined(__APPLE__) && defined(__aarch64__)
    if (runtime == "MTL5 over Accelerate") return {"matrix", matrix_units()};
#endif
    (void)runtime;
    return {"cpu", physical_cores()};
}

/// What an XUE analysis needs of a host run: the work per update, and the busy time
/// of its server over the timed window, from the process's CPU time. For the CPU's
/// cores that is their busy time; for its matrix units, the time of the cores that
/// feed them, one unit per cluster, an upper bound of the units' own busy time,
/// capped at the window times the units: more threads than units cannot make a
/// unit busier than the whole window.
///
/// A device space's server is the GPU, whose busy time the workload cannot read:
/// its result carries no utilization, so it is never measured against the CPU's
/// peak. The runner writes "eaw: device work W cpu_s C cores N" to stderr instead,
/// and power/run.py builds the GPU's utilization from it and the GPU's busy time.
inline json::value utilization_of(const description& d, const timing& t) {
    const int cores = physical_cores();
    if (d.work_per_update <= 0 || t.wall_s <= 0) return {};
    // A device run's server is the GPU: the core count is only a note there.
    if (d.where != space::host) {
        std::ostringstream line;   // every digit: the work is an exact count of flops
        line << std::setprecision(17) << "eaw: device work " << d.work_per_update
             << " cpu_s " << t.cpu_s << " cores " << cores;
        std::cerr << line.str() << std::endl;
        return {};
    }
    const auto [server, units] = host_server(runtime_of(d.where));
    if (units <= 0) return {};
    const double busy = server == "matrix" ? std::min(t.cpu_s, t.wall_s * units) : t.cpu_s;
    return json::object{
        {"operator", "fma"},
        {"work_per_update", d.work_per_update},
        {"server", server},
        {"server_units", units},
        {"window_s", t.wall_s},
        {"busy_s", busy},
        {"utilization", busy / (t.wall_s * units)},
        {"source", "process_cpu_time"},
    };
}

/// The workload's own utilization if it has one, else utilization_of's. utilization_of
/// runs either way: on a device run it prints the "eaw: device work" line (power/run.py
/// reads it); on a host run, which sets no utilization of its own, its value is the one
/// returned.
inline json::value own_or_measured(const description& d, const timing& t) {
    json::value measured = utilization_of(d, t);
    return d.utilization.is_null() ? measured : d.utilization;
}

inline json::value result(const description& d, const schedule& s, const timing& t,
                          const precision& p) {
    const std::string ts = utc_now();
    std::string id = d.workload + "/" + d.machine + "/" + backend_of(d.where) + "/" +
                     to_string(d.where) + "/" + d.format;
    for (const auto& [k, v] : d.parameters) {
        std::string text = json::dump(v, 0);
        text.pop_back();  // dump's newline
        if (std::holds_alternative<std::string>(v.v)) text = text.substr(1, text.size() - 2);
        id += "/" + k + "=" + text;
    }
    id += "/" + ts;

    json::array shape;
    for (auto n : d.input_shape) shape.emplace_back(n);

    std::string notes = "timed " + std::to_string(t.ms.size()) + " updates in " +
                        std::to_string(t.wall_s) + " s";
    if (s.rate_hz > 0)
        notes += ", paced at " + std::to_string(s.rate_hz) + " Hz, " + std::to_string(t.missed) +
                 " deadlines missed";

    json::object conditions{
        {"batch_size", 1},
        {"input_shape", shape.empty() ? json::value() : json::value(shape)},
        {"warmup_iterations", s.warmup},
        {"test_iterations", static_cast<long long>(t.ms.size())},
        {"runtime_version", runtime_of(d.where)},
        {"backend", backend_of(d.where)},
        {"memory_space", to_string(d.where)},
        {"parameters", d.parameters},
        {"compiler", EAW_COMPILER},
        {"compiler_flags", EAW_CXX_FLAGS},
    };
    if (const int n = d.threads > 0 ? d.threads : threads_of(d.where); n > 0)
        conditions.emplace_back("threads", n);

    json::object prec{
        {"number_format", p.number_format},
        {"reference_format", p.reference_format},
        {"max_abs_error", p.max_abs_error},
        {"max_rel_error", p.max_rel_error},
        {"norm", p.norm},
    };
    if (std::isfinite(p.cosine_similarity)) prec.emplace_back("cosine_similarity", p.cosine_similarity);
    if (std::isfinite(p.kl_divergence)) prec.emplace_back("kl_divergence", p.kl_divergence);

    json::object deps{{"mtl5", EAW_MTL5_COMMIT}};
    for (const auto& kv : d.dependencies) deps.push_back(kv);
    if (!d.notes.empty()) notes += "; " + d.notes;

    return json::object{
        {"id", id},
        {"model_id", d.workload},
        {"hardware_id", d.machine},
        {"variant", d.format},
        {"conditions", conditions},
        {"latency", latency_of(t)},
        {"precision", prec},
        {"memory", d.memory},
        {"utilization", own_or_measured(d, t)},
        {"reproducibility", json::object{
            {"script", d.command},
            {"dependencies", deps},
        }},
        {"timestamp", ts},
        {"benchmark_version", EAW_VERSION},
        {"notes", notes},
    };
}

/// Write the result to --out, or to stdout.
inline void emit(const json::value& r, const std::string& out) {
    const std::string text = json::dump(r);
    if (out.empty() || out == "-") {
        std::cout << text;
        return;
    }
    std::ofstream f(out);
    if (!f) throw std::runtime_error("cannot open " + out);
    f << text;
    f.close();
    if (!f) throw std::runtime_error("cannot write " + out);
}

}  // namespace eaw
