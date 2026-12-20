// eaw_mcu: the timing and reporting core (see bench.hpp).
#include "bench.hpp"

#include <cmath>
#include <cstdarg>
#include <cstdio>

extern "C" std::uint32_t SystemCoreClock;   // CMSIS, set by the clock setup

namespace eaw_mcu {

// Lines longer than the buffer are cut: callers keep strings of unknown length
// (a precision's norm) out of the format and write() them.
void writef(const char* fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    write(buf);
}

std::uint32_t clock_hz() { return SystemCoreClock; }

void start_cycle_counter() {
    volatile auto* demcr = reinterpret_cast<volatile std::uint32_t*>(0xE000EDFCu);
    volatile auto* ctrl = reinterpret_cast<volatile std::uint32_t*>(0xE0001000u);
    volatile auto* cnt = reinterpret_cast<volatile std::uint32_t*>(0xE0001004u);
    *demcr |= 1u << 24;   // TRCENA: enable the DWT
    *cnt = 0;
    *ctrl |= 1u;          // CYCCNTENA
}

// Dekker's product: exact for operands whose product does not overflow. Not
// through std::fma, whose software f64 version links picolibc's scalbn, and
// that object's ldexp clashes with the Arduino loader's own.
namespace {
inline void split(double a, double& hi, double& lo) {
    const double c = 134217729.0 * a;   // 2^27 + 1
    hi = c - (c - a);
    lo = a - hi;
}
} // namespace

dd two_prod(double a, double b) {
    const double p = a * b;
    double ah, al, bh, bl;
    split(a, ah, al);
    split(b, bh, bl);
    return {p, ((ah * bh - p) + ah * bl + al * bh) + al * bl};
}

namespace {

void head(const char* workload, const char* params_json, const char* format) {
    writef("{\"eaw_mcu\": 1, \"workload\": \"%s\", \"parameters\": {%s}, \"format\": \"%s\", ",
           workload, params_json, format);
}

} // namespace

void report(const char* workload, const char* params_json, const char* format,
            const schedule& sched, const samples& s, const precision& p, double work) {
    head(workload, params_json, format);
    writef("\"warmup\": %u, \"min_updates\": %u, \"duration_s\": %.3f, \"clock_hz\": %lu, "
           "\"compiler\": \"GNU %s\", ",
           sched.warmup, sched.min_updates, sched.duration_s,
           static_cast<unsigned long>(clock_hz()), __VERSION__);
    // The norm by write(), not writef: it can be longer than writef's line buffer.
    writef("\"precision\": {\"max_abs_error\": %.9g, \"max_rel_error\": %.9g, "
           "\"reference_format\": \"%s\", \"norm\": \"",
           p.max_abs_error, p.max_rel_error, p.reference_format);
    write(p.norm);
    write("\"}, ");
    if (work > 0) writef("\"work\": %.17g, ", work);
    writef("\"updates\": %llu, \"wall_s\": %.6f, \"total\": %llu, \"sum_sq\": %.17g, "
           "\"min\": %lu, \"max\": %lu, \"stride\": %lu, \"cycles\": [",
           static_cast<unsigned long long>(s.count), s.wall_s,
           static_cast<unsigned long long>(s.total), s.sum_sq,
           static_cast<unsigned long>(s.min), static_cast<unsigned long>(s.max),
           static_cast<unsigned long>(s.stride));
    for (std::size_t i = 0; i < s.n; ++i)
        writef(i + 1 < s.n ? "%lu," : "%lu", static_cast<unsigned long>(s.c[i]));
    write("]}\n");
}

void fail(const char* what) {
    writef("eaw_mcu error %s\n", what);
    for (volatile int i = 0; i < 2000000; ++i) {}   // let the monitor send the line
    *reinterpret_cast<volatile std::uint32_t*>(0xE000ED0Cu) = 0x05FA0004u;   // SYSRESETREQ
    for (;;) {}
}

void report_skipped(const char* workload, const char* params_json, const char* format,
                    const char* why) {
    head(workload, params_json, format);
    writef("\"skipped\": \"%s\"}\n", why);
}

} // namespace eaw_mcu
