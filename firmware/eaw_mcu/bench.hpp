// eaw_mcu: the timing and reporting core of the MCU firmware (issue 79).
//
// Plain C++: no Arduino.h, whose F(x) macro collides with MTL5's names. The
// sketch (eaw_mcu.ino) provides eaw_mcu::write(), which sends text to Linux
// through the Arduino router's monitor.
#pragma once

#include <cstddef>
#include <cstdint>

namespace eaw_mcu {

/// Send `s` to the host (the sketch's Monitor). No newline is added.
void write(const char* s);

/// printf into a line buffer, then write() it.
void writef(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

/// The core clock in Hz, as the firmware set it (SystemCoreClock).
std::uint32_t clock_hz();

/// Start the DWT cycle counter. Call once before the first run.
void start_cycle_counter();

/// The DWT cycle counter: 32 bits, so it wraps every 2^32 cycles (17.9 s at
/// 240 MHz). One update is far shorter; durations are summed in 64 bits.
#ifdef EAW_MCU_HOST_TEST
std::uint32_t cycles();   // the host tests' counter (tests/test_eaw_mcu.py)
#else
inline std::uint32_t cycles() { return *reinterpret_cast<volatile std::uint32_t*>(0xE0001004u); }
#endif

/// The timed updates of one run. count, total, sum of squares, min and max
/// cover every update; c holds an evenly spaced subsample for the percentiles:
/// every stride-th update, the stride doubling (and every other kept sample
/// dropped) each time the buffer fills, so a run of any length fits.
struct samples {
    static constexpr std::size_t capacity = 4096;
    std::uint32_t c[capacity];
    std::size_t n = 0;              // samples kept in c
    std::uint32_t stride = 1;       // c[k] is update k * stride
    std::uint64_t count = 0;        // timed updates
    std::uint64_t total = 0;        // their cycles
    double sum_sq = 0.0;            // of their cycles
    std::uint32_t min = 0xFFFFFFFFu, max = 0;
    double wall_s = 0.0;            // the timed window, the loop's own time included

    void clear() {
        n = 0;
        stride = 1;
        count = total = 0;
        sum_sq = 0.0;
        min = 0xFFFFFFFFu;
        max = 0;
        wall_s = 0.0;
    }

    void add(std::uint32_t cyc) {
        if (count % stride == 0) {
            if (n == capacity) {   // keep every other sample, double the stride
                for (std::size_t k = 0; k < capacity / 2; ++k) c[k] = c[2 * k];
                n = capacity / 2;
                stride *= 2;
            }
            if (count % stride == 0) c[n++] = cyc;
        }
        ++count;
        total += cyc;
        sum_sq += static_cast<double>(cyc) * static_cast<double>(cyc);
        if (cyc < min) min = cyc;
        if (cyc > max) max = cyc;
    }
};

/// The schedule of one run: warm-up updates, then timed updates until both
/// `min_updates` have run and `duration_s` has passed.
struct schedule {
    unsigned warmup = 10;
    unsigned min_updates = 10;
    double duration_s = 10.0;
};

/// Due every 10 s or so: a long loop calls due() between its steps and writes an
/// "eaw_mcu working" line when it is, so the host (which gives up after 120 s of
/// silence) knows the run is alive. Each call adds the cycles since the last one
/// to a 64-bit total, so the count is right however the calls fall against the
/// counter's wrap (every 17.9 s at 240 MHz), as long as no gap between two calls
/// is longer than one wrap.
class heartbeat {
public:
    heartbeat() : beat_(static_cast<std::uint64_t>(clock_hz()) * 10u), last_(cycles()) {}
    bool due() {
        const std::uint32_t now = cycles();
        elapsed_ += static_cast<std::uint32_t>(now - last_);   // modular: one wrap at most
        last_ = now;
        if (elapsed_ < beat_) return false;
        elapsed_ = 0;
        return true;
    }

private:
    std::uint64_t beat_, elapsed_ = 0;
    std::uint32_t last_;
};

/// Run `update` on `sched`, recording the timed updates in `out`. The timed
/// updates are framed by "eaw_mcu timed begin" and "eaw_mcu timed end
/// <seconds>" lines, written outside the timed window, so the host can take the
/// power samples of that window (power/run.py's markers).
///
/// prepare() runs before each update, outside its timing, for the inputs the
/// host workload makes before its timed loop and the MCU has no room to hold
/// (the ESKF's trajectory). Its time counts in the window, not in the updates.
///
/// A line "eaw_mcu working" every 10 s or so, between updates, tells the host the
/// run is alive however long it is: its time is in the window, not in an update.
template <typename F, typename G>
void run(const schedule& sched, samples& out, F&& update, G&& prepare) {
    heartbeat beat;
    auto alive = [&] {
        if (beat.due()) write("eaw_mcu working\n");
    };
    for (unsigned i = 0; i < sched.warmup; ++i) {
        prepare();
        update();
        alive();
    }
    const std::uint64_t budget = static_cast<std::uint64_t>(sched.duration_s * clock_hz());
    out.clear();
    write("eaw_mcu timed begin\n");
    std::uint64_t wall = 0;
    std::uint32_t last = cycles();
    while (out.count < sched.min_updates || wall < budget) {
        prepare();
        const std::uint32_t t0 = cycles();
        update();
        const std::uint32_t t1 = cycles();
        out.add(t1 - t0);     // modular: right across one wrap of the counter
        wall += t1 - last;    // the loop's own time included
        last = t1;
        alive();
    }
    out.wall_s = static_cast<double>(wall) / clock_hz();
    writef("eaw_mcu timed end %.6f\n", out.wall_s);
}

template <typename F>
void run(const schedule& sched, samples& out, F&& update) {
    run(sched, out, static_cast<F&&>(update), [] {});
}

/// Report a failure the run cannot continue from ("eaw_mcu error ..."), and
/// reset the MCU: without exceptions there is no way back to the command loop
/// that frees what the run allocated.
[[noreturn]] void fail(const char* what);

/// One run's result, written as a single line of JSON that starts with
/// {"eaw_mcu": 1, ... and ends with a newline: the workload, its parameters,
/// the format, the schedule, the clock, the compiler, the timed updates'
/// statistics in cycles (count, total, sum_sq, min, max), the subsample and its
/// stride, and the precision.
struct precision {
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    const char* reference_format = "double-double";
    const char* norm = "";
};

/// work, when given (> 0), is the run's mean flops per timed update, for a
/// workload whose work depends on the run (the MTT's assigned tracks).
void report(const char* workload, const char* params_json, const char* format,
            const schedule& sched, const samples& s, const precision& p, double work = 0.0);

/// A run that could not be made (a size that does not fit in RAM), so the
/// host records why instead of a missing result.
void report_skipped(const char* workload, const char* params_json, const char* format,
                    const char* why);

// -- double-double arithmetic, for references wider than f64 ----------------
// The M33 has no f64 hardware and long double is f64 there, so the reference
// for an f64 result is accumulated in double-double (about 106 bits), from
// exact products (two_prod) and exact sums (two_sum).

struct dd {
    double hi = 0.0, lo = 0.0;
};

inline dd two_sum(double a, double b) {
    const double s = a + b;
    const double bb = s - a;
    return {s, (a - (s - bb)) + (b - bb)};
}

dd two_prod(double a, double b);   // exact, through fma

inline dd add(dd x, double y) {
    dd s = two_sum(x.hi, y);
    s.lo += x.lo;
    return two_sum(s.hi, s.lo);
}

inline dd add(dd x, dd y) {
    dd s = two_sum(x.hi, y.hi);
    s.lo += x.lo + y.lo;
    return two_sum(s.hi, s.lo);
}

} // namespace eaw_mcu
