// eaw_mcu eskf: one step of eaw-eskf's 15-state error-state Kalman filter
// (workloads/eskf/eskf.hpp, the same filter on the same inputs), one IMU predict
// and one update with k landmarks (3k measurement rows).
//
// The host generates one period of the trajectory (2000 steps) before its timed
// loop and replays it; the MCU has no room for a period (about 480 KB at k = 8),
// so each step's sample is generated just before the step, outside its timing,
// and a replayed period restarts the generator where the period began: the
// samples are the host's, in its order.
//
// The precision is the host's: a fresh f32 filter against one in double from
// the same inputs, over reference_steps(3k) steps, the largest position
// difference and max |P - P_ref| / max |P_ref| at the end. An f64 run has no
// wider reference here (long double is double on the M33) and reports none.
#include "workloads.hpp"

#include <eskf/eskf.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace eaw_mcu {
namespace {

namespace em = eaw::eskf_model;

struct policy {
    template <typename C>
    using slot = em::host_slot<C>;
    static void not_positive_definite(int info) {
        char what[64];
        std::snprintf(what, sizeof what, "eskf: S is not positive definite (pivot %d)", info);
        fail(what);
    }
};

template <typename T>
using filter = em::eskf<T, policy>;

/// The bytes one filter in T holds for m rows (its matrices and vectors).
constexpr std::size_t filter_bytes(std::size_t m, std::size_t size) {
    return size * (m * m + 6 * em::NX * m + 8 * em::NX * em::NX + 3 * m + em::NX);
}

bool fits(std::size_t bytes) {
    void* p = std::malloc(bytes + 8192);
    if (!p) return false;
    std::free(p);
    return true;
}

/// One step's sample from the trajectory, restarting it at each period.
struct feed {
    em::trajectory tr;
    em::sample s;
    em::v3 truth{};
    std::size_t i = 0;
    feed(std::size_t k) : tr(k, 1) {}
    void next() {
        if (i++ % em::STEPS == 0 && i > 1) tr.restart();
        tr.next(s, truth);
    }
};

precision error_of(std::size_t k, std::size_t& steps_out) {
    feed in(k);
    filter<float> f(in.tr.world());
    filter<double> ref(in.tr.world());
    const std::size_t steps = em::reference_steps(3 * k);
    double max_dp = 0.0, sq = 0.0;
    heartbeat beat;
    for (std::size_t i = 0; i < steps; ++i) {
        // The double reference is software on the M33: about 0.4 s a step at 96
        // rows, and seconds at 192. A line when due tells the host the run is alive.
        if (beat.due())
            writef("eaw_mcu working precision step %u of %u\n", static_cast<unsigned>(i),
                   static_cast<unsigned>(steps));
        in.next();
        f.step(in.s);
        ref.step(in.s);
        const auto p = f.position();
        const auto pr = ref.position();
        for (int r = 0; r < 3; ++r) {
            max_dp = std::fmax(max_dp, std::fabs(static_cast<double>(p[r]) - pr[r]));
            const double e = static_cast<double>(p[r]) - in.truth[r];
            sq += e * e;
        }
    }
    const double rmse = std::sqrt(sq / static_cast<double>(steps));
    if (!(rmse < em::TRACKING_LIMIT)) {
        char what[96];
        std::snprintf(what, sizeof what, "eskf: the filter does not track the trajectory: position RMSE %g m", rmse);
        fail(what);
    }
    const auto P = f.covariance();
    const auto Pr = ref.covariance();
    double big = 0, err = 0;
    for (std::size_t i = 0; i < em::NX; ++i)
        for (std::size_t j = 0; j < em::NX; ++j) {
            big = std::fmax(big, std::fabs(Pr(i, j)));
            err = std::fmax(err, std::fabs(static_cast<double>(P(i, j)) - Pr(i, j)));
        }
    precision p;
    p.reference_format = "f64";
    p.max_abs_error = max_dp;
    p.max_rel_error = big > 0 ? err / big : err;
    steps_out = steps;
    return p;
}

template <typename T>
void run_eskf(const char* format, std::size_t k, const schedule& sched, samples& s) {
    char params[48];
    std::snprintf(params, sizeof params, "\"landmarks\": %u", static_cast<unsigned>(k));
    const std::size_t m = 3 * k;
    // The timed filter alone, with room for the trajectory and the allocator;
    // the precision's pair (f32 and double) is checked when it is needed.
    if (!fits(filter_bytes(m, sizeof(T)))) {
        report_skipped("eskf", params, format, "the filter does not fit in RAM");
        return;
    }
    {
        feed in(k);
        filter<T> f(in.tr.world());
        run(sched, s, [&] { f.step(in.s); }, [&] { in.next(); });
    }
    precision p;
    char norm[160];
    if (sizeof(T) == 4 && !fits(filter_bytes(m, 4) + filter_bytes(m, 8))) {
        p.reference_format = "";
        p.norm = "the double reference does not fit in RAM";
    } else if (sizeof(T) == 4) {
        std::size_t steps = 0;
        p = error_of(k, steps);
        std::snprintf(norm, sizeof norm,
                      "after %u steps: max |P - P_ref| / max |P_ref|; abs: max position "
                      "difference over those steps, m", static_cast<unsigned>(steps));
        p.norm = norm;
    } else {
        p.reference_format = "";   // none, and why
        p.norm = "the MCU has no format wider than f64 for a reference";
    }
    report("eskf", params, format, sched, s, p);
}

} // namespace

bool eskf(const char* format, std::size_t landmarks, const schedule& sched, samples& s) {
    if (std::strcmp(format, "f32") == 0) run_eskf<float>(format, landmarks, sched, s);
    else if (std::strcmp(format, "f64") == 0) run_eskf<double>(format, landmarks, sched, s);
    else return false;
    return true;
}

} // namespace eaw_mcu
