// eaw_mcu mtt: one frame of eaw-mtt's multi-target tracker (workloads/mtt/mtt.hpp,
// the same tracker on the same frames): N constant-velocity Kalman filters,
// Mahalanobis gating, greedy nearest-neighbour association and the updates,
// --batch loop or stacked.
//
// The host generates one period of frames (1000) before its timed loop and
// replays it; the MCU makes each frame's detections before the frame, outside
// its timing, and a replayed period restarts the generator where it began: the
// frames are the host's, in its order. The work per update is the tracker's own
// count over the timed frames, as on the host, and goes in the report.
//
// The precision is the host's: an f32 tracker against one in double over
// reference_frames(N), the largest position difference and covariance error, and
// how many track-frames the two associated differently. A run fails if its
// tracks do not follow the targets. f64 has no wider reference here.
#include "workloads.hpp"

#include <mtt/mtt.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace eaw_mcu {
namespace {

namespace mt = eaw::mtt_model;
using mt::NX;

struct policy {
    template <typename C>
    using slot = mt::host_slot<C>;
    static void not_positive_definite(int info) {
        char what[64];
        std::snprintf(what, sizeof what, "mtt: S is not positive definite (pivot %d)", info);
        fail(what);
    }
};

template <typename T>
using tracker = mt::tracker<T, policy>;

/// Each frame's detections and the targets' positions, restarting at each period.
struct feed {
    mt::targets tg;
    std::vector<mt::v3> z, truth;
    std::size_t f = 0;
    feed(std::size_t n) : tg(n, 1) {}
    void next() {
        if (f++ % mt::FRAMES == 0 && f > 1) tg.restart();
        tg.next(z, truth);
    }
};

/// The bytes of one tracker in a T of `size` bytes, roughly: its per-track
/// state, the stacked mode's stacks and gating matrix, and the gated pairs.
std::size_t tracker_bytes(std::size_t n, mt::batching b, std::size_t size) {
    const std::size_t m = mt::detections(n);
    std::size_t e = n * (NX * NX + 9 + 18 + 3 + NX) + 40 * NX * NX + 6 * m;
    if (b == mt::batching::stacked) e += 3 * 6 * n * 6 + 2 * 18 * n + 9 * n + 12 * n + 12 * m + n * m;
    return e * size + n * m * (size + 2 * sizeof(std::size_t)) + n * 64 + 1024;
}

bool fits(std::size_t bytes) {
    void* p = std::malloc(bytes + 8192);
    if (!p) return false;
    std::free(p);
    return true;
}

template <typename T>
void run_mtt(const char* format, std::size_t n, mt::batching b, const schedule& sched, samples& s) {
    const char* how = b == mt::batching::loop ? "loop" : "stacked";
    char params[64];
    std::snprintf(params, sizeof params, "\"targets\": %u, \"batch\": \"%s\"", static_cast<unsigned>(n), how);
    if (!fits(tracker_bytes(n, b, sizeof(T)))) {
        report_skipped("mtt", params, format, "the tracker does not fit in RAM");
        return;
    }
    double work = 0.0;
    {
        feed in(n);
        tracker<T> f(in.tg.world(), b);
        std::size_t k = 0;
        double warm = 0.0;   // the counter when the timed frames start
        run(sched, s,
            [&] {
                if (k == sched.warmup) warm = f.flops();
                f.step(in.z);
                ++k;
            },
            [&] { in.next(); });
        work = (f.flops() - warm) / static_cast<double>(k - sched.warmup);
        double sq = 0.0;   // the timed tracks too must follow the targets, at the last frame
        const std::size_t off = mt::off_target(f, in.truth, sq);
        if (mt::too_many_lost(off, n)) {
            char what[96];
            std::snprintf(what, sizeof what, "mtt: the timed tracks do not follow the targets: %u of %u off target",
                          static_cast<unsigned>(off), static_cast<unsigned>(n));
            fail(what);
        }
    }

    precision p;
    char norm[192];
    if (sizeof(T) != 4) {
        p.reference_format = "";
        p.norm = "the MCU has no format wider than f64 for a reference";
    } else if (!fits(tracker_bytes(n, b, 4) + tracker_bytes(n, b, 8))) {
        p.reference_format = "";
        p.norm = "the double reference does not fit in RAM";
    } else {
        feed in(n);
        tracker<float> f(in.tg.world(), b);
        tracker<double> ref(in.tg.world(), b);
        const std::size_t frames = mt::reference_frames(n);
        double max_dp = 0.0, sq = 0.0;
        std::size_t differ = 0, off = 0;
        heartbeat beat;
        for (std::size_t k = 0; k < frames; ++k) {
            if (beat.due())
                writef("eaw_mcu working precision frame %u of %u\n", static_cast<unsigned>(k),
                       static_cast<unsigned>(frames));
            in.next();
            f.step(in.z);
            ref.step(in.z);
            for (std::size_t i = 0; i < n; ++i) {
                const auto q = f.position(i);
                const auto qr = ref.position(i);
                for (int r = 0; r < 3; ++r)
                    max_dp = std::fmax(max_dp, std::fabs(static_cast<double>(q[r]) - qr[r]));
                if (f.assignment()[i] != ref.assignment()[i]) ++differ;
            }
            off += mt::off_target(f, in.truth, sq);
        }
        if (mt::too_many_lost(off, frames * n)) {
            char what[96];
            std::snprintf(what, sizeof what, "mtt: the tracks do not follow the targets: %u of %u track-frames off target",
                          static_cast<unsigned>(off), static_cast<unsigned>(frames * n));
            fail(what);
        }
        double big = 0, err = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto P = f.covariance(i);
            const auto Pr = ref.covariance(i);
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < NX; ++c) {
                    if (!std::isfinite(static_cast<double>(P(r, c))) || !std::isfinite(Pr(r, c)))
                        fail("mtt: a covariance is not finite");
                    big = std::fmax(big, std::fabs(Pr(r, c)));
                    err = std::fmax(err, std::fabs(static_cast<double>(P(r, c)) - Pr(r, c)));
                }
        }
        p.reference_format = "f64";
        p.max_abs_error = max_dp;
        p.max_rel_error = big > 0 ? err / big : err;
        std::snprintf(norm, sizeof norm,
                      "after %u frames: max |P - P_ref| / max |P_ref| over the tracks; abs: max position "
                      "difference over those frames, m (%u of %u track-frames associated differently)",
                      static_cast<unsigned>(frames), static_cast<unsigned>(differ),
                      static_cast<unsigned>(frames * n));
        p.norm = norm;
    }
    report("mtt", params, format, sched, s, p, work);
}

} // namespace

bool mtt(const char* format, std::size_t targets, const char* batch, const schedule& sched, samples& s) {
    mt::batching b;
    if (batch[0] == '\0' || std::strcmp(batch, "loop") == 0) b = mt::batching::loop;
    else if (std::strcmp(batch, "stacked") == 0) b = mt::batching::stacked;
    else return false;
    if (std::strcmp(format, "f32") == 0) run_mtt<float>(format, targets, b, sched, s);
    else if (std::strcmp(format, "f64") == 0) run_mtt<double>(format, targets, b, sched, s);
    else return false;
    return true;
}

} // namespace eaw_mcu
