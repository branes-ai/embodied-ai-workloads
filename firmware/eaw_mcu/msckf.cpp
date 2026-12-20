// eaw_mcu msckf: one camera frame of eaw-msckf's MSCKF-style visual-inertial
// filter (workloads/msckf/msckf.hpp, the same filter on the same inputs): the
// IMU propagation, the update with L features seen by W clones (--eliminate qr
// or schur), and the clone.
//
// The host makes one period of the world (200 frames) before its timed loop and
// replays it, 3.2 MB at 100 features and a window of 10; the MCU holds one frame
// (frame_feed), made before each step, outside its timing, and a replayed period
// restarts the maker where it began: the host's generator, in its order
// (eaw-msckf-check compares the two on the host, bit for bit). The MCU's libm
// rounds the trajectory's sines and cosines its own way, so its observations can
// differ from the host's in the last bits.
//
// Every measured filter starts from the host's converged state, a double filter
// of up to 50 features that does not fit here: build.sh makes those states on the
// host for the sizes in MSCKF_SIZES (host/msckf_snapshots.cpp) and they come from
// the flash. A size without one is refused.
//
// The precision is the host's: an f32 filter against one in double from the same
// start, over reference_frames(), the largest position difference and max |P -
// P_ref| / max |P_ref| at the end. A run fails if the f32 filter does not track
// the trajectory. f64 has no wider reference here.
#include "workloads.hpp"

#include <msckf/msckf.hpp>

#include "msckf_snapshots.hpp"   // build.sh's, in build/gen

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace eaw_mcu {
namespace {

namespace mk = eaw::msckf_model;

struct policy {
    template <typename C>
    using slot = mk::host_slot<C>;
    [[noreturn]] static void not_positive_definite(const char* what, int pivot) {
        char m[96];
        std::snprintf(m, sizeof m, "msckf: %s is not positive definite (pivot %d)", what, pivot);
        fail(m);
    }
    [[noreturn]] static void invalid(const char* what) {
        char m[96];
        std::snprintf(m, sizeof m, "msckf: %s", what);
        fail(m);
    }
};

template <typename T>
using filter = mk::msckf<T, policy>;
using feed = mk::frame_feed<policy>;

/// The bytes one filter in T of `size` bytes holds (msckf.hpp's buffers: the
/// other elimination's are 1 x 1).
std::size_t filter_bytes(std::size_t W, std::size_t L, mk::elimination e, std::size_t size) {
    const bool qr = e == mk::elimination::qr;
    const std::size_t N = mk::states(W), M = L * (2 * W - 3), m = M < 6 * W ? M : 6 * W;
    const std::size_t q = qr ? m : 1, sr = qr ? 1 : 2 * W * L, sg = qr ? 1 : 3 * L;
    std::size_t n = 5 * N * N + N;                                   // P, F, Ft, T1, T2, dx
    n += 5 * q * N + q * q + (qr ? N * N : 1) + 3 * q;               // H, Ht, PHt, K, Kt, S, KH, b, x, y
    n += qr ? M * (6 * W + 1) + 2 * W * (N + 4) : 0;                 // Ho, one feature's [H_x | r] and H_f
    n += 2 * sr * N + 2 * N * sg + sr + sg + 2 * N + 3 * (qr ? 1 : N);   // HX, HXt, G, Gt, r, w, g1, g2, cb, cx, g
    return n * size + W * 120 + 1024;                                // the clones, the allocator's headers
}

/// The feed's bytes: a period of IMU samples, the frames' poses, one frame held.
std::size_t feed_bytes(std::size_t W, std::size_t L) {
    return mk::IMU_STEPS * sizeof(mk::imu_sample) + mk::FRAMES * (sizeof(mk::v3) + sizeof(mk::m3)) +
           L * W * 2 * sizeof(double) + 2 * sizeof(std::mt19937_64) + 1024;
}

/// The start state's bytes, as a snapshot (long double is double here).
std::size_t snapshot_bytes(std::size_t W) {
    return (mk::states(W) * mk::states(W) + 7 * W + 16) * sizeof(long double) + 256;
}

/// What error_of() holds beside the double filter and its feed: the f32 replay's
/// positions and covariance, and the reference's covariance copy.
std::size_t replay_bytes(std::size_t W, std::size_t L, mk::elimination e) {
    const std::size_t frames = mk::reference_frames(mk::flops_per_step(W, L, e, true));
    const std::size_t N = mk::states(W);
    return frames * 3 * sizeof(float) + N * N * (sizeof(float) + sizeof(double)) + 256;
}

bool fits(std::size_t bytes) {
    void* p = std::malloc(bytes + 8192);
    if (!p) return false;
    std::free(p);
    return true;
}

const msckf_snapshots::entry* start_of(std::size_t W, std::size_t L) {
    for (const auto& e : msckf_snapshots::table)
        if (e.window == W && e.features == L) return &e;
    return nullptr;
}

precision error_of(std::size_t W, std::size_t L, mk::elimination e, const mk::snapshot& start,
                   std::size_t& frames_out) {
    const std::size_t frames = mk::reference_frames(mk::flops_per_step(W, L, e, true));
    // One filter at a time, as on the host: the f32 replay keeps its positions
    // and its final P, then the double reference replays the same frames.
    std::vector<std::array<float, 3>> pos;
    pos.reserve(frames);
    filter<float>::M P;
    heartbeat beat;
    double sq = 0.0;
    {
        feed in(W, L, 1);
        filter<float> f(in.get(), e, start);
        for (std::size_t k = 0; k < frames; ++k) {
            if (beat.due())
                writef("eaw_mcu working precision frame %u of %u (f32)\n", static_cast<unsigned>(k),
                       static_cast<unsigned>(frames));
            in.to(start.frame + k);
            f.step(start.frame + k);
            pos.push_back(f.position());
            for (int r = 0; r < 3; ++r) {
                const double d = static_cast<double>(pos.back()[r]) -
                                 in.get().pos[(start.frame + k) % mk::FRAMES][static_cast<std::size_t>(r)];
                sq += d * d;
            }
        }
        P = f.covariance();
    }
    const double rmse = std::sqrt(sq / static_cast<double>(frames));
    if (!(rmse < mk::TRACKING_LIMIT)) {
        char what[96];
        std::snprintf(what, sizeof what, "msckf: the filter does not track the trajectory: position RMSE %g m", rmse);
        fail(what);
    }
    double max_dp = 0.0, big = 0.0, err = 0.0;
    {
        feed in(W, L, 1);
        filter<double> ref(in.get(), e, start);
        for (std::size_t k = 0; k < frames; ++k) {
            // The double reference is software on the M33: seconds a frame.
            if (beat.due())
                writef("eaw_mcu working precision frame %u of %u (f64 reference)\n", static_cast<unsigned>(k),
                       static_cast<unsigned>(frames));
            in.to(start.frame + k);
            ref.step(start.frame + k);
            const auto pr = ref.position();
            for (int r = 0; r < 3; ++r)
                max_dp = std::fmax(max_dp, std::fabs(static_cast<double>(pos[k][r]) - pr[r]));
        }
        const auto Pr = ref.covariance();
        for (std::size_t i = 0; i < ref.dim(); ++i)
            for (std::size_t j = 0; j < ref.dim(); ++j) {
                if (!std::isfinite(static_cast<double>(P(i, j))) || !std::isfinite(Pr(i, j)))
                    fail("msckf: the covariance is not finite");
                big = std::fmax(big, std::fabs(Pr(i, j)));
                err = std::fmax(err, std::fabs(static_cast<double>(P(i, j)) - Pr(i, j)));
            }
    }
    precision p;
    p.reference_format = "f64";
    p.max_abs_error = max_dp;
    p.max_rel_error = big > 0 ? err / big : err;
    frames_out = frames;
    return p;
}

template <typename T>
void run_msckf(const char* format, std::size_t W, std::size_t L, mk::elimination e, const schedule& sched,
               samples& s) {
    const char* how = e == mk::elimination::qr ? "qr" : "schur";
    char params[80];
    std::snprintf(params, sizeof params, "\"features\": %u, \"window\": %u, \"eliminate\": \"%s\"",
                  static_cast<unsigned>(L), static_cast<unsigned>(W), how);
    const auto* entry = start_of(W, L);
    if (!entry) {
        report_skipped("msckf", params, format,
                       "the firmware has no start state for this size (build.sh's MSCKF_SIZES)");
        return;
    }
    const std::size_t base = feed_bytes(W, L) + snapshot_bytes(W);
    if (!fits(base + filter_bytes(W, L, e, sizeof(T)))) {
        report_skipped("msckf", params, format, "the filter does not fit in RAM");
        return;
    }
    // The host's start, rounded to T as the host rounds it for both filters.
    const mk::snapshot start = mk::rounded<T>(mk::unflatten(W, entry->frame, entry->state, entry->P));
    {
        feed in(W, L, 1);
        filter<T> f(in.get(), e, start);
        std::size_t fr = start.frame;
        run(sched, s, [&] { f.step(fr++); }, [&] { in.to(fr); });
    }
    precision p;
    char norm[160];
    if (sizeof(T) != 4) {
        p.reference_format = "";
        p.norm = "the MCU has no format wider than f64 for a reference";
    } else if (!fits(base + filter_bytes(W, L, e, 8) + replay_bytes(W, L, e))) {
        p.reference_format = "";
        p.norm = "the double reference does not fit in RAM";
    } else {
        std::size_t frames = 0;
        p = error_of(W, L, e, start, frames);
        std::snprintf(norm, sizeof norm,
                      "after %u frames: max |P - P_ref| / max |P_ref|; abs: max position difference over "
                      "those frames, m", static_cast<unsigned>(frames));
        p.norm = norm;
    }
    report("msckf", params, format, sched, s, p, mk::flops_per_step(W, L, e));
}

} // namespace

bool msckf(const char* format, std::size_t features, std::size_t window, const char* eliminate,
           const schedule& sched, samples& s) {
    mk::elimination e;
    if (eliminate[0] == '\0' || std::strcmp(eliminate, "qr") == 0) e = mk::elimination::qr;
    else if (std::strcmp(eliminate, "schur") == 0) e = mk::elimination::schur;
    else return false;
    if (window < 2 || window > 64) return false;
    if (std::strcmp(format, "f32") == 0) run_msckf<float>(format, window, features, e, sched, s);
    else if (std::strcmp(format, "f64") == 0) run_msckf<double>(format, window, features, e, sched, s);
    else return false;
    return true;
}

} // namespace eaw_mcu
