// eaw-msckf: one step of an MSCKF-style visual-inertial filter (Mourikis and
// Roumeliotis, "A Multi-State Constraint Kalman Filter for Vision-aided Inertial
// Navigation", ICRA 2007), the second phase 1 state-estimation workload.
//
//   eaw-msckf --machine intel_core_i7_12700k --features 100 --window 10
//             [--eliminate qr|schur] [--format f64] [--space host]
//             [--warmup 100] [--updates 1000 | --duration S] [--rate HZ]
//             [--seed 1] [--out result.json]
//
// The state is the 15-state IMU error state of eaw-eskf ([dp, dv, dtheta, db_a,
// db_g]) and a window of W cloned camera poses, 6 each (position, attitude):
// N = 15 + 6W, 75 at W = 10. One step is one camera frame (20 Hz):
//
//   propagate  the IMU's 10 samples since the last frame: the nominal state, and
//              the transition Phi and noise Q of the IMU block (15 x 15, host);
//              P = Phi P Phi^T + Q                            (N x N)
//   update     L features, each observed in all W clones (2W rows each): its
//              position triangulated from the clones, its residual and Jacobians
//              H_x (2W x N) and H_f (2W x 3); then the feature is eliminated,
//              by --eliminate:
//     qr       the classic MSCKF: a Householder QR of H_f, whose last 2W - 3
//              reflected rows of [H_x | r] are its left null space projection;
//              the L(2W - 3) stacked rows compressed by a QR of their 6W clone
//              columns and r (H_x is zero in the IMU's 15) to 6W rows, when there
//              are more; then the EKF update with S = H P H^T + R (m x m,
//              m = min(L(2W - 3), 6W)) factored by Cholesky, K by m-row solves,
//              and the Joseph form, as in eaw-eskf;
//     schur    information form: each feature marginalized by the Schur
//              complement Lxx - Lxf Lff^-1 Lfx, summed over the features as
//              Y = H_X^T H_X - G G^T (G = [Lxf_j chol(Lff_j)^-T], N x 3L) with
//              the information vector g; then P+ = (P^-1 + Y)^-1 in square-root
//              information form: P = L L^T by Cholesky, A = I + L^T Y L by
//              Cholesky, P+ = L A^-1 L^T by N solves and a gemm; dx = P+ g.
//   augment    the oldest clone dropped, the current pose cloned (host).
//
// Both eliminations give the same filter in exact arithmetic: the null space
// projection's H_o^T H_o is the Schur complement H_x^T (I - H_f (H_f^T H_f)^-1
// H_f^T) H_x. They differ in their kernels: qr is QR-heavy and factors an m x m
// S; schur is gemm-heavy and factors two N x N matrices.
//
// Spaces. host runs everything on the host (BLAS and LAPACK where linked; the
// QRs use LAPACK's geqrf there). On a device backend MTL5 offers products, LU
// and Cholesky, and single right-hand-side solves, and no QR, additions or
// transposes, so the device spaces are a hybrid, as in eaw-eskf: the products,
// factorizations and solves run on the device; the QRs (qr), the per-feature
// 2W x 3 algebra, the IMU integration, the Jacobians, additions and transposes
// on the host. copy is not offered.
//
// The world: the figure-eight of eaw-eskf, with an upward-looking camera at the
// IMU (the camera frame is the body frame). Each frame's L features are new
// points 4 to 10 m above the newest clone, within +-0.6 of its optical axis, seen
// by the W clones with 1e-3 normalized-image noise (about 0.5 px at a 500 px
// focal length). One period of the trajectory (200 frames, 2000 IMU samples) is
// generated before the timed loop and replayed.
//
// Both add a small stabilizing noise to P each frame (STABILIZE): without it the
// covariance form loses positive definiteness in f32.
//
// Every measured filter starts from a converged state (converged()): a host
// double filter that has filled its window and run 2W updates.
//
// The filter, its world and converged() are in msckf.hpp, shared with the MCU
// firmware (firmware/eaw_mcu, issue 79); this file is the runner around them.
//
// The precision is a filter in this format and space against the same
// filter on the host in a wider format (double for f32, long double for f64),
// as in eaw-eskf: the largest error of P relative to the reference's largest
// |P| entry, and the largest position difference. It runs reference_frames(),
// a share of one period that keeps the reference's work near 2 GFLOP.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "msckf.hpp"

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

namespace {

constexpr const char* usage =
    "eaw-msckf --machine ID [--features L] [--window W] [--eliminate qr|schur]\n"
    "          [--format f32|f64|f16|bf16] [--space host|device|shared]\n"
    "          [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

using namespace eaw::msckf_model;

// ----------------------------------------------------------------------------
// eaw-eskf's slot: an operand of the space S and, in device space, its host mirror.

template <eaw::space S, typename C>
struct slot {
    static constexpr bool mirrored = S == eaw::space::device;
    C h;
    eaw::operand_t<S, C> d;

    explicit slot(C init) : h(mirrored ? init : C{}), d(eaw::place<S>(init)) {}

    auto& op() { return d; }
    decltype(auto) ref() {
        if constexpr (mirrored) return (h);
        else return (d);
    }
    void push() {
        if constexpr (mirrored) mtl::copy(h, d);
    }
    void pull() {
        if constexpr (mirrored) mtl::copy(d, h);
    }
};

// The filter's policy in space S: its slots, and a throw on a failure.
template <eaw::space S>
struct policy {
    template <typename C>
    using slot = ::slot<S, C>;
    [[noreturn]] static void not_positive_definite(const char* what, int pivot) {
        std::string m = std::string(what) + " is not positive definite";
        if (pivot != 0) m += " (pivot " + std::to_string(pivot) + ")";
        throw std::runtime_error(m);
    }
    [[noreturn]] static void invalid(const char* what) { throw std::logic_error(what); }
};

template <typename T, eaw::space S>
using filter = eaw::msckf_model::msckf<T, policy<S>>;

using host_policy = policy<eaw::space::host>;

// The reference's format: double for f32 and the half formats, long double for f64.
using eaw::reference_t;

template <typename T>
const char* reference_format() {
    return std::is_same_v<reference_t<T>, double> ? "f64" : eaw::long_double_format();
}

template <typename T, eaw::space S>
eaw::precision error_of(const world& Wd, const snapshot& start, elimination e,
                        const std::string& format) {
    using R = reference_t<T>;
    const std::size_t frames = reference_frames(flops_per_step(Wd.W, Wd.L, e, true));
    // One filter at a time: at the largest sizes the two together outgrow a small
    // machine's memory. The measured replay keeps its positions and final P.
    std::vector<std::array<T, 3>> pos;
    typename filter<T, S>::M P;
    {
        filter<T, S> f(Wd, e, start);
        for (std::size_t k = 0; k < frames; ++k) {
            f.step(start.frame + k);
            pos.push_back(f.position());
        }
        P = f.covariance();
    }
    double max_dp = 0.0, sq = 0.0;
    for (std::size_t k = 0; k < frames; ++k)
        for (int r = 0; r < 3; ++r) {
            const double d = static_cast<double>(pos[k][r]) - Wd.pos[(start.frame + k) % FRAMES][static_cast<std::size_t>(r)];
            sq += d * d;
        }
    const double rmse = std::sqrt(sq / static_cast<double>(frames));
    if (!(rmse < TRACKING_LIMIT))
        throw std::runtime_error("the filter does not track the trajectory: position RMSE " +
                                 std::to_string(rmse) + " m");
    filter<R, eaw::space::host> ref(Wd, e, start);
    for (std::size_t k = 0; k < frames; ++k) {
        ref.step(start.frame + k);
        const auto pr = ref.position();
        for (int r = 0; r < 3; ++r)
            max_dp = std::max(max_dp, static_cast<double>(std::fabs(static_cast<R>(pos[k][r]) - pr[r])));
    }
    const auto Pr = ref.covariance();
    R big = 0, err = 0;
    for (std::size_t i = 0; i < ref.dim(); ++i)
        for (std::size_t j = 0; j < ref.dim(); ++j) {
            // std::max drops a NaN, so test for one first.
            if (!std::isfinite(static_cast<double>(P(i, j))) || !std::isfinite(static_cast<double>(Pr(i, j))))
                throw std::runtime_error("the covariance is not finite after " + std::to_string(frames) +
                                         " frames");
            big = std::max(big, std::fabs(Pr(i, j)));
            err = std::max(err, std::fabs(static_cast<R>(P(i, j)) - Pr(i, j)));
        }
    return eaw::precision{format, reference_format<T>(), max_dp,
                          static_cast<double>(big > 0 ? err / big : err),
                          "after " + std::to_string(frames) + " frames: max |P - P_ref| / max |P_ref|; "
                          "abs: max position difference over those frames, m"};
}

template <typename T, eaw::space S>
int run_msckf(eaw::options& o, eaw::description d, std::size_t W, std::size_t L, elimination e,
              std::uint64_t seed) {
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    const world Wd = make_world<host_policy>(W, L, seed);
    const snapshot start = rounded<T>(converged<host_policy>(Wd));
    const auto t = [&] {
        filter<T, S> f(Wd, e, start);
        std::size_t fr = start.frame;
        return eaw::run(sched, [&] { f.step(fr++); });
    }();
    const auto p = error_of<T, S>(Wd, start, e, d.format);
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

template <typename T>
int dispatch_space(eaw::options& o, const eaw::description& d, std::size_t W, std::size_t L,
                   elimination e, std::uint64_t seed) {
    if (d.where == eaw::space::host) return run_msckf<T, eaw::space::host>(o, d, W, L, e, seed);
    if (d.where == eaw::space::copy)
        throw std::invalid_argument("msckf has no copy space: device space already copies every operand "
                                    "the host side touches");
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if constexpr (eaw::device_computes<T>) {
        switch (d.where) {
        case eaw::space::device: return run_msckf<T, eaw::space::device>(o, d, W, L, e, seed);
        case eaw::space::shared: return run_msckf<T, eaw::space::shared>(o, d, W, L, e, seed);
        default: break;
        }
    } else {
        throw std::invalid_argument(std::string(eaw::rt::name) + " does not compute in " + d.format);
    }
#endif
    throw std::invalid_argument(std::string("space '") + eaw::to_string(d.where) +
                                "' needs a build with a device backend");
}

}  // namespace

int main(int argc, char** argv) try {
    eaw::options o(argc, argv);
    if (o.help()) {
        std::cout << usage;
        return 0;
    }
    eaw::description d;
    d.workload = "msckf";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    d.format = o.str("format", "f64");
    d.where = eaw::parse_space(o.str("space", "host"));
    const long long L = o.integer("features", 100);
    const long long W = o.integer("window", 10);
    if (L < 1 || L > 4096) throw std::invalid_argument("--features must be 1 to 4096");
    if (W < 2 || W > 64) throw std::invalid_argument("--window must be 2 to 64");
    const std::string how = o.str("eliminate", "qr");
    elimination e;
    if (how == "qr") e = elimination::qr;
    else if (how == "schur") e = elimination::schur;
    else throw std::invalid_argument("--eliminate: qr or schur, not '" + how + "'");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const auto uw = static_cast<std::size_t>(W), ul = static_cast<std::size_t>(L);
    d.parameters = {{"features", L}, {"window", W}, {"eliminate", how}};
    d.input_shape = {states(uw), 2 * uw * ul};
    d.work_per_update = flops_per_step(uw, ul, e);

    return eaw::dispatch_format(d.format, [&]<typename T>() { return dispatch_space<T>(o, d, uw, ul, e, seed); });
} catch (const std::exception& e) {
    std::cerr << "eaw-msckf: " << e.what() << '\n' << usage;
    return 2;
}
