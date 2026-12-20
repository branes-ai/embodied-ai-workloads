// eaw-mtt: one frame of a multi-target tracker, the ISR pipeline's tracking stage
// (issue 47): N constant-velocity Kalman filters, Mahalanobis gating of every
// track against every detection, and greedy nearest-neighbour association.
//
//   eaw-mtt --machine intel_core_i7_12700k --targets 32 --batch loop --format f64
//           --space host [--warmup 100] [--updates 1000 | --duration S] [--rate HZ]
//           [--seed 1] [--out result.json]
//
// Each target is a 6-state constant-velocity filter in the world frame,
// x = [p, v], measured as a geolocated position (3 rows) with noise SIGMA_Z.
// One update is one frame at 20 Hz:
//
//   predict    x = F x;  P = F P F^T + Q                            every track
//   innovation S = H P H^T + R (3 x 3), and its inverse A = S^-1     every track
//   gating     d2 = (z - H x)^T A (z - H x) for every track and every detection
//   associate  the gated pairs (d2 < GATE) by increasing d2, each track and each
//              detection used once (greedy global nearest neighbour), on the host
//   update     K = P H^T A;  x += K (z - H x);
//              P = (I - K H) P (I - K H)^T + K R K^T  (Joseph form)  each assigned track
//
// Each frame has a fixed number of detections, M = round(PD N) targets (a random
// subset, the rest missed) plus ceil(N / 4) clutter points, shuffled. The
// targets fly circles of different radii and centres in one common period, at
// a constant density: the area's side grows with sqrt(N), so the association is
// as hard at every N and only the work grows. The tracks start on the targets
// (from noisy truth) and are neither created nor deleted.
//
// --batch says how the N filters run:
//   loop     one small filter per track, as tracker code is usually written:
//            per track, two products for the predict, two for H P H^T, a 3 x 3
//            Cholesky and three solves for A, and one product A Y for its gating
//            against all M detections (Y = Z - h 1^T, 3 x M).
//   stacked  the parts where every track shares the model are a few large
//            products: the predict as P_v F^T, a block transpose on the host,
//            and (F P_i) F^T over the vertical stack of covariances (6N x 6);
//            H P H^T the same way (6N x 3, then 3N x 6); and the gating as one
//            product, N x 12 by 12 x M, from d2 = z^T A z - 2 (A h)^T z + h^T A h:
//            the rows [vec(A_i), -2 A_i h_i] by the columns [vec(z z^T); z]. The
//            3 x 3 inverses run on the host, since MTL5 has no batched
//            factorization. The coordinates are centred on the area, so the
//            expansion's terms stay within about 10^6 of d2's scale: in f32 its
//            rounding moves d2 by about 0.1, against a gate of 16.3.
//   Both modes update each assigned track with its own small products: a
//   batched gemm in MTL5 (the plan's first device prerequisite) would stack
//   those too.
//
// Spaces. host runs everything on the host. On a device backend MTL5 offers
// products, Cholesky and single right-hand-side solves, so the device spaces
// are a hybrid: those run on the device, and the additions, transposes, the
// inverses of stacked mode and the association on the host. device space copies
// what the host side needs each step; shared space works on the same buffers.
//
// X counts the device-capable work that ran: the products, and in loop mode the
// Cholesky factorizations and solves. The update runs for the tracks a frame
// assigns, so the work per update is the count over the run's frames divided by
// them, set after the run.
//
// The precision is a fresh tracker in this format and space against the same
// tracker on the host in a wider format, from the same inputs: the largest
// position difference, in metres, and the largest covariance error relative to
// the reference's largest entry. A different association in the two formats
// shows as a position difference of about a metre or more. The check runs one
// period (1000 frames) up to 64 targets, and fewer above in proportion to the
// reference's O(N^2) gating, never under 20 frames (reference_frames). The run
// fails if the tracks do not follow the targets: more than LOST_FRACTION of its
// track-frames off their targets (a position error over OFF_TARGET), or more than
// that fraction of the tracks off target at the timed run's last frame. A track
// that loses its target is never deleted or restarted, so it coasts away; an RMSE
// would fail a 1024-target run for two such tracks of 1024.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

#include "mtt.hpp"

namespace {

using namespace eaw::mtt_model;

constexpr const char* usage =
    "eaw-mtt --machine ID [--targets N] [--batch loop|stacked] [--format f32|f64|f16|bf16]\n"
    "        [--space host|device|shared] [--warmup W] [--updates U | --duration S] [--rate HZ]\n"
    "        [--seed K] [--out FILE]\n";

// ----------------------------------------------------------------------------
// The simulated world, in double: one period of the targets (mtt.hpp),
// generated before the timed loop and replayed.

struct world : scene {
    std::vector<std::vector<v3>> z;           // per frame: m detections
    std::vector<std::vector<v3>> truth;       // per frame: each target's position
};

world make_world(std::size_t n, std::uint64_t seed) {
    targets tg(n, seed);
    world W;
    static_cast<scene&>(W) = tg.world();
    W.z.resize(FRAMES);
    W.truth.resize(FRAMES);
    for (std::size_t f = 0; f < FRAMES; ++f) tg.next(W.z[f], W.truth[f]);
    return W;
}

// ----------------------------------------------------------------------------
// A matrix or vector in the space S, as in eaw-eskf: op() is the operand the
// device operations take, ref() what the host reads and writes; in device space
// ref() is a host mirror that push() and pull() copy. MTL5's device operations are
// synchronous, so shared space needs no barrier.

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

// The tracker's policy in space S: its slots, and a throw when S is not
// positive definite.
template <eaw::space S>
struct policy {
    template <typename C>
    using slot = ::slot<S, C>;
    [[noreturn]] static void not_positive_definite(int info) {
        throw std::runtime_error("S is not positive definite (pivot " + std::to_string(info) + ")");
    }
};

template <typename T, eaw::space S>
using filter_bank = eaw::mtt_model::tracker<T, policy<S>>;

// The reference's format: double for f32 and the half formats, long double for f64.
using eaw::reference_t;

template <typename T>
const char* reference_format() {
    return std::is_same_v<reference_t<T>, double> ? "f64" : eaw::long_double_format();
}

template <typename T, eaw::space S>
eaw::precision error_of(const world& W, batching b, const std::string& format) {
    using R = reference_t<T>;
    filter_bank<T, S> f(W, b);
    filter_bank<R, eaw::space::host> ref(W, b);
    const std::size_t frames = reference_frames(W.n);
    double max_dp = 0.0, sq = 0.0;
    std::size_t differ = 0, off = 0;
    for (std::size_t k = 0; k < frames; ++k) {
        f.step(W.z[k % FRAMES]);
        ref.step(W.z[k % FRAMES]);
        for (std::size_t i = 0; i < W.n; ++i) {
            const auto p = f.position(i);
            const auto pr = ref.position(i);
            for (int r = 0; r < 3; ++r)
                max_dp = std::max(max_dp, static_cast<double>(std::fabs(static_cast<R>(p[r]) - pr[r])));
            if (f.assignment()[i] != ref.assignment()[i]) ++differ;
        }
        off += off_target(f, W.truth[k], sq);
    }
    const double rmse = std::sqrt(sq / static_cast<double>(frames * W.n));
    if (std::getenv("EAW_MTT_DEBUG"))
        std::cerr << "eaw-mtt: position RMSE " << rmse << " m; " << off << " of " << frames * W.n
                  << " track-frames off target; " << differ
                  << " associated differently from the reference\n";
    if (too_many_lost(off, frames * W.n))
        throw std::runtime_error("the tracks do not follow the targets: " + std::to_string(off) + " of " +
                                 std::to_string(frames * W.n) + " track-frames off target");
    R big = 0, err = 0;
    for (std::size_t i = 0; i < W.n; ++i) {
        const auto P = f.covariance(i);
        const auto Pr = ref.covariance(i);
        for (std::size_t r = 0; r < NX; ++r)
            for (std::size_t c = 0; c < NX; ++c) {
                if (!std::isfinite(static_cast<double>(P(r, c))) || !std::isfinite(static_cast<double>(Pr(r, c))))
                    throw std::runtime_error("a covariance is not finite after " + std::to_string(frames) + " frames");
                big = std::max(big, std::fabs(Pr(r, c)));
                err = std::max(err, std::fabs(static_cast<R>(P(r, c)) - Pr(r, c)));
            }
    }
    return eaw::precision{format, reference_format<T>(), max_dp,
                          static_cast<double>(big > 0 ? err / big : err),
                          "after " + std::to_string(frames) + " frames: max |P - P_ref| / max |P_ref| over "
                          "the tracks; abs: max position difference over those frames, m (" +
                              std::to_string(differ) + " of " + std::to_string(frames * W.n) +
                              " track-frames associated differently)"};
}

template <typename T, eaw::space S>
int run_mtt(eaw::options& o, eaw::description d, std::size_t n, batching b, std::uint64_t seed) {
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    const world W = make_world(n, seed);
    double work = 0.0;
    const auto t = [&] {  // the timed tracker is freed before the precision run builds two more
        filter_bank<T, S> f(W, b);
        std::size_t k = 0;
        double warm_flops = 0.0;  // the counter when the timed frames start
        const auto warm = static_cast<std::size_t>(sched.warmup);
        auto timing = eaw::run(sched, [&] {
            if (k == warm) warm_flops = f.flops();
            f.step(W.z[k++ % FRAMES]);
        });
        work = (f.flops() - warm_flops) / static_cast<double>(k - warm);  // the timed frames' mean
        // The timed tracker too must still follow the targets, at its last frame.
        double sq = 0.0;
        const std::size_t off = off_target(f, W.truth[(k - 1) % FRAMES], sq);
        if (std::getenv("EAW_MTT_DEBUG"))
            std::cerr << "eaw-mtt: " << off << " of " << n << " tracks off target after " << k << " frames\n";
        if (too_many_lost(off, n))
            throw std::runtime_error("the timed tracks do not follow the targets: " + std::to_string(off) + " of " +
                                     std::to_string(n) + " off target at frame " + std::to_string(k));
        return timing;
    }();
    d.work_per_update = work;
    const auto p = error_of<T, S>(W, b, d.format);
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

template <typename T>
int dispatch_space(eaw::options& o, const eaw::description& d, std::size_t n, batching b, std::uint64_t seed) {
    if (d.where == eaw::space::host) return run_mtt<T, eaw::space::host>(o, d, n, b, seed);
    if (d.where == eaw::space::copy)
        throw std::invalid_argument("mtt has no copy space: device space already copies every operand "
                                    "the host side touches");
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if constexpr (eaw::device_computes<T>) {
        switch (d.where) {
        case eaw::space::device: return run_mtt<T, eaw::space::device>(o, d, n, b, seed);
        case eaw::space::shared: return run_mtt<T, eaw::space::shared>(o, d, n, b, seed);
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
    d.workload = "mtt";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    d.format = o.str("format", "f64");
    d.where = eaw::parse_space(o.str("space", "host"));
    const long long n = o.integer("targets", 32);
    if (n < 1 || n > 4096) throw std::invalid_argument("--targets must be 1 to 4096");
    const std::string how = o.str("batch", "loop");
    batching b;
    if (how == "loop") b = batching::loop;
    else if (how == "stacked") b = batching::stacked;
    else throw std::invalid_argument("--batch: loop or stacked, not '" + how + "'");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const auto un = static_cast<std::size_t>(n);
    d.parameters = {{"targets", n}, {"batch", how}};
    d.input_shape = {NX * un, detections(un)};

    return eaw::dispatch_format(d.format, [&]<typename T>() { return dispatch_space<T>(o, d, un, b, seed); });
} catch (const std::exception& e) {
    std::cerr << "eaw-mtt: " << e.what() << '\n' << usage;
    return 2;
}
