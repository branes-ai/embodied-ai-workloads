// eaw-eskf: one step of a 15-state error-state extended Kalman filter (ESKF)
// for an IMU with landmark measurements, the first phase 1 workload.
//
//   eaw-eskf --machine intel_core_i7_12700k --landmarks 8 --format f64 --space host
//            [--warmup 100] [--updates 1000 | --duration S] [--rate HZ]
//            [--seed 1] [--out result.json]
//
// One update is one IMU predict and one update with --landmarks k landmarks,
// each measured as its position in the body frame (3k measurement rows):
//
//   predict  nominal p, v, q, b_a, b_g integrated from the IMU sample;
//            P = F P F^T + Q                    (15 x 15)
//   update   S = H P H^T + R                    (3k x 3k), factored by Cholesky
//            K^T = S^-1 (P H^T)^T               (15 single right-hand-side solves)
//            dx = K y,  P = (I - K H) P (I - K H)^T + K R K^T   (Joseph form)
//            dx injected into the nominal state
//
// The error state is [dp, dv, dtheta, db_a, db_g] with the attitude error in
// the body frame (Sola, "Quaternion kinematics for the error-state Kalman
// filter", 2017, sections 5 and 6). It follows the predict and update of
// mp-dsp's ExtendedKalmanFilter (include/sw/dsp/estimation/ekf.hpp), with a
// Cholesky solve in place of inv(S) and the Joseph form for P.
//
// Spaces. host runs everything on the host (BLAS and LAPACK where linked). On a
// device backend MTL5 offers products, Cholesky and single right-hand-side
// solves, and no additions or transposes, so the device spaces are a hybrid:
// the products, the factorization and the solves run on the device, and the
// additions, transposes and Jacobians on the host. In device space each step
// copies what the host side needs; in shared space the host works on the same
// buffers. copy is not offered: device space already copies every operand the
// host touches.
//
// Where the factorization runs is MTL5's policy, measured as it is. Only a
// build with LAPACK linked sends Metal orders below
// metal::cholesky_gpu_min_order (6144), and Vulkan orders below
// vulkan::cholesky_gpu_min_order (never on the GPU by default, #1036/#1022),
// to the host. The device presets link no LAPACK, so there every backend
// factors S on its device, at every order.
//
// The trajectory is a periodic figure-eight with periodic attitude, so one
// period of IMU samples and measurements (2000 steps at 200 Hz) is generated
// before the timed loop and replayed: a run of any length sees a continuous
// trajectory.
//
// The precision is a fresh filter run in this format and space against the
// same filter on the host in a wider format, from the same inputs: the largest
// error of P relative to the reference's largest |P| entry, and the largest
// position difference, in metres. The reference is double for an f32 run and
// long double for an f64 run (f80 on x86; on AArch64 Linux a software f128,
// slow; on Apple silicon and MSVC the same as double, and labelled so). The
// check runs one period (2000 steps) up to 96 measurement rows, and fewer above,
// in proportion to the reference's O(m^3) work per step, never under 20 steps
// (reference_steps): a software f128 reference takes about 1 s a step at 384
// rows on a Jetson Orin Nano, and 8 s at 768.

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

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

#include "eskf.hpp"

namespace {

using namespace eaw::eskf_model;

constexpr const char* usage =
    "eaw-eskf --machine ID [--landmarks K] [--format f32|f64|f16|bf16] [--space host|device|shared]\n"
    "         [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

// ----------------------------------------------------------------------------
// The simulated world, in double: one period of the trajectory (eskf.hpp),
// generated before the timed loop and replayed.

struct world : scene {
    std::vector<sample> steps;  // STEPS samples; step i is at time (i + 1) DT
    std::vector<v3> truth;      // the true position after step i
};

world make_world(std::size_t k, std::uint64_t seed) {
    trajectory tr(k, seed);
    world W;
    static_cast<scene&>(W) = tr.world();
    W.steps.resize(STEPS);
    W.truth.resize(STEPS);
    for (std::size_t i = 0; i < STEPS; ++i) tr.next(W.steps[i], W.truth[i]);
    return W;
}

// ----------------------------------------------------------------------------
// A matrix or vector the filter uses, in the space S. op() is the operand the
// products, factorization and solves take; ref() is what the host side reads
// and writes. In host and shared space they are one container; in device space
// ref() is a host mirror, and push()/pull() copy it to and from the device.
// Shared space needs no barrier between them: MTL5's device operations are
// synchronous (interface/cuda.hpp, metal.hpp, vulkan.hpp: each returns after
// the device has finished), so the host reads finished results.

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

// The filter's policy in space S: its slots, and a throw when S is not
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
using filter = eaw::eskf_model::eskf<T, policy<S>>;

// The reference's format: double for f32 and the half formats, long double for f64.
using eaw::reference_t;

template <typename T>
const char* reference_format() {
    return std::is_same_v<reference_t<T>, double> ? "f64" : eaw::long_double_format();
}

template <typename T, eaw::space S>
eaw::precision error_of(const world& W, const std::string& format) {
    using R = reference_t<T>;
    filter<T, S> f(W);
    filter<R, eaw::space::host> ref(W);
    const std::size_t steps = reference_steps(3 * W.landmarks.size());
    double max_dp = 0.0, sq = 0.0;
    for (std::size_t i = 0; i < steps; ++i) {
        f.step(W.steps[i % STEPS]);
        ref.step(W.steps[i % STEPS]);
        const auto p = f.position();
        const auto pr = ref.position();
        for (int r = 0; r < 3; ++r) {
            max_dp = std::max(max_dp, static_cast<double>(std::fabs(static_cast<R>(p[r]) - pr[r])));
            const double e = static_cast<double>(p[r]) - W.truth[i][r];
            sq += e * e;
        }
    }
    // A filter that does not track the trajectory measures nothing: fail the run.
    const double rmse = std::sqrt(sq / static_cast<double>(steps));
    if (std::getenv("EAW_ESKF_DEBUG")) std::cerr << "eaw-eskf: position RMSE " << rmse << " m\n";
    if (!(rmse < TRACKING_LIMIT))
        throw std::runtime_error("the filter does not track the trajectory: position RMSE " +
                                 std::to_string(rmse) + " m");
    const auto P = f.covariance();
    const auto Pr = ref.covariance();
    R big = 0, err = 0;
    for (std::size_t i = 0; i < NX; ++i)
        for (std::size_t j = 0; j < NX; ++j) {
            big = std::max(big, std::fabs(Pr(i, j)));
            err = std::max(err, std::fabs(static_cast<R>(P(i, j)) - Pr(i, j)));
        }
    eaw::precision p{format, reference_format<T>(), max_dp,
                     static_cast<double>(big > 0 ? err / big : err),
                     "after " + std::to_string(steps) + " steps: max |P - P_ref| / max |P_ref|; abs: "
                     "max position difference over those steps, m"};
    return p;
}

template <typename T, eaw::space S>
int run_eskf(eaw::options& o, eaw::description d, std::size_t k, std::uint64_t seed) {
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    const world W = make_world(k, seed);
    const auto t = [&] {  // the timed filter is freed before the precision run builds two more
        filter<T, S> f(W);
        std::size_t i = 0;
        return eaw::run(sched, [&] { f.step(W.steps[i++ % STEPS]); });
    }();
    const auto p = error_of<T, S>(W, d.format);
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

template <typename T>
int dispatch_space(eaw::options& o, const eaw::description& d, std::size_t k, std::uint64_t seed) {
    if (d.where == eaw::space::host) return run_eskf<T, eaw::space::host>(o, d, k, seed);
    if (d.where == eaw::space::copy)
        throw std::invalid_argument("eskf has no copy space: device space already copies every operand "
                                    "the host side touches");
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if constexpr (eaw::device_computes<T>) {
        switch (d.where) {
        case eaw::space::device: return run_eskf<T, eaw::space::device>(o, d, k, seed);
        case eaw::space::shared: return run_eskf<T, eaw::space::shared>(o, d, k, seed);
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
    d.workload = "eskf";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    d.format = o.str("format", "f64");
    d.where = eaw::parse_space(o.str("space", "host"));
    const long long k = o.integer("landmarks", 8);
    if (k < 1 || k > 4096) throw std::invalid_argument("--landmarks must be 1 to 4096");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const auto uk = static_cast<std::size_t>(k);
    d.parameters = {{"landmarks", k}};
    d.input_shape = {NX, 3 * uk};
    d.work_per_update = flops_per_update(3 * uk);

    return eaw::dispatch_format(d.format, [&]<typename T>() { return dispatch_space<T>(o, d, uk, seed); });
} catch (const std::exception& e) {
    std::cerr << "eaw-eskf: " << e.what() << '\n' << usage;
    return 2;
}
