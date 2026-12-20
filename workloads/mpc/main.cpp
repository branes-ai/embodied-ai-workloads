// eaw-mpc: one step of a linear time-varying model predictive controller for a
// quadrotor, the phase 1 control workload.
//
//   eaw-mpc --machine intel_core_i7_12700k --horizon 20 [--method condensed|riccati]
//           [--format f64] [--space host]
//           [--warmup 100] [--updates 1000 | --duration S] [--rate HZ]
//           [--seed 1] [--out result.json]
//
// The model is a quadrotor's 12 states (position, velocity, roll, pitch and yaw,
// body rates) and 4 inputs (the collective thrust and three torques), linearized
// about a reference along the figure-eight of eaw-eskf: at each 10 ms stage the
// thrust, attitude and body rates that fly it (by differential flatness) give the
// stage's A_k (12 x 12) and B_k (12 x 4): the translational dynamics, the ZYX
// Euler-rate kinematics and the rigid body's gyroscopic term, linearized there,
// and discretized by the series of exp(A dt) to convergence. The
// controller steers the deviation from the reference, x, over a horizon of N
// stages, with no constraints:
//
//   minimize  sum_{k=0}^{N-1} (x_k^T Q x_k + u_k^T R u_k) + x_N^T Q_f x_N
//   subject to x_{k+1} = A_k x_k + B_k u_k,  x_0 given
//
// with Q_f the hover model's infinite-horizon cost (its Riccati fixed point), and
// applies u_0. One step is one control period: the solve, and the plant (the same
// linear model plus a random disturbance) moved on by 10 ms. --method picks the
// solve; both give the same u_0 in exact arithmetic:
//
//   condensed  the states eliminated: x = S_x x_0 + S_u U, with S_u (12N x 4N)
//              block lower triangular, built by one 12 x 12 by 12 x 4N product a
//              stage; W = Q^1/2 S_u; the Hessian H = W^T W + R (4N x 4N) factored
//              by Cholesky; the gradient g = W^T Q^1/2 S_x x_0; U = -H^-1 g by
//              one single right-hand-side solve.
//   riccati    the backward recursion from P_N = Q_f: per stage
//              H_uu = R + B^T P B (4 x 4), H_ux = B^T P A (4 x 12), H_uu factored
//              by Cholesky, K = -H_uu^-1 H_ux by 12 solves, and (above stage 0)
//              P = Q + A^T P A + H_ux^T K; then u_0 = K_0 x_0.
//
// condensed is one large problem: a gemm of order 4N by 12N and a Cholesky of
// order 4N, so its work grows as N^3. riccati is N small ones, linear in N.
//
// Spaces. As in eaw-eskf: on a device backend MTL5 offers products, Cholesky and
// single right-hand-side solves, and no additions or transposes, so the device
// spaces are a hybrid. The products, factorizations and solves run on the device;
// the stage models' copies, the transposes, the additions, the free response
// S_x x_0 and the plant on the host. copy is not offered.
//
// The precision is the closed loop in this format and space against the same
// closed loop on the host in a wider format (double for f32, long double for
// f64; on Apple silicon and MSVC long double is double, and the result's
// reference format says f64), from the same start: the largest difference of the applied inputs
// relative to the reference's largest input, and the largest position
// difference. It runs reference_steps(), one period (2000 steps) while the
// reference's work stays under 2 GFLOP, fewer above it, never under 5, and at
// most replay_cap(), about a minute of the timed run's steps. The other
// method also flies the first of those steps (as many as its own work allows), on
// the host in double, and a run fails if its
// inputs differ from the reference's by more than 1e-8 of the largest: that
// checks the two solves against each other. A run fails if the closed loop
// does not track the reference: a position RMSE of TRACKING_LIMIT or more.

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

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

#include "mpc.hpp"

namespace {

using namespace eaw::mpc_model;

constexpr const char* usage =
    "eaw-mpc --machine ID [--horizon N] [--method condensed|riccati]\n"
    "        [--format f32|f64|f16|bf16] [--space host|device|shared]\n"
    "        [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

// ----------------------------------------------------------------------------
// The world, in double: the stage models along the reference, the disturbances,
// the start, and the terminal cost.

struct world {
    std::vector<mx> A;     // PERIOD: stage k's model, x_{k+1} = A_k x_k + B_k u_k
    std::vector<bx> B;
    std::vector<sx> w;     // PERIOD: the disturbance added after stage k
    std::vector<sx> ref;   // PERIOD: the reference state at stage k (position in 0..2)
    sx x0{};               // the start's deviation from the reference: none
    mx Qf{};               // the terminal cost
};

world make_world(std::uint64_t seed) {
    world Wd;
    Wd.A.resize(PERIOD);
    Wd.B.resize(PERIOD);
    Wd.ref.resize(PERIOD);
    for (std::size_t k = 0; k < PERIOD; ++k) stage_at(k, Wd.A[k], Wd.B[k], Wd.ref[k]);
    disturbances dist(seed);
    for (std::size_t k = 0; k < PERIOD; ++k) Wd.w.push_back(dist.next());
    Wd.x0 = {};   // on the reference: the disturbance moves it off
    bool converged = false;
    Wd.Qf = terminal_cost(converged);
    if (!converged) throw std::logic_error("the hover model's Riccati recursion does not converge");
    return Wd;
}

// The plant: stage k's model, the input, and the disturbance, in double.
sx plant(const world& Wd, std::size_t k, const sx& x, const std::array<double, NU>& u) {
    return eaw::mpc_model::plant(Wd.A[k % PERIOD], Wd.B[k % PERIOD], Wd.w[k % PERIOD], x, u);
}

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

// The stage models of one period in T, from the world: a step copies its
// horizon's from here.
template <typename T>
struct stage_table {
    using M = mtl::mat::dense2D<T>;
    const world& Wd;
    std::vector<M> Ak, Atk, Bk, Btk;

    explicit stage_table(const world& W) : Wd(W) {
        for (std::size_t k = 0; k < PERIOD; ++k) {
            M A(NX, NX), At(NX, NX), B(NX, NU), Bt(NU, NX);
            eaw::mpc_model::stage_in(W.A[k], W.B[k], A, At, B, Bt);
            Ak.push_back(std::move(A));
            Atk.push_back(std::move(At));
            Bk.push_back(std::move(B));
            Btk.push_back(std::move(Bt));
        }
    }
    const M& A(std::size_t k) const { return Ak[k % PERIOD]; }
    const M& At(std::size_t k) const { return Atk[k % PERIOD]; }
    const M& B(std::size_t k) const { return Bk[k % PERIOD]; }
    const M& Bt(std::size_t k) const { return Btk[k % PERIOD]; }
    const mx& Qf() const { return Wd.Qf; }
};

// The controller's policy in space S: its slots, and a throw on a failure.
template <eaw::space S>
struct policy {
    template <typename C>
    using slot = ::slot<S, C>;
    [[noreturn]] static void fail(const char* what, int info) {
        if (info == 0) throw std::logic_error(what);
        throw std::runtime_error(std::string(what) + " (pivot " + std::to_string(info) + ")");
    }
};

// The controller in T and space S, with its own table of the world's stages.
template <typename T, eaw::space S>
class controller {
public:
    controller(const world& Wd, method m, std::size_t horizon) : table_(Wd), c_(table_, m, horizon) {}
    std::array<double, NU> solve(std::size_t k, const std::array<double, NX>& x) { return c_.solve(k, x); }

private:
    stage_table<T> table_;
    eaw::mpc_model::mpc<T, policy<S>, stage_table<T>> c_;
};

// The reference's format: double for f32 and the half formats, long double for f64.
using eaw::reference_t;

template <typename T>
const char* reference_format() {
    return std::is_same_v<reference_t<T>, double> ? "f64" : eaw::long_double_format();
}

struct closed_loop {
    std::vector<std::array<double, NU>> u;
    std::vector<sx> x;   // the deviation after each step
};

template <typename T, eaw::space S>
closed_loop fly(const world& Wd, method m, std::size_t N, std::size_t steps) {
    controller<T, S> c(Wd, m, N);
    closed_loop out;
    sx x = Wd.x0;
    for (std::size_t k = 0; k < steps; ++k) {
        const auto u = c.solve(k, x);
        x = plant(Wd, k, x, u);
        out.u.push_back(u);
        out.x.push_back(x);
    }
    return out;
}

template <typename T, eaw::space S>
eaw::precision error_of(const world& Wd, method m, std::size_t N, const std::string& format,
                        double step_ms) {
    using R = reference_t<T>;
    const method other = m == method::condensed ? method::riccati : method::condensed;
    const std::size_t steps = std::min(reference_steps(flops_per_step(N, m)), replay_cap(step_ms));
    const closed_loop run = fly<T, S>(Wd, m, N, steps);
    double sq = 0;
    for (const auto& x : run.x) {
        for (std::size_t i = 0; i < 3; ++i) sq += x[i] * x[i];
        for (double v : x)
            if (!std::isfinite(v)) throw std::runtime_error("the closed loop is not finite");
    }
    const double rmse = std::sqrt(sq / static_cast<double>(steps));
    if (!(rmse < TRACKING_LIMIT))
        throw std::runtime_error("the closed loop does not track the reference: position RMSE " +
                                 std::to_string(rmse) + " m");
    const closed_loop ref = fly<R, eaw::space::host>(Wd, m, N, steps);
    // The other method's steps by its own budget: condensed costs N^3 a step.
    const std::size_t cross = std::min(steps, reference_steps(flops_per_step(N, other)));
    const closed_loop alt = fly<double, eaw::space::host>(Wd, other, N, cross);
    double big = 0, err = 0, dis = 0, dp = 0;
    for (std::size_t k = 0; k < steps; ++k) {
        for (std::size_t j = 0; j < NU; ++j) {
            big = std::max(big, std::fabs(ref.u[k][j]));
            err = std::max(err, std::fabs(run.u[k][j] - ref.u[k][j]));
            if (k < cross) dis = std::max(dis, std::fabs(alt.u[k][j] - ref.u[k][j]));
        }
        for (std::size_t i = 0; i < 3; ++i) dp = std::max(dp, std::fabs(run.x[k][i] - ref.x[k][i]));
    }
    if (!(dis <= 1e-8 * big))
        throw std::logic_error("condensed and riccati disagree: max |du| / max |u| = " +
                               std::to_string(dis / big));
    return eaw::precision{format, reference_format<T>(), dp, big > 0 ? err / big : err,
                          "over " + std::to_string(steps) + " steps of the closed loop: max |u - u_ref| / "
                          "max |u_ref|; abs: max position difference, m"};
}

template <typename T, eaw::space S>
int run_mpc(eaw::options& o, eaw::description d, std::size_t N, method m, std::uint64_t seed) {
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    const world Wd = make_world(seed);
    const auto t = [&] {
        controller<T, S> c(Wd, m, N);
        std::size_t k = 0;
        sx x = Wd.x0;
        return eaw::run(sched, [&] {
            x = plant(Wd, k, x, c.solve(k, x));
            ++k;
        });
    }();
    double sum = 0;
    for (double v : t.ms) sum += v;
    const auto p = error_of<T, S>(Wd, m, N, d.format, sum / static_cast<double>(t.ms.size()));
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

template <typename T>
int dispatch_space(eaw::options& o, const eaw::description& d, std::size_t N, method m, std::uint64_t seed) {
    if (d.where == eaw::space::host) return run_mpc<T, eaw::space::host>(o, d, N, m, seed);
    if (d.where == eaw::space::copy)
        throw std::invalid_argument("mpc has no copy space: device space already copies every operand "
                                    "the host side touches");
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if constexpr (eaw::device_computes<T>) {
        switch (d.where) {
        case eaw::space::device: return run_mpc<T, eaw::space::device>(o, d, N, m, seed);
        case eaw::space::shared: return run_mpc<T, eaw::space::shared>(o, d, N, m, seed);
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
    d.workload = "mpc";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    d.format = o.str("format", "f64");
    d.where = eaw::parse_space(o.str("space", "host"));
    const long long N = o.integer("horizon", 20);
    if (N < 1 || N > 500) throw std::invalid_argument("--horizon must be 1 to 500");
    const std::string how = o.str("method", "condensed");
    method m;
    if (how == "condensed") m = method::condensed;
    else if (how == "riccati") m = method::riccati;
    else throw std::invalid_argument("--method: condensed or riccati, not '" + how + "'");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const auto un = static_cast<std::size_t>(N);
    d.parameters = {{"horizon", N}, {"method", how}};
    d.input_shape = {NU * un, NX * un};
    d.work_per_update = flops_per_step(un, m);

    return eaw::dispatch_format(d.format, [&]<typename T>() { return dispatch_space<T>(o, d, un, m, seed); });
} catch (const std::exception& e) {
    std::cerr << "eaw-mpc: " << e.what() << '\n' << usage;
    return 2;
}
