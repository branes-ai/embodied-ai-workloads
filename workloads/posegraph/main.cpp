// eaw-posegraph: one Gauss-Newton step of a 6-DoF pose graph, the sparse workload
// (phase 5 of the workload-suite plan, issue 8): a SLAM back end's solve.
//
//   eaw-posegraph --machine intel_core_i7_12700k --poses 5000
//                 [--factor supernodal|simplicial|cholmod] [--format f64]
//                 [--warmup 3] [--updates 20 | --duration S] [--seed 1] [--out result.json]
//
// The graph, the step and the factorizations are posegraph.hpp's. One timed update
// is one step from the odometry's start estimate: the linearization of every edge,
// the assembly of H and b into H's fixed pattern, the numeric factorization, the
// solve and the retraction. The AMD ordering and the symbolic analysis are made
// once, before the warm-up, as a back end does for a graph whose edges do not
// change between its steps. The host only: MTL5 has no sparse factorization on a
// device. cholmod needs the blas build with MTL5_WITH_SUITESPARSE_CHOLMOD (CHOLMOD
// runs on the BLAS, and that build's result records it and its threads), in f64.
//
// The precision is the timed update's: one step's solution (the update of every
// pose, translations in m and rotations in rad) in this format and factorization
// against the same step on the host in a wider format (double for f32, long double
// for f64; on Apple silicon long double is double, and the result's reference
// format says f64) with MTL5's supernodal factorization, both from the odometry's
// estimate: the largest difference relative to the largest entry, and the largest
// difference of a translation, in m. A run fails if CONVERGENCE_STEPS steps in its
// own format do not converge: a cost per edge of CONVERGED_COST or more (a
// converged estimate's is 6 (1 - (N - 1) / E), the residuals' degrees of freedom
// less the unknowns', 2 to 3 here). A simplicial or cholmod run also takes the
// first step in double with its own factorization and with MTL5's supernodal one,
// and fails if their solutions differ by more than 1e-8 of the largest entry: that
// checks the factorizations against each other, once a size.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

#include "posegraph.hpp"

#if defined(MTL5_HAS_CHOLMOD)
#include <cholmod.h>
#endif

namespace {

using namespace eaw::posegraph_model;

constexpr const char* usage =
    "eaw-posegraph --machine ID [--poses N] [--factor supernodal|simplicial|cholmod]\n"
    "              [--format f64|f32] [--warmup W] [--updates U | --duration S] [--seed K] [--out FILE]\n";

constexpr double CONVERGED_COST = 20.0;     // per edge
constexpr std::size_t CONVERGENCE_STEPS = 3;

struct policy {
    [[noreturn]] static void fail(const char* what) { throw std::runtime_error(what); }
};

template <typename T, factor F>
struct solver_of;
template <typename T>
struct solver_of<T, factor::supernodal> { using type = supernodal_solver<T, policy>; };
template <typename T>
struct solver_of<T, factor::simplicial> { using type = simplicial_solver<T, policy>; };
#if defined(MTL5_HAS_CHOLMOD)
template <typename T>
struct solver_of<T, factor::cholmod> { using type = cholmod_solver<T, policy>; };
#endif

template <typename T, factor F>
using solver_t = gauss_newton<T, typename solver_of<T, F>::type>;

using eaw::reference_t;

template <typename T>
const char* reference_format() {
    return std::is_same_v<reference_t<T>, double> ? "f64" : eaw::long_double_format();
}

std::string per_edge(double c) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.4g", c);
    return buf;
}

/// The first step's solution with the factorization F, in double, against the
/// supernodal one's: within 1e-8 of its largest entry, or the run fails.
template <factor F>
void agree(const world& W, const pattern& P, const ordering& O, const mtl::vec::dense_vector<double>& ref, const char* name) {
    solver_t<double, F> a(W, P, O);
    poses<double> X = start_in<double>(W);
    a.step(X);
    const auto& x = a.last_solution();
    double big = 0, dis = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        big = std::max(big, std::fabs(ref[i]));
        dis = std::max(dis, std::fabs(x[i] - ref[i]));
    }
    if (!(dis <= 1e-8 * big))
        throw std::logic_error(std::string("the supernodal and ") + name +
                               " factorizations disagree: max |dx| / max |x| = " + std::to_string(dis / big));
}

template <typename T, factor F>
eaw::precision error_of(const world& W, const pattern& P, const ordering& O, const std::string& format) {
    using R = reference_t<T>;
    const double edges = static_cast<double>(W.edges.size());

    // The run's own format converges; its first step's solution is the one measured.
    double c0 = 0, c1 = 0;
    std::vector<double> x;
    {
        solver_t<T, F> gn(W, P, O);
        poses<T> X = start_in<T>(W);
        for (std::size_t k = 0; k < CONVERGENCE_STEPS; ++k) {
            const double c = gn.step(X);
            if (k == 0) {
                c0 = c;
                for (std::size_t i = 0; i < gn.last_solution().size(); ++i)
                    x.push_back(static_cast<double>(gn.last_solution()[i]));
            }
        }
        c1 = gn.cost(X);
    }
    if (!(c1 < CONVERGED_COST * edges))
        throw std::runtime_error("the estimate does not converge: cost per edge " + per_edge(c0 / edges) + " to " +
                                 per_edge(c1 / edges) + " after " + std::to_string(CONVERGENCE_STEPS) + " steps");

    // The same first step in the reference's format.
    solver_t<R, factor::supernodal> ref(W, P, O);
    {
        poses<R> X = start_in<R>(W);
        ref.step(X);
    }
    const auto& xr = ref.last_solution();
    double big = 0, err = 0, dt = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double r = static_cast<double>(xr[i]), d = std::fabs(x[i] - r);
        big = std::max(big, std::fabs(r));
        err = std::max(err, d);
        if (i % 6 < 3) dt = std::max(dt, d);
    }

    // A simplicial or cholmod run checks its factorization against MTL5's supernodal
    // one: one step in double. (A supernodal run's partner is the simplicial run of
    // the same size, so the slower simplicial step runs once a size, not every run.)
    if constexpr (F != factor::supernodal) {
        solver_t<double, factor::supernodal> s(W, P, O);
        poses<double> Xs = start_in<double>(W);
        s.step(Xs);
        agree<F>(W, P, O, s.last_solution(), to_string(F));
    }

    return eaw::precision{format, reference_format<T>(), dt, big > 0 ? err / big : err,
                          "one Gauss-Newton step from the odometry's estimate: max |dx - dx_ref| / max |dx_ref| over "
                          "every pose's update; abs: max difference of a translation's update, m (the cost per edge "
                          "goes from " + per_edge(c0 / edges) + " to " + per_edge(c1 / edges) + " in " +
                          std::to_string(CONVERGENCE_STEPS) + " steps)"};
}

template <typename T, factor F>
int run_posegraph(eaw::options& o, eaw::description d, const world& W, const pattern& P, const ordering& O) {
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    const auto t = [&] {
        solver_t<T, F> gn(W, P, O);   // the ordering and the symbolic analysis
        const poses<T> X0 = start_in<T>(W);
        poses<T> X = X0;
        return eaw::run(sched, [&] {
            X = X0;
            gn.step(X);
        });
    }();
    const auto p = error_of<T, F>(W, P, O, d.format);
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

template <typename T>
int dispatch_factor(eaw::options& o, const eaw::description& d, const world& W, const pattern& P,
                    const ordering& O, factor f) {
    switch (f) {
    case factor::supernodal: return run_posegraph<T, factor::supernodal>(o, d, W, P, O);
    case factor::simplicial: return run_posegraph<T, factor::simplicial>(o, d, W, P, O);
    case factor::cholmod:
#if defined(MTL5_HAS_CHOLMOD) && defined(MTL5_HAS_BLAS)
        if constexpr (std::is_same_v<T, double>) return run_posegraph<T, factor::cholmod>(o, d, W, P, O);
        throw std::invalid_argument("--factor cholmod computes in f64 only");
#elif defined(MTL5_HAS_CHOLMOD)
        throw std::invalid_argument("--factor cholmod needs the blas build: CHOLMOD runs on the BLAS, and only that "
                                    "build's result records the BLAS and its threads");
#else
        throw std::invalid_argument("--factor cholmod needs a build with MTL5_WITH_SUITESPARSE_CHOLMOD=ON");
#endif
    }
    throw std::logic_error("unknown factorization");
}

}  // namespace

int main(int argc, char** argv) try {
    eaw::options o(argc, argv);
    if (o.help()) {
        std::cout << usage;
        return 0;
    }
    eaw::description d;
    d.workload = "posegraph";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    d.format = o.str("format", "f64");
    if (d.format != "f64" && d.format != "f32")
        throw std::invalid_argument("--format: posegraph runs in f64 or f32, not '" + d.format + "'");
    d.where = eaw::parse_space(o.str("space", "host"));
    if (d.where != eaw::space::host)
        throw std::invalid_argument("posegraph runs on the host only: MTL5 has no sparse factorization on a device");
    const long long N = o.integer("poses", 1000);
    if (N < 2 || N > 1000000) throw std::invalid_argument("--poses must be 2 to 1000000");
    const std::string how = o.str("factor", "supernodal");
    factor f;
    if (how == "supernodal") f = factor::supernodal;
    else if (how == "simplicial") f = factor::simplicial;
    else if (how == "cholmod") f = factor::cholmod;
    else throw std::invalid_argument("--factor: supernodal, simplicial or cholmod, not '" + how + "'");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));

    const world W = make_world(static_cast<std::size_t>(N), seed);
    const pattern P(W);
    const ordering O = order(P);
    d.parameters = {{"poses", N}, {"factor", how}};
    d.input_shape = {P.unknowns(), P.unknowns()};
    d.work_per_update = O.flops;
#if defined(MTL5_HAS_CHOLMOD)
    if (f == factor::cholmod)
        d.dependencies = {{"cholmod", std::to_string(CHOLMOD_MAIN_VERSION) + "." + std::to_string(CHOLMOD_SUB_VERSION) +
                                          "." + std::to_string(CHOLMOD_SUBSUB_VERSION)}};
#endif
    d.notes = std::to_string(P.unknowns()) + " unknowns, " + std::to_string(W.edges.size()) + " edges (" +
              std::to_string(W.closures) + " loop closures), nnz(H) " + std::to_string(P.nnz()) + ", nnz(L) " +
              std::to_string(O.nnz_L) + " at " + O.name + "'s ordering (less work than the other of AMD and nested "
              "dissection)" +
              (f == factor::cholmod ? "; CHOLMOD orders it itself, and the work is counted at " + O.name + "'s"
                                    : std::string()) +
              "; the ordering and the symbolic analysis once, before the timed steps";

    if (d.format == "f32") return dispatch_factor<float>(o, d, W, P, O, f);
    return dispatch_factor<double>(o, d, W, P, O, f);
} catch (const std::exception& e) {
    std::cerr << "eaw-posegraph: " << e.what() << '\n' << usage;
    return 2;
}
