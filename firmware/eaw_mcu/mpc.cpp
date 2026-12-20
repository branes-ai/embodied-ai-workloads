// eaw_mcu mpc: one step of eaw-mpc's quadrotor MPC (workloads/mpc/mpc.hpp, the
// same controller on the same inputs): the solve over a horizon of N stages,
// condensed or riccati, and the plant moved on by one stage.
//
// The host holds one period of stage models (2000, in double and in T: about
// 6 MB) and of disturbances; the MCU holds a ring of the horizon's stage models
// in double and makes each step's new one, and its disturbance, before the step,
// outside its timing. The controller reads a stage in T when it uses it: the
// conversion from double is in the step, where the host copies one it converted
// ahead (a copy either way, of 384 numbers a stage).
//
// The precision is the host's, flown in lockstep on one stream of stages and
// disturbances: the f32 closed loop against one in double, and the other method
// in double against that over its own step budget (a run fails if they differ
// by more than 1e-8 of the largest input). f64 has no wider reference here, and
// a reference that does not fit in RAM (condensed in double from N = 20) is
// reported as none, with why.
#include "workloads.hpp"

#include <mpc/mpc.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace eaw_mcu {
namespace {

namespace mm = eaw::mpc_model;
using mm::NU;
using mm::NX;
using mm::PERIOD;

struct policy {
    template <typename C>
    using slot = mm::host_slot<C>;
    static void fail(const char* what, int info) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "mpc: %s (pivot %d)", what, info);
        eaw_mcu::fail(buf);
    }
};

/// The terminal cost, once per boot: a Riccati recursion to its fixed point in
/// software double takes seconds on the M33.
const mm::mx& terminal_cost() {
    static mm::mx Qf;
    static bool done = false;
    if (!done) {
        bool converged = false;
        Qf = mm::terminal_cost(converged);
        if (!converged) fail("mpc: the hover model's Riccati recursion does not converge");
        done = true;
    }
    return Qf;
}

/// The stream every controller of a run reads: the ring of stage models for
/// stages k .. k + N - 1, and stage k's disturbance. advance() moves it on.
struct stream {
    std::size_t N;
    std::vector<mm::mx> A;
    std::vector<mm::bx> B;
    mm::sx w{};
    mm::disturbances dist{1};
    std::size_t k = 0;      // the current stage
    std::size_t next = 0;   // the next stage model to make

    explicit stream(std::size_t horizon) : N(horizon), A(horizon), B(horizon) {}

    void make(std::size_t stage) {
        mm::sx r;
        mm::stage_at(stage % PERIOD, A[stage % N], B[stage % N], r);
    }
    /// Before stage k's step: stages k .. k + N - 1 made, and k's disturbance drawn.
    void prepare() {
        while (next < k + N) make(next++);
        if (k % PERIOD == 0 && k > 0) dist.restart();
        w = dist.next();
    }
    const mm::mx& Ad(std::size_t s) const { return A[s % N]; }
    const mm::bx& Bd(std::size_t s) const { return B[s % N]; }
};

/// One controller's view of the stream, in T: stage s converted when asked.
template <typename T>
struct stages {
    using M = mtl::mat::dense2D<T>;
    const stream& st;
    mutable M a{NX, NX}, at{NX, NX}, b{NX, NU}, bt{NU, NX};
    mutable std::size_t have = static_cast<std::size_t>(-1);

    explicit stages(const stream& s) : st(s) {}
    void load(std::size_t s) const {
        if (s != have) {
            mm::stage_in(st.Ad(s), st.Bd(s), a, at, b, bt);
            have = s;
        }
    }
    const M& A(std::size_t s) const { load(s); return a; }
    const M& At(std::size_t s) const { load(s); return at; }
    const M& B(std::size_t s) const { load(s); return b; }
    const M& Bt(std::size_t s) const { load(s); return bt; }
    const mm::mx& Qf() const { return terminal_cost(); }
};

template <typename T>
using controller = mm::mpc<T, policy, stages<T>>;

/// A controller and its closed loop on the stream.
template <typename T>
struct loop {
    stages<T> view;
    controller<T> c;
    mm::sx x{};
    std::array<double, NU> u{};
    loop(const stream& s, mm::method m, std::size_t N) : view(s), c(view, m, N) {}
    void step(const stream& s) {
        u = c.solve(s.k, x);
        x = mm::plant(s.Ad(s.k), s.Bd(s.k), s.w, x, u);
    }
};

/// The bytes of one controller in a T of `size` bytes (its slots), roughly.
std::size_t controller_bytes(mm::method m, std::size_t N, std::size_t size) {
    std::size_t n = 17 * NX * NX + 8 * NX;   // the riccati slots and the stage view
    if (m == mm::method::condensed) {
        const std::size_t c = NU * N, r = NX * N;
        n += 2 * NX * c + 2 * r * c + c * c + r + 2 * c;
    }
    return n * size + 512;
}

std::size_t stream_bytes(std::size_t N) { return N * (sizeof(mm::mx) + sizeof(mm::bx)) + 256; }

bool fits(std::size_t bytes) {
    void* p = std::malloc(bytes + 8192);
    if (!p) return false;
    std::free(p);
    return true;
}

template <typename T>
void run_mpc(const char* format, std::size_t N, mm::method m, const schedule& sched, samples& s) {
    const char* how = m == mm::method::condensed ? "condensed" : "riccati";
    char params[64];
    std::snprintf(params, sizeof params, "\"horizon\": %u, \"method\": \"%s\"",
                  static_cast<unsigned>(N), how);
    if (!fits(stream_bytes(N) + controller_bytes(m, N, sizeof(T)))) {
        report_skipped("mpc", params, format, "the controller does not fit in RAM");
        return;
    }
    terminal_cost();   // before the timing: once per boot
    double step_ms = 0;
    {
        stream st(N);
        loop<T> c(st, m, N);
        run(sched, s, [&] { c.step(st); ++st.k; }, [&] { st.prepare(); });
        step_ms = static_cast<double>(s.total) / static_cast<double>(s.count) / clock_hz() * 1e3;
    }

    precision p;
    char norm[192];
    const mm::method other = m == mm::method::condensed ? mm::method::riccati : mm::method::condensed;
    const std::size_t need = stream_bytes(N) + controller_bytes(m, N, sizeof(T)) +
                             controller_bytes(m, N, 8);
    // The other method's cross-check, when it fits too (condensed in double at
    // N = 50 is about 2.3 MB): it checks the two solves, not this run's precision.
    const bool check = fits(need + controller_bytes(other, N, 8));
    if (sizeof(T) != 4) {
        p.reference_format = "";
        p.norm = "the MCU has no format wider than f64 for a reference";
    } else if (!fits(need)) {
        p.reference_format = "";
        p.norm = "the double reference does not fit in RAM";
    } else {
        const std::size_t steps = std::min(mm::reference_steps(mm::flops_per_step(N, m)),
                                           mm::replay_cap(step_ms));
        const std::size_t cross =
            check ? std::min(steps, mm::reference_steps(mm::flops_per_step(N, other))) : 0;
        stream st(N);
        loop<T> run_(st, m, N);
        loop<double> ref(st, m, N);
        // Built only when it fits.
        std::unique_ptr<loop<double>> alt;
        if (check) alt = std::make_unique<loop<double>>(st, other, N);
        double sq = 0, big = 0, err = 0, dis = 0, dp = 0;
        heartbeat beat;
        for (std::size_t k = 0; k < steps; ++k) {
            if (beat.due())
                writef("eaw_mcu working precision step %u of %u\n", static_cast<unsigned>(k),
                       static_cast<unsigned>(steps));
            st.prepare();
            run_.step(st);
            ref.step(st);
            if (k < cross) alt->step(st);
            for (std::size_t j = 0; j < NU; ++j) {
                big = std::fmax(big, std::fabs(ref.u[j]));
                err = std::fmax(err, std::fabs(run_.u[j] - ref.u[j]));
                if (k < cross) dis = std::fmax(dis, std::fabs(alt->u[j] - ref.u[j]));
            }
            for (std::size_t i = 0; i < 3; ++i) {
                sq += run_.x[i] * run_.x[i];
                dp = std::fmax(dp, std::fabs(run_.x[i] - ref.x[i]));
            }
            for (double v : run_.x)
                if (!std::isfinite(v)) fail("mpc: the closed loop is not finite");
            ++st.k;
        }
        const double rmse = std::sqrt(sq / static_cast<double>(steps));
        if (!(rmse < mm::TRACKING_LIMIT)) {
            char what[96];
            std::snprintf(what, sizeof what, "mpc: the closed loop does not track the reference: position RMSE %g m", rmse);
            fail(what);
        }
        if (!(dis <= 1e-8 * big)) {
            char what[96];
            std::snprintf(what, sizeof what, "mpc: condensed and riccati disagree: max |du| / max |u| = %g", dis / big);
            fail(what);
        }
        p.reference_format = "f64";
        p.max_abs_error = dp;
        p.max_rel_error = big > 0 ? err / big : err;
        std::snprintf(norm, sizeof norm,
                      "over %u steps of the closed loop: max |u - u_ref| / max |u_ref|; abs: max "
                      "position difference, m%s", static_cast<unsigned>(steps),
                      check ? "" : " (no cross-check: the other method does not fit in RAM)");
        p.norm = norm;
    }
    report("mpc", params, format, sched, s, p);
}

} // namespace

bool mpc(const char* format, std::size_t horizon, const char* method, const schedule& sched,
         samples& s) {
    mm::method m;
    if (std::strcmp(method, "condensed") == 0) m = mm::method::condensed;
    else if (std::strcmp(method, "riccati") == 0) m = mm::method::riccati;
    else return false;
    if (std::strcmp(format, "f32") == 0) run_mpc<float>(format, horizon, m, sched, s);
    else if (std::strcmp(format, "f64") == 0) run_mpc<double>(format, horizon, m, sched, s);
    else return false;
    return true;
}

} // namespace eaw_mcu
