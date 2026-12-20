// The MSCKF-style visual-inertial filter of eaw-msckf (main.cpp's header comment
// has the model), its simulated world and its converged start state, shared by
// the host workload and the MCU firmware (firmware/eaw_mcu, issue 79): the MCU
// runs this filter on these inputs, not a copy of them.
//
// Nothing here needs exceptions, threads or the runner. The filter takes a
// Policy for what differs: its slots (where each matrix lives, main.cpp's
// slot) and what to do on a failure (the host throws; the MCU, without
// exceptions, reports and stops).
//
// The world's observations are made by a world_maker one frame at a time, in
// the order of one generator: the host holds a whole period of them (3.2 MB at
// 100 features and a window of 10), the MCU only the frame it steps.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/cholesky.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/operation/qr.hpp>
#include <mtl/vec/dense_vector.hpp>

namespace eaw::msckf_model {

constexpr std::size_t NI = 15;            // IMU error-state dimension
constexpr std::size_t IMU_STEPS = 2000;   // one period of IMU samples
constexpr std::size_t PER_FRAME = 10;     // IMU samples per camera frame
constexpr std::size_t FRAMES = IMU_STEPS / PER_FRAME;   // 200 frames a period
constexpr double DT = 1.0 / 200.0;        // IMU period, s
constexpr double GRAVITY = 9.81;

constexpr double SIGMA_A = 0.05;    // accelerometer, m/s^2
constexpr double SIGMA_W = 0.005;   // gyro, rad/s
constexpr double SIGMA_AB = 1e-3;   // accelerometer bias random walk
constexpr double SIGMA_WB = 1e-4;   // gyro bias random walk
constexpr double SIGMA_IMG = 1e-3;  // normalized image coordinates
// Stabilizing noise, added to every state's variance each frame: (0.3 mm)^2, or
// 0.3 mrad. Each new clone is an exact copy of the IMU pose, and the global
// position and yaw are unobservable, so P's condition number reaches ~4e9 without
// it, past what f32 holds: P then turns indefinite within a few frames. With it P
// stays near 1e6. Both the filter and its reference add it.
constexpr double STABILIZE = 1e-7;
// Position RMSE over the precision run above which a run fails, m.
constexpr double TRACKING_LIMIT = 0.5;

enum class elimination { qr, schur };

constexpr std::size_t states(std::size_t W) { return NI + 6 * W; }

// The FMA work of one step, in flops (an FMA counts two). As in eaw-eskf, the
// count is of the operations MTL5 can run on a device, in every space: the
// products, the factorizations and the solves.
//   predict  P Phi^T, Phi (P Phi^T)                         4N^3
//   qr       P H^T, H (P H^T); Cholesky of S (m x m); N solves; K y, K H,
//            K K^T; (I - K H) P (I - K H)^T                 6N^2 m + 4N m^2 + m^3/3 + 2N m + 4N^3
//   schur    H_X^T H_X, G G^T, H_X^T r, G w                 4WL N^2 + 6L N^2 + 4WL N + 6L N
//            Cholesky of P and of A; L^T Y, (L^T Y) L; N solves; L X; P+ g
//                                                           8N^3 + 2N^3/3 + 2N^2
// with_host adds what runs on the host in every space, for the precision replay's
// budget: the IMU integration, the QRs (qr) or the per-feature 3 x 3 algebra
// (schur). Never counted: the Jacobian entries, the triangulation, the additions,
// transposes and copies.
constexpr double flops_per_step(std::size_t window, std::size_t features, elimination e,
                                bool with_host = false) {
    const double W = static_cast<double>(window), L = static_cast<double>(features);
    const double N = static_cast<double>(states(window)), n15 = static_cast<double>(NI);
    const double imu = static_cast<double>(PER_FRAME) * 6 * n15 * n15 * n15;
    const double predict = 4 * N * N * N;
    if (e == elimination::qr) {
        const double C = 6 * W + 1;                           // the clone columns and r
        const double qr_f = 36 * W - 18;                      // QR of H_f, 2W x 3
        const double apply = 4 * C * (6 * W - 3);             // its 3 reflectors on [H_x | r]
        const double M = L * (2 * W - 3);                     // stacked rows
        double compress = 0, m = M;
        if (M > 6 * W) {
            compress = 2 * M * C * C - 2 * C * C * C / 3;
            m = 6 * W;
        }
        const double update = 6 * N * N * m + 4 * N * m * m + m * m * m / 3 + 2 * N * m + 4 * N * N * N;
        return predict + update + (with_host ? imu + L * (qr_f + apply) + compress : 0.0);
    }
    const double per_feature = 36 * W + 9 + 12 * N * W + 12 * N + 12 * W + 12;
    const double info = 4 * W * L * N * N + 6 * L * N * N + 4 * W * L * N + 6 * L * N;
    const double update = 8 * N * N * N + 2 * N * N * N / 3 + 2 * N * N;
    return predict + info + update + (with_host ? imu + L * per_feature : 0.0);
}
// W = 2, L = 1: N = 27, m = 1 (qr); 2WL = 4 rows, 3L = 3 columns (schur).
static_assert(flops_per_step(2, 1, elimination::qr) ==
              4.0 * 27 * 27 * 27 + 6.0 * 27 * 27 + 4.0 * 27 + 1.0 / 3 + 2.0 * 27 + 4.0 * 27 * 27 * 27);
static_assert(flops_per_step(2, 1, elimination::schur) ==
              4.0 * 27 * 27 * 27 + 8.0 * 27 * 27 + 6.0 * 27 * 27 + 8.0 * 27 + 6.0 * 27 +
                  8.0 * 27 * 27 * 27 + 2.0 * 27 * 27 * 27 / 3 + 2.0 * 27 * 27);
static_assert(flops_per_step(2, 1, elimination::qr, true) > flops_per_step(2, 1, elimination::qr));

// The frames of the precision check: one period while the reference's work stays
// under 2 GFLOP, fewer above it, never under 10.
constexpr std::size_t reference_frames(double work) {
    const double f = 2e9 / work;
    if (f >= static_cast<double>(FRAMES)) return FRAMES;
    return f < 10 ? 10 : static_cast<std::size_t>(f);
}
static_assert(reference_frames(1e6) == FRAMES && reference_frames(1e9) == 10 &&
              reference_frames(2e7) == 100);

using v3 = std::array<double, 3>;
using m3 = std::array<std::array<double, 3>, 3>;

// ----------------------------------------------------------------------------
// The simulated world, in double: eaw-eskf's figure-eight.

inline m3 euler_to_r(double phi, double theta, double psi) {
    const double cf = std::cos(phi), sf = std::sin(phi), ct = std::cos(theta),
                 st = std::sin(theta), cp = std::cos(psi), sp = std::sin(psi);
    return {{{cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf},
             {sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf},
             {-st, ct * sf, ct * cf}}};
}

inline std::array<double, 4> r_to_quat(const m3& R) {
    const double tr = R[0][0] + R[1][1] + R[2][2];
    std::array<double, 4> q;
    if (tr > 0) {
        const double s = std::sqrt(tr + 1.0) * 2;
        q = {0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s};
    } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
        const double s = std::sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2;
        q = {(R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s};
    } else if (R[1][1] > R[2][2]) {
        const double s = std::sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2;
        q = {(R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s};
    } else {
        const double s = std::sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2;
        q = {(R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s};
    }
    return q;
}

struct imu_sample {
    v3 a_m, w_m;   // specific force and angular rate, body frame
};

/// What the filter reads of the world: the IMU samples of one period, the true
/// positions, the initial state, and the observations of the frames it holds:
/// `held` frames from frame `first` (mod FRAMES), a whole period on the host.
struct world {
    std::size_t W = 0, L = 0;
    std::vector<imu_sample> imu;   // IMU_STEPS; sample k drives time k DT to (k + 1) DT
    std::vector<v3> pos;           // FRAMES: the true position at frame f (time f PER_FRAME DT)
    // held x L x W x 2: held frame k's feature j seen by clone i (frame f - W + i).
    std::vector<double> z;
    std::size_t first = 0, held = 0;
    v3 p0, v0;
    std::array<double, 4> q0;

    double obs(std::size_t f, std::size_t j, std::size_t i, int c) const {
        const std::size_t k = (f % FRAMES + FRAMES - first) % FRAMES;
        return z[((k * L + j) * W + i) * 2 + static_cast<std::size_t>(c)];
    }
};

/// The world of one (window, features, seed), made in the order of one
/// generator: the IMU samples of the period first (in the constructor), then
/// each frame's features, frame 0 to FRAMES - 1 (observe()). restart() returns
/// to frame 0 with the generator as it was there, so a replayed period repeats
/// its observations exactly, without holding them all.
class world_maker {
public:
    world_maker(std::size_t window, std::size_t features, std::uint64_t seed) : gen_(seed) {
        Wd_.W = window;
        Wd_.L = features;
        Wd_.p0 = pos(0);
        Wd_.v0 = vel(0);
        Wd_.q0 = r_to_quat(rot(0));
        Wd_.imu.reserve(IMU_STEPS);
        for (std::size_t k = 0; k < IMU_STEPS; ++k) {
            const double t0 = static_cast<double>(k) * DT;
            const v3 e = angles(t0), ed = rates(t0);
            const m3 R = euler_to_r(e[0], e[1], e[2]);
            const double phi = e[0], theta = e[1];
            const v3 omega{ed[0] - ed[2] * std::sin(theta),
                           ed[1] * std::cos(phi) + ed[2] * std::cos(theta) * std::sin(phi),
                           -ed[1] * std::sin(phi) + ed[2] * std::cos(theta) * std::cos(phi)};
            const v3 a = acc(t0);
            const v3 f{a[0], a[1], a[2] + GRAVITY};
            imu_sample s;
            for (int r = 0; r < 3; ++r) {
                double fb = 0;
                for (int c = 0; c < 3; ++c) fb += R[c][r] * f[c];
                s.a_m[r] = fb + B_A[r] + SIGMA_A * n01_(gen_);
                s.w_m[r] = omega[r] + B_G[r] + SIGMA_W * n01_(gen_);
            }
            Wd_.imu.push_back(s);
        }
        const double tc = static_cast<double>(PER_FRAME) * DT;
        Wd_.pos.reserve(FRAMES);
        frame_rot_.reserve(FRAMES);
        for (std::size_t f = 0; f < FRAMES; ++f) Wd_.pos.push_back(pos(static_cast<double>(f) * tc));
        // Each frame's true pose, once: the observations index them by frame.
        for (std::size_t f = 0; f < FRAMES; ++f) frame_rot_.push_back(rot(static_cast<double>(f) * tc));
        start_gen_ = gen_;
        start_n01_ = n01_;
        start_u01_ = u01_;
    }

    world& get() { return Wd_; }
    const world& get() const { return Wd_; }

    /// The next frame's observations (L x W x 2), written to out; that frame is
    /// next(), counting from 0 and from each restart(). false, with out
    /// unfinished, when a feature lies behind a clone: the world is unusable.
    bool observe(double* out) {
        const std::size_t f = next_, window = Wd_.W, features = Wd_.L;
        // Frame f's window: frames f - W .. f - 1 (in the periodic trajectory).
        auto frame_of = [&](std::size_t i) {
            const long long g = static_cast<long long>(f) - static_cast<long long>(window) + static_cast<long long>(i);
            const long long fr = static_cast<long long>(FRAMES);
            return static_cast<std::size_t>(((g % fr) + fr) % fr);
        };
        const m3& Rn = frame_rot_[frame_of(window - 1)];
        const v3& pn = Wd_.pos[frame_of(window - 1)];
        for (std::size_t j = 0; j < features; ++j) {
            const double d = 4.0 + 6.0 * u01_(gen_);
            const v3 c{(1.2 * u01_(gen_) - 0.6) * d, (1.2 * u01_(gen_) - 0.6) * d, d};
            v3 pf;
            for (int r = 0; r < 3; ++r) pf[r] = pn[r] + Rn[r][0] * c[0] + Rn[r][1] * c[1] + Rn[r][2] * c[2];
            for (std::size_t i = 0; i < window; ++i) {
                const m3& R = frame_rot_[frame_of(i)];
                const v3& p = Wd_.pos[frame_of(i)];
                v3 cc;
                for (int r = 0; r < 3; ++r)
                    cc[r] = R[0][r] * (pf[0] - p[0]) + R[1][r] * (pf[1] - p[1]) + R[2][r] * (pf[2] - p[2]);
                if (!(cc[2] > 0.5)) return false;
                const std::size_t at = (j * window + i) * 2;
                out[at] = cc[0] / cc[2] + SIGMA_IMG * n01_(gen_);
                out[at + 1] = cc[1] / cc[2] + SIGMA_IMG * n01_(gen_);
            }
        }
        ++next_;
        return true;
    }

    std::size_t next() const { return next_; }

    /// Back to frame 0, with the generator as it was there.
    void restart() {
        gen_ = start_gen_;
        n01_ = start_n01_;
        u01_ = start_u01_;
        next_ = 0;
    }

private:
    static constexpr double OMEGA = 2 * std::numbers::pi / (static_cast<double>(IMU_STEPS) * DT);
    static constexpr v3 B_A{0.05, -0.03, 0.08}, B_G{0.002, -0.001, 0.003};

    static v3 pos(double t) {
        const double w = OMEGA;
        return v3{8 * std::sin(w * t), 4 * std::sin(2 * w * t), 1.5 + 0.5 * std::sin(w * t)};
    }
    static v3 vel(double t) {
        const double w = OMEGA;
        return v3{8 * w * std::cos(w * t), 8 * w * std::cos(2 * w * t), 0.5 * w * std::cos(w * t)};
    }
    static v3 acc(double t) {
        const double w = OMEGA;
        return v3{-8 * w * w * std::sin(w * t), -16 * w * w * std::sin(2 * w * t),
                  -0.5 * w * w * std::sin(w * t)};
    }
    static v3 angles(double t) {
        const double w = OMEGA;
        return v3{0.15 * std::sin(3 * w * t), 0.1 * std::sin(2 * w * t + 0.5), 0.8 * std::sin(w * t)};
    }
    static v3 rates(double t) {
        const double w = OMEGA;
        return v3{0.45 * w * std::cos(3 * w * t), 0.2 * w * std::cos(2 * w * t + 0.5), 0.8 * w * std::cos(w * t)};
    }
    static m3 rot(double t) { const v3 e = angles(t); return euler_to_r(e[0], e[1], e[2]); }

    world Wd_;
    std::vector<m3> frame_rot_;
    std::mt19937_64 gen_, start_gen_;
    std::normal_distribution<double> n01_{0.0, 1.0}, start_n01_{0.0, 1.0};
    std::uniform_real_distribution<double> u01_{0.0, 1.0}, start_u01_{0.0, 1.0};
    std::size_t next_ = 0;
};

/// A whole period's world, every frame held: the host's. Policy::invalid when a
/// feature lies behind a clone.
template <typename Policy>
world make_world(std::size_t window, std::size_t features, std::uint64_t seed) {
    world_maker m(window, features, seed);
    const std::size_t per = features * window * 2;
    std::vector<double> z(FRAMES * per);
    for (std::size_t f = 0; f < FRAMES; ++f)
        if (!m.observe(z.data() + f * per)) Policy::invalid("a feature is behind a clone");
    world Wd = std::move(m.get());
    Wd.z = std::move(z);
    Wd.first = 0;
    Wd.held = FRAMES;
    return Wd;
}

/// The world one frame at a time, for a filter that steps the frames in order
/// (the MCU's): it holds only the frame to(f) last asked for, made just before
/// that frame's step. Asking for an earlier frame (the next period) restarts the
/// maker. Policy::invalid when a feature lies behind a clone.
template <typename Policy>
class frame_feed {
public:
    frame_feed(std::size_t window, std::size_t features, std::uint64_t seed) : m_(window, features, seed) {
        world& Wd = m_.get();
        Wd.z.assign(features * window * 2, 0.0);
        Wd.first = 0;
        Wd.held = 1;
    }

    const world& get() const { return m_.get(); }

    /// Hold frame f's observations (f counts on past the period, as the filter's do).
    void to(std::size_t f) {
        const std::size_t k = f % FRAMES;
        if (have_ && held_ == k) return;
        if (m_.next() > k) m_.restart();
        world& Wd = m_.get();
        while (m_.next() <= k)
            if (!m_.observe(Wd.z.data())) Policy::invalid("a feature is behind a clone");
        Wd.first = k;
        held_ = k;
        have_ = true;
    }

private:
    world_maker m_;
    std::size_t held_ = 0;
    bool have_ = false;
};

// ----------------------------------------------------------------------------
// Helpers on host containers.

template <typename T>
mtl::mat::dense2D<T> zeros(std::size_t r, std::size_t c) {
    mtl::mat::dense2D<T> A(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) A(i, j) = T(0);
    return A;
}

template <typename T>
mtl::vec::dense_vector<T> zeros(std::size_t n) {
    mtl::vec::dense_vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) v(i) = T(0);
    return v;
}

template <typename A, typename B>
void transpose_into(A& src, B& dst) {
    for (std::size_t i = 0; i < src.num_rows(); ++i)
        for (std::size_t j = 0; j < src.num_cols(); ++j) dst(j, i) = src(i, j);
}

template <typename A>
void symmetrize(A& P) {
    using T = std::remove_cvref_t<decltype(P(0, 0))>;
    for (std::size_t i = 0; i < P.num_rows(); ++i)
        for (std::size_t j = i + 1; j < P.num_cols(); ++j) {
            const T s = (P(i, j) + P(j, i)) / T(2);
            P(i, j) = s;
            P(j, i) = s;
        }
}

// A filter's state, to start another filter from: the nominal state, the clones
// and P (row by row), with the next step's frame.
struct snapshot {
    std::size_t frame = 0;
    std::array<long double, 3> p{}, v{}, ba{}, bg{};
    std::array<long double, 4> q{};
    std::vector<std::array<long double, 3>> cp;
    std::vector<std::array<long double, 4>> cq;
    std::vector<long double> P;
};

/// s with every value rounded to T, so that a filter in T and its reference in a
/// wider format start from the same numbers.
template <typename T>
snapshot rounded(snapshot s) {
    auto r = [](long double& x) { x = static_cast<long double>(static_cast<T>(x)); };
    for (auto* a : {&s.p, &s.v, &s.ba, &s.bg})
        for (auto& x : *a) r(x);
    for (auto& x : s.q) r(x);
    for (auto& c : s.cp)
        for (auto& x : c) r(x);
    for (auto& c : s.cq)
        for (auto& x : c) r(x);
    for (auto& x : s.P) r(x);
    return s;
}

/// A snapshot's values as doubles, the form the MCU keeps in its flash
/// (firmware/eaw_mcu/host/msckf_snapshots.cpp): state is p, v, b_a, b_g (3
/// each) and q (4), then each clone's position (3) and attitude (4); P is N x N,
/// row by row. A snapshot made by a double filter holds doubles, so nothing is
/// lost.
inline void flatten(const snapshot& s, std::vector<double>& state, std::vector<double>& P) {
    state.clear();
    P.clear();
    for (const auto* v : {&s.p, &s.v, &s.ba, &s.bg})
        for (long double x : *v) state.push_back(static_cast<double>(x));
    for (long double x : s.q) state.push_back(static_cast<double>(x));
    for (std::size_t i = 0; i < s.cp.size(); ++i) {
        for (long double x : s.cp[i]) state.push_back(static_cast<double>(x));
        for (long double x : s.cq[i]) state.push_back(static_cast<double>(x));
    }
    for (long double x : s.P) P.push_back(static_cast<double>(x));
}

/// flatten()'s inverse, for a window of W clones and the next step's frame.
inline snapshot unflatten(std::size_t W, std::size_t frame, const double* state, const double* P) {
    snapshot s;
    s.frame = frame;
    std::size_t k = 0;
    for (auto* v : {&s.p, &s.v, &s.ba, &s.bg})
        for (auto& x : *v) x = state[k++];
    for (auto& x : s.q) x = state[k++];
    s.cp.resize(W);
    s.cq.resize(W);
    for (std::size_t i = 0; i < W; ++i) {
        for (auto& x : s.cp[i]) x = state[k++];
        for (auto& x : s.cq[i]) x = state[k++];
    }
    const std::size_t N = states(W);
    s.P.assign(P, P + N * N);
    return s;
}

// ----------------------------------------------------------------------------
// The filter, in T, with its matrices in Policy's slots. Policy also says what
// to do when a matrix that must be positive definite is not (pivot: Cholesky's
// failed pivot, 0 for none) and when the filter is asked for more features than
// the world has; neither returns.

template <typename T, typename Policy>
class msckf {
public:
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    using t3 = std::array<T, 3>;
    using r3 = std::array<std::array<T, 3>, 3>;
    template <typename C>
    using slot = typename Policy::template slot<C>;

    /// A fresh filter at the initial pose, using the first `features` of each
    /// frame's features: it fills its window (frames 1 .. W - 1, cloned without
    /// updates), so its first step is frame W.
    msckf(const world& Wd, elimination e, std::size_t features) : msckf(Wd, e, features, 0) {
        for (int r = 0; r < 3; ++r) {
            p_[r] = T(Wd.p0[r]);
            v_[r] = T(Wd.v0[r]);
            ba_[r] = T(0);
            bg_[r] = T(0);
        }
        for (int r = 0; r < 4; ++r) q_[r] = T(Wd.q0[r]);
        // The IMU block's initial uncertainty, as in eaw-eskf; every clone starts as
        // the initial pose, the IMU's own (fully correlated) position and attitude.
        const double sd[5] = {0.1, 0.1, 0.05, 0.1, 0.01};
        M P0 = zeros<T>(NI, NI);
        for (std::size_t i = 0; i < NI; ++i) P0(i, i) = T(sd[i / 3] * sd[i / 3]);
        auto& P = P_.ref();
        for (std::size_t a = 0; a < N_; ++a)
            for (std::size_t b = 0; b < N_; ++b) P(a, b) = P0(imu_index(a), imu_index(b));
        for (std::size_t i = 0; i < nw_; ++i) {
            cp_[i] = p_;
            cq_[i] = q_;
        }
        P_.push();
        for (std::size_t f = 1; f < nw_; ++f) {
            propagate(f);
            augment();
        }
    }

    /// A filter that continues from s, with all of the world's features: its first
    /// step is frame s.frame.
    msckf(const world& Wd, elimination e, const snapshot& s) : msckf(Wd, e, Wd.L, 0) {
        for (int r = 0; r < 3; ++r) {
            p_[r] = T(s.p[r]);
            v_[r] = T(s.v[r]);
            ba_[r] = T(s.ba[r]);
            bg_[r] = T(s.bg[r]);
        }
        for (int r = 0; r < 4; ++r) q_[r] = T(s.q[r]);
        for (std::size_t i = 0; i < nw_; ++i)
            for (int r = 0; r < 4; ++r) {
                if (r < 3) cp_[i][r] = T(s.cp[i][r]);
                cq_[i][r] = T(s.cq[i][r]);
            }
        auto& P = P_.ref();
        for (std::size_t a = 0; a < N_; ++a)
            for (std::size_t b = 0; b < N_; ++b) P(a, b) = T(s.P[a * N_ + b]);
        P_.push();
    }

    /// The filter's state, for the next step at frame `next`.
    snapshot state(std::size_t next) {
        snapshot s;
        s.frame = next;
        for (int r = 0; r < 3; ++r) {
            s.p[r] = p_[r];
            s.v[r] = v_[r];
            s.ba[r] = ba_[r];
            s.bg[r] = bg_[r];
        }
        for (int r = 0; r < 4; ++r) s.q[r] = q_[r];
        for (std::size_t i = 0; i < nw_; ++i) {
            s.cp.push_back({cp_[i][0], cp_[i][1], cp_[i][2]});
            s.cq.push_back({cq_[i][0], cq_[i][1], cq_[i][2], cq_[i][3]});
        }
        P_.pull();
        auto& P = P_.ref();
        for (std::size_t a = 0; a < N_; ++a)
            for (std::size_t b = 0; b < N_; ++b) s.P.push_back(P(a, b));
        return s;
    }

    /// One camera frame f: propagate to it, update with its features, clone it.
    void step(std::size_t f) {
        propagate(f);
        for (std::size_t i = 0; i < nw_; ++i) rot_[i] = rot_of(cq_[i]);   // the clones' rotations
        if (e_ == elimination::qr) update_qr(f);
        else update_schur(f);
        augment();
    }

    t3 position() const { return p_; }
    M covariance() {
        P_.pull();
        M out(N_, N_);
        auto& P = P_.ref();
        for (std::size_t r = 0; r < N_; ++r)
            for (std::size_t c = 0; c < N_; ++c) out(r, c) = P(r, c);
        return out;
    }
    std::size_t dim() const { return N_; }

private:
    // Sizes and buffers only; the public constructors set the state.
    msckf(const world& Wd, elimination e, std::size_t L, int)
        : W_(Wd), e_(e), nw_(Wd.W), nl_(L), N_(states(Wd.W)),
          // The other elimination's buffers are 1 x 1 rather than empty, since a
          // device backend may refuse an empty allocation.
          M_(L * (2 * Wd.W - 3)), m_(std::min(M_, 6 * Wd.W)), q_rows_(e == elimination::qr ? m_ : 1),
          s_rows_(e == elimination::schur ? 2 * Wd.W * L : 1), s_g_(e == elimination::schur ? 3 * L : 1),
          P_(zeros<T>(N_, N_)), F_(zeros<T>(N_, N_)), Ft_(zeros<T>(N_, N_)), T1_(zeros<T>(N_, N_)),
          T2_(zeros<T>(N_, N_)), dx_(zeros<T>(N_)),
          // qr
          H_(zeros<T>(q_rows_, N_)), Ht_(zeros<T>(N_, q_rows_)), PHt_(zeros<T>(N_, q_rows_)),
          S_(zeros<T>(q_rows_, q_rows_)), K_(zeros<T>(N_, q_rows_)), Kt_(zeros<T>(q_rows_, N_)),
          KH_(zeros<T>(e == elimination::qr ? N_ : 1, e == elimination::qr ? N_ : 1)),
          b_(zeros<T>(q_rows_)), x_(zeros<T>(q_rows_)), y_(zeros<T>(q_rows_)),
          Ho_(zeros<T>(e == elimination::qr ? M_ : 0, e == elimination::qr ? 6 * Wd.W + 1 : 0)),
          // schur
          HX_(zeros<T>(s_rows_, N_)), HXt_(zeros<T>(N_, s_rows_)), G_(zeros<T>(N_, s_g_)),
          Gt_(zeros<T>(s_g_, N_)), r_(zeros<T>(s_rows_)), w_(zeros<T>(s_g_)), g1_(zeros<T>(N_)),
          g2_(zeros<T>(N_)), cb_(zeros<T>(e == elimination::schur ? N_ : 1)),
          cx_(zeros<T>(e == elimination::schur ? N_ : 1)), g_(zeros<T>(e == elimination::schur ? N_ : 1)),
          cp_(nw_), cq_(nw_), rot_(nw_) {
        if (L > Wd.L) Policy::invalid("more features than the world has");
    }

    // A state index's source in the IMU block, for clones that copy the IMU pose:
    // a clone's position is the IMU's dp (0..2), its attitude the IMU's dtheta (6..8).
    static std::size_t imu_index(std::size_t a) {
        if (a < NI) return a;
        const std::size_t e = (a - NI) % 6;
        return e < 3 ? e : 6 + (e - 3);
    }

    static r3 rot_of(const std::array<T, 4>& q) {
        const T w = q[0], x = q[1], y = q[2], z = q[3];
        return {{{T(1) - T(2) * (y * y + z * z), T(2) * (x * y - w * z), T(2) * (x * z + w * y)},
                 {T(2) * (x * y + w * z), T(1) - T(2) * (x * x + z * z), T(2) * (y * z - w * x)},
                 {T(2) * (x * z - w * y), T(2) * (y * z + w * x), T(1) - T(2) * (x * x + y * y)}}};
    }

    static void rotate_by(std::array<T, 4>& q, const t3& th) {
        using std::sqrt;
        using std::sin;
        using std::cos;
        const T a = sqrt(th[0] * th[0] + th[1] * th[1] + th[2] * th[2]);
        T dq[4];
        if (a > T(1e-12)) {
            const T s = sin(a / T(2)) / a;
            dq[0] = cos(a / T(2));
            dq[1] = th[0] * s;
            dq[2] = th[1] * s;
            dq[3] = th[2] * s;
        } else {
            dq[0] = T(1);
            dq[1] = th[0] / T(2);
            dq[2] = th[1] / T(2);
            dq[3] = th[2] / T(2);
        }
        const T w = q[0], x = q[1], y = q[2], z = q[3];
        std::array<T, 4> r{w * dq[0] - x * dq[1] - y * dq[2] - z * dq[3],
                           w * dq[1] + x * dq[0] + y * dq[3] - z * dq[2],
                           w * dq[2] - x * dq[3] + y * dq[0] + z * dq[1],
                           w * dq[3] + x * dq[2] - y * dq[1] + z * dq[0]};
        const T n = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
        for (int k = 0; k < 4; ++k) q[k] = r[k] / n;
    }

    // The IMU samples since frame f - 1: the nominal state, and the IMU block's
    // transition and noise, accumulated on the host; then P = Phi P Phi^T + Q.
    void propagate(std::size_t f) {
        const T dt = T(DT);
        std::array<std::array<T, NI>, NI> Phi{}, Q{}, Fk{}, tmp{};
        for (std::size_t i = 0; i < NI; ++i) Phi[i][i] = T(1);
        const T qv = T(SIGMA_A * SIGMA_A * DT * DT), qt = T(SIGMA_W * SIGMA_W * DT * DT),
                qa = T(SIGMA_AB * SIGMA_AB * DT), qg = T(SIGMA_WB * SIGMA_WB * DT);
        for (std::size_t s = 0; s < PER_FRAME; ++s) {
            const imu_sample& smp = W_.imu[((f - 1) * PER_FRAME + s) % IMU_STEPS];
            const auto R = rot_of(q_);
            t3 a, w;
            for (int r = 0; r < 3; ++r) {
                a[r] = T(smp.a_m[r]) - ba_[r];
                w[r] = T(smp.w_m[r]) - bg_[r];
            }
            t3 acc_w;
            for (int r = 0; r < 3; ++r) acc_w[r] = R[r][0] * a[0] + R[r][1] * a[1] + R[r][2] * a[2];
            acc_w[2] -= T(GRAVITY);
            for (int r = 0; r < 3; ++r) {
                p_[r] += v_[r] * dt + acc_w[r] * dt * dt / T(2);
                v_[r] += acc_w[r] * dt;
            }
            rotate_by(q_, {w[0] * dt, w[1] * dt, w[2] * dt});

            // eaw-eskf's error-state transition.
            for (auto& row : Fk) row.fill(T(0));
            for (std::size_t i = 0; i < NI; ++i) Fk[i][i] = T(1);
            for (int r = 0; r < 3; ++r) {
                Fk[r][3 + r] = dt;
                for (int c = 0; c < 3; ++c) Fk[3 + r][9 + c] = -R[r][c] * dt;
                Fk[6 + r][12 + r] = -dt;
            }
            const T ax[3][3] = {{T(0), -a[2], a[1]}, {a[2], T(0), -a[0]}, {-a[1], a[0], T(0)}};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    T sum = T(0);
                    for (int k = 0; k < 3; ++k) sum += R[r][k] * ax[k][c];
                    Fk[3 + r][6 + c] = -sum * dt;
                }
            Fk[6][7] = w[2] * dt;
            Fk[6][8] = -w[1] * dt;
            Fk[7][6] = -w[2] * dt;
            Fk[7][8] = w[0] * dt;
            Fk[8][6] = w[1] * dt;
            Fk[8][7] = -w[0] * dt;
            // Phi = Fk Phi;  Q = Fk Q Fk^T + Q_k
            auto mul = [](const auto& A, const auto& B, auto& C) {
                for (std::size_t i = 0; i < NI; ++i)
                    for (std::size_t j = 0; j < NI; ++j) {
                        T sum = T(0);
                        for (std::size_t k = 0; k < NI; ++k) sum += A[i][k] * B[k][j];
                        C[i][j] = sum;
                    }
            };
            mul(Fk, Phi, tmp);
            Phi = tmp;
            mul(Fk, Q, tmp);
            for (std::size_t i = 0; i < NI; ++i)
                for (std::size_t j = 0; j < NI; ++j) {
                    T sum = T(0);
                    for (std::size_t k = 0; k < NI; ++k) sum += tmp[i][k] * Fk[j][k];
                    Q[i][j] = sum;
                }
            for (int r = 0; r < 3; ++r) {
                Q[3 + r][3 + r] += qv;
                Q[6 + r][6 + r] += qt;
                Q[9 + r][9 + r] += qa;
                Q[12 + r][12 + r] += qg;
            }
        }
        // P = Phi_full P Phi_full^T + Q_full, Phi_full = diag(Phi, I).
        auto& F = F_.ref();
        for (std::size_t i = 0; i < N_; ++i)
            for (std::size_t j = 0; j < N_; ++j)
                F(i, j) = i < NI && j < NI ? Phi[i][j] : T(i == j ? 1 : 0);
        transpose_into(F, Ft_.ref());
        F_.push();
        Ft_.push();
        mtl::mult(P_.op(), Ft_.op(), T1_.op());
        mtl::mult(F_.op(), T1_.op(), P_.op());
        P_.pull();
        auto& P = P_.ref();
        for (std::size_t i = 0; i < NI; ++i)
            for (std::size_t j = 0; j < NI; ++j) P(i, j) += Q[i][j];
        for (std::size_t i = 0; i < N_; ++i) P(i, i) += T(STABILIZE);
        symmetrize(P);
        P_.push();
    }

    // Drop the oldest clone, clone the current pose (its rows copy the IMU's).
    void augment() {
        P_.pull();
        auto& P = P_.ref();
        auto& Pn = T2_.ref();
        auto src = [&](std::size_t a) -> std::size_t {
            if (a < NI) return a;
            const std::size_t g = (a - NI) / 6, e = (a - NI) % 6;
            if (g + 1 < nw_) return NI + 6 * (g + 1) + e;     // clone g + 1 moves to g
            return e < 3 ? e : 6 + (e - 3);                   // the new clone: dp, dtheta
        };
        for (std::size_t a = 0; a < N_; ++a)
            for (std::size_t b = 0; b < N_; ++b) Pn(a, b) = P(src(a), src(b));
        for (std::size_t a = 0; a < N_; ++a)
            for (std::size_t b = 0; b < N_; ++b) P(a, b) = Pn(a, b);
        P_.push();
        for (std::size_t g = 0; g + 1 < nw_; ++g) {
            cp_[g] = cp_[g + 1];
            cq_[g] = cq_[g + 1];
        }
        cp_[nw_ - 1] = p_;
        cq_[nw_ - 1] = q_;
    }

    // Feature j of frame f: its position triangulated from the clones (linear least
    // squares), its residual r (2W), and its Jacobians H_x (2W x N, written into
    // rows `row` of Hx) and H_f (2W x 3).
    template <typename Hx>
    void feature(std::size_t f, std::size_t j, Hx& Hx_out, std::size_t row, std::size_t col0,
                 std::vector<T>& r, std::vector<std::array<T, 3>>& Hf) {
        const auto& R = rot_;
        T A[3][3] = {}, rhs[3] = {};
        for (std::size_t i = 0; i < nw_; ++i) {
            const T u = T(W_.obs(f, j, i, 0)), v = T(W_.obs(f, j, i, 1));
            t3 ra, rb;
            for (int c = 0; c < 3; ++c) {
                ra[c] = R[i][c][0] - u * R[i][c][2];
                rb[c] = R[i][c][1] - v * R[i][c][2];
            }
            const T da = ra[0] * cp_[i][0] + ra[1] * cp_[i][1] + ra[2] * cp_[i][2];
            const T db = rb[0] * cp_[i][0] + rb[1] * cp_[i][1] + rb[2] * cp_[i][2];
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) A[a][b] += ra[a] * ra[b] + rb[a] * rb[b];
                rhs[a] += ra[a] * da + rb[a] * db;
            }
        }
        const T det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                      A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                      A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        t3 pf;
        for (int k = 0; k < 3; ++k) {
            T B[3][3];
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) B[a][b] = b == k ? rhs[a] : A[a][b];
            pf[k] = (B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) -
                     B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0]) +
                     B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0])) / det;
        }
        for (std::size_t i = 0; i < nw_; ++i) {
            t3 c;
            for (int a = 0; a < 3; ++a)
                c[a] = R[i][0][a] * (pf[0] - cp_[i][0]) + R[i][1][a] * (pf[1] - cp_[i][1]) +
                       R[i][2][a] * (pf[2] - cp_[i][2]);
            const T iz = T(1) / c[2];
            const T J[2][3] = {{iz, T(0), -c[0] * iz * iz}, {T(0), iz, -c[1] * iz * iz}};
            r[2 * i] = T(W_.obs(f, j, i, 0)) - c[0] * iz;
            r[2 * i + 1] = T(W_.obs(f, j, i, 1)) - c[1] * iz;
            const T cx[3][3] = {{T(0), -c[2], c[1]}, {c[2], T(0), -c[0]}, {-c[1], c[0], T(0)}};
            const std::size_t cc = NI + 6 * i;
            for (int k = 0; k < 2; ++k) {
                const std::size_t rr = row + 2 * i + static_cast<std::size_t>(k);
                for (int b = 0; b < 3; ++b) {
                    T dp = T(0), dth = T(0), dfb = T(0);
                    for (int a = 0; a < 3; ++a) {
                        dp -= J[k][a] * R[i][b][a];       // J (-R^T)
                        dth += J[k][a] * cx[a][b];        // J [c]x
                        dfb += J[k][a] * R[i][b][a];      // J R^T
                    }
                    Hx_out(rr, col0 + cc + static_cast<std::size_t>(b)) = dp;
                    Hx_out(rr, col0 + cc + 3 + static_cast<std::size_t>(b)) = dth;
                    Hf[2 * i + static_cast<std::size_t>(k)][static_cast<std::size_t>(b)] = dfb;
                }
            }
        }
    }

    void inject() {
        dx_.pull();
        auto& dx = dx_.ref();
        for (int r = 0; r < 3; ++r) {
            p_[r] += dx(r);
            v_[r] += dx(3 + r);
            ba_[r] += dx(9 + r);
            bg_[r] += dx(12 + r);
        }
        rotate_by(q_, {dx(6), dx(7), dx(8)});
        for (std::size_t g = 0; g < nw_; ++g) {
            const std::size_t c = NI + 6 * g;
            for (int r = 0; r < 3; ++r) cp_[g][r] += dx(c + r);
            rotate_by(cq_[g], {dx(c + 3), dx(c + 4), dx(c + 5)});
        }
    }

    // ---- qr: null space projection, compression, the EKF update.
    void update_qr(std::size_t f) {
        const std::size_t rows = 2 * nw_, keep = rows - 3, nc = 6 * nw_;
        M B = zeros<T>(rows, N_ + 1);   // [H_x | r] of one feature
        M Hf(rows, 3);
        V tau(3);
        std::vector<T> r(rows);
        std::vector<std::array<T, 3>> hf(rows);
        auto& Ho = Ho_;
        for (std::size_t j = 0; j < nl_; ++j) {
            for (std::size_t i = 0; i < rows; ++i)
                for (std::size_t c = 0; c < N_; ++c) B(i, c) = T(0);
            feature(f, j, B, 0, 0, r, hf);
            for (std::size_t i = 0; i < rows; ++i) {
                B(i, N_) = r[i];
                for (int c = 0; c < 3; ++c) Hf(i, static_cast<std::size_t>(c)) = hf[i][static_cast<std::size_t>(c)];
            }
            mtl::qr_factor(Hf, tau);
            // Q^T [H_x | r] over its clone columns and r: the reflectors in order;
            // rows 3.. are the projection.
            for (std::size_t k = 0; k < 3; ++k) {
                if (tau(k) == T(0)) continue;
                for (std::size_t c = NI; c <= N_; ++c) {
                    T s = B(k, c);
                    for (std::size_t i = k + 1; i < rows; ++i) s += Hf(i, k) * B(i, c);
                    s *= tau(k);
                    B(k, c) -= s;
                    for (std::size_t i = k + 1; i < rows; ++i) B(i, c) -= s * Hf(i, k);
                }
            }
            for (std::size_t i = 0; i < keep; ++i)
                for (std::size_t c = 0; c <= nc; ++c) Ho(j * keep + i, c) = B(3 + i, NI + c);
        }
        auto& H = H_.ref();
        auto& y = y_.ref();
        // H's IMU columns stay zero: H_x has none there.
        if (M_ > nc) {   // compress: [H_o | r_o] = Q [T_H r_n; 0 *], T_H 6W x 6W
            // In place: every row of Ho is written again for the next frame, and a
            // copy would double the largest buffer (415 KB in f32 at 100 features).
            V t2(nc + 1);
            mtl::qr_factor(Ho, t2);
            for (std::size_t i = 0; i < nc; ++i) {
                for (std::size_t c = 0; c < nc; ++c) H(i, NI + c) = c >= i ? Ho(i, c) : T(0);
                y(i) = Ho(i, nc);
            }
        } else {
            for (std::size_t i = 0; i < M_; ++i) {
                for (std::size_t c = 0; c < nc; ++c) H(i, NI + c) = Ho(i, c);
                y(i) = Ho(i, nc);
            }
        }
        transpose_into(H, Ht_.ref());
        H_.push();
        Ht_.push();
        y_.push();

        // eaw-eskf's update with H (m x N) and R = sigma^2 I.
        mtl::mult(P_.op(), Ht_.op(), PHt_.op());
        mtl::mult(H_.op(), PHt_.op(), S_.op());
        S_.pull();
        auto& Sm = S_.ref();
        const T rz = T(SIGMA_IMG * SIGMA_IMG);
        for (std::size_t i = 0; i < m_; ++i) Sm(i, i) += rz;
        symmetrize(Sm);
        S_.push();
        if (const int info = mtl::cholesky_factor(S_.op()); info != 0) Policy::not_positive_definite("S", info);
        PHt_.pull();
        auto& PHt = PHt_.ref();
        auto& K = K_.ref();
        for (std::size_t i = 0; i < N_; ++i) {
            auto& b = b_.ref();
            for (std::size_t j = 0; j < m_; ++j) b(j) = PHt(i, j);
            b_.push();
            mtl::cholesky_solve(S_.op(), x_.op(), b_.op());
            x_.pull();
            auto& x = x_.ref();
            for (std::size_t j = 0; j < m_; ++j) K(i, j) = x(j);
        }
        transpose_into(K, Kt_.ref());
        K_.push();
        Kt_.push();
        mtl::mult(K_.op(), y_.op(), dx_.op());
        mtl::mult(K_.op(), H_.op(), KH_.op());
        mtl::mult(K_.op(), Kt_.op(), F_.op());    // K K^T, into F's slot
        KH_.pull();
        auto& A = KH_.ref();
        for (std::size_t i = 0; i < N_; ++i)
            for (std::size_t j = 0; j < N_; ++j) A(i, j) = T(i == j ? 1 : 0) - A(i, j);
        transpose_into(A, Ft_.ref());
        KH_.push();
        Ft_.push();
        F_.pull();
        auto& KKt = F_.ref();
        mtl::mult(KH_.op(), P_.op(), T1_.op());
        mtl::mult(T1_.op(), Ft_.op(), T2_.op());
        T2_.pull();
        auto& P = P_.ref();
        auto& T2 = T2_.ref();
        for (std::size_t i = 0; i < N_; ++i)
            for (std::size_t j = 0; j < N_; ++j) P(i, j) = T2(i, j) + rz * KKt(i, j);
        symmetrize(P);
        P_.push();
        inject();
    }

    // ---- schur: per-feature Schur complements in information form, then
    // P+ = P - (P Y)(I + P Y)^-1 P and dx = P+ g.
    void update_schur(std::size_t f) {
        const std::size_t rows = 2 * nw_;
        auto& HX = HX_.ref();
        auto& G = G_.ref();
        auto& rv = r_.ref();
        auto& w = w_.ref();
        std::vector<T> r(rows);
        std::vector<std::array<T, 3>> hf(rows);
        for (std::size_t j = 0; j < nl_; ++j) {
            const std::size_t row = j * rows;
            for (std::size_t i = 0; i < rows; ++i)
                for (std::size_t c = 0; c < N_; ++c) HX(row + i, c) = T(0);
            feature(f, j, HX, row, 0, r, hf);
            for (std::size_t i = 0; i < rows; ++i) rv(row + i) = r[i];
            // Lff = H_f^T H_f (3 x 3), its Cholesky factor C; Lxf = H_x^T H_f (N x 3).
            T Lff[3][3] = {}, hr[3] = {};
            for (std::size_t i = 0; i < rows; ++i)
                for (int a = 0; a < 3; ++a) {
                    hr[a] += hf[i][static_cast<std::size_t>(a)] * r[i];
                    for (int b = 0; b < 3; ++b)
                        Lff[a][b] += hf[i][static_cast<std::size_t>(a)] * hf[i][static_cast<std::size_t>(b)];
                }
            using std::sqrt;
            T C[3][3] = {};
            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b <= a; ++b) {
                    T s = Lff[a][b];
                    for (int k = 0; k < b; ++k) s -= C[a][k] * C[b][k];
                    if (a == b) {
                        if (!(s > T(0))) Policy::not_positive_definite("a feature's H_f^T H_f", 0);
                        C[a][a] = sqrt(s);
                    } else {
                        C[a][b] = s / C[b][b];
                    }
                }
            }
            // G_j = Lxf C^-T (rows of Lxf solved against C), w_j = C^-1 H_f^T r.
            for (std::size_t c = 0; c < N_; ++c) {
                T lx[3] = {};
                for (std::size_t i = 0; i < rows; ++i)
                    for (int a = 0; a < 3; ++a) lx[a] += HX(row + i, c) * hf[i][static_cast<std::size_t>(a)];
                T gsol[3];
                for (int a = 0; a < 3; ++a) {
                    T s = lx[a];
                    for (int k = 0; k < a; ++k) s -= C[a][k] * gsol[k];
                    gsol[a] = s / C[a][a];
                }
                for (int a = 0; a < 3; ++a) G(c, 3 * j + static_cast<std::size_t>(a)) = gsol[a];
            }
            for (int a = 0; a < 3; ++a) {
                T s = hr[a];
                for (int k = 0; k < a; ++k) s -= C[a][k] * w(3 * j + static_cast<std::size_t>(k));
                w(3 * j + static_cast<std::size_t>(a)) = s / C[a][a];
            }
        }
        transpose_into(HX, HXt_.ref());
        transpose_into(G, Gt_.ref());
        HX_.push();
        HXt_.push();
        G_.push();
        Gt_.push();
        r_.push();
        w_.push();

        // Y = (H_X^T H_X - G G^T) / sigma^2;  g = (H_X^T r - G w) / sigma^2.
        mtl::mult(HXt_.op(), HX_.op(), T1_.op());
        mtl::mult(G_.op(), Gt_.op(), T2_.op());
        mtl::mult(HXt_.op(), r_.op(), g1_.op());
        mtl::mult(G_.op(), w_.op(), g2_.op());
        T1_.pull();
        T2_.pull();
        g1_.pull();
        g2_.pull();
        const T is2 = T(1) / T(SIGMA_IMG * SIGMA_IMG);
        auto& Y = F_.ref();   // F's slot holds Y now
        {
            auto& A1 = T1_.ref();
            auto& A2 = T2_.ref();
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < N_; ++j) Y(i, j) = (A1(i, j) - A2(i, j)) * is2;
            symmetrize(Y);
            auto& g = g_.ref();
            auto& a1 = g1_.ref();
            auto& a2 = g2_.ref();
            for (std::size_t i = 0; i < N_; ++i) g(i) = (a1(i) - a2(i)) * is2;
        }
        F_.push();
        g_.push();

        // The square-root information form, which subtracts nothing: P = L L^T,
        // A = I + L^T Y L (symmetric, eigenvalues >= 1), P+ = L A^-1 L^T.
        // (P - P Y (I + P Y)^-1 P, the same matrix, cancels in f32.)
        {
            auto& Fc = Ft_.ref();
            auto& P = P_.ref();
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < N_; ++j) Fc(i, j) = P(i, j);
        }
        Ft_.push();
        if (const int info = mtl::cholesky_factor(Ft_.op()); info != 0) Policy::not_positive_definite("P", info);
        Ft_.pull();
        {
            auto& Lm = Ft_.ref();   // Ft's slot holds L, T2's L^T
            auto& Lt = T2_.ref();
            for (std::size_t i = 0; i < N_; ++i)
                for (std::size_t j = 0; j < N_; ++j) {
                    if (j > i) Lm(i, j) = T(0);
                    Lt(j, i) = Lm(i, j);
                }
        }
        Ft_.push();
        T2_.push();
        mtl::mult(T2_.op(), F_.op(), T1_.op());   // L^T Y
        mtl::mult(T1_.op(), Ft_.op(), F_.op());   // L^T Y L, into F's slot
        F_.pull();
        {
            auto& A = F_.ref();
            for (std::size_t i = 0; i < N_; ++i) A(i, i) += T(1);
            symmetrize(A);
        }
        F_.push();
        if (const int info = mtl::cholesky_factor(F_.op()); info != 0)
            Policy::not_positive_definite("I + L^T Y L", info);
        {
            auto& Lt = T2_.ref();
            auto& X = T1_.ref();   // X = A^-1 L^T, column by column
            for (std::size_t c = 0; c < N_; ++c) {
                auto& b = cb_.ref();
                for (std::size_t i = 0; i < N_; ++i) b(i) = Lt(i, c);
                cb_.push();
                mtl::cholesky_solve(F_.op(), cx_.op(), cb_.op());
                cx_.pull();
                auto& x = cx_.ref();
                for (std::size_t i = 0; i < N_; ++i) X(i, c) = x(i);
            }
        }
        T1_.push();
        mtl::mult(Ft_.op(), T1_.op(), P_.op());   // P+ = L X
        P_.pull();
        symmetrize(P_.ref());
        P_.push();
        mtl::mult(P_.op(), g_.op(), dx_.op());
        inject();
    }

    const world& W_;
    elimination e_;
    std::size_t nw_, nl_, N_, M_, m_, q_rows_, s_rows_, s_g_;
    t3 p_, v_, ba_, bg_;
    std::array<T, 4> q_;
    slot<M> P_, F_, Ft_, T1_, T2_;
    slot<V> dx_;
    slot<M> H_, Ht_, PHt_, S_, K_, Kt_, KH_;
    slot<V> b_, x_, y_;
    M Ho_;
    slot<M> HX_, HXt_, G_, Gt_;
    slot<V> r_, w_, g1_, g2_, cb_, cx_, g_;
    std::vector<t3> cp_;
    std::vector<std::array<T, 4>> cq_;
    std::vector<r3> rot_;
};

/// The slots of a filter whose matrices all live on the host: one container,
/// nothing to copy.
template <typename C>
struct host_slot {
    C d;
    explicit host_slot(C init) : d(static_cast<C&&>(init)) {}
    C& op() { return d; }
    C& ref() { return d; }
    void push() {}
    void pull() {}
};

// The converged state every measured filter starts from: a host double filter
// (schur, at most BURN_FEATURES features) fills its window and runs 2W updates,
// at least 20. A fresh filter's first update, after W - 1 frames of IMU drift,
// is a step no running filter takes, and in f32 it is the first to fail. Wd
// must hold every frame (make_world's): the MCU has no room for this filter, and
// takes the host's snapshot from its flash (firmware/eaw_mcu).
constexpr std::size_t BURN_FEATURES = 50;

template <typename Policy>
snapshot converged(const world& Wd) {
    msckf<double, Policy> f(Wd, elimination::schur, std::min(Wd.L, BURN_FEATURES));
    const std::size_t burn = std::max<std::size_t>(2 * Wd.W, 20);
    std::size_t fr = Wd.W;
    for (std::size_t k = 0; k < burn; ++k) f.step(fr++);
    return f.state(fr);
}

}  // namespace eaw::msckf_model
