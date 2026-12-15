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

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

namespace {

constexpr const char* usage =
    "eaw-msckf --machine ID [--features L] [--window W] [--eliminate qr|schur]\n"
    "          [--format f32|f64] [--space host|device|shared]\n"
    "          [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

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

m3 euler_to_r(double phi, double theta, double psi) {
    const double cf = std::cos(phi), sf = std::sin(phi), ct = std::cos(theta),
                 st = std::sin(theta), cp = std::cos(psi), sp = std::sin(psi);
    return {{{cp * ct, cp * st * sf - sp * cf, cp * st * cf + sp * sf},
             {sp * ct, sp * st * sf + cp * cf, sp * st * cf - cp * sf},
             {-st, ct * sf, ct * cf}}};
}

std::array<double, 4> r_to_quat(const m3& R) {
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

struct world {
    std::size_t W = 0, L = 0;
    std::vector<imu_sample> imu;   // IMU_STEPS; sample k drives time k DT to (k + 1) DT
    std::vector<v3> pos;           // FRAMES: the true position at frame f (time f PER_FRAME DT)
    // FRAMES x L x W x 2: frame f's feature j seen by clone i (frame f - W + i).
    std::vector<double> z;
    v3 p0, v0;
    std::array<double, 4> q0;

    double obs(std::size_t f, std::size_t j, std::size_t i, int c) const {
        return z[(((f % FRAMES) * L + j) * W + i) * 2 + static_cast<std::size_t>(c)];
    }
};

world make_world(std::size_t window, std::size_t features, std::uint64_t seed) {
    using std::numbers::pi;
    const double w = 2 * pi / (static_cast<double>(IMU_STEPS) * DT);
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto pos = [&](double t) { return v3{8 * std::sin(w * t), 4 * std::sin(2 * w * t), 1.5 + 0.5 * std::sin(w * t)}; };
    auto vel = [&](double t) {
        return v3{8 * w * std::cos(w * t), 8 * w * std::cos(2 * w * t), 0.5 * w * std::cos(w * t)};
    };
    auto acc = [&](double t) {
        return v3{-8 * w * w * std::sin(w * t), -16 * w * w * std::sin(2 * w * t),
                  -0.5 * w * w * std::sin(w * t)};
    };
    auto angles = [&](double t) {
        return v3{0.15 * std::sin(3 * w * t), 0.1 * std::sin(2 * w * t + 0.5), 0.8 * std::sin(w * t)};
    };
    auto rates = [&](double t) {
        return v3{0.45 * w * std::cos(3 * w * t), 0.2 * w * std::cos(2 * w * t + 0.5), 0.8 * w * std::cos(w * t)};
    };
    auto rot = [&](double t) { const v3 e = angles(t); return euler_to_r(e[0], e[1], e[2]); };

    world Wd;
    Wd.W = window;
    Wd.L = features;
    const v3 b_a{0.05, -0.03, 0.08}, b_g{0.002, -0.001, 0.003};
    Wd.p0 = pos(0);
    Wd.v0 = vel(0);
    Wd.q0 = r_to_quat(rot(0));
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
            s.a_m[r] = fb + b_a[r] + SIGMA_A * n01(gen);
            s.w_m[r] = omega[r] + b_g[r] + SIGMA_W * n01(gen);
        }
        Wd.imu.push_back(s);
    }
    const double tc = static_cast<double>(PER_FRAME) * DT;
    for (std::size_t f = 0; f < FRAMES; ++f) Wd.pos.push_back(pos(static_cast<double>(f) * tc));
    // Each frame's true pose, once: the observations index them by frame.
    std::vector<m3> frame_rot;
    for (std::size_t f = 0; f < FRAMES; ++f) frame_rot.push_back(rot(static_cast<double>(f) * tc));
    Wd.z.resize(FRAMES * features * window * 2);
    for (std::size_t f = 0; f < FRAMES; ++f) {
        // Frame f's window: frames f - W .. f - 1 (in the periodic trajectory).
        auto frame_of = [&](std::size_t i) {
            const long long g = static_cast<long long>(f) - static_cast<long long>(window) + static_cast<long long>(i);
            const long long fr = static_cast<long long>(FRAMES);
            return static_cast<std::size_t>(((g % fr) + fr) % fr);
        };
        const m3& Rn = frame_rot[frame_of(window - 1)];
        const v3& pn = Wd.pos[frame_of(window - 1)];
        for (std::size_t j = 0; j < features; ++j) {
            const double d = 4.0 + 6.0 * u01(gen);
            const v3 c{(1.2 * u01(gen) - 0.6) * d, (1.2 * u01(gen) - 0.6) * d, d};
            v3 pf;
            for (int r = 0; r < 3; ++r) pf[r] = pn[r] + Rn[r][0] * c[0] + Rn[r][1] * c[1] + Rn[r][2] * c[2];
            for (std::size_t i = 0; i < window; ++i) {
                const m3& R = frame_rot[frame_of(i)];
                const v3& p = Wd.pos[frame_of(i)];
                v3 cc;
                for (int r = 0; r < 3; ++r)
                    cc[r] = R[0][r] * (pf[0] - p[0]) + R[1][r] * (pf[1] - p[1]) + R[2][r] * (pf[2] - p[2]);
                if (!(cc[2] > 0.5)) throw std::logic_error("a feature is behind a clone");
                const std::size_t at = ((f * features + j) * window + i) * 2;
                Wd.z[at] = cc[0] / cc[2] + SIGMA_IMG * n01(gen);
                Wd.z[at + 1] = cc[1] / cc[2] + SIGMA_IMG * n01(gen);
            }
        }
    }
    return Wd;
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

// ----------------------------------------------------------------------------
// The filter, in T and space S.

template <typename T, eaw::space S>
class msckf {
public:
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    using t3 = std::array<T, 3>;
    using r3 = std::array<std::array<T, 3>, 3>;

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
        if (L > Wd.L) throw std::logic_error("more features than the world has");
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
            M C = Ho;
            V t2(nc + 1);
            mtl::qr_factor(C, t2);
            for (std::size_t i = 0; i < nc; ++i) {
                for (std::size_t c = 0; c < nc; ++c) H(i, NI + c) = c >= i ? C(i, c) : T(0);
                y(i) = C(i, nc);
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
        if (const int info = mtl::cholesky_factor(S_.op()); info != 0)
            throw std::runtime_error("S is not positive definite (pivot " + std::to_string(info) + ")");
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
                        if (!(s > T(0))) throw std::runtime_error("a feature's H_f^T H_f is not positive definite");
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
        if (const int info = mtl::cholesky_factor(Ft_.op()); info != 0)
            throw std::runtime_error("P is not positive definite (pivot " + std::to_string(info) + ")");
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
            throw std::runtime_error("I + L^T Y L is not positive definite (pivot " + std::to_string(info) + ")");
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
    slot<S, M> P_, F_, Ft_, T1_, T2_;
    slot<S, V> dx_;
    slot<S, M> H_, Ht_, PHt_, S_, K_, Kt_, KH_;
    slot<S, V> b_, x_, y_;
    M Ho_;
    slot<S, M> HX_, HXt_, G_, Gt_;
    slot<S, V> r_, w_, g1_, g2_, cb_, cx_, g_;
    std::vector<t3> cp_;
    std::vector<std::array<T, 4>> cq_;
    std::vector<r3> rot_;
};

// The converged state every measured filter starts from: a host double filter
// (schur, at most BURN_FEATURES features) fills its window and runs 2W updates,
// at least 20. A fresh filter's first update, after W - 1 frames of IMU drift,
// is a step no running filter takes, and in f32 it is the first to fail.
constexpr std::size_t BURN_FEATURES = 50;

snapshot converged(const world& Wd) {
    msckf<double, eaw::space::host> f(Wd, elimination::schur, std::min(Wd.L, BURN_FEATURES));
    const std::size_t burn = std::max<std::size_t>(2 * Wd.W, 20);
    std::size_t fr = Wd.W;
    for (std::size_t k = 0; k < burn; ++k) f.step(fr++);
    return f.state(fr);
}

template <typename T>
using reference_t = std::conditional_t<std::is_same_v<T, float>, double, long double>;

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
    typename msckf<T, S>::M P;
    {
        msckf<T, S> f(Wd, e, start);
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
    msckf<R, eaw::space::host> ref(Wd, e, start);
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

    const world Wd = make_world(W, L, seed);
    const snapshot start = rounded<T>(converged(Wd));
    const auto t = [&] {
        msckf<T, S> f(Wd, e, start);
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
    if constexpr (eaw::rt::template supports<T>) {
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

    if (d.format == "f64") return dispatch_space<double>(o, d, uw, ul, e, seed);
    if (d.format == "f32") return dispatch_space<float>(o, d, uw, ul, e, seed);
    throw std::invalid_argument("--format: f32 or f64, not '" + d.format + "'");
} catch (const std::exception& e) {
    std::cerr << "eaw-msckf: " << e.what() << '\n' << usage;
    return 2;
}
