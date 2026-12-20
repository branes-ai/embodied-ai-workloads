// The 15-state error-state Kalman filter of eaw-eskf (main.cpp's header comment
// has the model) and its simulated trajectory, shared by the host workload and
// the MCU firmware (firmware/eaw_mcu, issue 79): the MCU runs this filter on
// these inputs, not a copy of them.
//
// Nothing here needs exceptions, threads or the runner. The filter takes a
// Policy for what differs: its slots (where each matrix lives, main.cpp's
// slot) and what to do when S is not positive definite (the host throws; the
// MCU, without exceptions, reports and stops).
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <type_traits>
#include <vector>

#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/cholesky.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/vec/dense_vector.hpp>

namespace eaw::eskf_model {

constexpr std::size_t NX = 15;       // error-state dimension
constexpr std::size_t STEPS = 2000;  // one period of the trajectory
constexpr double DT = 1.0 / 200.0;   // IMU and measurement rate, 200 Hz
constexpr double GRAVITY = 9.81;

// Noise of the simulated sensors, which the filter also assumes.
constexpr double SIGMA_A = 0.05;     // accelerometer, m/s^2
constexpr double SIGMA_W = 0.005;    // gyro, rad/s
constexpr double SIGMA_AB = 1e-3;    // accelerometer bias random walk, m/s^2/sqrt(s)
constexpr double SIGMA_WB = 1e-4;    // gyro bias random walk, rad/s/sqrt(s)
constexpr double SIGMA_Z = 0.05;     // landmark position in the body frame, m
// Position RMSE over a period above which a run fails, m. One landmark (3 rows)
// leaves the pose partly unobservable: about 0.12 m; 8 or more: a few mm.
constexpr double TRACKING_LIMIT = 0.5;

// The FMA work of one update with m measurement rows, in flops (an FMA counts
// two): the products, the factorization and the solves, which are what runs on
// a device; the Jacobians, additions and transposes are not counted. With n = 15:
//   predict  P F^T, F (P F^T)                          2 x 2n^3
//   update   P H^T, H (P H^T)                          2n^2 m + 2n m^2
//            Cholesky of S (m x m)                     m^3 / 3
//            n solves, forward and back                n x 2m^2
//            K y, K H, K K^T                           2n m + 2 x 2n^2 m
//            (I - K H) P, then times (I - K H)^T       2 x 2n^3
// = 27000 + 1380 m + 60 m^2 + m^3 / 3.
constexpr double flops_per_update(std::size_t rows) {
    const double n = static_cast<double>(NX), m = static_cast<double>(rows);
    return 4 * 2 * n * n * n + (2 * n * n + 2 * n * n + 2 * n * n + 2 * n) * m +
           (2 * n + 2 * n) * m * m + m * m * m / 3;
}
static_assert(flops_per_update(3) == 27000.0 + 1380.0 * 3 + 60.0 * 9 + 9.0);

// The steps of the precision check for m measurement rows: one period up to
// 96 rows, then fewer in proportion to the O(m^3) work per step, at least 20.
constexpr std::size_t reference_steps(std::size_t m) {
    if (m <= 96) return STEPS;
    const double r = 96.0 / static_cast<double>(m);
    const auto s = static_cast<std::size_t>(static_cast<double>(STEPS) * r * r * r);
    return s < 20 ? 20 : s;
}
static_assert(reference_steps(24) == 2000 && reference_steps(192) == 250 &&
              reference_steps(384) == 31 && reference_steps(768) == 20);

using v3 = std::array<double, 3>;
using m3 = std::array<std::array<double, 3>, 3>;

// ----------------------------------------------------------------------------
// The simulated world, in double.

// Euler angles (roll, pitch, yaw) as a rotation body -> world, R = Rz Ry Rx.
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

struct sample {
    v3 a_m, w_m;            // IMU: specific force and angular rate, body frame
    std::vector<double> z;  // 3 per landmark: its position in the body frame
};

/// What the filter knows of the world: the landmarks and the initial state.
struct scene {
    std::vector<v3> landmarks;
    v3 p0, v0;
    std::array<double, 4> q0;   // w, x, y, z
};

/// The simulated trajectory, one step at a time: a periodic figure-eight with
/// periodic attitude, its IMU samples and landmark measurements drawn from one
/// generator in a fixed order. restart() returns to the period's first step
/// with the generator as it was there, so a replayed period repeats its samples
/// exactly, without holding them all (the MCU has no room for a period).
class trajectory {
public:
    trajectory(std::size_t k, std::uint64_t seed) : gen_(seed) {
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        for (std::size_t i = 0; i < k; ++i)
            scene_.landmarks.push_back({12.0 * u(gen_), 8.0 * u(gen_), 2.0 + 3.0 * u(gen_)});
        scene_.p0 = pos(0);
        scene_.v0 = vel(0);
        const v3 e = angles(0);
        scene_.q0 = r_to_quat(euler_to_r(e[0], e[1], e[2]));
        start_gen_ = gen_;
        start_n01_ = n01_;
    }

    const scene& world() const { return scene_; }

    /// Step i's sample (i counts from the last restart): the IMU sample at
    /// t0 = i DT that drives the step to t1, and the landmarks measured at t1.
    /// truth is the true position at t1.
    void next(sample& s, v3& truth) {
        const double t0 = static_cast<double>(i_) * DT, t1 = t0 + DT;
        const v3 e = angles(t0), ed = rates(t0);
        const m3 R = euler_to_r(e[0], e[1], e[2]);
        const double phi = e[0], theta = e[1];
        const v3 omega{ed[0] - ed[2] * std::sin(theta),
                       ed[1] * std::cos(phi) + ed[2] * std::cos(theta) * std::sin(phi),
                       -ed[1] * std::sin(phi) + ed[2] * std::cos(theta) * std::cos(phi)};
        const v3 a = acc(t0);
        const v3 f{a[0], a[1], a[2] + GRAVITY};  // specific force, world frame
        for (int r = 0; r < 3; ++r) {
            double fb = 0;
            for (int c = 0; c < 3; ++c) fb += R[c][r] * f[c];  // R^T f
            s.a_m[r] = fb + B_A[r] + SIGMA_A * n01_(gen_);
            s.w_m[r] = omega[r] + B_G[r] + SIGMA_W * n01_(gen_);
        }
        const v3 e1 = angles(t1), p1 = pos(t1);
        truth = p1;
        const m3 R1 = euler_to_r(e1[0], e1[1], e1[2]);
        s.z.resize(3 * scene_.landmarks.size());
        std::size_t row = 0;
        for (const v3& l : scene_.landmarks) {
            for (int r = 0; r < 3; ++r) {
                double zb = 0;
                for (int c = 0; c < 3; ++c) zb += R1[c][r] * (l[c] - p1[c]);
                s.z[row++] = zb + SIGMA_Z * n01_(gen_);
            }
        }
        ++i_;
    }

    /// Back to step 0, with the generator as it was there.
    void restart() {
        gen_ = start_gen_;
        n01_ = start_n01_;
        i_ = 0;
    }

private:
    // One figure-eight per period.
    static constexpr double W = 2 * std::numbers::pi / (static_cast<double>(STEPS) * DT);
    static constexpr v3 B_A{0.05, -0.03, 0.08}, B_G{0.002, -0.001, 0.003};  // constant sensor biases

    // Position, velocity and acceleration of the figure-eight; Euler angles and
    // their rates, all periodic in the trajectory's period.
    static v3 pos(double t) { return v3{8 * std::sin(W * t), 4 * std::sin(2 * W * t), 1.5 + 0.5 * std::sin(W * t)}; }
    static v3 vel(double t) {
        return v3{8 * W * std::cos(W * t), 8 * W * std::cos(2 * W * t), 0.5 * W * std::cos(W * t)};
    }
    static v3 acc(double t) {
        return v3{-8 * W * W * std::sin(W * t), -16 * W * W * std::sin(2 * W * t),
                  -0.5 * W * W * std::sin(W * t)};
    }
    static v3 angles(double t) {
        return v3{0.15 * std::sin(3 * W * t), 0.1 * std::sin(2 * W * t + 0.5), 0.8 * std::sin(W * t)};
    }
    static v3 rates(double t) {
        return v3{0.45 * W * std::cos(3 * W * t), 0.2 * W * std::cos(2 * W * t + 0.5), 0.8 * W * std::cos(W * t)};
    }

    scene scene_;
    std::mt19937_64 gen_, start_gen_;
    std::normal_distribution<double> n01_{0.0, 1.0}, start_n01_{0.0, 1.0};
    std::size_t i_ = 0;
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

// ----------------------------------------------------------------------------
// The filter, in T, with its matrices in Policy's slots.

template <typename T, typename Policy>
class eskf {
public:
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    using t3 = std::array<T, 3>;

    explicit eskf(const scene& W)
        : W_(W), m_(3 * W.landmarks.size()),
          P_(zeros<T>(NX, NX)), F_(zeros<T>(NX, NX)), Ft_(zeros<T>(NX, NX)),
          T1_(zeros<T>(NX, NX)), T2_(zeros<T>(NX, NX)),
          H_(zeros<T>(m_, NX)), Ht_(zeros<T>(NX, m_)), PHt_(zeros<T>(NX, m_)), S_(zeros<T>(m_, m_)),
          K_(zeros<T>(NX, m_)), Kt_(zeros<T>(m_, NX)), KH_(zeros<T>(NX, NX)), KKt_(zeros<T>(NX, NX)),
          b_(zeros<T>(m_)), x_(zeros<T>(m_)), y_(zeros<T>(m_)), dx_(zeros<T>(NX)) {
        for (int r = 0; r < 3; ++r) {
            p_[r] = T(W.p0[r]);
            v_[r] = T(W.v0[r]);
            ba_[r] = T(0);
            bg_[r] = T(0);
        }
        for (int r = 0; r < 4; ++r) q_[r] = T(W.q0[r]);
        // Initial uncertainty: 0.1 m, 0.1 m/s, 0.05 rad, 0.1 m/s^2, 0.01 rad/s.
        const double sd[5] = {0.1, 0.1, 0.05, 0.1, 0.01};
        auto& P = P_.ref();
        for (std::size_t i = 0; i < NX; ++i) P(i, i) = T(sd[i / 3] * sd[i / 3]);
        P_.push();
        // H's position block is -R^T and its attitude block [h]x; the bias columns stay 0.
    }

    /// One predict with the sample's IMU reading and one update with its measurements.
    void step(const sample& s) {
        predict(s);
        update(s);
    }

    t3 position() const { return p_; }
    M covariance() {
        P_.pull();
        M out(NX, NX);
        auto& P = P_.ref();
        for (std::size_t r = 0; r < NX; ++r)
            for (std::size_t c = 0; c < NX; ++c) out(r, c) = P(r, c);
        return out;
    }

private:
    std::array<std::array<T, 3>, 3> rot() const {  // body -> world, from q
        const T w = q_[0], x = q_[1], y = q_[2], z = q_[3];
        return {{{T(1) - T(2) * (y * y + z * z), T(2) * (x * y - w * z), T(2) * (x * z + w * y)},
                 {T(2) * (x * y + w * z), T(1) - T(2) * (x * x + z * z), T(2) * (y * z - w * x)},
                 {T(2) * (x * z - w * y), T(2) * (y * z + w * x), T(1) - T(2) * (x * x + y * y)}}};
    }

    void rotate_by(const t3& th) {  // q = q (x) q{th}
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
        const T w = q_[0], x = q_[1], y = q_[2], z = q_[3];
        std::array<T, 4> r{w * dq[0] - x * dq[1] - y * dq[2] - z * dq[3],
                           w * dq[1] + x * dq[0] + y * dq[3] - z * dq[2],
                           w * dq[2] - x * dq[3] + y * dq[0] + z * dq[1],
                           w * dq[3] + x * dq[2] - y * dq[1] + z * dq[0]};
        const T n = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
        for (int k = 0; k < 4; ++k) q_[k] = r[k] / n;
    }

    void predict(const sample& s) {
        const T dt = T(DT);
        const auto R = rot();
        t3 a, w;
        for (int r = 0; r < 3; ++r) {
            a[r] = T(s.a_m[r]) - ba_[r];
            w[r] = T(s.w_m[r]) - bg_[r];
        }
        // Nominal state.
        t3 acc_w;
        for (int r = 0; r < 3; ++r) acc_w[r] = R[r][0] * a[0] + R[r][1] * a[1] + R[r][2] * a[2];
        acc_w[2] -= T(GRAVITY);
        for (int r = 0; r < 3; ++r) {
            p_[r] += v_[r] * dt + acc_w[r] * dt * dt / T(2);
            v_[r] += acc_w[r] * dt;
        }
        rotate_by({w[0] * dt, w[1] * dt, w[2] * dt});

        // Error-state transition F (Sola eq. 270, local attitude error).
        auto& F = F_.ref();
        for (std::size_t i = 0; i < NX; ++i)
            for (std::size_t j = 0; j < NX; ++j) F(i, j) = T(i == j ? 1 : 0);
        for (int r = 0; r < 3; ++r) {
            F(r, 3 + r) = dt;                                   // dp <- dv
            for (int c = 0; c < 3; ++c) F(3 + r, 9 + c) = -R[r][c] * dt;  // dv <- db_a
            F(6 + r, 12 + r) = -dt;                             // dtheta <- db_g
        }
        // dv <- dtheta: -R [a]x dt
        const T ax[3][3] = {{T(0), -a[2], a[1]}, {a[2], T(0), -a[0]}, {-a[1], a[0], T(0)}};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) {
                T sum = T(0);
                for (int k = 0; k < 3; ++k) sum += R[r][k] * ax[k][c];
                F(3 + r, 6 + c) = -sum * dt;
            }
        // dtheta <- dtheta: I - [w dt]x
        F(6, 7) = w[2] * dt;
        F(6, 8) = -w[1] * dt;
        F(7, 6) = -w[2] * dt;
        F(7, 8) = w[0] * dt;
        F(8, 6) = w[1] * dt;
        F(8, 7) = -w[0] * dt;
        transpose_into(F, Ft_.ref());
        F_.push();
        Ft_.push();

        // P = F P F^T + Q
        mtl::mult(P_.op(), Ft_.op(), T1_.op());
        mtl::mult(F_.op(), T1_.op(), P_.op());
        P_.pull();
        auto& P = P_.ref();
        const T qv = T(SIGMA_A * SIGMA_A * DT * DT), qt = T(SIGMA_W * SIGMA_W * DT * DT),
                qa = T(SIGMA_AB * SIGMA_AB * DT), qg = T(SIGMA_WB * SIGMA_WB * DT);
        for (int r = 0; r < 3; ++r) {
            P(3 + r, 3 + r) += qv;
            P(6 + r, 6 + r) += qt;
            P(9 + r, 9 + r) += qa;
            P(12 + r, 12 + r) += qg;
        }
        symmetrize(P);
        P_.push();
    }

    void update(const sample& s) {
        const auto R = rot();
        const std::size_t k = W_.landmarks.size();
        auto& H = H_.ref();
        auto& y = y_.ref();
        for (std::size_t l = 0; l < k; ++l) {
            t3 d, h;
            for (int r = 0; r < 3; ++r) d[r] = T(W_.landmarks[l][r]) - p_[r];
            for (int r = 0; r < 3; ++r) h[r] = R[0][r] * d[0] + R[1][r] * d[1] + R[2][r] * d[2];
            const std::size_t row = 3 * l;
            for (int r = 0; r < 3; ++r) {
                y(row + r) = T(s.z[row + r]) - h[r];
                for (int c = 0; c < 3; ++c) H(row + r, c) = -R[c][r];  // -R^T
            }
            // [h]x
            H(row + 0, 6) = T(0);  H(row + 0, 7) = -h[2]; H(row + 0, 8) = h[1];
            H(row + 1, 6) = h[2];  H(row + 1, 7) = T(0);  H(row + 1, 8) = -h[0];
            H(row + 2, 6) = -h[1]; H(row + 2, 7) = h[0];  H(row + 2, 8) = T(0);
        }
        transpose_into(H, Ht_.ref());
        H_.push();
        Ht_.push();
        y_.push();

        // S = H P H^T + R, factored.
        mtl::mult(P_.op(), Ht_.op(), PHt_.op());
        mtl::mult(H_.op(), PHt_.op(), S_.op());
        S_.pull();
        auto& Sm = S_.ref();
        const T rz = T(SIGMA_Z * SIGMA_Z);
        for (std::size_t i = 0; i < m_; ++i) Sm(i, i) += rz;
        symmetrize(Sm);
        S_.push();
        if (const int info = mtl::cholesky_factor(S_.op()); info != 0)
            Policy::not_positive_definite(info);

        // K^T = S^-1 (P H^T)^T, one right-hand side per state.
        PHt_.pull();
        auto& PHt = PHt_.ref();
        auto& K = K_.ref();
        for (std::size_t i = 0; i < NX; ++i) {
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

        // dx = K y
        mtl::mult(K_.op(), y_.op(), dx_.op());
        // P = (I - K H) P (I - K H)^T + K R K^T
        mtl::mult(K_.op(), H_.op(), KH_.op());
        mtl::mult(K_.op(), Kt_.op(), KKt_.op());
        KH_.pull();
        auto& A = KH_.ref();
        for (std::size_t i = 0; i < NX; ++i)
            for (std::size_t j = 0; j < NX; ++j) A(i, j) = T(i == j ? 1 : 0) - A(i, j);
        transpose_into(A, Ft_.ref());  // F^T's slot holds (I - K H)^T now
        KH_.push();
        Ft_.push();
        mtl::mult(KH_.op(), P_.op(), T1_.op());
        mtl::mult(T1_.op(), Ft_.op(), T2_.op());
        T2_.pull();
        KKt_.pull();
        auto& P = P_.ref();
        auto& T2 = T2_.ref();
        auto& KKt = KKt_.ref();
        for (std::size_t i = 0; i < NX; ++i)
            for (std::size_t j = 0; j < NX; ++j) P(i, j) = T2(i, j) + rz * KKt(i, j);
        symmetrize(P);
        P_.push();

        // Inject dx into the nominal state; the reset Jacobian is taken as I.
        dx_.pull();
        auto& dx = dx_.ref();
        for (int r = 0; r < 3; ++r) {
            p_[r] += dx(r);
            v_[r] += dx(3 + r);
            ba_[r] += dx(9 + r);
            bg_[r] += dx(12 + r);
        }
        rotate_by({dx(6), dx(7), dx(8)});
    }

    template <typename C>
    using slot = typename Policy::template slot<C>;

    const scene& W_;
    std::size_t m_;
    t3 p_, v_, ba_, bg_;
    std::array<T, 4> q_;
    slot<M> P_, F_, Ft_, T1_, T2_, H_, Ht_, PHt_, S_, K_, Kt_, KH_, KKt_;
    slot<V> b_, x_, y_, dx_;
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

}  // namespace eaw::eskf_model
