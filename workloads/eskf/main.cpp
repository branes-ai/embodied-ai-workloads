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

namespace {

constexpr const char* usage =
    "eaw-eskf --machine ID [--landmarks K] [--format f32|f64] [--space host|device|shared]\n"
    "         [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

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

struct sample {
    v3 a_m, w_m;            // IMU: specific force and angular rate, body frame
    std::vector<double> z;  // 3 per landmark: its position in the body frame
};

struct world {
    std::vector<v3> landmarks;
    std::vector<sample> steps;  // STEPS samples; step i is at time (i + 1) DT
    std::vector<v3> truth;      // the true position after step i
    v3 p0, v0;
    std::array<double, 4> q0;   // w, x, y, z
};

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

world make_world(std::size_t k, std::uint64_t seed) {
    using std::numbers::pi;
    const double w = 2 * pi / (static_cast<double>(STEPS) * DT);  // one figure-eight per period
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u(-1.0, 1.0);

    world W;
    for (std::size_t i = 0; i < k; ++i)
        W.landmarks.push_back({12.0 * u(gen), 8.0 * u(gen), 2.0 + 3.0 * u(gen)});

    // Position, velocity and acceleration of the figure-eight; Euler angles and
    // their rates, all periodic in the trajectory's period.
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

    const v3 b_a{0.05, -0.03, 0.08}, b_g{0.002, -0.001, 0.003};  // constant sensor biases
    W.p0 = pos(0);
    W.v0 = vel(0);
    {
        const v3 e = angles(0);
        W.q0 = r_to_quat(euler_to_r(e[0], e[1], e[2]));
    }
    for (std::size_t i = 0; i < STEPS; ++i) {
        const double t0 = static_cast<double>(i) * DT, t1 = t0 + DT;
        sample s;
        // The IMU sample at t0 drives the step to t1.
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
            s.a_m[r] = fb + b_a[r] + SIGMA_A * n01(gen);
            s.w_m[r] = omega[r] + b_g[r] + SIGMA_W * n01(gen);
        }
        // Landmark measurements at t1.
        const v3 e1 = angles(t1), p1 = pos(t1);
        W.truth.push_back(p1);
        const m3 R1 = euler_to_r(e1[0], e1[1], e1[2]);
        for (const v3& l : W.landmarks) {
            for (int r = 0; r < 3; ++r) {
                double zb = 0;
                for (int c = 0; c < 3; ++c) zb += R1[c][r] * (l[c] - p1[c]);
                s.z.push_back(zb + SIGMA_Z * n01(gen));
            }
        }
        W.steps.push_back(std::move(s));
    }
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
// The filter, in T and space S.

template <typename T, eaw::space S>
class eskf {
public:
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    using t3 = std::array<T, 3>;

    eskf(const world& W)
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

    /// One predict with step i's IMU sample and one update with its measurements.
    void step(std::size_t i) {
        const sample& s = W_.steps[i % STEPS];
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
            throw std::runtime_error("S is not positive definite (pivot " + std::to_string(info) + ")");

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

    const world& W_;
    std::size_t m_;
    t3 p_, v_, ba_, bg_;
    std::array<T, 4> q_;
    slot<S, M> P_, F_, Ft_, T1_, T2_, H_, Ht_, PHt_, S_, K_, Kt_, KH_, KKt_;
    slot<S, V> b_, x_, y_, dx_;
};

// The reference's format: double for f32, long double for f64.
template <typename T>
using reference_t = std::conditional_t<std::is_same_v<T, float>, double, long double>;

template <typename T>
const char* reference_format() {
    return std::is_same_v<reference_t<T>, double> ? "f64" : eaw::long_double_format();
}

template <typename T, eaw::space S>
eaw::precision error_of(const world& W, const std::string& format) {
    using R = reference_t<T>;
    eskf<T, S> f(W);
    eskf<R, eaw::space::host> ref(W);
    const std::size_t steps = reference_steps(3 * W.landmarks.size());
    double max_dp = 0.0, sq = 0.0;
    for (std::size_t i = 0; i < steps; ++i) {
        f.step(i);
        ref.step(i);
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
        eskf<T, S> f(W);
        std::size_t i = 0;
        return eaw::run(sched, [&] { f.step(i++); });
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
    if constexpr (eaw::rt::template supports<T>) {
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

    if (d.format == "f64") return dispatch_space<double>(o, d, uk, seed);
    if (d.format == "f32") return dispatch_space<float>(o, d, uk, seed);
    throw std::invalid_argument("--format: f32 or f64, not '" + d.format + "'");
} catch (const std::exception& e) {
    std::cerr << "eaw-eskf: " << e.what() << '\n' << usage;
    return 2;
}
