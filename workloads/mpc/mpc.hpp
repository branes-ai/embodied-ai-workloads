// The quadrotor MPC of eaw-mpc (main.cpp's header comment has the model): the
// stage models along the figure-eight, the terminal cost, the disturbances and
// the controller, shared by the host workload and the MCU firmware
// (firmware/eaw_mcu, issue 79), so the MCU runs this controller on these inputs.
//
// Nothing here needs exceptions, threads or the runner. The controller takes a
// Policy for its slots and its failures, and a Stages for where its stage models
// come from: the host's tables of one period, or the MCU's ring of one horizon.
#pragma once

#include <algorithm>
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

namespace eaw::mpc_model {

constexpr std::size_t NX = 12;          // states
constexpr std::size_t NU = 4;           // inputs
constexpr std::size_t PERIOD = 2000;    // stages in one period of the trajectory
constexpr double DT = 0.01;             // stage length, s
constexpr double GRAVITY = 9.81;
constexpr double MASS = 1.0;            // kg
constexpr double INERTIA[3] = {0.01, 0.01, 0.02};   // kg m^2

// The weights, diagonal: position, velocity, attitude, rates; thrust, torques.
constexpr double Q_DIAG[4] = {20.0, 2.0, 2.0, 0.2};
constexpr double R_DIAG[2] = {0.1, 20.0};
// The disturbance added to the plant each stage: velocity, m/s; body rates, rad/s.
constexpr double SIGMA_V = 0.002;
constexpr double SIGMA_W = 0.005;
// Position RMSE over the precision run above which a run fails, m.
constexpr double TRACKING_LIMIT = 0.05;

enum class method { condensed, riccati };

inline double q_of(std::size_t i) { return Q_DIAG[i / 3]; }
inline double r_of(std::size_t i) { return i == 0 ? R_DIAG[0] : R_DIAG[1]; }

// The FMA work of one step, in flops (an FMA counts two): what MTL5 can run on a
// device, in every space, as in eaw-eskf: the products, factorizations and solves.
//   condensed  S_u: N - 1 products 12 x 12 by 12 x 4N   2 nx^2 (nu N)(N - 1)
//              H = W^T W                                2 (nu N)^2 (nx N)
//              Cholesky of H; g = W^T q; one solve      (nu N)^3 / 3 + 2 (nu N)(nx N) + 2 (nu N)^2
//   riccati    each stage: B^T P, (B^T P) B, (B^T P) A  2 nu nx^2 + 2 nu^2 nx + 2 nu nx^2
//              Cholesky of H_uu, 12 solves              nu^3 / 3 + 2 nx nu^2
//              above stage 0: A^T P, (A^T P) A, H_ux^T K   4 nx^3 + 2 nx^2 nu
//              u_0 = K_0 x_0                            2 nu nx
// The free response, the transposes, the additions and the plant are not counted.
constexpr double flops_per_step(std::size_t horizon, method m) {
    const double N = static_cast<double>(horizon), nx = NX, nu = NU;
    if (m == method::condensed) {
        const double n = nu * N, r = nx * N;
        return 2 * nx * nx * n * (N - 1) + 2 * n * n * r + n * n * n / 3 + 2 * n * r + 2 * n * n;
    }
    const double stage = 2 * nu * nx * nx + 2 * nu * nu * nx + 2 * nu * nx * nx + nu * nu * nu / 3 +
                         2 * nx * nu * nu;
    const double above = 4 * nx * nx * nx + 2 * nx * nx * nu;
    return N * stage + (N - 1) * above + 2 * nu * nx;
}
// N = 1: condensed is H = W^T W (4 x 12 by 12 x 4), a 4 x 4 Cholesky, W^T q, one
// solve; riccati is stage 0 and u_0.
static_assert(flops_per_step(1, method::condensed) == 2.0 * 16 * 12 + 64.0 / 3 + 2.0 * 4 * 12 + 2.0 * 16);
static_assert(flops_per_step(1, method::riccati) ==
              2.0 * 4 * 144 + 2.0 * 16 * 12 + 2.0 * 4 * 144 + 64.0 / 3 + 2.0 * 12 * 16 + 2.0 * 4 * 12);

// The steps of the precision check: one period while the reference's work stays
// under 2 GFLOP, fewer above it, never under 5. condensed at N = 200 is about
// 3 GFLOP a step, and a software f128 reference (AArch64 Linux) runs at tens of
// MFLOP/s.
constexpr std::size_t reference_steps(double work) {
    const double f = 2e9 / work;
    if (f >= static_cast<double>(PERIOD)) return PERIOD;
    return f < 5 ? 5 : static_cast<std::size_t>(f);
}
static_assert(reference_steps(1e5) == PERIOD && reference_steps(1e9) == 5 &&
              reference_steps(2e6) == 1000);

// The measured replay's own cap, from the timed run's mean step: about a minute,
// never under 5 steps. A device riccati step is dispatch-bound (150 ms at N = 50 on
// a Jetson Orin Nano), so a 2000-step replay would take longer than the run.
constexpr std::size_t replay_cap(double step_ms) {
    const double f = 60e3 / step_ms;
    if (!(f < static_cast<double>(PERIOD))) return PERIOD;
    return f < 5 ? 5 : static_cast<std::size_t>(f);
}
static_assert(replay_cap(0.01) == PERIOD && replay_cap(150.0) == 400 && replay_cap(1e5) == 5);

using mx = std::array<double, NX * NX>;   // row-major 12 x 12
using bx = std::array<double, NX * NU>;   // row-major 12 x 4
using sx = std::array<double, NX>;

inline mx mat_mult(const mx& a, const mx& b) {
    mx c{};
    for (std::size_t i = 0; i < NX; ++i)
        for (std::size_t k = 0; k < NX; ++k)
            for (std::size_t j = 0; j < NX; ++j) c[i * NX + j] += a[i * NX + k] * b[k * NX + j];
    return c;
}

// The reference at one instant: the thrust and the ZYX Euler attitude that fly
// the figure-eight there, by differential flatness (the body z axis along
// f = a + g e3, and the yaw).
struct flat {
    double thrust, phi, theta, psi;
};

inline flat flat_at(double t, double w) {
    const double a[3] = {-8 * w * w * std::sin(w * t), -16 * w * w * std::sin(2 * w * t),
                         -0.5 * w * w * std::sin(w * t)};
    const double yaw = 0.8 * std::sin(w * t);
    const double f[3] = {a[0], a[1], a[2] + GRAVITY};
    const double fn = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    const double zb[3] = {f[0] / fn, f[1] / fn, f[2] / fn};
    const double xc[3] = {std::cos(yaw), std::sin(yaw), 0.0};
    double yb[3] = {zb[1] * xc[2] - zb[2] * xc[1], zb[2] * xc[0] - zb[0] * xc[2], zb[0] * xc[1] - zb[1] * xc[0]};
    const double yn = std::sqrt(yb[0] * yb[0] + yb[1] * yb[1] + yb[2] * yb[2]);
    for (double& c : yb) c /= yn;
    const double xb[3] = {yb[1] * zb[2] - yb[2] * zb[1], yb[2] * zb[0] - yb[0] * zb[2], yb[0] * zb[1] - yb[1] * zb[0]};
    // R = [xb yb zb].
    return {MASS * fn, std::atan2(yb[2], zb[2]), -std::asin(xb[2]), std::atan2(xb[1], xb[0])};
}

// The continuous model linearized at thrust T, attitude (phi, theta, psi) and body
// rates om, discretized over DT by the series of exp(A DT) and its integral:
//   p' = v
//   v' = (T / m) R(phi, theta, psi) e3 - g e3
//   (phi, theta, psi)' = E(phi, theta) om        (ZYX Euler-rate kinematics)
//   om' = I^-1 (tau - om x I om)
// The deviation inputs are the thrust and the torques; the reference torque
// keeps the reference rates.
inline void stage_model(double T, double phi, double theta, double psi, const std::array<double, 3>& om,
                 mx& Ad, bx& Bd) {
    const double cf = std::cos(phi), sf = std::sin(phi), ct = std::cos(theta), st = std::sin(theta),
                 cp = std::cos(psi), sp = std::sin(psi), tt = st / ct;
    // The body z axis R e3, and its derivatives by phi, theta and psi.
    const double z[3] = {cp * st * cf + sp * sf, sp * st * cf - cp * sf, ct * cf};
    const double dz[3][3] = {{-cp * st * sf + sp * cf, -sp * st * sf - cp * cf, -ct * sf},
                             {cp * ct * cf, sp * ct * cf, -st * cf},
                             {-sp * st * cf + cp * sf, cp * st * cf + sp * sf, 0.0}};
    // E(phi, theta), and the derivatives of E om by phi and theta.
    const double q = om[1], r = om[2];
    const double E[3][3] = {{1, sf * tt, cf * tt}, {0, cf, -sf}, {0, sf / ct, cf / ct}};
    const double dE_phi[3] = {(q * cf - r * sf) * tt, -q * sf - r * cf, (q * cf - r * sf) / ct};
    const double dE_theta[3] = {(q * sf + r * cf) / (ct * ct), 0.0, (q * sf + r * cf) * st / (ct * ct)};
    const double Iw[3] = {INERTIA[0] * om[0], INERTIA[1] * om[1], INERTIA[2] * om[2]};
    mx A{};
    double Bc[NX][NU] = {};
    for (std::size_t i = 0; i < 3; ++i) {
        A[i * NX + 3 + i] = 1.0;                                    // p' = v
        for (std::size_t j = 0; j < 3; ++j) A[(3 + i) * NX + 6 + j] = T / MASS * dz[j][i];   // v' by attitude
        A[(6 + i) * NX + 6] = dE_phi[i];                            // attitude' by attitude
        A[(6 + i) * NX + 7] = dE_theta[i];
        for (std::size_t j = 0; j < 3; ++j) A[(6 + i) * NX + 9 + j] = E[i][j];   // attitude' by rates
        Bc[3 + i][0] = z[i] / MASS;                                 // v' by thrust
        Bc[9 + i][1 + i] = 1.0 / INERTIA[i];                        // rates' by torque
    }
    // om' by om: -I^-1 ([om]x I - [I om]x), from d(om x I om) = om x I dom - I om x dom.
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) {
            const std::size_t i1 = (i + 1) % 3, i2 = (i + 2) % 3;
            // (om x (I dom))_i = om_i1 (I dom)_i2 - om_i2 (I dom)_i1, and the same for I om x dom.
            double d = 0;
            if (j == i2) d += om[i1] * INERTIA[i2] - Iw[i1];
            if (j == i1) d -= om[i2] * INERTIA[i1] - Iw[i2];
            A[(9 + i) * NX + 9 + j] = -d / INERTIA[i];
        }
    // Ad = sum (A DT)^k / k!, G = sum A^k DT^(k+1) / (k+1)!, to convergence.
    mx term{}, Ak{};
    for (std::size_t i = 0; i < NX; ++i) Ak[i * NX + i] = 1.0;
    mx G{};
    Ad = Ak;
    double scale = 1.0;   // DT^k / k!
    for (int k = 1; k <= 30; ++k) {
        Ak = mat_mult(Ak, A);
        scale *= DT / k;
        double big = 0;
        for (std::size_t i = 0; i < NX * NX; ++i) {
            term[i] = Ak[i] * scale;
            Ad[i] += term[i];
            big = std::max(big, std::fabs(term[i]));
        }
        if (big < 1e-20) break;
    }
    Ak = {};
    for (std::size_t i = 0; i < NX; ++i) Ak[i * NX + i] = 1.0;
    scale = DT;   // DT^(k+1) / (k+1)!
    for (std::size_t i = 0; i < NX * NX; ++i) G[i] = Ak[i] * scale;
    for (int k = 1; k <= 30; ++k) {
        Ak = mat_mult(Ak, A);
        scale *= DT / (k + 1);
        double big = 0;
        for (std::size_t i = 0; i < NX * NX; ++i) {
            G[i] += Ak[i] * scale;
            big = std::max(big, std::fabs(Ak[i] * scale));
        }
        if (big < 1e-22) break;
    }
    for (std::size_t i = 0; i < NX; ++i)
        for (std::size_t j = 0; j < NU; ++j) {
            double s = 0;
            for (std::size_t k = 0; k < NX; ++k) s += G[i * NX + k] * Bc[k][j];
            Bd[i * NU + j] = s;
        }
}

// The hover model's infinite-horizon cost: the Riccati recursion iterated to its
// fixed point, in double.
inline mx terminal_cost(bool& converged) {
    converged = true;
    mx A;
    bx B;
    stage_model(MASS * GRAVITY, 0, 0, 0, {0.0, 0.0, 0.0}, A, B);
    mx P{};
    for (std::size_t i = 0; i < NX; ++i) P[i * NX + i] = q_of(i);
    for (int it = 0; it < 200000; ++it) {
        // H_uu = R + B^T P B, H_ux = B^T P A; P' = Q + A^T P A - H_ux^T H_uu^-1 H_ux.
        double BtP[NU][NX] = {}, Huu[NU][NU] = {}, Hux[NU][NX] = {};
        for (std::size_t a = 0; a < NU; ++a)
            for (std::size_t j = 0; j < NX; ++j)
                for (std::size_t k = 0; k < NX; ++k) BtP[a][j] += B[k * NU + a] * P[k * NX + j];
        for (std::size_t a = 0; a < NU; ++a) {
            for (std::size_t b = 0; b < NU; ++b)
                for (std::size_t k = 0; k < NX; ++k) Huu[a][b] += BtP[a][k] * B[k * NU + b];
            Huu[a][a] += r_of(a);
            for (std::size_t j = 0; j < NX; ++j)
                for (std::size_t k = 0; k < NX; ++k) Hux[a][j] += BtP[a][k] * A[k * NX + j];
        }
        // H_uu^-1 H_ux by Gauss-Jordan on the 4 x 4 (symmetric positive definite).
        double M[NU][NU + NX];
        for (std::size_t a = 0; a < NU; ++a) {
            for (std::size_t b = 0; b < NU; ++b) M[a][b] = Huu[a][b];
            for (std::size_t j = 0; j < NX; ++j) M[a][NU + j] = Hux[a][j];
        }
        for (std::size_t c = 0; c < NU; ++c) {
            const double d = M[c][c];
            for (std::size_t j = 0; j < NU + NX; ++j) M[c][j] /= d;
            for (std::size_t r = 0; r < NU; ++r)
                if (r != c) {
                    const double f = M[r][c];
                    for (std::size_t j = 0; j < NU + NX; ++j) M[r][j] -= f * M[c][j];
                }
        }
        const mx AtPA = [&] {
            mx AtP{};
            for (std::size_t i = 0; i < NX; ++i)
                for (std::size_t j = 0; j < NX; ++j)
                    for (std::size_t k = 0; k < NX; ++k) AtP[i * NX + j] += A[k * NX + i] * P[k * NX + j];
            return mat_mult(AtP, A);
        }();
        mx Pn{};
        double change = 0, size = 0;
        for (std::size_t i = 0; i < NX; ++i)
            for (std::size_t j = 0; j < NX; ++j) {
                double s = AtPA[i * NX + j] + (i == j ? q_of(i) : 0.0);
                for (std::size_t a = 0; a < NU; ++a) s -= Hux[a][i] * M[a][NU + j];
                Pn[i * NX + j] = s;
            }
        for (std::size_t i = 0; i < NX; ++i)
            for (std::size_t j = 0; j < NX; ++j) {
                const double s = (Pn[i * NX + j] + Pn[j * NX + i]) / 2;
                change = std::max(change, std::fabs(s - P[i * NX + j]));
                size = std::max(size, std::fabs(s));
                P[i * NX + j] = s;
            }
        if (change <= 1e-13 * size) return P;
    }
    converged = false;
    return P;
}

// Stage k's model along the reference (k in one period), and the reference
// state there (position, velocity, attitude; the rates are left 0).
inline void stage_at(std::size_t k, mx& Ad, bx& Bd, sx& r) {
    using std::numbers::pi;
    const double w = 2 * pi / (static_cast<double>(PERIOD) * DT);
    const double t = static_cast<double>(k) * DT;
    const double p[3] = {8 * std::sin(w * t), 4 * std::sin(2 * w * t), 1.5 + 0.5 * std::sin(w * t)};
    const double v[3] = {8 * w * std::cos(w * t), 8 * w * std::cos(2 * w * t), 0.5 * w * std::cos(w * t)};
    const flat f = flat_at(t, w);
    // The reference body rates, from the Euler rates by central differences.
    const double h = 1e-4;
    const flat fa = flat_at(t - h, w), fb = flat_at(t + h, w);
    const double dphi = (fb.phi - fa.phi) / (2 * h), dtheta = (fb.theta - fa.theta) / (2 * h),
                 dpsi = (fb.psi - fa.psi) / (2 * h);
    const double cf = std::cos(f.phi), sf = std::sin(f.phi), ct = std::cos(f.theta), st = std::sin(f.theta);
    const std::array<double, 3> om{dphi - dpsi * st, dtheta * cf + dpsi * ct * sf, -dtheta * sf + dpsi * ct * cf};
    const double phi = f.phi, theta = f.theta, psi = f.psi;
    stage_model(f.thrust, phi, theta, psi, om, Ad, Bd);
    r = {};
    for (std::size_t i = 0; i < 3; ++i) {
        r[i] = p[i];
        r[3 + i] = v[i];
    }
    r[6] = phi;
    r[7] = theta;
    r[8] = psi;
}

/// The plant's disturbances, one stage at a time, from one generator in a fixed
/// order; restart() replays the period from the generator as it was at its
/// start, so the MCU, which has no room for a period, draws the host's.
class disturbances {
public:
    explicit disturbances(std::uint64_t seed) : gen_(seed), start_(gen_) {}
    sx next() {
        sx d{};
        for (std::size_t i = 0; i < 3; ++i) {
            d[3 + i] = SIGMA_V * n01_(gen_);
            d[9 + i] = SIGMA_W * n01_(gen_);
        }
        return d;
    }
    void restart() {
        gen_ = start_;
        n01_ = std::normal_distribution<double>(0.0, 1.0);
    }

private:
    std::mt19937_64 gen_, start_;
    std::normal_distribution<double> n01_{0.0, 1.0};
};

/// The plant: stage model A, B, the input, and the disturbance w, in double.
inline sx plant(const mx& A, const bx& B, const sx& w, const sx& x, const std::array<double, NU>& u) {
    sx y{};
    for (std::size_t i = 0; i < NX; ++i) {
        double s = w[i];
        for (std::size_t j = 0; j < NX; ++j) s += A[i * NX + j] * x[j];
        for (std::size_t j = 0; j < NU; ++j) s += B[i * NU + j] * u[j];
        y[i] = s;
    }
    return y;
}

/// Stage k's A_k, A_k^T, B_k and B_k^T in T, from its model in double.
template <typename M>
void stage_in(const mx& Ad, const bx& Bd, M& A, M& At, M& B, M& Bt) {
    using T = std::remove_cvref_t<decltype(A(0, 0))>;
    for (std::size_t i = 0; i < NX; ++i) {
        for (std::size_t j = 0; j < NX; ++j) {
            A(i, j) = T(Ad[i * NX + j]);
            At(j, i) = A(i, j);
        }
        for (std::size_t j = 0; j < NU; ++j) {
            B(i, j) = T(Bd[i * NU + j]);
            Bt(j, i) = B(i, j);
        }
    }
}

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

// ----------------------------------------------------------------------------
// The controller.

/// The controller, in T. Policy gives its slots and its failures (main.cpp's
/// header comment has the model); Stages gives stage k's A_k, A_k^T, B_k and
/// B_k^T in T (A(k), At(k), B(k), Bt(k), k counted from the start) and the
/// terminal cost (Qf()).
template <typename T, typename Policy, typename Stages>
class mpc {
public:
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    using input = std::array<double, NU>;

    mpc(Stages& st, method m, std::size_t horizon)
        : st_(st), m_(m), N_(horizon),
          A_(zeros<T>(NX, NX)), At_(zeros<T>(NX, NX)), B_(zeros<T>(NX, NU)), Bt_(zeros<T>(NU, NX)),
          P_(zeros<T>(m == method::riccati ? NX : 1, m == method::riccati ? NX : 1)),
          BtP_(zeros<T>(NU, NX)), AtP_(zeros<T>(NX, NX)), Huu_(zeros<T>(NU, NU)), Hux_(zeros<T>(NU, NX)),
          HuxT_(zeros<T>(NX, NU)), K_(zeros<T>(NU, NX)), T1_(zeros<T>(NX, NX)), T2_(zeros<T>(NX, NX)),
          cb_(zeros<T>(NU)), cx_(zeros<T>(NU)), x_(zeros<T>(NX)), u_(zeros<T>(NU)),
          su0_(zeros<T>(m == method::condensed ? NX : 1, m == method::condensed ? NU * horizon : 1)),
          su1_(zeros<T>(m == method::condensed ? NX : 1, m == method::condensed ? NU * horizon : 1)),
          Wm_(zeros<T>(m == method::condensed ? NX * horizon : 1, m == method::condensed ? NU * horizon : 1)),
          Wt_(zeros<T>(m == method::condensed ? NU * horizon : 1, m == method::condensed ? NX * horizon : 1)),
          H_(zeros<T>(m == method::condensed ? NU * horizon : 1, m == method::condensed ? NU * horizon : 1)),
          q_(zeros<T>(m == method::condensed ? NX * horizon : 1)),
          g_(zeros<T>(m == method::condensed ? NU * horizon : 1)),
          U_(zeros<T>(m == method::condensed ? NU * horizon : 1)) {
        for (std::size_t i = 0; i < NX; ++i) qh_[i] = T(std::sqrt(q_of(i)));
        // Q_f is full, so the condensed form weighs x_N by its Cholesky factor:
        // x_N^T Q_f x_N = |L^T x_N|^2.
        Lf_ = cholesky_lower(st.Qf());
    }

    /// u_0 for the deviation x at stage k.
    input solve(std::size_t k, const std::array<double, NX>& x) {
        return m_ == method::condensed ? condensed(k, x) : riccati(k, x);
    }

private:
    template <typename Dst>
    static void fill(Dst& d, const M& s) {
        for (std::size_t i = 0; i < s.num_rows(); ++i)
            for (std::size_t j = 0; j < s.num_cols(); ++j) d(i, j) = s(i, j);
    }

    // The lower Cholesky factor L of the terminal cost, Q_f = L L^T, in T.
    static std::array<T, NX * NX> cholesky_lower(const mx& Q) {
        std::array<double, NX * NX> L{};
        for (std::size_t j = 0; j < NX; ++j) {
            double d = Q[j * NX + j];
            for (std::size_t k = 0; k < j; ++k) d -= L[j * NX + k] * L[j * NX + k];
            if (!(d > 0)) Policy::fail("the terminal cost is not positive definite", 0);
            L[j * NX + j] = std::sqrt(d);
            for (std::size_t i = j + 1; i < NX; ++i) {
                double s = Q[i * NX + j];
                for (std::size_t k = 0; k < j; ++k) s -= L[i * NX + k] * L[j * NX + k];
                L[i * NX + j] = s / L[j * NX + j];
            }
        }
        std::array<T, NX * NX> out{};
        for (std::size_t i = 0; i < NX * NX; ++i) out[i] = T(L[i]);
        return out;
    }

    // Row block i of W: Q^1/2 x_{i+1}'s rows of S_u, or L^T's at the last stage
    // (x_N^T Q_f x_N = |L^T x_N|^2).
    template <typename Src, typename Dst>
    void weigh_rows(std::size_t i, Src& su, Dst& Wm) {
        const std::size_t n = NU * N_;
        if (i + 1 < N_) {
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < n; ++c) Wm(i * NX + r, c) = qh_[r] * su(r, c);
            return;
        }
        for (std::size_t r = 0; r < NX; ++r)
            for (std::size_t c = 0; c < n; ++c) {
                T s = T(0);
                for (std::size_t k = r; k < NX; ++k) s += Lf_[k * NX + r] * su(k, c);
                Wm(i * NX + r, c) = s;
            }
    }

    input condensed(std::size_t k0, const std::array<double, NX>& x0) {
        const std::size_t n = NU * N_;
        auto& Wm = Wm_.ref();
        // S_u's first row block: B_0 in columns 0..3.
        slot<M>* cur = &su0_;
        slot<M>* nxt = &su1_;
        {
            auto& s = cur->ref();
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < n; ++c) s(r, c) = T(0);
            const auto& B = st_.B(k0);
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < NU; ++c) s(r, c) = B(r, c);
            cur->push();
        }
        // The free response x_{i+1} = A_i x_i from x_0, weighted as W's rows are.
        std::array<T, NX> fr, fn;
        for (std::size_t r = 0; r < NX; ++r) fr[r] = T(x0[r]);
        auto advance_free = [&](std::size_t i) {
            const auto& A = st_.A(k0 + i);
            for (std::size_t r = 0; r < NX; ++r) {
                T s = T(0);
                for (std::size_t c = 0; c < NX; ++c) s += A(r, c) * fr[c];
                fn[r] = s;
            }
            fr = fn;
            auto& q = q_.ref();
            if (i + 1 < N_) {
                for (std::size_t r = 0; r < NX; ++r) q(i * NX + r) = qh_[r] * fr[r];
            } else {
                for (std::size_t r = 0; r < NX; ++r) {
                    T s = T(0);
                    for (std::size_t c = r; c < NX; ++c) s += Lf_[c * NX + r] * fr[c];
                    q(i * NX + r) = s;
                }
            }
        };
        advance_free(0);
        weigh_rows(0, cur->ref(), Wm);
        for (std::size_t i = 1; i < N_; ++i) {
            // S_u's rows for x_{i+1}: A_i times x_i's, plus B_i in columns 4i..4i+3.
            fill(A_.ref(), st_.A(k0 + i));
            A_.push();
            mtl::mult(A_.op(), cur->op(), nxt->op());
            nxt->pull();
            {
                auto& s = nxt->ref();
                const auto& B = st_.B(k0 + i);
                for (std::size_t r = 0; r < NX; ++r)
                    for (std::size_t c = 0; c < NU; ++c) s(r, NU * i + c) = B(r, c);
            }
            nxt->push();
            weigh_rows(i, nxt->ref(), Wm);
            advance_free(i);
            std::swap(cur, nxt);
        }
        {
            auto& Wt = Wt_.ref();
            for (std::size_t r = 0; r < NX * N_; ++r)
                for (std::size_t c = 0; c < n; ++c) Wt(c, r) = Wm(r, c);
        }
        Wm_.push();
        Wt_.push();
        q_.push();
        mtl::mult(Wt_.op(), Wm_.op(), H_.op());   // H = W^T W
        H_.pull();
        {
            auto& H = H_.ref();
            for (std::size_t i = 0; i < n; ++i) H(i, i) += T(r_of(i % NU));
        }
        H_.push();
        if (const int info = mtl::cholesky_factor(H_.op()); info != 0)
            Policy::fail("the Hessian is not positive definite", info);
        mtl::mult(Wt_.op(), q_.op(), g_.op());   // g = W^T q
        g_.pull();
        {
            auto& g = g_.ref();
            for (std::size_t i = 0; i < n; ++i) g(i) = -g(i);
        }
        g_.push();
        mtl::cholesky_solve(H_.op(), U_.op(), g_.op());
        U_.pull();
        input u;
        auto& U = U_.ref();
        for (std::size_t j = 0; j < NU; ++j) u[j] = static_cast<double>(U(j));
        return u;
    }

    input riccati(std::size_t k0, const std::array<double, NX>& x0) {
        {
            auto& P = P_.ref();
            for (std::size_t i = 0; i < NX; ++i)
                for (std::size_t j = 0; j < NX; ++j) P(i, j) = T(st_.Qf()[i * NX + j]);
        }
        P_.push();
        for (std::size_t s = N_; s-- > 0;) {
            const std::size_t k = k0 + s;
            fill(A_.ref(), st_.A(k));
            fill(B_.ref(), st_.B(k));
            fill(Bt_.ref(), st_.Bt(k));
            A_.push();
            B_.push();
            Bt_.push();
            mtl::mult(Bt_.op(), P_.op(), BtP_.op());   // B^T P
            mtl::mult(BtP_.op(), B_.op(), Huu_.op());  // B^T P B
            mtl::mult(BtP_.op(), A_.op(), Hux_.op());  // B^T P A
            Huu_.pull();
            {
                auto& Huu = Huu_.ref();
                for (std::size_t i = 0; i < NU; ++i) Huu(i, i) += T(r_of(i));
            }
            Huu_.push();
            if (const int info = mtl::cholesky_factor(Huu_.op()); info != 0)
                Policy::fail("H_uu is not positive definite", info);
            Hux_.pull();
            {
                auto& Hux = Hux_.ref();
                auto& K = K_.ref();
                for (std::size_t c = 0; c < NX; ++c) {   // K = -H_uu^-1 H_ux, column by column
                    auto& b = cb_.ref();
                    for (std::size_t i = 0; i < NU; ++i) b(i) = -Hux(i, c);
                    cb_.push();
                    mtl::cholesky_solve(Huu_.op(), cx_.op(), cb_.op());
                    cx_.pull();
                    auto& x = cx_.ref();
                    for (std::size_t i = 0; i < NU; ++i) K(i, c) = x(i);
                }
            }
            K_.push();
            if (s == 0) break;
            // P = Q + A^T P A + H_ux^T K
            fill(At_.ref(), st_.At(k));
            At_.push();
            {
                auto& Hux = Hux_.ref();
                auto& HuxT = HuxT_.ref();
                for (std::size_t i = 0; i < NU; ++i)
                    for (std::size_t j = 0; j < NX; ++j) HuxT(j, i) = Hux(i, j);
            }
            HuxT_.push();
            mtl::mult(At_.op(), P_.op(), AtP_.op());
            mtl::mult(AtP_.op(), A_.op(), T1_.op());
            mtl::mult(HuxT_.op(), K_.op(), T2_.op());
            T1_.pull();
            T2_.pull();
            {
                auto& P = P_.ref();
                auto& a = T1_.ref();
                auto& b = T2_.ref();
                for (std::size_t i = 0; i < NX; ++i)
                    for (std::size_t j = 0; j < NX; ++j) P(i, j) = a(i, j) + b(i, j) + (i == j ? T(q_of(i)) : T(0));
                for (std::size_t i = 0; i < NX; ++i)
                    for (std::size_t j = i + 1; j < NX; ++j) {
                        const T m = (P(i, j) + P(j, i)) / T(2);
                        P(i, j) = m;
                        P(j, i) = m;
                    }
            }
            P_.push();
        }
        {
            auto& x = x_.ref();
            for (std::size_t i = 0; i < NX; ++i) x(i) = T(x0[i]);
        }
        x_.push();
        mtl::mult(K_.op(), x_.op(), u_.op());   // u_0 = K_0 x_0
        u_.pull();
        input u;
        auto& uv = u_.ref();
        for (std::size_t j = 0; j < NU; ++j) u[j] = static_cast<double>(uv(j));
        return u;
    }

    template <typename C>
    using slot = typename Policy::template slot<C>;

    Stages& st_;
    method m_;
    std::size_t N_;
    std::array<T, NX> qh_{};
    std::array<T, NX * NX> Lf_{};
    slot<M> A_, At_, B_, Bt_, P_, BtP_, AtP_, Huu_, Hux_, HuxT_, K_, T1_, T2_;
    slot<V> cb_, cx_, x_, u_;
    slot<M> su0_, su1_, Wm_, Wt_, H_;
    slot<V> q_, g_, U_;
};

/// The slots of a controller whose matrices all live on the host.
template <typename C>
struct host_slot {
    C d;
    explicit host_slot(C init) : d(static_cast<C&&>(init)) {}
    C& op() { return d; }
    C& ref() { return d; }
    void push() {}
    void pull() {}
};

}  // namespace eaw::mpc_model
