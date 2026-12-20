// The multi-target tracker of eaw-mtt (main.cpp's header comment has the model)
// and its simulated targets, shared by the host workload and the MCU firmware
// (firmware/eaw_mcu, issue 79), so the MCU runs this tracker on these frames.
//
// Nothing here needs exceptions, threads or the runner. The tracker takes a
// Policy for its slots and for an innovation covariance that is not positive
// definite (the host throws; the MCU, without exceptions, reports and stops).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numbers>
#include <random>
#include <tuple>
#include <type_traits>
#include <vector>

#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/cholesky.hpp>
#include <mtl/operation/mult.hpp>
#include <mtl/vec/dense_vector.hpp>

namespace eaw::mtt_model {

constexpr std::size_t NX = 6;          // state per track: position, velocity
constexpr std::size_t NZ = 3;          // measurement per detection: position
constexpr std::size_t FRAMES = 1000;   // one period of the targets' motion
constexpr double DT = 1.0 / 20.0;      // frame rate, 20 Hz
constexpr double PD = 0.9;             // fraction of the targets detected each frame
constexpr double SIGMA_Z = 2.0;        // geolocation noise, m
constexpr double SIGMA_A = 2.0;        // process noise, white acceleration, m/s^2
constexpr double GATE = 16.27;         // chi-square, 3 degrees of freedom, 0.999
constexpr double OFF_TARGET = 10.0;      // a track this far from its target has lost it, m
constexpr double LOST_FRACTION = 0.01;   // more of the tracks (or track-frames) off target fails a run

// The tracks more than OFF_TARGET from their targets, and the squared error summed.
template <typename F>
std::size_t off_target(F& f, const std::vector<std::array<double, 3>>& truth, double& sq) {
    std::size_t off = 0;
    for (std::size_t i = 0; i < truth.size(); ++i) {
        const auto p = f.position(i);
        double e2 = 0.0;
        for (int r = 0; r < 3; ++r) {
            const double e = static_cast<double>(p[r]) - truth[i][r];
            e2 += e * e;
        }
        sq += e2;
        if (!(e2 <= OFF_TARGET * OFF_TARGET)) ++off;
    }
    return off;
}

inline bool too_many_lost(std::size_t off, std::size_t of) {
    return static_cast<double>(off) > LOST_FRACTION * static_cast<double>(of);
}

enum class batching { loop, stacked };

/// The detections per frame: round(PD N) targets plus ceil(N / 4) clutter points.
constexpr std::size_t detections(std::size_t n) {
    return static_cast<std::size_t>(PD * static_cast<double>(n) + 0.5) + (n + 3) / 4;
}
static_assert(detections(32) == 29 + 8 && detections(4) == 4 + 1);

/// The frames of the precision check: one period up to 64 targets, then fewer in
/// proportion to the O(N^2) gating, at least 20.
constexpr std::size_t reference_frames(std::size_t n) {
    if (n <= 64) return FRAMES;
    const double r = 64.0 / static_cast<double>(n);
    const auto s = static_cast<std::size_t>(static_cast<double>(FRAMES) * r * r);
    return s < 20 ? 20 : s;
}
static_assert(reference_frames(64) == 1000 && reference_frames(128) == 250 && reference_frames(1024) == 20);

using v3 = std::array<double, 3>;

/// What the tracker knows at the start: the counts and each track's start.
struct scene {
    std::size_t n = 0, m = 0;
    std::vector<std::array<double, NX>> x0;   // each track's start: noisy truth
};

/// The simulated targets, one frame at a time: circles of different radii and
/// centres in one common period, at a constant density, and each frame's
/// detections (a random subset of the targets plus clutter, shuffled), all drawn
/// from one generator in a fixed order. restart() returns to frame 0 with the
/// generator as it was there, so a replayed period repeats its frames exactly,
/// without holding them (the MCU has no room for a period).
class targets {
public:
    targets(std::size_t n, std::uint64_t seed)
        : gen_(seed), side_(1000.0 * std::sqrt(static_cast<double>(n) / 64.0)),  // constant density
          seen_(static_cast<std::size_t>(PD * static_cast<double>(n) + 0.5)), idx_(n) {
        using std::numbers::pi;
        for (std::size_t i = 0; i < n; ++i)
            o_.push_back({0.45 * side_ * u_(gen_), 0.45 * side_ * u_(gen_), 40.0 * u_(gen_),
                          30.0 + 120.0 * u01_(gen_), pi * u_(gen_), u_(gen_) < 0 ? -1.0 : 1.0, pi * u_(gen_)});
        W_.n = n;
        W_.m = detections(n);
        for (const orbit& a : o_) {
            const v3 p = pos(a, 0), v = vel(a, 0);
            W_.x0.push_back({p[0] + SIGMA_Z * n01_(gen_), p[1] + SIGMA_Z * n01_(gen_), p[2] + SIGMA_Z * n01_(gen_),
                             v[0] + n01_(gen_), v[1] + n01_(gen_), v[2] + n01_(gen_)});
        }
        start_gen_ = gen_;
        start_n01_ = n01_;
    }

    const scene& world() const { return W_; }

    /// Frame f's detections z and each target's position truth (f counts from
    /// the last restart): frame f measures the state after it.
    void next(std::vector<v3>& z, std::vector<v3>& truth) {
        const double t = static_cast<double>(f_ + 1) * DT;
        truth.clear();
        for (const orbit& a : o_) truth.push_back(pos(a, t));
        for (std::size_t i = 0; i < W_.n; ++i) idx_[i] = i;
        std::shuffle(idx_.begin(), idx_.end(), gen_);
        z.clear();
        for (std::size_t k = 0; k < seen_; ++k) {
            const v3& p = truth[idx_[k]];
            z.push_back({p[0] + SIGMA_Z * n01_(gen_), p[1] + SIGMA_Z * n01_(gen_), p[2] + SIGMA_Z * n01_(gen_)});
        }
        while (z.size() < W_.m) z.push_back({0.5 * side_ * u_(gen_), 0.5 * side_ * u_(gen_), 50.0 * u_(gen_)});
        std::shuffle(z.begin(), z.end(), gen_);
        ++f_;
    }

    /// Back to frame 0, with the generator as it was there.
    void restart() {
        gen_ = start_gen_;
        n01_ = start_n01_;
        f_ = 0;
    }

private:
    struct orbit { double cx, cy, h, r, phase, dir, zphase; };
    // One circle per period.
    static constexpr double W = 2 * std::numbers::pi / (static_cast<double>(FRAMES) * DT);

    static v3 pos(const orbit& a, double t) {
        const double th = a.dir * W * t + a.phase;
        return v3{a.cx + a.r * std::cos(th), a.cy + a.r * std::sin(th), a.h + 5.0 * std::sin(W * t + a.zphase)};
    }
    static v3 vel(const orbit& a, double t) {
        const double th = a.dir * W * t + a.phase;
        return v3{-a.r * a.dir * W * std::sin(th), a.r * a.dir * W * std::cos(th),
                  5.0 * W * std::cos(W * t + a.zphase)};
    }

    std::mt19937_64 gen_, start_gen_;
    std::normal_distribution<double> n01_{0.0, 1.0}, start_n01_{0.0, 1.0};
    std::uniform_real_distribution<double> u_{-1.0, 1.0}, u01_{0.0, 1.0};
    double side_;
    std::size_t seen_;
    std::vector<std::size_t> idx_;
    std::vector<orbit> o_;
    scene W_;
    std::size_t f_ = 0;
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

/// Symmetrize the n x n block at row r0 of P.
template <typename A>
void symmetrize(A& P, std::size_t r0, std::size_t n) {
    using T = std::remove_cvref_t<decltype(P(0, 0))>;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i + 1; j < n; ++j) {
            const T s = (P(r0 + i, j) + P(r0 + j, i)) / T(2);
            P(r0 + i, j) = s;
            P(r0 + j, i) = s;
        }
}

// ----------------------------------------------------------------------------
// The tracker.

/// The tracker, in T. Policy gives its slots and what to do when an innovation
/// covariance S is not positive definite (fail(info), info its pivot).
template <typename T, typename Policy>
class tracker {
public:
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    using m33 = std::array<std::array<T, 3>, 3>;
    using m63 = std::array<std::array<T, 3>, NX>;

    tracker(const scene& W, batching b)
        : b_(b), n_(W.n), m_(W.m),
          F_(zeros<T>(NX, NX)), Ft_(zeros<T>(NX, NX)), H_(zeros<T>(NZ, NX)), Ht_(zeros<T>(NX, NZ)),
          A_(n_), PHt_(n_), h_(n_),
          T1_(zeros<T>(NX, NX)), PHt1_(zeros<T>(NX, NZ)), S3_(zeros<T>(NZ, NZ)), A3_(zeros<T>(NZ, NZ)),
          Y_(zeros<T>(NZ, m_)), D_(zeros<T>(NZ, m_)), e_(zeros<T>(NZ)), s_(zeros<T>(NZ)),
          Pv_(zeros<T>(b == batching::stacked ? NX * n_ : 1, NX)),
          Av_(zeros<T>(b == batching::stacked ? NX * n_ : 1, NX)),
          Ap_(zeros<T>(b == batching::stacked ? NX * n_ : 1, NX)),
          C_(zeros<T>(b == batching::stacked ? NX * n_ : 1, NZ)),
          Cp_(zeros<T>(b == batching::stacked ? NZ * n_ : 1, NX)),
          Sv_(zeros<T>(b == batching::stacked ? NZ * n_ : 1, NZ)),
          Wg_(zeros<T>(b == batching::stacked ? n_ : 1, 12)),
          Zg_(zeros<T>(12, b == batching::stacked ? m_ : 1)),
          G_(zeros<T>(b == batching::stacked ? n_ : 1, b == batching::stacked ? m_ : 1)),
          Pi_(zeros<T>(NX, NX)), K_(zeros<T>(NX, NZ)), Kt_(zeros<T>(NZ, NX)), KH_(zeros<T>(NX, NX)),
          J_(zeros<T>(NX, NX)), Jt_(zeros<T>(NX, NX)), U1_(zeros<T>(NX, NX)), U2_(zeros<T>(NX, NX)),
          KKt_(zeros<T>(NX, NX)), y_(zeros<T>(NZ)), dx_(zeros<T>(NX)) {
        auto& F = F_.ref();
        auto& H = H_.ref();
        for (std::size_t i = 0; i < NX; ++i) F(i, i) = T(1);
        for (std::size_t r = 0; r < 3; ++r) {
            F(r, 3 + r) = T(DT);
            H(r, r) = T(1);
        }
        transpose(F, Ft_.ref(), 0, 0, NX, NX);
        transpose(H, Ht_.ref(), 0, 0, NZ, NX);
        F_.push();
        Ft_.push();
        H_.push();
        Ht_.push();

        x_.resize(n_);
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t k = 0; k < NX; ++k) x_[i][k] = T(W.x0[i][k]);
        // The start's uncertainty: the measurement's on position, 1 m/s on velocity.
        auto init = [](auto& P, std::size_t r0) {
            for (std::size_t k = 0; k < NX; ++k) P(r0 + k, k) = T(k < 3 ? SIGMA_Z * SIGMA_Z : 1.0);
        };
        if (b_ == batching::loop) {
            for (std::size_t i = 0; i < n_; ++i) {
                P_.push_back(std::make_unique<slot<M>>(zeros<T>(NX, NX)));
                init(P_.back()->ref(), 0);
                P_.back()->push();
            }
        } else {
            for (std::size_t i = 0; i < n_; ++i) init(Pv_.ref(), NX * i);
            Pv_.push();
        }
    }

    /// One frame, with its detections z: predict, gate, associate and update.
    void step(const std::vector<v3>& z) {
        predict();
        innovation();
        gate(z);
        associate();
        update(z);
        ++frames_;
        pulled_ = false;
    }

    std::size_t frames() const { return frames_; }
    double flops() const { return flops_; }
    std::array<T, 3> position(std::size_t i) const { return {x_[i][0], x_[i][1], x_[i][2]}; }
    const std::vector<long>& assignment() const { return assigned_; }

    /// Track i's covariance, on the host.
    M covariance(std::size_t i) {
        M out(NX, NX);
        if (b_ == batching::loop) {
            P_[i]->pull();
            auto& P = P_[i]->ref();
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < NX; ++c) out(r, c) = P(r, c);
        } else {
            if (!pulled_) {  // one pull of the stack per frame, however many tracks are read
                Pv_.pull();
                pulled_ = true;
            }
            auto& P = Pv_.ref();
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < NX; ++c) out(r, c) = P(NX * i + r, c);
        }
        return out;
    }

private:
    template <typename A, typename B>
    static void transpose(A& src, B& dst, std::size_t r0, std::size_t d0, std::size_t rows, std::size_t cols) {
        // dst rows d0.. take src's block at rows r0.., transposed.
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < cols; ++j) dst(d0 + j, i) = src(r0 + i, j);
    }

    void mult(auto& a, auto& b, auto& c, std::size_t m, std::size_t k, std::size_t n) {
        mtl::mult(a, b, c);
        flops_ += 2.0 * static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
    }

    void add_q(auto& P, std::size_t r0) {
        const double s2 = SIGMA_A * SIGMA_A;
        const T qp = T(DT * DT * DT * DT / 4 * s2), qpv = T(DT * DT * DT / 2 * s2), qv = T(DT * DT * s2);
        for (std::size_t r = 0; r < 3; ++r) {
            P(r0 + r, r) += qp;
            P(r0 + r, 3 + r) += qpv;
            P(r0 + 3 + r, r) += qpv;
            P(r0 + 3 + r, 3 + r) += qv;
        }
        symmetrize(P, r0, NX);
    }

    void predict() {
        for (auto& x : x_)
            for (std::size_t r = 0; r < 3; ++r) x[r] += T(DT) * x[3 + r];
        if (b_ == batching::loop) {
            for (std::size_t i = 0; i < n_; ++i) {
                auto& P = *P_[i];
                mult(P.op(), Ft_.op(), T1_.op(), NX, NX, NX);
                mult(F_.op(), T1_.op(), P.op(), NX, NX, NX);
                P.pull();
                add_q(P.ref(), 0);
                P.push();
            }
            return;
        }
        // A = P_v F^T: block i is P_i F^T = (F P_i)^T. Transposed, it is F P_i, and
        // (F P_i) F^T over the stack is the new P_v.
        mult(Pv_.op(), Ft_.op(), Av_.op(), NX * n_, NX, NX);
        Av_.pull();
        for (std::size_t i = 0; i < n_; ++i) transpose(Av_.ref(), Ap_.ref(), NX * i, NX * i, NX, NX);
        Ap_.push();
        mult(Ap_.op(), Ft_.op(), Pv_.op(), NX * n_, NX, NX);
        Pv_.pull();
        for (std::size_t i = 0; i < n_; ++i) add_q(Pv_.ref(), NX * i);
        Pv_.push();
    }

    /// S_i = H P_i H^T + R, its inverse A_i, and P_i H^T for the update.
    void innovation() {
        const T rz = T(SIGMA_Z * SIGMA_Z);
        for (std::size_t i = 0; i < n_; ++i) h_[i] = {x_[i][0], x_[i][1], x_[i][2]};
        if (b_ == batching::loop) {
            for (std::size_t i = 0; i < n_; ++i) {
                mult(P_[i]->op(), Ht_.op(), PHt1_.op(), NX, NX, NZ);
                mult(H_.op(), PHt1_.op(), S3_.op(), NZ, NX, NZ);
                PHt1_.pull();
                S3_.pull();
                auto& Sm = S3_.ref();
                for (std::size_t r = 0; r < NZ; ++r) Sm(r, r) += rz;
                symmetrize(Sm, 0, NZ);
                S3_.push();
                if (const int info = mtl::cholesky_factor(S3_.op()); info != 0)
                    Policy::not_positive_definite(info);
                flops_ += 9.0;  // n^3 / 3
                for (std::size_t k = 0; k < NZ; ++k) {  // A's columns: S^-1 e_k
                    auto& e = e_.ref();
                    for (std::size_t r = 0; r < NZ; ++r) e(r) = T(r == k ? 1 : 0);
                    e_.push();
                    mtl::cholesky_solve(S3_.op(), s_.op(), e_.op());
                    flops_ += 18.0;  // 2 n^2
                    s_.pull();
                    for (std::size_t r = 0; r < NZ; ++r) A_[i][r][k] = s_.ref()(r);
                }
                for (std::size_t r = 0; r < NX; ++r)
                    for (std::size_t c = 0; c < NZ; ++c) PHt_[i][r][c] = PHt1_.ref()(r, c);
            }
            return;
        }
        // C = P_v H^T: block i is P_i H^T. Its transpose H P_i, stacked, times H^T is
        // the stack of H P_i H^T.
        mult(Pv_.op(), Ht_.op(), C_.op(), NX * n_, NX, NZ);
        C_.pull();
        for (std::size_t i = 0; i < n_; ++i) transpose(C_.ref(), Cp_.ref(), NX * i, NZ * i, NX, NZ);
        Cp_.push();
        mult(Cp_.op(), Ht_.op(), Sv_.op(), NZ * n_, NX, NZ);
        Sv_.pull();
        auto& Sv = Sv_.ref();
        auto& C = C_.ref();
        for (std::size_t i = 0; i < n_; ++i) {
            for (std::size_t r = 0; r < NZ; ++r) Sv(NZ * i + r, r) += rz;
            symmetrize(Sv, NZ * i, NZ);
            A_[i] = inverse3(Sv, NZ * i);
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < NZ; ++c) PHt_[i][r][c] = C(NX * i + r, c);
        }
    }

    /// The inverse of the symmetric positive definite 3 x 3 block at row r0, on the
    /// host: by its Cholesky factor L, A = L^-T L^-1.
    m33 inverse3(auto& Sm, std::size_t r0) {
        using std::sqrt;
        T L[3][3] = {};
        for (std::size_t j = 0; j < 3; ++j) {
            T d = Sm(r0 + j, j);
            for (std::size_t k = 0; k < j; ++k) d -= L[j][k] * L[j][k];
            if (!(d > T(0))) Policy::not_positive_definite(static_cast<int>(j + 1));
            L[j][j] = sqrt(d);
            for (std::size_t i = j + 1; i < 3; ++i) {
                T s = Sm(r0 + i, j);
                for (std::size_t k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
                L[i][j] = s / L[j][j];
            }
        }
        T Li[3][3] = {};  // L^-1, lower triangular
        for (std::size_t j = 0; j < 3; ++j) {
            Li[j][j] = T(1) / L[j][j];
            for (std::size_t i = j + 1; i < 3; ++i) {
                T s = T(0);
                for (std::size_t k = j; k < i; ++k) s -= L[i][k] * Li[k][j];
                Li[i][j] = s / L[i][i];
            }
        }
        m33 A{};
        for (std::size_t r = 0; r < 3; ++r)
            for (std::size_t c = 0; c < 3; ++c) {
                T s = T(0);
                for (std::size_t k = std::max(r, c); k < 3; ++k) s += Li[k][r] * Li[k][c];
                A[r][c] = s;
            }
        return A;
    }

    /// d2_ij for every track i and detection j, into d2_ (n x m, row-major).
    void gate(const std::vector<v3>& z) {
        d2_.assign(n_ * m_, T(0));
        if (b_ == batching::loop) {
            for (std::size_t i = 0; i < n_; ++i) {
                auto& Y = Y_.ref();
                for (std::size_t j = 0; j < m_; ++j)
                    for (std::size_t r = 0; r < NZ; ++r) Y(r, j) = T(z[j][r]) - h_[i][r];
                auto& A = A3_.ref();
                for (std::size_t r = 0; r < NZ; ++r)
                    for (std::size_t c = 0; c < NZ; ++c) A(r, c) = A_[i][r][c];
                Y_.push();
                A3_.push();
                mult(A3_.op(), Y_.op(), D_.op(), NZ, NZ, m_);
                D_.pull();
                auto& D = D_.ref();
                for (std::size_t j = 0; j < m_; ++j) {
                    T s = T(0);
                    for (std::size_t r = 0; r < NZ; ++r) s += Y(r, j) * D(r, j);
                    d2_[i * m_ + j] = s;
                }
            }
            return;
        }
        // d2 = z^T A z - 2 (A h)^T z + h^T A h: the rows [vec(A_i), -2 A_i h_i] by
        // the columns [vec(z_j z_j^T); z_j], plus h_i^T A_i h_i.
        auto& Zg = Zg_.ref();
        for (std::size_t j = 0; j < m_; ++j) {
            for (std::size_t r = 0; r < 3; ++r) {
                for (std::size_t c = 0; c < 3; ++c) Zg(3 * r + c, j) = T(z[j][r]) * T(z[j][c]);
                Zg(9 + r, j) = T(z[j][r]);
            }
        }
        auto& Wg = Wg_.ref();
        std::vector<T> hah(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            const auto& A = A_[i];
            const auto& h = h_[i];
            T q = T(0);
            for (std::size_t r = 0; r < 3; ++r) {
                T ah = T(0);
                for (std::size_t c = 0; c < 3; ++c) {
                    Wg(i, 3 * r + c) = A[r][c];
                    ah += A[r][c] * h[c];
                }
                Wg(i, 9 + r) = T(-2) * ah;
                q += h[r] * ah;
            }
            hah[i] = q;
        }
        Zg_.push();
        Wg_.push();
        mult(Wg_.op(), Zg_.op(), G_.op(), n_, 12, m_);
        G_.pull();
        auto& G = G_.ref();
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t j = 0; j < m_; ++j) d2_[i * m_ + j] = G(i, j) + hah[i];
    }

    /// Greedy global nearest neighbour: the gated pairs by increasing d2.
    void associate() {
        pairs_.clear();
        for (std::size_t i = 0; i < n_; ++i)
            for (std::size_t j = 0; j < m_; ++j)
                if (const T d = d2_[i * m_ + j]; d < T(GATE)) pairs_.push_back({d, i, j});
        std::sort(pairs_.begin(), pairs_.end());
        assigned_.assign(n_, -1);
        taken_.assign(m_, false);
        for (const auto& [d, i, j] : pairs_) {
            if (assigned_[i] >= 0 || taken_[j]) continue;
            assigned_[i] = static_cast<long>(j);
            taken_[j] = true;
        }
    }

    void update(const std::vector<v3>& z) {
        const T rz = T(SIGMA_Z * SIGMA_Z);
        for (std::size_t i = 0; i < n_; ++i) {
            if (assigned_[i] < 0) continue;
            const v3& zj = z[static_cast<std::size_t>(assigned_[i])];
            // K = P H^T A
            auto& PHt = PHt1_.ref();
            auto& A = A3_.ref();
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < NZ; ++c) PHt(r, c) = PHt_[i][r][c];
            for (std::size_t r = 0; r < NZ; ++r)
                for (std::size_t c = 0; c < NZ; ++c) A(r, c) = A_[i][r][c];
            PHt1_.push();
            A3_.push();
            mult(PHt1_.op(), A3_.op(), K_.op(), NX, NZ, NZ);
            // dx = K y
            auto& y = y_.ref();
            for (std::size_t r = 0; r < NZ; ++r) y(r) = T(zj[r]) - h_[i][r];
            y_.push();
            mult(K_.op(), y_.op(), dx_.op(), NX, NZ, 1);
            dx_.pull();
            for (std::size_t r = 0; r < NX; ++r) x_[i][r] += dx_.ref()(r);
            // P = (I - K H) P (I - K H)^T + K R K^T
            K_.pull();
            transpose(K_.ref(), Kt_.ref(), 0, 0, NX, NZ);
            Kt_.push();
            mult(K_.op(), H_.op(), KH_.op(), NX, NZ, NX);
            mult(K_.op(), Kt_.op(), KKt_.op(), NX, NZ, NX);
            KH_.pull();
            auto& J = J_.ref();
            for (std::size_t r = 0; r < NX; ++r)
                for (std::size_t c = 0; c < NX; ++c) J(r, c) = T(r == c ? 1 : 0) - KH_.ref()(r, c);
            transpose(J, Jt_.ref(), 0, 0, NX, NX);
            J_.push();
            Jt_.push();
            auto& Pslot = b_ == batching::loop ? *P_[i] : Pi_;
            if (b_ == batching::stacked) {
                auto& P = Pi_.ref();
                for (std::size_t r = 0; r < NX; ++r)
                    for (std::size_t c = 0; c < NX; ++c) P(r, c) = Pv_.ref()(NX * i + r, c);
                Pi_.push();
            }
            mult(J_.op(), Pslot.op(), U1_.op(), NX, NX, NX);
            mult(U1_.op(), Jt_.op(), U2_.op(), NX, NX, NX);
            U2_.pull();
            KKt_.pull();
            auto& U2 = U2_.ref();
            auto& KKt = KKt_.ref();
            if (b_ == batching::loop) {
                auto& P = Pslot.ref();
                for (std::size_t r = 0; r < NX; ++r)
                    for (std::size_t c = 0; c < NX; ++c) P(r, c) = U2(r, c) + rz * KKt(r, c);
                symmetrize(P, 0, NX);
                Pslot.push();
            } else {
                auto& P = Pv_.ref();
                for (std::size_t r = 0; r < NX; ++r)
                    for (std::size_t c = 0; c < NX; ++c) P(NX * i + r, c) = U2(r, c) + rz * KKt(r, c);
                symmetrize(P, NX * i, NX);
            }
        }
        if (b_ == batching::stacked) Pv_.push();
    }

    template <typename C>
    using slot = typename Policy::template slot<C>;

    batching b_;
    std::size_t n_, m_;
    std::vector<std::array<T, NX>> x_;
    slot<M> F_, Ft_, H_, Ht_;
    std::vector<m33> A_;
    std::vector<m63> PHt_;
    std::vector<std::array<T, 3>> h_;
    // loop mode
    std::vector<std::unique_ptr<slot<M>>> P_;
    slot<M> T1_, PHt1_, S3_, A3_, Y_, D_;
    slot<V> e_, s_;
    // stacked mode
    slot<M> Pv_, Av_, Ap_, C_, Cp_, Sv_, Wg_, Zg_, G_;
    // the update
    slot<M> Pi_, K_, Kt_, KH_, J_, Jt_, U1_, U2_, KKt_;
    slot<V> y_, dx_;
    std::vector<T> d2_;
    std::vector<std::tuple<T, std::size_t, std::size_t>> pairs_;
    std::vector<long> assigned_;
    std::vector<bool> taken_;
    std::size_t frames_ = 0;
    double flops_ = 0.0;
    bool pulled_ = false;   // stacked: the host mirror of the covariance stack is current
};

/// The slots of a tracker whose matrices all live on the host.
template <typename C>
struct host_slot {
    C d;
    explicit host_slot(C init) : d(static_cast<C&&>(init)) {}
    C& op() { return d; }
    C& ref() { return d; }
    void push() {}
    void pull() {}
};

}  // namespace eaw::mtt_model
