// eaw-mtt: one frame of a multi-target tracker, the ISR pipeline's tracking stage
// (issue 47): N constant-velocity Kalman filters, Mahalanobis gating of every
// track against every detection, and greedy nearest-neighbour association.
//
//   eaw-mtt --machine intel_core_i7_12700k --targets 32 --batch loop --format f64
//           --space host [--warmup 100] [--updates 1000 | --duration S] [--rate HZ]
//           [--seed 1] [--out result.json]
//
// Each target is a 6-state constant-velocity filter in the world frame,
// x = [p, v], measured as a geolocated position (3 rows) with noise SIGMA_Z.
// One update is one frame at 20 Hz:
//
//   predict    x = F x;  P = F P F^T + Q                            every track
//   innovation S = H P H^T + R (3 x 3), and its inverse A = S^-1     every track
//   gating     d2 = (z - H x)^T A (z - H x) for every track and every detection
//   associate  the gated pairs (d2 < GATE) by increasing d2, each track and each
//              detection used once (greedy global nearest neighbour), on the host
//   update     K = P H^T A;  x += K (z - H x);
//              P = (I - K H) P (I - K H)^T + K R K^T  (Joseph form)  each assigned track
//
// Each frame has a fixed number of detections, M = round(PD N) targets (a random
// subset, the rest missed) plus ceil(N / 4) clutter points, shuffled. The
// targets fly circles of different radii and centres in one common period, at
// a constant density: the area's side grows with sqrt(N), so the association is
// as hard at every N and only the work grows. The tracks start on the targets
// (from noisy truth) and are neither created nor deleted.
//
// --batch says how the N filters run:
//   loop     one small filter per track, as tracker code is usually written:
//            per track, two products for the predict, two for H P H^T, a 3 x 3
//            Cholesky and three solves for A, and one product A Y for its gating
//            against all M detections (Y = Z - h 1^T, 3 x M).
//   stacked  the parts where every track shares the model are a few large
//            products: the predict as P_v F^T, a block transpose on the host,
//            and (F P_i) F^T over the vertical stack of covariances (6N x 6);
//            H P H^T the same way (6N x 3, then 3N x 6); and the gating as one
//            product, N x 12 by 12 x M, from d2 = z^T A z - 2 (A h)^T z + h^T A h:
//            the rows [vec(A_i), -2 A_i h_i] by the columns [vec(z z^T); z]. The
//            3 x 3 inverses run on the host, since MTL5 has no batched
//            factorization. The coordinates are centred on the area, so the
//            expansion's terms stay within about 10^6 of d2's scale: in f32 its
//            rounding moves d2 by about 0.1, against a gate of 16.3.
//   Both modes update each assigned track with its own small products: a
//   batched gemm in MTL5 (the plan's first device prerequisite) would stack
//   those too.
//
// Spaces. host runs everything on the host. On a device backend MTL5 offers
// products, Cholesky and single right-hand-side solves, so the device spaces
// are a hybrid: those run on the device, and the additions, transposes, the
// inverses of stacked mode and the association on the host. device space copies
// what the host side needs each step; shared space works on the same buffers.
//
// X counts the device-capable work that ran: the products, and in loop mode the
// Cholesky factorizations and solves. The update runs for the tracks a frame
// assigns, so the work per update is the count over the run's frames divided by
// them, set after the run.
//
// The precision is a fresh tracker in this format and space against the same
// tracker on the host in a wider format, from the same inputs: the largest
// position difference, in metres, and the largest covariance error relative to
// the reference's largest entry. A different association in the two formats
// shows as a position difference of about a metre or more. The check runs one
// period (1000 frames) up to 64 targets, and fewer above in proportion to the
// reference's O(N^2) gating, never under 20 frames (reference_frames). The run
// fails if the tracks do not follow the targets: more than LOST_FRACTION of its
// track-frames off their targets (a position error over OFF_TARGET), or more than
// that fraction of the tracks off target at the timed run's last frame. A track
// that loses its target is never deleted or restarted, so it coasts away; an RMSE
// would fail a 1024-target run for two such tracks of 1024.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

namespace {

constexpr const char* usage =
    "eaw-mtt --machine ID [--targets N] [--batch loop|stacked] [--format f32|f64]\n"
    "        [--space host|device|shared] [--warmup W] [--updates U | --duration S] [--rate HZ]\n"
    "        [--seed K] [--out FILE]\n";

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

// ----------------------------------------------------------------------------
// The simulated world, in double.

struct world {
    std::size_t n = 0, m = 0;
    std::vector<std::array<double, NX>> x0;   // each track's start: noisy truth
    std::vector<std::vector<v3>> z;           // per frame: m detections
    std::vector<std::vector<v3>> truth;       // per frame: each target's position
};

world make_world(std::size_t n, std::uint64_t seed) {
    using std::numbers::pi;
    const double w = 2 * pi / (static_cast<double>(FRAMES) * DT);  // one circle per period
    const double side = 1000.0 * std::sqrt(static_cast<double>(n) / 64.0);  // constant density
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u(-1.0, 1.0), u01(0.0, 1.0);

    struct orbit { double cx, cy, h, r, phase, dir, zphase; };
    std::vector<orbit> o;
    for (std::size_t i = 0; i < n; ++i)
        o.push_back({0.45 * side * u(gen), 0.45 * side * u(gen), 40.0 * u(gen), 30.0 + 120.0 * u01(gen),
                     pi * u(gen), u(gen) < 0 ? -1.0 : 1.0, pi * u(gen)});
    auto pos = [&](const orbit& a, double t) {
        const double th = a.dir * w * t + a.phase;
        return v3{a.cx + a.r * std::cos(th), a.cy + a.r * std::sin(th), a.h + 5.0 * std::sin(w * t + a.zphase)};
    };
    auto vel = [&](const orbit& a, double t) {
        const double th = a.dir * w * t + a.phase;
        return v3{-a.r * a.dir * w * std::sin(th), a.r * a.dir * w * std::cos(th),
                  5.0 * w * std::cos(w * t + a.zphase)};
    };

    world W;
    W.n = n;
    W.m = detections(n);
    for (const orbit& a : o) {
        const v3 p = pos(a, 0), v = vel(a, 0);
        W.x0.push_back({p[0] + SIGMA_Z * n01(gen), p[1] + SIGMA_Z * n01(gen), p[2] + SIGMA_Z * n01(gen),
                        v[0] + n01(gen), v[1] + n01(gen), v[2] + n01(gen)});
    }
    const std::size_t seen = static_cast<std::size_t>(PD * static_cast<double>(n) + 0.5);
    std::vector<std::size_t> idx(n);
    for (std::size_t f = 0; f < FRAMES; ++f) {
        const double t = static_cast<double>(f + 1) * DT;  // frame f measures the state after it
        std::vector<v3> tr;
        for (const orbit& a : o) tr.push_back(pos(a, t));
        for (std::size_t i = 0; i < n; ++i) idx[i] = i;
        std::shuffle(idx.begin(), idx.end(), gen);
        std::vector<v3> z;
        for (std::size_t k = 0; k < seen; ++k) {
            const v3& p = tr[idx[k]];
            z.push_back({p[0] + SIGMA_Z * n01(gen), p[1] + SIGMA_Z * n01(gen), p[2] + SIGMA_Z * n01(gen)});
        }
        while (z.size() < W.m) z.push_back({0.5 * side * u(gen), 0.5 * side * u(gen), 50.0 * u(gen)});
        std::shuffle(z.begin(), z.end(), gen);
        W.z.push_back(std::move(z));
        W.truth.push_back(std::move(tr));
    }
    return W;
}

// ----------------------------------------------------------------------------
// A matrix or vector in the space S, as in eaw-eskf: op() is the operand the
// device operations take, ref() what the host reads and writes; in device space
// ref() is a host mirror that push() and pull() copy. MTL5's device operations are
// synchronous, so shared space needs no barrier.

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
// The tracker, in T and space S.

template <typename T, eaw::space S>
class tracker {
public:
    using M = mtl::mat::dense2D<T>;
    using V = mtl::vec::dense_vector<T>;
    using m33 = std::array<std::array<T, 3>, 3>;
    using m63 = std::array<std::array<T, 3>, NX>;

    tracker(const world& W, batching b)
        : W_(W), b_(b), n_(W.n), m_(W.m),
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
                P_.push_back(std::make_unique<slot<S, M>>(zeros<T>(NX, NX)));
                init(P_.back()->ref(), 0);
                P_.back()->push();
            }
        } else {
            for (std::size_t i = 0; i < n_; ++i) init(Pv_.ref(), NX * i);
            Pv_.push();
        }
    }

    /// One frame: predict, gate, associate and update.
    void step(std::size_t f) {
        const std::vector<v3>& z = W_.z[f % FRAMES];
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
                    throw std::runtime_error("S is not positive definite (pivot " + std::to_string(info) + ")");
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
            if (!(d > T(0))) throw std::runtime_error("S is not positive definite (pivot " + std::to_string(j + 1) + ")");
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

    const world& W_;
    batching b_;
    std::size_t n_, m_;
    std::vector<std::array<T, NX>> x_;
    slot<S, M> F_, Ft_, H_, Ht_;
    std::vector<m33> A_;
    std::vector<m63> PHt_;
    std::vector<std::array<T, 3>> h_;
    // loop mode
    std::vector<std::unique_ptr<slot<S, M>>> P_;
    slot<S, M> T1_, PHt1_, S3_, A3_, Y_, D_;
    slot<S, V> e_, s_;
    // stacked mode
    slot<S, M> Pv_, Av_, Ap_, C_, Cp_, Sv_, Wg_, Zg_, G_;
    // the update
    slot<S, M> Pi_, K_, Kt_, KH_, J_, Jt_, U1_, U2_, KKt_;
    slot<S, V> y_, dx_;
    std::vector<T> d2_;
    std::vector<std::tuple<T, std::size_t, std::size_t>> pairs_;
    std::vector<long> assigned_;
    std::vector<bool> taken_;
    std::size_t frames_ = 0;
    double flops_ = 0.0;
    bool pulled_ = false;   // stacked: the host mirror of the covariance stack is current
};

// The reference's format: double for f32, long double for f64.
template <typename T>
using reference_t = std::conditional_t<std::is_same_v<T, float>, double, long double>;

template <typename T>
const char* reference_format() {
    return std::is_same_v<reference_t<T>, double> ? "f64" : eaw::long_double_format();
}

template <typename T, eaw::space S>
eaw::precision error_of(const world& W, batching b, const std::string& format) {
    using R = reference_t<T>;
    tracker<T, S> f(W, b);
    tracker<R, eaw::space::host> ref(W, b);
    const std::size_t frames = reference_frames(W.n);
    double max_dp = 0.0, sq = 0.0;
    std::size_t differ = 0, off = 0;
    for (std::size_t k = 0; k < frames; ++k) {
        f.step(k);
        ref.step(k);
        for (std::size_t i = 0; i < W.n; ++i) {
            const auto p = f.position(i);
            const auto pr = ref.position(i);
            for (int r = 0; r < 3; ++r)
                max_dp = std::max(max_dp, static_cast<double>(std::fabs(static_cast<R>(p[r]) - pr[r])));
            if (f.assignment()[i] != ref.assignment()[i]) ++differ;
        }
        off += off_target(f, W.truth[k], sq);
    }
    const double rmse = std::sqrt(sq / static_cast<double>(frames * W.n));
    if (std::getenv("EAW_MTT_DEBUG"))
        std::cerr << "eaw-mtt: position RMSE " << rmse << " m; " << off << " of " << frames * W.n
                  << " track-frames off target; " << differ
                  << " associated differently from the reference\n";
    if (too_many_lost(off, frames * W.n))
        throw std::runtime_error("the tracks do not follow the targets: " + std::to_string(off) + " of " +
                                 std::to_string(frames * W.n) + " track-frames off target");
    R big = 0, err = 0;
    for (std::size_t i = 0; i < W.n; ++i) {
        const auto P = f.covariance(i);
        const auto Pr = ref.covariance(i);
        for (std::size_t r = 0; r < NX; ++r)
            for (std::size_t c = 0; c < NX; ++c) {
                if (!std::isfinite(static_cast<double>(P(r, c))) || !std::isfinite(static_cast<double>(Pr(r, c))))
                    throw std::runtime_error("a covariance is not finite after " + std::to_string(frames) + " frames");
                big = std::max(big, std::fabs(Pr(r, c)));
                err = std::max(err, std::fabs(static_cast<R>(P(r, c)) - Pr(r, c)));
            }
    }
    return eaw::precision{format, reference_format<T>(), max_dp,
                          static_cast<double>(big > 0 ? err / big : err),
                          "after " + std::to_string(frames) + " frames: max |P - P_ref| / max |P_ref| over "
                          "the tracks; abs: max position difference over those frames, m (" +
                              std::to_string(differ) + " of " + std::to_string(frames * W.n) +
                              " track-frames associated differently)"};
}

template <typename T, eaw::space S>
int run_mtt(eaw::options& o, eaw::description d, std::size_t n, batching b, std::uint64_t seed) {
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    const world W = make_world(n, seed);
    double work = 0.0;
    const auto t = [&] {  // the timed tracker is freed before the precision run builds two more
        tracker<T, S> f(W, b);
        std::size_t k = 0;
        double warm_flops = 0.0;  // the counter when the timed frames start
        const auto warm = static_cast<std::size_t>(sched.warmup);
        auto timing = eaw::run(sched, [&] {
            if (k == warm) warm_flops = f.flops();
            f.step(k++);
        });
        work = (f.flops() - warm_flops) / static_cast<double>(k - warm);  // the timed frames' mean
        // The timed tracker too must still follow the targets, at its last frame.
        double sq = 0.0;
        const std::size_t off = off_target(f, W.truth[(k - 1) % FRAMES], sq);
        if (std::getenv("EAW_MTT_DEBUG"))
            std::cerr << "eaw-mtt: " << off << " of " << n << " tracks off target after " << k << " frames\n";
        if (too_many_lost(off, n))
            throw std::runtime_error("the timed tracks do not follow the targets: " + std::to_string(off) + " of " +
                                     std::to_string(n) + " off target at frame " + std::to_string(k));
        return timing;
    }();
    d.work_per_update = work;
    const auto p = error_of<T, S>(W, b, d.format);
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

template <typename T>
int dispatch_space(eaw::options& o, const eaw::description& d, std::size_t n, batching b, std::uint64_t seed) {
    if (d.where == eaw::space::host) return run_mtt<T, eaw::space::host>(o, d, n, b, seed);
    if (d.where == eaw::space::copy)
        throw std::invalid_argument("mtt has no copy space: device space already copies every operand "
                                    "the host side touches");
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if constexpr (eaw::rt::template supports<T>) {
        switch (d.where) {
        case eaw::space::device: return run_mtt<T, eaw::space::device>(o, d, n, b, seed);
        case eaw::space::shared: return run_mtt<T, eaw::space::shared>(o, d, n, b, seed);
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
    d.workload = "mtt";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    d.format = o.str("format", "f64");
    d.where = eaw::parse_space(o.str("space", "host"));
    const long long n = o.integer("targets", 32);
    if (n < 1 || n > 4096) throw std::invalid_argument("--targets must be 1 to 4096");
    const std::string how = o.str("batch", "loop");
    batching b;
    if (how == "loop") b = batching::loop;
    else if (how == "stacked") b = batching::stacked;
    else throw std::invalid_argument("--batch: loop or stacked, not '" + how + "'");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const auto un = static_cast<std::size_t>(n);
    d.parameters = {{"targets", n}, {"batch", how}};
    d.input_shape = {NX * un, detections(un)};

    if (d.format == "f64") return dispatch_space<double>(o, d, un, b, seed);
    if (d.format == "f32") return dispatch_space<float>(o, d, un, b, seed);
    throw std::invalid_argument("--format: f32 or f64, not '" + d.format + "'");
} catch (const std::exception& e) {
    std::cerr << "eaw-mtt: " << e.what() << '\n' << usage;
    return 2;
}
