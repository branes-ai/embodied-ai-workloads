#pragma once
// The model of eaw-posegraph (main.cpp): a synthetic 6-DoF pose graph, and one
// Gauss-Newton step of its least-squares problem, assembled into a sparse matrix of
// fixed pattern and solved by a sparse Cholesky-type factorization.
//
// The world. A robot walks a lattice of 1 m cells on 4 floors, like a parking
// garage: each step moves one cell forward, turns left or right (20%) or takes a
// ramp up or down a floor (10%), and turns away from the box's walls. The box is
// S x S cells on each floor, S = max(4, ceil(sqrt(N / 8))), so that the N poses
// visit each cell about twice. A true pose is its cell and heading, jittered by
// 5 cm and 0.05 rad on each axis, so the problem is a full 6-DoF one.
//
// The edges. Odometry between consecutive poses, and a loop closure from pose k
// to the earliest and to the latest earlier pose j < k - 10 in the same cell. Each
// measurement is the true relative pose, z_ij = (R_i^T (t_j - t_i), R_i^T R_j),
// with noise of SIGMA_T on its translation and SIGMA_R on its rotation (on the
// right). The start estimate is the odometry composed from the first pose (dead
// reckoning), so it drifts, and the loop closures pull it back.
//
// The problem. Pose 0 is fixed (the gauge); the unknowns are the 6 (N - 1)
// perturbations of the others, (rho, phi) for each pose: t <- t + R rho and
// R <- R Exp(phi). An edge's residual is
//
//   e_t = R_i^T (t_j - t_i) - t_z,   e_r = Log(R_z^T R_i^T R_j),
//
// weighted by Omega = diag(1/SIGMA_T^2 x 3, 1/SIGMA_R^2 x 3), with the Jacobians
// of SO(3) x R^3 at the right Jacobian's first order (J_r^-1(e_r) = I):
//
//   d e / d(rho_i, phi_i) = [ -I  [R_i^T (t_j - t_i)]x ;  0  -R_j^T R_i ]
//   d e / d(rho_j, phi_j) = [ R_i^T R_j  0 ;  0  I ]
//
// One step assembles H = sum J^T Omega J (6 x 6 blocks, both triangles, of the
// pattern made at construction) and b = sum J^T Omega e, solves H dx = -b, and
// retracts each pose by its dx. Everything after the world (the linearization, the
// assembly, the factorization, the solve and the retraction) is computed in T.
//
// The ordering is made once: AMD's and nested dissection's (MTL5's multilevel
// separators, as METIS's), whichever gives the factorization less work, as CHOLMOD
// chooses. Then a symbolic analysis, once, and per step the numeric factorization
// (--factor):
//
//   supernodal  MTL5's supernodal LDL^T (sparse/factorization/supernodal_ldlt.hpp)
//   simplicial  MTL5's up-looking L L^T (sparse/factorization/sparse_cholesky.hpp)
//   cholmod     CHOLMOD's supernodal L L^T, in double, with its own ordering, in a
//               build with MTL5_WITH_SUITESPARSE_CHOLMOD

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mtl/mat/compressed2D.hpp>
#include <mtl/sparse/factorization/sparse_cholesky.hpp>
#include <mtl/sparse/factorization/supernodal_ldlt.hpp>
#include <mtl/sparse/ordering/amd.hpp>
#include <mtl/sparse/ordering/nested_dissection.hpp>
#include <mtl/vec/dense_vector.hpp>
#if defined(MTL5_HAS_CHOLMOD)
#include <mtl/interface/cholmod.hpp>
#endif

namespace eaw::posegraph_model {

constexpr double SIGMA_T = 0.02;    // m, a measurement's translation noise
constexpr double SIGMA_R = 0.002;   // rad, its rotation noise
constexpr double JITTER_T = 0.05;   // m, a true pose's offset from its cell
constexpr double JITTER_R = 0.05;   // rad, its roll, pitch and yaw from the heading
constexpr std::size_t FLOORS = 4;
constexpr std::size_t CLOSURE_GAP = 10;   // a loop closure skips the last 10 poses

enum class factor { supernodal, simplicial, cholmod };

inline const char* to_string(factor f) {
    switch (f) {
    case factor::supernodal: return "supernodal";
    case factor::simplicial: return "simplicial";
    case factor::cholmod: return "cholmod";
    }
    return "?";
}

// ----------------------------------------------------------------------------
// SO(3) and poses, in any T: row-major 3 x 3 matrices.

template <typename T> using v3 = std::array<T, 3>;
template <typename T> using m3 = std::array<T, 9>;

template <typename T>
m3<T> identity3() {
    return {T(1), T(0), T(0), T(0), T(1), T(0), T(0), T(0), T(1)};
}

template <typename T>
m3<T> mul(const m3<T>& a, const m3<T>& b) {   // a b
    m3<T> c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            T s(0);
            for (int k = 0; k < 3; ++k) s += a[3 * i + k] * b[3 * k + j];
            c[3 * i + j] = s;
        }
    return c;
}

template <typename T>
m3<T> mul_tn(const m3<T>& a, const m3<T>& b) {   // a^T b
    m3<T> c{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            T s(0);
            for (int k = 0; k < 3; ++k) s += a[3 * k + i] * b[3 * k + j];
            c[3 * i + j] = s;
        }
    return c;
}

template <typename T>
v3<T> rot(const m3<T>& a, const v3<T>& v) {   // a v
    return {a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
            a[6] * v[0] + a[7] * v[1] + a[8] * v[2]};
}

template <typename T>
v3<T> rot_t(const m3<T>& a, const v3<T>& v) {   // a^T v
    return {a[0] * v[0] + a[3] * v[1] + a[6] * v[2], a[1] * v[0] + a[4] * v[1] + a[7] * v[2],
            a[2] * v[0] + a[5] * v[1] + a[8] * v[2]};
}

/// Exp(w), by Rodrigues' formula; its series below 1e-4 rad.
template <typename T>
m3<T> exp_so3(const v3<T>& w) {
    using std::cos;
    using std::sin;
    using std::sqrt;
    const T t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    T a, b;   // R = I + a [w]x + b [w]x^2
    if (t2 < T(1e-8)) {
        a = T(1) - t2 / T(6);
        b = T(0.5) - t2 / T(24);
    } else {
        const T t = sqrt(t2);
        a = sin(t) / t;
        b = (T(1) - cos(t)) / t2;
    }
    const m3<T> K{T(0), -w[2], w[1], w[2], T(0), -w[0], -w[1], w[0], T(0)};
    const m3<T> K2 = mul(K, K);
    m3<T> R = identity3<T>();
    for (int i = 0; i < 9; ++i) R[i] += a * K[i] + b * K2[i];
    return R;
}

/// Log(R), the rotation vector of R. A residual's rotation stays far from pi here;
/// one within 1e-3 rad of it throws, rather than return an ill-conditioned axis.
template <typename T>
v3<T> log_so3(const m3<T>& R) {
    using std::acos;
    using std::sin;
    const T c = std::clamp((R[0] + R[4] + R[8] - T(1)) / T(2), T(-1), T(1));
    const T t = acos(c);
    const v3<T> v{(R[7] - R[5]) / T(2), (R[2] - R[6]) / T(2), (R[3] - R[1]) / T(2)};
    if (t < T(1e-4)) {
        const T f = T(1) + t * t / T(6);   // t / sin(t)
        return {v[0] * f, v[1] * f, v[2] * f};
    }
    if (t > T(3.14059265358979)) throw std::domain_error("log_so3: a rotation within 1e-3 rad of pi");
    const T f = t / sin(t);
    return {v[0] * f, v[1] * f, v[2] * f};
}

template <typename T>
struct pose {
    m3<T> R = identity3<T>();
    v3<T> t{};
};

template <typename T, typename S>
pose<T> pose_cast(const pose<S>& p) {
    pose<T> q;
    for (int i = 0; i < 9; ++i) q.R[i] = static_cast<T>(p.R[i]);
    for (int i = 0; i < 3; ++i) q.t[i] = static_cast<T>(p.t[i]);
    return q;
}

// ----------------------------------------------------------------------------
// The world, in double, from a seed. Normals by Box-Muller over a 64-bit LCG's
// top bits (Knuth's MMIX constants), so every standard library draws the same
// world: std::normal_distribution's algorithm is the library's own.

class normals {
public:
    explicit normals(std::uint64_t seed) : s_(seed * 0x9E3779B97F4A7C15ull + 1) {}
    double uniform() {   // (0, 1)
        s_ = s_ * 6364136223846793005ull + 1442695040888963407ull;
        return (static_cast<double>(s_ >> 11) + 0.5) * 0x1.0p-53;
    }
    double next() {
        if (has_) {
            has_ = false;
            return cached_;
        }
        const double u = uniform(), v = uniform();
        const double r = std::sqrt(-2.0 * std::log(u)), a = 6.283185307179586 * v;
        cached_ = r * std::sin(a);
        has_ = true;
        return r * std::cos(a);
    }

private:
    std::uint64_t s_;
    double cached_ = 0;
    bool has_ = false;
};

struct edge {
    std::uint32_t i, j;   // from pose i to pose j
    pose<double> z;       // the measured relative pose
    bool closure;
};

struct world {
    std::size_t n = 0;                 // poses
    std::size_t side = 0;              // the box's cells a side, per floor
    std::vector<pose<double>> truth;
    std::vector<pose<double>> start;   // the odometry composed from pose 0
    std::vector<edge> edges;           // odometry first, in order, then the closures
    std::size_t closures = 0;
};

inline world make_world(std::size_t n, std::uint64_t seed) {
    if (n < 2) throw std::invalid_argument("a pose graph needs 2 poses or more");
    world W;
    W.n = n;
    W.side = std::max<std::size_t>(4, static_cast<std::size_t>(std::ceil(std::sqrt(n / 8.0))));
    const long S = static_cast<long>(W.side), F = static_cast<long>(FLOORS);
    normals g(seed);

    // The walk: cell (x, y, z) and heading h (yaw h pi / 2).
    struct cell { long x, y, z; int h; };
    static constexpr long dx[4] = {1, 0, -1, 0}, dy[4] = {0, 1, 0, -1};
    std::vector<cell> walk{{0, 0, 0, 0}};
    const auto inside = [&](long x, long y) { return x >= 0 && x < S && y >= 0 && y < S; };
    for (std::size_t k = 1; k < n; ++k) {
        cell c = walk.back();
        const double u = g.uniform();
        if (u < 0.1 && F > 1) {   // a ramp: up, or down at the top
            const long up = (c.z == F - 1) ? -1 : (c.z == 0 ? 1 : (g.uniform() < 0.5 ? 1 : -1));
            c.z += up;
        } else {
            if (u < 0.3) c.h = (c.h + (g.uniform() < 0.5 ? 1 : 3)) % 4;
            for (int turn : {0, 1, 3, 2}) {   // ahead, else right, left, back
                const int h = (c.h + turn) % 4;
                if (inside(c.x + dx[h], c.y + dy[h])) {
                    c.h = h;
                    break;
                }
            }
            c.x += dx[c.h];
            c.y += dy[c.h];
        }
        walk.push_back(c);
    }

    // The true poses.
    W.truth.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        const cell& c = walk[k];
        const double yaw = c.h * 1.5707963267948966;
        const m3<double> Rz{std::cos(yaw), -std::sin(yaw), 0, std::sin(yaw), std::cos(yaw), 0, 0, 0, 1};
        const v3<double> j{JITTER_R * g.next(), JITTER_R * g.next(), JITTER_R * g.next()};
        W.truth[k].R = k == 0 ? Rz : mul(Rz, exp_so3(j));
        W.truth[k].t = {static_cast<double>(c.x), static_cast<double>(c.y), static_cast<double>(c.z)};
        if (k > 0)
            for (double& v : W.truth[k].t) v += JITTER_T * g.next();
    }

    const auto measure = [&](std::size_t i, std::size_t j) {
        const pose<double>&a = W.truth[i], &b = W.truth[j];
        pose<double> z;
        const v3<double> d{b.t[0] - a.t[0], b.t[1] - a.t[1], b.t[2] - a.t[2]};
        z.t = rot_t(a.R, d);
        for (double& v : z.t) v += SIGMA_T * g.next();
        const v3<double> nr{SIGMA_R * g.next(), SIGMA_R * g.next(), SIGMA_R * g.next()};
        z.R = mul(mul_tn(a.R, b.R), exp_so3(nr));
        return z;
    };
    for (std::size_t k = 1; k < n; ++k)
        W.edges.push_back({static_cast<std::uint32_t>(k - 1), static_cast<std::uint32_t>(k), measure(k - 1, k), false});
    // The loop closures: pose k to the earliest and the latest earlier pose of its
    // cell, more than CLOSURE_GAP poses back.
    std::map<std::array<long, 3>, std::vector<std::size_t>> visits;
    for (std::size_t k = 0; k < n; ++k) {
        auto& seen = visits[{walk[k].x, walk[k].y, walk[k].z}];
        std::vector<std::size_t> to;
        for (std::size_t j : seen)
            if (j + CLOSURE_GAP < k) {
                to.push_back(j);   // the earliest
                break;
            }
        for (auto it = seen.rbegin(); it != seen.rend(); ++it)
            if (*it + CLOSURE_GAP < k) {
                if (to.empty() || to[0] != *it) to.push_back(*it);   // the latest
                break;
            }
        for (std::size_t j : to) {
            W.edges.push_back({static_cast<std::uint32_t>(j), static_cast<std::uint32_t>(k), measure(j, k), true});
            ++W.closures;
        }
        seen.push_back(k);
    }

    // The start: dead reckoning.
    W.start.resize(n);
    W.start[0] = W.truth[0];
    for (std::size_t k = 1; k < n; ++k) {
        const pose<double>& p = W.start[k - 1];
        const pose<double>& z = W.edges[k - 1].z;
        W.start[k].R = mul(p.R, z.R);
        const v3<double> d = rot(p.R, z.t);
        for (int i = 0; i < 3; ++i) W.start[k].t[i] = p.t[i] + d[i];
    }
    return W;
}

// ----------------------------------------------------------------------------
// The normal equations' pattern: 6 x 6 blocks over the unknown poses 1..N-1
// (variable v = pose - 1), both triangles, each row's blocks in column order.

struct pattern {
    std::size_t blocks = 0;                         // N - 1
    std::vector<std::vector<std::uint32_t>> nbr;    // nbr[a]: the block columns of block row a, sorted
    std::vector<std::size_t> starts, indices;       // the CSR pattern of the scalar matrix
    // Per edge: the position of each block in its block row (k_ii: i in nbr[i], ...),
    // or -1 for the fixed pose.
    struct slots { long ii, ij, ji, jj; };
    std::vector<slots> at;

    explicit pattern(const world& W) : blocks(W.n - 1), nbr(W.n - 1) {
        for (std::size_t a = 0; a < blocks; ++a) nbr[a].push_back(static_cast<std::uint32_t>(a));
        for (const edge& e : W.edges)
            if (e.i > 0 && e.j > 0) {
                nbr[e.i - 1].push_back(e.j - 1);
                nbr[e.j - 1].push_back(e.i - 1);
            }
        for (auto& r : nbr) {
            std::sort(r.begin(), r.end());
            r.erase(std::unique(r.begin(), r.end()), r.end());
        }
        const auto pos = [&](std::uint32_t a, std::uint32_t b) {
            const auto& r = nbr[a];
            return static_cast<long>(std::lower_bound(r.begin(), r.end(), b) - r.begin());
        };
        for (const edge& e : W.edges) {
            slots s{-1, -1, -1, -1};
            if (e.i > 0) s.ii = pos(e.i - 1, e.i - 1);
            if (e.j > 0) s.jj = pos(e.j - 1, e.j - 1);
            if (e.i > 0 && e.j > 0) {
                s.ij = pos(e.i - 1, e.j - 1);
                s.ji = pos(e.j - 1, e.i - 1);
            }
            at.push_back(s);
        }
        starts.assign(6 * blocks + 1, 0);
        for (std::size_t a = 0; a < blocks; ++a)
            for (int r = 0; r < 6; ++r) starts[6 * a + r + 1] = starts[6 * a + r] + 6 * nbr[a].size();
        indices.reserve(starts.back());
        for (std::size_t a = 0; a < blocks; ++a)
            for (int r = 0; r < 6; ++r)
                for (std::uint32_t b : nbr[a])
                    for (int c = 0; c < 6; ++c) indices.push_back(6 * static_cast<std::size_t>(b) + c);
    }

    std::size_t unknowns() const { return 6 * blocks; }
    std::size_t nnz() const { return starts.back(); }
    /// The value index of entry (r, c) of block (a, the k-th of its row).
    std::size_t entry(std::size_t a, long k, int r, int c) const {
        return starts[6 * a + r] + 6 * static_cast<std::size_t>(k) + c;
    }
};

template <typename T>
mtl::mat::compressed2D<T> zero_matrix(const pattern& P) {
    std::vector<T> zero(P.nnz(), T(0));
    return mtl::mat::compressed2D<T>(P.unknowns(), P.unknowns(), P.nnz(), P.starts.data(), P.indices.data(),
                                     zero.data());
}

/// The fill-reducing ordering of H's pattern, and the work of one step's
/// factorization and solve at it, in flops (an FMA counts two): sum_j c_j (c_j - 1)
/// for L's column counts c_j, the updates of an up-looking or supernodal
/// factorization alike, plus 4 nnz(L) for the two triangular solves. The
/// linearization and the assembly are left out.
struct ordering {
    std::vector<std::size_t> perm;   // perm[new] = old
    std::string name;
    std::size_t nnz_L = 0;
    double flops = 0;
};

/// An ordering already made, for the factorizations' symbolic analyses.
struct fixed_order {
    const std::vector<std::size_t>* perm;
    template <typename M>
    std::vector<std::size_t> operator()(const M&) const { return *perm; }
};

inline ordering order(const pattern& P) {
    const auto H = zero_matrix<double>(P);
    const auto measure = [&](std::vector<std::size_t> perm, const char* name) {
        ordering o{std::move(perm), name, 0, 0};
        const auto sym = mtl::sparse::factorization::sparse_cholesky_symbolic(H, fixed_order{&o.perm});
        o.nnz_L = sym.nnz_L;
        for (std::size_t c : sym.col_counts) o.flops += static_cast<double>(c) * static_cast<double>(c - 1);
        o.flops += 4.0 * static_cast<double>(sym.nnz_L);
        return o;
    };
    ordering amd = measure(mtl::sparse::ordering::amd{}(H), "AMD");
    ordering nd = measure(mtl::sparse::ordering::nested_dissection{}(H), "nested dissection");
    return nd.flops < amd.flops ? nd : amd;
}

// ----------------------------------------------------------------------------
// The solvers: a factorization of H's pattern, analysed once, then factor and
// solve each step. Policy::fail(what) reports a failure and does not return.

template <typename T, typename Policy>
class supernodal_solver {
public:
    supernodal_solver(const mtl::mat::compressed2D<T>& H, const ordering& o)
        : sym_(mtl::sparse::factorization::supernodal_ldlt_symbolic(H, fixed_order{&o.perm})) {}
    void solve(const mtl::mat::compressed2D<T>& H, mtl::vec::dense_vector<T>& x, const mtl::vec::dense_vector<T>& b) {
        const auto f = mtl::sparse::factorization::supernodal_ldlt_numeric(H, sym_);
        for (const T& d : f.diagonal())
            if (!(d > T(0))) Policy::fail("the normal equations are not positive definite (an LDL^T pivot <= 0)");
        f.solve(x, b);
    }

private:
    mtl::sparse::factorization::supernodal_symbolic sym_;
};

template <typename T, typename Policy>
class simplicial_solver {
public:
    simplicial_solver(const mtl::mat::compressed2D<T>& H, const ordering& o)
        : sym_(mtl::sparse::factorization::sparse_cholesky_symbolic(H, fixed_order{&o.perm})) {}
    void solve(const mtl::mat::compressed2D<T>& H, mtl::vec::dense_vector<T>& x, const mtl::vec::dense_vector<T>& b) {
        // sparse_cholesky_numeric throws std::runtime_error on a pivot that is not positive.
        const auto f = mtl::sparse::factorization::sparse_cholesky_numeric(H, sym_);
        f.solve(x, b);
    }

private:
    mtl::sparse::factorization::cholesky_symbolic sym_;
};

#if defined(MTL5_HAS_CHOLMOD)
template <typename T, typename Policy>
class cholmod_solver {
    static_assert(std::is_same_v<T, double>, "CHOLMOD's binding computes in double");

public:
    // Its own ordering; the supernodal L L^T always (CHOLMOD's default, CHOLMOD_AUTO,
    // would pick the simplicial one for a small or sparse factor).
    cholmod_solver(const mtl::mat::compressed2D<T>& H, const ordering&) {
        s_.common().supernodal = CHOLMOD_SUPERNODAL;
        s_.analyze(H);
        if (!s_.is_supernodal()) Policy::fail("CHOLMOD did not take the supernodal factorization");
    }
    void solve(const mtl::mat::compressed2D<T>& H, mtl::vec::dense_vector<T>& x, const mtl::vec::dense_vector<T>& b) {
        s_.factorize(H);   // throws std::runtime_error when H is not positive definite
        s_.solve(x, b);
    }

private:
    mtl::interface::cholmod_solver s_;
};
#endif

// ----------------------------------------------------------------------------
// Gauss-Newton in T with the solver Solver.

template <typename T>
using poses = std::vector<pose<T>>;

template <typename T, typename Solver>
class gauss_newton {
public:
    gauss_newton(const world& W, const pattern& P, const ordering& o)
        : W_(W), P_(P), H_(zero_matrix<T>(P)), b_(P.unknowns(), T(0)), x_(P.unknowns(), T(0)), solver_(H_, o) {
        for (const edge& e : W.edges) z_.push_back(pose_cast<T>(e.z));
    }

    /// One step from X, in place. Returns the cost before it, sum e^T Omega e.
    double step(poses<T>& X) {
        const double cost = assemble(X);
        solver_.solve(H_, x_, b_);
        for (std::size_t v = 0; v < P_.blocks; ++v) {   // dx = -x
            pose<T>& p = X[v + 1];
            const v3<T> rho{-x_[6 * v], -x_[6 * v + 1], -x_[6 * v + 2]};
            const v3<T> phi{-x_[6 * v + 3], -x_[6 * v + 4], -x_[6 * v + 5]};
            const v3<T> d = rot(p.R, rho);
            for (int i = 0; i < 3; ++i) p.t[i] += d[i];
            p.R = mul(p.R, exp_so3(phi));
        }
        return cost;
    }

    /// The cost at X, with no step.
    double cost(const poses<T>& X) const {
        double c = 0;
        for (std::size_t k = 0; k < W_.edges.size(); ++k) {
            const auto r = residual(X, k);
            c += weighted(r.e);
        }
        return c;
    }

    /// The last step's solution (the negated update), for a cross-check.
    const mtl::vec::dense_vector<T>& last_solution() const { return x_; }

private:
    struct linear {
        std::array<T, 6> e;
        v3<T> Rid;   // R_i^T (t_j - t_i)
        m3<T> RjRi;  // R_j^T R_i
        m3<T> RiRj;  // R_i^T R_j
    };

    linear residual(const poses<T>& X, std::size_t k) const {
        const edge& ed = W_.edges[k];
        const pose<T>&a = X[ed.i], &b = X[ed.j];
        const pose<T>& z = z_[k];
        linear l;
        const v3<T> d{b.t[0] - a.t[0], b.t[1] - a.t[1], b.t[2] - a.t[2]};
        l.Rid = rot_t(a.R, d);
        l.RiRj = mul_tn(a.R, b.R);
        l.RjRi = mul_tn(b.R, a.R);
        const v3<T> er = log_so3(mul_tn(z.R, l.RiRj));
        for (int i = 0; i < 3; ++i) {
            l.e[i] = l.Rid[i] - z.t[i];
            l.e[3 + i] = er[i];
        }
        return l;
    }

    static double weighted(const std::array<T, 6>& e) {
        double c = 0;
        for (int i = 0; i < 3; ++i) c += static_cast<double>(e[i]) * static_cast<double>(e[i]) / (SIGMA_T * SIGMA_T);
        for (int i = 3; i < 6; ++i) c += static_cast<double>(e[i]) * static_cast<double>(e[i]) / (SIGMA_R * SIGMA_R);
        return c;
    }

    double assemble(const poses<T>& X) {
        auto& h = H_.ref_data();
        std::fill(h.begin(), h.end(), T(0));
        for (std::size_t i = 0; i < b_.size(); ++i) b_[i] = T(0);
        const T wt = T(1.0 / (SIGMA_T * SIGMA_T)), wr = T(1.0 / (SIGMA_R * SIGMA_R));
        const std::array<T, 6> w{wt, wt, wt, wr, wr, wr};
        double cost = 0;
        using b66 = std::array<T, 36>;   // row-major 6 x 6
        for (std::size_t k = 0; k < W_.edges.size(); ++k) {
            const edge& ed = W_.edges[k];
            const linear l = residual(X, k);
            cost += weighted(l.e);
            // A = d e / d(rho_i, phi_i), B = d e / d(rho_j, phi_j).
            b66 A{}, B{};
            for (int r = 0; r < 3; ++r) {
                A[6 * r + r] = T(-1);
                B[6 * (3 + r) + 3 + r] = T(1);
                for (int c = 0; c < 3; ++c) {
                    A[6 * (3 + r) + 3 + c] = -l.RjRi[3 * r + c];
                    B[6 * r + c] = l.RiRj[3 * r + c];
                }
            }
            const v3<T>& s = l.Rid;   // [s]x in A's top right block
            A[6 * 0 + 4] = -s[2]; A[6 * 0 + 5] = s[1];
            A[6 * 1 + 3] = s[2];  A[6 * 1 + 5] = -s[0];
            A[6 * 2 + 3] = -s[1]; A[6 * 2 + 4] = s[0];
            const auto& at = P_.at[k];
            const auto add = [&](const b66& L, const b66& R, std::size_t row, long slot) {   // L^T Omega R
                for (int r = 0; r < 6; ++r)
                    for (int c = 0; c < 6; ++c) {
                        T sum(0);
                        for (int q = 0; q < 6; ++q) sum += L[6 * q + r] * w[q] * R[6 * q + c];
                        h[P_.entry(row, slot, r, c)] += sum;
                    }
            };
            const auto rhs = [&](const b66& L, std::size_t row) {   // L^T Omega e
                for (int r = 0; r < 6; ++r) {
                    T sum(0);
                    for (int q = 0; q < 6; ++q) sum += L[6 * q + r] * w[q] * l.e[q];
                    b_[6 * row + r] += sum;
                }
            };
            if (ed.i > 0) {
                add(A, A, ed.i - 1, at.ii);
                rhs(A, ed.i - 1);
            }
            if (ed.j > 0) {
                add(B, B, ed.j - 1, at.jj);
                rhs(B, ed.j - 1);
            }
            if (ed.i > 0 && ed.j > 0) {
                add(A, B, ed.i - 1, at.ij);
                add(B, A, ed.j - 1, at.ji);
            }
        }
        return cost;
    }

    const world& W_;
    const pattern& P_;
    std::vector<pose<T>> z_;
    mtl::mat::compressed2D<T> H_;
    mtl::vec::dense_vector<T> b_, x_;
    Solver solver_;
};

/// The largest differences of a step's solution x from the reference's r, both in
/// the reference's format R: each difference is taken in R and only then rounded to
/// double, so a difference below double's spacing still counts. big is the largest
/// |r|; translation is over the translation entries (0..2 of each pose's 6).
struct step_error {
    double big = 0, all = 0, translation = 0;
};

template <typename R>
step_error step_error_of(const std::vector<R>& x, const std::vector<R>& r) {
    using std::fabs;
    step_error e;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double d = static_cast<double>(fabs(x[i] - r[i]));
        e.big = std::max(e.big, static_cast<double>(fabs(r[i])));
        e.all = std::max(e.all, d);
        if (i % 6 < 3) e.translation = std::max(e.translation, d);
    }
    return e;
}

template <typename T>
poses<T> start_in(const world& W) {
    poses<T> X;
    for (const auto& p : W.start) X.push_back(pose_cast<T>(p));
    return X;
}

}  // namespace eaw::posegraph_model
