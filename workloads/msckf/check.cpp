// eaw-msckf-check: the MCU's msckf inputs are the host's (issue 79). The MCU
// firmware (firmware/eaw_mcu/msckf.cpp) holds one frame of the world at a time
// (frame_feed) and takes its start state from its flash, flattened to doubles;
// the host holds a whole period and makes the start state itself. This checks,
// bit for bit, that
//
//   - frame_feed's observations, over two periods and a restart, are make_world's;
//   - unflatten(flatten(s)) is s, for converged()'s snapshot;
//   - an f32 filter stepped on frame_feed from the flattened start state ends
//     with the covariance and position of one stepped on make_world's world.
//
// It prints "ok" and returns 0, or names the first difference and returns 1.
#include "msckf.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mk = eaw::msckf_model;

namespace {

struct policy {
    template <typename C>
    using slot = mk::host_slot<C>;
    [[noreturn]] static void not_positive_definite(const char* what, int pivot) {
        std::fprintf(stderr, "eaw-msckf-check: %s is not positive definite (pivot %d)\n", what, pivot);
        std::exit(1);
    }
    [[noreturn]] static void invalid(const char* what) {
        std::fprintf(stderr, "eaw-msckf-check: %s\n", what);
        std::exit(1);
    }
};

int failures = 0;

void differ(const char* what, std::size_t W, std::size_t L, std::size_t at) {
    if (failures++ < 10)
        std::fprintf(stderr, "eaw-msckf-check: W=%zu L=%zu: %s differs at %zu\n", W, L, what, at);
}

bool same(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }
bool same(float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0; }
bool same(long double a, long double b) { return same(static_cast<double>(a), static_cast<double>(b)) && a == b; }

void check(std::size_t W, std::size_t L, mk::elimination e) {
    const mk::world full = mk::make_world<policy>(W, L, 1);
    mk::frame_feed<policy> feed(W, L, 1);
    const mk::world& one = feed.get();
    for (std::size_t k = 0; k < mk::IMU_STEPS; ++k)
        for (int r = 0; r < 3; ++r)
            if (!same(one.imu[k].a_m[r], full.imu[k].a_m[r]) || !same(one.imu[k].w_m[r], full.imu[k].w_m[r]))
                differ("an IMU sample", W, L, k);
    // Two periods in order, then back to frame 3: the restart.
    std::vector<std::size_t> frames;
    for (std::size_t f = 0; f < 2 * mk::FRAMES; ++f) frames.push_back(f);
    frames.push_back(3);
    for (std::size_t f : frames) {
        feed.to(f);
        for (std::size_t j = 0; j < L; ++j)
            for (std::size_t i = 0; i < W; ++i)
                for (int c = 0; c < 2; ++c)
                    if (!same(one.obs(f, j, i, c), full.obs(f, j, i, c))) differ("an observation of frame", W, L, f);
    }

    const mk::snapshot s = mk::converged<policy>(full);
    std::vector<double> state, P;
    mk::flatten(s, state, P);
    const mk::snapshot u = mk::unflatten(W, s.frame, state.data(), P.data());
    if (u.frame != s.frame) differ("the snapshot's frame", W, L, u.frame);
    for (std::size_t i = 0; i < s.P.size(); ++i)
        if (!same(u.P[i], s.P[i])) differ("the snapshot's P", W, L, i);
    for (int r = 0; r < 3; ++r)
        if (!same(u.p[r], s.p[r]) || !same(u.v[r], s.v[r]) || !same(u.ba[r], s.ba[r]) || !same(u.bg[r], s.bg[r]))
            differ("the snapshot's nominal state", W, L, static_cast<std::size_t>(r));
    for (int r = 0; r < 4; ++r)
        if (!same(u.q[r], s.q[r])) differ("the snapshot's attitude", W, L, static_cast<std::size_t>(r));
    for (std::size_t i = 0; i < W; ++i)
        for (int r = 0; r < 4; ++r)
            if ((r < 3 && !same(u.cp[i][r], s.cp[i][r])) || !same(u.cq[i][r], s.cq[i][r]))
                differ("a clone of the snapshot", W, L, i);

    // A period and a bit, across the wrap, as the MCU steps it.
    const mk::snapshot start = mk::rounded<float>(u);
    mk::msckf<float, policy> a(full, e, mk::rounded<float>(s));
    mk::msckf<float, policy> b(one, e, start);
    for (std::size_t k = 0; k < mk::FRAMES + 10; ++k) {
        a.step(start.frame + k);
        feed.to(start.frame + k);
        b.step(start.frame + k);
    }
    const auto Pa = a.covariance(), Pb = b.covariance();
    for (std::size_t i = 0; i < a.dim(); ++i)
        for (std::size_t j = 0; j < a.dim(); ++j)
            if (!same(Pa(i, j), Pb(i, j))) differ("the filters' P", W, L, i * a.dim() + j);
    for (int r = 0; r < 3; ++r)
        if (!same(a.position()[r], b.position()[r])) differ("the filters' position", W, L, static_cast<std::size_t>(r));
}

}  // namespace

int main() {
    check(5, 20, mk::elimination::qr);       // compressed: 20 x 7 rows > 30
    check(4, 3, mk::elimination::qr);        // not compressed: 3 x 5 rows < 24
    check(5, 20, mk::elimination::schur);
    if (failures) {
        std::fprintf(stderr, "eaw-msckf-check: %d differences\n", failures);
        return 1;
    }
    std::puts("ok");
    return 0;
}
