// eaw_mcu gemm: C = A B for square n x n matrices, as eaw-gemm runs it
// (workloads/gemm/main.cpp): the same inputs (mt19937_64, seed 1, uniform on
// [-1, 1]), MTL5's mult, and the same precision, the largest elementwise error
// relative to sum_k |a_ik b_kj|, over every entry. The reference is
// accumulated in double-double, since long double is f64 here.
#include "workloads.hpp"

#include <mtl/mat/dense2D.hpp>
#include <mtl/operation/mult.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace eaw_mcu {
namespace {

template <typename T>
mtl::mat::dense2D<T> random_matrix(std::size_t n, std::mt19937_64& gen) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    mtl::mat::dense2D<T> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = static_cast<T>(u(gen));
    return A;
}

template <typename T>
precision error_of(const mtl::mat::dense2D<T>& A, const mtl::mat::dense2D<T>& B,
                   const mtl::mat::dense2D<T>& C, std::size_t n) {
    precision p;
    p.norm = "elementwise, relative to sum_k |a_ik b_kj|";
    // Software double-double: minutes at n = 256, so a line between rows when due.
    heartbeat beat;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            if (j == 0 && beat.due())
                writef("eaw_mcu working precision row %u of %u\n", static_cast<unsigned>(i),
                       static_cast<unsigned>(n));
            dd ref;
            double mag = 0;
            for (std::size_t k = 0; k < n; ++k) {
                const dd t = two_prod(static_cast<double>(A(i, k)), static_cast<double>(B(k, j)));
                ref = add(ref, t);
                mag += std::fabs(t.hi);
            }
            const dd diff = add(ref, -static_cast<double>(C(i, j)));
            const double err = std::fabs(diff.hi + diff.lo);
            if (err > p.max_abs_error) p.max_abs_error = err;
            if (mag > 0 && err / mag > p.max_rel_error) p.max_rel_error = err / mag;
        }
    return p;
}

template <typename T>
void run_gemm(const char* format, std::size_t n, const schedule& sched, samples& s) {
    char params[48];
    std::snprintf(params, sizeof params, "\"n\": %u", static_cast<unsigned>(n));
    // Three n x n matrices plus the allocator's slack must fit: probe first, so
    // a size that does not fit is reported, not an abort.
    // In 64 bits: 3 n^2 sizeof(T) wraps a 32-bit size_t from n = 32768.
    const std::uint64_t need64 = 3ull * n * n * sizeof(T) + 4096;
    const std::size_t need = need64 > 0xFFFFFFFFull ? 0 : static_cast<std::size_t>(need64);
    if (void* probe = need ? std::malloc(need) : nullptr) {
        std::free(probe);
    } else {
        report_skipped("gemm", params, format, "the three matrices do not fit in RAM");
        return;
    }
    std::mt19937_64 gen(1);
    const mtl::mat::dense2D<T> A = random_matrix<T>(n, gen), B = random_matrix<T>(n, gen);
    mtl::mat::dense2D<T> C(n, n);
    run(sched, s, [&] { mtl::mult(A, B, C); });
    report("gemm", params, format, sched, s, error_of(A, B, C, n));
}

} // namespace

bool gemm(const char* format, std::size_t n, const schedule& sched, samples& s) {
    if (std::strcmp(format, "f32") == 0) run_gemm<float>(format, n, sched, s);
    else if (std::strcmp(format, "f64") == 0) run_gemm<double>(format, n, sched, s);
    else return false;
    return true;
}

} // namespace eaw_mcu
