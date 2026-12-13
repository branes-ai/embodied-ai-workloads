// eaw-gemm: C = A B for square n x n matrices, the phase 0 workload that proves
// the harness end to end (build, timing, result file, power, publishing).
//
//   eaw-gemm --machine intel_core_i7_12700k --n 256 --format f64 --space host
//            [--warmup 100] [--updates 1000 | --duration S] [--rate HZ]
//            [--seed 1] [--out result.json]
//
// The precision is the largest elementwise error of C against the same product
// in long double, relative to sum_k |a_ik b_kj| (the bound a dot product's
// rounding error scales with), over every entry for n <= 256 and 4096 sampled
// entries above.

#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <string>

#include <mtl/mtl.hpp>

#include <eaw/runner.hpp>

namespace {

constexpr const char* usage =
    "eaw-gemm --machine ID --n N [--format f32|f64] [--space host|device|shared|copy]\n"
    "         [--warmup W] [--updates U | --duration S] [--rate HZ] [--seed K] [--out FILE]\n";

template <typename T>
mtl::mat::dense2D<T> random_matrix(std::size_t n, std::mt19937_64& gen) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    mtl::mat::dense2D<T> A(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) A(i, j) = static_cast<T>(u(gen));
    return A;
}

template <typename T>
eaw::precision error_of(const mtl::mat::dense2D<T>& A, const mtl::mat::dense2D<T>& B,
                        const mtl::mat::dense2D<T>& C, std::size_t n, const std::string& format) {
    eaw::precision p{format, eaw::long_double_format(), 0.0, 0.0,
                     "elementwise, relative to sum_k |a_ik b_kj|"};
    auto check = [&](std::size_t i, std::size_t j) {
        long double ref = 0, mag = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const long double t = static_cast<long double>(A(i, k)) * static_cast<long double>(B(k, j));
            ref += t;
            mag += std::fabs(t);
        }
        const long double err = std::fabs(static_cast<long double>(C(i, j)) - ref);
        p.max_abs_error = std::max(p.max_abs_error, static_cast<double>(err));
        if (mag > 0) p.max_rel_error = std::max(p.max_rel_error, static_cast<double>(err / mag));
    };
    if (n <= 256) {
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) check(i, j);
    } else {
        std::mt19937_64 gen(12345);
        std::uniform_int_distribution<std::size_t> idx(0, n - 1);
        for (int s = 0; s < 4096; ++s) check(idx(gen), idx(gen));
    }
    return p;
}

template <typename T, eaw::space S>
int run_gemm(eaw::options& o, eaw::description d, std::size_t n, std::uint64_t seed) {
    using M = mtl::mat::dense2D<T>;
    const auto sched = eaw::schedule::from(o);
    const std::string out = o.str("out", "");
    o.check_all_used();

    std::mt19937_64 gen(seed);
    const M A = random_matrix<T>(n, gen), B = random_matrix<T>(n, gen);
    M C(n, n);
    auto dA = eaw::place<S>(A);
    auto dB = eaw::place<S>(B);
    auto dC = eaw::place<S>(C);

    auto update = [&] {
        if constexpr (S == eaw::space::copy) {
            mtl::copy(A, dA);
            mtl::copy(B, dB);
            mtl::mult(dA, dB, dC);
            mtl::copy(dC, C);
        } else {
            mtl::mult(dA, dB, dC);
        }
    };
    const auto t = eaw::run(sched, update);

    const M Cres = S == eaw::space::copy ? C : M(mtl::to_host(dC));
    const auto p = error_of(A, B, Cres, n, d.format);
    eaw::emit(eaw::result(d, sched, t, p), out);
    return 0;
}

template <typename T>
int dispatch_space(eaw::options& o, const eaw::description& d, std::size_t n, std::uint64_t seed) {
    if (d.where == eaw::space::host) return run_gemm<T, eaw::space::host>(o, d, n, seed);
#if defined(MTL5_HAS_DEVICE_BACKEND)
    // Only the types the runtime computes in (no f64 on Metal or Vulkan).
    if constexpr (eaw::rt::template supports<T>) {
        switch (d.where) {
        case eaw::space::device: return run_gemm<T, eaw::space::device>(o, d, n, seed);
        case eaw::space::shared: return run_gemm<T, eaw::space::shared>(o, d, n, seed);
        case eaw::space::copy: return run_gemm<T, eaw::space::copy>(o, d, n, seed);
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
    d.workload = "gemm";
    d.command = o.command();
    d.machine = o.str("machine", "");
    if (d.machine.empty()) throw std::invalid_argument("--machine is required (the hardware id)");
    d.format = o.str("format", "f64");
    d.where = eaw::parse_space(o.str("space", "host"));
    const long long n = o.integer("n", 256);
    if (n < 1) throw std::invalid_argument("--n must be positive");
    const auto seed = static_cast<std::uint64_t>(o.integer("seed", 1));
    const auto un = static_cast<std::size_t>(n);
    d.parameters = {{"n", n}};
    d.input_shape = {un, un};
    d.work_per_update = 2.0 * static_cast<double>(un) * static_cast<double>(un) * static_cast<double>(un);

    if (d.format == "f64") return dispatch_space<double>(o, d, un, seed);
    if (d.format == "f32") return dispatch_space<float>(o, d, un, seed);
    throw std::invalid_argument("--format: f32 or f64, not '" + d.format + "'");
} catch (const std::exception& e) {
    std::cerr << "eaw-gemm: " << e.what() << '\n' << usage;
    return 2;
}
