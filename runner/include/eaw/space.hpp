#pragma once
// The memory spaces a workload runs in, and the backend each one measures.
// The four spaces of MTL5's mtl5_bench (benchmarks/platform/entries_accel.hpp),
// and embodied_schemas.MemorySpace:
//   host    host memory, the host path
//   device  device memory: the device operation only
//   shared  shared (managed) memory: the device operation, with any page migration
//   copy    host memory, copied to the device and back inside the timed region

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <mtl/mtl.hpp>
#include <mtl/memory/copy.hpp>
#if defined(MTL5_HAS_BLAS)
#include <mtl/interface/vendor_threads.hpp>
#endif
#include <mtl/parallel/thread_pool.hpp>

namespace eaw {

enum class space { host, device, shared, copy };

inline const char* to_string(space s) {
    switch (s) {
    case space::host:   return "host";
    case space::device: return "device";
    case space::shared: return "shared";
    case space::copy:   return "copy";
    }
    return "?";
}

inline space parse_space(const std::string& s) {
    if (s == "host") return space::host;
    if (s == "device") return space::device;
    if (s == "shared") return space::shared;
    if (s == "copy") return space::copy;
    throw std::invalid_argument("--space: host, device, shared or copy, not '" + s + "'");
}

#if defined(MTL5_HAS_DEVICE_BACKEND)
inline constexpr bool has_device = true;
using rt = mtl::runtime::preferred;
using dev_space = mtl::memory_space::device<rt>;
using shr_space = mtl::memory_space::shared<rt>;
/// Whether the device backend computes in T. Only f32 and f64 reach a device: CUDA's and
/// HIP's runtimes admit any arithmetic type, and libstdc++ counts std::float16_t and
/// std::bfloat16_t as arithmetic, but the workloads' device paths are for the BLAS
/// formats, so the half formats stay on the host.
template <typename T>
inline constexpr bool device_computes =
    (std::is_same_v<T, float> || std::is_same_v<T, double>) && rt::template supports<T>;
#else
inline constexpr bool has_device = false;
#endif

/// The backend a space measures, as embodied_schemas.Backend names it.
inline std::string backend_of(space s) {
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if (s != space::host) return rt::name;
#endif
    (void)s;
    return "cpu";
}

/// What runs the operation: the device's name, or the host's library.
inline std::string runtime_of(space s) {
#if defined(MTL5_HAS_DEVICE_BACKEND)
    if (s != space::host) return std::string(rt::device_name());
#endif
    (void)s;
#if defined(MTL5_HAS_BLAS)
    if (const char* v = mtl::interface::blas_vendor(); v && *v) return std::string("MTL5 over ") + v;
#if defined(__APPLE__)
    return "MTL5 over Accelerate";
#else
    return "MTL5 over system BLAS";
#endif
#elif defined(MTL5_NATIVE_FAST_GEMM)
    return "MTL5 native SIMD";   // the blocked GEMM and SIMD GEMV over Highway
#else
    return "MTL5 generic";
#endif
}

/// The host threads the host path may use: MTL5's pool (MTL5_NUM_THREADS) for
/// MTL5's own kernels, the vendor's count for BLAS; 0 where it cannot be read
/// (Accelerate) or for a device space, whose time the device sets.
inline int threads_of(space s) {
    if (s != space::host) return 0;
#if defined(MTL5_HAS_BLAS)
    return mtl::interface::blas_vendor_threads();
#else
    return static_cast<int>(mtl::parallel::pool().size());
#endif
}

/// Where operands of type C live in space S: the host type for host and copy's
/// host side, the device or shared container otherwise. One specialization per
/// space, so a host-only build never forms a device type.
template <space S, typename C> struct operand { using type = C; };
#if defined(MTL5_HAS_DEVICE_BACKEND)
template <typename Space, typename C>
using in_space_t = decltype(mtl::copy_to<Space>(std::declval<const C&>()));
template <typename C> struct operand<space::device, C> { using type = in_space_t<dev_space, C>; };
template <typename C> struct operand<space::copy, C>   { using type = in_space_t<dev_space, C>; };
template <typename C> struct operand<space::shared, C> { using type = in_space_t<shr_space, C>; };
#endif
template <space S, typename C>
using operand_t = typename operand<S, C>::type;

/// A container of C's shape in S's operand space, holding a copy of x.
template <space S, typename C>
operand_t<S, C> place(const C& x) {
    if constexpr (S == space::host) {
        return x;
    }
#if defined(MTL5_HAS_DEVICE_BACKEND)
    else if constexpr (S == space::shared) {
        return mtl::copy_to<shr_space>(x);
    } else {
        return mtl::copy_to<dev_space>(x);
    }
#endif
}

}  // namespace eaw
