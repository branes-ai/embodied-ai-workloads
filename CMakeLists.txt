cmake_minimum_required(VERSION 3.22...4.2)
project(embodied_ai_workloads VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The half formats (--format f16|bf16) need C++23's std::float16_t and std::bfloat16_t
# (<stdfloat>: GCC 13 or later; not libc++ yet). Where the compiler has them, the build
# is C++23 and the workloads offer f16 and bf16; elsewhere it stays C++20 without them.
if(NOT DEFINED EAW_HALF_FORMATS)
    include(CheckCXXSourceCompiles)
    set(CMAKE_CXX_STANDARD 23)
    check_cxx_source_compiles([=[
        #include <stdfloat>
        #include <cmath>
        #include <limits>
        int main() {
            std::float16_t a = 1.5f16; std::bfloat16_t b = 1.5bf16;
            a = std::sqrt(a * a + a); b = std::sqrt(b * b + b);
            return int(std::numeric_limits<std::float16_t>::epsilon() > 0) + int(a > 0) + int(b > 0);
        }]=] EAW_HAS_STDFLOAT)
    if(EAW_HAS_STDFLOAT)
        set(_half ON)
    else()
        set(_half OFF)
    endif()
    set(EAW_HALF_FORMATS ${_half} CACHE BOOL "Offer --format f16|bf16 (needs C++23 <stdfloat>)")
endif()
if(EAW_HALF_FORMATS)
    set(CMAKE_CXX_STANDARD 23)
else()
    set(CMAKE_CXX_STANDARD 20)
endif()
message(STATUS "embodied-ai-workloads: C++${CMAKE_CXX_STANDARD}, half formats ${EAW_HALF_FORMATS}")
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# MTL5 at a pinned commit, so a result names exactly the library it measured.
# Move the pin in its own PR; every result records it (Reproducibility.dependencies).
set(EAW_MTL5_REPOSITORY "https://github.com/stillwater-sc/mtl5.git" CACHE STRING "MTL5 repository")
set(EAW_MTL5_COMMIT "e8851f8a44a14e426d1d21d8dd9b66c3d5c45872" CACHE STRING "MTL5 commit")

# The backends are MTL5's own options; set them on the command line
# (-DMTL5_WITH_CUDA=ON, MTL5_WITH_METAL, MTL5_WITH_VULKAN, MTL5_WITH_HIP),
# MTL5_WITH_BLAS / MTL5_WITH_LAPACK for the host's BLAS, and
# MTL5_WITH_SUITESPARSE_CHOLMOD for eaw-posegraph's --factor cholmod.
set(MTL5_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MTL5_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(MTL5_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(mtl5
    GIT_REPOSITORY ${EAW_MTL5_REPOSITORY}
    GIT_TAG ${EAW_MTL5_COMMIT}
    GIT_SHALLOW FALSE)
FetchContent_MakeAvailable(mtl5)

# A result names its BLAS by MTL5's blas_vendor(). An MTL5 that predates its "aocl"
# (stillwater-sc/mtl5#1198) names AMD's AOCL-BLAS "blis", and the pages would draw an
# AOCL run as the system BLAS, so the aocl build refuses such a pin.
if(MTL5_WITH_BLAS AND BLA_VENDOR MATCHES "^AOCL")
    file(READ "${mtl5_SOURCE_DIR}/include/mtl/interface/vendor_threads.hpp" _eaw_vendor_threads)
    string(FIND "${_eaw_vendor_threads}" "return \"aocl\";" _eaw_names_aocl)
    if(_eaw_names_aocl EQUAL -1)
        message(FATAL_ERROR "BLA_VENDOR=${BLA_VENDOR}: MTL5 ${EAW_MTL5_COMMIT} names AOCL-BLAS \"blis\", "
                            "so its results would read as the system BLAS. Use an MTL5 whose "
                            "blas_vendor() returns \"aocl\" (stillwater-sc/mtl5#1198).")
    endif()
endif()

# synapse, the transformer stage (eaw-encoder), at a pinned commit, declared after MTL5 so
# the MTL5 above is the one both build on. synapse is header-only: only its sources are
# fetched (SOURCE_SUBDIR names no CMakeLists.txt), and the target below carries its
# include path, so its own build (tests, Catch2, CMake 4) never runs here. A machine
# without network access sets -DFETCHCONTENT_SOURCE_DIR_SYNAPSE to a checkout of the pin.
set(EAW_SYNAPSE_REPOSITORY "https://github.com/branes-ai/synapse.git" CACHE STRING "synapse repository")
set(EAW_SYNAPSE_COMMIT "adb0591f4d97e784636f5436ac45fc6ab5f29655" CACHE STRING "synapse commit")
FetchContent_Declare(synapse
    GIT_REPOSITORY ${EAW_SYNAPSE_REPOSITORY}
    GIT_TAG ${EAW_SYNAPSE_COMMIT}
    GIT_SHALLOW FALSE
    SOURCE_SUBDIR _header_only_no_build)
FetchContent_MakeAvailable(synapse)
add_library(eaw_synapse INTERFACE)
target_include_directories(eaw_synapse SYSTEM INTERFACE ${synapse_SOURCE_DIR}/sdk/include)
target_link_libraries(eaw_synapse INTERFACE MTL5::mtl5)
target_compile_definitions(eaw_synapse INTERFACE "EAW_SYNAPSE_COMMIT=\"${EAW_SYNAPSE_COMMIT}\"")

# The runner: header-only, under runner/include/eaw.
add_library(eaw_runner INTERFACE)
target_include_directories(eaw_runner INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/runner/include)
target_link_libraries(eaw_runner INTERFACE MTL5::mtl5)
if(EAW_HALF_FORMATS)
    target_compile_definitions(eaw_runner INTERFACE EAW_HALF_FORMATS=1)
endif()
foreach(_backend metal cuda hip vulkan)
    if(TARGET mtl5_${_backend})
        target_link_libraries(eaw_runner INTERFACE MTL5::${_backend})
    endif()
endforeach()

# What a result records about its build: the flags of the configuration built
# (chosen at build time by a multi-config generator), and MTL5's native-arch
# flags, which reach the workloads through MTL5::mtl5 when MTL5_NATIVE_ARCH is on.
string(STRIP "${CMAKE_CXX_FLAGS}" _eaw_flags)
set(_eaw_sep "")
if(_eaw_flags)
    set(_eaw_sep " ")
endif()
foreach(_cfg Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${_cfg}" _CFG)
    string(APPEND _eaw_flags "$<$<CONFIG:${_cfg}>:${_eaw_sep}${CMAKE_CXX_FLAGS_${_CFG}}>")
endforeach()
if(MTL5_NATIVE_ARCH)
    string(APPEND _eaw_flags " ${MTL5_NATIVE_ARCH_FLAGS}")
endif()
# The MTL5 options that choose the host path, so a result names its CPU build.
foreach(_opt MTL5_WITH_BLAS MTL5_WITH_LAPACK MTL5_WITH_HIGHWAY MTL5_NATIVE_FAST_GEMM MTL5_WITH_SUITESPARSE_CHOLMOD)
    if(${_opt})
        string(APPEND _eaw_flags " [${_opt}]")
    endif()
endforeach()
target_compile_definitions(eaw_runner INTERFACE
    "EAW_MTL5_COMMIT=\"${EAW_MTL5_COMMIT}\""
    "EAW_CXX_FLAGS=\"${_eaw_flags}\""
    "EAW_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
    "EAW_VERSION=\"${PROJECT_VERSION}\"")

add_subdirectory(workloads)
