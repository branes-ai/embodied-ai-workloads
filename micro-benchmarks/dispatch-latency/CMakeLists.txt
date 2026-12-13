# Standalone: cmake -S micro-benchmarks/dispatch-latency -B build/dispatch && cmake --build build/dispatch
# Builds a program for each API the machine has: Vulkan, CUDA, Metal; and, for the
# NPUs, Core ML (Apple Neural Engine) and QNN (Qualcomm Hexagon, with QNN_SDK_ROOT).
cmake_minimum_required(VERSION 3.20)
project(dispatch_latency CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Vulkan QUIET)
find_program(GLSLC glslc)
if(Vulkan_FOUND AND GLSLC)
  add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/add_one.spv
    COMMAND ${GLSLC} -O ${CMAKE_CURRENT_SOURCE_DIR}/add_one.comp -o ${CMAKE_CURRENT_BINARY_DIR}/add_one.spv
    DEPENDS add_one.comp)
  add_custom_target(dl_shaders ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/add_one.spv)
  add_executable(dispatch-vulkan vulkan.cpp)
  add_dependencies(dispatch-vulkan dl_shaders)
  target_compile_definitions(dispatch-vulkan PRIVATE DL_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(dispatch-vulkan PRIVATE Vulkan::Vulkan)
  message(STATUS "dispatch-latency: Vulkan")
endif()

# CUDA: the GPU it builds on (CMake 3.24 and later), or -DCMAKE_CUDA_ARCHITECTURES
# (87 for a Jetson Orin) on an older CMake.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_LESS 3.24)
      message(FATAL_ERROR "dispatch-latency: give -DCMAKE_CUDA_ARCHITECTURES=<sm> (87 for a "
                          "Jetson Orin) with CMake older than 3.24")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  add_executable(dispatch-cuda cuda.cu)
  message(STATUS "dispatch-latency: CUDA (${CMAKE_CUDA_ARCHITECTURES})")
endif()

if(APPLE)
  enable_language(OBJCXX)
  add_executable(dispatch-metal metal.mm)
  target_compile_options(dispatch-metal PRIVATE -fobjc-arc)
  target_link_libraries(dispatch-metal PRIVATE "-framework Metal" "-framework Foundation")
  message(STATUS "dispatch-latency: Metal")
endif()

# Core ML on the Neural Engine: a Swift program, built with swiftc (CMake's Makefile
# generator has no Swift). It times the models coreml_models.py writes.
if(APPLE)
  find_program(SWIFTC swiftc)
  if(SWIFTC)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/dispatch-coreml
      COMMAND ${SWIFTC} -O -o ${CMAKE_CURRENT_BINARY_DIR}/dispatch-coreml
              ${CMAKE_CURRENT_SOURCE_DIR}/coreml.swift
      DEPENDS coreml.swift)
    add_custom_target(dispatch-coreml ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/dispatch-coreml)
    message(STATUS "dispatch-latency: Core ML")
  endif()
endif()
