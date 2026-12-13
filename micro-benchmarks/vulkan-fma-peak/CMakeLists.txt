# vkpeak: the measured peak FP32 FMA throughput of a Vulkan GPU, for the XUE
# efficiency of a GPU whose ALU count is not published (the Adreno 623).
# Standalone: cmake -S micro-benchmarks/vulkan-fma-peak -B build/vkpeak && cmake --build build/vkpeak
cmake_minimum_required(VERSION 3.22...4.2)
project(vkpeak LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Vulkan REQUIRED)
find_program(GLSLC glslc REQUIRED)
set(_spv)
foreach(_acc 4 8 16 32)
    set(_out ${CMAKE_CURRENT_BINARY_DIR}/fma${_acc}.spv)
    add_custom_command(OUTPUT ${_out}
        COMMAND ${GLSLC} -O -DACC=${_acc} -fshader-stage=compute
                ${CMAKE_CURRENT_SOURCE_DIR}/fma.comp -o ${_out}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/fma.comp)
    list(APPEND _spv ${_out})
endforeach()
add_custom_target(vkpeak_shaders DEPENDS ${_spv})
add_executable(vkpeak vkpeak.cpp)
add_dependencies(vkpeak vkpeak_shaders)
target_link_libraries(vkpeak PRIVATE Vulkan::Vulkan)
target_compile_definitions(vkpeak PRIVATE VKPEAK_SPV_DIR="${CMAKE_CURRENT_BINARY_DIR}")
