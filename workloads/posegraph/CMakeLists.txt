add_executable(eaw-posegraph main.cpp)
target_link_libraries(eaw-posegraph PRIVATE eaw_runner)

# The precision's step error, taken in the reference's format.
add_executable(eaw-posegraph-check check.cpp)
target_link_libraries(eaw-posegraph-check PRIVATE eaw_runner)
