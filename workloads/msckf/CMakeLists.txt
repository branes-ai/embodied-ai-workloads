add_executable(eaw-msckf main.cpp)
target_link_libraries(eaw-msckf PRIVATE eaw_runner)
# The MCU's inputs are the host's (issue 79): frame_feed and the flattened start
# state against make_world and converged(), bit for bit. CI runs it.
add_executable(eaw-msckf-check check.cpp)
target_link_libraries(eaw-msckf-check PRIVATE eaw_runner)
