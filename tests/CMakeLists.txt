# Policy tests, standalone on purpose: configuring this must not require the ReXGlue SDK or a Metal toolchain,
# because the point of these tests is that they run without a GPU or the game.
#
#   cmake -S tests -B out/build/tests && cmake --build out/build/tests && ./out/build/tests/fable2_tests
cmake_minimum_required(VERSION 3.20)
project(fable2_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

# Each section is its own file; adding a section means adding one line here.
set(FABLE2_TEST_SOURCES
  main.cpp
  section1_callback_policy.cpp
  section2_render_sequence.cpp
  section3_resolve_policy.cpp
  section4_frame_timeline.cpp
  section5_lock_wait.cpp
  section6_resolve_fold.cpp
  section7_bind_policy.cpp
  section8_zpass.cpp
  section9_zpass_scan.cpp
  section10_draw_merge.cpp
  section11_native_frame.cpp
)

add_executable(fable2_tests ${FABLE2_TEST_SOURCES})
target_include_directories(fable2_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}          # harness.h
  ${CMAKE_CURRENT_SOURCE_DIR}/../src   # the shipping policy headers
)
# Tests must never link the renderer. If this ever needs plume/rex/Metal, the seam is in the wrong place.
add_test(NAME policy COMMAND fable2_tests)
