cmake_minimum_required(VERSION 3.16)
project(fast_compare CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Library (header-only)
add_library(fast_compare INTERFACE)
target_include_directories(fast_compare INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Tests (GoogleTest via FetchContent)
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG        v1.14.0
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(test_builder tests/test_builder.cpp)
target_link_libraries(test_builder PRIVATE fast_compare gtest gtest_main pthread)
target_compile_options(test_builder PRIVATE -O2)

include(GoogleTest)
gtest_discover_tests(test_builder)
