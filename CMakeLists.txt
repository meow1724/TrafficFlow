cmake_minimum_required(VERSION 3.16)
project(TrafficFlow LANGUAGES CXX)   # we add CUDA in Step 5
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(trafficflow_core src/graph.cpp src/routing.cpp src/simulation.cpp)
target_include_directories(trafficflow_core PUBLIC include)

add_executable(trafficflow src/main.cpp)
target_link_libraries(trafficflow PRIVATE trafficflow_core)

add_executable(simulate src/sim_main.cpp)
target_link_libraries(simulate PRIVATE trafficflow_core)

# GoogleTest
include(FetchContent)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip)
FetchContent_MakeAvailable(googletest)
enable_testing()
add_executable(tests tests/graph_tests.cpp tests/routing_tests.cpp tests/simulation_tests.cpp)
target_link_libraries(tests PRIVATE trafficflow_core GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(tests)