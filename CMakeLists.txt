cmake_minimum_required(VERSION 3.18)
project(TrafficFlow LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(TF_ENABLE_CUDA "Build the CUDA backend if a CUDA toolkit is found" ON)

# ---------------- CPU core (always built) ----------------
add_library(trafficflow_core src/graph.cpp src/routing.cpp src/simulation.cpp src/rerouting.cpp)
target_include_directories(trafficflow_core PUBLIC include)

add_executable(trafficflow src/main.cpp)
target_link_libraries(trafficflow PRIVATE trafficflow_core)

add_executable(simulate src/sim_main.cpp)
target_link_libraries(simulate PRIVATE trafficflow_core)

add_executable(reroute_experiment src/reroute_main.cpp)
target_link_libraries(reroute_experiment PRIVATE trafficflow_core)

add_executable(make_snapshots src/snapshot_main.cpp)
target_link_libraries(make_snapshots PRIVATE trafficflow_core)

# ---------------- GoogleTest ----------------
include(FetchContent)
FetchContent_Declare(googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip)
FetchContent_MakeAvailable(googletest)
enable_testing()
include(GoogleTest)

add_executable(tests tests/graph_tests.cpp tests/routing_tests.cpp
                     tests/simulation_tests.cpp tests/rerouting_tests.cpp)
target_link_libraries(tests PRIVATE trafficflow_core GTest::gtest_main)
gtest_discover_tests(tests)

# ---------------- CUDA backend (optional: skipped on machines without nvcc) ----------------
if(TF_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
endif()

if(TF_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)   # Tesla T4. Override with -DCMAKE_CUDA_ARCHITECTURES=...
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  add_library(trafficflow_gpu STATIC src/gpu_sim.cu)
  target_include_directories(trafficflow_gpu PUBLIC include)
  target_link_libraries(trafficflow_gpu PUBLIC trafficflow_core CUDA::cudart)
  # No fused multiply-add: GPU rounding then matches the CPU reference bit for bit.
  target_compile_options(trafficflow_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)

  add_executable(simulate_gpu src/gpu_main.cpp)
  target_link_libraries(simulate_gpu PRIVATE trafficflow_gpu)

  add_executable(cuda_tests tests/cuda_tests.cpp)
  target_link_libraries(cuda_tests PRIVATE trafficflow_gpu GTest::gtest_main)
  gtest_discover_tests(cuda_tests)

  add_executable(bench_count benchmarks/bench_count.cu)
  target_include_directories(bench_count PRIVATE include)
  target_link_libraries(bench_count PRIVATE CUDA::cudart)
else()
  message(STATUS "CUDA not available: building CPU-only (this is the automatic fallback)")
endif()