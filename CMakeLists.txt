cmake_minimum_required(VERSION 3.20)
project(softmax_lab LANGUAGES CXX)

option(USE_CUDA      "Build CUDA implementation"            OFF)
option(BUILD_TESTS   "Build gtest-based tests"              ON)
option(BUILD_BENCH   "Build benchmark executable"           ON)
option(ENABLE_NATIVE "Use -march=native for CPU code"       ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(OpenMP REQUIRED)
set(CPU_FLAGS -O3 -fno-math-errno)
if(ENABLE_NATIVE)
    list(APPEND CPU_FLAGS -march=native)
endif()

add_library(softmax_impls STATIC
    source/softmax_cpu.cpp
    source/softmax_omp.cpp
    source/softmax_omp_vec.cpp
)
target_include_directories(softmax_impls PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(softmax_impls PRIVATE ${CPU_FLAGS})
target_link_libraries(softmax_impls PUBLIC OpenMP::OpenMP_CXX)

if(USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    add_library(softmax_cuda STATIC source/softmax_cuda.cu)
    target_include_directories(softmax_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(softmax_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES 86          # RTX 3050 Ti = Ampere sm_86
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_options(softmax_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    target_compile_definitions(softmax_cuda PUBLIC SOFTMAX_USE_CUDA=1)
    target_link_libraries(softmax_cuda PUBLIC softmax_impls CUDA::cudart)
endif()

if(BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

if(BUILD_TESTS)
    add_executable(functional tests/functional.cpp)
    target_link_libraries(functional PRIVATE softmax_impls GTest::gtest_main)
    target_compile_options(functional PRIVATE ${CPU_FLAGS})

    add_executable(performance tests/performance.cpp)
    target_link_libraries(performance PRIVATE softmax_impls GTest::gtest_main)
    target_compile_options(performance PRIVATE ${CPU_FLAGS})

    if(USE_CUDA)
        target_link_libraries(functional PRIVATE softmax_cuda)
        target_link_libraries(performance PRIVATE softmax_cuda)
    endif()

    target_compile_definitions(functional PRIVATE
        SOFTMAX_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    target_compile_definitions(performance PRIVATE
        SOFTMAX_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")

    include(GoogleTest)
    enable_testing()
    gtest_discover_tests(functional)
    gtest_discover_tests(performance)

endif()

if(BUILD_BENCH)
    add_executable(benchmark benchmark/benchmark.cpp)
    target_link_libraries(benchmark PRIVATE softmax_impls)
    target_compile_options(benchmark PRIVATE ${CPU_FLAGS})
    if(USE_CUDA)
        target_link_libraries(benchmark PRIVATE softmax_cuda)
        target_compile_definitions(benchmark PRIVATE SOFTMAX_USE_CUDA=1)
    endif()
endif()