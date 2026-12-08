cmake_minimum_required(VERSION 3.18)
project(DouArena LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DOUARENA_NATIVE_ARCH "Compile with -march=native" ON)
option(DOUARENA_BUILD_PYTHON "Build pybind11 Python extension" ON)
option(DOUARENA_BUILD_TESTS "Build C++ unit tests" ON)
option(DOUARENA_BUILD_BENCHMARKS "Build C++ benchmarks" ON)
option(DOUARENA_ENABLE_LIBTORCH "Enable optional C++ LibTorch backend" OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wno-unused-parameter)
if(CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    add_compile_options(-O3)
    if(DOUARENA_NATIVE_ARCH)
        add_compile_options(-march=native)
    endif()
endif()

find_package(Threads REQUIRED)
find_library(NUMA_LIB numa)

# ---- Core library ----
add_library(douarena_core STATIC
    core/src/cards.cpp
    core/src/rules.cpp
    core/src/action_table.cpp
    core/src/oracle.cpp
    core/src/game.cpp
    core/src/rule_agent.cpp
)
target_include_directories(douarena_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/core/include
)
set_target_properties(douarena_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- Inference interface library ----
add_library(douarena_infer STATIC
    infer/src/inference_backend.cpp
)
target_include_directories(douarena_infer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/infer/include
)
target_link_libraries(douarena_infer PUBLIC douarena_core)
set_target_properties(douarena_infer PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- Runtime library ----
add_library(douarena_runtime STATIC
    runtime/src/numa.cpp
    runtime/src/trajectory_store.cpp
    runtime/src/worker_pool.cpp
)
target_include_directories(douarena_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
)
target_link_libraries(douarena_runtime PUBLIC
    douarena_core
    douarena_infer
    Threads::Threads
)
if(NUMA_LIB)
    target_compile_definitions(douarena_runtime PUBLIC DOUARENA_HAS_NUMA=1)
    target_link_libraries(douarena_runtime PUBLIC ${NUMA_LIB})
endif()
set_target_properties(douarena_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---- Python bindings (pybind11) ----
if(DOUARENA_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYBIND11_RES
    )
    if(PYBIND11_RES EQUAL 0 AND PYBIND11_CMAKE_DIR)
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    endif()
    find_package(pybind11 CONFIG REQUIRED)

    pybind11_add_module(_douarena_ext bindings/py_module.cpp)
    target_link_libraries(_douarena_ext PRIVATE douarena_runtime douarena_infer douarena_core)
    set_target_properties(_douarena_ext PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/douarena"
    )
endif()

# ---- Tests ----
if(DOUARENA_BUILD_TESTS)
    enable_testing()
    add_executable(test_core tests/cpp/test_core.cpp)
    target_link_libraries(test_core PRIVATE douarena_core)
    add_test(NAME test_core COMMAND test_core)

    add_executable(test_runtime tests/cpp/test_runtime.cpp)
    target_link_libraries(test_runtime PRIVATE douarena_runtime douarena_infer douarena_core)
    add_test(NAME test_runtime COMMAND test_runtime)
endif()

# ---- Benchmarks ----
if(DOUARENA_BUILD_BENCHMARKS)
    add_executable(bench_core benchmarks/bench_core.cpp)
    target_link_libraries(bench_core PRIVATE douarena_runtime douarena_infer douarena_core)
endif()
