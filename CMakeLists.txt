cmake_minimum_required(VERSION 3.26)

# GPU architectures to compile for (native code, plus PTX for newer GPUs). This has to come before project():
# enabling CUDA in project() caches CMake's own default (52) when the variable is unset, and a later
# set(... CACHE) then has no effect. scripts/build_core.sh passes GPUFV_CUDA_ARCHS (default 89) explicitly.
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures (89 = Ada, 86 = Ampere, 75 = Turing)")

project(gpuFV VERSION 0.1.0 LANGUAGES C CXX CUDA)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(GPUFV_ORACLE "Bitwise-oracle build: no FMA contraction" OFF)
option(GPUFV_BUILD_TESTS "Build the unit tests" ON)

# All outputs go to platforms/<WM_OPTIONS> inside this repository, never to
# any OpenFOAM user directory
if(DEFINED ENV{WM_OPTIONS})
    set(_gpufv_platform "$ENV{WM_OPTIONS}")
else()
    set(_gpufv_platform "linux64GccDPInt32Opt")
endif()
# The oracle build gets its own directory so it never replaces the release
# library; select it at run time with GPUFV_ORACLE=1 (see etc/env.sh)
if(GPUFV_ORACLE)
    set(_gpufv_platform "${_gpufv_platform}-oracle")
endif()
set(GPUFV_PLATFORM_DIR "${CMAKE_SOURCE_DIR}/platforms/${_gpufv_platform}"
    CACHE PATH "gpuFV platform output directory")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${GPUFV_PLATFORM_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${GPUFV_PLATFORM_DIR}/bin")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

# Libraries resolve CUDA (and later AmgX) through RUNPATH, so nothing needs
# to be added to LD_LIBRARY_PATH
set(CMAKE_BUILD_RPATH
    "${CUDAToolkit_LIBRARY_DIR};${CMAKE_SOURCE_DIR}/third_party/install/lib;${GPUFV_PLATFORM_DIR}/lib")
set(CMAKE_INSTALL_RPATH "${CMAKE_BUILD_RPATH}")

add_subdirectory(core)

if(GPUFV_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/unit)
endif()
