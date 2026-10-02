# CMake toolchain file: the project-local conda toolchain created by
# scripts/setup_toolchain.sh (CUDA 12.4 + GCC 12 with its own sysroot).
#
#   cmake -S . -B build/core -DCMAKE_TOOLCHAIN_FILE=cmake/GpuFvToolchain.cmake

get_filename_component(_gpufv_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(GPUFV_TOOLCHAIN "${_gpufv_root}/third_party/conda"
    CACHE PATH "gpuFV conda toolchain prefix")

set(CMAKE_C_COMPILER "${GPUFV_TOOLCHAIN}/bin/x86_64-conda-linux-gnu-gcc")
set(CMAKE_CXX_COMPILER "${GPUFV_TOOLCHAIN}/bin/x86_64-conda-linux-gnu-g++")
set(CMAKE_CUDA_COMPILER "${GPUFV_TOOLCHAIN}/bin/nvcc")
set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
set(CUDAToolkit_ROOT "${GPUFV_TOOLCHAIN}")

# Look for packages (Catch2, AmgX) in the project prefixes only
list(PREPEND CMAKE_PREFIX_PATH
    "${_gpufv_root}/third_party/install"
    "${GPUFV_TOOLCHAIN}"
)
