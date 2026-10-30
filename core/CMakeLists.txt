add_library(gpuFVcore SHARED
    src/Engine.cpp
    src/EngineAlgebra.cu
    src/EngineBeam.cu
    src/EngineOperators.cpp
    src/EngineProgram.cu
    src/EngineRays.cu
    src/Names.cpp
    src/bc/BoundarySet.cpp
    src/bc/BoundaryEvaluate.cu
    src/control/Dictionary.cpp
    src/device/KernelTiming.cpp
    src/fv/FvcDdt.cu
    src/fv/FvcGrad.cu
    src/fv/FvcIntegrate.cu
    src/fv/FvcInterpolate.cu
    src/fv/FvMatrix.cu
    src/fv/Fvm.cu
    src/fv/Schemes.cpp
    src/linsolve/Amgx.cu
    src/linsolve/LduOps.cu
    src/linsolve/SolverControls.cpp
    src/linsolve/Solvers.cu
    src/linsolve/StructuredMg.cu
    src/mesh/MeshChecks.cu
    src/mesh/MeshDerived.cpp
    src/mesh/UnstructuredMesh.cpp
)

target_include_directories(gpuFVcore
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(gpuFVcore PUBLIC CUDA::cudart)

# NVTX v3 (header-only; profiling marks, Engine::stageMark) loads its
# injection library with dlopen
target_link_libraries(gpuFVcore PRIVATE ${CMAKE_DL_LIBS})

# AmgX (built into third_party/install by scripts/build_amgx.sh), found at
# run time through RUNPATH. The conda (cross) linker does not follow
# RUNPATH when linking executables against gpuFVcore: give it the paths
# of AmgX and of the CUDA libraries AmgX uses (cuBLAS, cuSPARSE, cuSOLVER).
set(GPUFV_AMGX_DIR "${CMAKE_SOURCE_DIR}/third_party/install")
target_include_directories(gpuFVcore SYSTEM PRIVATE ${GPUFV_AMGX_DIR}/include)
target_link_libraries(gpuFVcore PRIVATE ${GPUFV_AMGX_DIR}/lib/libamgxsh.so)
target_link_options(gpuFVcore INTERFACE
    "LINKER:-rpath-link,${GPUFV_AMGX_DIR}/lib"
    "LINKER:-rpath-link,${CUDAToolkit_LIBRARY_DIR}"
)

target_compile_definitions(gpuFVcore
    PRIVATE
        GPUFV_VERSION_STRING="${PROJECT_VERSION}"
        $<$<BOOL:${GPUFV_ORACLE}>:GPUFV_ORACLE_BUILD>
)

target_compile_options(gpuFVcore PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${GPUFV_ORACLE}>>:--fmad=false>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${GPUFV_ORACLE}>>:-Xcompiler=-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    # Host code too: never contract a*b + c into an FMA in the oracle build
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${GPUFV_ORACLE}>>:-ffp-contract=off>
)

set_target_properties(gpuFVcore PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)
