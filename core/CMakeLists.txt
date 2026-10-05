add_library(gpuFVcore SHARED
    src/Engine.cpp
    src/EngineOperators.cpp
    src/Names.cpp
    src/bc/BoundarySet.cpp
    src/bc/BoundaryEvaluate.cu
    src/fv/FvcDdt.cu
    src/fv/FvcGrad.cu
    src/fv/FvcIntegrate.cu
    src/fv/FvcInterpolate.cu
    src/fv/FvMatrix.cu
    src/fv/Fvm.cu
    src/fv/Schemes.cpp
    src/linsolve/LduOps.cu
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
