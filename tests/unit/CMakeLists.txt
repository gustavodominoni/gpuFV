find_package(Catch2 3 REQUIRED)

add_executable(gpuFVUnitTests
    testMesh.cpp
    testBoundary.cpp
    testSolvers.cpp
    testFieldOps.cpp
    testBeamMetalB.cpp
)

# Host references of the beam kernels: every operation rounded on its own
set_source_files_properties(testBeamMetalB.cpp PROPERTIES
    COMPILE_OPTIONS -ffp-contract=off)

target_link_libraries(gpuFVUnitTests PRIVATE gpuFVcore Catch2::Catch2WithMain)

# White-box tests include core/src headers
target_include_directories(gpuFVUnitTests PRIVATE
    ${CMAKE_SOURCE_DIR}/core/src
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(GPUFV_ORACLE)
    target_compile_definitions(gpuFVUnitTests PRIVATE GPUFV_ORACLE)
    target_compile_options(gpuFVUnitTests PRIVATE -ffp-contract=off)
endif()

# Test binaries stay in the build tree, not in platforms/
set_target_properties(gpuFVUnitTests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests
)

add_test(NAME unit COMMAND gpuFVUnitTests)
