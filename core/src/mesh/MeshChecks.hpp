// Mesh consistency checks on the device.

#pragma once

#include <cuda_runtime.h>

#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{

//- Largest |sum of outward Sf| / sum |Sf| over all cells (0 for a closed
//  mesh, round-off otherwise)
double maxCellClosure(const UnstructuredMesh& mesh, cudaStream_t stream);

} // namespace gpufv
