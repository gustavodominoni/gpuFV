// Mesh consistency checks on the device.
//
// Closure: for every cell, the sum of its outward face-area vectors must
// vanish. Computed with the cell->face gather in ascending face order (the
// pattern all divergence-type operators use), so it also verifies the
// device addressing.

#include <cub/cub.cuh>

#include "device/Cuda.hpp"
#include "device/DeviceBuffer.hpp"
#include "mesh/MeshChecks.hpp"

namespace gpufv
{

double maxCellClosure(const UnstructuredMesh& mesh, cudaStream_t stream)
{
    const MeshPtrs m = mesh.ptrs();
    DeviceBuffer<double> closure(m.nCells);
    double* cl = closure.data();

    parallelFor
    (
        m.nCells,
        [m, cl] __device__ (const label c)
        {
            double sx = 0, sy = 0, sz = 0, sumMag = 0;
            for (label k = m.cellFaceOffsets[c]; k < m.cellFaceOffsets[c + 1]; k++)
            {
                const label f = m.cellFaces[k];
                const double sign = (m.owner[f] == c) ? 1.0 : -1.0;
                sx += sign*m.Sfx[f];
                sy += sign*m.Sfy[f];
                sz += sign*m.Sfz[f];
                sumMag += m.magSf[f];
            }
            cl[c] = sqrt(sx*sx + sy*sy + sz*sz)/sumMag;
        },
        stream
    );

    DeviceBuffer<double> result(1);
    void* tmp = nullptr;
    std::size_t tmpBytes = 0;
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Max(tmp, tmpBytes, cl, result.data(), m.nCells, stream)
    );
    DeviceBuffer<char> tmpBuf(tmpBytes);
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Max
        (
            tmpBuf.data(), tmpBytes, cl, result.data(), m.nCells, stream
        )
    );

    double maxClosure = 0;
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
    result.download(&maxClosure);
    return maxClosure;
}

} // namespace gpufv
