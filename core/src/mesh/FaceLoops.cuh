// Internal-face loops shared by face kernels: f(face, owner, neighbour) runs
// exactly once per internal face, so results do not depend on the backend.
//
// The unstructured backend runs one thread per face and reads owner and
// neighbour. The structured backend runs one thread per cell over the
// cell's own +x, +y, +z faces (numbered consecutively from
// structuredFaceStart, see CellFaces.cuh): no owner/neighbour reads, and
// the cell values of a warp's faces are contiguous.

#pragma once

#include "device/Cuda.hpp"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{

namespace detail
{

template<class F>
struct InternalFacesByFace
{
    MeshPtrs m;
    F f;

    __device__ void operator()(const label face) const
    {
        f(face, m.owner[face], m.neighbour[face]);
    }
};


template<class F>
struct InternalFacesByCell
{
    MeshPtrs m;
    F f;

    __device__ void operator()(const label c) const
    {
        const label nx = m.snx;
        const label ny = m.sny;
        const label nz = m.snz;
        const label nxy = nx*ny;
        const label i = c % nx;
        const label j = (c/nx) % ny;
        const label k = c/nxy;
        const label ox = (i < nx - 1) ? 1 : 0;
        const label oy = (j < ny - 1) ? 1 : 0;
        const label p = structuredFaceStart(nx, ny, nz, i, j, k);
        if (i < nx - 1)
        {
            f(p, c, c + 1);
        }
        if (j < ny - 1)
        {
            f(p + ox, c, c + nx);
        }
        if (k < nz - 1)
        {
            f(p + ox + oy, c, c + nxy);
        }
    }
};

} // namespace detail


//- Run f(face, owner, neighbour) for every internal face
template<class F>
void parallelForInternalFaces(const MeshPtrs& m, F f, cudaStream_t stream)
{
    if (m.structured)
    {
        parallelForNamed
        (
            m.nCells, detail::InternalFacesByCell<F>{m, f},
            typeid(F).name(), stream
        );
    }
    else
    {
        parallelForNamed
        (
            m.nInternalFaces, detail::InternalFacesByFace<F>{m, f},
            typeid(F).name(), stream
        );
    }
}

} // namespace gpufv
