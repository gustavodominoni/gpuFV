// Cell->face iteration shared by all gather kernels: the finite-volume
// faces of a cell (without empty-patch faces) in ascending face order,
// which is the order in which OpenFOAM's face loops update the cell.
//
// The unstructured backend reads the cell->face lists. The structured
// (test) backend computes the internal faces of a single-block blockMesh
// from (i, j, k): OpenFOAM numbers internal faces in upper-triangular order
// (by owner, then neighbour), so cell (i, j, k) owns its +x, +y, +z faces,
// numbered consecutively from
//   P(i, j, k) = k*((nx-1)*ny + nx*(ny-1) + nx*ny)
//              + j*(2*nx - 1 + nx*oz(k)) + i*(1 + oy(j) + oz(k))
// with oy(j) = [j < ny-1], oz(k) = [k < nz-1]; its -z, -y, -x faces belong
// to lower cells and therefore come first. Boundary faces follow, from the
// per-side table.

#pragma once

#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{

//- Call f(face) for the finite-volume faces of cell c, ascending
template<class F>
__device__ inline void forEachCellFace(const MeshPtrs& m, const label c, F&& f)
{
    if (!m.structured)
    {
        for
        (
            label k = m.fvCellFaceOffsets[c];
            k < m.fvCellFaceOffsets[c + 1];
            k++
        )
        {
            f(m.fvCellFaces[k]);
        }
        return;
    }

    const label nx = m.snx;
    const label ny = m.sny;
    const label nz = m.snz;
    const label i = c % nx;
    const label j = (c/nx) % ny;
    const label k = c/(nx*ny);
    const label ox = (i < nx - 1) ? 1 : 0;
    const label oy = (j < ny - 1) ? 1 : 0;

    // Faces owned by lower cells: -z, -y, -x
    if (k > 0)
    {
        f(structuredFaceStart(nx, ny, nz, i, j, k - 1) + ox + oy);
    }
    if (j > 0)
    {
        f(structuredFaceStart(nx, ny, nz, i, j - 1, k) + ox);
    }
    if (i > 0)
    {
        f(structuredFaceStart(nx, ny, nz, i - 1, j, k));
    }

    // Owned faces: +x, +y, +z
    const label p = structuredFaceStart(nx, ny, nz, i, j, k);
    if (i < nx - 1)
    {
        f(p);
    }
    if (j < ny - 1)
    {
        f(p + ox);
    }
    if (k < nz - 1)
    {
        f(p + ox + oy);
    }

    // Boundary faces, ascending. In a single block only the cells on the
    // block's surface have any: interior cells skip the side table.
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1)
    {
        return;
    }
    label b[6];
    int nb = 0;
    for (int s = 0; s < 6; s++)
    {
        const label face = m.sideFace[6*c + s];
        if (face >= 0)
        {
            int pos = nb++;
            while (pos > 0 && b[pos - 1] > face)
            {
                b[pos] = b[pos - 1];
                pos--;
            }
            b[pos] = face;
        }
    }
    for (int s = 0; s < nb; s++)
    {
        f(b[s]);
    }
}


//- Call f(face, own, nb) for the finite-volume faces of cell c, ascending,
//  as forEachCellFace: own = (owner[face] == c), nb = the cell across an
//  internal face, -1 on a boundary face (own true). The structured backend
//  computes own and nb from the face's side instead of reading owner and
//  neighbour.
template<class F>
__device__ inline void forEachCellFaceNb
(
    const MeshPtrs& m,
    const label c,
    F&& f
)
{
    const label nI = m.nInternalFaces;
    if (!m.structured)
    {
        for
        (
            label k = m.fvCellFaceOffsets[c];
            k < m.fvCellFaceOffsets[c + 1];
            k++
        )
        {
            const label face = m.fvCellFaces[k];
            if (face < nI)
            {
                const label o = m.owner[face];
                const bool own = o == c;
                f(face, own, own ? m.neighbour[face] : o);
            }
            else
            {
                f(face, true, label(-1));
            }
        }
        return;
    }

    const label nx = m.snx;
    const label ny = m.sny;
    const label nz = m.snz;
    const label nxy = nx*ny;
    const label i = c % nx;
    const label j = (c/nx) % ny;
    const label k = c/nxy;
    const label ox = (i < nx - 1) ? 1 : 0;
    const label oy = (j < ny - 1) ? 1 : 0;

    // Faces owned by lower cells: -z, -y, -x
    if (k > 0)
    {
        f(structuredFaceStart(nx, ny, nz, i, j, k - 1) + ox + oy, false, c - nxy);
    }
    if (j > 0)
    {
        f(structuredFaceStart(nx, ny, nz, i, j - 1, k) + ox, false, c - nx);
    }
    if (i > 0)
    {
        f(structuredFaceStart(nx, ny, nz, i - 1, j, k), false, c - 1);
    }

    // Owned faces: +x, +y, +z
    const label p = structuredFaceStart(nx, ny, nz, i, j, k);
    if (i < nx - 1)
    {
        f(p, true, c + 1);
    }
    if (j < ny - 1)
    {
        f(p + ox, true, c + nx);
    }
    if (k < nz - 1)
    {
        f(p + ox + oy, true, c + nxy);
    }

    // Boundary faces, ascending (only cells on the block's surface)
    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1)
    {
        return;
    }
    label b[6];
    int nb = 0;
    for (int s = 0; s < 6; s++)
    {
        const label face = m.sideFace[6*c + s];
        if (face >= 0)
        {
            int pos = nb++;
            while (pos > 0 && b[pos - 1] > face)
            {
                b[pos] = b[pos - 1];
                pos--;
            }
            b[pos] = face;
        }
    }
    for (int s = 0; s < nb; s++)
    {
        f(b[s], true, label(-1));
    }
}

} // namespace gpufv
