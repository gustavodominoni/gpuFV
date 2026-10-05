// Values of the constraint conditions (symmetry, symmetryPlane) that
// OpenFOAM imposes on every field on constraint patches. A result field's
// correctBoundaryConditions() evaluates them there:
// (iF + transform(I - 2.0*sqr(nHat), iF))/2.0, or iF for scalars.
//
// Fused multiply-adds as in the compiled OpenFOAM (FvMath.cuh):
// transform(symmTensorField, .) (symmetry, per-face normal) fuses the first
// product of each sum; transform(tensor, .) (symmetryPlane, one rotation)
// fuses vectors left to right; tensors fuse the first product of both the
// inner and the outer sums.

#pragma once

#include "fv/FvMath.cuh"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{
namespace fv
{

//- Rows of I - 2.0*sqr(nHat) (field operations: nothing fused)
__device__ inline void symmetryRotation
(
    const MeshPtrs& m,
    const label b,
    const PatchConstraint k,
    scalar* R
)
{
    scalar n[3];
    if (k == PatchConstraint::symmetryPlane)
    {
        const label p = m.boundaryFacePatch[b];
        for (int d = 0; d < 3; d++)
        {
            n[d] = m.patchPlaneNormal[3*p + d];
        }
    }
    else
    {
        const label f = m.nInternalFaces + b;
        n[0] = m.Sfx[f]/m.magSf[f];
        n[1] = m.Sfy[f]/m.magSf[f];
        n[2] = m.Sfz[f]/m.magSf[f];
    }

    const scalar xx = 1.0 - 2.0*(n[0]*n[0]);
    const scalar xy = -(2.0*(n[0]*n[1]));
    const scalar xz = -(2.0*(n[0]*n[2]));
    const scalar yy = 1.0 - 2.0*(n[1]*n[1]);
    const scalar yz = -(2.0*(n[1]*n[2]));
    const scalar zz = 1.0 - 2.0*(n[2]*n[2]);

    R[0] = xx; R[1] = xy; R[2] = xz;
    R[3] = xy; R[4] = yy; R[5] = yz;
    R[6] = xz; R[7] = yz; R[8] = zz;
}


//- The constraint condition's value from the patch-internal value iF
template<int N>
__device__ inline void constraintValue
(
    const MeshPtrs& m,
    const label b,
    const PatchConstraint k,
    const scalar* iF,
    scalar* out
)
{
    if constexpr (N == 1)
    {
        out[0] = iF[0];
    }
    else if constexpr (N == 3)
    {
        scalar R[9];
        symmetryRotation(m, b, k, R);

        // symmetryPlane's single rotation: left to right, except in the
        // scalar epilogue (MeshPtrs::boundaryFaceTail)
        const bool plane =
            (k == PatchConstraint::symmetryPlane) && !m.boundaryFaceTail[b];

        for (int a = 0; a < 3; a++)
        {
            const scalar t =
                plane
              ? ::fma(R[3*a + 2], iF[2], ::fma(R[3*a + 1], iF[1], R[3*a]*iF[0]))
              : dot3First(R[3*a], R[3*a + 1], R[3*a + 2], iF[0], iF[1], iF[2]);
            out[a] = (iF[a] + t)/2.0;
        }
    }
    else
    {
        static_assert(N == 9, "constraintValue: 1, 3 or 9 components");

        scalar R[9];
        symmetryRotation(m, b, k, R);

        // Tensors: P = R & T, transform = P & R^T
        scalar P[9];
        for (int a = 0; a < 3; a++)
        {
            for (int c = 0; c < 3; c++)
            {
                P[3*a + c] = dot3First
                (
                    R[3*a], R[3*a + 1], R[3*a + 2],
                    iF[c], iF[3 + c], iF[6 + c]
                );
            }
        }
        for (int a = 0; a < 3; a++)
        {
            for (int bb = 0; bb < 3; bb++)
            {
                const scalar t = dot3First
                (
                    P[3*a], P[3*a + 1], P[3*a + 2],
                    R[3*bb], R[3*bb + 1], R[3*bb + 2]
                );
                out[3*a + bb] = (iF[3*a + bb] + t)/2.0;
            }
        }
    }
}

} // namespace fv
} // namespace gpufv
