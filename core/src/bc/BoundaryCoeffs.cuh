// Device versions of OpenFOAM's fvPatchField functions used by the
// finite-volume operators: snGrad(), valueInternalCoeffs(),
// valueBoundaryCoeffs(), gradientInternalCoeffs() and
// gradientBoundaryCoeffs(), for every boundary kind, with OpenFOAM's
// operation order (see the comments for the source expressions).
//
// Values of a boundary face b are passed as small arrays of N components:
// pif = patchInternalField(), pb = the current boundary value (*this).

#pragma once

#include <cstdint>

#include "bc/BoundarySet.hpp"
#include "fv/FvMath.cuh"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{
namespace fv
{

//- Unit normal of boundary face f: Sf/magSf
__device__ inline void faceNormal(const MeshPtrs& m, const label f, scalar* n)
{
    n[0] = m.Sfx[f]/m.magSf[f];
    n[1] = m.Sfy[f]/m.magSf[f];
    n[2] = m.Sfz[f]/m.magSf[f];
}


//- Normal used by a symmetry-type face: per face for slip/symmetry, the
//  patch-average normal (stored in refValue) for symmetryPlane
__device__ inline void symmetryNormal
(
    const BcPtrs& bc,
    const MeshPtrs& m,
    const label b,
    scalar* n
)
{
    if (static_cast<BcKind>(bc.kind[b]) == BcKind::symmetryPlane)
    {
        n[0] = bc.refValue[b];
        n[1] = bc.refValue[bc.nB + b];
        n[2] = bc.refValue[2*bc.nB + b];
    }
    else
    {
        faceNormal(m, m.nInternalFaces + b, n);
    }
}


//- pressureInletOutletVelocity valueFraction = neg(phip)*(I - sqr(nf))
//  as (xx, xy, xz, yy, yz, zz)
__device__ inline void pIOVValueFraction
(
    const BcPtrs& bc,
    const MeshPtrs& m,
    const label b,
    scalar* vf
)
{
    scalar n[3];
    faceNormal(m, m.nInternalFaces + b, n);
    const scalar ng = ofNeg(bc.phiB[b]);
    vf[0] = ng*(1.0 - n[0]*n[0]);
    vf[1] = ng*(-(n[0]*n[1]));
    vf[2] = ng*(-(n[0]*n[2]));
    vf[3] = ng*(1.0 - n[1]*n[1]);
    vf[4] = ng*(-(n[1]*n[2]));
    vf[5] = ng*(1.0 - n[2]*n[2]);
}


//- valueFraction of mixed-type faces
__device__ inline scalar mixedValueFraction(const BcPtrs& bc, const label b)
{
    return
        static_cast<BcKind>(bc.kind[b]) == BcKind::inletOutlet
      ? ofNeg(bc.phiB[b])
      : bc.valueFraction[b];
}


//- fvPatchField::snGrad() of boundary face b
template<int N>
__device__ inline void patchSnGrad
(
    const BcPtrs& bc,
    const MeshPtrs& m,
    const label b,
    const scalar* pif,
    const scalar* pb,
    scalar* sn
)
{
    const label f = m.nInternalFaces + b;
    const scalar dc = m.deltaCoeffs[f];
    const label nB = bc.nB;

    switch (static_cast<BcKind>(bc.kind[b]))
    {
        case BcKind::zeroGradient:
        {
            for (int d = 0; d < N; d++)
            {
                sn[d] = 0;
            }
            return;
        }

        case BcKind::fixedGradient:
        {
            for (int d = 0; d < N; d++)
            {
                sn[d] = bc.refGrad[d*nB + b];
            }
            return;
        }

        case BcKind::mixed:
        case BcKind::inletOutlet:
        {
            // valueFraction_*(refValue_ - pif)*deltaCoeffs
            //   + (1.0 - valueFraction_)*refGrad_
            const scalar vf = mixedValueFraction(bc, b);
            for (int d = 0; d < N; d++)
            {
                sn[d] =
                    vf*(bc.refValue[d*nB + b] - pif[d])*dc
                  + (1.0 - vf)*bc.refGrad[d*nB + b];
            }
            return;
        }

        case BcKind::symmetry:
        case BcKind::symmetryPlane:
        {
            if (N != 3)
            {
                for (int d = 0; d < N; d++)
                {
                    sn[d] = 0;
                }
                return;
            }
            // (transform(I - 2.0*sqr(nHat), iF) - iF)*(deltaCoeffs/2.0)
            scalar n[3];
            symmetryNormal(bc, m, b, n);
            const scalar S[6] =
            {
                1.0 - 2.0*(n[0]*n[0]), -(2.0*(n[0]*n[1])), -(2.0*(n[0]*n[2])),
                1.0 - 2.0*(n[1]*n[1]), -(2.0*(n[1]*n[2])),
                1.0 - 2.0*(n[2]*n[2])
            };
            scalar t[3];
            if
            (
                static_cast<BcKind>(bc.kind[b]) == BcKind::symmetryPlane
             && !m.boundaryFaceTail[b]
            )
            {
                // transform(tensor, Field): fused left to right (vectorized
                // body; the scalar epilogue fuses the first product)
                const scalar Sr[9] =
                    {S[0], S[1], S[2], S[1], S[3], S[4], S[2], S[4], S[5]};
                for (int a = 0; a < 3; a++)
                {
                    t[a] = ::fma
                    (
                        Sr[3*a + 2], pif[2],
                        ::fma(Sr[3*a + 1], pif[1], Sr[3*a]*pif[0])
                    );
                }
            }
            else
            {
                // transform(symmTensorField, Field): first product fused
                dotSymmV(S, pif, t);
            }
            const scalar half = dc/2.0;
            for (int d = 0; d < 3; d++)
            {
                sn[d] = (t[d] - pif[d])*half;
            }
            return;
        }

        case BcKind::pressureInletOutletVelocity:
        {
            // normalValue = transform(valueFraction_, refValue_)
            // gradValue = pif + refGrad_/deltaCoeffs
            // transformGradValue = transform(I - valueFraction_, gradValue)
            // (normalValue + transformGradValue - pif)*deltaCoeffs
            scalar vf[6];
            pIOVValueFraction(bc, m, b, vf);
            const scalar rv[3] =
                {bc.refValue[b], bc.refValue[nB + b], bc.refValue[2*nB + b]};
            scalar nv[3];
            dotSymmV(vf, rv, nv);
            scalar gv[3];
            for (int d = 0; d < 3; d++)
            {
                gv[d] = pif[d] + bc.refGrad[d*nB + b]/dc;
            }
            const scalar ivf[6] =
            {
                1.0 - vf[0], -vf[1], -vf[2], 1.0 - vf[3], -vf[4], 1.0 - vf[5]
            };
            scalar tgv[3];
            dotSymmV(ivf, gv, tgv);
            for (int d = 0; d < N; d++)
            {
                sn[d] = (nv[d] + tgv[d] - pif[d])*dc;
            }
            return;
        }

        default:
        {
            // fvPatchField::snGrad(): deltaCoeffs*(*this - patchInternalField())
            for (int d = 0; d < N; d++)
            {
                sn[d] = dc*(pb[d] - pif[d]);
            }
            return;
        }
    }
}


//- snGradTransformDiag() of transform-type faces (vector fields)
__device__ inline void snGradTransformDiag
(
    const BcPtrs& bc,
    const MeshPtrs& m,
    const label b,
    scalar* diag
)
{
    if
    (
        static_cast<BcKind>(bc.kind[b])
     == BcKind::pressureInletOutletVelocity
    )
    {
        scalar vf[6];
        pIOVValueFraction(bc, m, b, vf);
        diag[0] = ::sqrt(ofMag(vf[0]));
        diag[1] = ::sqrt(ofMag(vf[3]));
        diag[2] = ::sqrt(ofMag(vf[5]));
    }
    else
    {
        scalar n[3];
        symmetryNormal(bc, m, b, n);
        diag[0] = ofMag(n[0]);
        diag[1] = ofMag(n[1]);
        diag[2] = ofMag(n[2]);
    }
}


__device__ inline bool isTransformKind(const BcKind k)
{
    return
        k == BcKind::symmetry
     || k == BcKind::symmetryPlane
     || k == BcKind::pressureInletOutletVelocity;
}


//- valueInternalCoeffs() and valueBoundaryCoeffs() of boundary face b
template<int N>
__device__ inline void patchValueCoeffs
(
    const BcPtrs& bc,
    const MeshPtrs& m,
    const label b,
    const scalar* pif,
    const scalar* pb,
    scalar* vic,
    scalar* vbc
)
{
    const label f = m.nInternalFaces + b;
    const scalar dc = m.deltaCoeffs[f];
    const label nB = bc.nB;
    const BcKind kind = static_cast<BcKind>(bc.kind[b]);

    switch (kind)
    {
        case BcKind::zeroGradient:
        {
            for (int d = 0; d < N; d++)
            {
                vic[d] = 1;
                vbc[d] = 0;
            }
            return;
        }

        case BcKind::fixedGradient:
        {
            // one; gradient()/deltaCoeffs
            for (int d = 0; d < N; d++)
            {
                vic[d] = 1;
                vbc[d] = bc.refGrad[d*nB + b]/dc;
            }
            return;
        }

        case BcKind::mixed:
        case BcKind::inletOutlet:
        {
            // Type(one)*(1.0 - valueFraction_);
            // valueFraction_*refValue_
            //   + (1.0 - valueFraction_)*refGrad_/deltaCoeffs
            const scalar vf = mixedValueFraction(bc, b);
            const scalar omvf = 1.0 - vf;
            for (int d = 0; d < N; d++)
            {
                vic[d] = 1.0*omvf;
                vbc[d] = vf*bc.refValue[d*nB + b] + omvf*bc.refGrad[d*nB + b]/dc;
            }
            return;
        }

        default:
        {
            if (isTransformKind(kind))
            {
                // one - snGradTransformDiag();
                // *this - cmptMultiply(valueInternalCoeffs, pif)
                if (N == 3)
                {
                    scalar diag[3];
                    snGradTransformDiag(bc, m, b, diag);
                    for (int d = 0; d < N; d++)
                    {
                        vic[d] = 1.0 - diag[d];
                    }
                }
                else
                {
                    for (int d = 0; d < N; d++)
                    {
                        vic[d] = 1.0;
                    }
                }
                for (int d = 0; d < N; d++)
                {
                    vbc[d] = pb[d] - vic[d]*pif[d];
                }
                return;
            }

            // fixedValue (fixedValue, noSlip, totalPressure): Zero; *this
            for (int d = 0; d < N; d++)
            {
                vic[d] = 0;
                vbc[d] = pb[d];
            }
            return;
        }
    }
}


//- gradientInternalCoeffs() and gradientBoundaryCoeffs() of boundary face b
template<int N>
__device__ inline void patchGradientCoeffs
(
    const BcPtrs& bc,
    const MeshPtrs& m,
    const label b,
    const scalar* pif,
    const scalar* pb,
    scalar* gic,
    scalar* gbc
)
{
    const label f = m.nInternalFaces + b;
    const scalar dc = m.deltaCoeffs[f];
    const label nB = bc.nB;
    const BcKind kind = static_cast<BcKind>(bc.kind[b]);

    switch (kind)
    {
        case BcKind::zeroGradient:
        {
            for (int d = 0; d < N; d++)
            {
                gic[d] = 0;
                gbc[d] = 0;
            }
            return;
        }

        case BcKind::fixedGradient:
        {
            for (int d = 0; d < N; d++)
            {
                gic[d] = 0;
                gbc[d] = bc.refGrad[d*nB + b];
            }
            return;
        }

        case BcKind::mixed:
        case BcKind::inletOutlet:
        {
            // -Type(one)*valueFraction_*deltaCoeffs;
            // valueFraction_*deltaCoeffs*refValue_
            //   + (1.0 - valueFraction_)*refGrad_
            const scalar vf = mixedValueFraction(bc, b);
            for (int d = 0; d < N; d++)
            {
                gic[d] = (-1.0)*vf*dc;
                gbc[d] =
                    vf*dc*bc.refValue[d*nB + b]
                  + (1.0 - vf)*bc.refGrad[d*nB + b];
            }
            return;
        }

        default:
        {
            if (isTransformKind(kind))
            {
                // -deltaCoeffs*snGradTransformDiag();
                // snGrad() - cmptMultiply(gradientInternalCoeffs(), pif)
                if (N == 3)
                {
                    scalar diag[3];
                    snGradTransformDiag(bc, m, b, diag);
                    const scalar mdc = -dc;
                    for (int d = 0; d < N; d++)
                    {
                        gic[d] = mdc*diag[d];
                    }
                }
                else
                {
                    for (int d = 0; d < N; d++)
                    {
                        gic[d] = 0.0;
                    }
                }
                scalar sn[N];
                patchSnGrad<N>(bc, m, b, pif, pb, sn);
                for (int d = 0; d < N; d++)
                {
                    gbc[d] = sn[d] - gic[d]*pif[d];
                }
                return;
            }

            // fixedValue: -one*deltaCoeffs; deltaCoeffs*(*this)
            for (int d = 0; d < N; d++)
            {
                gic[d] = (-1.0)*dc;
                gbc[d] = dc*pb[d];
            }
            return;
        }
    }
}

} // namespace fv
} // namespace gpufv
