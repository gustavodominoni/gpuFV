// Device evaluation of boundary conditions.
//
// Formulas follow OpenFOAM 13's evaluate()/updateCoeffs() operation by
// operation (see the comments), including the multiply-adds the compiled
// OpenFOAM fuses (fv/FvMath.cuh), so that with --fmad=false the results
// are bitwise identical to OpenFOAM's.

#include "bc/BoundarySet.hpp"
#include "device/Cuda.hpp"

namespace gpufv
{

namespace
{

//- neg(x): 1 if x < 0, else 0 (OpenFOAM's neg)
__device__ inline scalar neg(const scalar x)
{
    return x < 0 ? 1.0 : 0.0;
}

struct BcEvalArgs
{
    label nInternalFaces;
    label nBoundary;
    label nCells;
    int nCmpt;

    const label* owner;
    const label* boundaryFacePatch;
    const std::int8_t* boundaryFaceTail;
    const scalar* Sfx;
    const scalar* Sfy;
    const scalar* Sfz;
    const scalar* magSf;
    const scalar* deltaCoeffs;

    const scalar* internal;
    scalar* boundary;

    const std::int8_t* kind;
    const scalar* refValue;
    const scalar* refGrad;
    const scalar* valueFraction;

    BcDependencies deps;
    bool kinematicPressure;
    bool updateOnly;
};


__device__ void evaluateFace(const BcEvalArgs& a, const label b)
{
    const label nB = a.nBoundary;
    const label f = a.nInternalFaces + b;
    const label c = a.owner[f];
    const BcKind kind = static_cast<BcKind>(a.kind[b]);

    if (a.updateOnly && !isTotalPressureKind(kind))
    {
        return;
    }

    switch (kind)
    {
        case BcKind::hold:
        case BcKind::empty:
            return;

        case BcKind::fixedValue:
        {
            for (int d = 0; d < a.nCmpt; d++)
            {
                a.boundary[d*nB + b] = a.refValue[d*nB + b];
            }
            return;
        }

        case BcKind::zeroGradient:
        {
            // operator==(patchInternalField())
            for (int d = 0; d < a.nCmpt; d++)
            {
                a.boundary[d*nB + b] = a.internal[d*a.nCells + c];
            }
            return;
        }

        case BcKind::fixedGradient:
        {
            // patchInternalField() + gradient_/patch().deltaCoeffs()
            const scalar delta = a.deltaCoeffs[f];
            for (int d = 0; d < a.nCmpt; d++)
            {
                a.boundary[d*nB + b] =
                    a.internal[d*a.nCells + c] + a.refGrad[d*nB + b]/delta;
            }
            return;
        }

        case BcKind::mixed:
        case BcKind::inletOutlet:
        {
            // inletOutlet: valueFraction = neg(phip)
            const scalar vf =
                kind == BcKind::inletOutlet
              ? neg(a.deps.phiBoundary[b])
              : a.valueFraction[b];

            // valueFraction_*refValue_
            //   + (1.0 - valueFraction_)
            //    *(patchInternalField() + refGrad_/patch().deltaCoeffs())
            const scalar delta = a.deltaCoeffs[f];
            const scalar omvf = 1.0 - vf;
            for (int d = 0; d < a.nCmpt; d++)
            {
                const scalar t1 = vf*a.refValue[d*nB + b];
                const scalar t2 =
                    a.internal[d*a.nCells + c] + a.refGrad[d*nB + b]/delta;
                a.boundary[d*nB + b] = t1 + omvf*t2;
            }
            return;
        }

        case BcKind::symmetry:
        case BcKind::symmetryPlane:
        {
            if (a.nCmpt == 1)
            {
                // Scalar specialisation: patchInternalField()
                a.boundary[b] = a.internal[c];
                return;
            }

            // (iF + transform(I - 2.0*sqr(nHat), iF))/2.0, with the face
            // normal (basicSymmetry) or the patch normal (symmetryPlane)
            const bool plane = (kind == BcKind::symmetryPlane);
            const scalar nx = plane ? a.refValue[b] : a.Sfx[f]/a.magSf[f];
            const scalar ny = plane ? a.refValue[nB + b] : a.Sfy[f]/a.magSf[f];
            const scalar nz =
                plane ? a.refValue[2*nB + b] : a.Sfz[f]/a.magSf[f];

            // SphericalTensor - SymmTensor negates the off-diagonals
            const scalar xx = 1.0 - 2.0*(nx*nx);
            const scalar xy = -(2.0*(nx*ny));
            const scalar xz = -(2.0*(nx*nz));
            const scalar yy = 1.0 - 2.0*(ny*ny);
            const scalar yz = -(2.0*(ny*nz));
            const scalar zz = 1.0 - 2.0*(nz*nz);

            const scalar vx = a.internal[c];
            const scalar vy = a.internal[a.nCells + c];
            const scalar vz = a.internal[2*a.nCells + c];

            // transform(S, v) = S & v as OpenFOAM's compiled code fuses it:
            // per-face rotations (symmTensorField) fuse the first product,
            // the single rotation of symmetryPlane fuses left to right
            scalar tx, ty, tz;
            if (plane && !a.boundaryFaceTail[b])
            {
                tx = ::fma(xz, vz, ::fma(xy, vy, xx*vx));
                ty = ::fma(yz, vz, ::fma(yy, vy, xy*vx));
                tz = ::fma(zz, vz, ::fma(yz, vy, xz*vx));
            }
            else
            {
                tx = ::fma(xz, vz, ::fma(xx, vx, xy*vy));
                ty = ::fma(yz, vz, ::fma(xy, vx, yy*vy));
                tz = ::fma(zz, vz, ::fma(xz, vx, yz*vy));
            }

            a.boundary[b] = (vx + tx)/2.0;
            a.boundary[nB + b] = (vy + ty)/2.0;
            a.boundary[2*nB + b] = (vz + tz)/2.0;
            return;
        }

        case BcKind::pressureInletOutletVelocity:
        {
            // valueFraction = neg(phip)*(I - sqr(nf))
            const scalar nx = a.Sfx[f]/a.magSf[f];
            const scalar ny = a.Sfy[f]/a.magSf[f];
            const scalar nz = a.Sfz[f]/a.magSf[f];
            const scalar ng = neg(a.deps.phiBoundary[b]);

            const scalar vxx = ng*(1.0 - nx*nx);
            const scalar vxy = ng*(-(nx*ny));
            const scalar vxz = ng*(-(nx*nz));
            const scalar vyy = ng*(1.0 - ny*ny);
            const scalar vyz = ng*(-(ny*nz));
            const scalar vzz = ng*(1.0 - nz*nz);

            // normalValue = transform(valueFraction_, refValue_)
            const scalar rx = a.refValue[b];
            const scalar ry = a.refValue[nB + b];
            const scalar rz = a.refValue[2*nB + b];
            const scalar nvx = ::fma(vxz, rz, ::fma(vxx, rx, vxy*ry));
            const scalar nvy = ::fma(vyz, rz, ::fma(vxy, rx, vyy*ry));
            const scalar nvz = ::fma(vzz, rz, ::fma(vxz, rx, vyz*ry));

            // gradValue = patchInternalField() + refGrad_/deltaCoeffs
            const scalar delta = a.deltaCoeffs[f];
            const scalar gx = a.internal[c] + a.refGrad[b]/delta;
            const scalar gy =
                a.internal[a.nCells + c] + a.refGrad[nB + b]/delta;
            const scalar gz =
                a.internal[2*a.nCells + c] + a.refGrad[2*nB + b]/delta;

            // transformGradValue = transform(I - valueFraction_, gradValue)
            const scalar ixx = 1.0 - vxx;
            const scalar ixy = -vxy;
            const scalar ixz = -vxz;
            const scalar iyy = 1.0 - vyy;
            const scalar iyz = -vyz;
            const scalar izz = 1.0 - vzz;
            const scalar tgx = ::fma(ixz, gz, ::fma(ixx, gx, ixy*gy));
            const scalar tgy = ::fma(iyz, gz, ::fma(ixy, gx, iyy*gy));
            const scalar tgz = ::fma(izz, gz, ::fma(ixz, gx, iyz*gy));

            a.boundary[b] = nvx + tgx;
            a.boundary[nB + b] = nvy + tgy;
            a.boundary[2*nB + b] = nvz + tgz;
            return;
        }

        case BcKind::totalPressure:
        case BcKind::prghTotalPressure:
        {
            const scalar ng = neg(a.deps.phiBoundary[b]);
            const scalar ux = a.deps.UBoundary[b];
            const scalar uy = a.deps.UBoundary[nB + b];
            const scalar uz = a.deps.UBoundary[2*nB + b];
            // magSqr(Up), a per-patch field loop: fused left to right, the
            // first product in the scalar epilogue
            const scalar magSqrU =
                a.boundaryFaceTail[b]
              ? ::fma(uz, uz, ::fma(ux, ux, uy*uy))
              : ::fma(uz, uz, ::fma(uy, uy, ux*ux));

            const label patchi = a.boundaryFacePatch[b];
            scalar K0mKp;

            if (a.deps.UPatchHasTv && a.deps.UPatchHasTv[patchi] != 0)
            {
                // 0.5*neg(phip)*magSqr(tv) - 0.5*neg(phip)*magSqr(Up)
                const scalar hn = 0.5*ng;
                K0mKp =
                    hn*a.deps.UPatchTvMagSqr[patchi] - hn*magSqrU;
            }
            else
            {
                // -0.5*neg(phip)*magSqr(Up)
                K0mKp = (-0.5*ng)*magSqrU;
            }

            const scalar p0 = a.refValue[b];
            if (kind == BcKind::prghTotalPressure)
            {
                // PrghPressure::updateCoeffs: operator==(*this
                // - rhop*((g & Cf) - ghRef)), separate field operations
                const scalar rhop = a.deps.rhoBoundary[b];
                const scalar pt = __dadd_rn(p0, __dmul_rn(rhop, K0mKp));
                a.boundary[b] = __dsub_rn(pt, __dmul_rn(rhop, a.refGrad[b]));
                return;
            }
            a.boundary[b] =
                a.kinematicPressure
              ? p0 + K0mKp
              : p0 + a.deps.rhoBoundary[b]*K0mKp;
            return;
        }
    }
}

} // namespace


void BoundarySet::evaluate
(
    const MeshPtrs& mesh,
    const scalar* internal,
    scalar* boundary,
    const BcDependencies& deps,
    cudaStream_t stream,
    const bool updateOnly
) const
{
    if (updateOnly && !hasTotalPressure_)
    {
        return;
    }

    if (tensorTransformPatches_)
    {
        throw Error
        (
            ErrorCode::unsupported,
            "evaluating symmetry-type boundary conditions of tensor fields"
            " is not implemented"
        );
    }

    if (needsPhi_ && !deps.phiBoundary)
    {
        throw Error
        (
            ErrorCode::notFound,
            "boundary evaluation needs the flux field '" + phiName_ + "'"
        );
    }
    if (needsU_ && !deps.UBoundary)
    {
        throw Error
        (
            ErrorCode::notFound,
            "boundary evaluation needs the velocity field '" + UName_ + "'"
        );
    }
    if (needsRho_ && !deps.rhoBoundary)
    {
        throw Error
        (
            ErrorCode::notFound,
            "boundary evaluation needs the density field '" + rhoName_ + "'"
        );
    }

    BcEvalArgs a;
    a.nInternalFaces = mesh.nInternalFaces;
    a.nBoundary = mesh.nBoundaryFaces;
    a.nCells = mesh.nCells;
    a.nCmpt = nCmpt_;
    a.owner = mesh.owner;
    a.boundaryFacePatch = mesh.boundaryFacePatch;
    a.boundaryFaceTail = mesh.boundaryFaceTail;
    a.Sfx = mesh.Sfx;
    a.Sfy = mesh.Sfy;
    a.Sfz = mesh.Sfz;
    a.magSf = mesh.magSf;
    a.deltaCoeffs = mesh.deltaCoeffs;
    a.internal = internal;
    a.boundary = boundary;
    a.kind = kind_.data();
    a.refValue = refValue_.data();
    a.refGrad = refGrad_.data();
    a.valueFraction = valueFraction_.data();
    a.deps = deps;
    a.kinematicPressure = (dimensions_ == Dimensions::kinematicPressure);
    a.updateOnly = updateOnly;

    parallelFor
    (
        mesh.nBoundaryFaces,
        [a] __device__ (const label b)
        {
            evaluateFace(a, b);
        },
        stream
    );
}

} // namespace gpufv
