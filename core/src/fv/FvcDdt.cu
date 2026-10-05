// Explicit Euler time derivatives: fvc::ddt and fvc::ddtCorr.

#include "device/Cuda.hpp"
#include "fv/Fv.hpp"
#include "fv/FvMath.cuh"

namespace gpufv
{
namespace fv
{

void fvcDdt
(
    const MeshPtrs& meshRef,
    const scalar rDeltaT,
    const VolIn& vfIn,
    const VolIn& vf0In,
    const VolIn* rhoIn,
    const VolIn* rho0In,
    VolOut out,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const VolIn vf = vfIn;
    const VolIn vf0 = vf0In;
    const int nc = vf.nCmpt;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    if (!rhoIn)
    {
        // rDeltaT*(vf - vf.oldTime())
        parallelFor
        (
            nc*nC,
            [=] __device__ (const label i)
            {
                out.in[i] = rDeltaT*(vf.in[i] - vf0.in[i]);
            },
            stream
        );
        parallelFor
        (
            nc*nB,
            [=] __device__ (const label i)
            {
                out.bnd[i] =
                    m.boundaryFaceEmpty[i % nB]
                  ? 0
                  : rDeltaT*(vf.bnd[i] - vf0.bnd[i]);
            },
            stream
        );
        return;
    }

    // rDeltaT*(rho*vf - rho.oldTime()*vf.oldTime())
    const VolIn rho = *rhoIn;
    const VolIn rho0 = *rho0In;
    parallelFor
    (
        nc*nC,
        [=] __device__ (const label i)
        {
            const label c = i % nC;
            out.in[i] =
                rDeltaT*(rho.in[c]*vf.in[i] - rho0.in[c]*vf0.in[i]);
        },
        stream
    );
    parallelFor
    (
        nc*nB,
        [=] __device__ (const label i)
        {
            const label b = i % nB;
            out.bnd[i] =
                m.boundaryFaceEmpty[b]
              ? 0
              : rDeltaT*(rho.bnd[b]*vf.bnd[i] - rho0.bnd[b]*vf0.bnd[i]);
        },
        stream
    );
}


void ddtCorr
(
    const MeshPtrs& meshRef,
    const scalar rDeltaT,
    const VolIn& U0In,
    const SurfIn& phi0In,
    SurfOut out,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const VolIn U0 = U0In;
    const SurfIn phi0 = phi0In;
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    // phiCorr = phi.oldTime() - (Sf & linearInterpolate(U.oldTime()))
    // ddtCouplingCoeff = 1 - min(mag(phiCorr)/(mag(phi) + small), 1)
    // ddtCorr = ddtCouplingCoeff*rDeltaT*phiCorr
    parallelFor
    (
        nI,
        [=] __device__ (const label f)
        {
            const label P = m.owner[f];
            const label Nb = m.neighbour[f];
            const scalar w = m.weights[f];
            scalar Uf[3];
            for (int d = 0; d < 3; d++)
            {
                const scalar uP = U0.in[d*nC + P];
                const scalar uN = U0.in[d*nC + Nb];
                Uf[d] = fmaOF(w, uP - uN, uN);
            }
            const scalar Sf[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};
            const scalar phiCorr = phi0.in[f] - dot(Sf, Uf);
            const scalar coeff =
                1 - ofMin(ofMag(phiCorr)/(ofMag(phi0.in[f]) + ofSmall), 1);
            out.in[f] = coeff*rDeltaT*phiCorr;
        },
        stream
    );

    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            if (m.boundaryFaceEmpty[b])
            {
                out.bnd[b] = 0;
                return;
            }
            const label f = nI + b;
            const scalar Sf[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};
            const scalar Ub[3] = {U0.bnd[b], U0.bnd[nB + b], U0.bnd[2*nB + b]};
            const scalar phiCorr =
                phi0.bnd[b] - dotPatch(Sf, Ub, m.boundaryFaceTail[b]);

            // The coupling coefficient is zero on non-coupled patches
            const scalar coeff = 0;
            out.bnd[b] = coeff*rDeltaT*phiCorr;
        },
        stream
    );
}

} // namespace fv
} // namespace gpufv
