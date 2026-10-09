// Gauss linear gradient and the uncorrected surface-normal gradient.

#include "bc/BoundaryCoeffs.cuh"
#include "device/Cuda.hpp"
#include "fv/ConstraintEval.cuh"
#include "mesh/CellFaces.cuh"
#include "mesh/FaceLoops.cuh"
#include "fv/Fv.hpp"
#include "fv/FvMath.cuh"

namespace gpufv
{
namespace fv
{

namespace
{

//- gaussGrad<Type>::gradf of linear-interpolated face values, then
//  gaussGrad<Type>::correctBoundaryConditions. N: field components,
//  G = 3*N gradient components (row-major Sf_i*value_j).
template<int N>
void gaussGradN
(
    const MeshPtrs m,
    const VolIn vf,
    VolOut grad,
    cudaStream_t stream
)
{
    constexpr int G = 3*N;
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar acc[G];
            for (int k = 0; k < G; k++)
            {
                acc[k] = 0;
            }

            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label nb)
            {
                const scalar Sf[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};

                scalar ssf[N];
                const bool isOwner = own;
                if (f < nI)
                {
                    const label P = own ? c : nb;
                    const label Nb = own ? nb : c;
                    const scalar w = m.weights[f];
                    for (int d = 0; d < N; d++)
                    {
                        const scalar vP = vf.in[d*nC + P];
                        const scalar vN = vf.in[d*nC + Nb];
                        ssf[d] = fmaOF(w, vP - vN, vN);
                    }
                }
                else
                {
                    const label b = f - nI;
                    for (int d = 0; d < N; d++)
                    {
                        ssf[d] = vf.bnd[d*nB + b];
                    }
                }

                // igGrad[own] += Sf*ssf, igGrad[nei] -= Sf*ssf (fused)
                for (int i = 0; i < 3; i++)
                {
                    for (int d = 0; d < N; d++)
                    {
                        acc[i*N + d] =
                            isOwner
                          ? fmaOF(Sf[i], ssf[d], acc[i*N + d])
                          : fmaOF(-Sf[i], ssf[d], acc[i*N + d]);
                    }
                }
            });

            const scalar V = m.V[c];
            for (int k = 0; k < G; k++)
            {
                grad.in[k*nC + c] = divSkipZero(acc[k], V);
            }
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
                for (int k = 0; k < G; k++)
                {
                    grad.bnd[k*nB + b] = 0;
                }
                return;
            }

            const label f = nI + b;
            const label c = m.owner[f];

            // gGrad.correctBoundaryConditions(): patchInternalField()
            // (extrapolatedCalculated), or the constraint condition's value
            // on constraint patches
            scalar g[G];
            for (int k = 0; k < G; k++)
            {
                g[k] = grad.in[k*nC + c];
            }
            const PatchConstraint pc =
                static_cast<PatchConstraint>(m.boundaryFaceConstraint[b]);
            if (pc != PatchConstraint::none)
            {
                scalar iF[G];
                for (int k = 0; k < G; k++)
                {
                    iF[k] = g[k];
                }
                constraintValue<G>(m, b, pc, iF, g);
            }

            scalar pif[N];
            scalar pb[N];
            for (int d = 0; d < N; d++)
            {
                pif[d] = vf.in[d*nC + c];
                pb[d] = vf.bnd[d*nB + b];
            }
            scalar sn[N];
            patchSnGrad<N>(vf.bc, m, b, pif, pb, sn);

            // gGrad += n*(snGrad - (n & gGrad))
            scalar n[3];
            faceNormal(m, f, n);

            // n & gGrad is a per-patch field operation
            scalar ndg[N];
            if (N == 1)
            {
                ndg[0] = dotPatch(n, g, m.boundaryFaceTail[b]);
            }
            else
            {
                scalar r[3];
                dotVT(n, g, r);
                for (int d = 0; d < N; d++)
                {
                    ndg[d] = r[d];
                }
            }

            scalar s[N];
            for (int d = 0; d < N; d++)
            {
                s[d] = sn[d] - ndg[d];
            }

            for (int i = 0; i < 3; i++)
            {
                for (int d = 0; d < N; d++)
                {
                    grad.bnd[(i*N + d)*nB + b] = g[i*N + d] + n[i]*s[d];
                }
            }
        },
        stream
    );
}


template<int N>
void snGradUncorrectedN
(
    const MeshPtrs m,
    const bool nonOrth,
    const VolIn vf,
    SurfOut sn,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;
    const scalar* dcs = nonOrth ? m.nonOrthDeltaCoeffs : m.deltaCoeffs;

    parallelForInternalFaces
    (
        m,
        [=] __device__ (const label f, const label P, const label Nb)
        {
            const scalar dc = dcs[f];
            for (int d = 0; d < N; d++)
            {
                sn.in[d*nI + f] = dc*(vf.in[d*nC + Nb] - vf.in[d*nC + P]);
            }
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
                for (int d = 0; d < N; d++)
                {
                    sn.bnd[d*nB + b] = 0;
                }
                return;
            }
            const label c = m.owner[nI + b];
            scalar pif[N];
            scalar pb[N];
            for (int d = 0; d < N; d++)
            {
                pif[d] = vf.in[d*nC + c];
                pb[d] = vf.bnd[d*nB + b];
            }
            scalar s[N];
            patchSnGrad<N>(vf.bc, m, b, pif, pb, s);
            for (int d = 0; d < N; d++)
            {
                sn.bnd[d*nB + b] = s[d];
            }
        },
        stream
    );
}

} // namespace


void gaussGrad
(
    const MeshPtrs& mesh,
    const VolIn& vf,
    VolOut grad,
    cudaStream_t stream
)
{
    switch (vf.nCmpt)
    {
        case 1: gaussGradN<1>(mesh, vf, grad, stream); break;
        case 3: gaussGradN<3>(mesh, vf, grad, stream); break;
        default:
            throw Error
            (
                ErrorCode::unsupported,
                "gradient of a field with " + std::to_string(vf.nCmpt)
              + " components"
            );
    }
}


void snGradUncorrected
(
    const MeshPtrs& mesh,
    const bool nonOrth,
    const VolIn& vf,
    SurfOut sn,
    cudaStream_t stream
)
{
    switch (vf.nCmpt)
    {
        case 1: snGradUncorrectedN<1>(mesh, nonOrth, vf, sn, stream); break;
        case 3: snGradUncorrectedN<3>(mesh, nonOrth, vf, sn, stream); break;
        default:
            throw Error
            (
                ErrorCode::unsupported,
                "snGrad of a field with " + std::to_string(vf.nCmpt)
              + " components"
            );
    }
}

} // namespace fv
} // namespace gpufv
