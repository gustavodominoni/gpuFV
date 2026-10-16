// Surface integration: surfaceIntegrate (fvc::div of a surface field),
// surfaceSum, average and reconstruct.

#include <vector>

#include "device/Cuda.hpp"
#include "fv/Fv.hpp"
#include "fv/FvMath.cuh"
#include "mesh/CellFaces.cuh"
#include "mesh/FaceLoops.cuh"

namespace gpufv
{
namespace fv
{

namespace
{

template<int N>
void surfaceIntegrateN
(
    const MeshPtrs m,
    const SurfIn ssf,
    const SurfIn scale,
    const bool scaled,
    VolOut out,
    const bool extrapolate,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar acc[N];
            for (int d = 0; d < N; d++)
            {
                acc[d] = 0;
            }

            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label)
            {
                if (f < nI)
                {
                    for (int d = 0; d < N; d++)
                    {
                        const scalar v =
                            scaled
                          ? scale.in[f]*ssf.in[d*nI + f]
                          : ssf.in[d*nI + f];
                        if (own)
                        {
                            acc[d] += v;
                        }
                        else
                        {
                            acc[d] -= v;
                        }
                    }
                }
                else
                {
                    const label b = f - nI;
                    for (int d = 0; d < N; d++)
                    {
                        const scalar v =
                            scaled
                          ? scale.bnd[b]*ssf.bnd[d*nB + b]
                          : ssf.bnd[d*nB + b];
                        acc[d] += v;
                    }
                }
            });

            const scalar V = m.V[c];
            for (int d = 0; d < N; d++)
            {
                out.in[d*nC + c] = divSkipZero(acc[d], V);
            }
        },
        stream
    );

    if (extrapolate)
    {
        correctResultBoundary(m, N, out.in, out.bnd, true, stream);
    }
}


//- surfaceSum of the face values value(f, b) (b = -1 on internal faces)
template<int N, class F>
void surfaceSumN
(
    const MeshPtrs m,
    F value,
    scalar* out,
    cudaStream_t stream
)
{
    const label nC = m.nCells;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar acc[N];
            for (int d = 0; d < N; d++)
            {
                acc[d] = 0;
            }
            forEachCellFace(m, c, [&](const label f)
            {
                scalar v[N];
                value(f, v);
                for (int d = 0; d < N; d++)
                {
                    acc[d] += v[d];
                }
            });
            for (int d = 0; d < N; d++)
            {
                out[d*nC + c] = acc[d];
            }
        },
        stream
    );
}

template<int N>
void surfaceSumFieldN
(
    const MeshPtrs m,
    const SurfIn ssf,
    scalar* out,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;

    surfaceSumN<N>
    (
        m,
        [=] __device__ (const label f, scalar* v)
        {
            for (int d = 0; d < N; d++)
            {
                v[d] = f < nI ? ssf.in[d*nI + f] : ssf.bnd[d*nB + (f - nI)];
            }
        },
        out,
        stream
    );
}

} // namespace


void surfaceIntegrate
(
    const MeshPtrs& mesh,
    const SurfIn& ssf,
    const SurfIn* scale,
    VolOut out,
    const bool extrapolate,
    cudaStream_t stream
)
{
    const SurfIn s = scale ? *scale : SurfIn();
    switch (ssf.nCmpt)
    {
        case 1:
            surfaceIntegrateN<1>(mesh, ssf, s, scale, out, extrapolate, stream);
            break;
        case 3:
            surfaceIntegrateN<3>(mesh, ssf, s, scale, out, extrapolate, stream);
            break;
        default:
            throw Error
            (
                ErrorCode::unsupported,
                "surfaceIntegrate of a field with "
              + std::to_string(ssf.nCmpt) + " components"
            );
    }
}


void surfaceSum
(
    const MeshPtrs& m,
    const SurfIn& ssfIn,
    scalar* out,
    cudaStream_t stream
)
{
    const SurfIn ssf = ssfIn;

    switch (ssf.nCmpt)
    {
        case 1: surfaceSumFieldN<1>(m, ssf, out, stream); break;
        case 3: surfaceSumFieldN<3>(m, ssf, out, stream); break;
        default:
            throw Error
            (
                ErrorCode::unsupported,
                "surfaceSum of a field with " + std::to_string(ssf.nCmpt)
              + " components"
            );
    }
}


void average
(
    const MeshPtrs& meshRef,
    const SurfIn& ssfIn,
    VolOut out,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const SurfIn ssf = ssfIn;
    if (ssf.nCmpt != 1)
    {
        throw Error
        (
            ErrorCode::unsupported,
            "average is implemented for scalar fields"
        );
    }

    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    // surfaceSum(magSf*ssf)/surfaceSum(magSf), cell by cell
    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar num = 0;
            scalar den = 0;
            forEachCellFace(m, c, [&](const label f)
            {
                const scalar s = f < nI ? ssf.in[f] : ssf.bnd[f - nI];
                num += m.magSf[f]*s;
                den += m.magSf[f];
            });
            out.in[c] = num/den;
        },
        stream
    );

    // Boundary values of ssf (calculated patches), then
    // correctBoundaryConditions(): constraint patches are re-evaluated
    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            out.bnd[b] = m.boundaryFaceEmpty[b] ? 0 : ssf.bnd[b];
        },
        stream
    );
    correctResultBoundary(m, 1, out.in, out.bnd, false, stream);
}


void averageVolRounded
(
    const MeshPtrs& meshRef,
    const VolIn& vfIn,
    SurfOut sf,
    VolOut out,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const VolIn vf = vfIn;
    if (vf.nCmpt != 1)
    {
        throw Error
        (
            ErrorCode::unsupported,
            "averageVolRounded is implemented for scalar fields"
        );
    }

    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;
    const scalar* w = m.weights;

    // linearInterpolate: w*(vP - vN) + vN, each operation rounded
    parallelForInternalFaces
    (
        m,
        [=] __device__ (const label f, const label P, const label N)
        {
            const scalar vN = vf.in[N];
            sf.in[f] = __dadd_rn(__dmul_rn(w[f], __dsub_rn(vf.in[P], vN)), vN);
        },
        stream
    );
    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            sf.bnd[b] = m.boundaryFaceEmpty[b] ? 0 : vf.bnd[b];
        },
        stream
    );

    // surfaceSum(magSf*ssf)/surfaceSum(magSf): the products are a separate
    // field in OpenFOAM, so each is rounded before it is added
    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar num = 0;
            scalar den = 0;
            forEachCellFace(m, c, [&](const label f)
            {
                const scalar s = f < nI ? sf.in[f] : sf.bnd[f - nI];
                num = __dadd_rn(num, __dmul_rn(m.magSf[f], s));
                den = __dadd_rn(den, m.magSf[f]);
            });
            out.in[c] = __ddiv_rn(num, den);
        },
        stream
    );

    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            out.bnd[b] = m.boundaryFaceEmpty[b] ? 0 : sf.bnd[b];
        },
        stream
    );
    correctResultBoundary(m, 1, out.in, out.bnd, false, stream);
}


void reconstructInverse
(
    const MeshPtrs& meshRef,
    scalar* inv,
    scalar* sfHat,
    scalar* work,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const label nC = m.nCells;
    const label nF = m.nInternalFaces + m.nBoundaryFaces;

    // SfHat = Sf/magSf, once (reconstruct divided per face and call)
    parallelFor
    (
        nF,
        [=] __device__ (const label f)
        {
            sfHat[f] = m.Sfx[f]/m.magSf[f];
            sfHat[nF + f] = m.Sfy[f]/m.magSf[f];
            sfHat[2*nF + f] = m.Sfz[f]/m.magSf[f];
        },
        stream
    );

    // surfaceSum(SfHat*Sf) with SfHat = Sf/magSf
    surfaceSumN<9>
    (
        m,
        [=] __device__ (const label f, scalar* v)
        {
            const scalar Sf[3] = {m.Sfx[f], m.Sfy[f], m.Sfz[f]};
            const scalar SfHat[3] =
                {Sf[0]/m.magSf[f], Sf[1]/m.magSf[f], Sf[2]/m.magSf[f]};
            for (int i = 0; i < 3; i++)
            {
                for (int j = 0; j < 3; j++)
                {
                    v[3*i + j] = SfHat[i]*Sf[j];
                }
            }
        },
        work,
        stream
    );

    // inv(Field<tensor>): components removed when the first cell's tensor
    // is (nearly) singular in that direction (2-D meshes)
    scalar T0[9];
    for (int k = 0; k < 9; k++)
    {
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                &T0[k], work + std::size_t(k)*nC, sizeof(scalar),
                cudaMemcpyDeviceToHost, stream
            )
        );
    }
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));

    const scalar scale = magSqrT(T0);
    const bool rx = T0[0]*T0[0]/scale < ofSmall;
    const bool ry = T0[4]*T0[4]/scale < ofSmall;
    const bool rz = T0[8]*T0[8]/scale < ofSmall;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            scalar T[9];
            for (int k = 0; k < 9; k++)
            {
                T[k] = work[k*nC + c];
            }
            if (rx || ry || rz)
            {
                // tf1Plus += tensor(1,0,0,...) etc. (adds 0 elsewhere)
                if (rx)
                {
                    for (int k = 0; k < 9; k++)
                    {
                        T[k] = T[k] + (k == 0 ? 1.0 : 0.0);
                    }
                }
                if (ry)
                {
                    for (int k = 0; k < 9; k++)
                    {
                        T[k] = T[k] + (k == 4 ? 1.0 : 0.0);
                    }
                }
                if (rz)
                {
                    for (int k = 0; k < 9; k++)
                    {
                        T[k] = T[k] + (k == 8 ? 1.0 : 0.0);
                    }
                }
            }

            scalar r[9];
            invT(T, r);

            if (rx)
            {
                for (int k = 0; k < 9; k++)
                {
                    r[k] = r[k] - (k == 0 ? 1.0 : 0.0);
                }
            }
            if (ry)
            {
                for (int k = 0; k < 9; k++)
                {
                    r[k] = r[k] - (k == 4 ? 1.0 : 0.0);
                }
            }
            if (rz)
            {
                for (int k = 0; k < 9; k++)
                {
                    r[k] = r[k] - (k == 8 ? 1.0 : 0.0);
                }
            }

            for (int k = 0; k < 9; k++)
            {
                inv[k*nC + c] = r[k];
            }
        },
        stream
    );
}


void reconstruct
(
    const MeshPtrs& meshRef,
    const scalar* inv,
    const scalar* sfHat,
    const SurfIn& ssfIn,
    VolOut out,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const SurfIn ssf = ssfIn;
    if (ssf.nCmpt != 1)
    {
        throw Error
        (
            ErrorCode::unsupported,
            "reconstruct is implemented for surface scalar fields"
        );
    }

    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nF = nI + m.nBoundaryFaces;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            // surfaceSum(SfHat*ssf)
            scalar v[3] = {0, 0, 0};
            forEachCellFace(m, c, [&](const label f)
            {
                const scalar s = f < nI ? ssf.in[f] : ssf.bnd[f - nI];
                const scalar SfHat[3] =
                    {sfHat[f], sfHat[nF + f], sfHat[2*nF + f]};
                for (int d = 0; d < 3; d++)
                {
                    v[d] += SfHat[d]*s;
                }
            });

            scalar T[9];
            for (int k = 0; k < 9; k++)
            {
                T[k] = inv[k*nC + c];
            }
            // inv & sum: not fused in OpenFOAM's fvc::reconstruct
            for (int d = 0; d < 3; d++)
            {
                out.in[d*nC + c] =
                    T[3*d]*v[0] + T[3*d + 1]*v[1] + T[3*d + 2]*v[2];
            }
        },
        stream
    );

    correctResultBoundary(m, 3, out.in, out.bnd, true, stream);
}

} // namespace fv
} // namespace gpufv
