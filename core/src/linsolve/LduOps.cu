// lduMatrix operations of OpenFOAM's linear solvers (see LduOps.hpp).

#include "linsolve/LduOps.hpp"

#include <cub/device/device_reduce.cuh>

#include "device/Cuda.hpp"
#include "fv/FvMath.cuh"
#include "mesh/CellFaces.cuh"

namespace gpufv
{
namespace linsolve
{

namespace
{

void requireDiag(const fv::FvMatrix& M, const char* what)
{
    if (!M.hasDiag())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            std::string(what) + ": the matrix has no diagonal"
        );
    }
}


void requireComponent(const fv::FvMatrix& M, const int cmpt, const char* what)
{
    if (cmpt < 0 || cmpt >= M.nCmpt())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            std::string(what) + ": component " + std::to_string(cmpt)
          + " out of range"
        );
    }
}

} // namespace


void segregatedSystem
(
    const fv::FvMatrix& M,
    const int cmpt,
    scalar* diag,
    scalar* source,
    cudaStream_t stream
)
{
    requireDiag(M, "segregatedSystem");
    requireComponent(M, cmpt, "segregatedSystem");

    const MeshPtrs m = M.mesh();
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;
    const scalar* D = M.diagC();
    const scalar* S = M.sourceC() + std::size_t(cmpt)*m.nCells;
    const scalar* ic = M.internalCoeffsC() + std::size_t(cmpt)*nB;
    const scalar* bc = M.boundaryCoeffsC() + std::size_t(cmpt)*nB;

    // addToInternalField over the patches in order: diag[faceCell] +=
    // internalCoeffs, source[faceCell] += boundaryCoeffs (empty patches
    // have no faces in OpenFOAM)
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar d = D[c];
            scalar s = S[c];
            forEachCellFace(m, c, [&](const label f)
            {
                if (f >= nI)
                {
                    const label b = f - nI;
                    if (!m.boundaryFaceEmpty[b])
                    {
                        d += ic[b];
                        s += bc[b];
                    }
                }
            });
            diag[c] = d;
            source[c] = s;
        },
        stream
    );
}


void Amul
(
    const fv::FvMatrix& M,
    const scalar* diag,
    const scalar* psi,
    scalar* Apsi,
    cudaStream_t stream
)
{
    const MeshPtrs m = M.mesh();
    const label nI = m.nInternalFaces;
    const bool offDiag = M.hasLower() || M.hasUpper();
    const scalar* L = offDiag ? M.lowerC() : nullptr;
    const scalar* U = offDiag ? M.upperC() : nullptr;

    // Apsi = diag*psi; then per face Apsi[u] += lower*psi[l],
    // Apsi[l] += upper*psi[u] (fused in OpenFOAM's compiled code)
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar a = diag[c]*psi[c];
            if (offDiag)
            {
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f < nI)
                    {
                        a =
                            (m.owner[f] == c)
                          ? fv::fmaOF(U[f], psi[m.neighbour[f]], a)
                          : fv::fmaOF(L[f], psi[m.owner[f]], a);
                    }
                });
            }
            Apsi[c] = a;
        },
        stream
    );
}


void sumA
(
    const fv::FvMatrix& M,
    const scalar* diag,
    scalar* sA,
    cudaStream_t stream
)
{
    const MeshPtrs m = M.mesh();
    const label nI = m.nInternalFaces;
    const bool offDiag = M.hasLower() || M.hasUpper();
    const scalar* L = offDiag ? M.lowerC() : nullptr;
    const scalar* U = offDiag ? M.upperC() : nullptr;

    // sumA = diag; then sumA[u] += lower, sumA[l] += upper
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar s = diag[c];
            if (offDiag)
            {
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f < nI)
                    {
                        s += (m.owner[f] == c) ? U[f] : L[f];
                    }
                });
            }
            sA[c] = s;
        },
        stream
    );
}


scalar Reductions::sum(const scalar* x, const label n, cudaStream_t stream)
{
    result_.resize(1);
    scalar* r = result_.data();

#ifdef GPUFV_ORACLE_BUILD
    // OpenFOAM's serial sum: res = 0; res += f[i] in index order
    parallelFor
    (
        1,
        [=] __device__ (const label)
        {
            scalar s = 0.0;
            for (label i = 0; i < n; i++)
            {
                s += x[i];
            }
            r[0] = s;
        },
        stream
    );
#else
    if (n == 0)
    {
        result_.setZero(stream);
    }
    else
    {
        std::size_t bytes = 0;
        GPUFV_CUDA_CHECK
        (
            cub::DeviceReduce::Sum(nullptr, bytes, x, r, n, stream)
        );
        if (temp_.size() < bytes)
        {
            temp_.resize(bytes);
        }
        GPUFV_CUDA_CHECK
        (
            cub::DeviceReduce::Sum(temp_.data(), bytes, x, r, n, stream)
        );
    }
#endif

    scalar h = 0;
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync(&h, r, sizeof(scalar), cudaMemcpyDeviceToHost, stream)
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
    return h;
}


Residual initialResidual
(
    const fv::FvMatrix& M,
    const int cmpt,
    const scalar* psi,
    fv::ScratchPool& pool,
    Reductions& reductions,
    cudaStream_t stream
)
{
    const label n = M.mesh().nCells;

    fv::ScratchPool::Handle hD = pool.acquire(n);
    fv::ScratchPool::Handle hS = pool.acquire(n);
    fv::ScratchPool::Handle hA = pool.acquire(n);
    fv::ScratchPool::Handle hT = pool.acquire(n);
    scalar* D = hD.data();
    scalar* S = hS.data();
    scalar* Apsi = hA.data();
    scalar* T = hT.data();

    segregatedSystem(M, cmpt, D, S, stream);
    Amul(M, D, psi, Apsi, stream);

    // normFactor: tmpField = sumA*gAverage(psi);
    // gSum(mag(Apsi - tmpField) + mag(source - tmpField)) + small
    Residual r;
    const scalar avg = n > 0 ? reductions.sum(psi, n, stream)/n : 0;
    sumA(M, D, T, stream);
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            // tmpField is stored before the subtraction: never fused
            const scalar t = __dmul_rn(T[c], avg);
            T[c] = ::fabs(Apsi[c] - t) + ::fabs(S[c] - t);
        },
        stream
    );
    r.normFactor = reductions.sum(T, n, stream) + 1e-20;

    // gSumMag(source - Apsi)/normFactor
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            T[c] = ::fabs(S[c] - Apsi[c]);
        },
        stream
    );
    r.residual = reductions.sum(T, n, stream)/r.normFactor;

    return r;
}

} // namespace linsolve
} // namespace gpufv
