// lduMatrix operations of OpenFOAM's linear solvers (see LduOps.hpp).

#include "linsolve/LduOps.hpp"

#include <cub/device/device_reduce.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <cub/iterator/transform_input_iterator.cuh>

#include "device/Cuda.hpp"
#include "fv/FvMath.cuh"
#include "gpufv/Speedup.hpp"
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


// * * * * * * * * * * * * * * * * Reductions  * * * * * * * * * * * * * * //

enum class SumKind
{
    sum,
    sumMag,
    sumProd,
    sumSqr
};

#ifdef GPUFV_ORACLE_BUILD

//- OpenFOAM's serial sums: s = 0, then the terms in index order. Products
//  are rounded, except the trailing ones OpenFOAM's compiled loops fuse
//  (sumProd<scalar>: the last of an odd count; inlined sumSqr: the up to 3
//  after the 4-wide vector body). The block stages tiles in shared memory;
//  thread 0 accumulates.
template<SumKind K>
__global__ void sequentialSum
(
    const scalar* __restrict__ x,
    const scalar* __restrict__ y,
    const label n,
    scalar* __restrict__ out
)
{
    constexpr int tile = 256;
    __shared__ scalar xs[tile];
    __shared__ scalar ys[tile];

    const label nRounded =
        K == SumKind::sumProd ? n - (n & 1)
      : K == SumKind::sumSqr ? (n & ~label(3))
      : n;

    scalar s = 0.0;
    for (label base = 0; base < nRounded; base += tile)
    {
        const label i = base + label(threadIdx.x);
        if (i < nRounded)
        {
            xs[threadIdx.x] = x[i];
            if (K == SumKind::sumProd)
            {
                ys[threadIdx.x] = y[i];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            const label m = min(label(tile), nRounded - base);
            for (label k = 0; k < m; k++)
            {
                const scalar a = xs[k];
                switch (K)
                {
                    case SumKind::sum: s += a; break;
                    case SumKind::sumMag: s += ::fabs(a); break;
                    case SumKind::sumProd: s += __dmul_rn(a, ys[k]); break;
                    case SumKind::sumSqr: s += __dmul_rn(a, a); break;
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        for (label i = nRounded; i < n; i++)
        {
            s = K == SumKind::sumProd ? ::fma(x[i], y[i], s) : ::fma(x[i], x[i], s);
        }
        out[0] = s;
    }
}

template<SumKind K>
void deviceSum
(
    const scalar* x,
    const scalar* y,
    const label n,
    scalar* out,
    DeviceBuffer<unsigned char>&,
    cudaStream_t stream
)
{
    sequentialSum<K><<<1, 256, 0, stream>>>(x, y, n, out);
    GPUFV_CUDA_CHECK(cudaGetLastError());
}

#else

struct Term
{
    SumKind kind;
    const scalar* x;
    const scalar* y;

    __host__ __device__ scalar operator()(const label i) const
    {
        switch (kind)
        {
            case SumKind::sumMag: return ::fabs(x[i]);
            case SumKind::sumProd: return x[i]*y[i];
            case SumKind::sumSqr: return x[i]*x[i];
            default: return x[i];
        }
    }
};

template<SumKind K>
void deviceSum
(
    const scalar* x,
    const scalar* y,
    const label n,
    scalar* out,
    DeviceBuffer<unsigned char>& temp,
    cudaStream_t stream
)
{
    if (n == 0)
    {
        GPUFV_CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(scalar), stream));
        return;
    }
    using Counting = cub::CountingInputIterator<label>;
    const cub::TransformInputIterator<scalar, Term, Counting> terms
    (
        Counting(0),
        Term{K, x, y}
    );
    std::size_t bytes = 0;
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Sum(nullptr, bytes, terms, out, n, stream)
    );
    if (temp.size() < bytes)
    {
        temp.resize(bytes);
    }
    GPUFV_CUDA_CHECK
    (
        cub::DeviceReduce::Sum(temp.data(), bytes, terms, out, n, stream)
    );
}

#endif

} // namespace


// * * * * * * * * * * * * * * * * Reductions  * * * * * * * * * * * * * * //

scalar Reductions::sum(const scalar* x, const label n, cudaStream_t stream)
{
    result_.resize(1);
    sumTo(x, n, result_.data(), stream);
    hostResult_.reserve(1);
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            hostResult_.data(), result_.data(), sizeof(scalar),
            cudaMemcpyDeviceToHost, stream
        )
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
    return hostResult_.data()[0];
}


void Reductions::sumTo
(
    const scalar* x,
    const label n,
    scalar* out,
    cudaStream_t stream
)
{
    deviceSum<SumKind::sum>(x, nullptr, n, out, temp_, stream);
}


void Reductions::sumMagTo
(
    const scalar* x,
    const label n,
    scalar* out,
    cudaStream_t stream
)
{
    deviceSum<SumKind::sumMag>(x, nullptr, n, out, temp_, stream);
}


void Reductions::sumProdTo
(
    const scalar* x,
    const scalar* y,
    const label n,
    scalar* out,
    cudaStream_t stream
)
{
    deviceSum<SumKind::sumProd>(x, y, n, out, temp_, stream);
}


void Reductions::sumSqrTo
(
    const scalar* x,
    const label n,
    scalar* out,
    cudaStream_t stream
)
{
    deviceSum<SumKind::sumSqr>(x, nullptr, n, out, temp_, stream);
}


scalar* Reductions::slots(const int n, cudaStream_t stream)
{
    if (slots_.size() < std::size_t(n))
    {
        slots_.resize(n);
    }
    slots_.setZero(stream);
    return slots_.data();
}


const scalar* Reductions::fetch(const int n, cudaStream_t stream)
{
    hostSlots_.reserve(std::max(n, 16));
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            hostSlots_.data(), slots_.data(), n*sizeof(scalar),
            cudaMemcpyDeviceToHost, stream
        )
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
    return hostSlots_.data();
}


// * * * * * * * * * * * * * * * Matrix operations * * * * * * * * * * * * //

LduSystem lduSystem
(
    const fv::FvMatrix& M,
    const scalar* diag,
    const CellColouring& colouring
)
{
    LduSystem A;
    A.mesh = M.mesh();
    A.diag = diag;
    if (M.hasLower() || M.hasUpper())
    {
        A.lower = M.lowerC();
        A.upper = M.upperC();
    }
    A.nColours = colouring.nColours;
    A.colourOffsets = colouring.offsets.data();
    return A;
}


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
    const LduSystem& A,
    const scalar* psi,
    scalar* Apsi,
    cudaStream_t stream
)
{
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* D = A.diag;
    const scalar* L = A.lower;
    const scalar* U = A.upper;

    // Apsi = diag*psi; then per face Apsi[u] += lower*psi[l],
    // Apsi[l] += upper*psi[u] (fused in OpenFOAM's compiled code)
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar a = D[c]*psi[c];
            if (L)
            {
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label nb)
                    {
                        if (f < nI)
                        {
                            a =
                                own
                              ? fv::fmaOF(U[f], psi[nb], a)
                              : fv::fmaOF(L[f], psi[nb], a);
                        }
                    }
                );
            }
            Apsi[c] = a;
        },
        stream
    );
}


void residual
(
    const LduSystem& A,
    const scalar* psi,
    const scalar* b,
    scalar* rA,
    cudaStream_t stream
)
{
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* D = A.diag;
    const scalar* L = A.lower;
    const scalar* U = A.upper;

    // rA = source - diag*psi; then per face rA[u] -= lower*psi[l],
    // rA[l] -= upper*psi[u], all fused
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar r = fv::fmaOF(-D[c], psi[c], b[c]);
            if (L)
            {
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label nb)
                    {
                        if (f < nI)
                        {
                            r =
                                own
                              ? fv::fmaOF(-U[f], psi[nb], r)
                              : fv::fmaOF(-L[f], psi[nb], r);
                        }
                    }
                );
            }
            rA[c] = r;
        },
        stream
    );
}


void sumA(const LduSystem& A, scalar* sA, cudaStream_t stream)
{
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* D = A.diag;
    const scalar* L = A.lower;
    const scalar* U = A.upper;

    // sumA = diag; then sumA[u] += lower, sumA[l] += upper
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar s = D[c];
            if (L)
            {
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label)
                    {
                        if (f < nI)
                        {
                            s += own ? U[f] : L[f];
                        }
                    }
                );
            }
            sA[c] = s;
        },
        stream
    );
}


void startPass
(
    const LduSystem& A,
    const scalar* psi,
    const scalar* b,
    scalar* Apsi,
    scalar* rA,
    scalar* sA,
    cudaStream_t stream
)
{
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* D = A.diag;
    const scalar* L = A.lower;
    const scalar* U = A.upper;

    // Amul's, subtract's and sumA's arithmetic, in one gather. The product
    // and the subtraction are rounded on their own, as in the separate
    // kernels (no contraction of b - D*psi into an FMA)
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar a = __dmul_rn(D[c], psi[c]);
            scalar s = D[c];
            if (L)
            {
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label nb)
                    {
                        if (f < nI)
                        {
                            if (own)
                            {
                                a = fv::fmaOF(U[f], psi[nb], a);
                                s += U[f];
                            }
                            else
                            {
                                a = fv::fmaOF(L[f], psi[nb], a);
                                s += L[f];
                            }
                        }
                    }
                );
            }
            Apsi[c] = a;
            rA[c] = __dsub_rn(b[c], a);
            sA[c] = s;
        },
        stream
    );
}


void normFactorFromSumA
(
    const label n,
    const scalar* psi,
    const scalar* b,
    const scalar* Apsi,
    scalar* sA,
    scalar* sumPsi,
    scalar* out,
    Reductions& reductions,
    cudaStream_t stream
)
{
    // tmpField = sumA*gAverage(psi);
    // gSum(mag(Apsi - tmpField) + mag(source - tmpField))
    reductions.sumTo(psi, n, sumPsi, stream);
    scalar* tmp = sA;

    // GPUFV_SPEEDUP bit 4: gAverage(psi) by one thread into the sum's slot
    // (read by nothing else), not divided again in every cell
    const bool once = speedup(speedupSolverScalars);
    if (once)
    {
        parallelFor
        (
            1,
            [=] __device__ (const label)
            {
                sumPsi[0] = sumPsi[0]/scalar(n);
            },
            stream
        );
    }
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            const scalar avg = once ? sumPsi[0] : sumPsi[0]/scalar(n);

            // tmpField is stored before the subtraction: never fused
            const scalar t = __dmul_rn(tmp[c], avg);
            tmp[c] = ::fabs(Apsi[c] - t) + ::fabs(b[c] - t);
        },
        stream
    );
    reductions.sumTo(tmp, n, out, stream);
}


void normFactorSum
(
    const LduSystem& A,
    const scalar* psi,
    const scalar* b,
    const scalar* Apsi,
    scalar* tmp,
    scalar* sumPsi,
    scalar* out,
    Reductions& reductions,
    cudaStream_t stream
)
{
    sumA(A, tmp, stream);
    normFactorFromSumA
    (
        A.mesh.nCells, psi, b, Apsi, tmp, sumPsi, out, reductions, stream
    );
}


Residual initialResidual
(
    const fv::FvMatrix& M,
    const int cmpt,
    const scalar* psi,
    const CellColouring& colouring,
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
    const LduSystem A = lduSystem(M, D, colouring);
    Amul(A, psi, Apsi, stream);

    // slots: 0 sum(psi), 1 normFactor sum, 2 sumMag(source - Apsi)
    scalar* s = reductions.slots(3, stream);
    normFactorSum(A, psi, S, Apsi, T, s, s + 1, reductions, stream);
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            T[c] = S[c] - Apsi[c];
        },
        stream
    );
    reductions.sumMagTo(T, n, s + 2, stream);

    const scalar* h = reductions.fetch(3, stream);
    Residual r;
    r.normFactor = h[1] + 1e-20;
    r.residual = h[2]/r.normFactor;
    return r;
}

} // namespace linsolve
} // namespace gpufv
