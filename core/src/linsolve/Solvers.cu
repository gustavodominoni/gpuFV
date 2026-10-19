// OpenFOAM's segregated linear solvers on the GPU (see Solvers.hpp).
//
// Ports of PCG.C, PBiCGStab.C, smoothSolver.C and diagonalSolver.C of
// OpenFOAM-13. Vector updates use the fused forms of the package's compiled
// loops (tools/fmaprobe/krylov_*.C):
//   PCG        pA = fma(beta, pA, wA); psi = fma(alpha, pA, psi);
//              rA = fma(-alpha, wA, rA)
//   PBiCGStab  pA = fma(beta, fma(-omega, AyA, pA), rA);
//              sA = fma(-alpha, AyA, rA); psi = fma(alpha, yA, psi) (sA
//              converged); psi = psi + fma(alpha, yA, omega*zA);
//              rA = fma(-omega, tA, sA)
//   DILU/DIC   w = fma(-(rD*a), w_n, w)

#include "linsolve/Solvers.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>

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

// solverPerformance's small_, vsmall_ (vSmall) and great_
constexpr scalar small_ = 1e-20;
constexpr scalar vsmall_ = 1e-300;


//- SolverPerformance::checkConvergence
bool checkConvergence(Performance& p, const SolverControls& c)
{
    p.converged =
        p.finalResidual < c.tolerance
     || (c.relTol > small_ && p.finalResidual < c.relTol*p.initialResidual);
    return p.converged;
}


// Off-diagonal coefficients in the gathers (forEachCellFaceNb): A[c][nb] is
// upper for the owner's row and lower for the neighbour's (own ? U : L);
// A[nb][c] is the other one (own ? L : U).


//- The cells of colour k (device) and their number
const label* colourCells(const LduSystem& A, const label k, label& count)
{
    const label start = A.colourOffsets[k];
    count = A.colourOffsets[k + 1] - start;
    return A.mesh.colourCells + start;
}


// * * * * * * * * * * * * * * * * Preconditioners  * * * * * * * * * * * * //

enum class PrecondKind
{
    none,
    diagonal,
    DIC,    //!< DIC and DILU are one multicolour incomplete factorisation;
    DILU    //   the names select OpenFOAM's symmetric/asymmetric tables
};


struct Preconditioner
{
    PrecondKind kind = PrecondKind::none;
    fv::ScratchPool::Handle rD;
};


//- The preconditioner's reciprocal diagonal: 1/D (diagonal), or the
//  multicolour incomplete factorisation's (DIC/DILU): colour by colour,
//  rD = D - sum over earlier-coloured neighbours n of A[c][n]*A[n][c]/rD[n],
//  then the reciprocal
void setupPreconditioner
(
    Preconditioner& P,
    const PrecondKind kind,
    const LduSystem& A,
    fv::ScratchPool& pool,
    cudaStream_t stream
)
{
    P.kind = kind;
    const label n = A.mesh.nCells;
    if (kind == PrecondKind::none)
    {
        return;
    }

    P.rD = pool.acquire(n);
    scalar* rD = P.rD.data();
    const scalar* D = A.diag;

    if (kind == PrecondKind::diagonal)
    {
        parallelFor
        (
            n,
            [=] __device__ (const label c)
            {
                rD[c] = 1.0/D[c];
            },
            stream
        );
        return;
    }

    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            rD, D, n*sizeof(scalar), cudaMemcpyDeviceToDevice, stream
        )
    );
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* L = A.lower;
    const scalar* U = A.upper;
    for (label k = 1; k < A.nColours; k++)
    {
        label count;
        const label* cells = colourCells(A, k, count);
        parallelFor
        (
            count,
            [=] __device__ (const label t)
            {
                const label c = cells[t];
                scalar d = rD[c];
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label nb)
                {
                    if (f < nI)
                    {
                        const scalar a = own ? U[f] : L[f];
                        if (m.cellColour[nb] < k)
                        {
                            d -= __dmul_rn(a, own ? L[f] : U[f])/rD[nb];
                        }
                    }
                });
                rD[c] = d;
            },
            stream
        );
    }
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            rD[c] = 1.0/rD[c];
        },
        stream
    );
}


//- w = M^-1 r. DIC/DILU: forward w = rD*r - sum over earlier colours of
//  rD*A[c][n]*w[n], colours ascending; backward w -= sum over later colours
//  of rD*A[c][n]*w[n], colours descending
void precondition
(
    const Preconditioner& P,
    const LduSystem& A,
    scalar* w,
    const scalar* r,
    cudaStream_t stream
)
{
    const label n = A.mesh.nCells;
    const scalar* rD = P.rD.data();

    switch (P.kind)
    {
        case PrecondKind::none:
        {
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    w, r, n*sizeof(scalar), cudaMemcpyDeviceToDevice, stream
                )
            );
            return;
        }

        case PrecondKind::diagonal:
        {
            parallelFor
            (
                n,
                [=] __device__ (const label c)
                {
                    w[c] = rD[c]*r[c];
                },
                stream
            );
            return;
        }

        case PrecondKind::DIC:
        case PrecondKind::DILU:
            break;
    }

    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* L = A.lower;
    const scalar* U = A.upper;

    for (label k = 0; k < A.nColours; k++)
    {
        label count;
        const label* cells = colourCells(A, k, count);
        parallelFor
        (
            count,
            [=] __device__ (const label t)
            {
                const label c = cells[t];
                const scalar rDc = rD[c];
                scalar s = rDc*r[c];
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label nb)
                {
                    if (f < nI)
                    {
                        const scalar a = own ? U[f] : L[f];
                        if (m.cellColour[nb] < k)
                        {
                            s = fv::fmaOF(-__dmul_rn(rDc, a), w[nb], s);
                        }
                    }
                });
                w[c] = s;
            },
            stream
        );
    }

    for (label k = A.nColours - 2; k >= 0; k--)
    {
        label count;
        const label* cells = colourCells(A, k, count);
        parallelFor
        (
            count,
            [=] __device__ (const label t)
            {
                const label c = cells[t];
                const scalar rDc = rD[c];
                scalar s = w[c];
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label nb)
                {
                    if (f < nI)
                    {
                        const scalar a = own ? U[f] : L[f];
                        if (m.cellColour[nb] > k)
                        {
                            s = fv::fmaOF(-__dmul_rn(rDc, a), w[nb], s);
                        }
                    }
                });
                w[c] = s;
            },
            stream
        );
    }
}


// * * * * * * * * * * * * * * * * * Smoothers  * * * * * * * * * * * * * * //

//- Update the cells of colour k: psi = (b - sum A[c][n]*psi[n])/D
void gaussSeidelColour
(
    const LduSystem& A,
    const label k,
    scalar* psi,
    const scalar* b,
    cudaStream_t stream
)
{
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* D = A.diag;
    const scalar* L = A.lower;
    const scalar* U = A.upper;

    label count;
    const label* cells = colourCells(A, k, count);
    parallelFor
    (
        count,
        [=] __device__ (const label t)
        {
            const label c = cells[t];
            scalar s = b[c];
            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label nb)
            {
                if (f < nI)
                {
                    const scalar a = own ? U[f] : L[f];
                    s = fv::fmaOF(-a, psi[nb], s);
                }
            });
            psi[c] = s/D[c];
        },
        stream
    );
}


//- Multicolour Gauss-Seidel: each colour updated from the latest values of
//  the others, colours ascending; symmetric adds a descending pass (the
//  last colour is not repeated: its update would be identical)
void gaussSeidel
(
    const LduSystem& A,
    scalar* psi,
    const scalar* b,
    const label nSweeps,
    const bool symmetric,
    cudaStream_t stream
)
{
    for (label sweep = 0; sweep < nSweeps; sweep++)
    {
        for (label k = 0; k < A.nColours; k++)
        {
            gaussSeidelColour(A, k, psi, b, stream);
        }
        if (symmetric)
        {
            for (label k = A.nColours - 2; k >= 0; k--)
            {
                gaussSeidelColour(A, k, psi, b, stream);
            }
        }
    }
}


//- Up to three components of one matrix (the off-diagonal coefficients are
//  shared; the diagonals and sources are each component's own)
struct Components
{
    int n = 0;
    scalar* psi[3] = {nullptr, nullptr, nullptr};
    const scalar* b[3] = {nullptr, nullptr, nullptr};
    const scalar* D[3] = {nullptr, nullptr, nullptr};
};


//- gaussSeidelColour for the components whose bit is set in active, in one
//  pass over the coefficients: per component the arithmetic of
//  gaussSeidelColour, so the results are the same
void gaussSeidelColourComponents
(
    const LduSystem& A,
    const label k,
    const Components& x,
    const unsigned active,
    cudaStream_t stream
)
{
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* L = A.lower;
    const scalar* U = A.upper;

    label count;
    const label* cells = colourCells(A, k, count);
    parallelFor
    (
        count,
        [=] __device__ (const label t)
        {
            const label c = cells[t];
            scalar s[3];
            for (int j = 0; j < 3; j++)
            {
                s[j] = (active >> j & 1u) ? x.b[j][c] : 0;
            }
            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label nb)
            {
                if (f < nI)
                {
                    const scalar a = own ? U[f] : L[f];
                    for (int j = 0; j < 3; j++)
                    {
                        if (active >> j & 1u)
                        {
                            s[j] = fv::fmaOF(-a, x.psi[j][nb], s[j]);
                        }
                    }
                }
            });
            for (int j = 0; j < 3; j++)
            {
                if (active >> j & 1u)
                {
                    x.psi[j][c] = s[j]/x.D[j][c];
                }
            }
        },
        stream
    );
}


//- residual (LduOps) for the active components in one pass over the
//  coefficients, per component the same arithmetic: rA[j] = b - A psi
void residualComponents
(
    const LduSystem& A,
    const Components& x,
    const unsigned active,
    scalar* const rA[3],
    cudaStream_t stream
)
{
    const MeshPtrs m = A.mesh;
    const label nI = m.nInternalFaces;
    const scalar* L = A.lower;
    const scalar* U = A.upper;
    scalar* const r0 = rA[0];
    scalar* const r1 = rA[1];
    scalar* const r2 = rA[2];

    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar r[3];
            for (int j = 0; j < 3; j++)
            {
                if (active >> j & 1u)
                {
                    r[j] = fv::fmaOF(-x.D[j][c], x.psi[j][c], x.b[j][c]);
                }
            }
            if (L)
            {
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label nb)
                {
                    if (f < nI)
                    {
                        const scalar a = own ? U[f] : L[f];
                        for (int j = 0; j < 3; j++)
                        {
                            if (active >> j & 1u)
                            {
                                r[j] = fv::fmaOF(-a, x.psi[j][nb], r[j]);
                            }
                        }
                    }
                });
            }
            if (active & 1u) r0[c] = r[0];
            if (active & 2u) r1[c] = r[1];
            if (active & 4u) r2[c] = r[2];
        },
        stream
    );
}


//- A matrix on a structured block by direction (structuredCoefficients)
struct BlockCoeffs
{
    label nx = 0, ny = 0, nz = 0;
    const scalar* ux = nullptr;
    const scalar* uy = nullptr;
    const scalar* uz = nullptr;
    const scalar* lx = nullptr;
    const scalar* ly = nullptr;
    const scalar* lz = nullptr;
};


//- f(A[c][nb], nb) for cell c's neighbours in the order of its faces'
//  indices (forEachCellFace): -z, -y, -x (faces owned by lower cells,
//  owners ascending), then +x, +y, +z
template<class F>
__device__ inline void forEachBlockNeighbour
(
    const BlockCoeffs& B,
    const label c,
    F f
)
{
    const label nxy = B.nx*B.ny;
    const label i = c % B.nx;
    const label j = (c/B.nx) % B.ny;
    const label k = c/nxy;
    if (k > 0) f(B.lz[c - nxy], c - nxy);
    if (j > 0) f(B.ly[c - B.nx], c - B.nx);
    if (i > 0) f(B.lx[c - 1], c - 1);
    if (i < B.nx - 1) f(B.ux[c], c + 1);
    if (j < B.ny - 1) f(B.uy[c], c + B.nx);
    if (k < B.nz - 1) f(B.uz[c], c + nxy);
}


//- gaussSeidelColourComponents on a structured block: the same arithmetic
//  in the same order, with the neighbours from the block's numbering
void gaussSeidelColourBlock
(
    const LduSystem& A,
    const BlockCoeffs& B,
    const label k,
    const Components& x,
    const unsigned active,
    cudaStream_t stream
)
{
    label count;
    const label* cells = colourCells(A, k, count);
    parallelFor
    (
        count,
        [=] __device__ (const label t)
        {
            const label c = cells[t];
            scalar s[3];
            for (int j = 0; j < 3; j++)
            {
                s[j] = (active >> j & 1u) ? x.b[j][c] : 0;
            }
            forEachBlockNeighbour(B, c, [&](const scalar a, const label nb)
            {
                for (int j = 0; j < 3; j++)
                {
                    if (active >> j & 1u)
                    {
                        s[j] = fv::fmaOF(-a, x.psi[j][nb], s[j]);
                    }
                }
            });
            for (int j = 0; j < 3; j++)
            {
                if (active >> j & 1u)
                {
                    x.psi[j][c] = s[j]/x.D[j][c];
                }
            }
        },
        stream
    );
}


//- residualComponents on a structured block
void residualBlock
(
    const BlockCoeffs& B,
    const label n,
    const Components& x,
    const unsigned active,
    scalar* const rA[3],
    cudaStream_t stream
)
{
    scalar* const r0 = rA[0];
    scalar* const r1 = rA[1];
    scalar* const r2 = rA[2];
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            scalar r[3];
            for (int j = 0; j < 3; j++)
            {
                if (active >> j & 1u)
                {
                    r[j] = fv::fmaOF(-x.D[j][c], x.psi[j][c], x.b[j][c]);
                }
            }
            forEachBlockNeighbour(B, c, [&](const scalar a, const label nb)
            {
                for (int j = 0; j < 3; j++)
                {
                    if (active >> j & 1u)
                    {
                        r[j] = fv::fmaOF(-a, x.psi[j][nb], r[j]);
                    }
                }
            });
            if (active & 1u) r0[c] = r[0];
            if (active & 2u) r1[c] = r[1];
            if (active & 4u) r2[c] = r[2];
        },
        stream
    );
}


//- gaussSeidel for the active components together
void gaussSeidelComponents
(
    const LduSystem& A,
    const BlockCoeffs* B,
    const Components& x,
    const unsigned active,
    const label nSweeps,
    const bool symmetric,
    cudaStream_t stream
)
{
    auto colour = [&](const label k)
    {
        if (B)
        {
            gaussSeidelColourBlock(A, *B, k, x, active, stream);
        }
        else
        {
            gaussSeidelColourComponents(A, k, x, active, stream);
        }
    };
    for (label sweep = 0; sweep < nSweeps; sweep++)
    {
        for (label k = 0; k < A.nColours; k++)
        {
            colour(k);
        }
        if (symmetric)
        {
            for (label k = A.nColours - 2; k >= 0; k--)
            {
                colour(k);
            }
        }
    }
}


// * * * * * * * * * * * * * * * * * Helpers  * * * * * * * * * * * * * * * //

[[noreturn]] void unknown
(
    const char* what,
    const bool symmetric,
    const std::string& name,
    const char* valid
)
{
    throw Error
    (
        ErrorCode::invalidArgument,
        std::string("Unknown ") + (symmetric ? "symmetric" : "asymmetric")
      + " matrix " + what + " " + name + " (valid: " + valid + ")"
    );
}


[[noreturn]] void notOnGpu(const std::string& what)
{
    throw Error
    (
        ErrorCode::unsupported,
        what + " is not implemented on the GPU yet"
    );
}


PrecondKind preconditionerKind(const std::string& name, const bool symmetric)
{
    if (name == "none")
    {
        return PrecondKind::none;
    }
    if (name == "diagonal")
    {
        return PrecondKind::diagonal;
    }
    if (symmetric)
    {
        if (name == "DIC" || name == "FDIC")
        {
            return PrecondKind::DIC;
        }
        if (name == "GAMG")
        {
            notOnGpu("the GAMG preconditioner");
        }
        unknown("preconditioner", true, name, "DIC FDIC GAMG diagonal none");
    }
    if (name == "DILU")
    {
        return PrecondKind::DILU;
    }
    if (name == "GAMG")
    {
        notOnGpu("the GAMG preconditioner");
    }
    unknown("preconditioner", false, name, "DILU GAMG diagonal none");
}


//- Smoother name -> symmetric Gauss-Seidel or not
bool symmetricSmoother(const std::string& name, const bool symmetric)
{
    if (name == "symGaussSeidel")
    {
        return true;
    }
    if (name == "GaussSeidel" || name == "nonBlockingGaussSeidel")
    {
        return false;
    }
    if (symmetric)
    {
        if (name == "DIC" || name == "DICGaussSeidel" || name == "FDIC")
        {
            notOnGpu("the " + name + " smoother");
        }
        unknown
        (
            "smoother", true, name,
            "DIC DICGaussSeidel FDIC GaussSeidel nonBlockingGaussSeidel"
            " symGaussSeidel"
        );
    }
    if (name == "DILU" || name == "DILUGaussSeidel")
    {
        notOnGpu("the " + name + " smoother");
    }
    unknown
    (
        "smoother", false, name,
        "DILU DILUGaussSeidel GaussSeidel nonBlockingGaussSeidel"
        " symGaussSeidel"
    );
}


// * * * * * * * * * * * * * * * * * Solvers  * * * * * * * * * * * * * * * //

//- The initial residual every solver computes first: yA = A psi,
//  rA = b - yA, normFactor; returns the normFactor. tmp is scratch.
scalar startResidual
(
    Performance& p,
    const LduSystem& A,
    const scalar* psi,
    const scalar* b,
    scalar* yA,
    scalar* rA,
    scalar* tmp,
    scalar* s,          // slots: 0 sum(psi), 1 normFactor sum, 2 sumMag(rA)
    const int nSlots,
    Reductions& red,
    cudaStream_t stream,
    scalar* rA0rA = nullptr
)
{
    const label n = A.mesh.nCells;
    // yA = A psi, rA = b - yA and tmp = sumA in one gather
    startPass(A, psi, b, yA, rA, tmp, stream);
    normFactorFromSumA(n, psi, b, yA, tmp, s, s + 1, red, stream);
    red.sumMagTo(rA, n, s + 2, stream);
    if (rA0rA)
    {
        red.sumProdTo(rA, rA, n, rA0rA, stream);
    }
    const scalar* h = red.fetch(nSlots, stream);
    const scalar normFactor = h[1] + small_;
    p.initialResidual = h[2]/normFactor;
    p.finalResidual = p.initialResidual;
    return normFactor;
}


Performance pcg
(
    Performance p,
    const LduSystem& A,
    scalar* psi,
    const scalar* b,
    const SolverControls& c,
    const PrecondKind pk,
    fv::ScratchPool& pool,
    Reductions& red,
    cudaStream_t stream
)
{
    const label n = A.mesh.nCells;
    fv::ScratchPool::Handle hp = pool.acquire(n);
    fv::ScratchPool::Handle hw = pool.acquire(n);
    fv::ScratchPool::Handle hr = pool.acquire(n);
    scalar* pA = hp.data();
    scalar* wA = hw.data();
    scalar* rA = hr.data();

    // With GPUFV_SPEEDUP bit 4: beta, alpha and the singularity test once
    // per iteration by a one-thread kernel (the same quotients), not per cell
    enum { sRes = 2, sW, sWOld, sWApA, sBetaNow, sAlphaNow, sSingular, nS };
    const bool once = speedup(speedupSolverScalars);
    scalar* s = red.slots(nS, stream);

    const scalar normFactor =
        startResidual(p, A, psi, b, wA, rA, pA, s, nS, red, stream);

    if (c.minIter > 0 || !checkConvergence(p, c))
    {
        Preconditioner precon;
        setupPreconditioner(precon, pk, A, pool, stream);

        do
        {
            precondition(precon, A, wA, rA, stream);

            // wArAold = wArA; wArA = gSumProd(wA, rA)
            parallelFor
            (
                1,
                [=] __device__ (const label)
                {
                    s[sWOld] = s[sW];
                },
                stream
            );
            red.sumProdTo(wA, rA, n, s + sW, stream);

            const bool first = p.nIterations == 0;
            if (once && !first)
            {
                parallelFor
                (
                    1,
                    [=] __device__ (const label)
                    {
                        s[sBetaNow] = s[sW]/s[sWOld];
                    },
                    stream
                );
            }
            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    if (first)
                    {
                        pA[i] = wA[i];
                    }
                    else
                    {
                        const scalar beta = once ? s[sBetaNow] : s[sW]/s[sWOld];
                        pA[i] = fv::fmaOF(beta, pA[i], wA[i]);
                    }
                },
                stream
            );

            Amul(A, pA, wA, stream);
            red.sumProdTo(wA, pA, n, s + sWApA, stream);

            if (once)
            {
                parallelFor
                (
                    1,
                    [=] __device__ (const label)
                    {
                        const scalar wApA = s[sWApA];
                        const bool singular = ::fabs(wApA)/normFactor < vsmall_;
                        s[sSingular] = singular ? 1 : 0;
                        s[sAlphaNow] = singular ? 0 : s[sW]/wApA;
                    },
                    stream
                );
            }

            // Singular: OpenFOAM breaks before the update, so skip it
            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    scalar alpha;
                    if (once)
                    {
                        if (s[sSingular] != 0)
                        {
                            return;
                        }
                        alpha = s[sAlphaNow];
                    }
                    else
                    {
                        const scalar wApA = s[sWApA];
                        if (::fabs(wApA)/normFactor < vsmall_)
                        {
                            return;
                        }
                        alpha = s[sW]/wApA;
                    }
                    psi[i] = fv::fmaOF(alpha, pA[i], psi[i]);
                    rA[i] = fv::fmaOF(-alpha, wA[i], rA[i]);
                },
                stream
            );
            red.sumMagTo(rA, n, s + sRes, stream);

            const scalar* h = red.fetch(nS, stream);
            p.singular = std::abs(h[sWApA])/normFactor < vsmall_;
            if (p.singular)
            {
                break;
            }
            p.finalResidual = h[sRes]/normFactor;
        } while
        (
            (++p.nIterations < c.maxIter && !checkConvergence(p, c))
         || p.nIterations < c.minIter
        );
    }

    return p;
}


Performance pbicgstab
(
    Performance p,
    const LduSystem& A,
    scalar* psi,
    const scalar* b,
    const SolverControls& c,
    const PrecondKind pk,
    fv::ScratchPool& pool,
    Reductions& red,
    cudaStream_t stream
)
{
    const label n = A.mesh.nCells;
    fv::ScratchPool::Handle h1 = pool.acquire(n);
    fv::ScratchPool::Handle h2 = pool.acquire(n);
    fv::ScratchPool::Handle h3 = pool.acquire(n);
    scalar* pA = h1.data();
    scalar* yA = h2.data();
    scalar* rA = h3.data();

    // rA0rA, its previous value, rA0AyA, tAtA, tA & sA, the previous
    // iteration's alpha and omega, sumMag(sA); with GPUFV_SPEEDUP bit 4 the
    // iteration's beta, alpha and omega, divided once by a one-thread kernel
    // (the same quotients) instead of once per cell
    enum
    {
        sRes = 2, sR, sRPrev, sQ, sT, sP, sAlpha, sOmega, sSRes,
        sBetaNow, sAlphaNow, sOmegaNow, nS
    };
    const bool once = speedup(speedupSolverScalars);
    scalar* s = red.slots(nS, stream);

    // The first rA0rA = gSumProd(rA0, rA) with rA0 = rA
    const scalar normFactor = startResidual
    (
        p, A, psi, b, yA, rA, pA, s, nS, red, stream, s + sR
    );

    if (c.minIter > 0 || !checkConvergence(p, c))
    {
        fv::ScratchPool::Handle h4 = pool.acquire(n);
        fv::ScratchPool::Handle h5 = pool.acquire(n);
        fv::ScratchPool::Handle h6 = pool.acquire(n);
        fv::ScratchPool::Handle h7 = pool.acquire(n);
        fv::ScratchPool::Handle h8 = pool.acquire(n);
        scalar* AyA = h4.data();
        scalar* sA = h5.data();
        scalar* zA = h6.data();
        scalar* tA = h7.data();
        scalar* rA0 = h8.data();

        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                rA0, rA, n*sizeof(scalar), cudaMemcpyDeviceToDevice, stream
            )
        );

        Preconditioner precon;
        setupPreconditioner(precon, pk, A, pool, stream);

        // Device scalars as startResidual fetched them (unchanged since; no
        // second synchronisation)
        const scalar* h = red.fetched();

        do
        {
            // rA0rA (computed before the last fetch) and omega singular?
            if (std::abs(h[sR]) < vsmall_)
            {
                p.singular = true;
                break;
            }
            const bool first = p.nIterations == 0;
            if (!first && std::abs(h[sOmega]) < vsmall_)
            {
                p.singular = true;
                break;
            }
            p.singular = false;

            if (once && !first)
            {
                parallelFor
                (
                    1,
                    [=] __device__ (const label)
                    {
                        s[sBetaNow] = (s[sR]/s[sRPrev])*(s[sAlpha]/s[sOmega]);
                    },
                    stream
                );
            }
            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    if (first)
                    {
                        pA[i] = rA[i];
                    }
                    else
                    {
                        const scalar omega = s[sOmega];
                        const scalar beta =
                            once
                          ? s[sBetaNow]
                          : (s[sR]/s[sRPrev])*(s[sAlpha]/omega);
                        pA[i] = fv::fmaOF
                        (
                            beta, fv::fmaOF(-omega, AyA[i], pA[i]), rA[i]
                        );
                    }
                },
                stream
            );

            precondition(precon, A, yA, pA, stream);
            Amul(A, yA, AyA, stream);
            red.sumProdTo(rA0, AyA, n, s + sQ, stream);

            if (once)
            {
                parallelFor
                (
                    1,
                    [=] __device__ (const label)
                    {
                        s[sAlphaNow] = s[sR]/s[sQ];
                    },
                    stream
                );
            }
            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    const scalar alpha = once ? s[sAlphaNow] : s[sR]/s[sQ];
                    sA[i] = fv::fmaOF(-alpha, AyA[i], rA[i]);
                },
                stream
            );
            red.sumMagTo(sA, n, s + sSRes, stream);

            h = red.fetch(nS, stream);
            p.finalResidual = h[sSRes]/normFactor;

            if
            (
                ++p.nIterations >= c.minIter
             && checkConvergence(p, c)
            )
            {
                parallelFor
                (
                    n,
                    [=] __device__ (const label i)
                    {
                        const scalar alpha = once ? s[sAlphaNow] : s[sR]/s[sQ];
                        psi[i] = fv::fmaOF(alpha, yA[i], psi[i]);
                    },
                    stream
                );
                return p;
            }

            precondition(precon, A, zA, sA, stream);
            Amul(A, zA, tA, stream);
            red.sumSqrTo(tA, n, s + sT, stream);
            red.sumProdTo(tA, sA, n, s + sP, stream);

            if (once)
            {
                // This iteration's omega, and the scalars kept for the next
                // iteration (read by no kernel of this one)
                parallelFor
                (
                    1,
                    [=] __device__ (const label)
                    {
                        s[sOmegaNow] = s[sP]/s[sT];
                        s[sRPrev] = s[sR];
                        s[sAlpha] = s[sAlphaNow];
                        s[sOmega] = s[sOmegaNow];
                    },
                    stream
                );
            }
            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    const scalar alpha = once ? s[sAlphaNow] : s[sR]/s[sQ];
                    const scalar omega = once ? s[sOmegaNow] : s[sP]/s[sT];
                    psi[i] += fv::fmaOF(alpha, yA[i], __dmul_rn(omega, zA[i]));
                    rA[i] = fv::fmaOF(-omega, tA[i], sA[i]);
                },
                stream
            );

            // Keep this iteration's scalars; then the residual and the next
            // iteration's rA0rA
            if (!once)
            {
                parallelFor
                (
                    1,
                    [=] __device__ (const label)
                    {
                        s[sRPrev] = s[sR];
                        s[sAlpha] = s[sR]/s[sQ];
                        s[sOmega] = s[sP]/s[sT];
                    },
                    stream
                );
            }
            red.sumMagTo(rA, n, s + sRes, stream);
            red.sumProdTo(rA0, rA, n, s + sR, stream);

            h = red.fetch(nS, stream);
            p.finalResidual = h[sRes]/normFactor;
        } while
        (
            (p.nIterations < c.maxIter && !checkConvergence(p, c))
         || p.nIterations < c.minIter
        );
    }

    return p;
}


//- Flexible conjugate gradient (Notay 2000) with a variable preconditioner
//  (one multigrid cycle), with PCG's convergence and singularity logic:
//  beta = w.(r - rOld)/(wOld.rOld), which is PCG's beta for a fixed
//  symmetric preconditioner. setup prepares the preconditioner for A (only
//  if the solve iterates); apply(r, w) is w = M^-1 r; amul(x, v), if
//  given, is v = A x in the iterations (after setup), e.g. with the
//  preconditioner's own copy of the matrix.
Performance flexibleCg
(
    Performance p,
    const LduSystem& A,
    scalar* psi,
    const scalar* b,
    const SolverControls& c,
    const std::function<void()>& setup,
    const std::function<void(const scalar*, scalar*)>& apply,
    fv::ScratchPool& pool,
    Reductions& red,
    cudaStream_t stream,
    const std::function<void(const scalar*, scalar*)>& amul = {}
)
{
    const label n = A.mesh.nCells;
    fv::ScratchPool::Handle hp = pool.acquire(n);
    fv::ScratchPool::Handle hw = pool.acquire(n);
    fv::ScratchPool::Handle hr = pool.acquire(n);
    scalar* pA = hp.data();
    scalar* wA = hw.data();
    scalar* rA = hr.data();

    // beta, alpha and the singularity test (1: singular) are computed once
    // per iteration by one thread instead of per element (the same values)
    enum { sRes = 2, sW, sWOld, sWrOld, sWApA, sBeta, sAlpha, sSingular, nS };
    scalar* s = red.slots(nS, stream);

    const scalar normFactor =
        startResidual(p, A, psi, b, wA, rA, pA, s, nS, red, stream);

    if (c.minIter > 0 || !checkConvergence(p, c))
    {
        fv::ScratchPool::Handle ho = pool.acquire(n);
        scalar* rOld = ho.data();
        setup();

        do
        {
            apply(rA, wA);

            const bool first = p.nIterations == 0;
            parallelFor
            (
                1,
                [=] __device__ (const label)
                {
                    s[sWOld] = s[sW];
                },
                stream
            );
            red.sumProdTo(wA, rA, n, s + sW, stream);
            if (!first)
            {
                red.sumProdTo(wA, rOld, n, s + sWrOld, stream);
                parallelFor
                (
                    1,
                    [=] __device__ (const label)
                    {
                        s[sBeta] = (s[sW] - s[sWrOld])/s[sWOld];
                    },
                    stream
                );
            }

            // pA = wA + beta*pA; rOld = rA (before rA is updated)
            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    if (first)
                    {
                        pA[i] = wA[i];
                    }
                    else
                    {
                        pA[i] = fv::fmaOF(s[sBeta], pA[i], wA[i]);
                    }
                    rOld[i] = rA[i];
                },
                stream
            );

            if (amul)
            {
                amul(pA, wA);
            }
            else
            {
                Amul(A, pA, wA, stream);
            }
            red.sumProdTo(wA, pA, n, s + sWApA, stream);
            parallelFor
            (
                1,
                [=] __device__ (const label)
                {
                    const scalar wApA = s[sWApA];
                    const bool singular = ::fabs(wApA)/normFactor < vsmall_;
                    s[sSingular] = singular ? 1.0 : 0.0;
                    s[sAlpha] = singular ? 0.0 : s[sW]/wApA;
                },
                stream
            );

            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    if (s[sSingular] != 0)
                    {
                        return;
                    }
                    const scalar alpha = s[sAlpha];
                    psi[i] = fv::fmaOF(alpha, pA[i], psi[i]);
                    rA[i] = fv::fmaOF(-alpha, wA[i], rA[i]);
                },
                stream
            );
            red.sumMagTo(rA, n, s + sRes, stream);

            const scalar* h = red.fetch(nS, stream);
            p.singular = std::abs(h[sWApA])/normFactor < vsmall_;
            if (p.singular)
            {
                break;
            }
            p.finalResidual = h[sRes]/normFactor;
        } while
        (
            (++p.nIterations < c.maxIter && !checkConvergence(p, c))
         || p.nIterations < c.minIter
        );
    }

    return p;
}


//- The flexible conjugate gradient preconditioned by one AmgX AMG cycle.
//  GPUFV_AMGX_TIMING: report where the time of the solve goes.
Performance amgxFcg
(
    Performance p,
    const LduSystem& A,
    scalar* psi,
    const scalar* b,
    const SolverControls& c,
    AmgxPreconditioner& amg,
    fv::ScratchPool& pool,
    Reductions& red,
    cudaStream_t stream
)
{
    const bool timing = std::getenv("GPUFV_AMGX_TIMING") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    amg.resetTimes();

    p = flexibleCg
    (
        p, A, psi, b, c,
        [&]() { amg.update(A, stream); },
        [&](const scalar* r, scalar* w) { amg.apply(r, w, stream); },
        pool, red, stream
    );

    if (timing)
    {
        const double total = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - t0
        ).count();
        std::fprintf
        (
            stderr,
            "AmgX timing %s: total %.2f ms, update %.2f ms, %d cycles"
            " %.2f ms (%.3f ms/cycle), FCG rest %.2f ms (%.3f ms/it)\n",
            p.fieldName.c_str(), total, amg.updateMs(), amg.nApplies(),
            amg.applyMs(),
            amg.nApplies() ? amg.applyMs()/amg.nApplies() : 0.0,
            total - amg.updateMs() - amg.applyMs(),
            p.nIterations
          ? (total - amg.updateMs() - amg.applyMs())/p.nIterations
          : 0.0
        );
    }
    return p;
}


//- The flexible conjugate gradient preconditioned by one V-cycle of the
//  structured multigrid
Performance structuredMgFcg
(
    Performance p,
    const LduSystem& A,
    scalar* psi,
    const scalar* b,
    const SolverControls& c,
    StructuredMg& mg,
    fv::ScratchPool& pool,
    Reductions& red,
    cudaStream_t stream
)
{
    // GPUFV_GMG_TIMING: report the time of the solve
    const bool timing = std::getenv("GPUFV_GMG_TIMING") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();

    p = flexibleCg
    (
        p, A, psi, b, c,
        [&]() { mg.update(A, stream); },
        [&](const scalar* r, scalar* w) { mg.apply(r, w, stream); },
        pool, red, stream,
        [&](const scalar* x, scalar* v) { mg.Amul(x, v, stream); }
    );

    if (timing)
    {
        GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream));
        const double total = std::chrono::duration<double, std::milli>
        (
            std::chrono::steady_clock::now() - t0
        ).count();
        std::fprintf
        (
            stderr,
            "GMG timing %s: total %.2f ms, %d iterations (%.3f ms/it),"
            " %zu levels\n",
            p.fieldName.c_str(), total, int(p.nIterations),
            p.nIterations ? total/p.nIterations : 0.0, mg.nLevels()
        );
    }
    return p;
}


Performance smoothSolver
(
    Performance p,
    const LduSystem& A,
    scalar* psi,
    const scalar* b,
    const SolverControls& c,
    const bool symmetricSweep,
    fv::ScratchPool& pool,
    Reductions& red,
    cudaStream_t stream
)
{
    // A negative nSweeps: a fixed number of sweeps, no residuals
    if (c.nSweeps < 0)
    {
        gaussSeidel(A, psi, b, -c.nSweeps, symmetricSweep, stream);
        p.nIterations -= c.nSweeps;
        return p;
    }

    const label n = A.mesh.nCells;
    fv::ScratchPool::Handle h1 = pool.acquire(n);
    fv::ScratchPool::Handle h2 = pool.acquire(n);
    fv::ScratchPool::Handle h3 = pool.acquire(n);
    scalar* Apsi = h1.data();
    scalar* rA = h2.data();
    scalar* tmp = h3.data();

    enum { sRes = 2, nS };
    scalar* s = red.slots(nS, stream);

    const scalar normFactor =
        startResidual(p, A, psi, b, Apsi, rA, tmp, s, nS, red, stream);

    if (c.minIter > 0 || !checkConvergence(p, c))
    {
        do
        {
            gaussSeidel(A, psi, b, c.nSweeps, symmetricSweep, stream);
            residual(A, psi, b, rA, stream);
            red.sumMagTo(rA, n, s + sRes, stream);
            const scalar* h = red.fetch(nS, stream);
            p.finalResidual = h[sRes]/normFactor;
        } while
        (
            (
                (p.nIterations += c.nSweeps) < c.maxIter
             && !checkConvergence(p, c)
            )
         || p.nIterations < c.minIter
        );
    }

    return p;
}

} // namespace


bool solveSmoothComponents
(
    const fv::FvMatrix& M,
    const int* cmpts,
    const int nCmpts,
    scalar* psiField,
    const SolverControls& c,
    const std::string* fieldNames,
    SolverContext& ctx,
    Performance* out
)
{
    // Only the case it is for: an iterative smoothSolver on a complete
    // matrix; the rest goes through solveComponent
    if
    (
        c.solver != "smoothSolver" || c.nSweeps <= 0 || nCmpts < 1
     || nCmpts > 3 || M.diagonal() || (!M.symmetric() && !M.asymmetric())
    )
    {
        return false;
    }
    const bool symmetricSweep = symmetricSmoother
    (
        c.dict.lookupWordOrDictWord("smoother"), M.symmetric()
    );

    fv::ScratchPool& pool = ctx.pool;
    Reductions& red = ctx.reductions;
    cudaStream_t stream = ctx.stream;
    const label n = M.mesh().nCells;

    fv::ScratchPool::Handle hD[3], hB[3];
    LduSystem A[3];
    Components x;
    x.n = nCmpts;
    for (int j = 0; j < nCmpts; j++)
    {
        hD[j] = pool.acquire(n);
        hB[j] = pool.acquire(n);
        segregatedSystem(M, cmpts[j], hD[j].data(), hB[j].data(), stream);
        A[j] = lduSystem(M, hD[j].data(), ctx.mesh.colouring());
        x.psi[j] = psiField + std::size_t(cmpts[j])*n;
        x.b[j] = hB[j].data();
        x.D[j] = hD[j].data();
    }

    fv::ScratchPool::Handle h1 = pool.acquire(n);
    fv::ScratchPool::Handle h2 = pool.acquire(n);
    fv::ScratchPool::Handle h3 = pool.acquire(n);
    scalar* Apsi = h1.data();
    scalar* rA = h2.data();
    scalar* tmp = h3.data();

    // Each component's initial residual, as smoothSolver's
    scalar normFactor[3];
    unsigned active = 0;
    for (int j = 0; j < nCmpts; j++)
    {
        Performance& p = out[j];
        p = Performance();
        p.solverName = "smoothSolver";
        p.fieldName = fieldNames[j];
        scalar* s = red.slots(3, stream);
        normFactor[j] = startResidual
        (
            p, A[j], x.psi[j], x.b[j], Apsi, rA, tmp, s, 3, red, stream
        );
        if (c.minIter > 0 || !checkConvergence(p, c))
        {
            active |= 1u << j;
        }
    }

    // smoothSolver's loop per component; the sweeps of the components
    // still iterating are made together, and their residual sums fetched
    // together
    fv::ScratchPool::Handle hR1 = pool.acquire(n);
    fv::ScratchPool::Handle hR2 = pool.acquire(n);
    scalar* const rAj[3] = {rA, hR1.data(), hR2.data()};

    // On a single structured block the sweeps and residuals address the
    // neighbours by the block's numbering (same arithmetic and order)
    label block[3];
    BlockCoeffs blockCoeffs;
    fv::ScratchPool::Handle hU, hL;
    const bool structured =
        !std::getenv("GPUFV_NO_BLOCK_SMOOTH")
     && ctx.mesh.structuredBlock(block);
    if (structured)
    {
        hU = pool.acquire(3*std::size_t(n));
        const bool sym = A[0].lower == A[0].upper;
        if (!sym)
        {
            hL = pool.acquire(3*std::size_t(n));
        }
        structuredCoefficients
        (
            A[0], block, hU.data(), sym ? nullptr : hL.data(), stream
        );
        const scalar* u = hU.data();
        const scalar* l = sym ? u : hL.data();
        blockCoeffs.nx = block[0];
        blockCoeffs.ny = block[1];
        blockCoeffs.nz = block[2];
        blockCoeffs.ux = u;
        blockCoeffs.uy = u + n;
        blockCoeffs.uz = u + 2*n;
        blockCoeffs.lx = l;
        blockCoeffs.ly = l + n;
        blockCoeffs.lz = l + 2*n;
    }
    const BlockCoeffs* B = structured ? &blockCoeffs : nullptr;

    while (active)
    {
        gaussSeidelComponents
        (
            A[0], B, x, active, c.nSweeps, symmetricSweep, stream
        );
        if (B)
        {
            residualBlock(*B, n, x, active, rAj, stream);
        }
        else
        {
            residualComponents(A[0], x, active, rAj, stream);
        }
        scalar* s = red.slots(3, stream);
        for (int j = 0; j < nCmpts; j++)
        {
            if (active >> j & 1u)
            {
                red.sumMagTo(rAj[j], n, s + j, stream);
            }
        }
        const scalar* h = red.fetch(3, stream);
        for (int j = 0; j < nCmpts; j++)
        {
            if (!(active >> j & 1u))
            {
                continue;
            }
            Performance& p = out[j];
            p.finalResidual = h[j]/normFactor[j];
            const bool more =
            (
                (p.nIterations += c.nSweeps) < c.maxIter
             && !checkConvergence(p, c)
            )
         || p.nIterations < c.minIter;
            if (!more)
            {
                active &= ~(1u << j);
            }
        }
    }

    return true;
}


Performance solveComponent
(
    const fv::FvMatrix& M,
    const int cmpt,
    scalar* psi,
    const SolverControls& c,
    const std::string& fieldName,
    const std::string& amgxKey,
    SolverContext& ctx
)
{
    fv::ScratchPool& pool = ctx.pool;
    Reductions& reductions = ctx.reductions;
    cudaStream_t stream = ctx.stream;

    const label n = M.mesh().nCells;
    fv::ScratchPool::Handle hD = pool.acquire(n);
    fv::ScratchPool::Handle hS = pool.acquire(n);
    scalar* D = hD.data();
    scalar* b = hS.data();

    segregatedSystem(M, cmpt, D, b, stream);
    const LduSystem A = lduSystem(M, D, ctx.mesh.colouring());

    Performance p;
    p.fieldName = fieldName;

    // lduMatrix::solver::New: the diagonal solver for diagonal matrices,
    // whatever the controls say
    if (M.diagonal())
    {
        parallelFor
        (
            n,
            [=] __device__ (const label i)
            {
                psi[i] = b[i]/D[i];
            },
            stream
        );
        p.solverName = "diagonal";
        p.converged = true;
        return p;
    }

    if (!M.symmetric() && !M.asymmetric())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "cannot solve incomplete matrix, no diagonal or off-diagonal"
            " coefficient"
        );
    }
    const bool symmetric = M.symmetric();

    const std::string& solver = c.solver;
    if (solver == "PCG" || solver == "PBiCGStab")
    {
        if (solver == "PCG" && !symmetric)
        {
            unknown
            (
                "solver", false, solver, "GAMG PBiCG PBiCGStab smoothSolver"
            );
        }
        const std::string pName = c.dict.lookupWordOrDictWord("preconditioner");
        const PrecondKind pk = preconditionerKind(pName, symmetric);
        p.solverName = pName + solver;
        return
            solver == "PCG"
          ? pcg(p, A, psi, b, c, pk, pool, reductions, stream)
          : pbicgstab(p, A, psi, b, c, pk, pool, reductions, stream);
    }
    if (solver == "smoothSolver")
    {
        const bool sym = symmetricSmoother
        (
            c.dict.lookupWordOrDictWord("smoother"), symmetric
        );
        p.solverName = "smoothSolver";
        return smoothSolver(p, A, psi, b, c, sym, pool, reductions, stream);
    }
    if (solver == "GAMG")
    {
        // gpuMultigrid: auto (default: structured when the mesh is a single
        // structured block and the matrix symmetric, AmgX otherwise),
        // structured (required) or AmgX
        const std::string mgName = c.dict.wordOrDefault("gpuMultigrid", "auto");
        if (mgName != "AmgX" && mgName != "structured" && mgName != "auto")
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "Unknown gpuMultigrid " + mgName
              + " (valid: AmgX auto structured)"
            );
        }
        label block[3];
        const bool structured =
            mgName != "AmgX" && symmetric && ctx.mesh.structuredBlock(block);
        if (mgName == "structured" && !structured)
        {
            throw Error
            (
                ErrorCode::unsupported,
                "gpuMultigrid structured: needs a symmetric matrix on a mesh"
                " that is a single structured block"
            );
        }
        if (structured)
        {
            StructuredMg& mg = ctx.structuredMg.get(amgxKey, block);

            // gpuSweeps (GPU only): Gauss-Seidel sweeps before and after
            // the coarse correction, default 3. Fewer suit pressure
            // equations with smooth coefficients (the cavity's), more
            // those with large coefficient jumps (VOF p_rgh)
            const label nSweeps = c.dict.labelOrDefault("gpuSweeps", -1);
            mg.setSweeps(nSweeps, nSweeps);
            p.solverName = "GMG";
            return structuredMgFcg
            (
                p, A, psi, b, c, mg, pool, reductions, stream
            );
        }
        AmgxPreconditioner& amg = ctx.amgx.get(amgxKey, ctx.mesh, ctx.device);
        p.solverName = "AmgX";
        return amgxFcg(p, A, psi, b, c, amg, pool, reductions, stream);
    }
    if (solver == "PBiCG" && !symmetric)
    {
        notOnGpu("the PBiCG solver");
    }
    unknown
    (
        "solver", symmetric, solver,
        symmetric
      ? "GAMG PBiCGStab PCG smoothSolver"
      : "GAMG PBiCG PBiCGStab smoothSolver"
    );
}

} // namespace linsolve
} // namespace gpufv
