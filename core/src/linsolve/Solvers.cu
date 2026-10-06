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


//- The coefficient A[c][n] of cell c's internal face f, and the other
//  cell n: upper for the owner's row, lower for the neighbour's
__device__ inline scalar offDiag
(
    const MeshPtrs& m,
    const scalar* L,
    const scalar* U,
    const label c,
    const label f,
    label& n
)
{
    if (m.owner[f] == c)
    {
        n = m.neighbour[f];
        return U[f];
    }
    n = m.owner[f];
    return L[f];
}


//- The coefficient A[n][c] of the same face
__device__ inline scalar offDiagT
(
    const MeshPtrs& m,
    const scalar* L,
    const scalar* U,
    const label c,
    const label f
)
{
    return m.owner[f] == c ? L[f] : U[f];
}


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
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f < nI)
                    {
                        label nb;
                        const scalar a = offDiag(m, L, U, c, f, nb);
                        if (m.cellColour[nb] < k)
                        {
                            d -= __dmul_rn(a, offDiagT(m, L, U, c, f))/rD[nb];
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
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f < nI)
                    {
                        label nb;
                        const scalar a = offDiag(m, L, U, c, f, nb);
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
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f < nI)
                    {
                        label nb;
                        const scalar a = offDiag(m, L, U, c, f, nb);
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
            forEachCellFace(m, c, [&](const label f)
            {
                if (f < nI)
                {
                    label nb;
                    const scalar a = offDiag(m, L, U, c, f, nb);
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


// * * * * * * * * * * * * * * * * * Helpers  * * * * * * * * * * * * * * * //

//- r = b - Ax (field subtraction)
void subtract
(
    const scalar* b,
    const scalar* Ax,
    scalar* r,
    const label n,
    cudaStream_t stream
)
{
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            r[c] = b[c] - Ax[c];
        },
        stream
    );
}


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
    Amul(A, psi, yA, stream);
    subtract(b, yA, rA, n, stream);
    normFactorSum(A, psi, b, yA, tmp, s, s + 1, red, stream);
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

    enum { sRes = 2, sW, sWOld, sWApA, nS };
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
                        const scalar beta = s[sW]/s[sWOld];
                        pA[i] = fv::fmaOF(beta, pA[i], wA[i]);
                    }
                },
                stream
            );

            Amul(A, pA, wA, stream);
            red.sumProdTo(wA, pA, n, s + sWApA, stream);

            // Singular: OpenFOAM breaks before the update, so skip it
            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    const scalar wApA = s[sWApA];
                    if (::fabs(wApA)/normFactor < vsmall_)
                    {
                        return;
                    }
                    const scalar alpha = s[sW]/wApA;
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
    // iteration's alpha and omega, sumMag(sA)
    enum { sRes = 2, sR, sRPrev, sQ, sT, sP, sAlpha, sOmega, sSRes, nS };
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

        // Device scalars as of the last fetch
        const scalar* h = red.fetch(nS, stream);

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
                            (s[sR]/s[sRPrev])*(s[sAlpha]/omega);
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

            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    const scalar alpha = s[sR]/s[sQ];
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
                        const scalar alpha = s[sR]/s[sQ];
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

            parallelFor
            (
                n,
                [=] __device__ (const label i)
                {
                    const scalar alpha = s[sR]/s[sQ];
                    const scalar omega = s[sP]/s[sT];
                    psi[i] += fv::fmaOF(alpha, yA[i], __dmul_rn(omega, zA[i]));
                    rA[i] = fv::fmaOF(-omega, tA[i], sA[i]);
                },
                stream
            );

            // Keep this iteration's scalars; then the residual and the next
            // iteration's rA0rA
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

    enum { sRes = 2, sW, sWOld, sWrOld, sWApA, nS };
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
                        const scalar beta = (s[sW] - s[sWrOld])/s[sWOld];
                        pA[i] = fv::fmaOF(beta, pA[i], wA[i]);
                    }
                },
                stream
            );
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    rOld, rA, n*sizeof(scalar), cudaMemcpyDeviceToDevice,
                    stream
                )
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
                n,
                [=] __device__ (const label i)
                {
                    const scalar wApA = s[sWApA];
                    if (::fabs(wApA)/normFactor < vsmall_)
                    {
                        return;
                    }
                    const scalar alpha = s[sW]/wApA;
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
