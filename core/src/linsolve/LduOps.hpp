// lduMatrix operations of OpenFOAM's linear solvers (lduMatrixATmul.C,
// lduMatrixSolver.C, fvMatrixSolve.C of OpenFOAM-13), on the system of one
// component of an FvMatrix. Serial and without coupled interfaces (no
// cyclic or processor patches yet).
//
// Cell loops are per-cell gathers over the cell's faces in ascending face
// order, which applies OpenFOAM's face-loop updates to each cell in the
// same order. Sums run sequentially in index order in the oracle build,
// with the fused multiply-adds of OpenFOAM's compiled reductions, and as
// tree reductions otherwise.

#pragma once

#include <vector>

#include "fv/FvMatrix.hpp"
#include "mesh/MeshDerived.hpp"

namespace gpufv
{
namespace linsolve
{

//- The matrix of a segregated component solve: the diagonal with the
//  boundary internal coefficients, and OpenFOAM's const lower()/upper()
//  (null for a diagonal matrix). The colour offsets are host data for the
//  multicolour smoothers and preconditioners.
struct LduSystem
{
    MeshPtrs mesh;
    const scalar* diag = nullptr;
    const scalar* lower = nullptr;
    const scalar* upper = nullptr;
    label nColours = 0;
    const label* colourOffsets = nullptr;  //!< host, [nColours + 1]
};

LduSystem lduSystem
(
    const fv::FvMatrix& M,
    const scalar* diag,
    const CellColouring& colouring
);

//- The diagonal and source of the system that a segregated solve of
//  component cmpt works on (fvMatrix::solveSegregated): the diagonal plus
//  the boundary internal coefficients (addBoundaryDiag), and the source
//  plus the boundary coefficients of the uncoupled patches
//  (addBoundarySource)
void segregatedSystem
(
    const fv::FvMatrix& M,
    int cmpt,
    scalar* diag,
    scalar* source,
    cudaStream_t stream
);

//- lduMatrix::Amul: Apsi = A psi
void Amul
(
    const LduSystem& A,
    const scalar* psi,
    scalar* Apsi,
    cudaStream_t stream
);

//- lduMatrix::residual: rA = b - A psi, fused like OpenFOAM's loops
void residual
(
    const LduSystem& A,
    const scalar* psi,
    const scalar* b,
    scalar* rA,
    cudaStream_t stream
);

//- lduMatrix::sumA: the row sums of A
void sumA(const LduSystem& A, scalar* sA, cudaStream_t stream);


//- Sums over device arrays. The ...To functions leave the result in device
//  memory and do not synchronise; sum returns it to the host.
class Reductions
{
    DeviceBuffer<unsigned char> temp_;
    DeviceBuffer<scalar> result_;
    DeviceBuffer<scalar> slots_;
    PinnedBuffer<scalar> hostSlots_;
    PinnedBuffer<scalar> hostResult_;

public:

    //- sum(x[0..n)) to the host (synchronises the stream)
    scalar sum(const scalar* x, label n, cudaStream_t stream);

    //- gSum: out[0] = sum(x)
    void sumTo(const scalar* x, label n, scalar* out, cudaStream_t stream);

    //- gSumMag: out[0] = sum(|x|)
    void sumMagTo(const scalar* x, label n, scalar* out, cudaStream_t stream);

    //- gSumProd: out[0] = sum(x*y), with OpenFOAM's sumProd<scalar>
    //  rounding (products rounded, the last one of an odd count fused)
    void sumProdTo
    (
        const scalar* x,
        const scalar* y,
        label n,
        scalar* out,
        cudaStream_t stream
    );

    //- gSumSqr: out[0] = sum(x*x), with the rounding of OpenFOAM's inlined
    //  sumSqr (products rounded in the 4-wide body, the remaining up to 3
    //  fused)
    void sumSqrTo(const scalar* x, label n, scalar* out, cudaStream_t stream);

    //- Device scalars for the solvers' reductions, zeroed; valid until the
    //  next call
    scalar* slots(int n, cudaStream_t stream);

    //- Copy the first n slots to the host (synchronises the stream)
    const scalar* fetch(int n, cudaStream_t stream);

    //- The host copy made by the last fetch (no synchronisation)
    const scalar* fetched() const
    {
        return hostSlots_.data();
    }
};


//- The normalised residual of OpenFOAM's solvers before they iterate
struct Residual
{
    scalar residual = 0;     //!< gSumMag(source - A psi)/normFactor
    scalar normFactor = 0;   //!< lduMatrix::solver::normFactor
};

//- lduMatrix::solver::normFactor without its small_:
//  out[0] = sum(|Apsi - sumA*avg(psi)| + |b - sumA*avg(psi)|). sumPsi is
//  a device scalar for sum(psi); tmp is scratch for nCells values.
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
);

//- normFactorSum with the row sums of A already in sA (overwritten)
void normFactorFromSumA
(
    label n,
    const scalar* psi,
    const scalar* b,
    const scalar* Apsi,
    scalar* sA,
    scalar* sumPsi,
    scalar* out,
    Reductions& reductions,
    cudaStream_t stream
);

//- The start of every solve in one gather over the cells' faces, with
//  the arithmetic of Amul, b - A psi and sumA: Apsi = A psi, rA = b -
//  Apsi, sA = the row sums of A
void startPass
(
    const LduSystem& A,
    const scalar* psi,
    const scalar* b,
    scalar* Apsi,
    scalar* rA,
    scalar* sA,
    cudaStream_t stream
);

//- Residual of component cmpt of M at psi (the internal values of that
//  component), as every OpenFOAM solver computes it first
Residual initialResidual
(
    const fv::FvMatrix& M,
    int cmpt,
    const scalar* psi,
    const CellColouring& colouring,
    fv::ScratchPool& pool,
    Reductions& reductions,
    cudaStream_t stream
);

} // namespace linsolve
} // namespace gpufv
