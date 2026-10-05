// lduMatrix operations of OpenFOAM's linear solvers (lduMatrixATmul.C,
// lduMatrixSolver.C, fvMatrixSolve.C of OpenFOAM-13), on the system of one
// component of an FvMatrix. Serial and without coupled interfaces (no
// cyclic or processor patches yet).
//
// Cell loops are per-cell gathers over the cell's faces in ascending face
// order, which applies OpenFOAM's face-loop updates to each cell in the
// same order. Sums run sequentially in index order in the oracle build,
// like OpenFOAM's serial gSum, and as tree reductions otherwise.

#pragma once

#include "fv/FvMatrix.hpp"

namespace gpufv
{
namespace linsolve
{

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

//- lduMatrix::Amul: Apsi = A psi, with diag the solve's diagonal
void Amul
(
    const fv::FvMatrix& M,
    const scalar* diag,
    const scalar* psi,
    scalar* Apsi,
    cudaStream_t stream
);

//- lduMatrix::sumA: the row sums of A, with diag the solve's diagonal
void sumA
(
    const fv::FvMatrix& M,
    const scalar* diag,
    scalar* sA,
    cudaStream_t stream
);


//- Sums of device arrays, returned to the host (synchronises the stream)
class Reductions
{
    DeviceBuffer<unsigned char> temp_;
    DeviceBuffer<scalar> result_;

public:

    //- sum(x[0..n)), starting from zero
    scalar sum(const scalar* x, label n, cudaStream_t stream);
};


//- The normalised residual of OpenFOAM's solvers before they iterate
struct Residual
{
    scalar residual = 0;     //!< gSumMag(source - A psi)/normFactor
    scalar normFactor = 0;   //!< lduMatrix::solver::normFactor
};

//- Residual of component cmpt of M at psi (the internal values of that
//  component), as every OpenFOAM solver computes it first
Residual initialResidual
(
    const fv::FvMatrix& M,
    int cmpt,
    const scalar* psi,
    fv::ScratchPool& pool,
    Reductions& reductions,
    cudaStream_t stream
);

} // namespace linsolve
} // namespace gpufv
