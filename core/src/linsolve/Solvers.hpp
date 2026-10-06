// OpenFOAM's segregated linear solvers on the GPU.
//
// solveComponent is fvMatrix::solveSegregated for one component followed by
// lduMatrix::solver::New(...)->solve: the diagonal solver for diagonal
// matrices; PCG, PBiCGStab and smoothSolver with OpenFOAM's iteration,
// convergence (tolerance, relTol, maxIter, minIter) and singularity logic.
// Scalars of the iteration stay on the device; the host synchronises where
// OpenFOAM tests convergence.
//
// Preconditioners and smoothers: none and diagonal are OpenFOAM's exactly.
// DIC/DILU and (sym)GaussSeidel are their multicolour variants: OpenFOAM's
// algorithms applied in colour order instead of cell order (cells of one
// colour share no face, so each colour is processed in parallel). They are
// different preconditioners from OpenFOAM's sequential ones, so the
// iterations differ; the converged solutions agree within the tolerance.
//
// GAMG entries are solved by a flexible conjugate gradient preconditioned
// with one multigrid V-cycle: AmgX's AMG (Amgx.hpp), named "AmgX" in the
// solver log, or on single structured blocks the geometric multigrid
// (StructuredMg.hpp), "GMG"; the GPU-only control gpuMultigrid chooses:
// auto (default: GMG where it applies), structured or AmgX.

#pragma once

#include <string>

#include "linsolve/Amgx.hpp"
#include "linsolve/LduOps.hpp"
#include "linsolve/SolverControls.hpp"
#include "linsolve/StructuredMg.hpp"

namespace gpufv
{
namespace linsolve
{

//- OpenFOAM's solverPerformance of one component
struct Performance
{
    std::string solverName;
    std::string fieldName;
    scalar initialResidual = 0;
    scalar finalResidual = 0;
    label nIterations = 0;
    bool converged = false;
    bool singular = false;
};

//- What the solvers use besides the matrix: the mesh (colouring, CSR),
//  work memory, and the multigrids of the engine
struct SolverContext
{
    UnstructuredMesh& mesh;
    fv::ScratchPool& pool;
    Reductions& reductions;
    AmgxCache& amgx;
    StructuredMgCache& structuredMg;
    int device = 0;
    cudaStream_t stream = nullptr;
};

//- Solve component cmpt of M for psi (that component's internal values,
//  updated in place) with the controls c. fieldName is the solver's field
//  name (e.g. "Ux"); amgxKey names the AmgX hierarchy (the field).
Performance solveComponent
(
    const fv::FvMatrix& M,
    int cmpt,
    scalar* psi,
    const SolverControls& c,
    const std::string& fieldName,
    const std::string& amgxKey,
    SolverContext& ctx
);

} // namespace linsolve
} // namespace gpufv
