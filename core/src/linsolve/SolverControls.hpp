// fvSolution solver controls with OpenFOAM's semantics.
//
// SolverSettings holds the "solvers" sub-dictionary of fvSolution. A solve
// looks its controls up by name like solution::solverDict (exact name, then
// regular-expression keys, the most recently defined first); the caller
// chooses the name ("p_rgh" or "p_rghFinal"), as fvMatrix::solve(name) does.
// The common controls are read like lduMatrix::solver::readControls.

#pragma once

#include <string>

#include "control/Dictionary.hpp"
#include "gpufv/Operators.hpp"

namespace gpufv
{
namespace linsolve
{

struct SolverControls
{
    //- The name the controls were looked up by, e.g. "p_rghFinal"
    std::string name;

    //- The full entry, for solver-specific settings
    Dictionary dict;

    std::string solver;

    //- "type": segregated (default) or coupled
    std::string type = "segregated";

    scalar tolerance = 1e-6;
    scalar relTol = 0;
    label maxIter = 1000;
    label minIter = 0;

    //- maxIter is given and 0: fvMatrix::solve returns without solving
    bool skip = false;

    //- smoothSolver: sweeps between residual evaluations
    label nSweeps = 1;
};


class SolverSettings
{
    Dictionary solvers_{"solvers"};

public:

    //- Replace the solver entries
    void set(const SolverEntry* entries, int n);

    //- The controls for name, ErrorCode::notFound if there is no entry
    SolverControls controls(const std::string& name) const;
};

} // namespace linsolve
} // namespace gpufv
