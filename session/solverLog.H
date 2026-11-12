/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    OpenFOAM-format solver log lines for the engine's solve results, written
    as SolverPerformance::print writes them, so that foamLog and other
    log-parsing tools read gpuFV logs unchanged:

    DILUPBiCGStab:  Solving for Temperature, Initial residual = 1, Final
    residual = 2.1e-13, No Iterations 5

    Every line is also recorded for the step event (the "solver" object of
    "step" in schemas/events.json), per field: the number of solves, the
    first and the last one (e.g. p_rgh's first and final corrector) and the
    total iterations. Solver modules add the other logged values of a step
    (epsilon loop, phase-1 volume, Courant numbers) with recordStep. Only
    values already printed are recorded: no GPU work, no change to results.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVSolverLog_H
#define gpuFVSolverLog_H

#include "Ostream.H"

#include "gpufv/Operators.hpp"

#include <nlohmann/json.hpp>

#include <string>

namespace Foam
{
namespace gpuFV
{

//- One solved component
void printSolverPerformance(Ostream& os, const gpufv::SolverPerformance& p);

//- Every solved component of a solve, in order
void printSolverPerformance(Ostream& os, const gpufv::SolveResult& r);

//- Add a logged value of the current step to its record (key -> value;
//  the last value of a key wins)
void recordStep(const std::string& key, const nlohmann::json& value);

//- The record of the current step ({"solves": {...}, ...}), cleared
nlohmann::json takeStepRecord();

//- The current step's first solve with a NaN or Inf residual, described
//  ("" if none); cleared by takeStepRecord
std::string stepNonFinite();

} // namespace gpuFV
} // namespace Foam

#endif
