/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    OpenFOAM-format solver log lines for the engine's solve results, written
    as SolverPerformance::print writes them, so that foamLog and other
    log-parsing tools read gpuFV logs unchanged:

    DILUPBiCGStab:  Solving for Temperature, Initial residual = 1, Final
    residual = 2.1e-13, No Iterations 5

\*---------------------------------------------------------------------------*/

#ifndef gpuFVSolverLog_H
#define gpuFVSolverLog_H

#include "Ostream.H"

#include "gpufv/Operators.hpp"

namespace Foam
{
namespace gpuFV
{

//- One solved component
void printSolverPerformance(Ostream& os, const gpufv::SolverPerformance& p);

//- Every solved component of a solve, in order
void printSolverPerformance(Ostream& os, const gpufv::SolveResult& r);

} // namespace gpuFV
} // namespace Foam

#endif
