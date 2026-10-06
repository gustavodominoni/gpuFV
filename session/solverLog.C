#include "solverLog.H"

#include "word.H"

namespace Foam
{
namespace gpuFV
{

void printSolverPerformance(Ostream& os, const gpufv::SolverPerformance& p)
{
    // SolverPerformance<scalar>::print
    os  << indent << word(p.solverName) << ":  Solving for "
        << word(p.fieldName);

    if (p.singular)
    {
        os  << ":  solution singularity" << endl;
    }
    else
    {
        os  << ", Initial residual = " << p.initialResidual
            << ", Final residual = " << p.finalResidual
            << ", No Iterations " << p.nIterations
            << endl;
    }
}


void printSolverPerformance(Ostream& os, const gpufv::SolveResult& r)
{
    for (int i = 0; i < r.nComponents; i++)
    {
        printSolverPerformance(os, r.component[i]);
    }
}

} // namespace gpuFV
} // namespace Foam
