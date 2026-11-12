#include "solverLog.H"

#include "word.H"

#include <cmath>

namespace Foam
{
namespace gpuFV
{

namespace
{

//- The current step's record. The time loop runs on one thread (the
//  caller's, or the asynchronous run's worker), which prints and takes it.
thread_local nlohmann::json stepRecord_ = nlohmann::json::object();

//- The current step's first solve with a non-finite residual ("" if none)
thread_local std::string nonFinite_;

void recordSolve(const gpufv::SolverPerformance& p)
{
    if
    (
        nonFinite_.empty()
     && !p.singular
     && !(std::isfinite(p.initialResidual) && std::isfinite(p.finalResidual))
    )
    {
        nonFinite_ =
            "non-finite residual solving for " + std::string(p.fieldName)
          + " (initial " + std::to_string(p.initialResidual)
          + ", final " + std::to_string(p.finalResidual) + ")";
    }

    nlohmann::json one =
    {
        {"initial", p.initialResidual},
        {"final", p.finalResidual},
        {"iterations", p.nIterations}
    };
    if (p.singular)
    {
        one["singular"] = true;
    }

    nlohmann::json& solves = stepRecord_["solves"];
    const std::string field(p.fieldName);
    if (!solves.contains(field))
    {
        solves[field] =
        {
            {"solver", std::string(p.solverName)},
            {"n", 1},
            {"iterations", p.nIterations},
            {"first", one},
            {"last", one}
        };
    }
    else
    {
        nlohmann::json& s = solves[field];
        s["n"] = s["n"].get<long long>() + 1;
        s["iterations"] = s["iterations"].get<long long>() + p.nIterations;
        s["last"] = one;
    }
}

} // namespace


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

    recordSolve(p);
}


void printSolverPerformance(Ostream& os, const gpufv::SolveResult& r)
{
    for (int i = 0; i < r.nComponents; i++)
    {
        printSolverPerformance(os, r.component[i]);
    }
}


void recordStep(const std::string& key, const nlohmann::json& value)
{
    stepRecord_[key] = value;
}


nlohmann::json takeStepRecord()
{
    nlohmann::json r = nlohmann::json::object();
    r.swap(stepRecord_);
    nonFinite_.clear();
    return r;
}


std::string stepNonFinite()
{
    return nonFinite_;
}

} // namespace gpuFV
} // namespace Foam
