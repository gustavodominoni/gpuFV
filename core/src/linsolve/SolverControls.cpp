#include "linsolve/SolverControls.hpp"

#include "gpufv/Error.hpp"

namespace gpufv
{
namespace linsolve
{

void SolverSettings::set(const SolverEntry* entries, const int n)
{
    Dictionary solvers("solvers");
    for (int i = 0; i < n; i++)
    {
        const SolverEntry& e = entries[i];
        if (!e.key || !e.dict)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "setSolvers: incomplete solver entry"
            );
        }
        Dictionary::Entry entry;
        entry.keyword = e.key;
        entry.pattern = e.keyIsPattern;
        entry.dict = std::make_shared<Dictionary>
        (
            Dictionary::parse(e.dict, std::string("solvers/") + e.key)
        );
        solvers.add(std::move(entry));
    }
    solvers_ = std::move(solvers);
}


SolverControls SolverSettings::controls(const std::string& name) const
{
    SolverControls c;
    c.name = name;
    c.dict = solvers_.subDict(name);

    c.solver = c.dict.lookupWord("solver");
    c.type = c.dict.wordOrDefault("type", "segregated");

    // fvMatrix::solve: maxIter 0 means no solution at all
    label maxIter = -1;
    if (c.dict.readIfPresent("maxIter", maxIter) && maxIter == 0)
    {
        c.skip = true;
    }

    // lduMatrix::solver::readControls
    c.maxIter = c.dict.labelOrDefault("maxIter", 1000);
    c.minIter = c.dict.labelOrDefault("minIter", 0);
    c.tolerance = c.dict.scalarOrDefault("tolerance", 1e-6);
    c.relTol = c.dict.scalarOrDefault("relTol", 0);

    // smoothSolver::readControls
    c.nSweeps = c.dict.labelOrDefault("nSweeps", 1);

    return c;
}

} // namespace linsolve
} // namespace gpufv
