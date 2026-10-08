#include "solverModule.H"
#include "gpuFVSession.H"

#include "gpufv/Error.hpp"

namespace Foam
{
namespace gpuFV
{

namespace
{

//- Pass-through solver: advances time without changing any field. Used to
//  test the session, the time-step control and the I/O round trip.
class noneSolver
:
    public solverModule
{
    Session& session_;

public:

    explicit noneSolver(Session& session)
    :
        session_(session)
    {}

    word name() const override
    {
        return "none";
    }

    //- fluidSolver::maxDeltaT with a zero Courant number: the controlDict
    //  maxDeltaT, if given
    scalar maxDeltaT() const override
    {
        const dictionary& cd = session_.runTime().controlDict();
        return cd.found("maxDeltaT")
          ? cd.lookup<scalar>("maxDeltaT")
          : vGreat;
    }
};

} // namespace


autoPtr<solverModule> newSolverModule(const word& name, Session& session)
{
    if (name == "none")
    {
        return autoPtr<solverModule>(new noneSolver(session));
    }
    if (name == "incompressibleFluid")
    {
        return newIncompressibleFluid(session);
    }
    if (name == "incompressibleVoF")
    {
        return newIncompressibleVoF(session);
    }
    if (name == "beamWeldFoam")
    {
        return newBeamWeldFoam(session);
    }

    throw gpufv::Error
    (
        gpufv::ErrorCode::unsupported,
        "GPU solver '" + name + "' is not available yet. Available: none"
        " incompressibleFluid incompressibleVoF beamWeldFoam"
    );
}

} // namespace gpuFV
} // namespace Foam
