/*---------------------------------------------------------------------------*\
    gpuFV session layer

Class
    Foam::gpuFV::solverModule

Description
    Interface of a GPU solver as seen by the session's time loop. The
    member functions mirror the OpenFOAM-13 foamRun solver interface, and
    the session calls them in foamRun's order:

        preSolve, (adjust deltaT), runTime++,
        nOuterCorrectors x [prePredictor, momentumPredictor,
                            thermophysicalPredictor, pressureCorrector],
        postSolve

    Implementations keep their state on the GPU (in the session's engine);
    the session copies fields back to OpenFOAM only for writing.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVSolverModule_H
#define gpuFVSolverModule_H

#include "fvMesh.H"
#include "autoPtr.H"

#include <nlohmann/json.hpp>

namespace Foam
{
namespace gpuFV
{

class Session;

class solverModule
{
public:

    virtual ~solverModule()
    {}

    virtual word name() const = 0;

    //- Called once after the session uploaded mesh and fields
    virtual void initialize()
    {}

    //- Largest stable time step (as foamRun's solver::maxDeltaT)
    virtual scalar maxDeltaT() const = 0;

    virtual void preSolve()
    {}

    virtual void prePredictor()
    {}

    virtual void momentumPredictor()
    {}

    virtual void thermophysicalPredictor()
    {}

    virtual void pressureCorrector()
    {}

    virtual void postSolve()
    {}

    //- Before a write between steps (stop with write, write at end):
    //  compute the write-time-only diagnostics from the current state.
    //  During a write step they are computed in the step itself
    //  (Session::writingThisStep()).
    virtual void prepareWrite()
    {}

    //- Compute the fields the step leaves out until they are read (e.g. p
    //  with GPUFV_SPEEDUP): before writing and before get_field. No-op
    //  when they are current.
    virtual void updateDeferredFields()
    {}

    //- Solver-specific data for the per-step event (Courant numbers,
    //  residuals, ...)
    virtual nlohmann::json stepInfo() const
    {
        return nlohmann::json::object();
    }
};


//- Construct the named solver module. Known names: "none" (pass-through,
//  for testing the session and I/O), "incompressibleFluid". Throws
//  gpufv::Error otherwise.
autoPtr<solverModule> newSolverModule(const word& name, Session& session);

//- OpenFOAM-13's incompressibleFluid (laminar), incompressibleFluidModule.C
autoPtr<solverModule> newIncompressibleFluid(Session& session);

//- OpenFOAM-13's incompressibleVoF (laminar), incompressibleVoFModule.C
autoPtr<solverModule> newIncompressibleVoF(Session& session);

//- beamWeldFoam (OpenFOAM-13 module), beamWeldFoamModule.H
autoPtr<solverModule> newBeamWeldFoam(Session& session);

} // namespace gpuFV
} // namespace Foam

#endif
