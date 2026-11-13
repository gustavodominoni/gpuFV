/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    GPU port of OpenFOAM-13's incompressibleVoF solver module (laminar,
    two immiscible incompressible phases, static mesh), following
    docs/phase5-alpha-spec.md and docs/phase5-vof-step-spec.md:

        prePredictor        alphaPredictor (MULESCorr: implicit upwind
                            predictor, nCorrectors x [interfaceCompression
                            flux, MULES::correct], the second and later ones
                            half-relaxed), mixture.correct(), rhoPhi
        momentumPredictor   UEqn = ddt(rho, U) + div(rhoPhi, U)
                            + divDevTau(rho, U), relaxed; no solve unless
                            momentumPredictor
        pressureCorrector   rAU, rAUf; nCorrectors x [HbyA, phiHbyA with
                            ddtCorr, phig (surface tension and buoyancy),
                            constrainPressure, the p_rgh equation, phi, U
                            from reconstruct, continuity errors,
                            p = p_rgh + rho*gh]

    Status (2026-10-08): damBreakLaminar agrees with foamRun to 1.1e-7 over
    80 steps with tight linear solvers (tests/run_dambreak.sh). Not
    supported yet (refused when found): MULESCorr no, alphaApplyPrevCorr,
    a non-constant nAlphaSubCycles, nOuterCorrectors > 1, non-orthogonal
    correctors, contact angles, turbulence, fvModels, fvConstraints, MRF,
    dynamic meshes, non-Euler time schemes. Closed domains (p_rgh needing a
    reference) read the reference cell's value back to the host (one
    download per corrector).

\*---------------------------------------------------------------------------*/

#include "solverModule.H"
#include "gpuFVSession.H"

#include "IOdictionary.H"
#include "OFstream.H"
#include "OSspecific.H"
#include "uniformDimensionedFields.H"
#include "pressureReference.H"
#include "inletOutletFvPatchFields.H"
#include "zeroGradientFvPatchFields.H"
#include "fixedValueFvPatchFields.H"
#include "fvc.H"
#include "Function1.H"

#include "gpufv/Error.hpp"
#include "gpufv/Speedup.hpp"

#include "fieldAdapter.H"
#include "schemesAdapter.H"
#include "solverLog.H"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <deque>
#include <string>
#include <vector>

namespace Foam
{
namespace gpuFV
{

namespace
{

[[noreturn]] void unsupported(const std::string& what)
{
    throw gpufv::Error
    (
        gpufv::ErrorCode::unsupported,
        "incompressibleVoF on the GPU: " + what + " is not supported yet"
    );
}


//- One phase's constant properties (physicalProperties.<phase>)
struct phaseProps
{
    word name;
    scalar rho = 0;
    scalar nu = 0;
};


//- A chain of FieldOps for Engine::fieldProgram (one pass, the same bits
//  as the separate calls): op() adds a step, store() writes the last
//  step's value to a field, run() evaluates
class fieldProgram
{
    std::vector<gpufv::FieldProgramStep> steps_;
    std::deque<std::string> names_;

public:

    //- A name owned by the program (for names built at run time)
    const char* name(std::string s)
    {
        names_.push_back(std::move(s));
        return names_.back().c_str();
    }

    fieldProgram& op
    (
        const gpufv::FieldOp o,
        const char* result,
        const char* a,
        const char* b = nullptr,
        const char* c = nullptr,
        const scalar s = 1
    )
    {
        gpufv::FieldProgramStep st;
        st.op = o;
        st.result = result;
        st.a = a;
        st.b = b;
        st.c = c;
        st.s = s;
        steps_.push_back(st);
        return *this;
    }

    //- Write the last step's value to field (null: the field named as the
    //  value), its internal values if internal, the boundary values of the
    //  patches in patchMask (null: all)
    fieldProgram& store
    (
        const char* field = nullptr,
        const bool internal = true,
        const std::int8_t* patchMask = nullptr
    )
    {
        gpufv::FieldProgramStep& st = steps_.back();
        st.store = field ? field : st.result;
        st.storeInternal = internal;
        st.patchMask = patchMask;
        return *this;
    }

    void run(gpufv::Engine& engine)
    {
        gpufv::FieldProgramCall c;
        c.steps = steps_.data();
        c.nSteps = int(steps_.size());
        engine.fieldProgram(c);
    }
};


class incompressibleVoFSolver
:
    public solverModule
{
protected:

    Session& session_;
    gpufv::Engine& engine_;
    Time& runTime_;
    fvMesh& mesh_;

    // Controls

        label nCorrPiso_ = 1;
        bool momentumPredictor_ = false;
        bool emulatePackageTranspose_ = false;
        scalar maxCo_ = vGreat;
        scalar maxAlphaCo_ = vGreat;

        //- gpuFV addition (controlDict metalBudgetReport n, default 0 = off):
        //  every n steps the log gives phase 1's volume, its change since
        //  this run's start, the volume that left through each patch (the
        //  sum of every step's alphaPhi1*deltaT there) and the difference,
        //  which is the part that is not conserved. A report only
        //- GPUFV_FIELD_POOL=1 (default 0; 2: with NaN in re-made fields):
        //  one-use operator results give their memory back after their
        //  last use (Engine::releaseField), so the parts of a step share it
        int fieldPool_ = 0;
        void release(std::initializer_list<const char*> names)
        {
            if (fieldPool_ <= 0)
            {
                return;
            }
            for (const char* n : names)
            {
                const int i = engine_.findField(n);
                if (i >= 0)
                {
                    engine_.releaseField(i);
                }
            }
        }

        label budgetEvery_ = 0;
        scalar budgetV0_ = -1, budgetT0_ = 0;
        void budgetStart();
        void budgetStep();
        scalar maxDeltaT_ = vGreat;

        label nAlphaSubCycles_ = 1;
        label nAlphaCorr_ = 1;
        label mulesIter_ = 3;
        scalar mulesTol_ = 0;
        scalar cAlpha_ = 1;

    // Phases and interface

        phaseProps phase1_;
        phaseProps phase2_;
        scalar sigma_ = 0;
        scalar deltaN_ = 0;

        word alpha1Name_;
        word alpha2Name_;
        word alpha1Final_;

    // Per-patch flags

        std::vector<std::int8_t> UAssignable_;
        std::vector<std::int8_t> UNotAssignable_;
        std::vector<std::int8_t> UFixedForAdjust_;
        std::vector<std::int8_t> pRghAssignable_;
        std::vector<std::int8_t> alphaFixesValue_;

    // Pressure reference (closed domains)

        bool needReference_ = false;
        label refCell_ = -1;
        scalar refValue_ = 0;

        //- The field added to p_rgh to give p in this step (pressureGh)
        const char* pressureGh_ = "rho*gh";

        //- Scheme entries a derived solver hard-wires, uploaded with the
        //  case's by initialize() (beamWeldFoam's metal-B upwind)
        std::vector<gpufv::SchemeEntry> extraSchemes_;

    // GPUFV_SPEEDUP (gpufv/Speedup.hpp): the same results, fewer passes

        //- Bit 1: the alpha step's dead updates skipped, its flux updates
        //  in place, alphaPhi2 and rhoPhi at the end in one pass
        const bool fusedAlpha_ = gpufv::speedup(gpufv::speedupAlpha);

        //- Bit 2: the pressure corrector's chains in fused passes; p (and
        //  its gh term) only when read (updateDeferredFields), unless
        //  p_rgh needs a reference (p is read then)
        const bool fusedPressure_ = gpufv::speedup(gpufv::speedupPressure);

        //- p and its gh term are not computed for the current state
        bool pStale_ = false;

    // Engine fields

        int U_ = -1;
        int p_rgh_ = -1;
        int p_ = -1;
        int phi_ = -1;
        int alpha1_ = -1;
        int alpha2_ = -1;
        int alphaPhi1_ = -1;
        int rho_ = -1;
        int U0_ = -1;
        int phi0_ = -1;
        int alpha10_ = -1;
        int rho0_ = -1;

    // State

        int UEqn_ = -1;
        label oldTimeIndex_ = -1;
        bool rho0Set_ = false;
        scalar CoNum_ = 0;
        scalar alphaCoNum_ = 0;
        scalar cumulativeContErr_ = 0;


    // Private member functions

        int fvc(gpufv::Fvc op, const char* result, const char* field,
            const char* flux = nullptr, const char* scheme = nullptr)
        {
            gpufv::FvcCall c;
            c.op = op;
            c.result = result;
            c.field = field;
            c.flux = flux;
            c.scheme = scheme;
            return engine_.fvc(c);
        }

        int fvm(gpufv::Fvm op, const char* field, const char* coeff = nullptr,
            const char* flux = nullptr, const char* scheme = nullptr)
        {
            gpufv::FvmCall c;
            c.op = op;
            c.field = field;
            c.coeff = coeff;
            c.flux = flux;
            c.scheme = scheme;
            return engine_.fvm(c);
        }

        int op(gpufv::FieldOp o, const char* result, const char* a,
            const char* b = nullptr, const char* c = nullptr, scalar s = 1)
        {
            gpufv::FieldOpCall call;
            call.op = o;
            call.result = result;
            call.a = a;
            call.b = b;
            call.c = c;
            call.s = s;
            return engine_.fieldOp(call);
        }

        //- GPUFV_STAGE_TIMING=N: per-stage GPU time, host time and device
        //  allocations since the previous mark (Engine::stageMark: CUDA
        //  events, no synchronisation), a table on stderr every N steps.
        //  stepMark_ starts a step; the interval it closes is the end of the
        //  previous step (write, Courant number, deltaT, old times).
        void mark(const char* what)
        {
            static const char* env = std::getenv("GPUFV_STAGE_TIMING");
            static const int every = env ? std::max(std::atoi(env), 1) : 0;
            if (!every)
            {
                return;
            }
            engine_.stageMark(what);
            if (what == stepMark_)
            {
                if (stageSteps_ < 0)
                {
                    // Drop the start-up before the first step
                    engine_.stageReport(1);
                    stageSteps_ = 0;
                }
                else if (stageSteps_ == every)
                {
                    std::fprintf
                    (
                        stderr, "%s", engine_.stageReport(every).c_str()
                    );
                    stageSteps_ = 0;
                }
                stageSteps_++;
            }
        }

        static constexpr const char* stepMark_ =
            "(end of step: write, Co, deltaT)";

        int stageSteps_ = -1;

        //- getRefCellValue: a field's value in a cell, or 0 for cell -1
        //  (downloads the internal values)
        scalar cellValue(int field, label cell)
        {
            if (cell < 0)
            {
                return 0;
            }
            std::vector<scalar> v(mesh_.nCells());
            gpufv::FieldOutView out;
            out.internal = v.data();
            engine_.downloadField(field, out);
            return v[cell];
        }

        //- target = source (internal and boundary values)
        void assign(int target, const char* source)
        {
            engine_.assignField(target, engine_.findField(source));
        }

        int id(const char* name) const
        {
            const int i = engine_.findField(name);
            if (i < 0)
            {
                throw gpufv::Error
                (
                    gpufv::ErrorCode::notFound,
                    std::string("incompressibleVoF: no engine field ") + name
                );
            }
            return i;
        }

        //- fvMatrix::relaxationFactor() for a final iteration
        scalar equationRelaxationFactor(const word& name) const
        {
            const solution& s = mesh_.solution();
            if (s.relaxEquation(name + "Final"))
            {
                return s.equationRelaxationFactor(name + "Final");
            }
            if (s.relaxEquation(name))
            {
                return s.equationRelaxationFactor(name);
            }
            return 0;
        }

        static phaseProps readPhase(const fvMesh& mesh, const word& phase)
        {
            IOdictionary dict
            (
                IOobject
                (
                    IOobject::groupName("physicalProperties", phase),
                    mesh.time().constant(), mesh,
                    IOobject::MUST_READ, IOobject::NO_WRITE, false
                )
            );
            const word vm = dict.lookupOrDefault<word>("viscosityModel", "constant");
            if (vm != "constant")
            {
                unsupported("viscosityModel " + vm + " (phase " + phase + ")");
            }
            phaseProps p;
            p.name = phase;
            p.rho = dimensionedScalar("rho", dimDensity, dict).value();
            p.nu = dimensionedScalar("nu", dimKinematicViscosity, dict).value();
            return p;
        }

        //- twoPhaseVoFSolver::correctCoNum: CoNum on the device, alphaCoNum
        //  on the host (pos0(alpha1 - 0.01)*pos0(0.99 - alpha1) weights)
        void correctCoNum();

        //- interfaceProperties::correct (calculateK). Its gradAlpha is kept
        //  as interfaceGradAlpha_ for the next interfaceCompression (alpha
        //  is unchanged in between). withK false: nHatf only, for calls
        //  whose K is overwritten before anything reads it
        void correctInterface(const bool withK = true)
        {
            gpufv::InterfaceNormalCall c;
            c.alpha = alpha1Name_.c_str();
            c.nHatf = "nHatf";
            c.K = withK ? "interfaceProperties:K" : nullptr;
            c.deltaN = deltaN_;
            c.grad = interfaceGradAlpha_;
            engine_.interfaceNormal(c);
        }

        //- Name of interfaceProperties' gradAlpha (correctInterface)
        const char* const interfaceGradAlpha_ = "interfaceProperties:gradAlpha";

        //- incompressibleTwoPhaseVoFMixture::correct()
        void correctMixture();

        //- twoPhaseSolver's "Phase-1 volume fraction" log line
        void printVolumeFraction();

        //- twoPhaseSolver::alphaPredictor: sub-cycled alphaSolve
        void alphaPredictor();

        //- twoPhaseSolver::alphaSolve with time step deltaT
        void alphaSolve(scalar deltaT, bool lastSubCycle = true);

        //- GPUFV_SPEEDUP bit 1: the end of the alpha step in one pass:
        //  alpha2, alphaPhi1 = flux, alphaPhi2 = phi - flux and rhoPhi
        void alphaPredictorEnd(const char* flux);

        //- The terms of correctPressure that are the same in every
        //  corrector of a step (phig, rhorAUf*ddtCorr, the gh term of p)
        void pressureStepConstants();

        void correctPressure(bool finalPiso);

        //- fv::correctPhi at construction (pcorr)
        void correctPhi();


    // Hooks of derived solvers (beamWeldFoam), at the points where they
    // differ from incompressibleVoF

        //- The surface-tension force field "surfaceTensionForce", once per
        //  pressureCorrector (twoPhaseVoFSolver::surfaceTensionForce)
        virtual void surfaceTensionForce()
        {
            // interpolate(sigma*K)*snGrad(alpha1)
            op(gpufv::FieldOp::scale, "sigmaK", "interfaceProperties:K",
                nullptr, nullptr, sigma_);
            fvc(gpufv::Fvc::interpolate, "interpolate(sigmaK)", "sigmaK");
            fvc(gpufv::Fvc::snGrad, "snGrad(alpha1)", alpha1Name_.c_str());
            op(gpufv::FieldOp::multiply, "surfaceTensionForce",
                "interpolate(sigmaK)", "snGrad(alpha1)");
        }

        //- The buoyancy part of phig, "phig.buoyancy" = ghf*snGrad(rho)
        virtual void buoyancyFlux()
        {
            fvc(gpufv::Fvc::snGrad, "snGrad(rho)", "rho");
            op(gpufv::FieldOp::multiply, "phig.buoyancy", "ghf", "snGrad(rho)");
        }

        //- Terms added to UEqn after divDevTau, before the relaxation
        virtual void momentumSources()
        {}

        //- The field added to p_rgh to give p, from "rho*gh" (rho*gh)
        virtual const char* pressureGh()
        {
            return "rho*gh";
        }

        //- Corrections of rho, nu and rhoPhi after the mixture's, in
        //  prePredictor (beamWeldFoam's metal B); rho's old time of the
        //  first step is stored after them
        virtual void mixtureCorrections()
        {}

        //- mixtureCorrections reads correctMixture's intermediate fields
        //  limitedAlpha1, (1-la)*rho2 and (1-la)*rho2*nu2 (metal B): the
        //  fused correctMixture (GPUFV_SPEEDUP bit 16) stores them then
        virtual bool mixtureIntermediates() const
        {
            return false;
        }


public:

    explicit incompressibleVoFSolver(Session& session);

    word name() const override
    {
        return "incompressibleVoF";
    }

    void initialize() override;

    //- VoFSolver::maxDeltaT
    scalar maxDeltaT() const override
    {
        scalar deltaT = maxDeltaT_;
        if (maxCo_ < vGreat && CoNum_ > small)
        {
            deltaT = min(deltaT, maxCo_/CoNum_*runTime_.deltaTValue());
        }
        if (maxAlphaCo_ < vGreat && alphaCoNum_ > small)
        {
            deltaT =
                min(deltaT, maxAlphaCo_/alphaCoNum_*runTime_.deltaTValue());
        }
        return deltaT;
    }

    void preSolve() override
    {
        correctCoNum();
    }

    void prePredictor() override;

    //- First access after the time increment: the old-time values and the
    //  engine's Δt (fvm/fvc::ddt). prePredictor calls it; a derived solver
    //  that skips prePredictor in a step (beamWeldFoam's solid mode) must
    //  call it itself, or the engine keeps the previous step's Δt
    void startStep();

    void momentumPredictor() override;

    void updateDeferredFields() override;

    void pressureCorrector() override
    {
        // setrAU; rAUf = interpolate(rAU), once per step
        engine_.matrixField(UEqn_, gpufv::MatrixField::A, "A(U)");
        op(gpufv::FieldOp::reciprocal, "rAU", "A(U)");
        fvc(gpufv::Fvc::interpolate, "rAUf", "rAU");

        surfaceTensionForce();
        mark("p_rgh: rAU, rAUf, surface tension");

        pressureStepConstants();
        mark("p_rgh: step constants");

        for (label corr = 1; corr <= nCorrPiso_; corr++)
        {
            correctPressure(corr == nCorrPiso_);
        }
        engine_.destroyMatrix(UEqn_);
        UEqn_ = -1;
    }

    nlohmann::json stepInfo() const override
    {
        return
        {
            {"courant_max", CoNum_},
            {"alpha_courant_max", alphaCoNum_},
            {"cumulative_continuity_error", cumulativeContErr_}
        };
    }
};


incompressibleVoFSolver::incompressibleVoFSolver(Session& session)
:
    session_(session),
    engine_(session.engine()),
    runTime_(session.runTime()),
    mesh_(session.mesh())
{
    const dictionary& pimple = mesh_.solution().dict().subDict("PIMPLE");
    nCorrPiso_ = pimple.lookupOrDefault<label>("nCorrectors", 1);
    momentumPredictor_ =
        pimple.lookupOrDefault<bool>("momentumPredictor", true);
    if (pimple.lookupOrDefault<label>("nOuterCorrectors", 1) != 1)
    {
        unsupported("nOuterCorrectors other than 1");
    }
    if (pimple.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0) != 0)
    {
        unsupported("non-orthogonal correctors");
    }
    if (momentumPredictor_)
    {
        unsupported("momentumPredictor yes");
    }

    emulatePackageTranspose_ =
        mesh_.solution().dict().subOrEmptyDict("GPU")
       .lookupOrDefault<bool>("emulatePackageTranspose", false);

    const dictionary& cd = runTime_.controlDict();
    maxCo_ = cd.lookupOrDefault<scalar>("maxCo", vGreat);
    maxAlphaCo_ = cd.lookupOrDefault<scalar>("maxAlphaCo", vGreat);
    budgetEvery_ = cd.lookupOrDefault<label>("metalBudgetReport", 0);
    if (const char* fp = std::getenv("GPUFV_FIELD_POOL"))
    {
        fieldPool_ = std::atoi(fp);
        if (fieldPool_ > 0)
        {
            Info<< "gpuFV: GPUFV_FIELD_POOL " << fieldPool_
                << ": one-use operator results share their memory" << endl;
        }
    }
    maxDeltaT_ =
        cd.found("maxDeltaT") ? cd.lookup<scalar>("maxDeltaT") : vGreat;

    const fileName constant = runTime_.path()/runTime_.constant();
    const fileName system = runTime_.path()/runTime_.system();
    if (isFile(constant/"fvModels") || isFile(system/"fvModels"))
    {
        unsupported("fvModels");
    }
    if (isFile(constant/"fvConstraints") || isFile(system/"fvConstraints"))
    {
        unsupported("fvConstraints");
    }
    if (isFile(constant/"MRFProperties"))
    {
        unsupported("MRF");
    }
    if (isFile(constant/"dynamicMeshDict"))
    {
        unsupported("dynamic meshes");
    }

    // Phases, surface tension
    {
        IOdictionary phaseProperties
        (
            IOobject
            (
                "phaseProperties", runTime_.constant(), mesh_,
                IOobject::MUST_READ, IOobject::NO_WRITE, false
            )
        );
        const wordList phases(phaseProperties.lookup("phases"));
        if (phases.size() != 2)
        {
            unsupported("a number of phases other than 2");
        }
        phase1_ = readPhase(mesh_, phases[0]);
        phase2_ = readPhase(mesh_, phases[1]);
        sigma_ = phaseProperties.lookup<scalar>("sigma");
        alpha1Name_ = IOobject::groupName("alpha", phases[0]);
        alpha2Name_ = IOobject::groupName("alpha", phases[1]);
        alpha1Final_ = alpha1Name_ + "Final";
    }

    // Laminar Stokes
    {
        IOdictionary transport
        (
            IOobject
            (
                "momentumTransport", runTime_.constant(), mesh_,
                IOobject::MUST_READ, IOobject::NO_WRITE, false
            )
        );
        const word type = transport.lookup<word>("simulationType");
        if (type != "laminar")
        {
            unsupported("momentumTransport simulationType " + type);
        }
        const word model =
            transport.subOrEmptyDict("laminar")
           .lookupOrDefault<word>("model", "Stokes");
        if (model != "Stokes")
        {
            unsupported("laminar model " + model);
        }
    }

    // Alpha controls (twoPhaseSolver::read)
    {
        const dictionary& ac = mesh_.solution().solverDict(alpha1Name_);
        // nAlphaSubCycles as a constant (ceil of the Function1's value)
        const word sub =
            ac.found("nAlphaSubCycles") ? "nAlphaSubCycles" : "nSubCycles";
        nAlphaSubCycles_ = label(std::ceil(ac.lookup<scalar>(sub)));
        if (nAlphaSubCycles_ < 1)
        {
            unsupported(sub + " < 1");
        }
        nAlphaCorr_ = ac.lookupOrDefaultBackwardsCompatible<label>
        (
            {"nCorrectors", "nAlphaCorr"}, 1
        );
        if (!ac.lookupOrDefault<Switch>("MULESCorr", false))
        {
            unsupported("MULESCorr no");
        }
        if (ac.lookupOrDefault<Switch>("alphaApplyPrevCorr", false))
        {
            unsupported("alphaApplyPrevCorr");
        }
        // MULES::control::read
        const dictionary& mc = ac.optionalSubDict("MULES");
        if (ac.found("MULES"))
        {
            mulesIter_ = mc.lookupOrDefault<label>("nIter", 3);
            mulesTol_ =
                mulesIter_ == 1 ? 0 : mc.lookupOrDefault<scalar>("tolerance", 0);
        }
        else
        {
            mulesIter_ = mc.lookupOrDefault<label>("nLimiterIter", 3);
            mulesTol_ =
                mulesIter_ == 1
              ? 0 : mc.lookupOrDefault<scalar>("MULEStolerance", 0);
        }
        if
        (
            mc.lookupOrDefault<Switch>("globalBounds", false)
         || mc.lookupOrDefault<scalar>("extremaCoeff", 0) != 0
         || mc.lookupOrDefault<scalar>("boundaryExtremaCoeff", 0) != 0
         || mc.lookupOrDefault<scalar>("smoothingCoeff", 0) != 0
        )
        {
            unsupported("MULES globalBounds or extrema/smoothing coefficients");
        }
    }

    // div(phi,alpha): Gauss interfaceCompression vanLeer cAlpha
    {
        ITstream& is =
            mesh_.schemes().div("div(phi," + alpha1Name_ + ')');
        wordList tokens;
        scalar last = -1;
        forAll(is, i)
        {
            if (is[i].isWord())
            {
                tokens.append(is[i].wordToken());
            }
            else if (is[i].isNumber())
            {
                last = is[i].number();
            }
        }
        if
        (
            tokens.size() != 3 || tokens[0] != "Gauss"
         || tokens[1] != "interfaceCompression" || tokens[2] != "vanLeer"
         || last < 0
        )
        {
            unsupported
            (
                "div(phi," + alpha1Name_ + ") other than Gauss"
                " interfaceCompression vanLeer <cAlpha>"
            );
        }
        cAlpha_ = last;
    }

    const word ddtDefault(mesh_.schemes().ddt("default"));
    if (ddtDefault != "Euler")
    {
        unsupported("ddt scheme " + ddtDefault);
    }

    // interfaceProperties' deltaN
    deltaN_ = 1e-8/Foam::pow(average(mesh_.V()).value(), 1.0/3.0);

    const volVectorField& U = mesh_.lookupObject<volVectorField>("U");
    forAll(U.boundaryField(), patchi)
    {
        const fvPatchVectorField& Up = U.boundaryField()[patchi];
        UAssignable_.push_back(Up.assignable() ? 1 : 0);
        UNotAssignable_.push_back(Up.assignable() ? 0 : 1);
    }
    const volScalarField& alpha1 =
        mesh_.lookupObject<volScalarField>(alpha1Name_);
    forAll(alpha1.boundaryField(), patchi)
    {
        alphaFixesValue_.push_back
        (
            alpha1.boundaryField()[patchi].fixesValue() ? 1 : 0
        );
    }

    const volScalarField& p_rgh = mesh_.lookupObject<volScalarField>("p_rgh");
    needReference_ = p_rgh.needReference();
    forAll(p_rgh.boundaryField(), patchi)
    {
        pRghAssignable_.push_back
        (
            p_rgh.boundaryField()[patchi].assignable() ? 1 : 0
        );
    }
    // adjustPhi's fixed patches: U fixes the value and is not inletOutlet
    forAll(U.boundaryField(), patchi)
    {
        const fvPatchVectorField& Up = U.boundaryField()[patchi];
        UFixedForAdjust_.push_back
        (
            Up.fixesValue() && !isA<inletOutletFvPatchVectorField>(Up) ? 1 : 0
        );
    }
}


void incompressibleVoFSolver::initialize()
{
    using gpufv::FieldOp;
    using gpufv::Fvc;

    U_ = id("U");
    p_rgh_ = id("p_rgh");
    alpha1_ = id(alpha1Name_.c_str());
    phi_ = session_.ensureFlux("U");

    const surfaceScalarField& phi =
        mesh_.lookupObject<surfaceScalarField>("phi");
    const volVectorField& U = mesh_.lookupObject<volVectorField>("U");
    const volScalarField& alpha1 =
        mesh_.lookupObject<volScalarField>(alpha1Name_);

    // Schemes: the case's, plus the alpha predictor's hard-wired upwind and
    // a derived solver's entries
    {
        std::vector<gpufv::SchemeEntry> extra
        {
            gpufv::SchemeEntry
            {"divSchemes", "gpuFV:alphaUpwind", "Gauss upwind", false}
        };
        extra.insert(extra.end(), extraSchemes_.begin(), extraSchemes_.end());
        uploadSchemes(engine_, mesh_, extra);
    }
    uploadSolvers(engine_, mesh_);
    engine_.setFluxRequired("p_rgh");
    engine_.setFluxRequired(alpha1Name_.c_str());

    // Old-time fields
    {
        const volVectorField U0("U_0", U);
        U0_ = engine_.addField(fieldUpload(U0).view());
        engine_.setOldTime(U_, U0_);
        const surfaceScalarField phi0("phi_0", phi);
        phi0_ = engine_.addField(fieldUpload(phi0).view());
        engine_.setOldTime(phi_, phi0_);
        const volScalarField alpha10(alpha1Name_ + "_0", alpha1);
        alpha10_ = engine_.addField(fieldUpload(alpha10).view());
        engine_.setOldTime(alpha1_, alpha10_);
    }

    // Buoyancy: gh = (g & C) - ghRef, ghf = (g & Cf) - ghRef (on the host,
    // with OpenFOAM's operators); magSf
    {
        const uniformDimensionedVectorField g
        (
            IOobject
            (
                "g", runTime_.constant(), mesh_,
                IOobject::MUST_READ, IOobject::NO_WRITE, false
            )
        );
        IOobject hRefIo
        (
            "hRef", runTime_.constant(), mesh_,
            IOobject::READ_IF_PRESENT, IOobject::NO_WRITE, false
        );
        const dimensionedScalar hRef
        (
            hRefIo.headerOk()
          ? dimensionedScalar(uniformDimensionedScalarField(hRefIo))
          : dimensionedScalar("hRef", dimLength, 0)
        );
        const dimensionedScalar ghRef(-mag(g)*hRef);
        const volScalarField gh("gh", (g & mesh_.C()) - ghRef);
        const surfaceScalarField ghf("ghf", (g & mesh_.Cf()) - ghRef);
        engine_.addField(fieldUpload(gh).view());
        engine_.addField(fieldUpload(ghf).view());
        const surfaceScalarField magSf("magSf", mesh_.magSf());
        engine_.addField(fieldUpload(magSf).view());
    }

    // alpha2 = 1 - alpha1; the mixture; rho_0; the interface
    alpha2_ = op(FieldOp::oneMinus, alpha2Name_.c_str(), alpha1Name_.c_str());
    correctMixture();
    rho_ = id("rho");
    {
        // A host copy only to create the engine field rho_0
        const volScalarField rho0
        (
            IOobject("rho_0", runTime_.name(), mesh_),
            mesh_,
            dimensionedScalar(dimDensity, 0)
        );
        rho0_ = engine_.addField(fieldUpload(rho0).view());
        engine_.setOldTime(rho_, rho0_);
    }
    correctInterface();

    // alphaPhi1 (overwritten by the first alpha predictor)
    alphaPhi1_ = op(FieldOp::scale, "alphaPhi1", "phi", nullptr, nullptr, 0);

    // p = p_rgh + rho*gh, written with the other fields
    {
        const volScalarField& p_rgh =
            mesh_.lookupObject<volScalarField>("p_rgh");
        // p read with the other fields (a restart from a time that has it),
        // or a new output field
        const volScalarField* p =
            mesh_.foundObject<volScalarField>("p")
          ? &mesh_.lookupObject<volScalarField>("p")
          : nullptr;
        if (p)
        {
            p_ = id("p");
        }
        else
        {
            volScalarField* pNew = new volScalarField
            (
                IOobject
                (
                    "p", runTime_.name(), mesh_,
                    IOobject::NO_READ, IOobject::AUTO_WRITE
                ),
                p_rgh
            );
            p_ = session_.addOutputField(pNew);
            p = pNew;
        }
        op(FieldOp::multiply, "rho*gh", "rho", "gh");
        op(FieldOp::add, "p.new", "p_rgh", "rho*gh");
        assign(p_, "p.new");

        // pressureReference(p, p_rgh, pimple.dict())
        const pressureReference ref
        (
            *p, p_rgh, mesh_.solution().dict().subDict("PIMPLE")
        );
        refCell_ = ref.refCell();
        refValue_ = ref.refValue();

        // A uniform 1, for adding uniform values to fields
        const volScalarField one
        (
            IOobject("gpuFV:one", runTime_.name(), mesh_),
            mesh_,
            dimensionedScalar(dimless, 1)
        );
        engine_.addField(fieldUpload(one).view());
    }

    correctPhi();

    correctCoNum();
}


void incompressibleVoFSolver::correctPhi()
{
    using gpufv::Fvc;
    using gpufv::Fvm;
    using gpufv::FieldOp;

    // fv::correctPhi (CorrectPhi.C) at construction, rAU = 1 (H21; it
    // cleans the written phi on restarts): pcorr zeroGradient, fixedValue 0
    // where p_rgh fixes the value; laplacian(1, pcorr) == div(phi);
    // phi -= pcorrEqn.flux(). correctUphiBCs is a no-op on a static mesh.
    const volScalarField& p_rgh = mesh_.lookupObject<volScalarField>("p_rgh");
    wordList types
    (
        p_rgh.boundaryField().size(),
        zeroGradientFvPatchScalarField::typeName
    );
    forAll(p_rgh.boundaryField(), patchi)
    {
        if (p_rgh.boundaryField()[patchi].fixesValue())
        {
            types[patchi] = fixedValueFvPatchScalarField::typeName;
        }
    }
    const volScalarField pcorr
    (
        IOobject("pcorr", runTime_.name(), mesh_),
        mesh_,
        dimensionedScalar(p_rgh.dimensions(), 0),
        types
    );
    engine_.addField(fieldUpload(pcorr).view());
    engine_.setFluxRequired("pcorr");

    if (pcorr.needReference())
    {
        engine_.adjustPhi(phi_, UFixedForAdjust_.data());
    }

    const int eqn = fvm(Fvm::laplacian, "pcorr");
    fvc(Fvc::div, "div(phi)", "phi");
    engine_.matrixAddSource(eqn, "div(phi)", -1);
    if (pcorr.needReference())
    {
        engine_.matrixSetReference(eqn, refCell_, 0);
    }
    const gpufv::SolveResult r = engine_.solve(eqn, "pcorr");
    printSolverPerformance(Info, r);

    engine_.matrixField(eqn, gpufv::MatrixField::flux, "pcorrEqn.flux()");
    engine_.destroyMatrix(eqn);
    op(FieldOp::subtract, "phi.new", "phi", "pcorrEqn.flux()");
    assign(phi_, "phi.new");
}


void incompressibleVoFSolver::correctMixture()
{
    using gpufv::FieldOp;

    const char* a1 = alpha1Name_.c_str();
    const char* a2 = alpha2Name_.c_str();
    const scalar r1 = phase1_.rho;
    const scalar r2 = phase2_.rho;

    // GPUFV_SPEEDUP bit 16: the operations below in one pass, rho, nu.num
    // (read as mu) and nu stored, and the intermediates mixtureCorrections
    // reads if it does
    if (gpufv::speedup(gpufv::speedupProperties))
    {
        const bool inter = mixtureIntermediates();
        fieldProgram p;
        p.op(FieldOp::scale, "alpha1*rho1", a1, nullptr, nullptr, r1)
         .op(FieldOp::scale, "alpha2*rho2", a2, nullptr, nullptr, r2)
         .op(FieldOp::add, "rho", "alpha1*rho1", "alpha2*rho2").store()
         .op(FieldOp::clamp01, "limitedAlpha1", a1);
        if (inter)
        {
            p.store();
        }
        p.op(FieldOp::oneMinus, "1-limitedAlpha1", "limitedAlpha1")
         .op(FieldOp::scale, "la*rho1", "limitedAlpha1", nullptr, nullptr, r1)
         .op(FieldOp::scale, "la*rho1*nu1", "la*rho1", nullptr, nullptr, phase1_.nu)
         .op(FieldOp::scale, "(1-la)*rho2", "1-limitedAlpha1", nullptr, nullptr, r2);
        if (inter)
        {
            p.store();
        }
        p.op(FieldOp::scale, "(1-la)*rho2*nu2", "(1-la)*rho2", nullptr, nullptr,
            phase2_.nu);
        if (inter)
        {
            p.store();
        }
        p.op(FieldOp::add, "nu.num", "la*rho1*nu1", "(1-la)*rho2*nu2").store()
         .op(FieldOp::add, "nu.den", "la*rho1", "(1-la)*rho2")
         .op(FieldOp::divide, "nu", "nu.num", "nu.den").store()
         .run(engine_);
        return;
    }

    // rho = alpha1*rho1 + alpha2*rho2
    op(FieldOp::scale, "alpha1*rho1", a1, nullptr, nullptr, r1);
    op(FieldOp::scale, "alpha2*rho2", a2, nullptr, nullptr, r2);
    const int rhoNew = op(FieldOp::add, "rho.new", "alpha1*rho1", "alpha2*rho2");
    if (rho_ < 0)
    {
        // The first evaluation creates rho
        op(FieldOp::scale, "rho", "rho.new");
    }
    else
    {
        engine_.assignField(rho_, rhoNew);
    }

    // nu = (la*rho1*nu1 + (1 - la)*rho2*nu2)/(la*rho1 + (1 - la)*rho2),
    // la = min(max(alpha1, 0), 1)
    op(FieldOp::clamp01, "limitedAlpha1", a1);
    op(FieldOp::oneMinus, "1-limitedAlpha1", "limitedAlpha1");
    op(FieldOp::scale, "la*rho1", "limitedAlpha1", nullptr, nullptr, r1);
    op(FieldOp::scale, "la*rho1*nu1", "la*rho1", nullptr, nullptr, phase1_.nu);
    op(FieldOp::scale, "(1-la)*rho2", "1-limitedAlpha1", nullptr, nullptr, r2);
    op(FieldOp::scale, "(1-la)*rho2*nu2", "(1-la)*rho2", nullptr, nullptr,
        phase2_.nu);
    op(FieldOp::add, "nu.num", "la*rho1*nu1", "(1-la)*rho2*nu2");
    op(FieldOp::add, "nu.den", "la*rho1", "(1-la)*rho2");
    op(FieldOp::divide, "nu", "nu.num", "nu.den");
}


void incompressibleVoFSolver::correctCoNum()
{
    const gpufv::CourantNumber co =
        engine_.courantNumber(phi_, runTime_.deltaTValue());
    CoNum_ = co.max;
    Info<< "Courant Number mean: " << co.mean
        << " max: " << co.max << endl;

    const gpufv::CourantNumber aco =
        engine_.interfaceCourantNumber(phi_, alpha1_, runTime_.deltaTValue());
    alphaCoNum_ = aco.max;
    Info<< "Interface Courant Number mean: " << aco.mean
        << " max: " << aco.max << endl;
    recordStep("courant", {{"mean", co.mean}, {"max", co.max}});
    recordStep("interface_courant", {{"mean", aco.mean}, {"max", aco.max}});
}


void incompressibleVoFSolver::printVolumeFraction()
{
    const gpufv::VolumeFractionStats s = engine_.volumeFractionStats(alpha1_);
    Info<< "Phase-1 volume fraction = " << s.weightedAverage
        << "  Min(" << alpha1Name_ << ") = " << s.min
        << "  Max(" << alpha1Name_ << ") = " << s.max << endl;
    recordStep
    (
        "phase1",
        {{"volume_fraction", s.weightedAverage}, {"min", s.min}, {"max", s.max}}
    );
}


void incompressibleVoFSolver::startStep()
{
    budgetStart();
    // First access after the time increment: old-time values and Δt
    if (runTime_.timeIndex() == oldTimeIndex_)
    {
        return;
    }
    oldTimeIndex_ = runTime_.timeIndex();
    engine_.assignField(U0_, U_);
    engine_.assignField(phi0_, phi_);
    engine_.assignField(alpha10_, alpha1_);
    engine_.setDeltaT(runTime_.deltaTValue(), runTime_.deltaT0Value());
    // rho's old time exists from the second step on (the assignment in
    // mixture.correct() stores it); in the first step it is created after
    // the alpha step and mixtureCorrections, as a copy of the current rho
    if (rho0Set_)
    {
        engine_.assignField(rho0_, rho_);
    }
}


void incompressibleVoFSolver::prePredictor()
{
    using gpufv::FieldOp;

    startStep();

    mark(stepMark_);
    alphaPredictor();
    mark("alpha predictor");
    correctMixture();

    // rhoPhi = alphaPhi1*rho1 + alphaPhi2*rho2 (with GPUFV_SPEEDUP bit 1
    // in alphaPredictor's last pass)
    if (!fusedAlpha_)
    {
        op(FieldOp::scale, "alphaPhi1*rho1", "alphaPhi1", nullptr, nullptr,
            phase1_.rho);
        op(FieldOp::scale, "alphaPhi2*rho2", "alphaPhi2", nullptr, nullptr,
            phase2_.rho);
        op(FieldOp::add, "rhoPhi", "alphaPhi1*rho1", "alphaPhi2*rho2");
    }

    // A derived solver's corrections; then the first step's old rho is the
    // corrected one (its first oldTime() is in the momentum equation)
    mixtureCorrections();
    if (!rho0Set_)
    {
        engine_.assignField(rho0_, rho_);
        rho0Set_ = true;
    }
    mark("mixture, rhoPhi");
}


void incompressibleVoFSolver::alphaPredictorEnd(const char* flux)
{
    using gpufv::FieldOp;

    // alpha2 = 1 - alpha1 of the final alpha1 (the sub-cycles' updates of
    // alpha2 are overwritten unread: alpha2 is read after the alpha step)
    op(FieldOp::oneMinus, alpha2Name_.c_str(), alpha1Name_.c_str());

    // alphaPhi1 = flux; alphaPhi2 = phi - flux; rhoPhi = alphaPhi1*rho1 +
    // alphaPhi2*rho2 in one pass
    fieldProgram p;
    if (std::strcmp(flux, "alphaPhi1") != 0)
    {
        p.op(FieldOp::copy, "alphaPhi1", flux).store();
    }
    p.op(FieldOp::subtract, "alphaPhi2", "phi", flux).store()
     .op(FieldOp::scale, "alphaPhi1*rho1", "alphaPhi1", nullptr, nullptr,
        phase1_.rho)
     .op(FieldOp::scale, "alphaPhi2*rho2", "alphaPhi2", nullptr, nullptr,
        phase2_.rho)
     .op(FieldOp::add, "rhoPhi", "alphaPhi1*rho1", "alphaPhi2*rho2").store()
     .run(engine_);
    budgetStep();
}


void incompressibleVoFSolver::budgetStart()
{
    if (budgetEvery_ <= 0 || budgetV0_ >= 0)
    {
        return;
    }
    // Before the run's first alpha step: the start volume
    budgetV0_ = engine_.volumeFractionStats(alpha1_).volume;
    budgetT0_ = runTime_.value() - runTime_.deltaTValue();
}


void incompressibleVoFSolver::budgetStep()
{
    if (budgetEvery_ <= 0 || budgetV0_ < 0)
    {
        return;
    }
    // The step's phase-1 flux (the sub-cycles' weighted sum) times its deltaT
    // (GPUFV_BUDGET_FLUX=<surface scalar>: the patch sums of that flux
    // instead, for tests/run_metal_budget.sh's check of the sums against a
    // written phi; the volume figures then mean nothing)
    const char* fluxEnv = std::getenv("GPUFV_BUDGET_FLUX");
    const char* fluxName = (fluxEnv && *fluxEnv) ? fluxEnv : "alphaPhi1";
    engine_.accumulatePatchSums(id(fluxName), runTime_.deltaTValue());
    if (runTime_.timeIndex() % budgetEvery_ != 0)
    {
        return;
    }
    const scalar V = engine_.volumeFractionStats(alpha1_).volume;
    const gpufv::PatchSums out = engine_.patchSums();
    scalar sumOut = 0;
    Info<< "gpuFV: metal budget at t = " << runTime_.value() << ": volume "
        << V << " m3, change " << V - budgetV0_ << " m3 since t = "
        << budgetT0_ << "; out through";
    for (std::size_t p = 0; p < out.names.size(); p++)
    {
        Info<< (p ? ", " : " ") << out.names[p].c_str() << " " << out.sums[p];
        sumOut += out.sums[p];
    }
    Info<< " m3; not conserved " << (V - budgetV0_) + sumOut << " m3" << endl;
}


void incompressibleVoFSolver::alphaPredictor()
{
    using gpufv::FieldOp;

    if (nAlphaSubCycles_ == 1)
    {
        alphaSolve(runTime_.deltaTValue());
        if (fusedAlpha_)
        {
            alphaPredictorEnd("alphaPhi1");
        }
        return;
    }

    // Time::subCycle: deltaT_ /= nSubCycles (and deltaT0_); the ddt's old
    // value is alpha^n in the first sub-cycle and the previous sub-cycle's
    // alpha afterwards; ~subCycleFields restores alpha1_0 = alpha^n
    const scalar totalDeltaT = runTime_.deltaTValue();
    const scalar subDeltaT = totalDeltaT/nAlphaSubCycles_;
    const scalar subDeltaT0 = runTime_.deltaT0Value()/nAlphaSubCycles_;
    // runTime.deltaT()/totalDeltaT, the accumulation weight
    const scalar w = subDeltaT/totalDeltaT;

    engine_.setDeltaT(subDeltaT, subDeltaT0);
    op(FieldOp::scale, "alpha1.n", alpha1Name_.c_str());
    op(FieldOp::scale, "talphaPhi1", "phi", nullptr, nullptr, 0);

    for (label i = 0; i < nAlphaSubCycles_; i++)
    {
        if (i > 0)
        {
            engine_.assignField(alpha10_, alpha1_);
        }
        alphaSolve(subDeltaT, i == nAlphaSubCycles_ - 1);

        // talphaPhi1 += (runTime.deltaT()/totalDeltaT)*alphaPhi1
        if (fusedAlpha_)
        {
            fieldProgram()
                .op(FieldOp::scale, "w*alphaPhi1", "alphaPhi1", nullptr, nullptr, w)
                .op(FieldOp::add, "talphaPhi1", "talphaPhi1", "w*alphaPhi1")
                .store()
                .run(engine_);
        }
        else
        {
            op(FieldOp::scale, "w*alphaPhi1", "alphaPhi1", nullptr, nullptr, w);
            op(FieldOp::add, "talphaPhi1.new", "talphaPhi1", "w*alphaPhi1");
            assign(id("talphaPhi1"), "talphaPhi1.new");
        }
    }

    engine_.setDeltaT(totalDeltaT, runTime_.deltaT0Value());
    assign(alpha10_, "alpha1.n");

    // alphaPhi1 = talphaPhi1; alphaPhi2 = phi - talphaPhi1
    if (fusedAlpha_)
    {
        alphaPredictorEnd("talphaPhi1");
        return;
    }
    assign(alphaPhi1_, "talphaPhi1");
    op(FieldOp::subtract, "alphaPhi2", "phi", "talphaPhi1");
}


void incompressibleVoFSolver::alphaSolve
(
    const scalar deltaT,
    const bool lastSubCycle
)
{
    using gpufv::FieldOp;
    using gpufv::Fvm;

    const char* a1 = alpha1Name_.c_str();
    const char* a2 = alpha2Name_.c_str();

    // MULESCorr: implicit upwind predictor, Euler + Gauss upwind
    {
        const int eqn = fvm(Fvm::ddt, a1);
        const int div = fvm(Fvm::div, a1, nullptr, "phi", "gpuFV:alphaUpwind");
        engine_.matrixAdd(eqn, div);
        engine_.destroyMatrix(div);
        const gpufv::SolveResult r = engine_.solve(eqn, alpha1Final_.c_str());
        printSolverPerformance(Info, r);
        printVolumeFraction();
        if (fusedAlpha_)
        {
            // The flux straight into alphaPhi1 (no operand of the flux)
            engine_.matrixField(eqn, gpufv::MatrixField::flux, "alphaPhi1");
        }
        else
        {
            engine_.matrixField(eqn, gpufv::MatrixField::flux, "alphaPhi1UD");
        }
        engine_.destroyMatrix(eqn);
        if (!fusedAlpha_)
        {
            assign(alphaPhi1_, "alphaPhi1UD");
        }
    }
    mark("alpha: MULESCorr predictor");
    // GPUFV_SPEEDUP bit 1: alpha2 and alphaPhi2 are read only after the
    // alpha step (alphaPredictorEnd computes them from the final values)
    if (!fusedAlpha_)
    {
        op(FieldOp::oneMinus, a2, a1);
        op(FieldOp::subtract, "alphaPhi2", "phi", "alphaPhi1");
    }

    // interfaceProperties' K is read only after the sub-cycles (surface
    // tension), so only the last calculateK's K is computed; nHatf (and
    // gradAlpha) as the next interfaceCompression needs it
    correctInterface(nAlphaCorr_ == 0 && lastSubCycle);
    mark("alpha: interface");

    for (label aCorr = 0; aCorr < nAlphaCorr_; aCorr++)
    {
        // alphaPhi1Un = phi*interfaceCompression interpolate(alpha1);
        // alphaPhi1Corr = alphaPhi1Un - alphaPhi1 (same pass). The vanLeer
        // limiter's grad(alpha1) is correctInterface's gradAlpha: the last
        // correctInterface (before the loop, or at the end of the previous
        // corrector) saw this alpha1
        gpufv::InterfaceCompressionCall ic;
        ic.grad = interfaceGradAlpha_;
        ic.result = "alpha1f";
        ic.alpha = a1;
        ic.phi = "phi";
        ic.nHatf = "nHatf";
        ic.cAlpha = cAlpha_;
        ic.flux = "alphaPhi1Un";
        ic.corr = "alphaPhi1Corr";
        ic.corrBase = "alphaPhi1";
        engine_.interfaceCompression(ic);

        // alpha10 = alpha1, read only by the relaxation of correctors >= 1
        // (with GPUFV_SPEEDUP bit 1 not copied for the first)
        if (aCorr > 0 || !fusedAlpha_)
        {
            op(FieldOp::scale, "alpha10", a1);
        }

        gpufv::MulesCall mc;
        mc.psi = a1;
        mc.phiBD = "alphaPhi1Un";
        mc.phiCorr = "alphaPhi1Corr";
        mc.nLimiterIter = int(mulesIter_);
        mc.tolerance = mulesTol_;
        mc.deltaT = deltaT;
        mc.fixesValue = alphaFixesValue_.data();
        mark("alpha: compression flux");
        Info<< "MULES: Correcting " << alpha1Name_ << endl;
        engine_.mulesCorrect(mc);
        engine_.evaluateBoundaries(alpha1_);
        mark("alpha: MULES");

        if (fusedAlpha_)
        {
            // The same operations in one pass each, alpha1 and alphaPhi1
            // written in place
            if (aCorr == 0)
            {
                fieldProgram()
                    .op(FieldOp::add, "alphaPhi1", "alphaPhi1", "alphaPhi1Corr")
                    .store()
                    .run(engine_);
            }
            else
            {
                fieldProgram()
                    .op(FieldOp::scale, "0.5*alpha1", a1, nullptr, nullptr, 0.5)
                    .op(FieldOp::scale, "0.5*alpha10", "alpha10", nullptr, nullptr, 0.5)
                    .op(FieldOp::add, "alpha1.relaxed", "0.5*alpha1", "0.5*alpha10")
                    .store(a1)
                    .run(engine_);
                engine_.evaluateBoundaries(alpha1_);

                fieldProgram()
                    .op(FieldOp::scale, "0.5*alphaPhi1Corr", "alphaPhi1Corr",
                        nullptr, nullptr, 0.5)
                    .op(FieldOp::add, "alphaPhi1", "alphaPhi1", "0.5*alphaPhi1Corr")
                    .store()
                    .run(engine_);
            }
        }
        else
        {
            if (aCorr == 0)
            {
                op(FieldOp::add, "alphaPhi1.new", "alphaPhi1", "alphaPhi1Corr");
            }
            else
            {
                // alpha1 = 0.5*alpha1 + 0.5*alpha10: the boundary values come
                // out as the evaluated conditions (inletOutlet's assignment
                // blends with refValue on inflow faces)
                op(FieldOp::scale, "0.5*alpha1", a1, nullptr, nullptr, 0.5);
                op(FieldOp::scale, "0.5*alpha10", "alpha10", nullptr, nullptr, 0.5);
                op(FieldOp::add, "alpha1.relaxed", "0.5*alpha1", "0.5*alpha10");
                engine_.assignValues
                (
                    alpha1_, id("alpha1.relaxed"), true, nullptr
                );
                engine_.evaluateBoundaries(alpha1_);

                op(FieldOp::scale, "0.5*alphaPhi1Corr", "alphaPhi1Corr", nullptr,
                    nullptr, 0.5);
                op(FieldOp::add, "alphaPhi1.new", "alphaPhi1", "0.5*alphaPhi1Corr");
            }
            assign(alphaPhi1_, "alphaPhi1.new");

            op(FieldOp::oneMinus, a2, a1);
            op(FieldOp::subtract, "alphaPhi2", "phi", "alphaPhi1");
        }

        // The last corrector's nHatf, gradAlpha and K are read only after
        // the last sub-cycle (the next sub-cycle recomputes them before any
        // use): calculateK there only, with K
        if (aCorr < nAlphaCorr_ - 1)
        {
            correctInterface(false);
        }
        else if (lastSubCycle)
        {
            correctInterface(true);
        }
        mark("alpha: update, interface");
    }

    printVolumeFraction();
}


void incompressibleVoFSolver::momentumPredictor()
{
    using gpufv::Fvc;
    using gpufv::Fvm;
    using gpufv::FieldOp;

    // fvm::ddt(rho, U) + fvm::div(rhoPhi, U)
    UEqn_ = fvm(Fvm::ddt, "U", "rho");

    // grad(U) once: the div scheme's (linearUpwind) gradient, divDevTau's
    // and the thermal solvers' (U is not solved before the pressure
    // corrector), all Gauss linear of the same U
    fvc(Fvc::grad, "grad(U)", "U");
    {
        gpufv::FvmCall c;
        c.op = Fvm::div;
        c.field = "U";
        c.flux = "rhoPhi";
        c.grad = "grad(U)";
        const int div = engine_.fvm(c);
        engine_.matrixAdd(UEqn_, div);
        engine_.destroyMatrix(div);
    }
    mark("momentum: ddt, div");

    // + divDevTau(U): laminar Stokes with rho, alphaRhoNuEff_f =
    // interpolate(rho*nu)
    {
        op(FieldOp::multiply, "rho*nuEff", "rho", "nu");
        fvc(Fvc::interpolate, "alphaRhoNuEff_f", "rho*nuEff");
        op(FieldOp::negate, "-alphaRhoNuEff_f", "alphaRhoNuEff_f");

        // grad(U) from above
        op
        (
            emulatePackageTranspose_
          ? FieldOp::dev2TransposeCompat
          : FieldOp::dev2Transpose,
            "dev2(T(grad(U)))",
            "grad(U)"
        );
        op(FieldOp::dotInterpolate, "dotInterpolate(Sf,dev2(T(grad(U))))",
            "dev2(T(grad(U)))");
        op(FieldOp::multiply, "devTauCorrFlux", "-alphaRhoNuEff_f",
            "dotInterpolate(Sf,dev2(T(grad(U))))");
        fvc(Fvc::div, "div(devTauCorrFlux)", "devTauCorrFlux");

        const int tau = fvm(Fvm::Su, "U", "div(devTauCorrFlux)");
        release
        (
            {
                "dev2(T(grad(U)))", "dotInterpolate(Sf,dev2(T(grad(U))))",
                "devTauCorrFlux", "div(devTauCorrFlux)"
            }
        );
        gpufv::FvmCall lc;
        lc.op = Fvm::laplacian;
        lc.field = "U";
        lc.coeff = "alphaRhoNuEff_f";
        lc.grad = "grad(U)";    // the non-orthogonal correction's gradient
        const int lap = engine_.fvm(lc);
        engine_.matrixSubtract(tau, lap);
        engine_.destroyMatrix(lap);
        engine_.matrixAdd(UEqn_, tau);
        engine_.destroyMatrix(tau);
    }
    mark("momentum: divDevTau");

    momentumSources();

    const scalar alpha = equationRelaxationFactor("U");
    if (alpha > 0)
    {
        engine_.matrixRelax(UEqn_, alpha);
    }
    mark("momentum: sources, relax");
}


void incompressibleVoFSolver::pressureStepConstants()
{
    using gpufv::Fvc;
    using gpufv::FieldOp;

    // The terms of correctPressure whose operands do not change while the
    // correctors run: rho, rhok, gh, ghf, rAU, rAUf and the surface tension
    // force are set before them, and ddtCorr reads only the old-time U and
    // phi. OpenFOAM evaluates them in every corrector; computing them once
    // with the same operations gives the same values.

    // interpolate(rho*rAU)*ddtCorr(U, phi)
    op(FieldOp::multiply, "rho*rAU", "rho", "rAU");
    fvc(Fvc::interpolate, "interpolate(rho*rAU)", "rho*rAU");
    fvc(Fvc::ddtCorr, "ddtCorr(U,phi)", "U", "phi");
    op(FieldOp::multiply, "rhorAUf*ddtCorr", "interpolate(rho*rAU)",
        "ddtCorr(U,phi)");

    // phig = (surfaceTensionForce - ghf*snGrad(rho))*rAUf*magSf
    buoyancyFlux();
    op(FieldOp::subtract, "phig.1", "surfaceTensionForce", "phig.buoyancy");
    op(FieldOp::multiply, "phig.2", "rAUf", "phig.1");
    op(FieldOp::multiply, "phig", "magSf", "phig.2");

    // The gh term of p = p_rgh + rho*gh; with GPUFV_SPEEDUP bit 2 (and no
    // reference) only when p is read: rho, gh (and rhok) do not change
    // until the next step, so it is the same then
    if (fusedPressure_ && !needReference_)
    {
        pStale_ = true;
        return;
    }
    op(FieldOp::multiply, "rho*gh", "rho", "gh");
    pressureGh_ = pressureGh();
}


void incompressibleVoFSolver::updateDeferredFields()
{
    using gpufv::FieldOp;

    if (!pStale_)
    {
        return;
    }
    // p == p_rgh + rho*gh as the last corrector would have set it (p_rgh
    // and the gh term are unchanged since)
    op(FieldOp::multiply, "rho*gh", "rho", "gh");
    pressureGh_ = pressureGh();
    fieldProgram()
        .op(FieldOp::add, "p", "p_rgh", pressureGh_)
        .store(engine_.fieldName(p_))
        .run(engine_);
    pStale_ = false;
}


void incompressibleVoFSolver::correctPressure(const bool finalPiso)
{
    using gpufv::Fvc;
    using gpufv::Fvm;
    using gpufv::FieldOp;
    using gpufv::MatrixField;

    // GPUFV_SPEEDUP bit 2: the chains below in fused passes (fieldProgram)
    const bool fused = fusedPressure_;
    const char* Uname = engine_.fieldName(U_);

    // HbyA = constrainHbyA(rAU*UEqn.H(), U, p_rgh)
    engine_.matrixField(UEqn_, MatrixField::H, "H(U)");
    if (fused)
    {
        fieldProgram()
            .op(FieldOp::multiply, "HbyA", "rAU", "H(U)").store()
            .op(FieldOp::copy, "HbyA.U", Uname)
            .store("HbyA", false, UNotAssignable_.data())
            .run(engine_);
    }
    else
    {
        op(FieldOp::multiply, "HbyA", "rAU", "H(U)");
        engine_.assignValues(id("HbyA"), U_, false, UNotAssignable_.data());
    }
    mark("p_rgh: H, HbyA");

    // phiHbyA = flux(HbyA) + interpolate(rho*rAU)*ddtCorr(U, phi)
    // (rhorAUf*ddtCorr from pressureStepConstants); phiHbyA += phig (phig
    // from pressureStepConstants); adjustPhi in between
    fvc(Fvc::flux, "flux(HbyA)", "HbyA");
    int phiHbyA = -1;
    if (fused && !needReference_)
    {
        fieldProgram()
            .op(FieldOp::add, "phiHbyA.0", "flux(HbyA)", "rhorAUf*ddtCorr")
            .op(FieldOp::add, "phiHbyA", "phiHbyA.0", "phig").store()
            .run(engine_);
        phiHbyA = id("phiHbyA");
        mark("p_rgh: phiHbyA, ddtCorr");
    }
    else
    {
        const int phiHbyA0 =
            op(FieldOp::add, "phiHbyA.0", "flux(HbyA)", "rhorAUf*ddtCorr");

        if (needReference_)
        {
            engine_.adjustPhi(phiHbyA0, UFixedForAdjust_.data());
        }
        mark("p_rgh: phiHbyA, ddtCorr");

        phiHbyA = op(FieldOp::add, "phiHbyA", "phiHbyA.0", "phig");
    }

    // constrainPressure(p_rgh, U, phiHbyA, rAUf)
    engine_.constrainPressure(p_rgh_, U_, phiHbyA, id("rAUf"));
    mark("p_rgh: phig, constrainPressure");

    // fvc::div(phiHbyA) - fvm::laplacian(rAUf, p_rgh)
    const int pEqn = fvm(Fvm::laplacian, "p_rgh", "rAUf");
    engine_.matrixNegate(pEqn);
    fvc(Fvc::div, "div(phiHbyA)", "phiHbyA");
    engine_.matrixAddSource(pEqn, "div(phiHbyA)", 1);
    if (needReference_)
    {
        // setReference(refCell, getRefCellValue(p_rgh, refCell))
        engine_.matrixSetReference
        (
            pEqn, refCell_, cellValue(p_rgh_, refCell_)
        );
    }
    mark("p_rgh: pEqn (laplacian, div)");

    const gpufv::SolveResult r =
        engine_.solve(pEqn, finalPiso ? "p_rghFinal" : "p_rgh");
    mark("p_rgh: solve");
    printSolverPerformance(Info, r);

    // phi = phiHbyA + p_rghEqn.flux()
    // U = HbyA + rAU*reconstruct((phig + p_rghEqn.flux())/rAUf)
    engine_.matrixField(pEqn, MatrixField::flux, "p_rghEqn.flux()");
    engine_.destroyMatrix(pEqn);
    if (fused)
    {
        // phi written in place (it is no operand); U's internal values and
        // assignable patches, as the assignment
        fieldProgram()
            .op(FieldOp::add, "phi", "phiHbyA", "p_rghEqn.flux()")
            .store(engine_.fieldName(phi_))
            .op(FieldOp::add, "phig+flux", "phig", "p_rghEqn.flux()")
            .op(FieldOp::divide, "(phig+flux)/rAUf", "phig+flux", "rAUf")
            .store()
            .run(engine_);
        fvc(Fvc::reconstruct, "reconstruct", "(phig+flux)/rAUf");
        fieldProgram()
            .op(FieldOp::multiply, "rAU*reconstruct", "rAU", "reconstruct")
            .op(FieldOp::add, "U.new", "HbyA", "rAU*reconstruct")
            .store(Uname, true, UAssignable_.data())
            .run(engine_);
    }
    else
    {
        op(FieldOp::add, "phi.new", "phiHbyA", "p_rghEqn.flux()");
        assign(phi_, "phi.new");

        op(FieldOp::add, "phig+flux", "phig", "p_rghEqn.flux()");
        op(FieldOp::divide, "(phig+flux)/rAUf", "phig+flux", "rAUf");
        fvc(Fvc::reconstruct, "reconstruct", "(phig+flux)/rAUf");
        op(FieldOp::multiply, "rAU*reconstruct", "rAU", "reconstruct");
        op(FieldOp::add, "U.new", "HbyA", "rAU*reconstruct");
        engine_.assignValues(U_, id("U.new"), true, UAssignable_.data());
    }
    engine_.evaluateBoundaries(U_);
    // Made by every corrector
    release
    (
        {
            "flux(HbyA)", "phiHbyA.0", "div(phiHbyA)", "p_rghEqn.flux()",
            "phi.new", "phig+flux", "(phig+flux)/rAUf", "reconstruct",
            "rAU*reconstruct", "U.new", "H(U)"
        }
    );
    if (finalPiso)
    {
        // Made once per step, read by every corrector
        release({"ddtCorr(U,phi)", "rhorAUf*ddtCorr", "phig.1", "phig.2"});
    }
    mark("p_rgh: phi, U");

    // Continuity errors
    {
        const gpufv::ContinuityErrors ce =
            engine_.continuityErrors(phi_, runTime_.deltaTValue());
        Info<< "time step continuity errors : sum local = " << ce.sumLocal
            << ", global = " << ce.global;
        if (finalPiso)
        {
            cumulativeContErr_ += ce.global;
            Info<< ", cumulative = " << cumulativeContErr_;
        }
        Info<< endl;
        recordStep
        (
            "continuity",
            {{"sum_local", ce.sumLocal}, {"global", ce.global}, {"cumulative", cumulativeContErr_}}
        );
    }
    mark("p_rgh: continuity errors");

    // p == p_rgh + rho*gh (the gh term from pressureStepConstants); with
    // GPUFV_SPEEDUP bit 2 when read (updateDeferredFields: p is no operand
    // of the step without a reference)
    if (pStale_)
    {
        mark("p_rgh: p");
        return;
    }
    const char* gh = pressureGh_;
    op(FieldOp::add, "p.new", "p_rgh", gh);
    assign(p_, "p.new");

    if (needReference_)
    {
        // p += refValue - getRefCellValue(p, refCell); p_rgh = p - rho*gh
        const scalar shift = refValue_ - cellValue(p_, refCell_);
        op(FieldOp::scale, "pShift", "gpuFV:one", nullptr, nullptr, shift);
        op(FieldOp::add, "p.new", "p", "pShift");
        assign(p_, "p.new");
        op(FieldOp::subtract, "p_rgh.new", "p", gh);
        engine_.assignValues
        (
            p_rgh_, id("p_rgh.new"), true, pRghAssignable_.data()
        );
    }
    mark("p_rgh: p");
}


// beamWeldFoam, derived from this solver
#include "beamWeldFoamModule.H"

} // namespace


autoPtr<solverModule> newIncompressibleVoF(Session& session)
{
    return autoPtr<solverModule>(new incompressibleVoFSolver(session));
}


autoPtr<solverModule> newBeamWeldFoam(Session& session)
{
    return autoPtr<solverModule>(new beamWeldFoamSolver(session));
}

} // namespace gpuFV
} // namespace Foam
