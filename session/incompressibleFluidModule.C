/*---------------------------------------------------------------------------*\
    gpuFV session layer

Description
    GPU port of OpenFOAM-13's incompressibleFluid solver module
    (applications/modules/incompressibleFluid) for laminar flow on a static
    mesh: the same PIMPLE/PISO sequence, operators, solver controls and log
    lines, with every field on the GPU.

        momentumPredictor   UEqn = ddt(U) + div(phi, U) + divDevSigma(U),
                            relaxed; solve(UEqn == -grad(p)) if
                            momentumPredictor
        pressureCorrector   nCorrectors x correctPressure: rAU, HbyA
                            (constrainHbyA), phiHbyA with ddtCorr, adjustPhi
                            if p needs a reference, the pressure equation(s)
                            with setReference, phi, continuity errors, U

    divDevSigma is laminar Stokes (linearViscousStress::DivDevTau with
    alpha = rho = 1):
        fvm::divc(-nuEff_f*dotInterpolate(Sf, dev2(T(grad(U)))), U)
      - fvm::laplacian(nuEff_f, U),   nuEff_f = interpolate(nuEff)

    Solver dictionaries follow OpenFOAM's final-iteration rules for one
    outer corrector: UFinal for the momentum equation, pFinal for the last
    non-orthogonal corrector of the last PISO corrector, p otherwise.

    Status (2026-10-07): runs the laminar cavity stably. At the first step
    every intermediate (UEqn, A, H, HbyA, phiHbyA, the pressure matrix,
    corrector 1's p, phi and U) equals OpenFOAM's operators composed as in
    incompressibleFluid's sources to round-off (GPUFV_DEBUG_STEP1), but
    foamRun's own first pressure system differs (p about 4% after one step;
    tests/run_piso.sh): not resolved yet, see docs/status.md.

    Not supported yet (refused when found): nOuterCorrectors > 1, consistent
    (SIMPLEC), field relaxation of p, fixedFluxPressure patches on p,
    turbulence models, non-constant viscosity, fvModels, fvConstraints, MRF,
    dynamic meshes.

\*---------------------------------------------------------------------------*/

#include "solverModule.H"
#include "gpuFVSession.H"

#include "IOdictionary.H"
#include "OSspecific.H"
#include "pressureReference.H"
#include "inletOutletFvPatchFields.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "fvm.H"
#include "fvc.H"
#include "constrainHbyA.H"

#include "gpufv/Error.hpp"

#include "fieldAdapter.H"
#include "schemesAdapter.H"
#include "solverLog.H"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
        "incompressibleFluid on the GPU: " + what + " is not supported yet"
    );
}


class incompressibleFluidSolver
:
    public solverModule
{
    Session& session_;
    gpufv::Engine& engine_;
    Time& runTime_;
    fvMesh& mesh_;

    // Controls (PIMPLE dictionary, controlDict)

        label nCorrPiso_ = 1;
        label nCorrNonOrth_ = 0;
        bool momentumPredictor_ = true;
        bool emulatePackageTranspose_ = false;
        scalar maxCo_ = vGreat;
        scalar maxDeltaT_ = vGreat;

    // Pressure reference

        bool needReference_ = false;
        label refCell_ = -1;
        scalar refValue_ = 0;

    // Per-patch flags of U's boundary conditions

        std::vector<std::int8_t> assignable_;
        std::vector<std::int8_t> notAssignable_;
        std::vector<std::int8_t> fixedForAdjust_;

    // Laminar viscosity

        dimensionedScalar nu_;

    // Engine fields

        int U_ = -1;
        int p_ = -1;
        int phi_ = -1;
        int U0_ = -1;
        int phi0_ = -1;

    // State

        int UEqn_ = -1;
        label oldTimeIndex_ = -1;
        scalar CoNum_ = 0;
        scalar cumulativeContErr_ = 0;


    // Private member functions

        int fvc(gpufv::Fvc op, const char* result, const char* field,
            const char* flux = nullptr)
        {
            gpufv::FvcCall c;
            c.op = op;
            c.result = result;
            c.field = field;
            c.flux = flux;
            return engine_.fvc(c);
        }

        int fvm(gpufv::Fvm op, const char* field, const char* coeff = nullptr,
            const char* flux = nullptr)
        {
            gpufv::FvmCall c;
            c.op = op;
            c.field = field;
            c.coeff = coeff;
            c.flux = flux;
            return engine_.fvm(c);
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

        int op(gpufv::FieldOp o, const char* result, const char* a,
            const char* b = nullptr, const char* c = nullptr)
        {
            gpufv::FieldOpCall call;
            call.op = o;
            call.result = result;
            call.a = a;
            call.b = b;
            call.c = c;
            return engine_.fieldOp(call);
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

        void correctCoNum()
        {
            const gpufv::CourantNumber co =
                engine_.courantNumber(phi_, runTime_.deltaTValue());
            CoNum_ = co.max;
            Info<< "Courant Number mean: " << co.mean
                << " max: " << co.max << endl;
        }

        void correctPressure(bool finalPiso);

        //- Debug check (GPUFV_DEBUG_STEP1=1, with momentumPredictor off):
        //  at the first step, OpenFOAM's operators composed like
        //  incompressibleFluid's sources are evaluated on the host (UEqn,
        //  A, H, HbyA, phiHbyA, the pressure matrix, OpenFOAM's own solve
        //  and corrector 1's phi and U) and compared with the GPU's
        void debugCompareStep1(int pEqnId);

        autoPtr<volScalarField> dbgP_;
        autoPtr<surfaceScalarField> dbgPhi_;
        autoPtr<volVectorField> dbgU_;

        void debugCompareSurface
        (
            const word& gpuName,
            const surfaceScalarField& ref
        );

        //- Largest difference of an engine field from a host field,
        //  relative to the host field's largest magnitude
        template<class Type>
        void debugCompare
        (
            const word& gpuName,
            const VolField<Type>& ref
        );


public:

    explicit incompressibleFluidSolver(Session& session)
    :
        session_(session),
        engine_(session.engine()),
        runTime_(session.runTime()),
        mesh_(session.mesh()),
        nu_("nu", dimKinematicViscosity, 0)
    {
        const dictionary& pimple = mesh_.solution().dict().subDict("PIMPLE");
        nCorrPiso_ = pimple.lookupOrDefault<label>("nCorrectors", 1);
        nCorrNonOrth_ =
            pimple.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0);
        momentumPredictor_ =
            pimple.lookupOrDefault<bool>("momentumPredictor", true);
        if (pimple.lookupOrDefault<label>("nOuterCorrectors", 1) != 1)
        {
            unsupported("nOuterCorrectors other than 1");
        }
        if (pimple.lookupOrDefault<bool>("consistent", false))
        {
            unsupported("PIMPLE consistent (SIMPLEC)");
        }

        // Reproduce the OpenFOAM 13 package binary's dev2(T(grad(U)))
        // (FieldOp::dev2TransposeCompat) instead of the source's
        emulatePackageTranspose_ =
            mesh_.solution().dict().subOrEmptyDict("GPU")
           .lookupOrDefault<bool>("emulatePackageTranspose", false);
        if (emulatePackageTranspose_)
        {
            Info<< "GPU: emulating the OpenFOAM package's in-place T() in "
                << "the viscous stress correction" << endl;
        }

        const dictionary& cd = runTime_.controlDict();
        maxCo_ = cd.lookupOrDefault<scalar>("maxCo", vGreat);
        maxDeltaT_ =
            cd.found("maxDeltaT") ? cd.lookup<scalar>("maxDeltaT") : vGreat;

        // Model files this port does not handle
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

        // Laminar Stokes with constant viscosity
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

            IOdictionary physical
            (
                IOobject
                (
                    "physicalProperties", runTime_.constant(), mesh_,
                    IOobject::MUST_READ, IOobject::NO_WRITE, false
                )
            );
            const word vm =
                physical.lookupOrDefault<word>("viscosityModel", "constant");
            if (vm != "constant")
            {
                unsupported("viscosityModel " + vm);
            }
            nu_ = dimensionedScalar("nu", dimKinematicViscosity, physical);
        }

        const volScalarField& p = mesh_.lookupObject<volScalarField>("p");
        const volVectorField& U = mesh_.lookupObject<volVectorField>("U");

        forAll(p.boundaryField(), patchi)
        {
            if (isA<fixedFluxPressureFvPatchScalarField>(p.boundaryField()[patchi]))
            {
                unsupported("fixedFluxPressure (constrainPressure)");
            }
        }
        if
        (
            mesh_.solution().relaxField("p")
         || mesh_.solution().relaxField("pFinal")
        )
        {
            unsupported("field relaxation of p");
        }

        // Pressure reference (pressureReference(p, pimple.dict()))
        {
            const pressureReference ref(p, pimple);
            needReference_ = p.needReference();
            refCell_ = ref.refCell();
            refValue_ = ref.refValue();
        }

        // U's boundary conditions: assignable() (field assignment,
        // constrainHbyA) and fixesValue() (adjustPhi)
        forAll(U.boundaryField(), patchi)
        {
            const fvPatchVectorField& Up = U.boundaryField()[patchi];
            assignable_.push_back(Up.assignable() ? 1 : 0);
            notAssignable_.push_back(Up.assignable() ? 0 : 1);
            fixedForAdjust_.push_back
            (
                Up.fixesValue() && !isA<inletOutletFvPatchVectorField>(Up)
              ? 1 : 0
            );
        }
    }

    word name() const override
    {
        return "incompressibleFluid";
    }

    void initialize() override
    {
        const volVectorField& U = mesh_.lookupObject<volVectorField>("U");
        U_ = engine_.findField("U");
        p_ = engine_.findField("p");
        if (U_ < 0 || p_ < 0)
        {
            throw gpufv::Error
            (
                gpufv::ErrorCode::notFound,
                "incompressibleFluid: fields U and p are required"
            );
        }
        phi_ = session_.ensureFlux("U");
        const surfaceScalarField& phi =
            mesh_.lookupObject<surfaceScalarField>("phi");

        mesh_.schemes().setFluxRequired("p");
        uploadSchemes(engine_, mesh_);
        uploadSolvers(engine_, mesh_);
        engine_.setFluxRequired("p");

        // Old-time fields of U and phi (ddt, ddtCorr)
        {
            const volVectorField U0("U_0", U);
            U0_ = engine_.addField(fieldUpload(U0).view());
            engine_.setOldTime(U_, U0_);
            const surfaceScalarField phi0("phi_0", phi);
            phi0_ = engine_.addField(fieldUpload(phi0).view());
            engine_.setOldTime(phi_, phi0_);
        }

        // nuEff of Stokes: the uniform laminar viscosity, and
        // -interpolate(nuEff) for divDevTauCorr
        {
            const volScalarField nuEff
            (
                IOobject("nuEff", runTime_.name(), mesh_),
                mesh_,
                nu_
            );
            engine_.addField(fieldUpload(nuEff).view());
            fvc(gpufv::Fvc::interpolate, "interpolate(nuEff)", "nuEff");
            op(gpufv::FieldOp::negate, "-interpolate(nuEff)", "interpolate(nuEff)");
        }

        // incompressibleFluid's constructor: correctCoNum (transient)
        correctCoNum();
    }

    //- fluidSolver::maxDeltaT
    scalar maxDeltaT() const override
    {
        scalar deltaT = maxDeltaT_;
        if (maxCo_ < vGreat && CoNum_ > small)
        {
            deltaT = min(deltaT, maxCo_/CoNum_*runTime_.deltaTValue());
        }
        return deltaT;
    }

    void preSolve() override
    {
        correctCoNum();
    }

    void prePredictor() override
    {
        // First access after the time increment: store the old-time values
        // (GeometricField::storeOldTimes) and pass the time step
        if (runTime_.timeIndex() != oldTimeIndex_)
        {
            oldTimeIndex_ = runTime_.timeIndex();
            engine_.assignValues(U0_, U_, true, nullptr);
            engine_.assignValues(phi0_, phi_, true, nullptr);
            engine_.setDeltaT(runTime_.deltaTValue(), runTime_.deltaT0Value());
        }
    }

    void momentumPredictor() override;

    void pressureCorrector() override
    {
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
            {"cumulative_continuity_error", cumulativeContErr_}
        };
    }
};


void incompressibleFluidSolver::momentumPredictor()
{
    using gpufv::Fvc;
    using gpufv::Fvm;
    using gpufv::FieldOp;

    mark(stepMark_);

    // fvm::ddt(U) + fvm::div(phi, U)
    UEqn_ = fvm(Fvm::ddt, "U");
    {
        const int div = fvm(Fvm::div, "U", nullptr, "phi");
        engine_.matrixAdd(UEqn_, div);
        engine_.destroyMatrix(div);
    }
    mark("U: ddt + div");

    // + divDevSigma(U)
    {
        fvc(Fvc::grad, "grad(U)", "U");
        mark("U: grad(U)");
        op
        (
            emulatePackageTranspose_
          ? FieldOp::dev2TransposeCompat
          : FieldOp::dev2Transpose,
            "dev2(T(grad(U)))",
            "grad(U)"
        );
        mark("U: dev2(T())");
        op(FieldOp::dotInterpolate, "dotInterpolate(Sf,dev2(T(grad(U))))",
            "dev2(T(grad(U)))");
        mark("U: dotInterpolate");
        op(FieldOp::multiply, "devTauCorrFlux", "-interpolate(nuEff)",
            "dotInterpolate(Sf,dev2(T(grad(U))))");
        fvc(Fvc::div, "div(devTauCorrFlux)", "devTauCorrFlux");
        mark("U: multiply, div");

        // divc(flux, U) = Su(div(flux), U); then - laplacian(nuEff_f, U)
        const int sigma = fvm(Fvm::Su, "U", "div(devTauCorrFlux)");
        const int lap = fvm(Fvm::laplacian, "U", "interpolate(nuEff)");
        mark("U: Su, laplacian");
        engine_.matrixSubtract(sigma, lap);
        engine_.destroyMatrix(lap);
        engine_.matrixAdd(UEqn_, sigma);
        engine_.destroyMatrix(sigma);
    }
    mark("U: divDevSigma");

    const scalar alpha = equationRelaxationFactor("U");
    if (alpha > 0)
    {
        engine_.matrixRelax(UEqn_, alpha);
    }

    if (momentumPredictor_)
    {
        // solve(UEqn == -fvc::grad(p)): a copy with source -= V*grad(p)
        fvc(Fvc::grad, "grad(p)", "p");
        const int eqn = engine_.copyMatrix(UEqn_);
        engine_.matrixAddSource(eqn, "grad(p)", 1);
        mark("U: relax, grad(p), copy");
        const gpufv::SolveResult r = engine_.solve(eqn, "UFinal");
        engine_.destroyMatrix(eqn);
        mark("U: solve");
        printSolverPerformance(Info, r);
    }
}


void incompressibleFluidSolver::correctPressure(const bool finalPiso)
{
    using gpufv::Fvc;
    using gpufv::Fvm;
    using gpufv::FieldOp;
    using gpufv::MatrixField;

    // rAU = 1/UEqn.A(); HbyA = constrainHbyA(rAU*UEqn.H(), U, p)
    engine_.matrixField(UEqn_, MatrixField::A, "A(U)");
    op(FieldOp::reciprocal, "rAU", "A(U)");
    engine_.matrixField(UEqn_, MatrixField::H, "H(U)");
    op(FieldOp::multiply, "HbyA", "rAU", "H(U)");
    engine_.assignValues
    (
        engine_.findField("HbyA"), U_, false, notAssignable_.data()
    );
    mark("p: A, H, HbyA");

    // phiHbyA = fvc::flux(HbyA) + fvc::interpolate(rAU)*fvc::ddtCorr(U, phi)
    fvc(Fvc::flux, "flux(HbyA)", "HbyA");
    fvc(Fvc::ddtCorr, "ddtCorr(U,phi)", "U", "phi");
    fvc(Fvc::interpolate, "interpolate(rAU)", "rAU");
    op(FieldOp::multiply, "rAUf*ddtCorr", "interpolate(rAU)", "ddtCorr(U,phi)");
    const int phiHbyA =
        op(FieldOp::add, "phiHbyA", "flux(HbyA)", "rAUf*ddtCorr");
    mark("p: phiHbyA");

    if (needReference_)
    {
        engine_.adjustPhi(phiHbyA, fixedForAdjust_.data());
    }

    // Non-orthogonal pressure corrector loop
    for (label nonOrth = 0; nonOrth <= nCorrNonOrth_; nonOrth++)
    {
        const bool finalNonOrth = nonOrth == nCorrNonOrth_;

        // laplacian(rAU, p) == div(phiHbyA)
        const int pEqn = fvm(Fvm::laplacian, "p", "rAU");
        fvc(Fvc::div, "div(phiHbyA)", "phiHbyA");
        engine_.matrixAddSource(pEqn, "div(phiHbyA)", -1);
        engine_.matrixSetReference(pEqn, refCell_, refValue_);
        mark("p: pEqn assembly");
        if
        (
            std::getenv("GPUFV_DEBUG_STEP1")
         && runTime_.timeIndex() == 1
         && !momentumPredictor_
        )
        {
            static bool done = false;
            if (!done)
            {
                done = true;
                debugCompareStep1(pEqn);
            }
        }

        const gpufv::SolveResult r =
            engine_.solve(pEqn, finalPiso && finalNonOrth ? "pFinal" : "p");
        mark("p: solve");
        printSolverPerformance(Info, r);

        if (finalNonOrth)
        {
            // phi = phiHbyA - pEqn.flux()
            engine_.matrixField(pEqn, MatrixField::flux, "pEqn.flux()");
            op(FieldOp::subtract, "phi", "phiHbyA", "pEqn.flux()");
        }
        engine_.destroyMatrix(pEqn);
        mark("p: phi");
    }

    // fluidSolver::continuityErrors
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
    }
    mark("p: continuity errors");

    // U = HbyA - rAU*fvc::grad(p); U.correctBoundaryConditions()
    fvc(Fvc::grad, "grad(p)", "p");
    op(FieldOp::subtractMultiply, "U.new", "HbyA", "rAU", "grad(p)");
    engine_.assignValues
    (
        U_, engine_.findField("U.new"), true, assignable_.data()
    );
    engine_.evaluateBoundaries(U_);
    mark("p: U correction");

    if (dbgP_.valid())
    {
        debugCompare("p", dbgP_());
        debugCompareSurface("phi", dbgPhi_());
        debugCompare("U", dbgU_());
        debugCompare("U.new", dbgU_());
        dbgP_.clear();
        dbgPhi_.clear();
        dbgU_.clear();
    }
}

template<class Type>
void incompressibleFluidSolver::debugCompare
(
    const word& gpuName,
    const VolField<Type>& ref
)
{
    const label n = mesh_.nCells();
    const int nc = pTraits<Type>::nComponents;
    std::vector<scalar> g(std::size_t(nc)*n);
    gpufv::FieldOutView out;
    out.internal = g.data();
    engine_.downloadField(engine_.findField(gpuName.c_str()), out);
    scalar maxRef = 0, maxDiff = 0;
    label at = -1;
    forAll(ref, c)
    {
        for (int k = 0; k < nc; k++)
        {
            const scalar r = component(ref[c], k);
            maxRef = max(maxRef, mag(r));
            const scalar d = mag(r - g[std::size_t(nc)*c + k]);
            if (d > maxDiff)
            {
                maxDiff = d;
                at = c;
            }
        }
    }
    Info<< "DEBUG step 1: " << gpuName << " max|ref| " << maxRef
        << " max|diff| " << maxDiff << " rel " << maxDiff/max(maxRef, vSmall)
        << " (cell " << at << ")" << endl;
}


void incompressibleFluidSolver::debugCompareStep1(const int pEqnId)
{
    volVectorField& U = mesh_.lookupObjectRef<volVectorField>("U");
    const surfaceScalarField& phi = mesh_.lookupObject<surfaceScalarField>("phi");
    const volScalarField nuEff
    (
        IOobject("nuEffHost", runTime_.name(), mesh_), mesh_, nu_
    );
    const surfaceScalarField nuf(fvc::interpolate(nuEff));

    fvVectorMatrix UEqn
    (
        fvm::ddt(U) + fvm::div(phi, U)
      + (
            fvm::divc
            (
               -nuf*fvc::dotInterpolate(mesh_.Sf(), dev2(T(fvc::grad(U)))),
                U
            )
          - fvm::laplacian(nuf, U)
        )
    );
    const volScalarField A(UEqn.A());
    const volVectorField H(UEqn.H());
    const volScalarField rAU(1.0/A);
    debugCompare("A(U)", A);
    debugCompare("H(U)", H);
    debugCompare("rAU", rAU);
    debugCompare("dev2(T(grad(U)))", volTensorField(dev2(T(fvc::grad(U)))));

    const volScalarField& p = mesh_.lookupObject<volScalarField>("p");
    volVectorField HbyA(constrainHbyA(rAU*H, U, p));
    debugCompare("HbyA", HbyA);
    const surfaceScalarField fluxH(fvc::flux(HbyA));
    const surfaceScalarField ddtC(fvc::ddtCorr(U, phi));
    surfaceScalarField phiHbyA
    (
        "phiHbyA", fluxH + fvc::interpolate(rAU)*ddtC
    );
    debugCompareSurface("flux(HbyA)", fluxH);
    debugCompareSurface("ddtCorr(U,phi)", ddtC);
    debugCompareSurface("phiHbyA", phiHbyA);
    debugCompare("div(phiHbyA)", volScalarField(fvc::div(phiHbyA)));

    // The pressure equation
    volScalarField& pr = mesh_.lookupObjectRef<volScalarField>("p");
    fvScalarMatrix pEqn(fvm::laplacian(rAU, pr) == fvc::div(phiHbyA));
    const pressureReference ref
    (
        pr, mesh_.solution().dict().subDict("PIMPLE")
    );
    pEqn.setReference(ref.refCell(), ref.refValue());
    Info<< "DEBUG step 1: host refCell " << ref.refCell() << " needReference "
        << pr.needReference() << endl;

    const label nC = mesh_.nCells();
    const label nI = mesh_.nInternalFaces();
    std::vector<scalar> d(nC), u(nI), s(nC);
    gpufv::MatrixOutView mo;
    mo.diag = d.data();
    mo.upper = u.data();
    mo.source = s.data();
    engine_.downloadMatrix(pEqnId, mo);
    auto cmp = [&](const char* what, const scalarField& ref, const std::vector<scalar>& g)
    {
        scalar mr = 0, md = 0;
        label at = -1;
        forAll(ref, i)
        {
            mr = max(mr, mag(ref[i]));
            if (mag(ref[i] - g[i]) > md)
            {
                md = mag(ref[i] - g[i]);
                at = i;
            }
        }
        Info<< "DEBUG step 1: pEqn " << what << " max|ref| " << mr
            << " max|diff| " << md << " at " << at;
        if (at >= 0)
        {
            Info<< " (host " << ref[at] << " gpu " << g[at] << ")";
        }
        Info<< endl;
    };
    cmp("diag", pEqn.diag(), d);
    cmp("upper", pEqn.upper(), u);
    cmp("source", pEqn.source(), s);

    // OpenFOAM's corrector 1 on the host, compared after the GPU's
    pEqn.solve();
    dbgP_.reset(new volScalarField("pHost", pr));
    dbgPhi_.reset(new surfaceScalarField("phiHost", phiHbyA - pEqn.flux()));
    dbgU_.reset(new volVectorField("UHost", HbyA - rAU*fvc::grad(pr)));
}


void incompressibleFluidSolver::debugCompareSurface
(
    const word& gpuName,
    const surfaceScalarField& ref
)
{
    const label n = mesh_.nInternalFaces();
    std::vector<scalar> g(n);
    gpufv::FieldOutView out;
    out.internal = g.data();
    engine_.downloadField(engine_.findField(gpuName.c_str()), out);
    scalar maxRef = 0, maxDiff = 0;
    label at = -1;
    forAll(ref, f)
    {
        maxRef = max(maxRef, mag(ref[f]));
        if (mag(ref[f] - g[f]) > maxDiff)
        {
            maxDiff = mag(ref[f] - g[f]);
            at = f;
        }
    }
    scalar maxB = 0;
    forAll(ref.boundaryField(), patchi)
    {
        maxB = max(maxB, gMax(mag(ref.boundaryField()[patchi])));
    }
    Info<< "DEBUG step 1: " << gpuName << " max|ref| " << maxRef
        << " max|diff| " << maxDiff << " rel " << maxDiff/max(maxRef, vSmall)
        << " (face " << at << "), host max|boundary| " << maxB << endl;
}

} // namespace


autoPtr<solverModule> newIncompressibleFluid(Session& session)
{
    return autoPtr<solverModule>(new incompressibleFluidSolver(session));
}

} // namespace gpuFV
} // namespace Foam
