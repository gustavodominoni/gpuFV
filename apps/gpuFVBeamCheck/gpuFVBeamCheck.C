/*---------------------------------------------------------------------------*\
    gpuFV

Application
    gpuFVBeamCheck

Description
    Checks the engine's beamWeldFoam physics against the fields an
    unmodified beamWeldFoam run wrote (binary, so exact), for each selected
    time t whose previous time directory is the start of the same step:
    - sourceTerm (heatSource.C) from alpha.phase1 at t (beamWeldFoam
      computes it after the alpha step, from the alpha it writes) and the
      exact time value (uniform/time);
    - updateProperties' cp, kappa, TSolidus, TLiquidus, LatentHeat, beta
      and rhok from alpha at t and epsilon1 and Temperature at the previous
      time;
    - thermophysicalPredictor (TEqnConst, the epsilon-corrector loop,
      gradT) from the fields at the step's start (previous time: T, epsilon1,
      U, phi, rho) and those written at t that the step computes before it
      (alpha, rho, alphaPhi, cp, kappa, sourceTerm, TSolidus, TLiquidus,
      LatentHeat): Temperature, epsilon1, TRHS, Qv, ViscousDissipation and
      gradT against the written ones. The case's Temperature solver is
      replaced by PBiCGStab DILU 1e-12 (the reference runs use gpuFV's dump
      solver).

    Environment: GPUFV_PROPERTIES_STATE=written reads the previous time's
    epsilon1; by default epsilon1 is the constructor's (from Temperature
    and alpha), as in the first step after a (re)start.
    GPUFV_BEAMCHECK_VERBOSE=1 prints the first differing cells.

Usage
    gpuFVBeamCheck -case <case> -time <t>     (tests/run_beam_check.sh)

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "fvm.H"
#include "fvc.H"
#include "timeSelector.H"
#include "IFstream.H"
#include "IStringStream.H"
#include "IOdictionary.H"

#include <utility>
#include "mathematicalConstants.H"

#include "gpufv/Engine.hpp"

#include "meshAdapter.H"
#include "fieldAdapter.H"
#include "schemesAdapter.H"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace Foam;

namespace
{

int op
(
    gpufv::Engine& e, gpufv::FieldOp o, const char* r, const char* a,
    const char* b = nullptr, scalar s = 1
)
{
    gpufv::FieldOpCall c;
    c.op = o;
    c.result = r;
    c.a = a;
    c.b = b;
    c.s = s;
    return e.fieldOp(c);
}


//- Compare an engine field's internal values with a written field
label compare(gpufv::Engine& e, const char* gpuName, const volScalarField& ref)
{
    std::vector<scalar> g(ref.size());
    gpufv::FieldOutView out;
    out.internal = g.data();
    e.downloadField(e.findField(gpuName), out);
    label nDiffer = 0;
    scalar maxRef = 0, maxDiff = 0;
    forAll(ref, celli)
    {
        maxRef = max(maxRef, mag(ref[celli]));
        if (ref[celli] != g[celli])
        {
            if (nDiffer < 3 && std::getenv("GPUFV_BEAMCHECK_VERBOSE"))
            {
                char buf[160];
                std::snprintf
                (
                    buf, sizeof(buf), "    cell %d: written %.17g gpu %.17g",
                    int(celli), ref[celli], g[celli]
                );
                Info<< buf << endl;
            }
            nDiffer++;
            maxDiff = max(maxDiff, mag(ref[celli] - g[celli]));
        }
    }
    Info<< "  " << ref.name() << ": " << nDiffer << " of " << ref.size()
        << " cells differ, max|diff| " << maxDiff << " (rel "
        << maxDiff/max(maxRef, vSmall) << ")" << endl;
    return nDiffer ? 1 : 0;
}


//- updateProperties' fields that a written step can reproduce: those of
//  alpha (after the alpha step, i.e. as written at the step's end) and of
//  epsilon1 and Temperature at the step's start (the previous time
//  directory), evaluated with the engine's field algebra in
//  updateProperties.C's operation order
label checkProperties
(
    Time& runTime,
    const fvMesh& mesh,
    gpufv::Engine& e,
    const instant& now
)
{
    using gpufv::FieldOp;

    // The previous time directory
    const instantList times = runTime.times();
    label prev = -1;
    forAll(times, i)
    {
        if (times[i].value() < now.value() && times[i].name() != "constant")
        {
            prev = i;
        }
    }
    if (prev < 0)
    {
        Info<< "  (no previous time: properties not checked)" << endl;
        return 0;
    }
    // GPUFV_PROPERTIES_STATE=end: epsilon1 and Temperature as written at
    // the step's end instead of its start
    const char* stateEnv = std::getenv("GPUFV_PROPERTIES_STATE");
    const word t0 =
        stateEnv && word(stateEnv) == "end" ? now.name() : times[prev].name();
    Info<< "updateProperties: alpha at " << now.name() << ", epsilon1 and"
        << " Temperature at " << t0 << endl;

    auto upload = [&](const word& file, const word& time, const char* as)
    {
        const volScalarField f
        (
            IOobject(file, time, mesh, IOobject::MUST_READ),
            mesh
        );
        const volScalarField g(as, f);
        if (e.findField(as) < 0)
        {
            e.addField(gpuFV::fieldUpload(g).view());
        }
        else
        {
            const volScalarField tmp(word(as) + ".in", f);
            const int id = e.findField((word(as) + ".in").c_str());
            const int src =
                id < 0 ? e.addField(gpuFV::fieldUpload(tmp).view()) : id;
            e.assignField(e.findField(as), src);
        }
    };
    upload("Temperature", t0, "T");
    const bool restartEps = !(stateEnv && word(stateEnv) == "written");

    auto readPhase = [&](const word& phase)
    {
        return IOdictionary
        (
            IOobject
            (
                "physicalProperties." + phase, runTime.constant(), mesh,
                IOobject::MUST_READ, IOobject::NO_WRITE, false
            )
        );
    };
    const IOdictionary d1(readPhase("phase1"));
    const IOdictionary d2(readPhase("phase2"));
    auto prop = [](const dictionary& d, const word& key)
    {
        return d.lookup<scalar>(key);
    };
    auto propOr = [](const dictionary& d, const word& key, const word& def)
    {
        return d.lookupOrDefault<scalar>(key, d.lookup<scalar>(def));
    };

    // alpha2 = 1 - alpha1
    op(e, FieldOp::oneMinus, "a2", "alpha.phase1");
    const char* a1 = "alpha.phase1";

    // x = A1*v1 + A2*v2
    auto mixOf = [&]
    (
        const char* r, const char* A1, const char* A2,
        const scalar v1, const scalar v2
    )
    {
        op(e, FieldOp::scale, "mix.1", A1, nullptr, v1);
        op(e, FieldOp::scale, "mix.2", A2, nullptr, v2);
        op(e, FieldOp::add, r, "mix.1", "mix.2");
    };
    auto mix = [&](const char* r, const scalar v1, const scalar v2)
    {
        mixOf(r, a1, "a2", v1, v2);
    };

    if (restartEps)
    {
        // The constructor (beamWeldFoam.C) replaces the read epsilon1:
        // max(min((T - TSolidus)/(TLiquidus - TSolidus), 1), 0) with the
        // solidus and liquidus of the starting alpha
        upload("alpha.phase1", t0, "alpha0");
        op(e, FieldOp::oneMinus, "a2.0", "alpha0");
        mixOf("Ts0", "alpha0", "a2.0", prop(d1, "Tsolidus"), prop(d2, "Tsolidus"));
        mixOf("Tl0", "alpha0", "a2.0", prop(d1, "Tliquidus"), prop(d2, "Tliquidus"));
        op(e, FieldOp::subtract, "eps.num", "T", "Ts0");
        op(e, FieldOp::subtract, "eps.den", "Tl0", "Ts0");
        op(e, FieldOp::divide, "eps.q", "eps.num", "eps.den");
        op(e, FieldOp::clamp01, "eps", "eps.q");
        Info<< "  epsilon1: the constructor's, from Temperature and alpha at "
            << t0 << endl;
    }
    else
    {
        upload("epsilon1", t0, "eps");
    }

    // cp = eps*(a1 cp1 + a2 cp2) + (1 - eps)*(a1 cp1s + a2 cp2s), and kappa
    auto blend = [&]
    (
        const char* r,
        const scalar l1, const scalar l2, const scalar s1, const scalar s2
    )
    {
        mix("blend.l", l1, l2);
        op(e, FieldOp::multiply, "blend.el", "eps", "blend.l");
        op(e, FieldOp::oneMinus, "blend.1-eps", "eps");
        mix("blend.s", s1, s2);
        op(e, FieldOp::multiply, "blend.es", "blend.1-eps", "blend.s");
        op(e, FieldOp::add, r, "blend.el", "blend.es");
    };

    blend
    (
        "cp.gpu", prop(d1, "cp"), prop(d2, "cp"),
        propOr(d1, "cpsolid", "cp"), propOr(d2, "cpsolid", "cp")
    );
    blend
    (
        "kappa.gpu", prop(d1, "kappa"), prop(d2, "kappa"),
        propOr(d1, "kappasolid", "kappa"), propOr(d2, "kappasolid", "kappa")
    );
    mix("TSolidus.gpu", prop(d1, "Tsolidus"), prop(d2, "Tsolidus"));
    mix("TLiquidus.gpu", prop(d1, "Tliquidus"), prop(d2, "Tliquidus"));
    mix("LatentHeat.gpu", prop(d1, "LatentHeat"), prop(d2, "LatentHeat"));
    mix("beta.gpu", prop(d1, "beta"), prop(d2, "beta"));

    // rhok = 1.0 - max(epsilon1*beta*(T - TSolidus), 0)
    op(e, FieldOp::multiply, "rhok.eb", "eps", "beta.gpu");
    op(e, FieldOp::subtract, "rhok.dT", "T", "TSolidus.gpu");
    op(e, FieldOp::multiply, "rhok.x", "rhok.eb", "rhok.dT");
    op(e, FieldOp::maxZero, "rhok.m", "rhok.x");
    op(e, FieldOp::oneMinus, "rhok.gpu", "rhok.m");

    // Bitwise. cp, kappa and rhok need the previous time directory to be
    // the step's start (tests/run_beam_check.sh builds such a case)
    label failures = 0;
    for
    (
        const auto& p :
        {
            std::pair<const char*, const char*>{"TSolidus.gpu", "TSolidus"},
            {"TLiquidus.gpu", "TLiquidus"}, {"LatentHeat.gpu", "LatentHeat"},
            {"beta.gpu", "beta"}, {"cp.gpu", "cp"}, {"kappa.gpu", "kappa"},
            {"rhok.gpu", "rhok"}
        }
    )
    {
        const volScalarField ref
        (
            IOobject(p.second, now.name(), mesh, IOobject::MUST_READ),
            mesh
        );
        failures += compare(e, p.first, ref);
    }
    return failures;
}


//- The time directory before now, or "" if none
word previousTime(const Time& runTime, const instant& now)
{
    const instantList times = runTime.times();
    word prev;
    forAll(times, i)
    {
        if (times[i].value() < now.value() && times[i].name() != "constant")
        {
            prev = times[i].name();
        }
    }
    return prev;
}


//- Upload a written field under the given name (once)
template<class FieldType>
int uploadNamed
(
    gpufv::Engine& e,
    const fvMesh& mesh,
    const word& file,
    const word& time,
    const word& as
)
{
    if (e.findField(as.c_str()) >= 0)
    {
        FatalErrorInFunction
            << "field " << as << " uploaded twice" << exit(FatalError);
    }
    const FieldType f(IOobject(file, time, mesh, IOobject::MUST_READ), mesh);
    const FieldType g(as, f);
    return e.addField(gpuFV::fieldUpload(g).view());
}


int fvcOp
(
    gpufv::Engine& e, gpufv::Fvc o, const char* r, const char* f,
    const char* flux = nullptr, const char* coeff = nullptr,
    const char* scheme = nullptr
)
{
    gpufv::FvcCall c;
    c.op = o;
    c.result = r;
    c.field = f;
    c.flux = flux;
    c.coeff = coeff;
    c.scheme = scheme;
    return e.fvc(c);
}


int fvmOp
(
    gpufv::Engine& e, gpufv::Fvm o, const char* f,
    const char* coeff = nullptr, const char* flux = nullptr,
    const char* scheme = nullptr
)
{
    gpufv::FvmCall c;
    c.op = o;
    c.field = f;
    c.coeff = coeff;
    c.flux = flux;
    c.scheme = scheme;
    return e.fvm(c);
}


//- Compare the internal values of an engine field with a written field;
//  fails if max|diff| > tol*max|written|
template<class Type>
label compareTol
(
    gpufv::Engine& e,
    const fvMesh& mesh,
    const char* gpuName,
    const word& file,
    const word& time,
    const scalar tol
)
{
    const VolField<Type> ref
    (
        IOobject(file, time, mesh, IOobject::MUST_READ),
        mesh
    );
    const label nc = pTraits<Type>::nComponents;
    const std::vector<double> g =
        gpuFV::downloadFlat(e, e.findField(gpuName), mesh, nc, false);
    const std::vector<double> r = gpuFV::flatValues(ref);
    const label n = nc*mesh.nCells();
    label nDiffer = 0;
    scalar maxRef = 0, maxDiff = 0;
    for (label i = 0; i < n; i++)
    {
        maxRef = max(maxRef, mag(r[i]));
        if (r[i] != g[i])
        {
            nDiffer++;
            maxDiff = max(maxDiff, mag(r[i] - g[i]));
        }
    }
    const scalar rel = maxDiff/max(maxRef, vSmall);
    char buf[200];
    std::snprintf
    (
        buf, sizeof(buf),
        "  %s: %d of %d values differ, max|diff| %.3g (rel %.3g, tol %.0e)%s",
        file.c_str(), int(nDiffer), int(n), maxDiff, rel, tol,
        rel > tol ? "  FAIL" : ""
    );
    Info<< buf << endl;
    return rel > tol ? 1 : 0;
}


//- Compare one array of the engine's matrix with OpenFOAM's
label compareArray
(
    const char* what,
    const scalar* g,
    const scalarField& c
)
{
    label nDiffer = 0;
    scalar maxRef = 0, maxDiff = 0;
    forAll(c, i)
    {
        maxRef = max(maxRef, mag(c[i]));
        if (c[i] != g[i])
        {
            nDiffer++;
            maxDiff = max(maxDiff, mag(c[i] - g[i]));
        }
    }
    char buf[200];
    std::snprintf
    (
        buf, sizeof(buf), "    %s: %d of %d differ, max|diff| %.3g (rel %.3g)",
        what, int(nDiffer), int(c.size()), maxDiff,
        maxDiff/max(maxRef, vSmall)
    );
    Info<< buf << endl;
    return nDiffer;
}


//- The engine's matrix against an OpenFOAM fvScalarMatrix, array by array
label compareMatrix(gpufv::Engine& e, const int id, fvScalarMatrix& M)
{
    const fvMesh& mesh = M.psi().mesh();
    const label nCells = mesh.nCells();
    const label nFaces = mesh.nInternalFaces();
    std::vector<scalar> diag(nCells), lower(nFaces), upper(nFaces), source(nCells);
    const label nPatches = mesh.boundary().size();
    std::vector<std::vector<scalar>> ic(nPatches), bc(nPatches);
    std::vector<scalar*> icp(nPatches), bcp(nPatches);
    for (label p = 0; p < nPatches; p++)
    {
        ic[p].resize(mesh.boundary()[p].size());
        bc[p].resize(mesh.boundary()[p].size());
        icp[p] = ic[p].data();
        bcp[p] = bc[p].data();
    }
    gpufv::MatrixOutView out;
    out.diag = diag.data();
    out.lower = lower.data();
    out.upper = upper.data();
    out.source = source.data();
    out.internalCoeffs = icp.data();
    out.boundaryCoeffs = bcp.data();
    e.downloadMatrix(id, out);

    Info<< "  TEqn (iteration 1, relaxed) against OpenFOAM's (bitwise):" << endl;
    label nDiffer = 0;
    nDiffer += compareArray("diag", diag.data(), M.diag());
    nDiffer += compareArray("upper", upper.data(), M.upper());
    nDiffer += compareArray("lower", lower.data(), M.lower());
    // The source holds Qv, whose exp is CUDA's (within 1 ulp of glibc's,
    // H51): bounded, not bitwise
    {
        const label n = compareArray("source", source.data(), M.source());
        scalar maxRef = 0, maxDiff = 0;
        forAll(M.source(), i)
        {
            maxRef = max(maxRef, mag(M.source()[i]));
            maxDiff = max(maxDiff, mag(M.source()[i] - source[i]));
        }
        if (n && maxDiff > 1e-15*maxRef)
        {
            nDiffer += n;
        }
    }
    for (label p = 0; p < nPatches; p++)
    {
        const word& name = mesh.boundary()[p].name();
        nDiffer += compareArray
        (
            ("internalCoeffs " + name).c_str(), ic[p].data(),
            M.internalCoeffs()[p]
        );
        nDiffer += compareArray
        (
            ("boundaryCoeffs " + name).c_str(), bc[p].data(),
            M.boundaryCoeffs()[p]
        );
    }
    if (nDiffer)
    {
        Info<< "  TEqn: FAIL" << endl;
    }
    return nDiffer ? 1 : 0;
}


//- Constants of thermophysicalPredictor.C, combined on the host as
//  OpenFOAM evaluates the dimensioned products
struct ThermoConstants
{
    scalar rho1, rho2, Tvap, TvapLow, TSmooth, R, LM, A, K;
    scalar epsilonRel, epsilonTol;
    label minTCorr, maxTCorr;
};


//- thermophysicalPredictor.C on the CPU with OpenFOAM's operators, from the
//  same fields as the engine: the epsilon-corrector loop, updating T and
//  epsilon1 in place. Returns the first iteration's relaxed TEqn (oracle
//  for the engine's matrix) and the number of iterations. Dimension checks
//  are switched off: the constants are plain numbers.
autoPtr<fvScalarMatrix> openfoamThermal
(
    Time& runTime,
    const fvMesh& mesh,
    volScalarField& T,
    volScalarField& eps,
    const word& t0,
    const word& tn,
    const ThermoConstants& k,
    label& nIter
)
{
    dimensionSet::debug = 0;
    const scalar rho1 = k.rho1;
    const scalar rho2 = k.rho2;
    auto read = [&](const word& name, const word& time)
    {
        return volScalarField
        (
            IOobject(name, time, mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false),
            mesh
        );
    };
    const volScalarField rho(read("rho", tn));
    const volScalarField cp(read("cp", tn));
    const volScalarField kappa(read("kappa", tn));
    const volScalarField sourceTerm(read("sourceTerm", tn));
    const volScalarField VD(read("ViscousDissipation", tn));
    const volScalarField alpha1(read("alpha.phase1", tn));
    const surfaceScalarField phi
    (
        IOobject("phi", t0, mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false),
        mesh
    );
    const surfaceScalarField alphaPhi1
    (
        IOobject("alphaPhi.phase1", tn, mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false),
        mesh
    );
    const surfaceScalarField rhoPhi
    (
        "rhoPhi",
        alphaPhi1*dimensionedScalar(dimDensity, rho1)
      + (phi - alphaPhi1)*dimensionedScalar(dimDensity, rho2)
    );

    const volScalarField rhoCp(rho*cp);
    const surfaceScalarField rhophicp(fvc::interpolate(cp)*rhoPhi);
    const volScalarField magGradAlpha(mag(fvc::grad(alpha1)));

    const fvScalarMatrix TEqnConst
    (
        fvm::ddt(rhoCp, T)
      + fvm::div(rhophicp, T)
      - fvm::Sp(fvc::ddt(rhoCp) + fvc::div(rhophicp), T)
      - fvm::laplacian(kappa, T)
      - VD
     ==
        sourceTerm
    );

    const volScalarField TSolidus(read("TSolidus", tn));
    const volScalarField TLiquidus(read("TLiquidus", tn));
    const volScalarField LatentHeat(read("LatentHeat", tn));

    // rho with its old time (rho^n)
    volScalarField rhoF(read("rho", tn));
    {
        const volScalarField rho0(read("rho", t0));
        rhoF.oldTimeRef() == rho0;
    }

    const volScalarField deltaTm(max(TLiquidus - TSolidus, small));
    const volScalarField rhoByDeltaT(rhoF/runTime.deltaT());

    autoPtr<fvScalarMatrix> first;
    label iter = 0;
    scalar residual = 1;
    do
    {
        iter++;
        const scalarField epsPrev(eps.primitiveField());

        const volScalarField TRHS
        (
            LatentHeat*(fvc::ddt(rhoF, eps) + fvc::div(rhoPhi, eps))
        );
        const volScalarField evapRamp((T - k.TvapLow)/k.TSmooth);
        const volScalarField QvFull
        (
            k.A*exp(k.LM*((T - k.Tvap)/((k.R*T)*k.Tvap)))/sqrt(k.K*T)
        );
        const volScalarField Qv
        (
            min(max(evapRamp, scalar(0)), scalar(1))*QvFull
        );
        const volScalarField Tcorr((TLiquidus - TSolidus)*eps + TSolidus);

        tmp<fvScalarMatrix> src
        (
            new fvScalarMatrix(T, TEqnConst.dimensions())
        );
        fvScalarMatrix TEqn(TEqnConst == src - Qv*magGradAlpha - TRHS);

        const volScalarField phaseChange
        (
            max
            (
                pos(1 - eps)*pos(T - TSolidus),
                pos(eps)*pos(TLiquidus - T)
            )
        );
        const volScalarField latentCoeff
        (
            phaseChange*LatentHeat*rhoByDeltaT/deltaTm
        );
        TEqn += fvm::Sp(latentCoeff, T) - latentCoeff*Tcorr;

        const volScalarField dQvdT
        (
            max
            (
                Qv*(k.LM/(k.R*sqr(T)) - 0.5/T)
              + pos(evapRamp)*pos(1 - evapRamp)*QvFull/k.TSmooth,
                scalar(0)
            )
        );
        const volScalarField evapCoeff(dQvdT*magGradAlpha);
        TEqn += fvm::Sp(evapCoeff, T) - evapCoeff*T;

        TEqn.relax(0.99);
        if (iter == 1)
        {
            first.reset(new fvScalarMatrix(TEqn));
        }

        // GPUFV_CPU_T_TOLERANCE: this replica's tolerance (the case's 1e-12)
        const char* tolEnv = std::getenv("GPUFV_CPU_T_TOLERANCE");
        IStringStream is
        (
            "solver PBiCGStab; preconditioner DILU; tolerance "
          + string(tolEnv ? tolEnv : "1e-12") + "; relTol 0;"
        );
        const dictionary sd(is);
        Info<< "  OpenFOAM: ";
        TEqn.solve(sd);

        eps =
            max
            (
                min
                (
                    eps + k.epsilonRel*phaseChange*(T - Tcorr)/deltaTm,
                    scalar(1)
                ),
                scalar(0)
            );

        residual = gMax(mag(eps.primitiveField() - epsPrev)());
        residual =
            max
            (
                residual,
                gMax
                (
                    mag
                    (
                        min(max((T - TSolidus)/deltaTm, scalar(0)), scalar(1))
                      - eps
                    )().primitiveField()
                )
            );
    }
    while
    (
        (iter < k.minTCorr || residual > k.epsilonTol) && iter <= k.maxTCorr
    );

    nIter = iter;
    Info<< "  OpenFOAM: Correcting epsilon1: " << iter << " iterations,"
        << " max residual = " << residual << "; max T "
        << gMax(T.primitiveField()) << endl;
    return first;
}


//- thermophysicalPredictor.C of one step, from the step's start (previous
//  time directory t0) and the fields written at now that the step computes
//  before the energy equation
label checkThermal
(
    Time& runTime,
    const fvMesh& mesh,
    gpufv::Engine& e,
    const instant& now,
    const word& t0,
    const scalar deltaT
)
{
    using gpufv::Fvc;
    using gpufv::Fvm;
    using gpufv::FieldOp;
    using constant::mathematical::pi;

    Info<< "thermophysicalPredictor: from " << t0 << " to " << now.name()
        << endl;

    const word tn = now.name();

    // The step's start
    const int T = uploadNamed<volScalarField>(e, mesh, "Temperature", t0, "Temperature");
    const int T0 = uploadNamed<volScalarField>(e, mesh, "Temperature", t0, "Temperature_0");
    e.setOldTime(T, T0);
    const int eps = uploadNamed<volScalarField>(e, mesh, "epsilon1", t0, "epsilon1");
    const int eps0 = uploadNamed<volScalarField>(e, mesh, "epsilon1", t0, "epsilon1_0");
    e.setOldTime(eps, eps0);
    uploadNamed<surfaceScalarField>(e, mesh, "phi", t0, "phi");
    uploadNamed<volVectorField>(e, mesh, "U", t0, "U");

    // Computed by the step before the energy equation
    const int rho = uploadNamed<volScalarField>(e, mesh, "rho", tn, "rho");
    const int rho0 = uploadNamed<volScalarField>(e, mesh, "rho", t0, "rho_0");
    e.setOldTime(rho, rho0);
    uploadNamed<surfaceScalarField>(e, mesh, "alphaPhi.phase1", tn, "alphaPhi1");
    for (const char* f : {"cp", "kappa", "TSolidus", "TLiquidus", "LatentHeat"})
    {
        uploadNamed<volScalarField>(e, mesh, f, tn, f);
    }
    uploadNamed<volScalarField>(e, mesh, "sourceTerm", tn, "sourceTerm");

    e.setDeltaT(deltaT, deltaT);

    auto readDict = [&](const word& name)
    {
        return IOdictionary
        (
            IOobject
            (
                name, runTime.constant(), mesh,
                IOobject::MUST_READ, IOobject::NO_WRITE, false
            )
        );
    };
    const IOdictionary d1(readDict("physicalProperties.phase1"));
    const IOdictionary d2(readDict("physicalProperties.phase2"));
    const IOdictionary pp(readDict("phaseProperties"));
    const scalar rho1 = d1.lookup<scalar>("rho");
    const scalar rho2 = d2.lookup<scalar>("rho");
    const scalar nu1 = d1.lookup<scalar>("nu");
    const scalar nu2 = d2.lookup<scalar>("nu");
    const scalar Tvap = pp.lookup<scalar>("Tvap");
    const scalar Mm = pp.lookup<scalar>("Mm");
    const scalar LHV = pp.lookup<scalar>("LatentHeatVap");
    const scalar p0 = pp.lookup<scalar>("p0");
    const scalar R = 8.314;
    const scalar TSmooth = 50;

    const dictionary& melting = mesh.solution().subDict("MELTING");
    const label minTCorr = melting.lookup<label>("minTempCorrector");
    const label maxTCorr = melting.lookup<label>("maxTempCorrector");
    const scalar epsilonTol = melting.lookup<scalar>("epsilonTolerance");
    const scalar epsilonRel = melting.lookup<scalar>("epsilonRelaxation");

    // rhoPhi = alphaPhi1*rho1 + (phi - alphaPhi1)*rho2 (alpha step)
    op(e, FieldOp::subtract, "alphaPhi2", "phi", "alphaPhi1");
    op(e, FieldOp::scale, "alphaPhi1*rho1", "alphaPhi1", nullptr, rho1);
    op(e, FieldOp::scale, "alphaPhi2*rho2", "alphaPhi2", nullptr, rho2);
    op(e, FieldOp::add, "rhoPhi", "alphaPhi1*rho1", "alphaPhi2*rho2");

    // gradAlpha1 (prePredictor) and magGradAlpha
    fvcOp(e, Fvc::grad, "gradAlpha1", "alpha.phase1");
    op(e, FieldOp::mag, "magGradAlpha", "gradAlpha1");

    // rhoCp (old time = itself), rhophicp = interpolate(cp)*rhoPhi
    op(e, FieldOp::multiply, "rhoCp", "rho", "cp");
    fvcOp(e, Fvc::interpolate, "interpolate(cp)", "cp");
    op(e, FieldOp::multiply, "rhophicp", "interpolate(cp)", "rhoPhi");

    // mu = ((la*rho1)*nu1) + (((1 - la)*rho2)*nu2), la = min(max(alpha, 0), 1)
    op(e, FieldOp::clamp01, "limitedAlpha1", "alpha.phase1");
    op(e, FieldOp::scale, "mu.1a", "limitedAlpha1", nullptr, rho1);
    op(e, FieldOp::scale, "mu.1", "mu.1a", nullptr, nu1);
    op(e, FieldOp::oneMinus, "mu.2l", "limitedAlpha1");
    op(e, FieldOp::scale, "mu.2a", "mu.2l", nullptr, rho2);
    op(e, FieldOp::scale, "mu.2", "mu.2a", nullptr, nu2);
    op(e, FieldOp::add, "mu", "mu.1", "mu.2");

    // Viscous dissipation from U and phi at the step's start
    fvcOp(e, Fvc::grad, "gradU", "U");
    fvcOp(e, Fvc::div, "div(phi)", "phi");
    e.beamViscousDissipation("ViscousDissipation", "mu", "gradU", "div(phi)");

    // TEqnConst = ddt(rhoCp, T) + div(rhophicp, T)
    //   - Sp(ddt(rhoCp) + div(rhophicp), T) - laplacian(kappa, T) - VD
    //  == sourceTerm; fvc::ddt(rhoCp) is +0
    const int TEqnConst = fvmOp(e, Fvm::ddt, "Temperature", "rhoCp");
    {
        const int m = fvmOp
        (
            e, Fvm::div, "Temperature", nullptr, "rhophicp",
            "div((interpolate(cp)*rhoPhi),Temperature)"
        );
        e.matrixAdd(TEqnConst, m);
        e.destroyMatrix(m);
    }
    fvcOp(e, Fvc::div, "div(rhophicp)", "rhophicp");
    {
        const int m = fvmOp(e, Fvm::Sp, "Temperature", "div(rhophicp)");
        e.matrixSubtract(TEqnConst, m);
        e.destroyMatrix(m);
    }
    {
        const int m = fvmOp(e, Fvm::laplacian, "Temperature", "kappa");
        e.matrixSubtract(TEqnConst, m);
        e.destroyMatrix(m);
    }
    e.matrixAddSource(TEqnConst, "ViscousDissipation", -1);
    e.matrixAddSource(TEqnConst, "sourceTerm", -1);

    // OpenFOAM's epsilon-corrector loop from the same fields (oracle): its
    // first relaxed TEqn, and T and epsilon1 at the end
    runTime.setDeltaTNoAdjust(deltaT);
    auto readT0 = [&](const word& name)
    {
        return volScalarField
        (
            IOobject
            (
                name, t0, mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false
            ),
            mesh
        );
    };
    volScalarField Tcpu(readT0("Temperature"));
    volScalarField epsCpu(readT0("epsilon1"));
    ThermoConstants k;
    k.rho1 = rho1;
    k.rho2 = rho2;
    k.Tvap = Tvap;
    k.TvapLow = Tvap - (TSmooth/2.0);
    k.TSmooth = TSmooth;
    k.R = R;
    k.LM = LHV*Mm;
    k.A = ((0.82*LHV)*Mm)*p0;
    k.K = ((2.0*pi)*Mm)*R;
    k.epsilonRel = epsilonRel;
    k.epsilonTol = epsilonTol;
    k.minTCorr = minTCorr;
    k.maxTCorr = maxTCorr;
    label cpuIter = 0;
    autoPtr<fvScalarMatrix> cpuTEqn =
        openfoamThermal(runTime, mesh, Tcpu, epsCpu, t0, tn, k, cpuIter);
    {
        auto readTn = [&](const word& name)
        {
            return volScalarField
            (
                IOobject
                (
                    name, tn, mesh,
                    IOobject::MUST_READ, IOobject::NO_WRITE, false
                ),
                mesh
            );
        };
        Info<< "  OpenFOAM's loop against the written fields:" << endl;
        compareArray
        (
            "Temperature", Tcpu.primitiveField().cdata(),
            readTn("Temperature").primitiveField()
        );
        compareArray
        (
            "epsilon1", epsCpu.primitiveField().cdata(),
            readTn("epsilon1").primitiveField()
        );
    }

    gpufv::BeamThermoCall tc;
    tc.T = "Temperature";
    tc.epsilon = "epsilon1";
    tc.TSolidus = "TSolidus";
    tc.TLiquidus = "TLiquidus";
    tc.LatentHeat = "LatentHeat";
    tc.rho = "rho";
    tc.magGradAlpha = "magGradAlpha";
    tc.deltaT = deltaT;
    tc.TvapLow = Tvap - (TSmooth/2.0);
    tc.TSmooth = TSmooth;
    tc.Tvap = Tvap;
    tc.R = R;
    tc.LM = LHV*Mm;
    tc.A = ((0.82*LHV)*Mm)*p0;
    tc.K = ((2.0*pi)*Mm)*R;
    tc.small = small;

    gpufv::BeamEpsilonCall ec;
    ec.epsilon = "epsilon1";
    ec.T = "Temperature";
    ec.Tcorr = tc.Tcorr;
    ec.phaseChange = tc.phaseChange;
    ec.TSolidus = "TSolidus";
    ec.TLiquidus = "TLiquidus";
    ec.relax = epsilonRel;
    ec.small = small;

    label iter = 0;
    scalar residual = 1;
    label failures = 0;
    do
    {
        iter++;

        // TRHS = LatentHeat*(ddt(rho, epsilon1) + div(rhoPhi, epsilon1))
        fvcOp(e, Fvc::ddt, "ddt(rho,epsilon1)", "epsilon1", nullptr, "rho");
        fvcOp(e, Fvc::divFlux, "div(rhoPhi,epsilon1)", "epsilon1", "rhoPhi");
        op(e, FieldOp::add, "TRHS.sum", "ddt(rho,epsilon1)", "div(rhoPhi,epsilon1)");
        op(e, FieldOp::multiply, "TRHS", "LatentHeat", "TRHS.sum");

        e.beamThermoSources(tc);

        // TEqn = TEqnConst == (source - Qv*magGradAlpha - TRHS): the
        // right-hand side is one matrix, subtracted (H57)
        const int TEqn = e.copyMatrix(TEqnConst);
        {
            const int rhs = fvmOp(e, Fvm::Su, "Temperature", tc.sink);
            const int m = fvmOp(e, Fvm::Su, "Temperature", "TRHS");
            e.matrixAdd(rhs, m);
            e.destroyMatrix(m);
            e.matrixAdd(TEqn, rhs);
            e.destroyMatrix(rhs);
        }
        // + Sp(latentCoeff, T) - latentCoeff*Tcorr
        {
            const int m = fvmOp(e, Fvm::Sp, "Temperature", tc.lc);
            e.matrixAddSource(m, tc.lcTcorr, -1);
            e.matrixAdd(TEqn, m);
            e.destroyMatrix(m);
        }
        // + Sp(evapCoeff, T) - evapCoeff*T
        {
            const int m = fvmOp(e, Fvm::Sp, "Temperature", tc.ec);
            e.matrixAddSource(m, tc.ecT, -1);
            e.matrixAdd(TEqn, m);
            e.destroyMatrix(m);
        }
        e.matrixRelax(TEqn, 0.99);
        if (iter == 1)
        {
            failures += compareMatrix(e, TEqn, cpuTEqn());

            // OpenFOAM's normFactor uses gAverage(T), summed sequentially;
            // the engine's tree sum differs in the last bits and the
            // normFactor amplifies it (|A T - sumA avg| are differences of
            // numbers ~ the ddt diagonal times T): ~1e-7 relative here
            const gpufv::MatrixResidual r0 = e.matrixResidual(TEqn, 0);
            char buf[120];
            std::snprintf
            (
                buf, sizeof(buf),
                "  engine residual at the start: %.10g (normFactor %.10g)",
                r0.residual, r0.normFactor
            );
            Info<< buf << endl;
        }

        const gpufv::SolveResult sr = e.solve(TEqn, "TemperatureFinal");
        e.destroyMatrix(TEqn);
        for (int c = 0; c < sr.nComponents; c++)
        {
            const gpufv::SolverPerformance& p = sr.component[c];
            char buf[200];
            std::snprintf
            (
                buf, sizeof(buf),
                "  %s:  Solving for %s, Initial residual = %.10g, Final"
                " residual = %.10g, No Iterations %d",
                p.solverName, p.fieldName, p.initialResidual,
                p.finalResidual, p.nIterations
            );
            Info<< buf << endl;
        }

        residual = e.beamEpsilonUpdate(ec);
    }
    while ((iter < minTCorr || residual > epsilonTol) && iter <= maxTCorr);

    Info<< "  Correcting epsilon1: " << iter << " iterations, max residual = "
        << residual << endl;

    fvcOp(e, Fvc::grad, "gradT", "Temperature");

    {
        Info<< "  gpuFV against the OpenFOAM replica (same tolerances: the"
            << " difference is the linear solvers' paths):" << endl;
        const std::vector<double> gT =
            gpuFV::downloadFlat(e, T, mesh, 1, false);
        const std::vector<double> gE =
            gpuFV::downloadFlat(e, eps, mesh, 1, false);
        compareArray("Temperature", gT.data(), Tcpu.primitiveField());
        compareArray("epsilon1", gE.data(), epsCpu.primitiveField());

        // With both solvers converged far below round-off of the step
        // (GPUFV_T_TOLERANCE and GPUFV_CPU_T_TOLERANCE <= 1e-15) the two
        // must agree to round-off; at the case's tolerance only to the
        // solver noise (melting: ~5e-8)
        auto envTol = [](const char* name)
        {
            const char* v = std::getenv(name);
            return v ? std::strtod(v, nullptr) : 1e-12;
        };
        const bool tight =
            envTol("GPUFV_T_TOLERANCE") <= 1e-15
         && envTol("GPUFV_CPU_T_TOLERANCE") <= 1e-15;
        const scalar tTol = tight ? 1e-10 : 1e-7;
        scalar maxRef = 0, maxDiff = 0;
        forAll(Tcpu, i)
        {
            maxRef = max(maxRef, mag(Tcpu[i]));
            maxDiff = max(maxDiff, mag(Tcpu[i] - gT[i]));
        }
        if (maxDiff > tTol*maxRef)
        {
            Info<< "  Temperature against the replica above " << tTol
                << " relative: FAIL" << endl;
            failures++;
        }
    }
    if (iter != cpuIter)
    {
        Info<< "  epsilon-corrector iterations: gpuFV " << iter
            << ", OpenFOAM " << cpuIter << "  FAIL" << endl;
        failures++;
    }

    // Against the written fields: the engine's multicolour DILU-PBiCGStab
    // converges to the same tolerance along a different path (H64). In the
    // melting regime the latent linearisation makes the normFactor large,
    // and beamWeldFoam's own T moves by ~4e-8 relative when solved tighter,
    // so these bounds are the solver noise floor; the strict test is the
    // replica comparison above. Qv and TRHS amplify T differences
    // (exp(X(T)), the epsilon update).
    failures += compareTol<scalar>(e, mesh, "ViscousDissipation", "ViscousDissipation", tn, 1e-12);
    failures += compareTol<scalar>(e, mesh, "TRHS", "TRHS", tn, 1e-7);
    failures += compareTol<scalar>(e, mesh, "Qv", "Qv", tn, 1e-5);
    failures += compareTol<scalar>(e, mesh, "Temperature", "Temperature", tn, 2e-7);
    failures += compareTol<scalar>(e, mesh, "epsilon1", "epsilon1", tn, 1e-10);
    failures += compareTol<vector>(e, mesh, "gradT", "gradT", tn, 1e-6);
    return failures;
}

//- momentumPredictor.C's pointwise fields (and updateProperties.C's mask)
//  from the step's start: epsilon1 and Temperature (uploaded by
//  checkThermal as epsilon1_0 and Temperature_0), the previous step's
//  gradT and gradAlpha1 of the new alpha; DC, Marangoni and pVap against
//  the written ones
label checkMomentum
(
    Time& runTime,
    const fvMesh& mesh,
    gpufv::Engine& e,
    const instant& now,
    const word& t0
)
{
    using gpufv::Fvc;
    using constant::mathematical::pi;

    Info<< "momentumPredictor sources:" << endl;
    const word tn = now.name();

    uploadNamed<volVectorField>(e, mesh, "gradT", t0, "gradT_0");
    fvcOp(e, Fvc::averageVol, "average(epsilon1)", "epsilon1_0");

    const IOdictionary pp
    (
        IOobject
        (
            "phaseProperties", runTime.constant(), mesh,
            IOobject::MUST_READ, IOobject::NO_WRITE, false
        )
    );
    const scalar Tvap = pp.lookup<scalar>("Tvap");
    const scalar TSmooth = 50;

    gpufv::BeamMomentumCall c;
    c.epsilon = "epsilon1_0";
    c.epsilonAverage = "average(epsilon1)";
    c.gradAlpha = "gradAlpha1";
    c.gradT = "gradT_0";
    c.T = "Temperature_0";
    c.mask = "epsilon1mask";
    c.DC = "DC";
    c.magGradAlpha = "magGradAlpha.m";
    c.Marangoni = "Marangoni";
    c.pVap = "pVap";
    c.deltaN = 1e-8/Foam::pow(average(mesh.V()).value(), 1.0/3.0);
    c.dsigmadT = pp.lookup<scalar>("dsigmadT");
    c.TvapLow = Tvap - (TSmooth/2.0);
    c.TSmooth = TSmooth;
    c.Tvap = Tvap;
    c.R = 8.314;
    c.LM = pp.lookup<scalar>("LatentHeatVap")*pp.lookup<scalar>("Mm");
    c.p0 = pp.lookup<scalar>("p0");
    e.beamMomentumSources(c);

    label failures = 0;
    failures += compareTol<scalar>(e, mesh, "DC", "DC", tn, 0);
    failures += compareTol<vector>(e, mesh, "Marangoni", "Marangoni", tn, 1e-15);
    failures += compareTol<scalar>(e, mesh, "pVap", "pVap", tn, 1e-15);
    return failures;
}

} // namespace


int main(int argc, char *argv[])
{
    timeSelector::addOptions();
    #include "setRootCase.H"
    #include "createTime.H"
    instantList timeDirs = timeSelector::select0(runTime, args);
    #include "createMesh.H"

    std::unique_ptr<gpufv::Engine> engine = gpufv::Engine::create();
    {
        gpuFV::meshAdapter ma(mesh);
        engine->setMesh(ma.view());
    }
    const gpufv::ColumnsSummary cs = engine->buildColumns(gpufv::Axis::y, 1e-7);
    Info<< "Columns: " << cs.nColumns << ", cells in columns "
        << cs.nCellsInColumns << endl;

    gpuFV::uploadSchemes(*engine, mesh);
    {
        // GPUFV_T_TOLERANCE: the engine's Temperature tolerance (1e-12)
        const char* tolEnv = std::getenv("GPUFV_T_TOLERANCE");
        IStringStream is
        (
            "TemperatureFinal { solver PBiCGStab; preconditioner DILU;"
            " tolerance " + string(tolEnv ? tolEnv : "1e-12")
          + "; relTol 0; }"
        );
        const dictionary solvers(is);
        gpuFV::uploadSolvers(*engine, solvers);
    }

    // calcCellGeometry: yDim = max - min of the cell points' y
    volScalarField yDim
    (
        IOobject("yDim", runTime.name(), mesh),
        mesh,
        dimensionedScalar(dimLength, 0)
    );
    {
        const faceList& ff = mesh.faces();
        const pointField& pp = mesh.points();
        forAll(mesh.C(), celli)
        {
            const cell& cc = mesh.cells()[celli];
            const labelList pLabels(cc.labels(ff));
            pointField pLocal(pLabels.size(), Zero);
            forAll(pLabels, pointi)
            {
                pLocal[pointi] = pp[pLabels[pointi]];
            }
            yDim[celli] =
                Foam::max(pLocal & vector(0, 1, 0))
              - Foam::min(pLocal & vector(0, 1, 0));
        }
    }
    engine->addField(gpuFV::fieldUpload(yDim).view());

    const dictionary& melting = mesh.solution().subDict("MELTING");
    const scalar HS_a = melting.lookup<scalar>("HS_a");
    const scalar HS_bg = melting.lookup<scalar>("HS_bg");
    const scalar HS_velocity = melting.lookup<scalar>("HS_velocity");
    const scalar HS_lg = melting.lookup<scalar>("HS_lg");
    const scalar HS_Q = melting.lookup<scalar>("HS_Q");
    const scalar cutoff = melting.lookup<scalar>("HS_deposition_cutoff");
    const scalar amplitude = melting.lookup<scalar>("Oscillation_Amplitude");
    const scalar frequency = melting.lookup<scalar>("Oscillation_Frequency");
    const scalar Y_R = melting.lookup<scalar>("Y_R");
    const scalar focY = melting.lookup<scalar>("focY");
    const scalar foc_shift_vel = melting.lookup<scalar>("foc_shift_vel");
    const scalar Q_ramp_rate = melting.lookup<scalar>("Q_ramp_rate");
    const scalar tshift = melting.lookup<scalar>("tshift");

    label failures = 0;

    forAll(timeDirs, timei)
    {
        runTime.setTime(timeDirs[timei], timei);

        // The exact time value and step (the directory name is rounded):
        // uniform/time
        scalar t = runTime.value();
        scalar deltaT = runTime.deltaTValue();
        {
            IFstream is(runTime.path()/runTime.name()/"uniform"/"time");
            if (is.good())
            {
                const dictionary timeDict(is);
                t = timeDict.lookup<scalar>("value");
                deltaT = timeDict.lookup<scalar>("deltaT");
            }
        }
        // uniform/time's deltaT has writePrecision digits only
        if (const char* d = std::getenv("GPUFV_DELTAT"))
        {
            deltaT = std::strtod(d, nullptr);
        }
        char tbuf[64];
        std::snprintf(tbuf, sizeof(tbuf), "%.18g", t);
        Info<< nl << "Time = " << runTime.name() << " (value " << tbuf << ")"
            << endl;

        const volScalarField alpha
        (
            IOobject("alpha.phase1", runTime.name(), mesh, IOobject::MUST_READ),
            mesh
        );
        const volScalarField sourceTerm
        (
            IOobject("sourceTerm", runTime.name(), mesh, IOobject::MUST_READ),
            mesh
        );

        const int alphaId = engine->findField("alpha.phase1");
        if (alphaId < 0)
        {
            engine->addField(gpuFV::fieldUpload(alpha).view());
        }
        else
        {
            const volScalarField alphaCopy("alpha.phase1.new", alpha);
            const int id = engine->addField(gpuFV::fieldUpload(alphaCopy).view());
            engine->assignField(alphaId, id);
        }

        // beamIntensity's per-step scalars, as heatSource.C computes them
        using constant::mathematical::pi;
        scalar focnow = focY;
        scalar Qnow = HS_Q;
        if (t > tshift)
        {
            focnow = focY - foc_shift_vel*(t - tshift);
            Qnow = max(HS_Q - Q_ramp_rate*(t - tshift), scalar(0));
        }

        gpufv::BeamHeatSourceCall c;
        c.result = "sourceTerm.gpu";
        c.alpha = "alpha.phase1";
        c.yDim = "yDim";
        c.cutoff = cutoff;
        c.Q = Qnow;
        c.focY = focnow;
        c.xc = HS_bg + amplitude*Foam::cos(2.0*pi*frequency*t);
        c.zc = HS_velocity*t + HS_lg;
        c.a = HS_a;
        c.YR = Y_R;
        c.count = true;
        const label nDeposit = engine->beamHeatSource(c);

        std::vector<scalar> g(mesh.nCells());
        gpufv::FieldOutView out;
        out.internal = g.data();
        engine->downloadField(engine->findField("sourceTerm.gpu"), out);

        label nRef = 0, nGpu = 0, nDiffer = 0;
        scalar maxRef = 0, maxDiff = 0;
        forAll(sourceTerm, celli)
        {
            const scalar r = sourceTerm[celli];
            if (r != 0)
            {
                nRef++;
            }
            if (g[celli] != 0)
            {
                nGpu++;
            }
            maxRef = max(maxRef, mag(r));
            if (r != g[celli])
            {
                nDiffer++;
                maxDiff = max(maxDiff, mag(r - g[celli]));
            }
        }
        // Columns far from the beam deposit exp(...) = 0 or a subnormal.
        // CUDA's exp differs from glibc's by up to an ulp, so the test is
        // on the values, relative to the largest
        Info<< "sourceTerm: " << nDeposit << " depositing columns, nonzero"
            << " cells: GPU " << nGpu << ", beamWeldFoam " << nRef << "; "
            << nDiffer << " of " << mesh.nCells() << " cells differ, max|diff| "
            << maxDiff << " (rel " << maxDiff/max(maxRef, vSmall) << ")"
            << endl;
        if (maxDiff > 1e-14*maxRef)
        {
            failures++;
        }

        failures += checkProperties(runTime, mesh, *engine, timeDirs[timei]);

        const word t0 = previousTime(runTime, timeDirs[timei]);
        if (t0.empty() || std::getenv("GPUFV_BEAMCHECK_NO_THERMAL"))
        {
            Info<< "  (thermophysicalPredictor not checked)" << endl;
        }
        else
        {
            failures += checkThermal
            (
                runTime, mesh, *engine, timeDirs[timei], t0, deltaT
            );
            failures += checkMomentum
            (
                runTime, mesh, *engine, timeDirs[timei], t0
            );
        }
    }

    Info<< nl << (failures ? "gpuFVBeamCheck: FAILED" : "gpuFVBeamCheck: PASSED")
        << endl;
    return failures ? 1 : 0;
}
