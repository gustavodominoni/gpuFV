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
      time.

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
#include "timeSelector.H"
#include "IFstream.H"
#include "IOdictionary.H"

#include <utility>
#include "mathematicalConstants.H"

#include "gpufv/Engine.hpp"

#include "meshAdapter.H"
#include "fieldAdapter.H"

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

        // The exact time value (the directory name is rounded): uniform/time
        scalar t = runTime.value();
        {
            IFstream is(runTime.path()/runTime.name()/"uniform"/"time");
            if (is.good())
            {
                t = dictionary(is).lookup<scalar>("value");
            }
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
    }

    Info<< nl << (failures ? "gpuFVBeamCheck: FAILED" : "gpuFVBeamCheck: PASSED")
        << endl;
    return failures ? 1 : 0;
}
