/*---------------------------------------------------------------------------*\
    gpuFV

Application
    gpuFVBeamCheck

Description
    Checks the engine's beamWeldFoam physics against the fields an
    unmodified beamWeldFoam run wrote (binary, so exact): for each selected
    time, the heat source computed on the GPU from the written
    alpha.phase1 at that time against the written sourceTerm.

    beamWeldFoam computes sourceTerm in prePredictor from alpha after the
    alpha step, which is the alpha it writes at the end of the step.

Usage
    gpuFVBeamCheck -case <case> -time <t>

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "timeSelector.H"
#include "IFstream.H"
#include "mathematicalConstants.H"

#include "gpufv/Engine.hpp"

#include "meshAdapter.H"
#include "fieldAdapter.H"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace Foam;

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
    }

    Info<< nl << (failures ? "gpuFVBeamCheck: FAILED" : "gpuFVBeamCheck: PASSED")
        << endl;
    return failures ? 1 : 0;
}
