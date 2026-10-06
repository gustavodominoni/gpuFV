/*---------------------------------------------------------------------------*\
    gpuFV

Application
    gpuFVSolveDump

Description
    Solves linear systems written by the dump solver (libgpuFVDump) with the
    gpuFV engine and compares them with OpenFOAM's solves of the same
    systems: solution, iterations, the true residual of both solutions, and
    wall time.

    Each system is <case>/gpuFV/dump/<timeIndex>/<field>.<k>/: the
    segregated system the OpenFOAM solver was given (diagonal and source
    with the boundary contributions), the starting and the solved values,
    the solver controls and OpenFOAM's performance and time.

    The true residual is gSumMag(b - A psi) normalised by OpenFOAM's
    normFactor at the starting values (what the solvers' convergence test
    uses).

Usage
    gpuFVSolveDump -case <dir> [-controls "<dictionary entries>"]
        [-repeat n] [-report file]

    -controls replaces entries of the dumped controls for the GPU solve,
    e.g. -controls "solver PCG; preconditioner DIC;".

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "volFields.H"
#include "IFstream.H"
#include "OSspecific.H"
#include "SortableList.H"
#include "IStringStream.H"
#include "OStringStream.H"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "gpufv/Engine.hpp"
#include "gpufv/Error.hpp"

#include "fieldAdapter.H"
#include "meshAdapter.H"
#include "schemesAdapter.H"
#include "solverLog.H"

using namespace Foam;
using json = nlohmann::json;

namespace
{

template<class T>
std::vector<T> readRaw(const fileName& f, const std::size_t n)
{
    std::vector<T> v(n);
    std::ifstream is(f, std::ios::binary);
    if (!is)
    {
        FatalErrorInFunction << "cannot read " << f << exit(FatalError);
    }
    is.read(reinterpret_cast<char*>(v.data()), n*sizeof(T));
    if (std::size_t(is.gcount()) != n*sizeof(T))
    {
        FatalErrorInFunction << f << " is too short" << exit(FatalError);
    }
    return v;
}


//- A dumped system
struct System
{
    fileName dir;
    dictionary info;
    label n = 0;
    label nf = 0;
    std::vector<scalar> diag, lower, upper, source, psi0, psi;
    std::vector<label> l, u;
    bool hasLower = false;
};


System readSystem(const fileName& dir)
{
    System s;
    s.dir = dir;
    {
        IFstream is(dir/"system");
        s.info = dictionary(is);
    }
    s.n = s.info.lookup<label>("nCells");
    s.nf = s.info.lookup<label>("nFaces");
    s.hasLower = s.info.lookup<bool>("hasLower");
    s.diag = readRaw<scalar>(dir/"diag.bin", s.n);
    s.upper = readRaw<scalar>(dir/"upper.bin", s.nf);
    s.lower = s.hasLower ? readRaw<scalar>(dir/"lower.bin", s.nf) : s.upper;
    s.source = readRaw<scalar>(dir/"source.bin", s.n);
    s.psi0 = readRaw<scalar>(dir/"psi0.bin", s.n);
    s.psi = readRaw<scalar>(dir/"psi.bin", s.n);
    s.l = readRaw<label>(dir/"lowerAddr.bin", s.nf);
    s.u = readRaw<label>(dir/"upperAddr.bin", s.nf);
    return s;
}


//- normFactor at x and sum|b - A x| (lduMatrix::solver::normFactor)
std::pair<double, double> residual(const System& s, const std::vector<scalar>& x)
{
    std::vector<double> Ax(s.n), sumA(s.n);
    double sx = 0;
    for (label c = 0; c < s.n; c++)
    {
        Ax[c] = s.diag[c]*x[c];
        sumA[c] = s.diag[c];
        sx += x[c];
    }
    for (label f = 0; f < s.nf; f++)
    {
        Ax[s.u[f]] += s.lower[f]*x[s.l[f]];
        Ax[s.l[f]] += s.upper[f]*x[s.u[f]];
        sumA[s.u[f]] += s.lower[f];
        sumA[s.l[f]] += s.upper[f];
    }
    const double avg = s.n ? sx/s.n : 0;
    double nf = 0, r = 0;
    for (label c = 0; c < s.n; c++)
    {
        const double t = sumA[c]*avg;
        nf += std::abs(Ax[c] - t) + std::abs(s.source[c] - t);
        r += std::abs(s.source[c] - Ax[c]);
    }
    return {nf + 1e-20, r};
}

} // namespace


int main(int argc, char* argv[])
{
    argList::noParallel();
    argList::addOption("controls", "entries", "GPU solver control overrides");
    argList::addOption("repeat", "n", "GPU solves per system (timing)");
    argList::addOption("report", "file", "write a JSON report");

    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    FatalError.throwExceptions();
    FatalIOError.throwExceptions();

    const label repeat = args.optionLookupOrDefault<label>("repeat", 1);
    const string overrides = args.optionLookupOrDefault<string>("controls", "");

    // The dumped systems, in the order the run solved them (time step,
    // then solve within the step)
    const fileName root(runTime.path()/"gpuFV"/"dump");
    std::vector<std::pair<label, fileName>> steps;
    for (const fileName& step : readDir(root, fileType::directory))
    {
        steps.emplace_back(readLabel(IStringStream(step)()), step);
    }
    std::sort(steps.begin(), steps.end());
    DynamicList<fileName> dirs;
    for (const auto& step : steps)
    {
        fileNameList systems(readDir(root/step.second, fileType::directory));
        Foam::sort(systems);
        for (const fileName& sys : systems)
        {
            dirs.append(root/step.second/sys);
        }
    }
    Info<< "gpuFVSolveDump: " << dirs.size() << " systems in " << root
        << ", core " << gpufv::coreVersion() << " ("
        << gpufv::coreBuildFlavour() << ")" << nl << endl;

    std::unique_ptr<gpufv::Engine> engine = gpufv::Engine::create();
    gpuFV::meshAdapter meshView(mesh);
    engine->setMesh(meshView.view());

    json report = json::array();
    label nFailed = 0;

    forAll(dirs, sysi)
    {
        const fileName& dir = dirs[sysi];
        const System s = readSystem(dir);
        if (s.n != mesh.nCells() || s.nf != mesh.nInternalFaces())
        {
            FatalErrorInFunction
                << dir << " does not belong to this mesh" << exit(FatalError);
        }
        const word field = s.info.lookup<word>("field");

        // The starting values (calculated patches: the boundary
        // contributions are in the dumped diagonal and source), and the
        // field solved for: one per dumped field, so that the solves of a
        // field share their AmgX hierarchy as in the run (reused within a
        // time step, set up again for the next)
        volScalarField psiStart
        (
            IOobject(field + ".start" + Foam::name(sysi), runTime.name(), mesh),
            mesh,
            dimensionedScalar(dimless, 0),
            "calculated"
        );
        forAll(psiStart, c)
        {
            psiStart[c] = s.psi0[c];
        }
        const int startId =
            engine->addField(gpuFV::fieldUpload(psiStart).view());
        int psiId = engine->findField(field.c_str());
        if (psiId < 0)
        {
            const volScalarField psi(field, psiStart);
            psiId = engine->addField(gpuFV::fieldUpload(psi).view());
        }

        // Controls: OpenFOAM's, with the overrides
        dictionary controls(s.info.subDict("controls"));
        if (!overrides.empty())
        {
            controls.merge(dictionary(IStringStream(overrides)()));
        }
        dictionary solvers;
        solvers.add(word("dumped"), controls);
        gpuFV::uploadSolvers(*engine, solvers);

        // The matrix, as the OpenFOAM solver saw it (boundary contributions
        // in the diagonal and source)
        gpufv::MatrixInView in;
        in.diag = s.diag.data();
        in.upper = s.upper.data();
        in.lower = s.hasLower ? s.lower.data() : nullptr;
        in.source = s.source.data();
        const int id = engine->uploadMatrix(psiId, in);

        gpufv::SolveResult r;
        std::vector<double> times;
        for (label i = 0; i < repeat; i++)
        {
            engine->assignField(psiId, startId);
            engine->synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            r = engine->solve(id, "dumped");
            engine->synchronize();
            const auto t1 = std::chrono::steady_clock::now();
            times.push_back
            (
                std::chrono::duration<double, std::milli>(t1 - t0).count()
            );
        }
        engine->destroyMatrix(id);
        const double msGpu = *std::min_element(times.begin(), times.end());

        std::vector<scalar> x(s.n);
        {
            gpufv::FieldOutView out;
            out.internal = x.data();
            engine->downloadField(psiId, out);
        }

        // True residuals of both solutions, normalised at the start
        const double nf0 = residual(s, s.psi0).first;
        const double resOF = residual(s, s.psi).second/nf0;
        const double resGPU = residual(s, x).second/nf0;
        // The largest solution difference, and how heavy its cell's
        // diagonal is (the residual weights cells by their coefficients)
        double dmax = 0, ref = 0, meanDiag = 0;
        label cmax = 0;
        for (label c = 0; c < s.n; c++)
        {
            const double d = std::abs(x[c] - s.psi[c]);
            if (d > dmax)
            {
                dmax = d;
                cmax = c;
            }
            ref = std::max(ref, std::abs(s.psi[c]));
            meanDiag += std::abs(s.diag[c]);
        }
        meanDiag /= std::max(label(1), s.n);
        const double diagRatio =
            meanDiag > 0 ? std::abs(s.diag[cmax])/meanDiag : 0;

        const scalar tol = controls.lookupOrDefault<scalar>("tolerance", 1e-6);
        const bool ok =
            r.nComponents == 1 && r.component[0].converged
         && resGPU <= 10*std::max(double(tol), resOF);
        if (!ok)
        {
            nFailed++;
        }

        const double msOF = s.info.lookup<scalar>("wallTimeMs");
        Info<< dir.name() << " (step " << s.info.lookup<label>("timeIndex")
            << "): OpenFOAM " << word(s.info.lookup<word>("solverName"))
            << " " << s.info.lookup<label>("nIterations") << " it "
            << msOF << " ms, GPU " << r.component[0].solverName << " "
            << r.component[0].nIterations << " it " << msGpu
            << " ms (first " << times[0] << " ms); true residual GPU "
            << resGPU << " OpenFOAM " << resOF
            << "; max|dpsi|/max|psi| " << (ref > 0 ? dmax/ref : dmax)
            << " (cell " << cmax << ", diag/mean|diag| " << diagRatio << ")"
            << (ok ? "  ok" : "  FAIL") << endl;

        report.push_back
        (
            {
                {"system", std::string(dir)},
                {"field", std::string(field)},
                {"of_solver", std::string(s.info.lookup<word>("solverName"))},
                {"of_iterations", s.info.lookup<label>("nIterations")},
                {"of_ms", msOF},
                {"gpu_solver", std::string(r.component[0].solverName)},
                {"gpu_iterations", r.component[0].nIterations},
                {"gpu_ms", msGpu},
                {"gpu_first_ms", times[0]},
                {"true_residual_gpu", resGPU},
                {"true_residual_of", resOF},
                {"max_rel_dpsi", ref > 0 ? dmax/ref : dmax},
                {"max_dpsi_cell", cmax},
                {"max_dpsi_diag_ratio", diagRatio},
                {"ok", ok}
            }
        );
    }

    if (args.optionFound("report"))
    {
        std::ofstream os(args.optionRead<fileName>("report"));
        os << report.dump(1) << '\n';
    }

    Info<< nl << "gpuFVSolveDump: " << dirs.size() << " systems, " << nFailed
        << " failed" << endl;
    return nFailed == 0 ? 0 : 1;
}


// ************************************************************************* //
