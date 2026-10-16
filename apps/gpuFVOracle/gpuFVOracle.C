/*---------------------------------------------------------------------------*\
    gpuFV

Application
    gpuFVOracle

Description
    Operator oracle: evaluates OpenFOAM's fvc/fvm operators and the gpuFV
    engine's on the same fields, in the same process, and compares every
    value: fvc results (internal and patch values) and fvm matrices (diag,
    lower, upper, source, internal/boundary coefficients, face-flux
    correction), plus matrix algebra, relax, setReference, A, H, H1 and flux.

    With the bitwise-oracle core (GPUFV_ORACLE=1) every value must be
    identical (+0 and -0 compare equal); with the release core the largest
    difference relative to the largest reference magnitude must not exceed
    -tolerance (default 1e-14).

    Field names default to T, U, p and phi. With -synthetic the internal
    values of the case's fields are replaced by analytic functions (the
    boundary conditions come from the case); otherwise the fields are used
    as read. Coefficient fields (gammaC, rhoC, suT, suU, spC, q) and old-time
    values are generated.

Usage
    gpuFVOracle -case <dir> [-time <t>] [-synthetic] [-T name] [-U name]
        [-p name] [-phi name] [-rho name] [-tolerance t] [-report file]

    The case's system/fvSchemes must define the oracle's test scheme names
    (tests/oracle/common/fvSchemes).

\*---------------------------------------------------------------------------*/

#include "argList.H"
#include "timeSelector.H"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "fvc.H"
#include "fvm.H"
#include "fvMatrices.H"
#include "zeroGradientFvPatchFields.H"
#include "fixedFluxPressureFvPatchScalarField.H"
#include "calculatedFvPatchFields.H"
#include "CMULES.H"
#include "geometricOneField.H"
#include "dlLibraryTable.H"
#include "surfaceInterpolationScheme.H"
#include "interfaceProperties.H"
#include "OFstream.H"

#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <functional>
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

// * * * * * * * * * * * * * * * * Comparison  * * * * * * * * * * * * * * //

struct Diff
{
    std::size_t n = 0;
    std::size_t mismatches = 0;
    double maxAbs = 0;
    double maxRef = 0;

    //- Magnitude of the operands of the compared values, when they are
    //  differences of larger terms (boundary coefficients, face fluxes):
    //  rounding is relative to the operands, not to the difference
    double operandScale = 0;

    //- Release-core tolerance of this check when larger than the default:
    //  sums over all cells, whose GPU summation order differs from
    //  OpenFOAM's sequential one, agree only within the bound of a
    //  reordered sum
    double tolerance = 0;

    //- Checked against tolerance even with the bitwise-oracle core (the
    //  GPU computes something different by design, e.g. multicolour
    //  preconditioners)
    bool approximate = false;

    std::string error;

    //- Information printed with the check (not part of the verdict)
    std::string note;

    double rel() const
    {
        const double s = std::max(maxRef, operandScale);
        return s > 0 ? maxAbs/s : maxAbs;
    }
};


Diff compareValues
(
    const std::vector<double>& gpu,
    const std::vector<double>& ref
)
{
    Diff d;
    d.n = ref.size();
    if (gpu.size() != ref.size())
    {
        d.error =
            "size mismatch: gpu " + std::to_string(gpu.size()) + ", reference "
          + std::to_string(ref.size());
        return d;
    }
    for (std::size_t i = 0; i < ref.size(); i++)
    {
        const double a = gpu[i];
        const double b = ref[i];
        d.maxRef = std::max(d.maxRef, std::abs(b));
        if (a == b || (std::isnan(a) && std::isnan(b)))
        {
            continue;
        }
        d.mismatches++;
        const double diff = std::abs(a - b);
        d.maxAbs = std::max(d.maxAbs, std::isnan(diff) ? HUGE_VAL : diff);
    }
    return d;
}


template<class Type>
std::vector<double> flat(const Field<Type>& f)
{
    const label nc = pTraits<Type>::nComponents;
    const double* p = reinterpret_cast<const double*>(f.cdata());
    return std::vector<double>(p, p + nc*f.size());
}


template<template<class> class PatchField, class Type>
std::vector<double> flat(const FieldField<PatchField, Type>& ff)
{
    std::vector<double> out;
    forAll(ff, i)
    {
        const std::vector<double> v = flat(ff[i]);
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}


std::string fmt(const char* format, ...)
{
    char buf[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    return buf;
}


// * * * * * * * * * * * * * * * * * Oracle  * * * * * * * * * * * * * * * //

class Oracle
{
    const fvMesh& mesh_;
    gpufv::Engine& engine_;
    const bool bitwise_;
    const double tolerance_;
    json results_ = json::array();
    label nChecks_ = 0;
    label nFailed_ = 0;

public:

    Oracle
    (
        const fvMesh& mesh,
        gpufv::Engine& engine,
        const bool bitwise,
        const double tolerance
    )
    :
        mesh_(mesh),
        engine_(engine),
        bitwise_(bitwise),
        tolerance_(tolerance)
    {}

    void record(const std::string& test, const std::string& part, const Diff& d)
    {
        const bool ok =
            d.error.empty()
         && (
                bitwise_ && !d.approximate
              ? d.mismatches == 0
              : d.rel() <= std::max(tolerance_, d.tolerance)
            );
        nChecks_++;
        if (!ok)
        {
            nFailed_++;
        }

        std::string line = fmt
        (
            "  %-34s %-15s %10zu %10zu  %10.3e  %10.3e  %s",
            test.c_str(), part.c_str(), d.n, d.mismatches, d.maxAbs, d.rel(),
            ok ? "ok" : "FAIL"
        );
        if (!d.error.empty())
        {
            line += "  (" + d.error + ")";
        }
        if (!d.note.empty())
        {
            line += "  [" + d.note + "]";
        }
        Info<< line.c_str() << endl;

        results_.push_back
        (
            {
                {"test", test},
                {"part", part},
                {"values", d.n},
                {"mismatches", d.mismatches},
                {"max_abs_diff", d.maxAbs},
                {"max_rel_diff", d.rel()},
                {"ok", ok},
                {"error", d.error},
                {"note", d.note}
            }
        );
    }

    void fail(const std::string& test, const std::string& message)
    {
        Diff d;
        d.error = message;
        record(test, "error", d);
    }

    //- Compare internal and boundary values separately
    void split
    (
        const std::string& test,
        const std::vector<double>& gpu,
        const std::vector<double>& ref,
        const std::size_t nInternal,
        const double operandScale = 0
    )
    {
        if (gpu.size() != ref.size() || ref.size() < nInternal)
        {
            record(test, "values", compareValues(gpu, ref));
            return;
        }
        const std::vector<double> gi(gpu.begin(), gpu.begin() + nInternal);
        const std::vector<double> ri(ref.begin(), ref.begin() + nInternal);
        const std::vector<double> gb(gpu.begin() + nInternal, gpu.end());
        const std::vector<double> rb(ref.begin() + nInternal, ref.end());
        Diff di = compareValues(gi, ri);
        di.operandScale = operandScale;
        record(test, "internal", di);
        if (!rb.empty())
        {
            Diff db = compareValues(gb, rb);
            db.operandScale = operandScale;
            record(test, "boundary", db);
        }
    }

    //- Largest |internalCoeffs*patchInternalField| of a matrix: the operand
    //  scale of its boundary coefficients (bc = ... - ic*pif)
    template<class Type>
    double boundaryOperandScale(fvMatrix<Type>& M) const
    {
        const VolField<Type>& psi = M.psi();
        double s = 0;
        forAll(mesh_.boundary(), p)
        {
            const labelUList& fc = mesh_.boundary()[p].faceCells();
            const Field<Type>& icp = M.internalCoeffs()[p];
            forAll(fc, i)
            {
                for (direction d = 0; d < pTraits<Type>::nComponents; d++)
                {
                    s = std::max
                    (
                        s,
                        std::abs
                        (
                            component(icp[i], d)*component(psi[fc[i]], d)
                        )
                    );
                }
            }
        }
        return s;
    }

    //- Largest product in faceH (Upper*psi[u], Lower*psi[l]) and in the
    //  boundary flux: the operand scale of flux()
    template<class Type>
    double fluxOperandScale(fvMatrix<Type>& M) const
    {
        const VolField<Type>& psi = M.psi();
        const lduMatrix& L = M;
        double s = boundaryOperandScale(M);
        if (M.hasLower() || M.hasUpper())
        {
            const scalarField& lo = L.lower();
            const scalarField& up = L.upper();
            forAll(lo, f)
            {
                for (direction d = 0; d < pTraits<Type>::nComponents; d++)
                {
                    s = std::max
                    (
                        s,
                        std::max
                        (
                            std::abs(up[f]*component(psi[mesh_.neighbour()[f]], d)),
                            std::abs(lo[f]*component(psi[mesh_.owner()[f]], d))
                        )
                    );
                }
            }
        }
        return s;
    }

    template<class Type>
    void field(const std::string& test, const int id, const VolField<Type>& ref)
    {
        const label nc = pTraits<Type>::nComponents;
        split
        (
            test,
            gpuFV::downloadFlat(engine_, id, mesh_, nc, false),
            gpuFV::flatValues(ref),
            std::size_t(nc)*mesh_.nCells()
        );
    }

    //- Internal fields (fvc::surfaceIntegrate, fvc::surfaceSum): the
    //  internal values only
    template<class Type>
    void field
    (
        const std::string& test,
        const int id,
        const DimensionedField<Type, volMesh>& ref
    )
    {
        const label nc = pTraits<Type>::nComponents;
        std::vector<double> gpu =
            gpuFV::downloadFlat(engine_, id, mesh_, nc, false);
        gpu.resize(nc*mesh_.nCells());
        record(test, "internal", compareValues(gpu, flat<Type>(ref)));
    }

    template<class Type>
    void field
    (
        const std::string& test,
        const int id,
        const SurfaceField<Type>& ref,
        const double operandScale = 0
    )
    {
        const label nc = pTraits<Type>::nComponents;
        split
        (
            test,
            gpuFV::downloadFlat(engine_, id, mesh_, nc, true),
            gpuFV::flatValues(ref),
            std::size_t(nc)*mesh_.nInternalFaces(),
            operandScale
        );
    }

    template<class Type>
    void matrix(const std::string& test, const int id, fvMatrix<Type>& M)
    {
        const label nc = pTraits<Type>::nComponents;
        const label nC = mesh_.nCells();
        const label nI = mesh_.nInternalFaces();
        const label nPatches = mesh_.boundary().size();

        const gpufv::MatrixInfo info = engine_.matrixInfo(id);
        const bool refFfc = M.faceFluxCorrectionPtr() != nullptr;
        {
            Diff d;
            d.n = 4;
            if
            (
                info.hasDiag != M.hasDiag()
             || info.hasLower != M.hasLower()
             || info.hasUpper != M.hasUpper()
             || info.hasFaceFluxCorrection != refFfc
            )
            {
                d.mismatches = 1;
                d.error = fmt
                (
                    "gpu diag/lower/upper/ffc %d%d%d%d, OpenFOAM %d%d%d%d",
                    info.hasDiag, info.hasLower, info.hasUpper,
                    info.hasFaceFluxCorrection, M.hasDiag(), M.hasLower(),
                    M.hasUpper(), refFfc
                );
            }
            record(test, "flags", d);
        }

        std::vector<double> diag(nC), lower(nI), upper(nI), source(nc*nC);
        std::vector<double> ffcIn(nc*nI);
        std::vector<std::vector<double>> ic(nPatches), bc(nPatches), ffcP(nPatches);
        std::vector<double*> icP(nPatches), bcP(nPatches), ffcPP(nPatches);
        forAll(mesh_.boundary(), patchi)
        {
            const label n = nc*mesh_.boundary()[patchi].size();
            ic[patchi].resize(n);
            bc[patchi].resize(n);
            ffcP[patchi].resize(n);
            icP[patchi] = n ? ic[patchi].data() : nullptr;
            bcP[patchi] = n ? bc[patchi].data() : nullptr;
            ffcPP[patchi] = n ? ffcP[patchi].data() : nullptr;
        }

        gpufv::MatrixOutView out;
        out.diag = diag.data();
        out.lower = lower.data();
        out.upper = upper.data();
        out.source = source.data();
        out.internalCoeffs = icP.data();
        out.boundaryCoeffs = bcP.data();
        out.faceFluxCorrection = ffcIn.data();
        out.faceFluxCorrectionPatches = ffcPP.data();
        engine_.downloadMatrix(id, out);

        auto concat = [](const std::vector<std::vector<double>>& v)
        {
            std::vector<double> r;
            for (const auto& x : v)
            {
                r.insert(r.end(), x.begin(), x.end());
            }
            return r;
        };

        const lduMatrix& L = M;
        if (M.hasDiag())
        {
            record(test, "diag", compareValues(diag, flat(L.diag())));
        }
        if (M.hasLower() || M.hasUpper())
        {
            record(test, "lower", compareValues(lower, flat(L.lower())));
            record(test, "upper", compareValues(upper, flat(L.upper())));
        }
        record(test, "source", compareValues(source, flat(M.source())));
        record
        (
            test, "internalCoeffs",
            compareValues(concat(ic), flat(M.internalCoeffs()))
        );
        {
            Diff d = compareValues(concat(bc), flat(M.boundaryCoeffs()));
            d.operandScale = boundaryOperandScale(M);
            record(test, "boundaryCoeffs", d);
        }
        if (refFfc && info.hasFaceFluxCorrection)
        {
            const SurfaceField<Type>& ffc = *M.faceFluxCorrectionPtr();
            std::vector<double> ref = flat(ffc.primitiveField());
            std::vector<double> gpu = ffcIn;
            const std::vector<double> rp = flat(ffc.boundaryField());
            const std::vector<double> gp = concat(ffcP);
            ref.insert(ref.end(), rp.begin(), rp.end());
            gpu.insert(gpu.end(), gp.begin(), gp.end());
            record(test, "faceFluxCorr", compareValues(gpu, ref));
        }

        // OpenFOAM solves diagonal matrices with diagonalSolver, which
        // computes no residual (its Amul needs off-diagonal coefficients)
        if (M.hasDiag() && info.hasDiag && !M.diagonal())
        {
            residual(test, id, M);
        }
    }

    //- The normalised residual every OpenFOAM solver computes before it
    //  iterates, for each solved component. The system is set up as
    //  fvMatrix::solveSegregated does (diag + internalCoeffs, source +
    //  boundaryCoeffs of the uncoupled patches; these meshes have no
    //  coupled patches), then lduMatrix::Amul and sumA, and the formula of
    //  lduMatrix::solver::normFactor.
    //- Bound of the relative change of a sum of nCells non-negative terms
    //  by reordering ((n - 1)*eps), doubled
    double sumBound() const
    {
        return 2.0*mesh_.nCells()*std::numeric_limits<double>::epsilon();
    }

    struct OfResidual
    {
        scalar residual = 0;     //!< sumMag/normFactor
        scalar normFactor = 0;
        scalar sumMag = 0;       //!< gSumMag(source - A psi)
    };

    //- OpenFOAM's normalised residual of component cmpt at the current
    //  values of M.psi(): the system set up as fvMatrix::solveSegregated
    //  does (diag + internalCoeffs, source + boundaryCoeffs of the
    //  uncoupled patches; these meshes have no coupled patches), then
    //  lduMatrix::Amul and sumA, and the formula of
    //  lduMatrix::solver::normFactor
    template<class Type>
    OfResidual ofResidual
    (
        fvMatrix<Type>& M,
        const direction cmpt
    ) const
    {
        const label nC = mesh_.nCells();
        const lduInterfaceFieldPtrsList interfaces(mesh_.boundary().size());

        // addBoundarySource(source, false)
        Field<Type> source(M.source());
        forAll(mesh_.boundary(), patchi)
        {
            const labelUList& fc = mesh_.boundary()[patchi].faceCells();
            const Field<Type>& pbc = M.boundaryCoeffs()[patchi];
            forAll(fc, i)
            {
                source[fc[i]] += pbc[i];
            }
        }

        // addBoundaryDiag(diag(), cmpt)
        const scalarField saveDiag(M.diag());
        scalarField& diag = M.diag();
        forAll(mesh_.boundary(), patchi)
        {
            const labelUList& fc = mesh_.boundary()[patchi].faceCells();
            const scalarField ic(M.internalCoeffs()[patchi].component(cmpt));
            forAll(fc, i)
            {
                diag[fc[i]] += ic[i];
            }
        }

        const scalarField psi(M.psi().primitiveField().component(cmpt));
        const scalarField sourceCmpt(source.component(cmpt));
        const FieldField<Field, scalar> bouCoeffs
        (
            M.boundaryCoeffs().component(cmpt)
        );

        scalarField Apsi(nC), tmpField(nC);
        M.Amul(Apsi, psi, bouCoeffs, interfaces, cmpt);
        M.sumA(tmpField, bouCoeffs, interfaces);
        tmpField *= gAverage(psi);
        OfResidual r;
        r.normFactor =
            gSum((mag(Apsi - tmpField) + mag(sourceCmpt - tmpField))())
          + solverPerformance::small_;
        r.sumMag = gSumMag((sourceCmpt - Apsi)());
        r.residual = r.sumMag/r.normFactor;

        M.diag() = saveDiag;
        return r;
    }

    //- The normalised residual every OpenFOAM solver computes before it
    //  iterates, for each solved component
    template<class Type>
    void residual(const std::string& test, const int id, fvMatrix<Type>& M)
    {
        const label nc = pTraits<Type>::nComponents;
        const typename pTraits<Type>::labelType valid =
            mesh_.template validComponents<Type>();

        std::vector<double> gpuRes, gpuNorm, refRes, refNorm;
        for (direction cmpt = 0; cmpt < nc; cmpt++)
        {
            if (component(valid, cmpt) == -1)
            {
                continue;
            }
            const OfResidual ref = ofResidual(M, cmpt);
            refRes.push_back(ref.residual);
            refNorm.push_back(ref.normFactor);

            const gpufv::MatrixResidual r = engine_.matrixResidual(id, cmpt);
            gpuRes.push_back(r.residual);
            gpuNorm.push_back(r.normFactor);
        }

        // Both are sums of nC non-negative terms (the residual a quotient
        // of two)
        Diff dr = compareValues(gpuRes, refRes);
        dr.tolerance = 2*sumBound();
        record(test, "residual", dr);
        Diff dn = compareValues(gpuNorm, refNorm);
        dn.tolerance = sumBound();
        record(test, "normFactor", dn);
    }

    //- Solve M with OpenFOAM and the GPU matrix id with the engine, both
    //  with the solvers entry name and from the same values of psi (the
    //  caller resets both). exact: the GPU runs OpenFOAM's algorithm
    //  (preconditioners none/diagonal, the diagonal solver), so the oracle
    //  core must reproduce the iterations, residuals and solution bitwise.
    //  Otherwise (multicolour DIC/DILU/Gauss-Seidel) both must converge,
    //  the GPU solution must satisfy OpenFOAM's convergence test when
    //  OpenFOAM evaluates its residual, and the solutions must agree within
    //  psiTolerance.
    template<class Type>
    void solve
    (
        const std::string& test,
        const int id,
        const int psiId,
        fvMatrix<Type>& M,
        const dictionary& solvers,
        const word& name,
        const bool exact,
        const double psiTolerance
    )
    {
        const label nc = pTraits<Type>::nComponents;
        const typename pTraits<Type>::labelType valid =
            mesh_.template validComponents<Type>();
        VolField<Type>& psi = const_cast<VolField<Type>&>(M.psi());
        const dictionary& controls = solvers.subDict(name);
        const scalar tolerance =
            controls.lookupOrDefault<scalar>("tolerance", 1e-6);
        const bool exactCheck = bitwise_ && exact;

        // The normFactor the solvers use: at the starting values
        std::vector<scalar> normFactor0(nc, 0);
        if (!M.diagonal())
        {
            for (direction cmpt = 0; cmpt < nc; cmpt++)
            {
                if (component(valid, cmpt) != -1)
                {
                    normFactor0[cmpt] = ofResidual(M, cmpt).normFactor;
                }
            }
        }

        // OpenFOAM (prints its solver lines), then the engine; wall-clock
        // times (serial OpenFOAM)
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        const SolverPerformance<Type> ref = M.solve(controls);
        const auto t1 = clock::now();
        engine_.synchronize();
        const auto t2 = clock::now();
        const gpufv::SolveResult gpu = engine_.solve(id, name.c_str());
        engine_.synchronize();
        const auto t3 = clock::now();
        const double msOF =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double msGPU =
            std::chrono::duration<double, std::milli>(t3 - t2).count();
        for (int i = 0; i < gpu.nComponents; i++)
        {
            Info<< "gpuFV ";
            gpuFV::printSolverPerformance(Info, gpu.component[i]);
        }
        Info<< "time: OpenFOAM " << msOF << " ms, GPU " << msGPU << " ms"
            << endl;

        // Solution, internal and boundary values
        const std::vector<double> gpuPsi =
            gpuFV::downloadFlat(engine_, psiId, mesh_, nc, false);

        // Performance of each solved component
        std::vector<direction> cmpts;
        for (direction cmpt = 0; cmpt < nc; cmpt++)
        {
            if (component(valid, cmpt) != -1)
            {
                cmpts.push_back(cmpt);
            }
        }
        if (ref.solverName().empty())
        {
            // fvMatrix::solve with maxIter 0: nothing solved
            record(test, "psi", compareValues(gpuPsi, gpuFV::flatValues(psi)));
            Diff d;
            d.n = 1;
            if (gpu.nComponents != 0)
            {
                d.error = "the GPU solved with maxIter 0";
            }
            record(test, "performance", d);
            return;
        }

        // Where OpenFOAM converged (tolerance or relTol), with its target
        const scalar relTol = controls.lookupOrDefault<scalar>("relTol", 0);
        std::vector<scalar> target(cmpts.size(), 0);
        bool anyConverged = false;
        for (std::size_t i = 0; i < cmpts.size(); i++)
        {
            const direction cmpt = cmpts[i];
            const scalar init = component(ref.initialResidual(), cmpt);
            const scalar t = std::max
            (
                tolerance,
                relTol > solverPerformance::small_ ? relTol*init : 0
            );
            if (component(ref.finalResidual(), cmpt) < t)
            {
                target[i] = t;
                anyConverged = true;
            }
        }

        // Different algorithms that did not converge stop at different
        // places: the difference is then only reported
        {
            Diff d = compareValues(gpuPsi, gpuFV::flatValues(psi));
            d.approximate = !exact;
            d.tolerance = psiTolerance;
            if (!exact && !anyConverged)
            {
                d.tolerance = std::numeric_limits<double>::max();
                d.note = "not converged: reported only";
            }
            record(test, "psi", d);
        }
        if (gpu.nComponents != label(cmpts.size()))
        {
            fail
            (
                test,
                fmt
                (
                    "GPU solved %d components, OpenFOAM %d",
                    gpu.nComponents, int(cmpts.size())
                )
            );
            return;
        }

        std::vector<double> gpuIter, refIter, gpuInit, refInit;
        std::vector<double> gpuFinal, refFinal;
        std::string names;
        std::string note;
        bool nameOk = true;
        for (std::size_t i = 0; i < cmpts.size(); i++)
        {
            const direction cmpt = cmpts[i];
            const gpufv::SolverPerformance& g = gpu.component[i];
            gpuIter.push_back(g.nIterations);
            refIter.push_back(component(ref.nIterations(), cmpt));
            gpuInit.push_back(g.initialResidual);
            refInit.push_back(component(ref.initialResidual(), cmpt));
            gpuFinal.push_back(g.finalResidual);
            refFinal.push_back(component(ref.finalResidual(), cmpt));
            // GAMG is solved by FCG preconditioned by a multigrid cycle on
            // the GPU: AmgX's, or the structured one (GMG) on single
            // structured blocks unless gpuMultigrid says AmgX
            const std::string gName(g.solverName);
            if (ref.solverName() == "GAMG")
            {
                const word mg =
                    controls.lookupOrDefault<word>("gpuMultigrid", "auto");
                nameOk = nameOk
                 && (
                        gName == "AmgX"
                     || (gName == "GMG" && mg != "AmgX")
                    );
            }
            else
            {
                nameOk = nameOk && gName == ref.solverName();
            }
            note += fmt
            (
                "%s%s: iterations %d/%d, final %.3e/%.3e",
                i ? "; " : "", g.fieldName, g.nIterations,
                int(refIter.back()), g.finalResidual, refFinal.back()
            );
        }
        if (!nameOk)
        {
            fail
            (
                test,
                "solver name " + std::string(gpu.component[0].solverName)
              + ", OpenFOAM " + std::string(ref.solverName())
            );
        }

        // The initial residual does not depend on the solver
        {
            Diff d = compareValues(gpuInit, refInit);
            d.tolerance = 2*sumBound();
            record(test, "initialResidual", d);
        }

        // The diagonal solver solves exactly (and OpenFOAM's Amul refuses
        // diagonal matrices)
        if (exactCheck || M.diagonal())
        {
            Diff di = compareValues(gpuIter, refIter);
            di.note = note;
            record(test, "iterations", di);
            record(test, "finalResidual", compareValues(gpuFinal, refFinal));
            return;
        }

        // Where OpenFOAM converged, the GPU must too, and its solution must
        // pass OpenFOAM's convergence test with OpenFOAM's residual
        if (!anyConverged)
        {
            Diff d;
            d.n = 1;
            d.note = note + " (capped, not converged)";
            record(test, "iterations", d);
            return;
        }

        // The true residuals of both solutions, as OpenFOAM computes them,
        // normalised like the solvers' convergence test (by the starting
        // normFactor). The solvers test recursive residuals, which drift
        // from the true one; the GPU solution must be within 10x of the
        // target or of OpenFOAM's own solution, whichever is larger.
        std::vector<double> refTrue, gpuTrue;
        for (const direction cmpt : cmpts)
        {
            refTrue.push_back(ofResidual(M, cmpt).sumMag/normFactor0[cmpt]);
        }
        const VolField<Type> psiRef(psi.name() + ".ref", psi);
        gpuFV::downloadInto(engine_, psiId, psi);
        for (const direction cmpt : cmpts)
        {
            gpuTrue.push_back(ofResidual(M, cmpt).sumMag/normFactor0[cmpt]);
        }
        psi == psiRef;

        // The verdict comes from the error; the value shown is the largest
        // true residual of the GPU solution
        Diff d;
        d.n = gpuTrue.size();
        d.approximate = true;
        d.tolerance = std::numeric_limits<double>::max();
        std::string trueNote;
        for (std::size_t i = 0; i < cmpts.size(); i++)
        {
            if (target[i] == 0)
            {
                continue;
            }
            const scalar bound = 10*std::max(target[i], refTrue[i]);
            const bool gpuConverged = gpu.component[i].converged;
            d.maxAbs = std::max(d.maxAbs, gpuTrue[i]);
            trueNote += fmt
            (
                "%s%s true residual %.2e/%.2e", trueNote.empty() ? "" : "; ",
                gpu.component[i].fieldName, gpuTrue[i], refTrue[i]
            );
            if (!gpuConverged || gpuTrue[i] > bound)
            {
                d.mismatches++;
                d.error = fmt
                (
                    "%s: GPU converged %d, true residual of the GPU solution"
                    " %.3e (bound %.1e)",
                    gpu.component[i].fieldName, int(gpuConverged),
                    gpuTrue[i], bound
                );
            }
        }
        d.note = note + "; " + trueNote + fmt("; %.1f/%.1f ms", msGPU, msOF);
        record(test, "converged", d);
    }

    label nChecks() const
    {
        return nChecks_;
    }

    label nFailed() const
    {
        return nFailed_;
    }

    const json& results() const
    {
        return results_;
    }
};


//- Run one test, recording any error as a failure
void run(Oracle& o, const std::string& name, const std::function<void()>& f)
{
    try
    {
        f();
    }
    catch (const gpufv::Error& e)
    {
        o.fail(name, std::string("gpuFV: ") + e.what());
    }
    catch (const Foam::error& e)
    {
        o.fail(name, std::string("OpenFOAM: ") + e.message());
    }
    catch (const std::exception& e)
    {
        o.fail(name, e.what());
    }
}


//- Assign values to every patch of a vol field (calculated patches)
template<class Type, class F>
void setPatches(VolField<Type>& vf, const F& f)
{
    const surfaceVectorField& Cf = vf.mesh().Cf();
    forAll(vf.boundaryField(), patchi)
    {
        const vectorField& pCf = Cf.boundaryField()[patchi];
        Field<Type> values(pCf.size());
        forAll(pCf, i)
        {
            values[i] = f(pCf[i]);
        }
        vf.boundaryFieldRef()[patchi] == values;
    }
}

} // namespace


// * * * * * * * * * * * * * * * * * * Main  * * * * * * * * * * * * * * * //

int main(int argc, char* argv[])
{
    timeSelector::addOptions(true, false);
    argList::addBoolOption
    (
        "synthetic",
        "replace the internal values of the fields by analytic functions"
    );
    argList::addOption("T", "name", "scalar test field (default T)");
    argList::addOption("U", "name", "vector test field (default U)");
    argList::addOption("p", "name", "pressure-like field (default p)");
    argList::addOption("phi", "name", "face flux (default phi)");
    argList::addOption("rho", "name", "density the boundary conditions use");
    argList::addOption("tolerance", "value", "release-core tolerance (1e-14)");
    argList::addOption("report", "file", "write a JSON report");
    argList::addOption
    (
        "meshBackend",
        "name",
        "engine mesh backend: unstructured (default) or structured (test)"
    );
    argList::addBoolOption
    (
        "diagnose",
        "only identify OpenFOAM's fused multiply-add forms for selected"
        " operations"
    );

    #include "setRootCase.H"
    #include "createTime.H"

    const instantList times = timeSelector::select0(runTime, args);
    runTime.setTime(times.last(), times.size() - 1);

    #include "createMesh.H"

    FatalError.throwExceptions();
    FatalIOError.throwExceptions();

    try
    {

    const bool synthetic = args.optionFound("synthetic");
    const word TName = args.optionLookupOrDefault<word>("T", "T");
    const word UName = args.optionLookupOrDefault<word>("U", "U");
    const word pName = args.optionLookupOrDefault<word>("p", "p");
    const word phiName = args.optionLookupOrDefault<word>("phi", "phi");
    const double tolerance =
        args.optionLookupOrDefault<scalar>("tolerance", 1e-14);

    const bool bitwise = std::string(gpufv::coreBuildFlavour()) == "oracle";

    Info<< "gpuFVOracle: core " << gpufv::coreVersion() << " ("
        << gpufv::coreBuildFlavour() << "), mesh " << mesh.nCells()
        << " cells, time " << runTime.name() << ", deltaT "
        << runTime.deltaTValue() << ", "
        << (synthetic ? "synthetic" : "case") << " fields" << nl
        << "acceptance: "
        << (bitwise ? std::string("bitwise identical")
                    : fmt("max |gpu - ref|/max|ref| <= %g", tolerance)).c_str()
        << nl << endl;


    // Normalised coordinates for the analytic fields
    const boundBox& bb = mesh.bounds();
    const vector span = bb.span();
    auto xi = [&](const vector& c)
    {
        vector r = c - bb.min();
        for (direction d = 0; d < 3; d++)
        {
            r[d] = span[d] > 0 ? r[d]/span[d] : 0;
        }
        return r;
    };


    // * * * * * * * * * * * * * * * Case fields  * * * * * * * * * * * * * //

    // The density the boundary conditions use (totalPressure): read, or,
    // for initial states that have none, generated
    autoPtr<volScalarField> rhoPtr;
    if (args.optionFound("rho"))
    {
        IOobject rhoIo
        (
            args.optionRead<word>("rho"), runTime.name(), mesh,
            IOobject::READ_IF_PRESENT, IOobject::NO_WRITE
        );
        if (rhoIo.headerOk())
        {
            rhoPtr.reset(new volScalarField(rhoIo, mesh));
        }
        else
        {
            rhoPtr.reset
            (
                new volScalarField
                (
                    rhoIo, mesh, dimensionedScalar(dimDensity, 1),
                    calculatedFvPatchScalarField::typeName
                )
            );
            volScalarField& rho = rhoPtr();
            forAll(rho, i)
            {
                rho[i] = 1000 + 500*Foam::sin(3*mesh.C()[i].z()/mesh.bounds().span().z());
            }
            setPatches
            (
                rho,
                [&](const vector& c)
                {
                    return 1000 + 500*Foam::sin(3*c.z()/mesh.bounds().span().z());
                }
            );
            Info<< "rho: not found, generated" << endl;
        }
    }

    volVectorField U
    (
        IOobject(UName, runTime.name(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE),
        mesh
    );

    surfaceScalarField phi
    (
        IOobject
        (
            phiName, runTime.name(), mesh,
            IOobject::READ_IF_PRESENT, IOobject::NO_WRITE
        ),
        fvc::flux(U)
    );

    volScalarField T
    (
        IOobject(TName, runTime.name(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE),
        mesh
    );

    volScalarField p
    (
        IOobject(pName, runTime.name(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE),
        mesh
    );

    const volVectorField& C = mesh.C();
    const surfaceVectorField& Cf = mesh.Cf();

    // fixedFluxPressure needs its gradient set for the current time step
    // (constrainPressure does it in solvers): keep the current gradient
    forAll(p.boundaryField(), patchi)
    {
        if (isA<fixedFluxPressureFvPatchScalarField>(p.boundaryField()[patchi]))
        {
            fixedFluxPressureFvPatchScalarField& ffp =
                refCast<fixedFluxPressureFvPatchScalarField>
                (
                    p.boundaryFieldRef()[patchi]
                );
            ffp.updateCoeffs(scalarField(ffp.gradient()));
        }
    }

    if (synthetic)
    {
        forAll(U, i)
        {
            const vector x = xi(C[i]);
            U[i] = vector
            (
                0.5 + Foam::sin(2*x.y()),
                0.3*Foam::cos(3*x.x()) - 0.1,
                0.2*Foam::sin(4*x.z())*Foam::cos(x.x())
            );
        }
        forAll(T, i)
        {
            const vector x = xi(C[i]);
            T[i] =
                300 + 50*Foam::sin(3*x.x())*Foam::cos(2*x.y()) + 20*x.z()
              + 5*x.x()*x.y();
        }
        forAll(p, i)
        {
            const vector x = xi(C[i]);
            p[i] = 1 + 0.5*x.x()*x.y() + Foam::sin(2*x.z());
        }

        // A flux that is not divergence free and changes sign
        phi = fvc::flux(U);
        forAll(phi, f)
        {
            phi[f] += 0.05*mesh.magSf()[f]*Foam::sin(7*xi(Cf[f]).x());
        }
        forAll(phi.boundaryField(), patchi)
        {
            fvsPatchScalarField& pphi = phi.boundaryFieldRef()[patchi];
            const vectorField& pCf = Cf.boundaryField()[patchi];
            const scalarField& pMagSf = mesh.magSf().boundaryField()[patchi];
            forAll(pphi, i)
            {
                pphi[i] += 0.05*pMagSf[i]*Foam::sin(7*xi(pCf[i]).x());
            }
        }

        U.correctBoundaryConditions();
        T.correctBoundaryConditions();
        p.correctBoundaryConditions();
    }
    else
    {
        // As in a solver step, the boundary conditions' coefficients
        // (valueFraction of inletOutlet-type conditions, totalPressure)
        // are brought up to date with the current flux before use
        U.correctBoundaryConditions();
        T.correctBoundaryConditions();
        p.correctBoundaryConditions();
    }


    // * * * * * * * * * * * * * Generated fields * * * * * * * * * * * * * //

    auto newScalar = [&]
    (
        const word& name,
        const dimensionSet& dims,
        const word& patchType,
        const std::function<scalar(const vector&)>& f
    )
    {
        volScalarField* vf = new volScalarField
        (
            IOobject(name, runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
            mesh,
            dimensionedScalar(dims, 0),
            patchType
        );
        forAll(*vf, i)
        {
            (*vf)[i] = f(xi(C[i]));
        }
        if (patchType == calculatedFvPatchScalarField::typeName)
        {
            setPatches(*vf, [&](const vector& c) { return f(xi(c)); });
        }
        else
        {
            vf->correctBoundaryConditions();
        }
        return autoPtr<volScalarField>(vf);
    };

    const word calc = calculatedFvPatchScalarField::typeName;

    autoPtr<volScalarField> rhoC = newScalar
    (
        "rhoC", dimless, calc,
        [](const vector& x) { return 1.2 + 0.3*Foam::cos(5*x.x() + x.z()); }
    );
    autoPtr<volScalarField> gammaC = newScalar
    (
        "gammaC", dimArea/dimTime, calc,
        [](const vector& x) { return 0.8 + 0.4*Foam::sin(4*x.y() + x.x()); }
    );
    autoPtr<volScalarField> suT = newScalar
    (
        "suT", T.dimensions()/dimTime, calc,
        [](const vector& x) { return 3*Foam::sin(2*x.x() + x.y()); }
    );
    autoPtr<volScalarField> spC = newScalar
    (
        "spC", dimless/dimTime, calc,
        [](const vector& x) { return Foam::sin(6*x.x())*Foam::cos(3*x.z()) + 0.1; }
    );
    autoPtr<volScalarField> q = newScalar
    (
        "q", dimless, zeroGradientFvPatchScalarField::typeName,
        [](const vector& x) { return Foam::cos(2*x.x()) + x.y(); }
    );

    volVectorField suU
    (
        IOobject("suU", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh,
        dimensionedVector(U.dimensions()/dimTime, Zero),
        calc
    );
    {
        auto f = [&](const vector& c)
        {
            const vector x = xi(c);
            return vector(Foam::sin(x.y()), 2*Foam::cos(3*x.z()), x.x() - 0.5);
        };
        forAll(suU, i)
        {
            suU[i] = f(C[i]);
        }
        setPatches(suU, f);
    }

    const surfaceScalarField gammaCf("gammaCf", 1.1*fvc::interpolate(gammaC()));

    // Inputs of the surface and tensor operators, uploaded from OpenFOAM
    const surfaceScalarField Tf("Tf", fvc::interpolate(T));
    const surfaceVectorField Uf("Uf", fvc::interpolate(U));
    volTensorField gradU
    (
        IOobject("gradU", runTime.name(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
        mesh,
        dimensionedTensor(U.dimensions()/dimLength, Zero),
        calc
    );
    gradU == fvc::grad(U);


    // Old-time values (oldTime() creates them as copies)
    {
        volScalarField& T0 = T.oldTimeRef();
        T0.primitiveFieldRef() = 0.97*T.primitiveField() + 1.0;
        forAll(T0.boundaryField(), patchi)
        {
            T0.boundaryFieldRef()[patchi] == 0.97*T.boundaryField()[patchi] + 1.0;
        }

        volVectorField& U0 = U.oldTimeRef();
        const vector dU(0.01, -0.02, 0.005);
        U0.primitiveFieldRef() = 0.9*U.primitiveField() + dU;
        forAll(U0.boundaryField(), patchi)
        {
            U0.boundaryFieldRef()[patchi] == 0.9*U.boundaryField()[patchi] + dU;
        }

        surfaceScalarField& phi0 = phi.oldTimeRef();
        phi0.primitiveFieldRef() =
            0.9*phi.primitiveField() + 0.02*mesh.magSf().primitiveField();
        forAll(phi0.boundaryField(), patchi)
        {
            phi0.boundaryFieldRef()[patchi] ==
                0.9*phi.boundaryField()[patchi]
              + 0.02*mesh.magSf().boundaryField()[patchi];
        }

        volScalarField& rho0 = rhoC->oldTimeRef();
        rho0.primitiveFieldRef() = 0.95*rhoC->primitiveField() + 0.01;
        forAll(rho0.boundaryField(), patchi)
        {
            rho0.boundaryFieldRef()[patchi] ==
                0.95*rhoC->boundaryField()[patchi] + 0.01;
        }
    }

    mesh.schemes().setFluxRequired(T.name());
    mesh.schemes().setFluxRequired(p.name());
    mesh.schemes().setFluxRequired(q->name());


    // * * * * * * * * * * * * * * * GPU engine * * * * * * * * * * * * * * //

    gpufv::EngineOptions engineOptions;
    // The operators against OpenFOAM: the FP64 path, whatever
    // GPUFV_FP32_KERNELS says
    engineOptions.fp32Kernels = 0;
    const word backend =
        args.optionLookupOrDefault<word>("meshBackend", "unstructured");
    if (backend == "structured")
    {
        engineOptions.meshBackend = gpufv::MeshBackend::structured;
    }
    else if (backend != "unstructured")
    {
        FatalErrorInFunction
            << "-meshBackend: unstructured or structured, not " << backend
            << exit(FatalError);
    }
    Info<< "mesh backend: " << backend << nl << endl;
    std::unique_ptr<gpufv::Engine> engine = gpufv::Engine::create(engineOptions);
    gpuFV::meshAdapter meshView(mesh);
    engine->setMesh(meshView.view());
    gpuFV::uploadSchemes(*engine, mesh);
    gpuFV::uploadFluxRequired
    (
        *engine, mesh, wordList({T.name(), U.name(), p.name(), q->name()})
    );
    engine->setDeltaT(runTime.deltaTValue(), runTime.deltaT0Value());

    auto upload = [&](const auto& f)
    {
        return engine->addField(gpuFV::fieldUpload(f).view());
    };

    if (rhoPtr.valid())
    {
        upload(rhoPtr());
    }
    const int phiId = upload(phi);
    engine->setOldTime(phiId, upload(phi.oldTime()));
    const int UId = upload(U);
    engine->setOldTime(UId, upload(U.oldTime()));
    const int TId = upload(T);
    engine->setOldTime(TId, upload(T.oldTime()));
    upload(p);
    const int rhoCId = upload(rhoC());
    engine->setOldTime(rhoCId, upload(rhoC->oldTime()));
    upload(gammaC());
    upload(gammaCf);
    upload(suT());
    upload(suU);
    upload(spC());
    upload(q());
    upload(Tf);
    upload(Uf);
    upload(gradU);

    // * * * * * * * * * Diagnosis of OpenFOAM's fused forms * * * * * * * * //
    //  Recompute selected operations on the host from OpenFOAM's own
    //  intermediates with explicit fma variants, and count the values each
    //  variant reproduces differently from OpenFOAM.

    if (args.optionFound("diagnose"))
    {
        auto same = [](double a, double b) { return a == b; };
        auto dA = [](double a0, double a1, double a2, double b0, double b1, double b2)
        { return std::fma(a2, b2, std::fma(a0, b0, a1*b1)); };
        auto dB = [](double a0, double a1, double a2, double b0, double b1, double b2)
        { return std::fma(a2, b2, std::fma(a1, b1, a0*b0)); };
        auto dN = [](double a0, double a1, double a2, double b0, double b1, double b2)
        { volatile double p0 = a0*b0, p1 = a1*b1, p2 = a2*b2; return (p0 + p1) + p2; };

        // reconstruct: inv(surfaceSum(SfHat*Sf)) & surfaceSum(SfHat*phi)
        {
            const surfaceVectorField SfHat(mesh.Sf()/mesh.magSf());
            const tensorField invT(inv(fvc::surfaceSum(SfHat*mesh.Sf())()));
            const vectorField sum(fvc::surfaceSum(SfHat*phi)());
            const volVectorField rec(fvc::reconstruct(phi));
            long mA = 0, mB = 0, mN = 0;
            forAll(rec, c)
            {
                const tensor& t = invT[c];
                const vector& v = sum[c];
                for (direction i = 0; i < 3; i++)
                {
                    const double r = rec[c][i];
                    mA += !same(r, dA(t[3*i], t[3*i+1], t[3*i+2], v.x(), v.y(), v.z()));
                    mB += !same(r, dB(t[3*i], t[3*i+1], t[3*i+2], v.x(), v.y(), v.z()));
                    mN += !same(r, dN(t[3*i], t[3*i+1], t[3*i+2], v.x(), v.y(), v.z()));
                }
            }
            Info<< "diagnose reconstruct T&v: A " << mA << " B " << mB
                << " N " << mN << " of " << 3*rec.size() << endl;
        }

        // Boundary flux pSf & U.bf: which faces does each form reproduce?
        {
            const surfaceScalarField fl(fvc::flux(U));
            forAll(mesh.boundary(), p)
            {
                const vectorField& Sf = mesh.Sf().boundaryField()[p];
                const vectorField& Ub = U.boundaryField()[p];
                const scalarField& r = fl.boundaryField()[p];
                const label n = Sf.size();
                std::string missA, missB;
                forAll(Sf, i)
                {
                    const double a = dA(Sf[i].x(), Sf[i].y(), Sf[i].z(), Ub[i].x(), Ub[i].y(), Ub[i].z());
                    const double b = dB(Sf[i].x(), Sf[i].y(), Sf[i].z(), Ub[i].x(), Ub[i].y(), Ub[i].z());
                    if (!same(r[i], a)) missA += " " + std::to_string(i);
                    if (!same(r[i], b)) missB += " " + std::to_string(i);
                }
                Info<< "diagnose boundary flux patch " << mesh.boundary()[p].name()
                    << " size " << n << ": A misses [" << missA.c_str()
                    << " ], B misses [" << missB.c_str() << " ]" << endl;
            }
        }

        // faceH: Upper*psi[u] - Lower*psi[l] (+ face-flux correction)
        {
            fvScalarMatrix M(fvm::laplacian(gammaCf, q()));
            const lduMatrix& L = M;
            const scalarField& lo = L.lower();
            const scalarField& up = L.upper();
            const scalarField& psi = q();
            const scalarField ffc(M.faceFluxCorrectionPtr()->primitiveField());
            const surfaceScalarField fl(M.flux());
            long m1 = 0, m2 = 0, m3 = 0;
            forAll(lo, f)
            {
                const double pu = psi[mesh.neighbour()[f]];
                const double pl = psi[mesh.owner()[f]];
                volatile double a = up[f]*pu, b = lo[f]*pl;
                m1 += !same(fl[f], std::fma(up[f], pu, -(lo[f]*pl)) + ffc[f]);
                m2 += !same(fl[f], std::fma(-lo[f], pl, up[f]*pu) + ffc[f]);
                m3 += !same(fl[f], (a - b) + ffc[f]);
            }
            Info<< "diagnose faceH: fma(U,pu,-L*pl) " << m1 << " fma(-L,pl,U*pu) "
                << m2 << " none " << m3 << " of " << lo.size() << endl;
        }

        // linearInterpolate (fvc::average(vf)) vs fvc::interpolate
        {
            const surfaceScalarField li(linearInterpolate(T));
            const surfaceScalarField fi(fvc::interpolate(T));
            const surfaceScalarField& w = mesh.weights();
            long d = 0, mF = 0, mN = 0, m2 = 0;
            forAll(li, f)
            {
                const double P = T[mesh.owner()[f]], N = T[mesh.neighbour()[f]];
                volatile double t = w[f]*(P - N);
                volatile double a = w[f]*P, b = (1 - w[f])*N;
                d += !same(li[f], fi[f]);
                mF += !same(li[f], std::fma(w[f], P - N, N));
                mN += !same(li[f], t + N);
                m2 += !same(li[f], a + b);
            }
            const volScalarField av(fvc::average(T));
            const volScalarField av2(fvc::average(li));
            long da = 0;
            forAll(av, c) da += !same(av[c], av2[c]);
            Info<< "diagnose linearInterpolate vs interpolate: " << d
                << " differ; fma " << mF << " none " << mN << " 2-weight " << m2
                << "; average(T) vs average(linearInterpolate(T)): " << da
                << endl;
        }

        // Vector H: lduMatrix::H fused (fma(-L, psi, H)) or not
        {
            const word divU = "divLinearUpwind(" + phi.name() + "," + U.name() + ")";
            fvVectorMatrix M
            (
                fvm::ddt(U) + fvm::div(phi, U, divU) - fvm::laplacian(gammaC(), U)
            );
            const volVectorField H(M.H());
            const lduMatrix& L = M;
            const scalarField& lo = L.lower();
            const scalarField& up = L.upper();
            const labelUList& own = mesh.owner();
            const labelUList& nei = mesh.neighbour();
            for (int variant = 0; variant < 2; variant++)
            {
                vectorField Hpsi(mesh.nCells(), Zero);
                forAll(lo, f)
                {
                    for (direction d = 0; d < 3; d++)
                    {
                        if (variant == 0)
                        {
                            Hpsi[nei[f]][d] = std::fma(-lo[f], U[own[f]][d], Hpsi[nei[f]][d]);
                            Hpsi[own[f]][d] = std::fma(-up[f], U[nei[f]][d], Hpsi[own[f]][d]);
                        }
                        else
                        {
                            volatile double a = lo[f]*U[own[f]][d];
                            Hpsi[nei[f]][d] = Hpsi[nei[f]][d] - a;
                            volatile double b = up[f]*U[nei[f]][d];
                            Hpsi[own[f]][d] = Hpsi[own[f]][d] - b;
                        }
                    }
                }
                // H = bd*psi + (Hpsi + source) + boundary source, / V
                vectorField Hh(mesh.nCells(), Zero);
                for (direction d = 0; d < 3; d++)
                {
                    scalarField bd(mesh.nCells(), 0.0);
                    forAll(M.internalCoeffs(), p)
                    {
                        const labelUList& fc = mesh.boundary()[p].faceCells();
                        forAll(fc, i) bd[fc[i]] += M.internalCoeffs()[p][i][d];
                    }
                    bd.negate();
                    forAll(M.internalCoeffs(), p)
                    {
                        const labelUList& fc = mesh.boundary()[p].faceCells();
                        forAll(fc, i) bd[fc[i]] += cmptAv(M.internalCoeffs()[p][i]);
                    }
                    forAll(Hh, c)
                    {
                        volatile double t = bd[c]*U[c][d];
                        Hh[c][d] = t;
                    }
                }
                forAll(Hh, c)
                {
                    const vector s = Hpsi[c] + M.source()[c];
                    Hh[c] += s;
                }
                forAll(M.boundaryCoeffs(), p)
                {
                    const labelUList& fc = mesh.boundary()[p].faceCells();
                    forAll(fc, i) Hh[fc[i]] += M.boundaryCoeffs()[p][i];
                }
                long m = 0;
                forAll(Hh, c)
                {
                    const vector hv = Hh[c]/mesh.V()[c];
                    for (direction d = 0; d < 3; d++) m += !same(H[c][d], hv[d]);
                }
                Info<< "diagnose vector H, lduH " << (variant ? "unfused" : "fused")
                    << ": " << m << " of " << 3*H.size() << endl;
            }
        }
        return 0;
    }

    Oracle o(mesh, *engine, bitwise, tolerance);

    Info<< fmt
    (
        "  %-34s %-15s %10s %10s  %10s  %10s",
        "test", "part", "values", "differ", "max abs", "max rel"
    ).c_str() << endl;


    // * * * * * * * * * * * * * * * * fvc tests * * * * * * * * * * * * * //

    auto gfvc = [&]
    (
        const gpufv::Fvc op,
        const std::string& test,
        const word& field,
        const word& flux = word::null,
        const word& coeff = word::null,
        const std::string& scheme = std::string()
    )
    {
        const std::string result = "gpu:" + test;
        gpufv::FvcCall c;
        c.op = op;
        c.result = result.c_str();
        c.field = field.c_str();
        c.flux = flux.empty() ? nullptr : flux.c_str();
        c.coeff = coeff.empty() ? nullptr : coeff.c_str();
        c.scheme = scheme.empty() ? nullptr : scheme.c_str();
        return engine->fvc(c);
    };

    using gpufv::Fvc;
    const word& Tn = T.name();
    const word& Un = U.name();
    const word& phin = phi.name();
    auto named = [](const std::string& op, const word& f)
    {
        return op + "(" + f + ")";
    };

    Info<< "fvc" << endl;

    run(o, "interpolate(T)", [&]
    {
        o.field("interpolate(T)", gfvc(Fvc::interpolate, "interpolate(T)", Tn),
            fvc::interpolate(T)());
    });
    run(o, "interpolate(U)", [&]
    {
        o.field("interpolate(U)", gfvc(Fvc::interpolate, "interpolate(U)", Un),
            fvc::interpolate(U)());
    });
    for (const char* s : {"interpolateUpwind", "interpolateLinearUpwind", "interpolateVanLeer"})
    {
        const std::string t = std::string(s) + "(T)";
        run(o, t, [&]
        {
            const std::string name = named(s, Tn);
            o.field(t, gfvc(Fvc::interpolate, t, Tn, word::null, word::null, name),
                fvc::interpolate(T, name)());
        });
    }
    run(o, "interpolateLinearUpwind(U)", [&]
    {
        const std::string name = named("interpolateLinearUpwind", Un);
        o.field("interpolateLinearUpwind(U)",
            gfvc(Fvc::interpolate, "interpolateLinearUpwind(U)", Un, word::null,
                word::null, name),
            fvc::interpolate(U, name)());
    });
    run(o, "flux(U)", [&]
    {
        o.field("flux(U)", gfvc(Fvc::flux, "flux(U)", Un), fvc::flux(U)());
    });
    run(o, "snGrad(T)", [&]
    {
        o.field("snGrad(T)", gfvc(Fvc::snGrad, "snGrad(T)", Tn), fvc::snGrad(T)());
    });
    run(o, "snGrad(U)", [&]
    {
        o.field("snGrad(U)", gfvc(Fvc::snGrad, "snGrad(U)", Un), fvc::snGrad(U)());
    });
    run(o, "snGradUncorrected(T)", [&]
    {
        const std::string name = named("snGradUncorrected", Tn);
        o.field("snGradUncorrected(T)",
            gfvc(Fvc::snGrad, "snGradUncorrected(T)", Tn, word::null, word::null, name),
            fvc::snGrad(T, name)());
    });
    run(o, "grad(T)", [&]
    {
        o.field("grad(T)", gfvc(Fvc::grad, "grad(T)", Tn), fvc::grad(T)());
    });
    run(o, "grad(U)", [&]
    {
        o.field("grad(U)", gfvc(Fvc::grad, "grad(U)", Un), fvc::grad(U)());
    });
    run(o, "div(phi)", [&]
    {
        o.field("div(phi)", gfvc(Fvc::div, "div(phi)", phin), fvc::div(phi)());
    });
    run(o, "surfaceIntegrate(phi)", [&]
    {
        o.field("surfaceIntegrate(phi)",
            gfvc(Fvc::surfaceIntegrate, "surfaceIntegrate(phi)", phin),
            fvc::surfaceIntegrate(phi)());
    });
    run(o, "surfaceSum(phi)", [&]
    {
        o.field("surfaceSum(phi)", gfvc(Fvc::surfaceSum, "surfaceSum(phi)", phin),
            fvc::surfaceSum(phi)());
    });
    run(o, "surfaceSum(Uf)", [&]
    {
        o.field("surfaceSum(Uf)", gfvc(Fvc::surfaceSum, "surfaceSum(Uf)", "Uf"),
            fvc::surfaceSum(Uf)());
    });
    run(o, "divVol(U)", [&]
    {
        const std::string name = named("divVol", Un);
        o.field("divVol(U)",
            gfvc(Fvc::divVol, "divVol(U)", Un, word::null, word::null, name),
            fvc::div(U, name)());
    });
    run(o, "divVol(gradU)", [&]
    {
        o.field("divVol(gradU)",
            gfvc(Fvc::divVol, "divVol(gradU)", "gradU", word::null, word::null,
                "divVol(gradU)"),
            fvc::div(gradU, "divVol(gradU)")());
    });
    for (const char* s : {"divLinear", "divUpwind", "divLinearUpwind", "divVanLeer"})
    {
        const std::string t = std::string(s) + "(phi,T)";
        run(o, t, [&]
        {
            const std::string name = std::string(s) + "(" + phin + "," + Tn + ")";
            o.field(t, gfvc(Fvc::divFlux, t, Tn, phin, word::null, name),
                fvc::div(phi, T, name)());
        });
    }
    for (const char* s : {"divLinear", "divLinearUpwind"})
    {
        const std::string t = std::string(s) + "(phi,U)";
        run(o, t, [&]
        {
            const std::string name = std::string(s) + "(" + phin + "," + Un + ")";
            o.field(t, gfvc(Fvc::divFlux, t, Un, phin, word::null, name),
                fvc::div(phi, U, name)());
        });
    }
    run(o, "reconstruct(phi)", [&]
    {
        o.field("reconstruct(phi)", gfvc(Fvc::reconstruct, "reconstruct(phi)", phin),
            fvc::reconstruct(phi)());
    });
    run(o, "average(Tf)", [&]
    {
        o.field("average(Tf)", gfvc(Fvc::average, "average(Tf)", "Tf"),
            fvc::average(Tf)());
    });
    run(o, "average(T)", [&]
    {
        o.field("average(T)", gfvc(Fvc::averageVol, "average(T)", Tn),
            fvc::average(T)());
    });
    // Metal B's surface fraction (Phase 9): rounded in both core builds,
    // so 0 values differ in either; the double average also checks the
    // boundary values the second pass interpolates
    run(o, "averageRounded(T)", [&]
    {
        o.field("averageRounded(T)",
            gfvc(Fvc::averageVolRounded, "averageRounded(T)", Tn),
            fvc::average(T)());
    });
    run(o, "average(average(T))", [&]
    {
        gfvc(Fvc::averageVolRounded, "averageRounded(T)", Tn);
        o.field("average(average(T))",
            gfvc
            (
                Fvc::averageVolRounded, "average(average(T))",
                word("gpu:averageRounded(T)")
            ),
            fvc::average(fvc::average(T))());
    });
    run(o, "ddt(T)", [&]
    {
        o.field("ddt(T)", gfvc(Fvc::ddt, "ddt(T)", Tn), fvc::ddt(T)());
    });
    run(o, "ddt(rhoC,T)", [&]
    {
        o.field("ddt(rhoC,T)", gfvc(Fvc::ddt, "ddt(rhoC,T)", Tn, word::null, "rhoC"),
            fvc::ddt(rhoC(), T)());
    });
    run(o, "ddt(U)", [&]
    {
        o.field("ddt(U)", gfvc(Fvc::ddt, "ddt(U)", Un), fvc::ddt(U)());
    });
    run(o, "ddtCorr(U,phi)", [&]
    {
        o.field("ddtCorr(U,phi)", gfvc(Fvc::ddtCorr, "ddtCorr(U,phi)", Un, phin),
            fvc::ddtCorr(U, phi)());
    });


    // * * * * * * * * * * * * * * * * fvm tests * * * * * * * * * * * * * //

    auto fvmc = [&]
    (
        const gpufv::Fvm op,
        const word& field,
        const word& flux = word::null,
        const word& coeff = word::null,
        const scalar coeffValue = 1,
        const std::string& scheme = std::string()
    )
    {
        gpufv::FvmCall c;
        c.op = op;
        c.field = field.c_str();
        c.flux = flux.empty() ? nullptr : flux.c_str();
        c.coeff = coeff.empty() ? nullptr : coeff.c_str();
        c.coeffValue = coeffValue;
        c.scheme = scheme.empty() ? nullptr : scheme.c_str();
        return engine->fvm(c);
    };

    using gpufv::Fvm;

    // Compare and release a GPU matrix
    auto checkM = [&](const std::string& test, const int id, auto& M)
    {
        o.matrix(test, id, M);
        engine->destroyMatrix(id);
    };

    Info<< nl << "fvm" << endl;

    run(o, "fvm::ddt(T)", [&]
    {
        fvScalarMatrix M(fvm::ddt(T));
        checkM("fvm::ddt(T)", fvmc(Fvm::ddt, Tn), M);
    });
    run(o, "fvm::ddt(rhoC,T)", [&]
    {
        fvScalarMatrix M(fvm::ddt(rhoC(), T));
        checkM("fvm::ddt(rhoC,T)", fvmc(Fvm::ddt, Tn, word::null, "rhoC"), M);
    });
    run(o, "fvm::ddt(2.5,T)", [&]
    {
        fvScalarMatrix M(fvm::ddt(dimensionedScalar(dimless, 2.5), T));
        checkM("fvm::ddt(2.5,T)", fvmc(Fvm::ddt, Tn, word::null, word::null, 2.5), M);
    });
    run(o, "fvm::ddt(U)", [&]
    {
        fvVectorMatrix M(fvm::ddt(U));
        checkM("fvm::ddt(U)", fvmc(Fvm::ddt, Un), M);
    });

    run(o, "fvm::laplacian(T)", [&]
    {
        fvScalarMatrix M(fvm::laplacian(T));
        checkM("fvm::laplacian(T)", fvmc(Fvm::laplacian, Tn), M);
    });
    run(o, "fvm::laplacian(gammaC,T)", [&]
    {
        fvScalarMatrix M(fvm::laplacian(gammaC(), T));
        checkM("fvm::laplacian(gammaC,T)",
            fvmc(Fvm::laplacian, Tn, word::null, "gammaC"), M);
    });
    run(o, "fvm::laplacian(gammaCf,T)", [&]
    {
        fvScalarMatrix M(fvm::laplacian(gammaCf, T));
        checkM("fvm::laplacian(gammaCf,T)",
            fvmc(Fvm::laplacian, Tn, word::null, "gammaCf"), M);
    });
    run(o, "fvm::laplacian(0.7,T)", [&]
    {
        fvScalarMatrix M
        (
            fvm::laplacian(dimensionedScalar("DT", dimArea/dimTime, 0.7), T)
        );
        checkM("fvm::laplacian(0.7,T)",
            fvmc(Fvm::laplacian, Tn, word::null, word::null, 0.7,
                "laplacian(DT," + Tn + ")"), M);
    });
    run(o, "fvm::laplacianUncorrected(T)", [&]
    {
        const std::string name = "laplacianUncorrected(gammaC," + Tn + ")";
        fvScalarMatrix M(fvm::laplacian(gammaC(), T, name));
        checkM("fvm::laplacianUncorrected(T)",
            fvmc(Fvm::laplacian, Tn, word::null, "gammaC", 1, name), M);
    });
    run(o, "fvm::laplacian(gammaC,U)", [&]
    {
        fvVectorMatrix M(fvm::laplacian(gammaC(), U));
        checkM("fvm::laplacian(gammaC,U)",
            fvmc(Fvm::laplacian, Un, word::null, "gammaC"), M);
    });
    run(o, "fvm::laplacian(gammaCf,p)", [&]
    {
        fvScalarMatrix M(fvm::laplacian(gammaCf, p));
        checkM("fvm::laplacian(gammaCf,p)",
            fvmc(Fvm::laplacian, p.name(), word::null, "gammaCf"), M);
    });

    for (const char* s : {"divLinear", "divUpwind", "divLinearUpwind", "divVanLeer"})
    {
        const std::string t = std::string("fvm::") + s + "(phi,T)";
        run(o, t, [&]
        {
            const std::string name = std::string(s) + "(" + phin + "," + Tn + ")";
            fvScalarMatrix M(fvm::div(phi, T, name));
            checkM(t, fvmc(Fvm::div, Tn, phin, word::null, 1, name), M);
        });
    }
    for (const char* s : {"divLinear", "divLinearUpwind"})
    {
        const std::string t = std::string("fvm::") + s + "(phi,U)";
        run(o, t, [&]
        {
            const std::string name = std::string(s) + "(" + phin + "," + Un + ")";
            fvVectorMatrix M(fvm::div(phi, U, name));
            checkM(t, fvmc(Fvm::div, Un, phin, word::null, 1, name), M);
        });
    }

    run(o, "fvm::Sp(spC,T)", [&]
    {
        fvScalarMatrix M(fvm::Sp(spC(), T));
        checkM("fvm::Sp(spC,T)", fvmc(Fvm::Sp, Tn, word::null, "spC"), M);
    });
    run(o, "fvm::Sp(1.3,T)", [&]
    {
        fvScalarMatrix M(fvm::Sp(dimensionedScalar(dimless/dimTime, 1.3), T));
        checkM("fvm::Sp(1.3,T)", fvmc(Fvm::Sp, Tn, word::null, word::null, 1.3), M);
    });
    run(o, "fvm::Su(suT,T)", [&]
    {
        fvScalarMatrix M(fvm::Su(suT(), T));
        checkM("fvm::Su(suT,T)", fvmc(Fvm::Su, Tn, word::null, "suT"), M);
    });
    run(o, "fvm::SuSp(spC,T)", [&]
    {
        fvScalarMatrix M(fvm::SuSp(spC(), T));
        checkM("fvm::SuSp(spC,T)", fvmc(Fvm::SuSp, Tn, word::null, "spC"), M);
    });
    run(o, "fvm::SuSp(spC,U)", [&]
    {
        fvVectorMatrix M(fvm::SuSp(spC(), U));
        checkM("fvm::SuSp(spC,U)", fvmc(Fvm::SuSp, Un, word::null, "spC"), M);
    });


    // * * * * * * * * * * * * * * Matrix algebra * * * * * * * * * * * * * //

    Info<< nl << "fvMatrix" << endl;

    const std::string divT = "divLinearUpwind(" + phin + "," + Tn + ")";
    const std::string divU = "divLinearUpwind(" + phin + "," + Un + ")";

    // Scalar transport equation: ddt + div - laplacian == su, relax, A, H,
    // H1 and flux
    run(o, "TEqn", [&]
    {
        fvScalarMatrix TEqn
        (
            fvm::ddt(rhoC(), T)
          + fvm::div(phi, T, divT)
          - fvm::laplacian(gammaC(), T)
         == suT()
        );

        const int id = fvmc(Fvm::ddt, Tn, word::null, "rhoC");
        const int d = fvmc(Fvm::div, Tn, phin, word::null, 1, divT);
        engine->matrixAdd(id, d);
        engine->destroyMatrix(d);
        const int l = fvmc(Fvm::laplacian, Tn, word::null, "gammaC");
        engine->matrixSubtract(id, l);
        engine->destroyMatrix(l);
        engine->matrixAddSource(id, "suT", -1);
        o.matrix("TEqn", id, TEqn);

        TEqn.relax(0.7);
        engine->matrixRelax(id, 0.7);
        o.matrix("TEqn.relax(0.7)", id, TEqn);

        o.field("TEqn.A()", engine->matrixField(id, gpufv::MatrixField::A, "gpu:TEqn.A"),
            TEqn.A()());
        o.field("TEqn.H()", engine->matrixField(id, gpufv::MatrixField::H, "gpu:TEqn.H"),
            TEqn.H()());
        o.field("TEqn.H1()", engine->matrixField(id, gpufv::MatrixField::H1, "gpu:TEqn.H1"),
            TEqn.H1()());
        o.field("TEqn.flux()",
            engine->matrixField(id, gpufv::MatrixField::flux, "gpu:TEqn.flux"),
            TEqn.flux()(), o.fluxOperandScale(TEqn));
        engine->destroyMatrix(id);
    });

    // Vector equation
    run(o, "UEqn", [&]
    {
        fvVectorMatrix UEqn
        (
            fvm::ddt(U)
          + fvm::div(phi, U, divU)
          - fvm::laplacian(gammaC(), U)
          + fvm::SuSp(spC(), U)
         == suU
        );

        const int id = fvmc(Fvm::ddt, Un);
        const int d = fvmc(Fvm::div, Un, phin, word::null, 1, divU);
        engine->matrixAdd(id, d);
        engine->destroyMatrix(d);
        const int l = fvmc(Fvm::laplacian, Un, word::null, "gammaC");
        engine->matrixSubtract(id, l);
        engine->destroyMatrix(l);
        const int s = fvmc(Fvm::SuSp, Un, word::null, "spC");
        engine->matrixAdd(id, s);
        engine->destroyMatrix(s);
        engine->matrixAddSource(id, "suU", -1);
        o.matrix("UEqn", id, UEqn);

        UEqn.relax(0.9);
        engine->matrixRelax(id, 0.9);
        o.matrix("UEqn.relax(0.9)", id, UEqn);

        o.field("UEqn.A()", engine->matrixField(id, gpufv::MatrixField::A, "gpu:UEqn.A"),
            UEqn.A()());
        o.field("UEqn.H()", engine->matrixField(id, gpufv::MatrixField::H, "gpu:UEqn.H"),
            UEqn.H()());
        o.field("UEqn.H1()", engine->matrixField(id, gpufv::MatrixField::H1, "gpu:UEqn.H1"),
            UEqn.H1()());
        engine->destroyMatrix(id);
    });

    // Symmetric += asymmetric, and negation
    run(o, "laplacian + div", [&]
    {
        fvScalarMatrix M(fvm::laplacian(gammaC(), T) + fvm::div(phi, T, divT));
        const int id = fvmc(Fvm::laplacian, Tn, word::null, "gammaC");
        const int d = fvmc(Fvm::div, Tn, phin, word::null, 1, divT);
        engine->matrixAdd(id, d);
        engine->destroyMatrix(d);
        checkM("laplacian + div", id, M);
    });
    run(o, "-laplacian(q)", [&]
    {
        fvScalarMatrix M(-fvm::laplacian(gammaCf, q()));
        const int id = fvmc(Fvm::laplacian, q->name(), word::null, "gammaCf");
        engine->matrixNegate(id);
        checkM("-laplacian(q)", id, M);
    });

    // Pressure-like equations: setReference (q needs one, p does not)
    run(o, "qEqn.setReference", [&]
    {
        fvScalarMatrix qEqn(fvm::laplacian(gammaCf, q()));
        qEqn.setReference(0, 0.5);
        const int id = fvmc(Fvm::laplacian, q->name(), word::null, "gammaCf");
        engine->matrixSetReference(id, 0, 0.5);
        o.matrix("qEqn.setReference", id, qEqn);
        o.field("qEqn.flux()",
            engine->matrixField(id, gpufv::MatrixField::flux, "gpu:qEqn.flux"),
            qEqn.flux()(), o.fluxOperandScale(qEqn));
        engine->destroyMatrix(id);
    });
    run(o, "pEqn.setReference", [&]
    {
        fvScalarMatrix pEqn(fvm::laplacian(gammaCf, p));
        pEqn.setReference(0, 0.5);
        const int id = fvmc(Fvm::laplacian, p.name(), word::null, "gammaCf");
        engine->matrixSetReference(id, 0, 0.5);
        o.matrix("pEqn.setReference", id, pEqn);
        o.field("pEqn.flux()",
            engine->matrixField(id, gpufv::MatrixField::flux, "gpu:pEqn.flux"),
            pEqn.flux()(), o.fluxOperandScale(pEqn));
        engine->destroyMatrix(id);
    });


    // * * * * * * * * * * * * * * * * * MULES * * * * * * * * * * * * * * //

    Info<< nl << "MULES" << endl;

    // MULES::limitCorr + MULES::correct (CMULES) of a volume fraction with
    // the bounds 0 and 1, as twoPhaseSolver's alphaSolve calls them: a
    // fraction in [0, 1] with fixed values on the first non-constraint patch
    // (they enter the local bounds), a correction flux of both signs, and a
    // time step that makes the limiter act in the cells with the largest
    // corrections
    run(o, "MULES::correct", [&]
    {
        wordList types
        (
            mesh.boundary().size(), calculatedFvPatchScalarField::typeName
        );
        bool fixedSet = false;
        forAll(mesh.boundary(), patchi)
        {
            const word& t = mesh.boundaryMesh()[patchi].type();
            if (polyPatch::constraintType(t))
            {
                types[patchi] = t;
            }
            else if (!fixedSet)
            {
                types[patchi] = "fixedValue";
                fixedSet = true;
            }
        }
        volScalarField alphaM
        (
            IOobject("alphaM", runTime.name(), mesh),
            mesh,
            dimensionedScalar(dimless, 0),
            types
        );
        const volVectorField& C = mesh.C();
        forAll(alphaM, c)
        {
            alphaM[c] =
                0.5 + 0.5*Foam::sin(37*C[c].x() + 23*C[c].y() + 11*C[c].z());
        }
        setPatches(alphaM, [](const vector& x)
        {
            return 0.5 + 0.5*Foam::cos(17*x.x() + 5*x.y() + 3*x.z());
        });

        const surfaceScalarField phiBD("phiBD", phi*fvc::interpolate(alphaM));
        surfaceScalarField phiCorrM("phiCorrM", 0*phi);
        const surfaceVectorField& Cf = mesh.Cf();
        auto pattern = [](const scalar flux, const vector& x)
        {
            return 0.3*mag(flux)*Foam::sin(13*x.x() - 7*x.y() + 5*x.z());
        };
        forAll(phiCorrM, f)
        {
            phiCorrM[f] = pattern(phi[f], Cf[f]);
        }
        forAll(phiCorrM.boundaryField(), patchi)
        {
            scalarField& pf = phiCorrM.boundaryFieldRef()[patchi];
            const scalarField& pp = phi.boundaryField()[patchi];
            const vectorField& pCf = Cf.boundaryField()[patchi];
            forAll(pf, i)
            {
                pf[i] = pattern(pp[i], pCf[i]);
            }
        }

        // Time step: a correction Courant number of 2 in the cell with the
        // largest sum of |phiCorr|
        const scalarField sumMag(fvc::surfaceSum(mag(phiCorrM))().primitiveField());
        scalar maxRate = 0;
        forAll(sumMag, c)
        {
            maxRate = max(maxRate, sumMag[c]/mesh.V()[c]);
        }
        const scalar dt = 2/max(maxRate, vSmall);
        const scalar rDeltaT = 1.0/dt;

        upload(phiBD);
        std::vector<std::int8_t> fixes(mesh.boundary().size(), 0);
        forAll(mesh.boundary(), patchi)
        {
            fixes[patchi] = alphaM.boundaryField()[patchi].fixesValue();
        }

        // The limiter with a fixed number of passes (nLimiterIter), and with
        // the MULES sub-dictionary's tolerance and early exit (damBreak's
        // controls)
        auto check = [&]
        (
            const word& tag,
            const char* controlsDict,
            const int nIter,
            const scalar tol
        )
        {
            volScalarField alphaCpu("alphaCpu" + tag, alphaM);
            surfaceScalarField phiCorrCpu("phiCorrCpu" + tag, phiCorrM);
            IStringStream controlsStream(controlsDict);
            const dictionary controlsDictionary(controlsStream);
            const MULES::control controls(controlsDictionary);
            MULES::limitCorr
            (
                controls, rDeltaT, geometricOneField(), alphaCpu, phiBD,
                phiCorrCpu, zeroField(), oneField(), zeroField()
            );
            MULES::correct
            (
                rDeltaT, geometricOneField(), alphaCpu, phiCorrCpu, zeroField()
            );

            volScalarField alphaG("alphaG" + tag, alphaM);
            surfaceScalarField phiCorrG("phiCorrG" + tag, phiCorrM);
            const int alphaId = upload(alphaG);
            const int phiCorrId = upload(phiCorrG);
            gpufv::MulesCall call;
            call.psi = alphaG.name().c_str();
            call.phiBD = "phiBD";
            call.phiCorr = phiCorrG.name().c_str();
            call.nLimiterIter = nIter;
            call.tolerance = tol;
            call.deltaT = dt;
            call.fixesValue = fixes.data();
            const int passes = engine->mulesCorrect(call);

            label limited = 0;
            forAll(phiCorrCpu, f)
            {
                if (phiCorrCpu[f] != phiCorrM[f]) limited++;
            }
            Info<< "  (" << controlsDict << ": " << limited << " of "
                << phiCorrCpu.size() << " internal faces limited, "
                << passes << " GPU passes)" << endl;
            o.field("MULES" + tag + " limited phiCorr", phiCorrId, phiCorrCpu);
            o.field
            (
                "MULES" + tag + " corrected psi", alphaId,
                alphaCpu.internalField()
            );
        };
        check("", "nLimiterIter 5;", 5, 0);
        check(" tol", "MULES { nIter 10; tolerance 1e-2; }", 10, 1e-2);
        check(" tol-4", "MULES { nIter 10; tolerance 1e-4; }", 10, 1e-4);
    });

    // The interfaceCompression scheme as the package compiled it (run-time
    // selected from libinterfaceCompression), with a registered nHatf
    run(o, "interfaceCompression", [&]
    {
        libs.open("libinterfaceCompression.so");

        volScalarField alphaI
        (
            IOobject("alphaI", runTime.name(), mesh),
            mesh,
            dimensionedScalar(dimless, 0),
            calculatedFvPatchScalarField::typeName
        );
        const volVectorField& C = mesh.C();
        forAll(alphaI, c)
        {
            alphaI[c] =
                0.5 + 0.55*Foam::sin(29*C[c].x() - 17*C[c].y() + 7*C[c].z());
        }
        setPatches(alphaI, [](const vector& x)
        {
            return 0.5 + 0.5*Foam::sin(11*x.x() + 3*x.y() - 5*x.z());
        });

        surfaceScalarField nHatf
        (
            IOobject("nHatf", runTime.name(), mesh),
            mesh,
            dimensionedScalar(dimArea, 0)
        );
        const surfaceVectorField& Cf = mesh.Cf();
        const surfaceScalarField& magSf = mesh.magSf();
        forAll(nHatf, f)
        {
            nHatf[f] = magSf[f]*Foam::cos(5*Cf[f].x() + 9*Cf[f].y() + Cf[f].z());
        }
        forAll(nHatf.boundaryField(), patchi)
        {
            scalarField& pf = nHatf.boundaryFieldRef()[patchi];
            forAll(pf, i)
            {
                pf[i] = magSf.boundaryField()[patchi][i]*0.5;
            }
        }

        tmp<surfaceInterpolationScheme<scalar>> ic
        (
            surfaceInterpolationScheme<scalar>::New
            (
                mesh, phi, IStringStream("interfaceCompression vanLeer 1")()
            )
        );
        const surfaceScalarField ref("alphaIf", ic().interpolate(alphaI));

        upload(alphaI);
        upload(nHatf);
        gpufv::InterfaceCompressionCall call;
        call.result = "gpu:alphaIf";
        call.alpha = "alphaI";
        call.phi = phi.name().c_str();
        call.nHatf = "nHatf";
        call.cAlpha = 1;
        call.fusedLinear = !std::getenv("GPUFV_IC_UNFUSED");
        const int id = engine->interfaceCompression(call);
        o.field("interfaceCompression interpolate", id, ref);
    });

    // interfaceProperties::calculateK as the package compiled it (the
    // constructor computes nHatf and K)
    run(o, "interfaceProperties::calculateK", [&]
    {
        volScalarField alphaK
        (
            IOobject("alphaK", runTime.name(), mesh),
            mesh,
            dimensionedScalar(dimless, 0),
            calculatedFvPatchScalarField::typeName
        );
        const volVectorField& C = mesh.C();
        forAll(alphaK, c)
        {
            alphaK[c] =
                0.5 + 0.5*Foam::tanh(40*(C[c].x() - 0.3*C[c].y() - 0.4*C[c].z()));
        }
        setPatches(alphaK, [](const vector& x)
        {
            return 0.5 + 0.5*Foam::tanh(40*(x.x() - 0.3*x.y() - 0.4*x.z()));
        });
        volScalarField alphaK2("alphaK2", 1 - alphaK);

        IOdictionary props
        (
            IOobject
            (
                "oracleInterfaceProperties", runTime.constant(), mesh,
                IOobject::NO_READ, IOobject::NO_WRITE, false
            ),
            dictionary(IStringStream("sigma 0.07;")())
        );
        const interfaceProperties ip(props, alphaK, alphaK2, U);

        upload(alphaK);
        gpufv::InterfaceNormalCall call;
        call.alpha = "alphaK";
        call.nHatf = "gpu:nHatf";
        call.K = "gpu:K";
        call.deltaN = ip.deltaN().value();
        const int id = engine->interfaceNormal(call);
        o.field("calculateK nHatf", id, ip.nHatf());
        // K_ = -fvc::div(nHatf_) (no public accessor)
        const volScalarField Kref("Kref", -fvc::div(ip.nHatf()));
        o.field("calculateK K", engine->findField("gpu:K"), Kref);
    });


    // * * * * * * * * * * * * * * * Linear solvers * * * * * * * * * * * * //

    Info<< nl << "fvMatrix::solve" << endl;

    // Solver controls for both sides. Capped runs (tolerance 0) iterate
    // maxIter times on both; the multicolour ones converge.
    const dictionary solvers
    (
        IStringStream
        (
            "PCG.none { solver PCG; preconditioner none;"
            "    tolerance 0; relTol 0; maxIter 12; }"
            "PCG.diagonal { solver PCG; preconditioner diagonal;"
            "    tolerance 0; relTol 0; maxIter 12; }"
            "BiCGStab.none { solver PBiCGStab; preconditioner none;"
            "    tolerance 0; relTol 0; maxIter 12; }"
            "BiCGStab.diagonal { solver PBiCGStab; preconditioner diagonal;"
            "    tolerance 1e-9; relTol 0; maxIter 12; }"
            "BiCGStab.relTol { solver PBiCGStab; preconditioner diagonal;"
            "    tolerance 0; relTol 0.001; minIter 2; maxIter 12; }"
            "PCG.DIC { solver PCG; preconditioner DIC;"
            "    tolerance 1e-10; relTol 0; maxIter 5000; }"
            "BiCGStab.DILU { solver PBiCGStab; preconditioner DILU;"
            "    tolerance 1e-10; relTol 0; maxIter 5000; }"
            "symGS { solver smoothSolver; smoother symGaussSeidel;"
            "    tolerance 1e-10; relTol 0; maxIter 1000; }"
            "GS { solver smoothSolver; smoother GaussSeidel; nSweeps 2;"
            "    tolerance 1e-10; relTol 0; maxIter 1000; }"
            "skip { solver PCG; preconditioner DIC; maxIter 0; }"
            "GAMG { solver GAMG; smoother DICGaussSeidel;"
            "    tolerance 1e-10; relTol 0; maxIter 1000; }"
            "GAMG.AmgX { solver GAMG; smoother DICGaussSeidel;"
            "    tolerance 1e-10; relTol 0; maxIter 1000;"
            "    gpuMultigrid AmgX; }"
        )()
    );
    gpuFV::uploadSolvers(*engine, solvers);

    // Starting values, kept on both sides
    const volScalarField Tstart("T.start", T);
    const volVectorField Ustart("U.start", U);
    const volScalarField qStart("q.start", q());
    const int TstartId = upload(Tstart);
    const int UstartId = upload(Ustart);
    const int qStartId = upload(qStart);
    const int TgpuId = engine->findField(Tn.c_str());
    const int UgpuId = engine->findField(Un.c_str());
    const int qGpuId = engine->findField(q->name().c_str());

    // Release-core tolerances of the solution: OpenFOAM's algorithm with
    // reordered sums (exact), different preconditioners (approximate)
    const double exactTol = 1e-8;
    const double approxTol = 1e-6;

    // Solve a system with several controls, from the starting values
    auto solveWith = [&]
    (
        const std::string& system,
        const int id,
        auto& M,
        auto& psi,
        const auto& start,
        const int psiId,
        const int startId,
        std::initializer_list<std::pair<const char*, bool>> controls
    )
    {
        for (const auto& c : controls)
        {
            const std::string test = system + " " + c.first;
            run(o, test, [&]
            {
                psi == start;
                engine->assignField(psiId, startId);
                o.solve
                (
                    test, id, psiId, M, solvers, c.first, c.second,
                    c.second ? exactTol : approxTol
                );
            });
        }
        psi == start;
        engine->assignField(psiId, startId);
    };

    // Symmetric: ddt - laplacian
    run(o, "solve symmetric", [&]
    {
        T == Tstart;
        engine->assignField(TgpuId, TstartId);
        fvScalarMatrix M(fvm::ddt(rhoC(), T) - fvm::laplacian(gammaC(), T));
        const int id = fvmc(Fvm::ddt, Tn, word::null, "rhoC");
        const int l = fvmc(Fvm::laplacian, Tn, word::null, "gammaC");
        engine->matrixSubtract(id, l);
        engine->destroyMatrix(l);
        solveWith
        (
            "symm", id, M, T, Tstart, TgpuId, TstartId,
            {
                {"PCG.none", true}, {"PCG.diagonal", true},
                {"BiCGStab.diagonal", true}, {"PCG.DIC", false},
                {"symGS", false}, {"GAMG", false}, {"GAMG.AmgX", false}
            }
        );
        engine->destroyMatrix(id);
    });

    // Asymmetric transport equation
    run(o, "solve asymmetric", [&]
    {
        T == Tstart;
        engine->assignField(TgpuId, TstartId);
        const std::string divUp = "divUpwind(" + phin + "," + Tn + ")";
        fvScalarMatrix M
        (
            fvm::ddt(rhoC(), T)
          + fvm::div(phi, T, divUp)
          - fvm::laplacian(gammaC(), T)
         == suT()
        );
        const int id = fvmc(Fvm::ddt, Tn, word::null, "rhoC");
        const int d = fvmc(Fvm::div, Tn, phin, word::null, 1, divUp);
        engine->matrixAdd(id, d);
        engine->destroyMatrix(d);
        const int l = fvmc(Fvm::laplacian, Tn, word::null, "gammaC");
        engine->matrixSubtract(id, l);
        engine->destroyMatrix(l);
        engine->matrixAddSource(id, "suT", -1);
        solveWith
        (
            "asym", id, M, T, Tstart, TgpuId, TstartId,
            {
                {"BiCGStab.none", true}, {"BiCGStab.diagonal", true},
                {"BiCGStab.relTol", true}, {"skip", true},
                {"BiCGStab.DILU", false}, {"symGS", false}, {"GS", false}
            }
        );
        engine->destroyMatrix(id);
    });

    // Vector equation
    run(o, "solve vector", [&]
    {
        U == Ustart;
        engine->assignField(UgpuId, UstartId);
        fvVectorMatrix M
        (
            fvm::ddt(U) + fvm::div(phi, U, divU) - fvm::laplacian(gammaC(), U)
        );
        const int id = fvmc(Fvm::ddt, Un);
        const int d = fvmc(Fvm::div, Un, phin, word::null, 1, divU);
        engine->matrixAdd(id, d);
        engine->destroyMatrix(d);
        const int l = fvmc(Fvm::laplacian, Un, word::null, "gammaC");
        engine->matrixSubtract(id, l);
        engine->destroyMatrix(l);
        solveWith
        (
            "vector", id, M, U, Ustart, UgpuId, UstartId,
            {{"BiCGStab.diagonal", true}, {"symGS", false}}
        );
        engine->destroyMatrix(id);
    });

    // Diagonal matrix: the diagonal solver whatever the controls
    run(o, "solve diagonal", [&]
    {
        T == Tstart;
        engine->assignField(TgpuId, TstartId);
        fvScalarMatrix M(fvm::ddt(rhoC(), T) + fvm::Sp(spC(), T));
        const int id = fvmc(Fvm::ddt, Tn, word::null, "rhoC");
        const int s = fvmc(Fvm::Sp, Tn, word::null, "spC");
        engine->matrixAdd(id, s);
        engine->destroyMatrix(s);
        solveWith
        (
            "diag", id, M, T, Tstart, TgpuId, TstartId,
            {{"BiCGStab.DILU", true}}
        );
        engine->destroyMatrix(id);
    });

    // Pressure-like: laplacian with a reference value
    run(o, "solve pressure", [&]
    {
        q() == qStart;
        engine->assignField(qGpuId, qStartId);
        fvScalarMatrix M(fvm::laplacian(gammaCf, q()));
        M.setReference(0, 0.5);
        const int id = fvmc(Fvm::laplacian, q->name(), word::null, "gammaCf");
        engine->matrixSetReference(id, 0, 0.5);
        solveWith
        (
            "pres", id, M, q(), qStart, qGpuId, qStartId,
            {
                {"PCG.diagonal", true}, {"PCG.DIC", false}, {"GAMG", false},
                {"GAMG.AmgX", false}
            }
        );
        engine->destroyMatrix(id);
    });


    // * * * * * * * * * * * * * * * * Summary  * * * * * * * * * * * * * * //

    Info<< nl << "Oracle: " << o.nChecks() << " checks, " << o.nFailed()
        << " failed (" << (bitwise ? "bitwise" : "tolerance") << ")" << endl;

    if (args.optionFound("report"))
    {
        json report;
        report["case"] = std::string(args.path());
        report["time"] = std::string(runTime.name());
        report["cells"] = mesh.nCells();
        report["core"] = gpufv::coreBuildFlavour();
        report["mesh_backend"] = std::string(backend);
        report["bitwise"] = bitwise;
        report["tolerance"] = tolerance;
        report["synthetic"] = synthetic;
        report["checks"] = o.nChecks();
        report["failed"] = o.nFailed();
        report["results"] = o.results();

        std::ofstream os(args.optionRead<fileName>("report"));
        os << report.dump(1) << '\n';
    }

    return o.nFailed() == 0 ? 0 : 1;

    }
    catch (const Foam::error& e)
    {
        Info<< nl << "gpuFVOracle: OpenFOAM error during setup: "
            << e.message() << endl;
    }
    catch (const gpufv::Error& e)
    {
        Info<< nl << "gpuFVOracle: gpuFV error during setup: " << e.what()
            << endl;
    }
    return 2;
}


// ************************************************************************* //
