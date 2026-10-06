// Linear solvers: control dictionaries, solver-controls lookup, the cell
// colouring, and end-to-end solves through the engine API.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <string>

#include "BoxMesh.hpp"
#include "HostField.hpp"
#include "control/Dictionary.hpp"
#include "gpufv/Engine.hpp"
#include "gpufv/Error.hpp"
#include "linsolve/SolverControls.hpp"
#include "mesh/MeshDerived.hpp"

using namespace gpufv;
using namespace gpufv::test;

namespace
{

//- The code of the Error f throws (ErrorCode::ok if none)
template<class F>
ErrorCode errorCode(F f)
{
    try
    {
        f();
    }
    catch (const Error& e)
    {
        return e.code();
    }
    return ErrorCode::ok;
}

} // namespace


TEST_CASE("dictionary text is parsed and looked up like OpenFOAM's")
{
    const Dictionary d = Dictionary::parse
    (
        "solver PBiCGStab; // comment\n"
        "preconditioner { preconditioner GAMG; nCellsInCoarsestLevel 10; }\n"
        "/* block\n comment */ tolerance 9.9999999999999998e-13;\n"
        "relTol 0; maxIter 1000; list (1 2 3);\n"
        "\"p.*\" { solver PCG; }\n"
        "\"p_r.*\" { solver GAMG; }\n"
        "p_rghFinal { solver PBiCGStab; }\n",
        "test"
    );

    REQUIRE(d.lookupWord("solver") == "PBiCGStab");
    REQUIRE(d.lookupWordOrDictWord("solver") == "PBiCGStab");
    REQUIRE(d.lookupWordOrDictWord("preconditioner") == "GAMG");
    REQUIRE(d.subDict("preconditioner").labelOrDefault("nCellsInCoarsestLevel", 0) == 10);
    REQUIRE(d.scalarOrDefault("tolerance", 0) == 1e-12);
    REQUIRE(d.scalarOrDefault("missing", 2.5) == 2.5);
    REQUIRE(d.labelOrDefault("maxIter", 0) == 1000);
    REQUIRE(d.findEntry("list")->tokens == std::vector<std::string>{"(1 2 3)"});

    // Exact keyword first, then patterns, the most recently defined first
    REQUIRE(d.subDict("p_rghFinal").lookupWord("solver") == "PBiCGStab");
    REQUIRE(d.subDict("p_rgh").lookupWord("solver") == "GAMG");
    REQUIRE(d.subDict("pcorr").lookupWord("solver") == "PCG");
    REQUIRE(!d.found("p_rgh", false));

    REQUIRE(errorCode([&] { d.lookupWord("nope"); }) == ErrorCode::notFound);
    REQUIRE(errorCode([&] { d.subDict("solver"); }) == ErrorCode::invalidArgument);
    REQUIRE(errorCode([&] { d.labelOrDefault("tolerance", 0); }) == ErrorCode::invalidArgument);
    REQUIRE(errorCode([&] { d.scalarOrDefault("solver", 0); }) == ErrorCode::invalidArgument);
    REQUIRE(errorCode([] { Dictionary::parse("a $b;", "t"); }) == ErrorCode::invalidArgument);
    REQUIRE(errorCode([] { Dictionary::parse("a { b 1;", "t"); }) == ErrorCode::invalidArgument);
    REQUIRE(errorCode([] { Dictionary::parse("a 1", "t"); }) == ErrorCode::invalidArgument);

    // Round trip through str()
    const Dictionary d2 = Dictionary::parse(d.str(), "test2");
    REQUIRE(d2.str() == d.str());
}


TEST_CASE("solver controls follow solution::solverDict and readControls")
{
    linsolve::SolverSettings s;
    const SolverEntry entries[] =
    {
        {"alpha.*", "solver smoothSolver; smoother symGaussSeidel;"
            " tolerance 1e-12; relTol 0;", true},
        {"alpha.phase1.*", "solver PBiCGStab; preconditioner DILU;", true},
        {"p_rgh", "solver GAMG; smoother DICGaussSeidel; tolerance 1e-12;"
            " relTol 0.01;", false},
        {"p_rghFinal", "solver GAMG; smoother DICGaussSeidel;"
            " tolerance 1e-12; relTol 0; minIter 2;", false},
        {"U", "solver smoothSolver; smoother symGaussSeidel; maxIter 0;", false},
        {"T", "solver PCG; preconditioner DIC; type coupled;", false}
    };
    s.set(entries, 6);

    const linsolve::SolverControls a = s.controls("alpha.phase1");
    REQUIRE(a.solver == "PBiCGStab");
    REQUIRE(a.tolerance == 1e-6);
    REQUIRE(a.relTol == 0);
    REQUIRE(a.maxIter == 1000);
    REQUIRE(a.minIter == 0);
    REQUIRE(!a.skip);
    REQUIRE(s.controls("alpha.other").solver == "smoothSolver");

    const linsolve::SolverControls p = s.controls("p_rgh");
    REQUIRE(p.relTol == 0.01);
    const linsolve::SolverControls pf = s.controls("p_rghFinal");
    REQUIRE(pf.tolerance == 1e-12);
    REQUIRE(pf.relTol == 0);
    REQUIRE(pf.minIter == 2);

    REQUIRE(s.controls("U").skip);
    REQUIRE(s.controls("T").type == "coupled");
    REQUIRE(errorCode([&] { s.controls("Temperature"); }) == ErrorCode::notFound);
}


TEST_CASE("cell colouring: no neighbours share a colour, hex blocks get two")
{
    const BoxMesh m(5, 4, 3);
    const CellColouring cc = buildColouring
    (
        m.nCells(), m.nInternalFaces, m.owner.data(), m.neighbour.data()
    );

    REQUIRE(cc.nColours == 2);
    for (label c = 0; c < m.nCells(); c++)
    {
        const label i = c % m.nx, j = (c/m.nx) % m.ny, k = c/(m.nx*m.ny);
        REQUIRE(cc.colour[c] == (i + j + k) % 2);
    }

    // A graph that needs three colours: a triangle 0-1-2 and a tail 2-3
    const label own[] = {0, 0, 1, 2};
    const label nei[] = {1, 2, 2, 3};
    const CellColouring t = buildColouring(4, 4, own, nei);
    REQUIRE(t.nColours == 3);
    REQUIRE(t.colour == std::vector<label>{0, 1, 2, 0});

    for (const CellColouring* c : {&cc, &t})
    {
        const label n = label(c->colour.size());
        REQUIRE(c->offsets.front() == 0);
        REQUIRE(c->offsets.back() == n);
        for (label k = 0; k < c->nColours; k++)
        {
            for (label s = c->offsets[k]; s < c->offsets[k + 1]; s++)
            {
                REQUIRE(c->colour[c->cells[s]] == k);
                if (s > c->offsets[k])
                {
                    REQUIRE(c->cells[s] > c->cells[s - 1]);
                }
            }
        }
    }
    for (label f = 0; f < m.nInternalFaces; f++)
    {
        REQUIRE(cc.colour[m.owner[f]] != cc.colour[m.neighbour[f]]);
    }
}


TEST_CASE("solvers converge on a Dirichlet-Neumann laplacian")
{
    // laplacian(T) = 0 with T = 2 on xMin and zero gradient elsewhere:
    // the solution is T = 2 everywhere
    const BoxMesh m(6, 5, 4);
    auto e = Engine::create();
    e->setMesh(m.view());

    std::vector<BcType> types(6, BcType::zeroGradient);
    types[0] = BcType::fixedValue;
    HostField T = makeField(m, "T", FieldKind::volScalar, types);
    std::fill(T.patches[0].value.begin(), T.patches[0].value.end(), 2.0);
    const int id = e->addField(T.view());
    T.name = "T.start";
    const int startId = e->addField(T.view());

    const SchemeEntry schemes[] =
    {
        {"laplacianSchemes", "default", "Gauss linear corrected", false},
        {"gradSchemes", "default", "Gauss linear", false},
        {"interpolationSchemes", "default", "linear", false},
        {"snGradSchemes", "default", "corrected", false}
    };
    e->setSchemes(schemes, 4);

    const SolverEntry solvers[] =
    {
        {"PCG.DIC", "solver PCG; preconditioner DIC; tolerance 1e-12;"
            " relTol 0;", false},
        {"PCG.diagonal", "solver PCG; preconditioner diagonal;"
            " tolerance 1e-12; relTol 0;", false},
        {"BiCGStab.diagonal", "solver PBiCGStab; preconditioner diagonal;"
            " tolerance 1e-12; relTol 0;", false},
        {"symGS", "solver smoothSolver; smoother symGaussSeidel;"
            " tolerance 1e-12; relTol 0; maxIter 5000;", false},
        {"BiCGStab.DILU", "solver PBiCGStab; preconditioner DILU;", false},
        {"GAMG", "solver GAMG; smoother DICGaussSeidel; tolerance 1e-12;"
            " relTol 0; gpuMultigrid AmgX;", false},
        {"GMG", "solver GAMG; smoother DICGaussSeidel; tolerance 1e-12;"
            " relTol 0;", false},
        {"noPreconditioner", "solver PCG; tolerance 1e-12;", false},
        {"skip", "solver PCG; preconditioner DIC; maxIter 0;", false},
        {"badMultigrid", "solver GAMG; gpuMultigrid nope;", false}
    };
    e->setSolvers(solvers, 10);

    FvmCall lap;
    lap.op = Fvm::laplacian;
    lap.field = "T";

    for
    (
        const char* name
      : {"PCG.DIC", "PCG.diagonal", "BiCGStab.diagonal", "symGS", "GAMG", "GMG"}
    )
    {
        e->assignField(id, startId);
        const int M = e->fvm(lap);
        const SolveResult r = e->solve(M, name);
        e->destroyMatrix(M);

        REQUIRE(r.nComponents == 1);
        const SolverPerformance& p = r.component[0];
        INFO(name << ": " << p.solverName << " " << p.nIterations
            << " iterations, residual " << p.initialResidual << " -> "
            << p.finalResidual);
        REQUIRE(std::string(p.fieldName) == "T");
        if (std::string(name) == "GMG")
        {
            // The box is one structured block: by default the geometric
            // multigrid
            REQUIRE(std::string(p.solverName) == "GMG");
        }
        if (std::string(name) == "GAMG")
        {
            REQUIRE(std::string(p.solverName) == "AmgX");
        }
        REQUIRE(p.converged);
        REQUIRE(!p.singular);
        REQUIRE(p.finalResidual < 1e-12);
        REQUIRE(p.initialResidual > 1e-3);
        REQUIRE(p.nIterations > 0);

        std::vector<double> values(m.nCells());
        FieldOutView out;
        out.internal = values.data();
        e->downloadField(id, out);
        for (const double v : values)
        {
            REQUIRE(std::abs(v - 2) < 1e-8);
        }
    }

    // maxIter 0: nothing solved, the field unchanged
    {
        e->assignField(id, startId);
        const int M = e->fvm(lap);
        REQUIRE(e->solve(M, "skip").nComponents == 0);
        e->destroyMatrix(M);
        std::vector<double> values(m.nCells());
        FieldOutView out;
        out.internal = values.data();
        e->downloadField(id, out);
        REQUIRE(values == T.internal);
    }

    // A second field with its own AmgX hierarchy; the first one is reused
    // when its coefficients have not changed
    {
        T.name = "S";
        const int sId = e->addField(T.view());
        FvmCall lapS = lap;
        lapS.field = "S";
        const int MS = e->fvm(lapS);
        const SolveResult rs = e->solve(MS, "GAMG");
        e->destroyMatrix(MS);
        REQUIRE(rs.component[0].converged);

        e->assignField(id, startId);
        const int MT = e->fvm(lap);
        const SolveResult rt = e->solve(MT, "GAMG");
        e->destroyMatrix(MT);
        REQUIRE(rt.component[0].converged);
        (void)sId;
    }

    // OpenFOAM's errors: DILU is not a symmetric-matrix preconditioner, a
    // preconditioner is required, unknown entries
    const int M = e->fvm(lap);
    REQUIRE(errorCode([&] { e->solve(M, "BiCGStab.DILU"); }) == ErrorCode::invalidArgument);
    REQUIRE(errorCode([&] { e->solve(M, "noPreconditioner"); }) == ErrorCode::notFound);
    REQUIRE(errorCode([&] { e->solve(M, "nope"); }) == ErrorCode::notFound);
    REQUIRE(errorCode([&] { e->solve(M, "badMultigrid"); }) == ErrorCode::invalidArgument);
    e->destroyMatrix(M);
}
