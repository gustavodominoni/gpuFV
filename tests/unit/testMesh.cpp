#include <catch2/catch_test_macros.hpp>

#include <algorithm>

#include "BoxMesh.hpp"
#include "gpufv/Engine.hpp"
#include "gpufv/Error.hpp"
#include "mesh/MeshDerived.hpp"

using namespace gpufv;
using gpufv::test::BoxMesh;

TEST_CASE("cell-face CSR is complete and in ascending face order")
{
    const BoxMesh m(4, 3, 5);
    const CellFaces cf = buildCellFaces
    (
        m.nCells(), m.nInternalFaces, m.nFaces(),
        m.owner.data(), m.neighbour.data()
    );

    REQUIRE(cf.offsets.size() == std::size_t(m.nCells() + 1));
    REQUIRE(cf.maxFacesPerCell == 6);

    std::vector<int> seen(m.nFaces(), 0);
    for (label c = 0; c < m.nCells(); c++)
    {
        REQUIRE(cf.offsets[c + 1] - cf.offsets[c] == 6);
        for (label k = cf.offsets[c]; k < cf.offsets[c + 1]; k++)
        {
            const label f = cf.faces[k];
            if (k > cf.offsets[c])
            {
                REQUIRE(f > cf.faces[k - 1]);
            }
            const bool isOwner = m.owner[f] == c;
            const bool isNeighbour = f < m.nInternalFaces && m.neighbour[f] == c;
            REQUIRE((isOwner || isNeighbour));
            seen[f]++;
        }
    }

    for (label f = 0; f < m.nFaces(); f++)
    {
        REQUIRE(seen[f] == (f < m.nInternalFaces ? 2 : 1));
    }
}

TEST_CASE("columns along y match the blockMesh lattice")
{
    const BoxMesh m(5, 7, 4, 5e-3, 5e-3, 8e-3);
    const Columns cols = buildColumns(m.nCells(), m.C.data(), Axis::y, 1e-7);

    REQUIRE(cols.summary.nColumns == m.nx*m.nz);
    REQUIRE(cols.summary.nTransverse0 == m.nx);
    REQUIRE(cols.summary.nTransverse1 == m.nz);
    REQUIRE(cols.summary.nAlong == m.ny);
    REQUIRE(cols.summary.minColumnSize == m.ny);
    REQUIRE(cols.summary.maxColumnSize == m.ny);
    REQUIRE(cols.summary.nCellsInColumns == m.nCells());

    // Column zi*nx + xi holds cells i + nx*(j + ny*k), ordered by j
    for (label k = 0; k < m.nz; k++)
    {
        for (label i = 0; i < m.nx; i++)
        {
            const label col = k*m.nx + i;
            REQUIRE(cols.offsets[col + 1] - cols.offsets[col] == m.ny);
            for (label j = 0; j < m.ny; j++)
            {
                REQUIRE
                (
                    cols.cells[cols.offsets[col] + j] == i + m.nx*(j + m.ny*k)
                );
            }
        }
    }
}

TEST_CASE("columns along x and z use the remaining axes as transverse")
{
    const BoxMesh m(3, 4, 5);

    const Columns cx = buildColumns(m.nCells(), m.C.data(), Axis::x, 1e-7);
    REQUIRE(cx.summary.nColumns == m.ny*m.nz);
    REQUIRE(cx.summary.maxColumnSize == m.nx);

    const Columns cz = buildColumns(m.nCells(), m.C.data(), Axis::z, 1e-7);
    REQUIRE(cz.summary.nColumns == m.nx*m.ny);
    REQUIRE(cz.summary.maxColumnSize == m.nz);
}

TEST_CASE("engine uploads the mesh and reports a summary")
{
    const BoxMesh m(6, 5, 4, 2, 3, 4);
    auto engine = Engine::create();
    engine->setMesh(m.view());

    const MeshSummary s = engine->meshSummary();
    REQUIRE(s.nCells == m.nCells());
    REQUIRE(s.nFaces == m.nFaces());
    REQUIRE(s.nInternalFaces == m.nInternalFaces);
    REQUIRE(s.nBoundaryFaces == m.nBoundaryFaces());
    REQUIRE(s.nPatches == 6);
    REQUIRE(s.maxFacesPerCell == 6);
    REQUIRE(std::abs(s.totalVolume - 24.0) < 1e-12);

    REQUIRE(engine->maxCellClosure() < 1e-14);

    const ColumnsSummary cs = engine->buildColumns(Axis::y, 1e-7);
    REQUIRE(cs.nColumns == m.nx*m.nz);

    std::vector<label> offsets, cells;
    engine->columns(offsets, cells);
    REQUIRE(cells.size() == std::size_t(m.nCells()));
}

TEST_CASE("invalid meshes are rejected")
{
    BoxMesh m(3, 3, 3);

    SECTION("non upper-triangular face")
    {
        std::swap(m.owner[0], m.neighbour[0]);
        auto engine = Engine::create();
        REQUIRE_THROWS_AS(engine->setMesh(m.view()), Error);
    }

    SECTION("patches not covering the boundary")
    {
        m.patches.back().size -= 1;
        auto engine = Engine::create();
        REQUIRE_THROWS_AS(engine->setMesh(m.view()), Error);
    }
}
