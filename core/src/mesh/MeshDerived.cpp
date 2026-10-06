#include "mesh/MeshDerived.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "gpufv/Error.hpp"

namespace gpufv
{

CellFaces buildCellFaces
(
    const label nCells,
    const label nInternalFaces,
    const label nFaces,
    const label* owner,
    const label* neighbour
)
{
    CellFaces cf;
    cf.offsets.assign(nCells + 1, 0);

    // Count faces per cell
    for (label f = 0; f < nFaces; f++)
    {
        cf.offsets[owner[f] + 1]++;
        if (f < nInternalFaces)
        {
            cf.offsets[neighbour[f] + 1]++;
        }
    }

    for (label c = 0; c < nCells; c++)
    {
        cf.maxFacesPerCell =
            std::max(cf.maxFacesPerCell, cf.offsets[c + 1]);
        cf.offsets[c + 1] += cf.offsets[c];
    }

    // Fill in ascending face order: each cell's list ends up sorted
    cf.faces.resize(cf.offsets[nCells]);
    std::vector<label> fill(cf.offsets.begin(), cf.offsets.end() - 1);

    for (label f = 0; f < nFaces; f++)
    {
        cf.faces[fill[owner[f]]++] = f;
        if (f < nInternalFaces)
        {
            cf.faces[fill[neighbour[f]]++] = f;
        }
    }

    return cf;
}


CellColouring buildColouring
(
    const label nCells,
    const label nInternalFaces,
    const label* owner,
    const label* neighbour
)
{
    // Cell adjacency through the internal faces, as CSR
    std::vector<label> offsets(nCells + 1, 0);
    for (label f = 0; f < nInternalFaces; f++)
    {
        offsets[owner[f] + 1]++;
        offsets[neighbour[f] + 1]++;
    }
    for (label c = 0; c < nCells; c++)
    {
        offsets[c + 1] += offsets[c];
    }
    std::vector<label> adj(offsets[nCells]);
    std::vector<label> fill(offsets.begin(), offsets.end() - 1);
    for (label f = 0; f < nInternalFaces; f++)
    {
        adj[fill[owner[f]]++] = neighbour[f];
        adj[fill[neighbour[f]]++] = owner[f];
    }

    CellColouring cc;
    cc.colour.assign(nCells, -1);

    // usedBy[k] == c: colour k is taken by a neighbour of cell c
    std::vector<label> usedBy;
    for (label c = 0; c < nCells; c++)
    {
        for (label k = offsets[c]; k < offsets[c + 1]; k++)
        {
            const label col = cc.colour[adj[k]];
            if (col >= 0)
            {
                usedBy[col] = c;
            }
        }
        label col = 0;
        while (col < label(usedBy.size()) && usedBy[col] == c)
        {
            col++;
        }
        if (col == label(usedBy.size()))
        {
            usedBy.push_back(-1);
        }
        cc.colour[c] = col;
    }
    cc.nColours = label(usedBy.size());

    // Cells by colour
    cc.offsets.assign(cc.nColours + 1, 0);
    for (label c = 0; c < nCells; c++)
    {
        cc.offsets[cc.colour[c] + 1]++;
    }
    for (label k = 0; k < cc.nColours; k++)
    {
        cc.offsets[k + 1] += cc.offsets[k];
    }
    cc.cells.resize(nCells);
    std::vector<label> next(cc.offsets.begin(), cc.offsets.end() - 1);
    for (label c = 0; c < nCells; c++)
    {
        cc.cells[next[cc.colour[c]]++] = c;
    }

    return cc;
}


LduCsr buildLduCsr
(
    const label nCells,
    const label nInternalFaces,
    const label* owner,
    const label* neighbour
)
{
    LduCsr csr;
    csr.rowPtr.assign(nCells + 1, 0);
    for (label c = 0; c < nCells; c++)
    {
        csr.rowPtr[c + 1] = 1;
    }
    for (label f = 0; f < nInternalFaces; f++)
    {
        csr.rowPtr[owner[f] + 1]++;
        csr.rowPtr[neighbour[f] + 1]++;
    }
    for (label c = 0; c < nCells; c++)
    {
        csr.rowPtr[c + 1] += csr.rowPtr[c];
    }

    // Columns ascending in each row: the lower neighbours (owners of the
    // faces the cell is the neighbour of), the cell, the upper neighbours
    csr.colIdx.resize(csr.rowPtr[nCells]);
    csr.diagSlot.resize(nCells);
    csr.upperSlot.resize(nInternalFaces);
    csr.lowerSlot.resize(nInternalFaces);
    std::vector<int> next(csr.rowPtr.begin(), csr.rowPtr.end() - 1);

    // Lower neighbours: visit faces by neighbour, owners ascending
    std::vector<label> byNeighbour(nInternalFaces);
    std::iota(byNeighbour.begin(), byNeighbour.end(), 0);
    std::stable_sort
    (
        byNeighbour.begin(), byNeighbour.end(),
        [&](const label a, const label b)
        {
            return neighbour[a] != neighbour[b]
                ? neighbour[a] < neighbour[b]
                : owner[a] < owner[b];
        }
    );
    for (const label f : byNeighbour)
    {
        const int s = next[neighbour[f]]++;
        csr.colIdx[s] = owner[f];
        csr.lowerSlot[f] = s;
    }

    for (label c = 0; c < nCells; c++)
    {
        const int s = next[c]++;
        csr.colIdx[s] = c;
        csr.diagSlot[c] = s;
    }

    // Upper neighbours: faces by owner, neighbours ascending
    std::vector<label> byOwner(nInternalFaces);
    std::iota(byOwner.begin(), byOwner.end(), 0);
    std::stable_sort
    (
        byOwner.begin(), byOwner.end(),
        [&](const label a, const label b)
        {
            return owner[a] != owner[b]
                ? owner[a] < owner[b]
                : neighbour[a] < neighbour[b];
        }
    );
    for (const label f : byOwner)
    {
        const int s = next[owner[f]]++;
        csr.colIdx[s] = neighbour[f];
        csr.upperSlot[f] = s;
    }

    return csr;
}


std::vector<scalar> uniqueCoordinates
(
    const label nCells,
    const scalar* cellCentres,
    const int component,
    const scalar tolerance
)
{
    std::vector<scalar> values(nCells);
    for (label c = 0; c < nCells; c++)
    {
        values[c] = cellCentres[3*c + component];
    }
    std::sort(values.begin(), values.end());

    std::vector<scalar> unique;
    for (const scalar v : values)
    {
        if (unique.empty() || v - unique.back() >= tolerance)
        {
            unique.push_back(v);
        }
    }

    return unique;
}


label findSortedCoordinate
(
    const std::vector<scalar>& sorted,
    const scalar v,
    const scalar tolerance
)
{
    const auto iter =
        std::lower_bound(sorted.begin(), sorted.end(), v - tolerance);

    if (iter != sorted.end() && std::abs(*iter - v) < tolerance)
    {
        return label(iter - sorted.begin());
    }

    return -1;
}


Columns buildColumns
(
    const label nCells,
    const scalar* cellCentres,
    const Axis axis,
    const scalar tolerance
)
{
    const int along = static_cast<int>(axis);
    const int t0 = along == 0 ? 1 : 0;
    const int t1 = along == 2 ? 1 : 2;

    const std::vector<scalar> list0 =
        uniqueCoordinates(nCells, cellCentres, t0, tolerance);
    const std::vector<scalar> list1 =
        uniqueCoordinates(nCells, cellCentres, t1, tolerance);
    const std::vector<scalar> listAlong =
        uniqueCoordinates(nCells, cellCentres, along, tolerance);

    const label n0 = label(list0.size());
    const label n1 = label(list1.size());

    if (std::int64_t(n0)*n1 > std::int64_t(1) << 30)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "buildColumns: too many columns; the mesh is not a structured"
            " column mesh along the requested axis"
        );
    }

    Columns columns;
    columns.summary.axis = axis;
    columns.summary.nColumns = n0*n1;
    columns.summary.nTransverse0 = n0;
    columns.summary.nTransverse1 = n1;
    columns.summary.nAlong = label(listAlong.size());

    // Column of each lattice cell (-1 if the cell is not on the lattice)
    std::vector<label> cellColumn(nCells, -1);
    columns.offsets.assign(columns.summary.nColumns + 1, 0);

    for (label c = 0; c < nCells; c++)
    {
        const scalar* Cc = cellCentres + 3*c;

        const label i0 = findSortedCoordinate(list0, Cc[t0], tolerance);
        const label i1 = findSortedCoordinate(list1, Cc[t1], tolerance);

        if
        (
            i0 >= 0
         && i1 >= 0
         && findSortedCoordinate(listAlong, Cc[along], tolerance) >= 0
        )
        {
            cellColumn[c] = i1*n0 + i0;
            columns.offsets[cellColumn[c] + 1]++;
        }
    }

    for (label col = 0; col < columns.summary.nColumns; col++)
    {
        columns.offsets[col + 1] += columns.offsets[col];
    }

    // Cells of each column in ascending cell order (as beamWeldFoam appends
    // them), then ordered by the coordinate along the axis
    columns.cells.resize(columns.offsets.back());
    std::vector<label> fill
    (
        columns.offsets.begin(),
        columns.offsets.end() - 1
    );

    for (label c = 0; c < nCells; c++)
    {
        if (cellColumn[c] >= 0)
        {
            columns.cells[fill[cellColumn[c]]++] = c;
        }
    }

    label minSize = nCells;
    label maxSize = 0;

    for (label col = 0; col < columns.summary.nColumns; col++)
    {
        const auto begin = columns.cells.begin() + columns.offsets[col];
        const auto end = columns.cells.begin() + columns.offsets[col + 1];

        std::stable_sort
        (
            begin,
            end,
            [&](const label a, const label b)
            {
                return cellCentres[3*a + along] < cellCentres[3*b + along];
            }
        );

        const label size = label(end - begin);
        minSize = std::min(minSize, size);
        maxSize = std::max(maxSize, size);
    }

    columns.summary.nCellsInColumns = label(columns.cells.size());
    columns.summary.minColumnSize =
        columns.summary.nColumns ? minSize : 0;
    columns.summary.maxColumnSize = maxSize;

    return columns;
}

} // namespace gpufv
