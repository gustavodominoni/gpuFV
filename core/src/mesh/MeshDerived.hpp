// Host-side derivation of mesh addressing that the GPU kernels need.

#pragma once

#include <vector>

#include "gpufv/MeshView.hpp"
#include "gpufv/Types.hpp"

namespace gpufv
{

//- Faces of each cell (internal and boundary), as CSR. The faces of a cell
//  are in ascending face order, which is the order in which OpenFOAM's face
//  loops (surfaceIntegrate, lduMatrix assembly) accumulate into the cell, so
//  gathers over this list reproduce OpenFOAM's summation order exactly.
struct CellFaces
{
    std::vector<label> offsets;  //!< [nCells + 1]
    std::vector<label> faces;    //!< [offsets[nCells]]
    label maxFacesPerCell = 0;
};

CellFaces buildCellFaces
(
    label nCells,
    label nInternalFaces,
    label nFaces,
    const label* owner,
    const label* neighbour
);


//- Multicolouring of the cells: no two cells that share an internal face
//  have the same colour. Greedy in cell order (the smallest colour not used
//  by an already coloured neighbour), which gives the two-colour
//  checkerboard on a structured hex block. Used by the multicolour
//  Gauss-Seidel smoothers and incomplete-factorisation preconditioners.
struct CellColouring
{
    label nColours = 0;
    std::vector<label> colour;   //!< [nCells]
    std::vector<label> offsets;  //!< [nColours + 1]
    std::vector<label> cells;    //!< cells by colour, ascending in a colour
};

CellColouring buildColouring
(
    label nCells,
    label nInternalFaces,
    const label* owner,
    const label* neighbour
);


//- CSR sparsity of an lduMatrix (rows = cells, columns ascending, the
//  diagonal included), and the CSR slot of each coefficient: diagSlot[c]
//  holds A[c][c], upperSlot[f] A[owner][neighbour] (OpenFOAM's upper),
//  lowerSlot[f] A[neighbour][owner] (lower). For external libraries (AmgX).
struct LduCsr
{
    std::vector<int> rowPtr;     //!< [nCells + 1]
    std::vector<int> colIdx;     //!< [nCells + 2*nInternalFaces]
    std::vector<int> diagSlot;   //!< [nCells]
    std::vector<int> upperSlot;  //!< [nInternalFaces]
    std::vector<int> lowerSlot;  //!< [nInternalFaces]
};

LduCsr buildLduCsr
(
    label nCells,
    label nInternalFaces,
    const label* owner,
    const label* neighbour
);


//- Cells grouped into columns along an axis, as CSR, each column ordered by
//  increasing coordinate along the axis. Port of beamWeldFoam's
//  findUniqueCoordinates + buildCellColumns: a column is identified by the
//  positions of the cell-centre's transverse coordinates in the sorted lists
//  of unique transverse coordinates; only cells whose centres lie on the
//  lattice of unique coordinates (within tolerance) are included.
struct Columns
{
    ColumnsSummary summary;
    std::vector<label> offsets;  //!< [nColumns + 1]
    std::vector<label> cells;    //!< [offsets[nColumns]]
};

Columns buildColumns
(
    label nCells,
    const scalar* cellCentres,  //!< interleaved xyz [3*nCells]
    Axis axis,
    scalar tolerance
);

//- Sorted unique values of a coordinate component, merging values closer
//  than tolerance to the previously kept value (beamWeldFoam's
//  uniqueCoordinates/appendUnique)
std::vector<scalar> uniqueCoordinates
(
    label nCells,
    const scalar* cellCentres,
    int component,
    scalar tolerance
);

//- Index in the ascending list of the value within tolerance of v, or -1
//  (beamWeldFoam's findSortedCoordinate)
label findSortedCoordinate
(
    const std::vector<scalar>& sorted,
    scalar v,
    scalar tolerance
);

} // namespace gpufv
