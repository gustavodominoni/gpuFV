// Non-owning description of a finite-volume mesh, in OpenFOAM's numbering
// and memory layout. The core copies everything it needs during
// Engine::setMesh, so the arrays only need to live for the duration of that
// call.
//
// Faces are numbered as in OpenFOAM: internal faces first (upper-triangular
// order), then the boundary faces patch by patch. Face arrays cover all
// nFaces faces, including the faces of empty patches. Vector quantities are
// interleaved xyz triplets (OpenFOAM's vectorField layout).

#pragma once

#include "gpufv/Types.hpp"

namespace gpufv
{

struct PatchView
{
    const char* name = nullptr;
    const char* type = nullptr;  //!< polyPatch type: patch, wall, empty, ...
    label start = 0;             //!< first face (global face index)
    label size = 0;              //!< number of faces in the polyPatch
};

struct MeshView
{
    label nCells = 0;
    label nInternalFaces = 0;
    label nFaces = 0;            //!< internal + all boundary faces
    label nPatches = 0;

    const label* owner = nullptr;      //!< [nFaces]
    const label* neighbour = nullptr;  //!< [nInternalFaces]
    const PatchView* patches = nullptr;  //!< [nPatches]

    // Cell geometry
    const scalar* cellCentres = nullptr;    //!< [3*nCells]
    const scalar* cellVolumes = nullptr;    //!< [nCells]
    const scalar* cellBoundsMin = nullptr;  //!< [3*nCells] bounding box min
    const scalar* cellBoundsMax = nullptr;  //!< [3*nCells] bounding box max

    // Face geometry over all faces
    const scalar* faceAreas = nullptr;      //!< Sf    [3*nFaces]
    const scalar* faceMagAreas = nullptr;   //!< magSf [nFaces]
    const scalar* faceCentres = nullptr;    //!< Cf    [3*nFaces]

    // Interpolation and gradient coefficients over all faces, as computed by
    // OpenFOAM's surfaceInterpolation (zero on empty-patch faces)
    const scalar* weights = nullptr;              //!< [nFaces]
    const scalar* deltaCoeffs = nullptr;          //!< [nFaces]
    const scalar* nonOrthDeltaCoeffs = nullptr;   //!< [nFaces]
    const scalar* nonOrthCorrectionVectors = nullptr;  //!< [3*nFaces]
};

//- Summary of the mesh held by an engine
struct MeshSummary
{
    label nCells = 0;
    label nInternalFaces = 0;
    label nFaces = 0;
    label nBoundaryFaces = 0;
    label nPatches = 0;
    label maxFacesPerCell = 0;
    double totalVolume = 0;
};

//- Cells grouped into straight columns along an axis (used by the beam
//  heat-source ray tracing). Each column lists its cells ordered by
//  increasing coordinate along the axis.
struct ColumnsSummary
{
    Axis axis = Axis::y;
    label nColumns = 0;         //!< n(transverse 0) * n(transverse 1)
    label nTransverse0 = 0;     //!< unique coordinates along lower axis
    label nTransverse1 = 0;     //!< unique coordinates along higher axis
    label nAlong = 0;           //!< unique coordinates along the axis
    label nCellsInColumns = 0;
    label minColumnSize = 0;
    label maxColumnSize = 0;
};

} // namespace gpufv
