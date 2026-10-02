// Unstructured (OpenFOAM polyMesh) mesh backend: device-resident addressing
// and geometry, stored as structure-of-arrays for coalesced access.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "device/DeviceBuffer.hpp"
#include "gpufv/MeshView.hpp"
#include "mesh/MeshDerived.hpp"

namespace gpufv
{

//- Raw device pointers of the mesh, passed by value to kernels
struct MeshPtrs
{
    label nCells = 0;
    label nInternalFaces = 0;
    label nFaces = 0;
    label nBoundaryFaces = 0;

    const label* owner = nullptr;              //!< [nFaces]
    const label* neighbour = nullptr;          //!< [nInternalFaces]
    const label* cellFaceOffsets = nullptr;    //!< [nCells + 1]
    const label* cellFaces = nullptr;          //!< ascending face ids
    const label* boundaryFacePatch = nullptr;  //!< [nBoundaryFaces]

    const scalar* Cx = nullptr;
    const scalar* Cy = nullptr;
    const scalar* Cz = nullptr;
    const scalar* V = nullptr;

    const scalar* Sfx = nullptr;
    const scalar* Sfy = nullptr;
    const scalar* Sfz = nullptr;
    const scalar* magSf = nullptr;
    const scalar* Cfx = nullptr;
    const scalar* Cfy = nullptr;
    const scalar* Cfz = nullptr;

    const scalar* weights = nullptr;
    const scalar* deltaCoeffs = nullptr;
    const scalar* nonOrthDeltaCoeffs = nullptr;
    const scalar* corrx = nullptr;
    const scalar* corry = nullptr;
    const scalar* corrz = nullptr;
};


struct PatchInfo
{
    std::string name;
    std::string type;
    label start = 0;          //!< global face index of the first face
    label size = 0;           //!< polyPatch size
    label boundaryStart = 0;  //!< start - nInternalFaces
    bool empty = false;       //!< polyPatch type "empty"
};


class UnstructuredMesh
{
    MeshSummary summary_;
    std::vector<PatchInfo> patches_;

    // Host copies needed for host-side setup and verification
    std::vector<label> hostOwner_;
    std::vector<scalar> hostCellCentres_;  //!< interleaved
    std::vector<scalar> hostSf_;           //!< interleaved, all faces
    std::vector<scalar> hostMagSf_;
    CellFaces cellFaces_;
    std::unique_ptr<Columns> columns_;

    // Device data
    DeviceBuffer<label> owner_;
    DeviceBuffer<label> neighbour_;
    DeviceBuffer<label> cellFaceOffsets_;
    DeviceBuffer<label> cellFaces_d_;
    DeviceBuffer<label> boundaryFacePatch_;

    DeviceBuffer<scalar> C_;       //!< [3*nCells] SoA
    DeviceBuffer<scalar> V_;
    DeviceBuffer<scalar> boundsMin_;  //!< [3*nCells] SoA
    DeviceBuffer<scalar> boundsMax_;  //!< [3*nCells] SoA

    DeviceBuffer<scalar> Sf_;      //!< [3*nFaces] SoA
    DeviceBuffer<scalar> magSf_;
    DeviceBuffer<scalar> Cf_;      //!< [3*nFaces] SoA
    DeviceBuffer<scalar> weights_;
    DeviceBuffer<scalar> deltaCoeffs_;
    DeviceBuffer<scalar> nonOrthDeltaCoeffs_;
    DeviceBuffer<scalar> nonOrthCorr_;  //!< [3*nFaces] SoA

    DeviceBuffer<label> columnOffsets_;
    DeviceBuffer<label> columnCells_;

    //- Check the view for consistency, throws ErrorCode::invalidArgument
    static void validate(const MeshView& view);

public:

    explicit UnstructuredMesh(const MeshView& view);

    const MeshSummary& summary() const
    {
        return summary_;
    }

    const std::vector<PatchInfo>& patches() const
    {
        return patches_;
    }

    MeshPtrs ptrs() const;

    const std::vector<label>& hostOwner() const
    {
        return hostOwner_;
    }

    const std::vector<scalar>& hostCellCentres() const
    {
        return hostCellCentres_;
    }

    const std::vector<scalar>& hostSf() const
    {
        return hostSf_;
    }

    const std::vector<scalar>& hostMagSf() const
    {
        return hostMagSf_;
    }

    const CellFaces& cellFaces() const
    {
        return cellFaces_;
    }

    //- Build (or rebuild) the columns along an axis and upload them
    const Columns& buildColumns(Axis axis, scalar tolerance);

    //- Columns built by the last buildColumns call, or null
    const Columns* columns() const
    {
        return columns_.get();
    }

    const label* columnOffsetsDevice() const
    {
        return columnOffsets_.data();
    }

    const label* columnCellsDevice() const
    {
        return columnCells_.data();
    }

    const scalar* boundsMinDevice() const
    {
        return boundsMin_.data();
    }

    const scalar* boundsMaxDevice() const
    {
        return boundsMax_.data();
    }
};

} // namespace gpufv
