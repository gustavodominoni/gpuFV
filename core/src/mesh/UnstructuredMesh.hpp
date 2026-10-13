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

//- Kernels that run part of their arithmetic in FP32 (EngineOptions::
//  fp32Kernels or GPUFV_FP32_KERNELS, a sum of these bits; 0 is the FP64
//  path). Inputs and outputs stay FP64; results move by about float
//  round-off (type A). docs/phase7-plan.md section 12 has the validation.
namespace Fp32Kernel
{
    //- interfaceNormal: 1/(|gradAlphaf| + deltaN) in FP32
    constexpr unsigned interfaceNormal = 1;

    //- interfaceCompressionFlux: the vanLeer limiter and the compression
    //  term in FP32
    constexpr unsigned compressionFlux = 2;

    //- mulesCorrect: the limiter iterations (lambdas, limited flux sums)
    //  in FP32 (iterations without a tolerance only)
    constexpr unsigned mulesLimiter = 4;

    //- Without an option or GPUFV_FP32_KERNELS: all three, which passed
    //  the 1 ms melt check together (the user's choice, 2026-10-13)
    constexpr unsigned defaults =
        interfaceNormal | compressionFlux | mulesLimiter;
}


//- Raw device pointers of the mesh, passed by value to kernels
struct MeshPtrs
{
    label nCells = 0;
    label nInternalFaces = 0;
    label nFaces = 0;
    label nBoundaryFaces = 0;

    //- Fp32Kernel bits of the engine (GPUFV_FP32_KERNELS)
    unsigned fp32 = 0;

    const label* owner = nullptr;              //!< [nFaces]
    const label* neighbour = nullptr;          //!< [nInternalFaces]
    const label* cellFaceOffsets = nullptr;    //!< [nCells + 1]
    const label* cellFaces = nullptr;          //!< ascending face ids
    const label* boundaryFacePatch = nullptr;  //!< [nBoundaryFaces]

    //- Cell->face lists without the faces of empty patches (OpenFOAM's
    //  finite-volume patches of empty polyPatches have no faces), ascending
    const label* fvCellFaceOffsets = nullptr;  //!< [nCells + 1]
    const label* fvCellFaces = nullptr;

    //- 1 for boundary faces of empty patches
    const std::int8_t* boundaryFaceEmpty = nullptr;  //!< [nBoundaryFaces]

    //- Constraint type of the boundary faces' patches (PatchConstraint):
    //  every field has the constraint's condition on these patches
    const std::int8_t* boundaryFaceConstraint = nullptr;  //!< [nBoundaryFaces]

    //- Plane normal of symmetryPlane patches, [3*patch + d]
    const scalar* patchPlaneNormal = nullptr;

    //- 1 for the last face of a patch with an odd number of faces: in
    //  OpenFOAM's (AVX2-vectorized) per-patch field loops this element is
    //  computed by the scalar epilogue, whose fused multiply-adds can
    //  differ from the vectorized body's (see FvMath.cuh)
    const std::int8_t* boundaryFaceTail = nullptr;  //!< [nBoundaryFaces]

    //- Multicolouring of the cells (CellColouring): the colour of each
    //  cell, and the cells by colour (the host keeps the colour offsets)
    const label* cellColour = nullptr;   //!< [nCells]
    const label* colourCells = nullptr;  //!< [nCells]

    // Structured (test) backend: cell->face connectivity computed from
    // (i, j, k) in OpenFOAM's single-block blockMesh numbering instead of
    // read from the cell->face lists (see mesh/CellFaces.cuh)

        bool structured = false;
        label snx = 0;
        label sny = 0;
        label snz = 0;

        //- Boundary face of each cell side (-x, +x, -y, +y, -z, +z), or -1
        //  (internal side or empty patch)
        const label* sideFace = nullptr;  //!< [6*nCells]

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


//- First internal face owned by cell (i, j, k) of a single structured
//  block numbered like blockMesh (i fastest; internal faces in OpenFOAM's
//  upper-triangular order, so the cell's +x, +y, +z faces follow)
#ifdef __CUDACC__
__host__ __device__
#endif
inline label structuredFaceStart
(
    const label nx,
    const label ny,
    const label nz,
    const label i,
    const label j,
    const label k
)
{
    const label oy = (j < ny - 1) ? 1 : 0;
    const label oz = (k < nz - 1) ? 1 : 0;
    return
        k*((nx - 1)*ny + nx*(ny - 1) + nx*ny)
      + j*(2*nx - 1 + nx*oz)
      + i*(1 + oy + oz);
}


//- Constraint patch types that impose their condition on every field
enum class PatchConstraint : std::int8_t
{
    none = 0,
    symmetry = 1,       //!< polyPatch type symmetry (per-face normal)
    symmetryPlane = 2   //!< polyPatch type symmetryPlane (plane normal)
};


struct PatchInfo
{
    std::string name;
    std::string type;
    label start = 0;          //!< global face index of the first face
    label size = 0;           //!< polyPatch size
    label boundaryStart = 0;  //!< start - nInternalFaces
    bool empty = false;       //!< polyPatch type "empty"
    PatchConstraint constraint = PatchConstraint::none;
    scalar planeNormal[3] = {0, 0, 0};  //!< symmetryPlane patches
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
    CellColouring colouring_;
    std::unique_ptr<Columns> columns_;
    label solutionD_[3] = {1, 1, 1};
    bool hasEmptyPatches_ = false;
    unsigned fp32_ = 0;

    // Device data
    DeviceBuffer<label> owner_;
    DeviceBuffer<label> neighbour_;
    DeviceBuffer<label> cellFaceOffsets_;
    DeviceBuffer<label> cellFaces_d_;
    DeviceBuffer<label> boundaryFacePatch_;
    DeviceBuffer<label> fvCellFaceOffsets_;  //!< only with empty patches
    DeviceBuffer<label> fvCellFaces_;        //!< only with empty patches
    DeviceBuffer<std::int8_t> boundaryFaceEmpty_;
    DeviceBuffer<std::int8_t> boundaryFaceConstraint_;
    DeviceBuffer<std::int8_t> boundaryFaceTail_;
    DeviceBuffer<label> cellColour_;
    DeviceBuffer<label> colourCells_;

    // Structured (test) backend
    bool structured_ = false;
    label snx_ = 0;
    label sny_ = 0;
    label snz_ = 0;
    DeviceBuffer<label> sideFace_;    //!< [6*nCells]
    DeviceBuffer<scalar> patchPlaneNormal_;  //!< [3*nPatches]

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

    // Matrix sparsity as CSR (lduCsr()), built on first use
    bool lduCsrBuilt_ = false;
    label lduCsrNnz_ = 0;
    DeviceBuffer<int> csrRowPtr_;
    DeviceBuffer<int> csrColIdx_;
    DeviceBuffer<int> csrDiagSlot_;
    DeviceBuffer<int> csrUpperSlot_;
    DeviceBuffer<int> csrLowerSlot_;

    // Single structured block (structuredBlock()): -1 not checked yet,
    // 0 no, 1 yes, with its cells per direction
    int blockState_ = -1;
    label block_[3] = {0, 0, 0};

    //- Neighbour of each internal face, from the host cell->face lists
    std::vector<label> hostNeighbour() const;

    //- Whether the mesh is a single structured block numbered like
    //  blockMesh, and its cells per direction
    bool findStructuredBlock(label& nx, label& ny, label& nz) const;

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

    //- Fp32Kernel bits passed to the kernels in ptrs()
    void setFp32Kernels(const unsigned bits)
    {
        fp32_ = bits;
    }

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

    //- Multicolouring of the cells (device copies in ptrs())
    const CellColouring& colouring() const
    {
        return colouring_;
    }

    //- Device CSR of the matrix sparsity (LduCsr)
    struct DeviceLduCsr
    {
        label nnz = 0;
        const int* rowPtr = nullptr;     //!< [nCells + 1]
        const int* colIdx = nullptr;     //!< [nnz]
        const int* diagSlot = nullptr;   //!< [nCells]
        const int* upperSlot = nullptr;  //!< [nInternalFaces]
        const int* lowerSlot = nullptr;  //!< [nInternalFaces]
    };

    //- The CSR sparsity, built and uploaded on first use
    DeviceLduCsr lduCsr();

    //- OpenFOAM's solutionD(): 1 for solved directions, -1 for empty ones
    const label* solutionD() const
    {
        return solutionD_;
    }

    bool hasEmptyPatches() const
    {
        return hasEmptyPatches_;
    }

    //- Use the structured (test) backend's arithmetic cell->face
    //  connectivity. Throws ErrorCode::unsupported unless the mesh is a
    //  single structured block numbered like blockMesh.
    void enableStructured();

    bool structured() const
    {
        return structured_;
    }

    //- Whether the mesh is a single structured block numbered like
    //  blockMesh (i fastest, internal faces in upper-triangular order), and
    //  its cells per direction; checked on first use. Independent of
    //  enableStructured().
    bool structuredBlock(label n[3]);

    //- Cells per direction of the structured block (structured backend)
    void structuredSize(label& nx, label& ny, label& nz) const
    {
        nx = snx_;
        ny = sny_;
        nz = snz_;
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
