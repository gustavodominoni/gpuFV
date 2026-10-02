#include "mesh/UnstructuredMesh.hpp"

#include <string>

#include "gpufv/Error.hpp"

namespace gpufv
{

namespace
{

//- Interleaved xyz triplets to [x..., y..., z...]
std::vector<scalar> toSoA(const scalar* aos, const label n)
{
    std::vector<scalar> soa(3*std::size_t(n));
    for (label i = 0; i < n; i++)
    {
        soa[i] = aos[3*i];
        soa[n + i] = aos[3*i + 1];
        soa[2*std::size_t(n) + i] = aos[3*i + 2];
    }
    return soa;
}

void require(const bool condition, const std::string& message)
{
    if (!condition)
    {
        throw Error(ErrorCode::invalidArgument, "Invalid mesh: " + message);
    }
}

} // namespace


void UnstructuredMesh::validate(const MeshView& v)
{
    require(v.nCells > 0, "no cells");
    require
    (
        v.nInternalFaces >= 0 && v.nFaces >= v.nInternalFaces,
        "inconsistent face counts"
    );
    require(v.nPatches >= 0, "negative patch count");
    require(v.owner && (v.neighbour || v.nInternalFaces == 0), "no addressing");
    require(!v.nPatches || v.patches, "no patches array");
    require
    (
        v.cellCentres && v.cellVolumes && v.cellBoundsMin && v.cellBoundsMax,
        "missing cell geometry"
    );
    require
    (
        v.faceAreas && v.faceMagAreas && v.faceCentres && v.weights
     && v.deltaCoeffs && v.nonOrthDeltaCoeffs && v.nonOrthCorrectionVectors,
        "missing face geometry"
    );

    for (label f = 0; f < v.nFaces; f++)
    {
        require
        (
            v.owner[f] >= 0 && v.owner[f] < v.nCells,
            "owner out of range at face " + std::to_string(f)
        );
    }

    for (label f = 0; f < v.nInternalFaces; f++)
    {
        require
        (
            v.neighbour[f] > v.owner[f] && v.neighbour[f] < v.nCells,
            "internal face " + std::to_string(f)
          + " is not in upper-triangular order"
        );
    }

    // Patches must tile the boundary faces contiguously, in order
    label next = v.nInternalFaces;
    for (label p = 0; p < v.nPatches; p++)
    {
        require
        (
            v.patches[p].start == next && v.patches[p].size >= 0,
            "patch " + std::to_string(p) + " does not follow the previous"
        );
        next += v.patches[p].size;
    }
    require(next == v.nFaces, "patches do not cover all boundary faces");
}


UnstructuredMesh::UnstructuredMesh(const MeshView& v)
{
    validate(v);

    const label nCells = v.nCells;
    const label nFaces = v.nFaces;
    const label nInternal = v.nInternalFaces;
    const label nBoundary = nFaces - nInternal;

    summary_.nCells = nCells;
    summary_.nInternalFaces = nInternal;
    summary_.nFaces = nFaces;
    summary_.nBoundaryFaces = nBoundary;
    summary_.nPatches = v.nPatches;

    // Patches and the boundary-face -> patch map
    std::vector<label> boundaryFacePatch(nBoundary);
    for (label p = 0; p < v.nPatches; p++)
    {
        PatchInfo info;
        info.name = v.patches[p].name ? v.patches[p].name : "";
        info.type = v.patches[p].type ? v.patches[p].type : "";
        info.start = v.patches[p].start;
        info.size = v.patches[p].size;
        info.boundaryStart = info.start - nInternal;
        info.empty = (info.type == "empty");
        patches_.push_back(info);

        for (label i = 0; i < info.size; i++)
        {
            boundaryFacePatch[info.boundaryStart + i] = p;
        }
    }

    // Host copies
    hostOwner_.assign(v.owner, v.owner + nFaces);
    hostCellCentres_.assign(v.cellCentres, v.cellCentres + 3*nCells);
    hostSf_.assign(v.faceAreas, v.faceAreas + 3*std::size_t(nFaces));
    hostMagSf_.assign(v.faceMagAreas, v.faceMagAreas + nFaces);

    cellFaces_ = buildCellFaces(nCells, nInternal, nFaces, v.owner, v.neighbour);
    summary_.maxFacesPerCell = cellFaces_.maxFacesPerCell;

    double totalVolume = 0;
    for (label c = 0; c < nCells; c++)
    {
        totalVolume += v.cellVolumes[c];
    }
    summary_.totalVolume = totalVolume;

    // Upload
    owner_.upload(v.owner, nFaces);
    neighbour_.upload(v.neighbour, nInternal);
    cellFaceOffsets_.upload
    (
        cellFaces_.offsets.data(),
        cellFaces_.offsets.size()
    );
    cellFaces_d_.upload(cellFaces_.faces.data(), cellFaces_.faces.size());
    boundaryFacePatch_.upload(boundaryFacePatch.data(), nBoundary);

    auto uploadVector =
        [](DeviceBuffer<scalar>& buf, const scalar* aos, const label n)
        {
            const std::vector<scalar> soa = toSoA(aos, n);
            buf.upload(soa.data(), soa.size());
        };

    uploadVector(C_, v.cellCentres, nCells);
    V_.upload(v.cellVolumes, nCells);
    uploadVector(boundsMin_, v.cellBoundsMin, nCells);
    uploadVector(boundsMax_, v.cellBoundsMax, nCells);

    uploadVector(Sf_, v.faceAreas, nFaces);
    magSf_.upload(v.faceMagAreas, nFaces);
    uploadVector(Cf_, v.faceCentres, nFaces);
    weights_.upload(v.weights, nFaces);
    deltaCoeffs_.upload(v.deltaCoeffs, nFaces);
    nonOrthDeltaCoeffs_.upload(v.nonOrthDeltaCoeffs, nFaces);
    uploadVector(nonOrthCorr_, v.nonOrthCorrectionVectors, nFaces);
}


MeshPtrs UnstructuredMesh::ptrs() const
{
    MeshPtrs p;
    p.nCells = summary_.nCells;
    p.nInternalFaces = summary_.nInternalFaces;
    p.nFaces = summary_.nFaces;
    p.nBoundaryFaces = summary_.nBoundaryFaces;

    p.owner = owner_.data();
    p.neighbour = neighbour_.data();
    p.cellFaceOffsets = cellFaceOffsets_.data();
    p.cellFaces = cellFaces_d_.data();
    p.boundaryFacePatch = boundaryFacePatch_.data();

    const label nc = summary_.nCells;
    const label nf = summary_.nFaces;

    p.Cx = C_.data();
    p.Cy = C_.data() + nc;
    p.Cz = C_.data() + 2*std::size_t(nc);
    p.V = V_.data();

    p.Sfx = Sf_.data();
    p.Sfy = Sf_.data() + nf;
    p.Sfz = Sf_.data() + 2*std::size_t(nf);
    p.magSf = magSf_.data();
    p.Cfx = Cf_.data();
    p.Cfy = Cf_.data() + nf;
    p.Cfz = Cf_.data() + 2*std::size_t(nf);

    p.weights = weights_.data();
    p.deltaCoeffs = deltaCoeffs_.data();
    p.nonOrthDeltaCoeffs = nonOrthDeltaCoeffs_.data();
    p.corrx = nonOrthCorr_.data();
    p.corry = nonOrthCorr_.data() + nf;
    p.corrz = nonOrthCorr_.data() + 2*std::size_t(nf);

    return p;
}


const Columns& UnstructuredMesh::buildColumns
(
    const Axis axis,
    const scalar tolerance
)
{
    columns_ = std::make_unique<Columns>
    (
        gpufv::buildColumns
        (
            summary_.nCells,
            hostCellCentres_.data(),
            axis,
            tolerance
        )
    );

    columnOffsets_.upload
    (
        columns_->offsets.data(),
        columns_->offsets.size()
    );
    columnCells_.upload(columns_->cells.data(), columns_->cells.size());

    return *columns_;
}

} // namespace gpufv
