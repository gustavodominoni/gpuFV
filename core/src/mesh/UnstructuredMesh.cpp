#include "mesh/UnstructuredMesh.hpp"

#include <array>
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
    const DeviceBucketScope bucketScope(DeviceBucket::mesh);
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
        if (info.type == "symmetry")
        {
            info.constraint = PatchConstraint::symmetry;
        }
        else if (info.type == "symmetryPlane")
        {
            info.constraint = PatchConstraint::symmetryPlane;
            const scalar* n = v.patches[p].planeNormal;
            if (n[0] != 0 || n[1] != 0 || n[2] != 0)
            {
                for (int d = 0; d < 3; d++)
                {
                    info.planeNormal[d] = n[d];
                }
            }
            else if (info.size > 0)
            {
                // Average face normal
                for (label i = 0; i < info.size; i++)
                {
                    const label f = info.start + i;
                    for (int d = 0; d < 3; d++)
                    {
                        info.planeNormal[d] +=
                            v.faceAreas[3*f + d]/v.faceMagAreas[f];
                    }
                }
                for (int d = 0; d < 3; d++)
                {
                    info.planeNormal[d] /= scalar(info.size);
                }
            }
        }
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

    colouring_ = buildColouring(nCells, nInternal, v.owner, v.neighbour);
    cellColour_.upload(colouring_.colour.data(), colouring_.colour.size());
    colourCells_.upload(colouring_.cells.data(), colouring_.cells.size());

    for (int d = 0; d < 3; d++)
    {
        solutionD_[d] = v.solutionD[d];
    }

    // Faces of empty patches take no part in finite-volume operators
    std::vector<std::int8_t> boundaryFaceEmpty(nBoundary, 0);
    for (const PatchInfo& p : patches_)
    {
        if (p.empty && p.size > 0)
        {
            hasEmptyPatches_ = true;
            for (label i = 0; i < p.size; i++)
            {
                boundaryFaceEmpty[p.boundaryStart + i] = 1;
            }
        }
    }

    if (hasEmptyPatches_)
    {
        std::vector<label> offsets(nCells + 1, 0);
        std::vector<label> faces;
        faces.reserve(cellFaces_.faces.size());
        for (label c = 0; c < nCells; c++)
        {
            for
            (
                label k = cellFaces_.offsets[c];
                k < cellFaces_.offsets[c + 1];
                k++
            )
            {
                const label f = cellFaces_.faces[k];
                if (f < nInternal || !boundaryFaceEmpty[f - nInternal])
                {
                    faces.push_back(f);
                }
            }
            offsets[c + 1] = label(faces.size());
        }
        fvCellFaceOffsets_.upload(offsets.data(), offsets.size());
        fvCellFaces_.upload(faces.data(), faces.size());
    }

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
    boundaryFaceEmpty_.upload(boundaryFaceEmpty.data(), nBoundary);

    std::vector<std::int8_t> boundaryFaceConstraint(nBoundary, 0);
    std::vector<std::int8_t> boundaryFaceTail(nBoundary, 0);
    std::vector<scalar> planeNormals(3*std::size_t(patches_.size()) + 3, 0);
    for (std::size_t p = 0; p < patches_.size(); p++)
    {
        const PatchInfo& info = patches_[p];
        for (label i = 0; i < info.size; i++)
        {
            boundaryFaceConstraint[info.boundaryStart + i] =
                std::int8_t(info.constraint);
        }
        if (info.size % 2 == 1)
        {
            boundaryFaceTail[info.boundaryStart + info.size - 1] = 1;
        }
        for (int d = 0; d < 3; d++)
        {
            planeNormals[3*p + d] = info.planeNormal[d];
        }
    }
    boundaryFaceConstraint_.upload(boundaryFaceConstraint.data(), nBoundary);
    boundaryFaceTail_.upload(boundaryFaceTail.data(), nBoundary);
    patchPlaneNormal_.upload(planeNormals.data(), planeNormals.size());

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
    p.fp32 = fp32_;

    p.owner = owner_.data();
    p.neighbour = neighbour_.data();
    p.cellFaceOffsets = cellFaceOffsets_.data();
    p.cellFaces = cellFaces_d_.data();
    p.boundaryFacePatch = boundaryFacePatch_.data();
    p.fvCellFaceOffsets =
        hasEmptyPatches_ ? fvCellFaceOffsets_.data() : cellFaceOffsets_.data();
    p.fvCellFaces = hasEmptyPatches_ ? fvCellFaces_.data() : cellFaces_d_.data();
    p.boundaryFaceEmpty = boundaryFaceEmpty_.data();
    p.boundaryFaceConstraint = boundaryFaceConstraint_.data();
    p.patchPlaneNormal = patchPlaneNormal_.data();
    p.boundaryFaceTail = boundaryFaceTail_.data();
    p.cellColour = cellColour_.data();
    p.colourCells = colourCells_.data();

    p.structured = structured_;
    p.snx = snx_;
    p.sny = sny_;
    p.snz = snz_;
    p.sideFace = sideFace_.data();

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


std::vector<label> UnstructuredMesh::hostNeighbour() const
{
    // The neighbour of an internal face is the cell that lists it and is
    // not its owner
    const label nI = summary_.nInternalFaces;
    std::vector<label> neighbour(nI, -1);
    for (label c = 0; c < summary_.nCells; c++)
    {
        for (label k = cellFaces_.offsets[c]; k < cellFaces_.offsets[c + 1]; k++)
        {
            const label f = cellFaces_.faces[k];
            if (f < nI && hostOwner_[f] != c)
            {
                neighbour[f] = c;
            }
        }
    }
    return neighbour;
}


UnstructuredMesh::DeviceLduCsr UnstructuredMesh::lduCsr()
{
    const DeviceBucketScope bucketScope(DeviceBucket::mesh);
    if (!lduCsrBuilt_)
    {
        const std::vector<label> neighbour = hostNeighbour();
        const LduCsr csr = buildLduCsr
        (
            summary_.nCells, summary_.nInternalFaces, hostOwner_.data(),
            neighbour.data()
        );
        lduCsrNnz_ = label(csr.colIdx.size());
        csrRowPtr_.upload(csr.rowPtr.data(), csr.rowPtr.size());
        csrColIdx_.upload(csr.colIdx.data(), csr.colIdx.size());
        csrDiagSlot_.upload(csr.diagSlot.data(), csr.diagSlot.size());
        csrUpperSlot_.upload(csr.upperSlot.data(), csr.upperSlot.size());
        csrLowerSlot_.upload(csr.lowerSlot.data(), csr.lowerSlot.size());
        lduCsrBuilt_ = true;
    }

    DeviceLduCsr d;
    d.nnz = lduCsrNnz_;
    d.rowPtr = csrRowPtr_.data();
    d.colIdx = csrColIdx_.data();
    d.diagSlot = csrDiagSlot_.data();
    d.upperSlot = csrUpperSlot_.data();
    d.lowerSlot = csrLowerSlot_.data();
    return d;
}


bool UnstructuredMesh::structuredBlock(label n[3])
{
    if (blockState_ < 0)
    {
        blockState_ = findStructuredBlock(block_[0], block_[1], block_[2]);
    }
    n[0] = block_[0];
    n[1] = block_[1];
    n[2] = block_[2];
    return blockState_ == 1;
}


bool UnstructuredMesh::findStructuredBlock
(
    label& nxOut,
    label& nyOut,
    label& nzOut
) const
{
    const label nC = summary_.nCells;
    const label nI = summary_.nInternalFaces;

    // Host addressing: owner from the host copy, neighbours from the
    // cell->face lists
    const std::vector<label> neighbour = hostNeighbour();

    // Candidate block sizes from the neighbours of cell 0
    std::vector<label> n0;
    for (label f = 0; f < nI && hostOwner_[f] == 0; f++)
    {
        n0.push_back(neighbour[f]);
    }
    std::vector<std::array<label, 3>> candidates;
    auto add = [&](const label nx, const label ny)
    {
        if (nx > 0 && ny > 0 && nC % (nx*ny) == 0)
        {
            candidates.push_back({nx, ny, nC/(nx*ny)});
        }
    };
    if (n0.size() == 3)
    {
        add(n0[1], n0[2]/n0[1]);
    }
    else if (n0.size() == 2)
    {
        add(n0[1], nC/n0[1]);                 // {1, nx}: nz = 1
        add(n0[1], 1);                        // {1, nx*ny} with ny = 1
        add(1, n0[0]);                        // {nx, nx*ny} with nx = 1
    }
    else if (n0.size() == 1)
    {
        add(nC, 1);
        add(1, nC);
        add(1, 1);
    }

    auto matches = [&](const label nx, const label ny, const label nz)
    {
        label expected = 0;
        for (label c = 0; c < nC; c++)
        {
            const label i = c % nx, j = (c/nx) % ny, k = c/(nx*ny);
            const label p = structuredFaceStart(nx, ny, nz, i, j, k);
            if (p != expected)
            {
                return false;
            }
            const label ox = i < nx - 1, oy = j < ny - 1, oz = k < nz - 1;
            const label nb[3] = {c + 1, c + nx, c + nx*ny};
            const label owned[3] = {ox, oy, oz};
            label f = p;
            for (int d = 0; d < 3; d++)
            {
                if (owned[d])
                {
                    if (f >= nI || hostOwner_[f] != c || neighbour[f] != nb[d])
                    {
                        return false;
                    }
                    f++;
                }
            }
            expected = f;
        }
        return expected == nI;
    };

    for (const auto& cand : candidates)
    {
        if (matches(cand[0], cand[1], cand[2]))
        {
            nxOut = cand[0];
            nyOut = cand[1];
            nzOut = cand[2];
            return true;
        }
    }
    nxOut = nyOut = nzOut = 0;
    return false;
}


void UnstructuredMesh::enableStructured()
{
    const DeviceBucketScope bucketScope(DeviceBucket::mesh);
    const label nC = summary_.nCells;
    const label nI = summary_.nInternalFaces;
    const label nF = summary_.nFaces;

    label n[3];
    if (!structuredBlock(n))
    {
        throw Error
        (
            ErrorCode::unsupported,
            "structured backend: the mesh is not a single structured block"
            " numbered like blockMesh"
        );
    }
    snx_ = n[0];
    sny_ = n[1];
    snz_ = n[2];

    // Boundary faces of each cell (empty-patch faces excluded)
    std::vector<label> side(6*std::size_t(nC), -1);
    std::vector<int> count(nC, 0);
    for (label f = nI; f < nF; f++)
    {
        const label c = hostOwner_[f];
        const label b = f - nI;
        bool empty = false;
        for (const PatchInfo& pi : patches_)
        {
            if (pi.empty && b >= pi.boundaryStart && b < pi.boundaryStart + pi.size)
            {
                empty = true;
            }
        }
        if (empty)
        {
            continue;
        }
        if (count[c] == 6)
        {
            throw Error
            (
                ErrorCode::unsupported,
                "structured backend: cell " + std::to_string(c)
              + " has more than 6 boundary faces"
            );
        }
        side[6*std::size_t(c) + count[c]++] = f;
    }
    sideFace_.upload(side.data(), side.size());
    structured_ = true;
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
