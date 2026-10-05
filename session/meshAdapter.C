#include "meshAdapter.H"

#include "surfaceFields.H"
#include "symmetryPlanePolyPatch.H"
#include "volFields.H"

#include <algorithm>
#include <limits>

namespace Foam
{
namespace gpuFV
{

namespace
{

//- Append the values of a surface field over all faces: internal faces,
//  then each patch (zeros for patches without fv faces, e.g. empty)
template<class Type>
void flattenSurface
(
    const fvMesh& mesh,
    const SurfaceField<Type>& sf,
    std::vector<double>& out
)
{
    const label nCmpt = pTraits<Type>::nComponents;
    out.assign(nCmpt*mesh.nFaces(), 0);

    const Field<Type>& internal = sf.primitiveField();
    const double* ip = reinterpret_cast<const double*>(internal.cdata());
    std::copy(ip, ip + nCmpt*internal.size(), out.begin());

    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    forAll(pbm, patchi)
    {
        const Field<Type>& pf = sf.boundaryField()[patchi];
        if (pf.size() == pbm[patchi].size())
        {
            const double* pp = reinterpret_cast<const double*>(pf.cdata());
            std::copy
            (
                pp,
                pp + nCmpt*pf.size(),
                out.begin() + nCmpt*pbm[patchi].start()
            );
        }
    }
}

//- Fill the faces of patches without fv faces from primitive mesh data
template<class Type>
void fillPrimitiveOnEmpty
(
    const fvMesh& mesh,
    const Field<Type>& primitive,
    std::vector<double>& out
)
{
    const label nCmpt = pTraits<Type>::nComponents;
    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    forAll(pbm, patchi)
    {
        if (mesh.boundary()[patchi].size() != pbm[patchi].size())
        {
            for (label i = 0; i < pbm[patchi].size(); i++)
            {
                const label f = pbm[patchi].start() + i;
                const double* v =
                    reinterpret_cast<const double*>(&primitive[f]);
                for (label d = 0; d < nCmpt; d++)
                {
                    out[nCmpt*f + d] = v[d];
                }
            }
        }
    }
}

} // namespace


meshAdapter::meshAdapter(const fvMesh& mesh)
:
    mesh_(mesh)
{
    const labelList& own = mesh.faceOwner();
    const labelList& nei = mesh.faceNeighbour();
    owner_.assign(own.begin(), own.end());
    neighbour_.assign(nei.begin(), nei.end());

    const polyBoundaryMesh& pbm = mesh.boundaryMesh();
    forAll(pbm, patchi)
    {
        patchNames_.push_back(pbm[patchi].name());
        patchTypes_.push_back(pbm[patchi].type());
    }
    forAll(pbm, patchi)
    {
        gpufv::PatchView pv;
        pv.name = patchNames_[patchi].c_str();
        pv.type = patchTypes_[patchi].c_str();
        pv.start = pbm[patchi].start();
        pv.size = pbm[patchi].size();
        if (isA<symmetryPlanePolyPatch>(pbm[patchi]) && pbm[patchi].size())
        {
            const vector& n =
                refCast<const symmetryPlanePolyPatch>(pbm[patchi]).n();
            for (direction d = 0; d < 3; d++)
            {
                pv.planeNormal[d] = n[d];
            }
        }
        patches_.push_back(pv);
    }

    // Cell geometry, as used by the fv operators
    const vectorField& C = mesh.C().primitiveField();
    const double* cp = reinterpret_cast<const double*>(C.cdata());
    C_.assign(cp, cp + 3*C.size());

    const scalarField& V = mesh.V();
    V_.assign(V.begin(), V.end());

    // Cell bounding boxes from the cell points
    const pointField& points = mesh.points();
    const labelListList& cellPoints = mesh.cellPoints();
    bmin_.assign(3*mesh.nCells(), 0);
    bmax_.assign(3*mesh.nCells(), 0);
    forAll(cellPoints, celli)
    {
        double lo[3], hi[3];
        for (int d = 0; d < 3; d++)
        {
            lo[d] = std::numeric_limits<double>::max();
            hi[d] = -std::numeric_limits<double>::max();
        }
        for (const label pointi : cellPoints[celli])
        {
            for (int d = 0; d < 3; d++)
            {
                lo[d] = std::min(lo[d], points[pointi][d]);
                hi[d] = std::max(hi[d], points[pointi][d]);
            }
        }
        for (int d = 0; d < 3; d++)
        {
            bmin_[3*celli + d] = lo[d];
            bmax_[3*celli + d] = hi[d];
        }
    }

    // Face geometry and interpolation coefficients over all faces
    flattenSurface(mesh, mesh.Sf(), Sf_);
    fillPrimitiveOnEmpty(mesh, mesh.faceAreas(), Sf_);

    flattenSurface(mesh, mesh.magSf(), magSf_);
    fillPrimitiveOnEmpty(mesh, mesh.magFaceAreas(), magSf_);

    flattenSurface(mesh, mesh.Cf(), Cf_);
    fillPrimitiveOnEmpty(mesh, mesh.faceCentres(), Cf_);

    flattenSurface(mesh, mesh.weights(), w_);
    flattenSurface(mesh, mesh.deltaCoeffs(), dc_);
    flattenSurface(mesh, mesh.nonOrthDeltaCoeffs(), nodc_);
    flattenSurface(mesh, mesh.nonOrthCorrectionVectors(), corr_);
}


gpufv::MeshView meshAdapter::view() const
{
    gpufv::MeshView v;
    v.nCells = mesh_.nCells();
    v.nInternalFaces = mesh_.nInternalFaces();
    v.nFaces = mesh_.nFaces();
    v.nPatches = gpufv::label(patches_.size());
    v.owner = owner_.data();
    v.neighbour = neighbour_.data();
    v.patches = patches_.data();
    v.cellCentres = C_.data();
    v.cellVolumes = V_.data();
    v.cellBoundsMin = bmin_.data();
    v.cellBoundsMax = bmax_.data();
    v.faceAreas = Sf_.data();
    v.faceMagAreas = magSf_.data();
    v.faceCentres = Cf_.data();
    v.weights = w_.data();
    v.deltaCoeffs = dc_.data();
    v.nonOrthDeltaCoeffs = nodc_.data();
    v.nonOrthCorrectionVectors = corr_.data();

    const Vector<label>& solD = mesh_.solutionD();
    for (int d = 0; d < 3; d++)
    {
        v.solutionD[d] = solD[d];
    }
    return v;
}

} // namespace gpuFV
} // namespace Foam
