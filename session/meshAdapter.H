/*---------------------------------------------------------------------------*\
    gpuFV session layer

Class
    Foam::gpuFV::meshAdapter

Description
    Builds the gpufv::MeshView of an fvMesh: OpenFOAM's addressing and the
    exact geometry and interpolation coefficients the finite-volume
    operators use (fvMesh::Sf/magSf/Cf/C/V and surfaceInterpolation's
    weights/deltaCoeffs/nonOrth*), flattened over all faces.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVMeshAdapter_H
#define gpuFVMeshAdapter_H

#include "fvMesh.H"

#include <string>
#include <vector>

#include "gpufv/MeshView.hpp"

namespace Foam
{
namespace gpuFV
{

class meshAdapter
{
    const fvMesh& mesh_;

    std::vector<gpufv::label> owner_;
    std::vector<gpufv::label> neighbour_;
    std::vector<std::string> patchNames_;
    std::vector<std::string> patchTypes_;
    std::vector<gpufv::PatchView> patches_;

    std::vector<double> C_, V_, bmin_, bmax_;
    std::vector<double> Sf_, magSf_, Cf_, w_, dc_, nodc_, corr_;

public:

    explicit meshAdapter(const fvMesh& mesh);

    //- View of the flattened data (valid while this object lives)
    gpufv::MeshView view() const;
};

} // namespace gpuFV
} // namespace Foam

#endif
