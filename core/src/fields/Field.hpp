// Device storage of one named field.
//
// Values are component-major (all x, then all y, then all z) so that each
// component is read with coalesced accesses. Boundary values cover every
// boundary face of the mesh (global boundary index b = face - nInternalFaces);
// faces of empty patches are present but unused.

#pragma once

#include <memory>
#include <string>

#include "bc/BoundarySet.hpp"
#include "device/DeviceBuffer.hpp"
#include "gpufv/FieldView.hpp"

namespace gpufv
{

struct Field
{
    std::string name;
    FieldKind kind = FieldKind::volScalar;
    Dimensions dimensions = Dimensions::other;
    int nCmpt = 1;
    label nInternal = 0;   //!< nCells (vol) or nInternalFaces (surface)
    label nBoundary = 0;   //!< nBoundaryFaces

    DeviceBuffer<scalar> internal;  //!< [nCmpt*nInternal]
    DeviceBuffer<scalar> boundary;  //!< [nCmpt*nBoundary]

    //- Boundary conditions (vol fields only)
    std::unique_ptr<BoundarySet> bcs;

    //- Id of the field holding the old-time values (oldTime()), or -1
    int oldTime = -1;

    //- True for fields created as operator results
    bool computed = false;

    bool isVol() const
    {
        return !isSurface(kind);
    }
};

} // namespace gpufv
