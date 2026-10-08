// Boundary conditions of one vol field, stored per boundary face so a
// single kernel evaluates all patches.
//
// Each OpenFOAM patch-field type maps to an evaluation kind whose formula is
// written with the same operation order as OpenFOAM's evaluate(), so the
// oracle build (no FMA contraction) reproduces OpenFOAM bit for bit.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "device/DeviceBuffer.hpp"
#include "gpufv/FieldView.hpp"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{

enum class BcKind : std::int8_t
{
    hold = 0,                     //!< calculated: keep values
    fixedValue,                   //!< value = refValue
    zeroGradient,                 //!< value = internal
    fixedGradient,                //!< value = internal + refGrad/deltaCoeffs
    mixed,                        //!< OpenFOAM mixed formula
    inletOutlet,                  //!< mixed with valueFraction = neg(phi)
    symmetry,                     //!< basicSymmetry (slip, symmetry)
    pressureInletOutletVelocity,  //!< directionMixed, vf = neg(phi)(I - nn)
    totalPressure,                //!< p0 + rho*K or p0 + K
    empty,                        //!< faces of empty patches: unused
    symmetryPlane,                //!< symmetry about the patch-average normal
                                  //   (stored in refValue)
    prghTotalPressure             //!< totalPressure's rho branch - rho*ghf
                                  //   (ghf stored in refGrad)
};

//- True for the kinds whose updateCoeffs() assigns the value
__host__ __device__ inline bool isTotalPressureKind(const BcKind k)
{
    return k == BcKind::totalPressure || k == BcKind::prghTotalPressure;
}


//- Device pointers of a boundary set, passed by value to kernels
struct BcPtrs
{
    const std::int8_t* kind = nullptr;     //!< [nB] BcKind
    const scalar* refValue = nullptr;      //!< [nCmpt*nB]
    const scalar* refGrad = nullptr;       //!< [nCmpt*nB]
    const scalar* valueFraction = nullptr; //!< [nB]
    const scalar* phiB = nullptr;          //!< flux on the boundary, or null
    label nB = 0;
};


struct PatchBc
{
    BcType type = BcType::calculated;
    BcKind kind = BcKind::hold;

    std::string phiName = "phi";
    std::string UName = "U";
    std::string rhoName = "rho";

    //- pressureInletOutletVelocity: uniform tangential velocity
    bool hasTangentialVelocity = false;
    scalar tangentialVelocity[3] = {0, 0, 0};
};


//- Inputs a boundary evaluation may depend on (resolved by the engine)
struct BcDependencies
{
    const scalar* phiBoundary = nullptr;  //!< [nBoundary] flux on boundary
    const scalar* UBoundary = nullptr;    //!< [3*nBoundary] component-major
    const scalar* rhoBoundary = nullptr;  //!< [nBoundary]

    //- Per-patch tangential-velocity data of the U field
    const scalar* UPatchHasTv = nullptr;     //!< [nPatches] 0 or 1
    const scalar* UPatchTvMagSqr = nullptr;  //!< [nPatches]
};


class BoundarySet
{
    int nCmpt_ = 1;
    Dimensions dimensions_ = Dimensions::other;
    std::vector<PatchBc> patches_;

    bool needsPhi_ = false;
    bool needsU_ = false;
    bool needsRho_ = false;
    std::string phiName_ = "phi";
    std::string UName_ = "U";
    std::string rhoName_ = "rho";

    DeviceBuffer<std::int8_t> kind_;        //!< [nBoundary]
    DeviceBuffer<scalar> refValue_;         //!< [nCmpt*nBoundary]
    DeviceBuffer<scalar> refGrad_;          //!< [nCmpt*nBoundary]
    DeviceBuffer<scalar> valueFraction_;    //!< [nBoundary]

    //- Per-patch tangential-velocity data (for vector fields)
    DeviceBuffer<scalar> patchHasTv_;       //!< [nPatches]
    DeviceBuffer<scalar> patchTvMagSqr_;    //!< [nPatches]

public:

    BoundarySet
    (
        const UnstructuredMesh& mesh,
        const FieldView& view,
        int nCmpt
    );

    //- Boundary set of a computed field: calculated on every patch
    BoundarySet(const UnstructuredMesh& mesh, int nCmpt);

    int nCmpt() const
    {
        return nCmpt_;
    }

    //- Device pointers (phiBoundary: the flux needed by inletOutlet-type
    //  conditions, or null)
    BcPtrs ptrs(const scalar* phiBoundary) const
    {
        BcPtrs p;
        p.kind = kind_.data();
        p.refValue = refValue_.data();
        p.refGrad = refGrad_.data();
        p.valueFraction = valueFraction_.data();
        p.phiB = phiBoundary;
        p.nB = label(kind_.size());
        return p;
    }

    //- True if any non-empty patch is calculated, whose matrix
    //  coefficients OpenFOAM refuses to evaluate
    bool hasCalculatedPatches() const;

    const std::vector<PatchBc>& patches() const
    {
        return patches_;
    }

    bool needsPhi() const
    {
        return needsPhi_;
    }

    bool needsU() const
    {
        return needsU_;
    }

    bool needsRho() const
    {
        return needsRho_;
    }

    const std::string& phiName() const
    {
        return phiName_;
    }

    const std::string& UName() const
    {
        return UName_;
    }

    const std::string& rhoName() const
    {
        return rhoName_;
    }

    //- Device refGrad values [nCmpt*nBoundary] (the gradient of
    //  fixedGradient-type conditions), for constrainPressure
    scalar* refGradDevice()
    {
        return refGrad_.data();
    }

    const scalar* patchHasTvDevice() const
    {
        return patchHasTv_.data();
    }

    const scalar* patchTvMagSqrDevice() const
    {
        return patchTvMagSqr_.data();
    }

    //- Evaluate all boundary values from the internal values. With
    //  updateOnly, only the conditions whose updateCoeffs() assigns the
    //  value (totalPressure) are evaluated: what OpenFOAM does to the
    //  solved-for field when an fvMatrix is constructed.
    void evaluate
    (
        const MeshPtrs& mesh,
        const scalar* internal,
        scalar* boundary,
        const BcDependencies& deps,
        cudaStream_t stream,
        bool updateOnly = false
    ) const;

    bool needsUpdateCoeffs() const
    {
        return hasTotalPressure_;
    }

private:

    bool hasTotalPressure_ = false;

    //- Tensor field with symmetry-type patches (values held, evaluation
    //  not implemented)
    bool tensorTransformPatches_ = false;
};

} // namespace gpufv
