// Non-owning description of a field and its boundary conditions, in
// OpenFOAM's layout. Used to upload fields to the engine and download them
// back for writing.

#pragma once

#include "gpufv/Types.hpp"

namespace gpufv
{

enum class FieldKind : std::int32_t
{
    volScalar = 0,
    volVector = 1,
    surfaceScalar = 2
};

//- Number of components of a field kind
constexpr int nComponents(const FieldKind kind)
{
    return kind == FieldKind::volVector ? 3 : 1;
}

//- Physical dimensions class, where a boundary condition depends on it
//  (totalPressure distinguishes pressure from kinematic pressure)
enum class Dimensions : std::int32_t
{
    other = 0,
    pressure = 1,         //!< kg/m/s^2
    kinematicPressure = 2 //!< m^2/s^2
};

//- Boundary condition types supported on the GPU. The session maps
//  OpenFOAM patch-field type names to these; anything else is rejected with
//  ErrorCode::unsupported.
enum class BcType : std::int32_t
{
    calculated = 0,
    zeroGradient,
    fixedValue,
    fixedGradient,
    mixed,
    empty,
    symmetryPlane,
    slip,
    noSlip,
    inletOutlet,
    pressureInletOutletVelocity,
    fixedFluxPressure,
    totalPressure
};

//- Name of a boundary condition type (the OpenFOAM type name)
const char* bcTypeName(BcType type) noexcept;

//- A per-face coefficient array of a patch field, e.g. "refValue",
//  "refGrad", "valueFraction", "gradient", "p0". Values are interleaved for
//  vectors, like the field values.
struct BcCoeffView
{
    const char* name = nullptr;
    int nComponents = 1;
    const scalar* values = nullptr;  //!< [nComponents*patchSize]
};

//- A word or uniform-value parameter of a patch field, e.g. phi -> "phi",
//  U -> "U", rho -> "rho". Uniform vectors are passed as coefficient-free
//  numeric parameters via BcValueView.
struct BcWordView
{
    const char* key = nullptr;
    const char* value = nullptr;
};

struct BcValueView
{
    const char* key = nullptr;
    int nComponents = 1;
    scalar values[3] = {0, 0, 0};
};

struct PatchFieldView
{
    BcType type = BcType::calculated;
    label size = 0;                 //!< 0 for empty patches
    const scalar* value = nullptr;  //!< current values [nComponents*size]

    int nCoeffs = 0;
    const BcCoeffView* coeffs = nullptr;

    int nWords = 0;
    const BcWordView* words = nullptr;

    int nValues = 0;
    const BcValueView* values = nullptr;
};

struct FieldView
{
    const char* name = nullptr;
    FieldKind kind = FieldKind::volScalar;
    Dimensions dimensions = Dimensions::other;

    //- Internal values: [nComponents*nCells] for vol fields,
    //  [nInternalFaces] for surface fields
    const scalar* internal = nullptr;

    //- One entry per mesh patch, in mesh patch order
    const PatchFieldView* patches = nullptr;
};

//- Destination for downloading a field into OpenFOAM's layout
struct FieldOutView
{
    scalar* internal = nullptr;         //!< [nComponents*nCells]
    scalar* const* patchValues = nullptr;  //!< per patch, [ncmpt*size] or null
};

} // namespace gpufv
