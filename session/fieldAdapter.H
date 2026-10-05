/*---------------------------------------------------------------------------*\
    gpuFV session layer

Class
    Foam::gpuFV::fieldUpload

Description
    Builds the gpufv::FieldView of an OpenFOAM field, reading the boundary
    condition coefficients from the live patch-field objects (gradient,
    refValue/refGrad/valueFraction, tangentialVelocity) and the remaining
    parameters (phi/U/rho names, p0) from the patch field's own write()
    output, so OpenFOAM's defaults are respected.

    Also provides the BC type mapping and the download of device values
    back into OpenFOAM fields.

\*---------------------------------------------------------------------------*/

#ifndef gpuFVFieldAdapter_H
#define gpuFVFieldAdapter_H

#include "surfaceFields.H"
#include "volFields.H"

#include <list>
#include <string>
#include <vector>

#include "gpufv/Engine.hpp"
#include "gpufv/FieldView.hpp"

namespace Foam
{
namespace gpuFV
{

//- Map an OpenFOAM patch-field type name; throws gpufv::Error
//  (unsupported) listing the supported types
gpufv::BcType bcTypeFromName(const word& type, const word& fieldName, const word& patchName);

//- Dimensions class of a field
gpufv::Dimensions dimensionsOf(const dimensionSet& dims);


class fieldUpload
{
    // Owning storage behind the views (std::list: stable addresses)
    std::string name_;
    std::list<std::vector<double>> arrays_;
    std::list<std::string> strings_;
    std::vector<std::vector<gpufv::BcCoeffView>> coeffs_;
    std::vector<std::vector<gpufv::BcWordView>> words_;
    std::vector<std::vector<gpufv::BcValueView>> values_;
    std::vector<gpufv::PatchFieldView> patches_;
    gpufv::FieldView view_;

    const double* keep(std::vector<double> data);
    const char* keep(const std::string& s);

    template<class Type>
    void addCoeff(label patchi, const char* name, const Field<Type>& values);

    void addWord(label patchi, const char* key, const word& value);

    template<class Type>
    void buildPatches(const VolField<Type>& field);

    template<class Type>
    void buildSurface(const SurfaceField<Type>& field);

public:

    explicit fieldUpload(const volScalarField& field);
    explicit fieldUpload(const volVectorField& field);
    explicit fieldUpload(const volTensorField& field);
    explicit fieldUpload(const surfaceScalarField& field);
    explicit fieldUpload(const surfaceVectorField& field);

    const gpufv::FieldView& view() const
    {
        return view_;
    }
};


//- Copy device values into an OpenFOAM vol field (internal + boundary)
template<class Type>
void downloadInto(gpufv::Engine& engine, int id, VolField<Type>& field);

//- Copy device values into an OpenFOAM surface field
template<class Type>
void downloadInto
(
    gpufv::Engine& engine,
    int id,
    SurfaceField<Type>& field
);

//- Device values in OpenFOAM's layout (internal, then patches
//  concatenated), for comparisons
std::vector<double> downloadFlat
(
    gpufv::Engine& engine,
    int id,
    const fvMesh& mesh,
    int nCmpt,
    bool surface
);

//- Host values in the same flat layout as downloadFlat
template<class Type>
std::vector<double> flatValues(const VolField<Type>& field);

template<class Type>
std::vector<double> flatValues(const SurfaceField<Type>& field);

} // namespace gpuFV
} // namespace Foam

#endif
