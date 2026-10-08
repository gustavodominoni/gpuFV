#include "fieldAdapter.H"

#include "OStringStream.H"
#include "IStringStream.H"
#include "dictionary.H"
#include "fixedGradientFvPatchFields.H"
#include "mixedFvPatchFields.H"
#include "directionMixedFvPatchFields.H"
#include "pressureInletOutletVelocityFvPatchVectorField.H"
#include "symmetryPlanePolyPatch.H"
#include "uniformDimensionedFields.H"
#include "Time.H"

#include <type_traits>

#include "gpufv/Error.hpp"

namespace Foam
{
namespace gpuFV
{

gpufv::BcType bcTypeFromName
(
    const word& type,
    const word& fieldName,
    const word& patchName
)
{
    using gpufv::BcType;

    static const std::pair<const char*, BcType> table[] =
    {
        {"calculated", BcType::calculated},
        {"zeroGradient", BcType::zeroGradient},
        {"fixedValue", BcType::fixedValue},
        {"fixedGradient", BcType::fixedGradient},
        {"mixed", BcType::mixed},
        {"empty", BcType::empty},
        {"symmetryPlane", BcType::symmetryPlane},
        {"symmetry", BcType::symmetry},
        {"slip", BcType::slip},
        {"noSlip", BcType::noSlip},
        {"inletOutlet", BcType::inletOutlet},
        {"pressureInletOutletVelocity", BcType::pressureInletOutletVelocity},
        {"fixedFluxPressure", BcType::fixedFluxPressure},
        {"totalPressure", BcType::totalPressure},
        {"prghTotalPressure", BcType::prghTotalPressure}
    };

    std::string supported;
    for (const auto& entry : table)
    {
        if (type == entry.first)
        {
            return entry.second;
        }
        supported += std::string(supported.empty() ? "" : ", ") + entry.first;
    }

    throw gpufv::Error
    (
        gpufv::ErrorCode::unsupported,
        "Field " + fieldName + ", patch " + patchName
      + ": boundary condition type '" + type
      + "' is not supported on the GPU yet. Supported: " + supported
    );
}


gpufv::Dimensions dimensionsOf(const dimensionSet& dims)
{
    if (dims == dimPressure)
    {
        return gpufv::Dimensions::pressure;
    }
    if (dims == dimPressure/dimDensity)
    {
        return gpufv::Dimensions::kinematicPressure;
    }
    return gpufv::Dimensions::other;
}


// * * * * * * * * * * * * * * * * fieldUpload  * * * * * * * * * * * * * * //

const double* fieldUpload::keep(std::vector<double> data)
{
    arrays_.push_back(std::move(data));
    return arrays_.back().data();
}


const char* fieldUpload::keep(const std::string& s)
{
    strings_.push_back(s);
    return strings_.back().c_str();
}


template<class Type>
void fieldUpload::addCoeff
(
    const label patchi,
    const char* name,
    const Field<Type>& values
)
{
    const label nCmpt = pTraits<Type>::nComponents;
    const double* p = reinterpret_cast<const double*>(values.cdata());

    gpufv::BcCoeffView c;
    c.name = keep(name);
    c.nComponents = int(nCmpt);
    c.values = keep(std::vector<double>(p, p + nCmpt*values.size()));
    coeffs_[patchi].push_back(c);
}


void fieldUpload::addWord(const label patchi, const char* key, const word& value)
{
    words_[patchi].push_back(gpufv::BcWordView{keep(key), keep(value)});
}


namespace
{

//- The patch field's own description of itself, as a dictionary
template<class Type>
dictionary writtenDict(const fvPatchField<Type>& pf)
{
    OStringStream os;
    pf.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}


//- The registered uniform field, or else read from constant/ (optional
//  ones default to zero, as OpenFOAM's readhRef)
template<class Type>
dimensioned<Type> uniformField
(
    const objectRegistry& db,
    const word& name,
    const dimensionSet& dims,
    const bool optional
)
{
    typedef UniformDimensionedField<Type> fieldType;
    if (db.foundObject<fieldType>(name))
    {
        return db.lookupObject<fieldType>(name);
    }
    const Time& time = db.time();
    IOobject io
    (
        name, time.constant(), time,
        optional ? IOobject::READ_IF_PRESENT : IOobject::MUST_READ,
        IOobject::NO_WRITE, false
    );
    if (optional && !io.headerOk())
    {
        return dimensioned<Type>(name, dims, Zero);
    }
    io.readOpt() = IOobject::MUST_READ;
    return fieldType(io);
}

dimensionedVector gravity(const objectRegistry& db)
{
    return uniformField<vector>(db, "g", dimAcceleration, false);
}

dimensionedScalar hRef(const objectRegistry& db)
{
    return uniformField<scalar>(db, "hRef", dimLength, true);
}

} // namespace


template<class Type>
void fieldUpload::buildPatches(const VolField<Type>& field)
{
    const label nCmpt = pTraits<Type>::nComponents;
    const label nPatches = field.boundaryField().size();

    coeffs_.assign(nPatches, {});
    words_.assign(nPatches, {});
    values_.assign(nPatches, {});
    patches_.assign(nPatches, gpufv::PatchFieldView());

    forAll(field.boundaryField(), patchi)
    {
        const fvPatchField<Type>& pf = field.boundaryField()[patchi];
        gpufv::PatchFieldView& pv = patches_[patchi];

        pv.type = bcTypeFromName(pf.type(), field.name(), pf.patch().name());
        pv.size = pf.size();
        const double* vp = reinterpret_cast<const double*>(pf.cdata());
        pv.value = keep(std::vector<double>(vp, vp + nCmpt*pf.size()));

        switch (pv.type)
        {
            case gpufv::BcType::fixedGradient:
            case gpufv::BcType::fixedFluxPressure:
            {
                addCoeff
                (
                    patchi, "gradient",
                    refCast<const fixedGradientFvPatchField<Type>>(pf)
                   .gradient()
                );
                break;
            }

            case gpufv::BcType::mixed:
            case gpufv::BcType::inletOutlet:
            {
                const mixedFvPatchField<Type>& mp =
                    refCast<const mixedFvPatchField<Type>>(pf);
                addCoeff(patchi, "refValue", mp.refValue());
                addCoeff(patchi, "refGradient", mp.refGrad());
                addCoeff(patchi, "valueFraction", mp.valueFraction());

                if (pv.type == gpufv::BcType::inletOutlet)
                {
                    const dictionary d(writtenDict(pf));
                    addWord(patchi, "phi", d.lookupOrDefault<word>("phi", "phi"));
                }
                break;
            }

            case gpufv::BcType::pressureInletOutletVelocity:
            {
                if constexpr (std::is_same<Type, vector>::value)
                {
                    const pressureInletOutletVelocityFvPatchVectorField& pp =
                        refCast
                        <
                            const pressureInletOutletVelocityFvPatchVectorField
                        >(pf);

                    addCoeff(patchi, "refValue", pp.refValue());
                    addCoeff(patchi, "refGradient", pp.refGrad());
                    addWord(patchi, "phi", pp.phiName());

                    if (pp.tangentialVelocity().valid())
                    {
                        const vector tv =
                            pp.tangentialVelocity()->value
                            (
                                field.time().value()
                            );
                        gpufv::BcValueView v;
                        v.key = keep("tangentialVelocity");
                        v.nComponents = 3;
                        v.values[0] = tv.x();
                        v.values[1] = tv.y();
                        v.values[2] = tv.z();
                        values_[patchi].push_back(v);
                    }
                }
                break;
            }

            case gpufv::BcType::symmetryPlane:
            {
                // The plane normal of the symmetryPlane polyPatch
                const polyPatch& pp = pf.patch().patch();
                if (isA<symmetryPlanePolyPatch>(pp))
                {
                    const vector& n =
                        refCast<const symmetryPlanePolyPatch>(pp).n();
                    gpufv::BcValueView v;
                    v.key = keep("n");
                    v.nComponents = 3;
                    v.values[0] = n.x();
                    v.values[1] = n.y();
                    v.values[2] = n.z();
                    values_[patchi].push_back(v);
                }
                break;
            }

            case gpufv::BcType::totalPressure:
            case gpufv::BcType::prghTotalPressure:
            {
                if constexpr (std::is_same<Type, scalar>::value)
                {
                    const dictionary d(writtenDict(pf));
                    addCoeff(patchi, "p0", scalarField("p0", d, pf.size()));
                    addWord(patchi, "U", d.lookupOrDefault<word>("U", "U"));
                    addWord(patchi, "phi", d.lookupOrDefault<word>("phi", "phi"));
                    addWord(patchi, "rho", d.lookupOrDefault<word>("rho", "rho"));
                    addWord(patchi, "psi", d.lookupOrDefault<word>("psi", "none"));

                    if (pv.type == gpufv::BcType::prghTotalPressure)
                    {
                        // PrghPressure::updateCoeffs: (g & Cf) - ghRef,
                        // ghRef = -mag(g)*hRef
                        const vector g = gravity(field.db()).value();
                        const scalar ghRef = -mag(g)*hRef(field.db()).value();
                        addCoeff
                        (
                            patchi, "ghf",
                            scalarField((g & pf.patch().Cf()) - ghRef)
                        );
                    }
                }
                break;
            }

            default:
                break;
        }
    }

    for (label patchi = 0; patchi < nPatches; patchi++)
    {
        gpufv::PatchFieldView& pv = patches_[patchi];
        pv.nCoeffs = int(coeffs_[patchi].size());
        pv.coeffs = coeffs_[patchi].data();
        pv.nWords = int(words_[patchi].size());
        pv.words = words_[patchi].data();
        pv.nValues = int(values_[patchi].size());
        pv.values = values_[patchi].data();
    }
}


fieldUpload::fieldUpload(const volScalarField& field)
:
    name_(field.name())
{
    buildPatches(field);
    view_.name = name_.c_str();
    view_.kind = gpufv::FieldKind::volScalar;
    view_.dimensions = dimensionsOf(field.dimensions());
    view_.internal = field.primitiveField().cdata();
    view_.patches = patches_.data();
}


fieldUpload::fieldUpload(const volVectorField& field)
:
    name_(field.name())
{
    buildPatches(field);
    view_.name = name_.c_str();
    view_.kind = gpufv::FieldKind::volVector;
    view_.dimensions = dimensionsOf(field.dimensions());
    view_.internal =
        reinterpret_cast<const double*>(field.primitiveField().cdata());
    view_.patches = patches_.data();
}


fieldUpload::fieldUpload(const volTensorField& field)
:
    name_(field.name())
{
    buildPatches(field);
    view_.name = name_.c_str();
    view_.kind = gpufv::FieldKind::volTensor;
    view_.dimensions = dimensionsOf(field.dimensions());
    view_.internal =
        reinterpret_cast<const double*>(field.primitiveField().cdata());
    view_.patches = patches_.data();
}


template<class Type>
void fieldUpload::buildSurface(const SurfaceField<Type>& field)
{
    const label nPatches = field.boundaryField().size();
    patches_.assign(nPatches, gpufv::PatchFieldView());

    forAll(field.boundaryField(), patchi)
    {
        const fvsPatchField<Type>& pf = field.boundaryField()[patchi];
        patches_[patchi].type = gpufv::BcType::calculated;
        patches_[patchi].size = pf.size();
        patches_[patchi].value = reinterpret_cast<const double*>(pf.cdata());
    }

    view_.name = name_.c_str();
    view_.dimensions = dimensionsOf(field.dimensions());
    view_.internal =
        reinterpret_cast<const double*>(field.primitiveField().cdata());
    view_.patches = patches_.data();
}


fieldUpload::fieldUpload(const surfaceScalarField& field)
:
    name_(field.name())
{
    buildSurface(field);
    view_.kind = gpufv::FieldKind::surfaceScalar;
}


fieldUpload::fieldUpload(const surfaceVectorField& field)
:
    name_(field.name())
{
    buildSurface(field);
    view_.kind = gpufv::FieldKind::surfaceVector;
}


// * * * * * * * * * * * * * * * * Downloads  * * * * * * * * * * * * * * * //

template<class Type>
void downloadInto(gpufv::Engine& engine, const int id, VolField<Type>& field)
{
    typename VolField<Type>::Boundary& bf = field.boundaryFieldRef();

    std::vector<double*> patchPtrs(bf.size(), nullptr);
    forAll(bf, patchi)
    {
        if (bf[patchi].size())
        {
            patchPtrs[patchi] = reinterpret_cast<double*>(bf[patchi].begin());
        }
    }

    gpufv::FieldOutView out;
    out.internal = reinterpret_cast<double*>(field.primitiveFieldRef().begin());
    out.patchValues = patchPtrs.data();
    engine.downloadField(id, out);
}


template<class Type>
void downloadInto
(
    gpufv::Engine& engine,
    const int id,
    SurfaceField<Type>& field
)
{
    typename SurfaceField<Type>::Boundary& bf = field.boundaryFieldRef();

    std::vector<double*> patchPtrs(bf.size(), nullptr);
    forAll(bf, patchi)
    {
        if (bf[patchi].size())
        {
            patchPtrs[patchi] = reinterpret_cast<double*>(bf[patchi].begin());
        }
    }

    gpufv::FieldOutView out;
    out.internal = reinterpret_cast<double*>(field.primitiveFieldRef().begin());
    out.patchValues = patchPtrs.data();
    engine.downloadField(id, out);
}


std::vector<double> downloadFlat
(
    gpufv::Engine& engine,
    const int id,
    const fvMesh& mesh,
    const int nCmpt,
    const bool surface
)
{
    const label nInternal = surface ? mesh.nInternalFaces() : mesh.nCells();
    std::vector<double> internal(nCmpt*nInternal);

    std::vector<std::vector<double>> patches(mesh.boundary().size());
    std::vector<double*> patchPtrs(mesh.boundary().size(), nullptr);
    forAll(mesh.boundary(), patchi)
    {
        patches[patchi].resize(nCmpt*mesh.boundary()[patchi].size());
        if (patches[patchi].size())
        {
            patchPtrs[patchi] = patches[patchi].data();
        }
    }

    gpufv::FieldOutView out;
    out.internal = internal.data();
    out.patchValues = patchPtrs.data();
    engine.downloadField(id, out);

    std::vector<double> flat(std::move(internal));
    for (const auto& p : patches)
    {
        flat.insert(flat.end(), p.begin(), p.end());
    }
    return flat;
}


namespace
{

template<class Type, class GeoField>
std::vector<double> flatValuesImpl(const GeoField& field)
{
    const label nCmpt = pTraits<Type>::nComponents;
    const double* ip =
        reinterpret_cast<const double*>(field.primitiveField().cdata());
    std::vector<double> flat(ip, ip + nCmpt*field.primitiveField().size());

    forAll(field.boundaryField(), patchi)
    {
        const Field<Type>& pf = field.boundaryField()[patchi];
        const double* pp = reinterpret_cast<const double*>(pf.cdata());
        flat.insert(flat.end(), pp, pp + nCmpt*pf.size());
    }
    return flat;
}

} // namespace


template<class Type>
std::vector<double> flatValues(const VolField<Type>& field)
{
    return flatValuesImpl<Type>(field);
}


template<class Type>
std::vector<double> flatValues(const SurfaceField<Type>& field)
{
    return flatValuesImpl<Type>(field);
}


// Explicit instantiations
template void downloadInto(gpufv::Engine&, int, volScalarField&);
template void downloadInto(gpufv::Engine&, int, volVectorField&);
template void downloadInto(gpufv::Engine&, int, volTensorField&);
template void downloadInto(gpufv::Engine&, int, surfaceScalarField&);
template void downloadInto(gpufv::Engine&, int, surfaceVectorField&);
template std::vector<double> flatValues(const VolField<scalar>&);
template std::vector<double> flatValues(const VolField<vector>&);
template std::vector<double> flatValues(const VolField<tensor>&);
template std::vector<double> flatValues(const SurfaceField<scalar>&);
template std::vector<double> flatValues(const SurfaceField<vector>&);

} // namespace gpuFV
} // namespace Foam
