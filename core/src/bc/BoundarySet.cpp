#include "bc/BoundarySet.hpp"

#include <cstring>
#include <string>

#include "gpufv/Error.hpp"

namespace gpufv
{

namespace
{

const BcCoeffView* findCoeff(const PatchFieldView& pv, const char* name)
{
    for (int i = 0; i < pv.nCoeffs; i++)
    {
        if (pv.coeffs[i].name && std::strcmp(pv.coeffs[i].name, name) == 0)
        {
            return &pv.coeffs[i];
        }
    }
    return nullptr;
}

const char* findWord(const PatchFieldView& pv, const char* key)
{
    for (int i = 0; i < pv.nWords; i++)
    {
        if (pv.words[i].key && std::strcmp(pv.words[i].key, key) == 0)
        {
            return pv.words[i].value;
        }
    }
    return nullptr;
}

const BcValueView* findValue(const PatchFieldView& pv, const char* key)
{
    for (int i = 0; i < pv.nValues; i++)
    {
        if (pv.values[i].key && std::strcmp(pv.values[i].key, key) == 0)
        {
            return &pv.values[i];
        }
    }
    return nullptr;
}

} // namespace


BoundarySet::BoundarySet
(
    const UnstructuredMesh& mesh,
    const FieldView& view,
    const int nCmpt
)
:
    nCmpt_(nCmpt),
    dimensions_(view.dimensions)
{
    const DeviceBucketScope bucketScope(DeviceBucket::boundaryConditions);
    const label nBoundary = mesh.summary().nBoundaryFaces;
    const std::vector<PatchInfo>& meshPatches = mesh.patches();
    const std::vector<scalar>& Sf = mesh.hostSf();
    const std::vector<scalar>& magSf = mesh.hostMagSf();

    std::vector<std::int8_t> kind(nBoundary, std::int8_t(BcKind::empty));
    std::vector<scalar> refValue(std::size_t(nCmpt)*nBoundary, 0);
    std::vector<scalar> refGrad(std::size_t(nCmpt)*nBoundary, 0);
    std::vector<scalar> valueFraction(nBoundary, 0);
    std::vector<scalar> patchHasTv(meshPatches.size(), 0);
    std::vector<scalar> patchTvMagSqr(meshPatches.size(), 0);

    const std::string fieldName = view.name ? view.name : "";

    auto fail = [&](const label patchi, const ErrorCode code, const std::string& msg)
    {
        throw Error
        (
            code,
            "Field " + fieldName + ", patch " + meshPatches[patchi].name
          + ": " + msg
        );
    };

    // Copy a per-face coefficient array of the patch into a component-major
    // boundary array
    auto copyCoeff =
        [&](const label patchi, const PatchFieldView& pv, const char* name,
            std::vector<scalar>& dest, const int ncmpt, const bool required)
        {
            const BcCoeffView* c = findCoeff(pv, name);
            if (!c || !c->values)
            {
                if (required)
                {
                    fail
                    (
                        patchi, ErrorCode::invalidArgument,
                        std::string("missing coefficient '") + name + "'"
                    );
                }
                return;
            }
            if (c->nComponents != ncmpt)
            {
                fail
                (
                    patchi, ErrorCode::invalidArgument,
                    std::string("coefficient '") + name
                  + "' has the wrong number of components"
                );
            }
            const label b0 = meshPatches[patchi].boundaryStart;
            for (label i = 0; i < pv.size; i++)
            {
                for (int d = 0; d < ncmpt; d++)
                {
                    dest[std::size_t(d)*nBoundary + b0 + i] =
                        c->values[ncmpt*i + d];
                }
            }
        };

    auto setNames = [&](const PatchFieldView& pv, PatchBc& bc)
    {
        if (const char* w = findWord(pv, "phi"))
        {
            bc.phiName = w;
        }
        if (const char* w = findWord(pv, "U"))
        {
            bc.UName = w;
        }
        if (const char* w = findWord(pv, "rho"))
        {
            bc.rhoName = w;
        }
    };

    for (label patchi = 0; patchi < label(meshPatches.size()); patchi++)
    {
        const PatchInfo& mp = meshPatches[patchi];
        const PatchFieldView& pv = view.patches[patchi];
        PatchBc bc;
        bc.type = pv.type;

        if (mp.empty)
        {
            if (pv.type != BcType::empty || pv.size != 0)
            {
                fail
                (
                    patchi, ErrorCode::invalidArgument,
                    "empty patch needs an empty boundary condition"
                );
            }
            bc.kind = BcKind::empty;
            patches_.push_back(bc);
            continue;
        }

        if (pv.size != mp.size)
        {
            fail(patchi, ErrorCode::invalidArgument, "size mismatch");
        }

        if (nCmpt == 9)
        {
            if
            (
                pv.type == BcType::symmetry
             || pv.type == BcType::symmetryPlane
            )
            {
                // Constraint patches impose these types on every field.
                // Tensor fields keep their values; evaluating the
                // condition (transform of a tensor) is not implemented and
                // evaluate() refuses it.
                tensorTransformPatches_ = true;
            }
            else if
            (
                pv.type != BcType::calculated
             && pv.type != BcType::zeroGradient
             && pv.type != BcType::fixedValue
            )
            {
                fail
                (
                    patchi, ErrorCode::unsupported,
                    std::string("boundary condition ") + bcTypeName(pv.type)
                  + " is not supported for tensor fields"
                );
            }
        }

        const label b0 = mp.boundaryStart;
        auto setKind = [&](const BcKind k)
        {
            bc.kind = k;
            for (label i = 0; i < mp.size; i++)
            {
                kind[b0 + i] = std::int8_t(k);
            }
        };

        switch (pv.type)
        {
            case BcType::calculated:
                setKind(BcKind::hold);
                break;

            case BcType::zeroGradient:
                setKind(BcKind::zeroGradient);
                break;

            case BcType::fixedValue:
            case BcType::noSlip:
            {
                setKind(BcKind::fixedValue);
                BcCoeffView value{"value", nCmpt, pv.value};
                PatchFieldView withValue = pv;
                withValue.nCoeffs = 1;
                withValue.coeffs = &value;
                copyCoeff(patchi, withValue, "value", refValue, nCmpt, true);
                break;
            }

            case BcType::fixedGradient:
            case BcType::fixedFluxPressure:
                setKind(BcKind::fixedGradient);
                copyCoeff(patchi, pv, "gradient", refGrad, nCmpt, true);
                break;

            case BcType::mixed:
                setKind(BcKind::mixed);
                copyCoeff(patchi, pv, "refValue", refValue, nCmpt, true);
                copyCoeff(patchi, pv, "refGradient", refGrad, nCmpt, true);
                copyCoeff(patchi, pv, "valueFraction", valueFraction, 1, true);
                break;

            case BcType::inletOutlet:
                setKind(BcKind::inletOutlet);
                setNames(pv, bc);
                copyCoeff(patchi, pv, "refValue", refValue, nCmpt, true);
                copyCoeff(patchi, pv, "refGradient", refGrad, nCmpt, false);
                needsPhi_ = true;
                break;

            case BcType::slip:
            case BcType::symmetry:
                setKind(BcKind::symmetry);
                break;

            case BcType::symmetryPlane:
            {
                // OpenFOAM uses the patch-average normal of the
                // symmetryPlane polyPatch, kept in refValue
                setKind(BcKind::symmetryPlane);
                scalar n[3] = {0, 0, 0};
                if (const BcValueView* nv = findValue(pv, "n"))
                {
                    for (int d = 0; d < 3; d++)
                    {
                        n[d] = nv->values[d];
                    }
                }
                else
                {
                    // gAverage(nf) of a serial patch
                    for (label i = 0; i < mp.size; i++)
                    {
                        const label f = mp.start + i;
                        for (int d = 0; d < 3; d++)
                        {
                            n[d] += Sf[3*f + d]/magSf[f];
                        }
                    }
                    for (int d = 0; d < 3; d++)
                    {
                        n[d] /= scalar(mp.size);
                    }
                }
                if (nCmpt == 3)
                {
                    for (label i = 0; i < mp.size; i++)
                    {
                        for (int d = 0; d < 3; d++)
                        {
                            refValue[d*std::size_t(nBoundary) + b0 + i] = n[d];
                        }
                    }
                }
                break;
            }

            case BcType::pressureInletOutletVelocity:
            {
                if (nCmpt != 3)
                {
                    fail
                    (
                        patchi, ErrorCode::invalidArgument,
                        "pressureInletOutletVelocity needs a vector field"
                    );
                }
                setKind(BcKind::pressureInletOutletVelocity);
                setNames(pv, bc);
                needsPhi_ = true;
                copyCoeff(patchi, pv, "refGradient", refGrad, 3, false);

                if (const BcValueView* tv = findValue(pv, "tangentialVelocity"))
                {
                    bc.hasTangentialVelocity = true;
                    for (int d = 0; d < 3; d++)
                    {
                        bc.tangentialVelocity[d] = tv->values[d];
                    }

                    // refValue = tv - n*(n & tv), as in updateCoeffs()
                    const scalar* t = bc.tangentialVelocity;
                    for (label i = 0; i < mp.size; i++)
                    {
                        const label f = mp.start + i;
                        const scalar nx = Sf[3*f]/magSf[f];
                        const scalar ny = Sf[3*f + 1]/magSf[f];
                        const scalar nz = Sf[3*f + 2]/magSf[f];
                        const scalar nt = nx*t[0] + ny*t[1] + nz*t[2];
                        refValue[b0 + i] = t[0] - nx*nt;
                        refValue[std::size_t(nBoundary) + b0 + i] = t[1] - ny*nt;
                        refValue[2*std::size_t(nBoundary) + b0 + i] =
                            t[2] - nz*nt;
                    }

                    patchHasTv[patchi] = 1;
                    patchTvMagSqr[patchi] = t[0]*t[0] + t[1]*t[1] + t[2]*t[2];
                }
                else
                {
                    copyCoeff(patchi, pv, "refValue", refValue, 3, false);
                }
                break;
            }

            case BcType::totalPressure:
            case BcType::prghTotalPressure:
            {
                const bool prgh = pv.type == BcType::prghTotalPressure;
                if (nCmpt != 1)
                {
                    fail
                    (
                        patchi, ErrorCode::invalidArgument,
                        "totalPressure needs a scalar field"
                    );
                }
                const char* psi = findWord(pv, "psi");
                if (psi && std::strcmp(psi, "none") != 0)
                {
                    fail
                    (
                        patchi, ErrorCode::unsupported,
                        "totalPressure with psi (compressible) is not"
                        " supported"
                    );
                }
                if
                (
                    dimensions_ != Dimensions::pressure
                 && dimensions_ != Dimensions::kinematicPressure
                )
                {
                    fail
                    (
                        patchi, ErrorCode::invalidArgument,
                        "totalPressure needs pressure dimensions"
                    );
                }
                if (prgh && dimensions_ != Dimensions::pressure)
                {
                    fail
                    (
                        patchi, ErrorCode::unsupported,
                        "prghTotalPressure needs dimensions of pressure"
                    );
                }
                setKind
                (
                    prgh ? BcKind::prghTotalPressure : BcKind::totalPressure
                );
                setNames(pv, bc);
                copyCoeff(patchi, pv, "p0", refValue, 1, true);
                if (prgh)
                {
                    copyCoeff(patchi, pv, "ghf", refGrad, 1, true);
                }
                needsPhi_ = true;
                needsU_ = true;
                needsRho_ = (dimensions_ == Dimensions::pressure);
                hasTotalPressure_ = true;
                break;
            }

            case BcType::empty:
                fail
                (
                    patchi, ErrorCode::invalidArgument,
                    "empty boundary condition on a non-empty patch"
                );
                break;
        }

        patches_.push_back(bc);
    }

    // All patches needing a dependency must agree on its name
    auto commonName =
        [&](const bool needed, std::string PatchBc::*member, std::string& out)
        {
            if (!needed)
            {
                return;
            }
            bool first = true;
            for (label patchi = 0; patchi < label(patches_.size()); patchi++)
            {
                const PatchBc& bc = patches_[patchi];
                const bool uses =
                    bc.kind == BcKind::inletOutlet
                 || bc.kind == BcKind::pressureInletOutletVelocity
                 || isTotalPressureKind(bc.kind);
                if (!uses)
                {
                    continue;
                }
                if (first)
                {
                    out = bc.*member;
                    first = false;
                }
                else if (out != bc.*member)
                {
                    fail
                    (
                        patchi, ErrorCode::unsupported,
                        "patches of one field must use the same dependency"
                        " field names"
                    );
                }
            }
        };

    commonName(needsPhi_, &PatchBc::phiName, phiName_);
    commonName(needsU_, &PatchBc::UName, UName_);
    commonName(needsRho_, &PatchBc::rhoName, rhoName_);

    kind_.upload(kind.data(), kind.size());
    refValue_.upload(refValue.data(), refValue.size());
    refGrad_.upload(refGrad.data(), refGrad.size());
    valueFraction_.upload(valueFraction.data(), valueFraction.size());
    patchHasTv_.upload(patchHasTv.data(), patchHasTv.size());
    patchTvMagSqr_.upload(patchTvMagSqr.data(), patchTvMagSqr.size());
}


BoundarySet::BoundarySet(const UnstructuredMesh& mesh, const int nCmpt)
:
    nCmpt_(nCmpt)
{
    const DeviceBucketScope bucketScope(DeviceBucket::boundaryConditions);
    const label nBoundary = mesh.summary().nBoundaryFaces;
    const std::vector<PatchInfo>& meshPatches = mesh.patches();

    std::vector<std::int8_t> kind(nBoundary, std::int8_t(BcKind::hold));
    for (const PatchInfo& mp : meshPatches)
    {
        PatchBc bc;
        bc.type = mp.empty ? BcType::empty : BcType::calculated;
        bc.kind = mp.empty ? BcKind::empty : BcKind::hold;
        patches_.push_back(bc);
        if (mp.empty)
        {
            for (label i = 0; i < mp.size; i++)
            {
                kind[mp.boundaryStart + i] = std::int8_t(BcKind::empty);
            }
        }
    }

    const std::vector<scalar> zeros(std::size_t(nCmpt)*nBoundary, 0);
    kind_.upload(kind.data(), kind.size());
    refValue_.upload(zeros.data(), zeros.size());
    refGrad_.upload(zeros.data(), zeros.size());
    valueFraction_.upload(zeros.data(), nBoundary);
    const std::vector<scalar> patchZeros(meshPatches.size(), 0);
    patchHasTv_.upload(patchZeros.data(), patchZeros.size());
    patchTvMagSqr_.upload(patchZeros.data(), patchZeros.size());
}


bool BoundarySet::hasCalculatedPatches() const
{
    for (const PatchBc& bc : patches_)
    {
        if (bc.kind == BcKind::hold)
        {
            return true;
        }
    }
    return false;
}

} // namespace gpufv
