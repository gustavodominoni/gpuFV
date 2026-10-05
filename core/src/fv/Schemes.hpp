// Discretisation-scheme selection, with OpenFOAM's fvSchemes semantics:
// an operator looks up its scheme by name (e.g. "div(rhoPhi,U)") in the
// category, falling back to a matching regular-expression key and then to
// the category default.

#pragma once

#include <map>
#include <string>
#include <vector>

#include "gpufv/Operators.hpp"

namespace gpufv
{
namespace fv
{

enum class InterpKind
{
    linear,
    upwind,
    linearUpwind,
    vanLeer
};

struct InterpScheme
{
    InterpKind kind = InterpKind::linear;

    //- linearUpwind: name of the gradient scheme entry, e.g. "grad(U)"
    std::string gradName;

    //- interpolationSchemes entries: the flux named in the entry
    //  ("upwind phi"), empty otherwise
    std::string fluxName;

    //- True for schemes that need a face flux
    bool needsFlux() const
    {
        return kind != InterpKind::linear;
    }

    //- True for schemes with an explicit correction (corrected())
    bool corrected() const
    {
        return kind == InterpKind::linearUpwind;
    }

    //- True for limited schemes whose weights depend on the field
    bool limited() const
    {
        return kind == InterpKind::vanLeer;
    }
};

//- Gauss gradient with linear interpolation (the only one supported)
struct GradScheme
{
    InterpScheme interp;
};

struct DivScheme
{
    InterpScheme interp;
};

struct LaplacianScheme
{
    InterpScheme gammaInterp;
    bool corrected = true;
};

enum class DdtKind
{
    Euler
};


class Schemes
{
    struct Entry
    {
        std::string key;
        std::string value;
        bool pattern = false;
    };

    //- category -> entries in definition order
    std::map<std::string, std::vector<Entry>> categories_;

    //- Tokens of the scheme for name in category
    std::vector<std::string> lookup
    (
        const std::string& category,
        const std::string& name
    ) const;

    static InterpScheme parseInterp
    (
        const std::vector<std::string>& tokens,
        std::size_t start,
        bool fluxNameInSpec,
        const std::string& context
    );

public:

    void set(const SchemeEntry* entries, int n);

    GradScheme grad(const std::string& name) const;

    DivScheme div(const std::string& name) const;

    LaplacianScheme laplacian(const std::string& name) const;

    //- interpolationSchemes entry. Without fluxGiven, a flux-based scheme
    //  names its flux in the entry ("upwind phi"), as when OpenFOAM
    //  constructs the scheme from the mesh only.
    InterpScheme interpolation
    (
        const std::string& name,
        bool fluxGiven = false
    ) const;

    //- True for "corrected", false for "uncorrected"
    bool snGradCorrected(const std::string& name) const;

    DdtKind ddt(const std::string& name) const;
};

} // namespace fv
} // namespace gpufv
