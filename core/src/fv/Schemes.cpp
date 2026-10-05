#include "fv/Schemes.hpp"

#include <cctype>
#include <regex>
#include <sstream>
#include <utility>

#include "gpufv/Error.hpp"

namespace gpufv
{
namespace fv
{

namespace
{

std::vector<std::string> tokenize(const std::string& s)
{
    std::istringstream is(s);
    std::vector<std::string> tokens;
    std::string t;
    while (is >> t)
    {
        tokens.push_back(t);
    }
    return tokens;
}

[[noreturn]] void unsupported(const std::string& what)
{
    throw Error(ErrorCode::unsupported, what);
}


//- fvSchemes::filterGroup: remove group extensions (".phase1") from a
//  scheme name, e.g. "div(phi,alpha.phase1)" -> "div(phi,alpha)"
std::string filterGroup(const std::string& name)
{
    std::string filtered;
    bool found = false;
    for (const char c : name)
    {
        if (c == '.')
        {
            found = true;
        }
        else if (!found || !std::isalnum(static_cast<unsigned char>(c)))
        {
            found = false;
            filtered += c;
        }
    }
    return filtered;
}


//- dictionary::lookupEntryPtr(name, false, true): exact key, then the
//  patterns, most recently defined first
const std::string* findEntry
(
    const std::vector<std::pair<std::string, std::string>>& exact,
    const std::vector<std::pair<std::string, std::string>>& patterns,
    const std::string& name
)
{
    for (const auto& e : exact)
    {
        if (e.first == name)
        {
            return &e.second;
        }
    }
    for (auto it = patterns.rbegin(); it != patterns.rend(); ++it)
    {
        if (std::regex_match(name, std::regex(it->first, std::regex::extended)))
        {
            return &it->second;
        }
    }
    return nullptr;
}

} // namespace


void Schemes::set(const SchemeEntry* entries, const int n)
{
    categories_.clear();
    for (int i = 0; i < n; i++)
    {
        const SchemeEntry& e = entries[i];
        if (!e.category || !e.key || !e.value)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "setSchemes: incomplete scheme entry"
            );
        }
        categories_[e.category].push_back({e.key, e.value, e.keyIsPattern});
    }
}


std::vector<std::string> Schemes::lookup
(
    const std::string& category,
    const std::string& name
) const
{
    // fvSchemes::lookupScheme: the name (exact key, then patterns, the
    // most recently defined first), then the name without group
    // extensions, then the category default unless it is "none"
    const auto cat = categories_.find(category);
    const bool filtered = name.find('.') != std::string::npos;
    if (cat != categories_.end())
    {
        std::vector<std::pair<std::string, std::string>> exact, patterns;
        for (const Entry& e : cat->second)
        {
            (e.pattern ? patterns : exact).emplace_back(e.key, e.value);
        }

        if (const std::string* v = findEntry(exact, patterns, name))
        {
            return tokenize(*v);
        }
        if (filtered)
        {
            if
            (
                const std::string* v =
                    findEntry(exact, patterns, filterGroup(name))
            )
            {
                return tokenize(*v);
            }
        }
        for (const auto& e : exact)
        {
            if (e.first == "default")
            {
                const std::vector<std::string> t = tokenize(e.second);
                if (!t.empty() && t[0] != "none")
                {
                    return t;
                }
            }
        }
    }

    throw Error
    (
        ErrorCode::notFound,
        "cannot find scheme for " + name
      + (filtered ? " or " + filterGroup(name) : std::string())
      + " in " + category
    );
}


InterpScheme Schemes::parseInterp
(
    const std::vector<std::string>& tokens,
    std::size_t start,
    const bool fluxNameInSpec,
    const std::string& context
)
{
    if (start >= tokens.size())
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "missing interpolation scheme in " + context
        );
    }

    InterpScheme s;
    const std::string& name = tokens[start++];

    if (name == "linear")
    {
        s.kind = InterpKind::linear;
        return s;
    }

    if (name == "upwind")
    {
        s.kind = InterpKind::upwind;
    }
    else if (name == "linearUpwind")
    {
        s.kind = InterpKind::linearUpwind;
    }
    else if (name == "vanLeer")
    {
        s.kind = InterpKind::vanLeer;
    }
    else
    {
        unsupported
        (
            "interpolation scheme " + name + " (" + context
          + ") is not supported on the GPU"
        );
    }

    // interpolationSchemes give the flux name after the scheme name
    if (fluxNameInSpec && start < tokens.size())
    {
        s.fluxName = tokens[start++];
    }

    if (s.kind == InterpKind::linearUpwind)
    {
        s.gradName = start < tokens.size() ? tokens[start] : "grad";
    }

    return s;
}


GradScheme Schemes::grad(const std::string& name) const
{
    const std::vector<std::string> t = lookup("gradSchemes", name);
    if (t.empty() || t[0] != "Gauss")
    {
        unsupported
        (
            "gradient scheme '" + (t.empty() ? "" : t[0]) + "' for " + name
          + " is not supported on the GPU (only Gauss linear)"
        );
    }
    GradScheme g;
    g.interp = parseInterp(t, 1, false, name);
    if (g.interp.kind != InterpKind::linear)
    {
        unsupported("only Gauss linear gradients are supported (" + name + ")");
    }
    return g;
}


DivScheme Schemes::div(const std::string& name) const
{
    const std::vector<std::string> t = lookup("divSchemes", name);
    std::size_t start = 0;
    if (!t.empty() && t[0] == "bounded")
    {
        unsupported("bounded div schemes are not supported (" + name + ")");
    }
    if (t.empty() || t[start] != "Gauss")
    {
        unsupported
        (
            "div scheme for " + name + " is not supported (only Gauss)"
        );
    }
    DivScheme d;
    d.interp = parseInterp(t, start + 1, false, name);
    return d;
}


LaplacianScheme Schemes::laplacian(const std::string& name) const
{
    const std::vector<std::string> t = lookup("laplacianSchemes", name);
    if (t.size() < 3 || t[0] != "Gauss")
    {
        unsupported
        (
            "laplacian scheme for " + name
          + " is not supported (expected Gauss <interpolation> <snGrad>)"
        );
    }
    LaplacianScheme l;
    l.gammaInterp = parseInterp(t, 1, false, name);
    if (l.gammaInterp.kind != InterpKind::linear)
    {
        unsupported("laplacian " + name + ": only linear interpolation of"
            " the coefficient is supported");
    }
    const std::string& sn = t.back();
    if (sn == "corrected")
    {
        l.corrected = true;
    }
    else if (sn == "uncorrected")
    {
        l.corrected = false;
    }
    else
    {
        unsupported("snGrad scheme " + sn + " is not supported (" + name + ")");
    }
    return l;
}


InterpScheme Schemes::interpolation
(
    const std::string& name,
    const bool fluxGiven
) const
{
    const std::vector<std::string> t = lookup("interpolationSchemes", name);
    return parseInterp(t, 0, !fluxGiven, name);
}


bool Schemes::snGradCorrected(const std::string& name) const
{
    const std::vector<std::string> t = lookup("snGradSchemes", name);
    if (t.empty())
    {
        unsupported("empty snGrad scheme for " + name);
    }
    if (t[0] == "corrected")
    {
        return true;
    }
    if (t[0] == "uncorrected")
    {
        return false;
    }
    unsupported("snGrad scheme " + t[0] + " is not supported (" + name + ")");
}


DdtKind Schemes::ddt(const std::string& name) const
{
    const std::vector<std::string> t = lookup("ddtSchemes", name);
    if (t.empty() || t[0] != "Euler")
    {
        unsupported
        (
            "ddt scheme '" + (t.empty() ? "" : t[0]) + "' for " + name
          + " is not supported on the GPU (only Euler)"
        );
    }
    return DdtKind::Euler;
}

} // namespace fv
} // namespace gpufv
