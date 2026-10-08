#include "schemesAdapter.H"

#include "OStringStream.H"

#include <list>
#include <string>
#include <vector>

namespace Foam
{
namespace gpuFV
{

void uploadSchemes
(
    gpufv::Engine& engine,
    const fvMesh& mesh,
    const std::vector<gpufv::SchemeEntry>& extra
)
{
    const dictionary& dict = mesh.schemes().dict();

    static const char* categories[] =
    {
        "ddtSchemes",
        "interpolationSchemes",
        "divSchemes",
        "gradSchemes",
        "snGradSchemes",
        "laplacianSchemes"
    };

    std::list<std::string> strings;
    auto keep = [&strings](const std::string& s)
    {
        strings.push_back(s);
        return strings.back().c_str();
    };

    std::vector<gpufv::SchemeEntry> entries;

    for (const char* category : categories)
    {
        if (!dict.found(category))
        {
            // fvSchemes::read defaults
            const char* def =
                word(category) == "interpolationSchemes" ? "linear"
              : word(category) == "snGradSchemes" ? "corrected"
              : word(category) == "ddtSchemes" ? "none"
              : nullptr;
            if (def)
            {
                entries.push_back
                (
                    gpufv::SchemeEntry{category, "default", def, false}
                );
            }
            continue;
        }

        const dictionary& sub = dict.subDict(category);
        forAllConstIter(dictionary, sub, iter)
        {
            if (!iter().isStream())
            {
                continue;
            }

            ITstream& is = iter().stream();
            OStringStream os;
            forAll(is, i)
            {
                if (i)
                {
                    os << ' ';
                }
                os << is[i];
            }

            gpufv::SchemeEntry e;
            e.category = category;
            e.key = keep(iter().keyword());
            e.value = keep(os.str());
            e.keyIsPattern = iter().keyword().isPattern();
            entries.push_back(e);
        }
    }

    entries.insert(entries.end(), extra.begin(), extra.end());
    engine.setSchemes(entries.data(), int(entries.size()));
}


void uploadFluxRequired
(
    gpufv::Engine& engine,
    const fvMesh& mesh,
    const wordList& fieldNames
)
{
    forAll(fieldNames, i)
    {
        if (mesh.schemes().fluxRequired(fieldNames[i]))
        {
            engine.setFluxRequired(fieldNames[i].c_str());
        }
    }
}


void uploadSolvers(gpufv::Engine& engine, const dictionary& solvers)
{
    std::list<std::string> strings;
    auto keep = [&strings](const std::string& s)
    {
        strings.push_back(s);
        return strings.back().c_str();
    };

    std::vector<gpufv::SolverEntry> entries;
    forAllConstIter(dictionary, solvers, iter)
    {
        // solution::upgradeSolverDict has made every entry a dictionary
        if (!iter().isDict())
        {
            continue;
        }

        // Numbers with enough digits to read back exactly
        OStringStream os;
        os.precision(17);
        iter().dict().write(os, false);

        gpufv::SolverEntry e;
        e.key = keep(iter().keyword());
        e.dict = keep(os.str());
        e.keyIsPattern = iter().keyword().isPattern();
        entries.push_back(e);
    }

    engine.setSolvers(entries.data(), int(entries.size()));
}


void uploadSolvers(gpufv::Engine& engine, const fvMesh& mesh)
{
    uploadSolvers(engine, mesh.solution().solversDict());
}

} // namespace gpuFV
} // namespace Foam
