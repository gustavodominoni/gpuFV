// Host-side field storage behind a FieldView, for unit tests.

#pragma once

#include <array>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "BoxMesh.hpp"
#include "gpufv/FieldView.hpp"

namespace gpufv::test
{

//- Owning storage behind a FieldView
struct HostField
{
    std::string name;
    FieldKind kind = FieldKind::volScalar;
    Dimensions dims = Dimensions::other;
    std::vector<double> internal;

    struct Patch
    {
        BcType type = BcType::calculated;
        std::vector<double> value;
        std::map<std::string, std::vector<double>> coeffs;
        std::map<std::string, std::string> words;
        std::map<std::string, std::array<double, 3>> values;

        // Views (rebuilt by view())
        std::vector<BcCoeffView> coeffViews;
        std::vector<BcWordView> wordViews;
        std::vector<BcValueView> valueViews;
    };
    std::vector<Patch> patches;
    std::vector<PatchFieldView> patchViews;

    int ncmpt() const
    {
        return nComponents(kind);
    }

    FieldView view()
    {
        patchViews.clear();
        for (Patch& p : patches)
        {
            p.coeffViews.clear();
            for (auto& [n, v] : p.coeffs)
            {
                const int nc =
                    (n == "valueFraction" || n == "p0") ? 1 : ncmpt();
                p.coeffViews.push_back(BcCoeffView{n.c_str(), nc, v.data()});
            }
            p.wordViews.clear();
            for (auto& [k, v] : p.words)
            {
                p.wordViews.push_back(BcWordView{k.c_str(), v.c_str()});
            }
            p.valueViews.clear();
            for (auto& [k, v] : p.values)
            {
                BcValueView bv;
                bv.key = k.c_str();
                bv.nComponents = 3;
                bv.values[0] = v[0];
                bv.values[1] = v[1];
                bv.values[2] = v[2];
                p.valueViews.push_back(bv);
            }

            PatchFieldView pv;
            pv.type = p.type;
            pv.size = label(p.value.size()/ncmpt());
            pv.value = p.value.data();
            pv.nCoeffs = int(p.coeffViews.size());
            pv.coeffs = p.coeffViews.data();
            pv.nWords = int(p.wordViews.size());
            pv.words = p.wordViews.data();
            pv.nValues = int(p.valueViews.size());
            pv.values = p.valueViews.data();
            patchViews.push_back(pv);
        }

        FieldView v;
        v.name = name.c_str();
        v.kind = kind;
        v.dimensions = dims;
        v.internal = internal.data();
        v.patches = patchViews.data();
        return v;
    }
};


inline std::mt19937_64& rng()
{
    static std::mt19937_64 gen(12345);
    return gen;
}


inline std::vector<double> random
(
    const std::size_t n,
    const double lo,
    const double hi
)
{
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<double> v(n);
    for (double& x : v)
    {
        x = dist(rng());
    }
    return v;
}


//- A field with random values and the given patch types
inline HostField makeField
(
    const BoxMesh& m,
    const std::string& name,
    const FieldKind kind,
    const std::vector<BcType>& types
)
{
    HostField f;
    f.name = name;
    f.kind = kind;
    const int nc = nComponents(kind);
    const label nInternal =
        kind == FieldKind::surfaceScalar ? m.nInternalFaces : m.nCells();
    f.internal = random(std::size_t(nc)*nInternal, -2, 2);

    for (std::size_t p = 0; p < m.patches.size(); p++)
    {
        HostField::Patch hp;
        hp.type = types[p];
        const label size =
            m.patchTypes[p] == "empty" ? 0 : m.patches[p].size;
        hp.value = random(std::size_t(nc)*size, -1, 1);
        f.patches.push_back(hp);
    }
    return f;
}

} // namespace gpufv::test
