// Boundary conditions: upload/download round trip, and device evaluation of
// every supported type against a host reference written directly from
// OpenFOAM's formulas.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <random>
#include <string>

#include "BoxMesh.hpp"
#include "gpufv/Engine.hpp"
#include "gpufv/Error.hpp"

using namespace gpufv;
using gpufv::test::BoxMesh;

namespace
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

std::mt19937_64& rng()
{
    static std::mt19937_64 gen(12345);
    return gen;
}

std::vector<double> random(const std::size_t n, const double lo, const double hi)
{
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<double> v(n);
    for (double& x : v)
    {
        x = dist(rng());
    }
    return v;
}

HostField makeField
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

std::vector<double> download(Engine& e, const int id, const BoxMesh& m, HostField& f)
{
    // Returns the boundary values of all non-empty patches concatenated
    const int nc = f.ncmpt();
    std::vector<std::vector<double>> patchValues(m.patches.size());
    std::vector<double*> ptrs(m.patches.size(), nullptr);
    for (std::size_t p = 0; p < m.patches.size(); p++)
    {
        patchValues[p].resize(f.patches[p].value.size());
        ptrs[p] = patchValues[p].data();
    }
    std::vector<double> internal(f.internal.size());

    FieldOutView out;
    out.internal = internal.data();
    out.patchValues = ptrs.data();
    e.downloadField(id, out);

    REQUIRE(internal == f.internal);

    std::vector<double> all;
    for (auto& pv : patchValues)
    {
        all.insert(all.end(), pv.begin(), pv.end());
    }
    (void)nc;
    return all;
}

bool close(const double a, const double b)
{
#ifdef GPUFV_ORACLE
    return a == b;
#else
    return std::abs(a - b) <= 1e-13*std::max(1.0, std::abs(b));
#endif
}

double neg(const double x)
{
    return x < 0 ? 1.0 : 0.0;
}

} // namespace


TEST_CASE("fields round-trip unchanged through the device")
{
    const BoxMesh m(4, 3, 2);
    auto e = Engine::create();
    e->setMesh(m.view());

    HostField s = makeField
    (
        m, "T", FieldKind::volScalar,
        {BcType::zeroGradient, BcType::fixedValue, BcType::calculated,
         BcType::zeroGradient, BcType::calculated, BcType::fixedValue}
    );
    HostField v = makeField
    (
        m, "U", FieldKind::volVector,
        {BcType::slip, BcType::fixedValue, BcType::calculated,
         BcType::zeroGradient, BcType::symmetryPlane, BcType::noSlip}
    );
    HostField phi = makeField
    (
        m, "phi", FieldKind::surfaceScalar,
        std::vector<BcType>(6, BcType::calculated)
    );

    const int is = e->addField(s.view());
    const int iv = e->addField(v.view());
    const int ip = e->addField(phi.view());

    REQUIRE(e->nFields() == 3);
    REQUIRE(e->findField("U") == iv);
    REQUIRE(e->findField("nope") == -1);

    const std::vector<std::pair<int, HostField*>> all =
        {{is, &s}, {iv, &v}, {ip, &phi}};
    for (auto [id, f] : all)
    {
        const std::vector<double> b = download(*e, id, m, *f);
        std::vector<double> expected;
        for (auto& p : f->patches)
        {
            expected.insert(expected.end(), p.value.begin(), p.value.end());
        }
        REQUIRE(b == expected);
    }

    REQUIRE_THROWS_AS(e->addField(s.view()), Error);
}


TEST_CASE("boundary evaluation matches OpenFOAM's formulas")
{
    const BoxMesh m(4, 3, 2, 1.0, 2.0, 0.5);
    auto e = Engine::create();
    e->setMesh(m.view());

    const label nB = m.nBoundaryFaces();
    const std::array<double, 3> tv = {0.1, -0.2, 0.3};

    // Flux with mixed signs on the boundary
    HostField phi = makeField
    (
        m, "phi", FieldKind::surfaceScalar,
        std::vector<BcType>(6, BcType::calculated)
    );

    // Density for totalPressure
    HostField rho = makeField
    (
        m, "rho", FieldKind::volScalar,
        std::vector<BcType>(6, BcType::zeroGradient)
    );
    for (double& x : rho.internal) x = std::abs(x) + 1;

    // Velocity: one BC type per patch
    HostField U = makeField
    (
        m, "U", FieldKind::volVector,
        {BcType::pressureInletOutletVelocity, BcType::slip,
         BcType::noSlip, BcType::fixedValue,
         BcType::inletOutlet, BcType::mixed}
    );
    U.patches[0].values["tangentialVelocity"] = tv;
    std::fill(U.patches[2].value.begin(), U.patches[2].value.end(), 0.0);
    U.patches[4].coeffs["refValue"] = random(U.patches[4].value.size(), -1, 1);
    U.patches[4].coeffs["refGradient"] =
        std::vector<double>(U.patches[4].value.size(), 0.0);
    U.patches[5].coeffs["refValue"] = random(U.patches[5].value.size(), -1, 1);
    U.patches[5].coeffs["refGradient"] =
        random(U.patches[5].value.size(), -3, 3);
    U.patches[5].coeffs["valueFraction"] =
        random(U.patches[5].value.size()/3, 0, 1);

    // Pressure: one BC type per patch
    HostField p = makeField
    (
        m, "p_rgh", FieldKind::volScalar,
        {BcType::totalPressure, BcType::fixedFluxPressure,
         BcType::fixedGradient, BcType::zeroGradient,
         BcType::symmetryPlane, BcType::calculated}
    );
    p.dims = Dimensions::pressure;
    p.patches[0].coeffs["p0"] = random(p.patches[0].value.size(), 1e5, 2e5);
    p.patches[1].coeffs["gradient"] = random(p.patches[1].value.size(), -5, 5);
    p.patches[2].coeffs["gradient"] = random(p.patches[2].value.size(), -5, 5);

    e->addField(phi.view());
    const int irho = e->addField(rho.view());
    const int iU = e->addField(U.view());
    const int ip = e->addField(p.view());

    e->evaluateBoundaries(irho);
    e->evaluateBoundaries(iU);
    e->evaluateBoundaries(ip);

    const std::vector<double> rhoB = download(*e, irho, m, rho);
    const std::vector<double> UB = download(*e, iU, m, U);
    const std::vector<double> pB = download(*e, ip, m, p);

    // Host reference, patch by patch, in boundary-face order
    std::vector<double> phiB;
    for (auto& hp : phi.patches)
    {
        phiB.insert(phiB.end(), hp.value.begin(), hp.value.end());
    }
    REQUIRE(phiB.size() == std::size_t(nB));

    label b = 0;
    for (int patchi = 0; patchi < 6; patchi++)
    {
        const PatchView& pv = m.patches[patchi];
        for (label i = 0; i < pv.size; i++, b++)
        {
            const label f = pv.start + i;
            const label c = m.owner[f];
            const double nx = m.Sf[3*f]/m.magSf[f];
            const double ny = m.Sf[3*f + 1]/m.magSf[f];
            const double nz = m.Sf[3*f + 2]/m.magSf[f];
            const double n[3] = {nx, ny, nz};
            const double dc = m.dc[f];
            const double Ui[3] =
            {
                U.internal[3*c], U.internal[3*c + 1], U.internal[3*c + 2]
            };

            // rho: zeroGradient
            REQUIRE(rhoB[b] == rho.internal[c]);

            // U
            double Uref[3];
            switch (patchi)
            {
                case 0:  // pressureInletOutletVelocity
                {
                    const double nt = nx*tv[0] + ny*tv[1] + nz*tv[2];
                    const double rv[3] =
                        {tv[0] - nx*nt, tv[1] - ny*nt, tv[2] - nz*nt};
                    const double ng = neg(phiB[b]);
                    const double vf[3][3] =
                    {
                        {ng*(1 - nx*nx), ng*(-(nx*ny)), ng*(-(nx*nz))},
                        {ng*(-(nx*ny)), ng*(1 - ny*ny), ng*(-(ny*nz))},
                        {ng*(-(nx*nz)), ng*(-(ny*nz)), ng*(1 - nz*nz)}
                    };
                    for (int d = 0; d < 3; d++)
                    {
                        double nv = 0, tg = 0;
                        for (int e2 = 0; e2 < 3; e2++)
                        {
                            nv += vf[d][e2]*rv[e2];
                            tg += ((d == e2 ? 1.0 : 0.0) - vf[d][e2])*Ui[e2];
                        }
                        Uref[d] = nv + tg;
                    }
                    break;
                }
                case 1:  // slip: (iF + transform(I - 2*sqr(n), iF))/2
                {
                    double T[3][3];
                    for (int d = 0; d < 3; d++)
                    {
                        for (int e2 = 0; e2 < 3; e2++)
                        {
                            T[d][e2] =
                                d == e2
                              ? 1.0 - 2.0*(n[d]*n[e2])
                              : -(2.0*(n[std::min(d, e2)]*n[std::max(d, e2)]));
                        }
                    }
                    for (int d = 0; d < 3; d++)
                    {
                        const double t =
                            T[d][0]*Ui[0] + T[d][1]*Ui[1] + T[d][2]*Ui[2];
                        Uref[d] = (Ui[d] + t)/2.0;
                    }
                    break;
                }
                case 2:  // noSlip
                    Uref[0] = Uref[1] = Uref[2] = 0;
                    break;
                case 3:  // fixedValue
                    for (int d = 0; d < 3; d++)
                    {
                        Uref[d] = U.patches[3].value[3*i + d];
                    }
                    break;
                case 4:  // inletOutlet
                {
                    const double vf = neg(phiB[b]);
                    for (int d = 0; d < 3; d++)
                    {
                        Uref[d] =
                            vf*U.patches[4].coeffs["refValue"][3*i + d]
                          + (1 - vf)*Ui[d];
                    }
                    break;
                }
                default:  // mixed
                {
                    const double vf = U.patches[5].coeffs["valueFraction"][i];
                    for (int d = 0; d < 3; d++)
                    {
                        Uref[d] =
                            vf*U.patches[5].coeffs["refValue"][3*i + d]
                          + (1 - vf)
                           *(
                                Ui[d]
                              + U.patches[5].coeffs["refGradient"][3*i + d]/dc
                            );
                    }
                    break;
                }
            }

            // UB is concatenated per patch, interleaved per face
            const label off = 3*b;
            for (int d = 0; d < 3; d++)
            {
                INFO("U patch " << patchi << " face " << i << " cmpt " << d);
                REQUIRE(close(UB[off + d], Uref[d]));
            }

            // p_rgh
            const double pi = p.internal[c];
            double pref = 0;
            switch (patchi)
            {
                case 0:  // totalPressure, U has tangentialVelocity here
                {
                    const double ng = neg(phiB[b]);
                    const double magSqrU =
                        Uref[0]*Uref[0] + Uref[1]*Uref[1] + Uref[2]*Uref[2];
                    const double tvMagSqr =
                        tv[0]*tv[0] + tv[1]*tv[1] + tv[2]*tv[2];
                    const double K = 0.5*ng*tvMagSqr - 0.5*ng*magSqrU;
                    pref = p.patches[0].coeffs["p0"][i] + rhoB[b]*K;
                    break;
                }
                case 1:  // fixedFluxPressure
                case 2:  // fixedGradient
                    pref = pi + p.patches[patchi].coeffs["gradient"][i]/dc;
                    break;
                case 3:  // zeroGradient
                case 4:  // symmetryPlane (scalar)
                    pref = pi;
                    break;
                default:  // calculated: unchanged
                    pref = p.patches[5].value[i];
                    break;
            }
            INFO("p patch " << patchi << " face " << i);
            REQUIRE(close(pB[b], pref));
        }
    }
}


TEST_CASE("missing dependencies and bad BCs are reported")
{
    const BoxMesh m(3, 3, 3);
    auto e = Engine::create();
    e->setMesh(m.view());

    SECTION("inletOutlet without phi")
    {
        HostField T = makeField
        (
            m, "T", FieldKind::volScalar,
            std::vector<BcType>(6, BcType::inletOutlet)
        );
        for (auto& p : T.patches)
        {
            p.coeffs["refValue"] = p.value;
        }
        const int id = e->addField(T.view());
        REQUIRE_THROWS_AS(e->evaluateBoundaries(id), Error);
    }

    SECTION("fixedGradient without gradient")
    {
        HostField T = makeField
        (
            m, "T", FieldKind::volScalar,
            std::vector<BcType>(6, BcType::fixedGradient)
        );
        REQUIRE_THROWS_AS(e->addField(T.view()), Error);
    }
}


TEST_CASE("empty patches of a 2-D mesh are skipped")
{
    const BoxMesh m(4, 3, 1, 1, 1, 0.1, {false, false, false, false, true, true});
    auto e = Engine::create();
    e->setMesh(m.view());

    HostField T = makeField
    (
        m, "T", FieldKind::volScalar,
        {BcType::zeroGradient, BcType::zeroGradient, BcType::zeroGradient,
         BcType::zeroGradient, BcType::empty, BcType::empty}
    );
    const int id = e->addField(T.view());
    e->evaluateBoundaries(id);
    const std::vector<double> b = download(*e, id, m, T);
    REQUIRE(b.size() == std::size_t(2*(3 + 4)));
}
