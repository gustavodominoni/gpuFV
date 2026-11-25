// Metal B's extensions of the beam kernels (Phase 9, beamWeldFoam PR #4):
// beamThermoSources (Raoult evaporation) and beamMomentumSources (blended and
// solutal Marangoni, Raoult recoil pressure) against host implementations of
// the PR's expressions, every operation rounded on its own, on internal and
// boundary values.
// - With LM = 0, exp(0) = 1 exactly on both sides, so every value must be
//   bitwise equal: this checks the order of every operation.
// - With the tutorial's constants (EB_3D_dissimilar), CUDA's and glibc's exp
//   may differ by an ulp: values within 1e-12, and two bitwise identities:
//   xB = 0 gives the single-metal evaporation with metal A's constants,
//   xB = 1 the single-metal evaporation with metal B's.

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "BoxMesh.hpp"
#include "HostField.hpp"
#include "gpufv/Engine.hpp"
#include "gpufv/Operators.hpp"

using namespace gpufv;
using namespace gpufv::test;

namespace
{

const double TS = 50, R = 8.314, p0 = 1e5;

//- One metal's vapour constants, combined as the session combines them
struct Metal
{
    double Tvap, LM, A, K;
};

Metal metal(const double Tvap, const double LHV, const double Mm, const bool exp1)
{
    const double pi = 3.14159265358979323846;
    return {Tvap, exp1 ? 0.0 : LHV*Mm, ((0.82*LHV)*Mm)*p0, ((2.0*pi)*Mm)*R};
}

double clamp01(const double r)
{
    const double m = (r > 0) ? r : 0.0;
    return (m < 1) ? m : 1.0;
}

double pos(const double s)
{
    return (s > 0) ? 1.0 : 0.0;
}

double expX(const double T, const Metal& m)
{
    return std::exp(m.LM*((T - m.Tvap)/((R*T)*m.Tvap)));
}

double qvFull(const double T, const Metal& m)
{
    return (m.A*expX(T, m))/std::sqrt(m.K*T);
}

double ramp(const double T, const Metal& m)
{
    return (T - (m.Tvap - (TS/2.0)))/TS;
}

//- thermophysicalPredictor.C:129-182, 192, 224-238 for one element
struct ThermoRef
{
    double Qv, ec, ecT, sink;
};

ThermoRef thermoRef
(
    const double T, const double mga, const double xB,
    const Metal& a, const Metal& b, const bool metalB
)
{
    const double r = ramp(T, a);
    const double QvFull = qvFull(T, a);
    double Qv = clamp01(r)*QvFull;
    double tdQvdT;
    if (metalB)
    {
        const double rB = ramp(T, b);
        const double QvFullB = qvFull(T, b);
        const double QvA = (1 - xB)*Qv;
        const double QvB = (xB*clamp01(rB))*QvFullB;
        Qv = QvA + QvB;
        const double t1 = QvA*((a.LM/(R*(T*T))) - (0.5/T));
        const double t2 = ((((1 - xB)*pos(r))*pos(1 - r))*QvFull)/TS;
        const double t3 = QvB*((b.LM/(R*(T*T))) - (0.5/T));
        const double t4 = (((xB*pos(rB))*pos(1 - rB))*QvFullB)/TS;
        tdQvdT = ((t1 + t2) + t3) + t4;
    }
    else
    {
        tdQvdT =
            (Qv*((a.LM/(R*(T*T))) - (0.5/T)))
          + (((pos(r)*pos(1 - r))*QvFull)/TS);
    }
    const double dQvdT = (tdQvdT > 0) ? tdQvdT : 0.0;
    const double ec = (dQvdT*mga)*1.0;
    return {Qv, ec, ec*T, (Qv*mga)*1.0};
}

//- momentumPredictor.C:44-62, 80-96 for one element (blended, solutal,
//  Raoult)
void momentumRef
(
    const double* a, const double* g, const double cS, const double* gcs,
    const double T, const double xB, const double deltaN,
    const double dsA, const double dd, const double dsig,
    const Metal& A, const Metal& B, double* Ma, double& pVap
)
{
    const double mag = std::sqrt(((a[0]*a[0]) + (a[1]*a[1])) + (a[2]*a[2]));
    const double den = mag + deltaN;
    const double sm = dsA + (cS*dd);
    double nh[3], gs[3];
    for (int j = 0; j < 3; j++)
    {
        nh[j] = a[j]/den;
        gs[j] = (sm*g[j]) + (dsig*gcs[j]);
    }
    const double d = ((nh[0]*gs[0]) + (nh[1]*gs[1])) + (nh[2]*gs[2]);
    for (int j = 0; j < 3; j++)
    {
        Ma[j] = (gs[j] - (nh[j]*d))*mag;
    }
    pVap =
        0.54
       *(
            (((1 - xB)*clamp01(ramp(T, A)))*(p0*expX(T, A)))
          + ((xB*clamp01(ramp(T, B)))*(p0*expX(T, B)))
        );
}

//- Internal then patch values of a host field
std::vector<double> values(const HostField& f)
{
    std::vector<double> v(f.internal);
    for (const auto& p : f.patches)
    {
        v.insert(v.end(), p.value.begin(), p.value.end());
    }
    return v;
}

void fill(HostField& f, const double lo, const double hi)
{
    f.internal = random(f.internal.size(), lo, hi);
    for (auto& p : f.patches)
    {
        p.value = random(p.value.size(), lo, hi);
    }
}

std::vector<double> download(Engine& e, const std::string& name, const HostField& like)
{
    std::vector<std::vector<double>> pv(like.patches.size());
    std::vector<double*> ptrs(like.patches.size(), nullptr);
    for (std::size_t p = 0; p < like.patches.size(); p++)
    {
        pv[p].resize(like.patches[p].value.size());
        ptrs[p] = pv[p].data();
    }
    std::vector<double> v(like.internal.size());
    FieldOutView out;
    out.internal = v.data();
    out.patchValues = ptrs.data();
    e.downloadField(e.findField(name.c_str()), out);
    for (const auto& x : pv)
    {
        v.insert(v.end(), x.begin(), x.end());
    }
    return v;
}

bool sameBits(const double a, const double b)
{
    return std::memcmp(&a, &b, sizeof(double)) == 0;
}

//- Values differing beyond tol (relative to the larger of the value and
//  1e-9 of the field's scale); tol 0: bitwise
long differ(const std::vector<double>& g, const std::vector<double>& r, const double tol)
{
    double scale = 0;
    for (double x : r)
    {
        scale = std::max(scale, std::abs(x));
    }
    long n = 0;
    for (std::size_t i = 0; i < r.size(); i++)
    {
        if (sameBits(g[i], r[i]))
        {
            continue;
        }
        const double lim = tol*std::max(std::abs(r[i]), 1e-9*scale);
        n += !(tol > 0 && std::abs(g[i] - r[i]) <= lim);
    }
    return n;
}

//- The engine with the inputs of both calls
struct Setup
{
    BoxMesh m{4, 3, 2};
    decltype(Engine::create()) e = Engine::create();
    HostField T, eps, Ts, Tl, L, rho, mga, xB, xB0, xB1, epsAvg, gA, gT, cS, gcS;
    HostField Tw;  //!< weld-pool temperatures for the Sahoo dsigmadT

    Setup()
    {
        e->setMesh(m.view());
        const std::vector<BcType> c(6, BcType::calculated);
        auto s = [&](const char* n) { return makeField(m, n, FieldKind::volScalar, c); };
        auto v = [&](const char* n) { return makeField(m, n, FieldKind::volVector, c); };
        T = s("T"); eps = s("eps"); Ts = s("Ts"); Tl = s("Tl"); L = s("L");
        rho = s("rho"); mga = s("mga"); xB = s("xB"); xB0 = s("xB0");
        xB1 = s("xB1"); epsAvg = s("epsAvg"); cS = s("cS");
        gA = v("gA"); gT = v("gT"); gcS = v("gcS");

        // Cold, ramp and hot cells for both metals (Tvap 3090 and 3134)
        fill(T, 2900, 3300);
        T.internal[0] = 1;
        T.internal[1] = 3065;
        T.internal[2] = 3109;
        fill(eps, 0, 1);
        fill(Ts, 1658, 1658);
        fill(Tl, 1723, 1723);
        fill(L, 2.7e5, 2.7e5);
        fill(rho, 7900, 7900);
        fill(mga, 0, 2000);
        fill(xB, 0, 1);
        xB.internal[3] = 0;
        xB.internal[4] = 1;
        fill(xB0, 0, 0);
        fill(xB1, 1, 1);
        fill(epsAvg, 0, 1);
        fill(cS, 0, 1);
        cS.internal[5] = 0;
        cS.internal[6] = 1;
        fill(gA, -1000, 1000);
        fill(gT, -1e6, 1e6);
        fill(gcS, -1000, 1000);
        // Below the clamp (1700 K), the published table's temperatures, the rest random
        Tw = s("Tw");
        fill(Tw, 1500, 3300);
        Tw.internal[0] = 1500;
        Tw.internal[1] = 1800;
        Tw.internal[2] = 2000;
        Tw.internal[3] = 2200;
        Tw.internal[4] = 2500;
        Tw.internal[5] = 3000;
        for (HostField* f :
            {&T, &eps, &Ts, &Tl, &L, &rho, &mga, &xB, &xB0, &xB1, &epsAvg,
             &cS, &gA, &gT, &gcS, &Tw})
        {
            e->addField(f->view());
        }
    }

    //- The evaporation outputs of one beamThermoSources call
    std::vector<std::vector<double>> thermo
    (
        const std::string& tag, const Metal& a, const Metal* b, const char* x
    )
    {
        BeamThermoCall tc;
        tc.T = "T"; tc.epsilon = "eps"; tc.TSolidus = "Ts"; tc.TLiquidus = "Tl";
        tc.LatentHeat = "L"; tc.rho = "rho"; tc.magGradAlpha = "mga";
        const std::string n[] =
        {
            "Qv" + tag, "Tcorr" + tag, "pc" + tag, "lc" + tag, "lcT" + tag,
            "ec" + tag, "ecT" + tag, "sink" + tag
        };
        tc.Qv = n[0].c_str(); tc.Tcorr = n[1].c_str(); tc.phaseChange = n[2].c_str();
        tc.lc = n[3].c_str(); tc.lcTcorr = n[4].c_str(); tc.ec = n[5].c_str();
        tc.ecT = n[6].c_str(); tc.sink = n[7].c_str();
        tc.deltaT = 1e-7;
        tc.TvapLow = a.Tvap - (TS/2.0);
        tc.TSmooth = TS;
        tc.Tvap = a.Tvap;
        tc.R = R;
        tc.LM = a.LM;
        tc.A = a.A;
        tc.K = a.K;
        tc.small = 2.220446049250313e-16;
        if (b)
        {
            tc.metalBVapour = true;
            tc.moleFraction = x;
            tc.TvapLowB = b->Tvap - (TS/2.0);
            tc.TvapB = b->Tvap;
            tc.LMB = b->LM;
            tc.AB = b->A;
            tc.KB = b->K;
        }
        e->beamThermoSources(tc);
        return
        {
            download(*e, n[0], T), download(*e, n[5], T),
            download(*e, n[6], T), download(*e, n[7], T)
        };
    }
};

const char* thermoNames[] = {"Qv", "ec", "ecT", "sink"};

} // namespace


TEST_CASE("metal-B evaporation matches the PR's expressions")
{
    Setup s;
    const std::vector<double> T = values(s.T), mga = values(s.mga), xB = values(s.xB);

    for (const bool exp1 : {true, false})
    {
        const Metal a = metal(3090, 6.1e6, 0.0558, exp1);
        const Metal b = metal(3134, 6.09e6, 0.0558, exp1);
        const auto g = s.thermo(exp1 ? ".e1" : ".real", a, &b, "xB");

        std::vector<std::vector<double>> r(4, std::vector<double>(T.size()));
        for (std::size_t i = 0; i < T.size(); i++)
        {
            const ThermoRef t = thermoRef(T[i], mga[i], xB[i], a, b, true);
            r[0][i] = t.Qv; r[1][i] = t.ec; r[2][i] = t.ecT; r[3][i] = t.sink;
        }
        for (int k = 0; k < 4; k++)
        {
            INFO((exp1 ? "LM = 0, " : "real constants, ") << thermoNames[k]);
            CHECK(differ(g[k], r[k], exp1 ? 0 : 1e-12) == 0);
        }
    }

    // Bitwise identities with the single-metal path (real constants)
    const Metal a = metal(3090, 6.1e6, 0.0558, false);
    const Metal b = metal(3134, 6.09e6, 0.0558, false);
    const auto singleA = s.thermo(".A", a, nullptr, nullptr);
    const auto singleB = s.thermo(".B", b, nullptr, nullptr);
    const auto x0 = s.thermo(".x0", a, &b, "xB0");
    const auto x1 = s.thermo(".x1", a, &b, "xB1");
    for (int k = 0; k < 4; k++)
    {
        INFO(thermoNames[k]);
        CHECK(differ(x0[k], singleA[k], 0) == 0);
        CHECK(differ(x1[k], singleB[k], 0) == 0);
    }

    // The single-metal path against its own host expressions
    {
        std::vector<double> rQv(T.size());
        for (std::size_t i = 0; i < T.size(); i++)
        {
            rQv[i] = thermoRef(T[i], mga[i], 0, a, b, false).Qv;
        }
        CHECK(differ(singleA[0], rQv, 1e-12) == 0);
    }
}


TEST_CASE("metal-B Marangoni and recoil pressure match the PR's expressions")
{
    Setup s;
    const std::vector<double> T = values(s.T), xB = values(s.xB), cS = values(s.cS);
    const std::vector<double> gA = values(s.gA), gT = values(s.gT), gcS = values(s.gcS);
    const double deltaN = 1e-8, dsA = -4.3e-4, dsB = -3.5e-4, sA = 1.8, sB = 1.9;

    for (const bool exp1 : {true, false})
    {
        const Metal a = metal(3090, 6.1e6, 0.0558, exp1);
        const Metal b = metal(3134, 6.09e6, 0.0558, exp1);
        const std::string tag = exp1 ? ".e1" : ".real";
        const std::string nMa = "Marangoni" + tag, nPv = "pVap" + tag;
        const std::string nMask = "mask" + tag, nDC = "DC" + tag, nMg = "mga" + tag;

        BeamMomentumCall mc;
        mc.epsilon = "eps"; mc.epsilonAverage = "epsAvg"; mc.gradAlpha = "gA";
        mc.gradT = "gT"; mc.T = "T";
        mc.mask = nMask.c_str(); mc.DC = nDC.c_str(); mc.magGradAlpha = nMg.c_str();
        mc.Marangoni = nMa.c_str(); mc.pVap = nPv.c_str();
        mc.deltaN = deltaN;
        mc.dsigmadT = dsA;
        mc.TvapLow = a.Tvap - (TS/2.0);
        mc.TSmooth = TS;
        mc.Tvap = a.Tvap;
        mc.R = R;
        mc.LM = a.LM;
        mc.p0 = p0;
        mc.blendedMarangoni = true;
        mc.solutal = true;
        mc.metalBVapour = true;
        mc.surfaceFraction = "cS";
        mc.gradSurfaceFraction = "gcS";
        mc.moleFraction = "xB";
        mc.dsigmadTDiff = dsB - dsA;
        mc.sigmaDiff = sB - sA;
        mc.TvapLowB = b.Tvap - (TS/2.0);
        mc.TvapB = b.Tvap;
        mc.LMB = b.LM;
        s.e->beamMomentumSources(mc);

        const std::vector<double> gMa = download(*s.e, nMa, s.gT);
        const std::vector<double> gPv = download(*s.e, nPv, s.T);
        std::vector<double> rMa(gMa.size()), rPv(T.size());
        for (std::size_t i = 0; i < T.size(); i++)
        {
            momentumRef
            (
                &gA[3*i], &gT[3*i], cS[i], &gcS[3*i], T[i], xB[i], deltaN,
                dsA, dsB - dsA, sB - sA, a, b, &rMa[3*i], rPv[i]
            );
        }
        INFO((exp1 ? "LM = 0" : "real constants"));
        CHECK(differ(gMa, rMa, 0) == 0);
        CHECK(differ(gPv, rPv, exp1 ? 0 : 1e-12) == 0);
    }

    // solutal without blendedMarangoni is refused
    BeamMomentumCall bad;
    bad.epsilon = "eps"; bad.epsilonAverage = "epsAvg"; bad.gradAlpha = "gA";
    bad.gradT = "gT"; bad.T = "T";
    bad.solutal = true;
    bad.gradSurfaceFraction = "gcS";
    CHECK_THROWS(s.e->beamMomentumSources(bad));
}


namespace
{

//- Sahoo et al. (1988) Fe-S coefficients (Table II/III), SI per mole
BeamMomentumCall::SahooCoeffs sahooFeS(const double A, const double activity)
{
    const double Rg = 8.314, GammaS = 1.3e-5, k1 = 3.18e-3, dH = -1.662e5;
    BeamMomentumCall::SahooCoeffs c;
    c.A = A;
    c.RGs = Rg*GammaS;
    c.GsdH = GammaS*dH;
    c.k1a = k1*activity;
    c.mdHR = -dH/Rg;
    c.Tmin = 1700;
    return c;
}

//- The kernel's expression, every operation rounded on its own
double sahooRef(const BeamMomentumCall::SahooCoeffs& c, const double T)
{
    const double Tc = (T < c.Tmin) ? c.Tmin : T;
    const double Ka = c.k1a*std::exp(c.mdHR/Tc);
    return ((-c.A) - (c.RGs*std::log1p(Ka))) - ((c.GsdH*Ka)/((1.0 + Ka)*Tc));
}

//- Single-metal Marangoni of one element with coefficient s
void marangoniRef(const double* a, const double* g, const double deltaN, const double s, double* Ma)
{
    const double mag = std::sqrt(((a[0]*a[0]) + (a[1]*a[1])) + (a[2]*a[2]));
    const double den = mag + deltaN;
    double nh[3];
    for (int j = 0; j < 3; j++)
    {
        nh[j] = a[j]/den;
    }
    const double d = ((nh[0]*g[0]) + (nh[1]*g[1])) + (nh[2]*g[2]);
    for (int j = 0; j < 3; j++)
    {
        Ma[j] = (s*(g[j] - (nh[j]*d)))*mag;
    }
}

//- Blended (non-solutal) Marangoni of one element, the kernel's order:
//  gs = s*gradT, Ma = (gs - nHatM*(nHatM & gs))*mag
void marangoniBlendRef(const double* a, const double* g, const double deltaN, const double s, double* Ma)
{
    const double mag = std::sqrt(((a[0]*a[0]) + (a[1]*a[1])) + (a[2]*a[2]));
    const double den = mag + deltaN;
    double nh[3], gs[3];
    for (int j = 0; j < 3; j++)
    {
        nh[j] = a[j]/den;
        gs[j] = s*g[j];
    }
    const double d = ((nh[0]*gs[0]) + (nh[1]*gs[1])) + (nh[2]*gs[2]);
    for (int j = 0; j < 3; j++)
    {
        Ma[j] = (gs[j] - (nh[j]*d))*mag;
    }
}

BeamMomentumCall sahooCall(const std::string& tag, const std::string* names)
{
    BeamMomentumCall mc;
    mc.epsilon = "eps"; mc.epsilonAverage = "epsAvg"; mc.gradAlpha = "gA";
    mc.gradT = "gT"; mc.T = "Tw";
    mc.mask = names[0].c_str(); mc.DC = names[1].c_str(); mc.magGradAlpha = names[2].c_str();
    mc.Marangoni = names[3].c_str(); mc.pVap = names[4].c_str();
    mc.deltaN = 1e-8;
    mc.dsigmadT = -2.4e-4;
    mc.TvapLow = 3134 - (TS/2.0);
    mc.TSmooth = TS;
    mc.Tvap = 3134;
    mc.R = R;
    mc.LM = 0;
    mc.p0 = p0;
    (void)tag;
    return mc;
}

} // namespace


TEST_CASE("Sahoo dsigmadT: formula, published values, zero activity, metal-B blend")
{
    Setup s;
    const std::vector<double> T = values(s.Tw), cS = values(s.cS);
    const std::vector<double> gA = values(s.gA), gT = values(s.gT);
    auto names = [](const std::string& t)
    {
        return std::vector<std::string>
        {"mask" + t, "DC" + t, "mga" + t, "Marangoni" + t, "pVap" + t, "dsT" + t};
    };

    // 1. Metal A alone, S 0.010 wt%: the kernel's coefficient against the
    //    host expression (exp, log1p: within 1e-12) and Sahoo's curve
    //    (dsigmadT x 1e4 at 1800/2000/2200/2500/3000 K, 2 decimals)
    const auto c = sahooFeS(4.3e-4, 0.010);
    {
        const auto n = names(".s1");
        BeamMomentumCall mc = sahooCall(".s1", n.data());
        mc.sahooA = true;
        mc.coeffsA = c;
        mc.dsigmadTField = n[5].c_str();
        s.e->beamMomentumSources(mc);
        const std::vector<double> gds = download(*s.e, n[5], s.Tw);
        const std::vector<double> gMa = download(*s.e, n[3], s.gT);
        std::vector<double> rds(T.size()), rMa(gMa.size());
        for (std::size_t i = 0; i < T.size(); i++)
        {
            rds[i] = sahooRef(c, T[i]);
            marangoniRef(&gA[3*i], &gT[3*i], 1e-8, rds[i], &rMa[3*i]);
        }
        CHECK(differ(gds, rds, 1e-12) == 0);
        CHECK(differ(gMa, rMa, 1e-11) == 0);

        const double pub[] = {2.62, -0.43, -2.41, -3.65, -4.15};
        for (int k = 0; k < 5; k++)
        {
            INFO("T = " << T[k + 1] << " K: " << gds[k + 1]*1e4);
            CHECK(std::abs(gds[k + 1]*1e4 - pub[k]) <= 0.006);
        }
        // Below Tmin the coefficient is that of Tmin
        CHECK(sameBits(gds[0], sahooRef(c, 1700)));
    }

    // 2. Zero activity, A = 2.4e-4: bit for bit the constant -2.4e-4
    {
        const auto nc = names(".c0"), nz = names(".z0");
        BeamMomentumCall constant = sahooCall(".c0", nc.data());
        s.e->beamMomentumSources(constant);
        BeamMomentumCall zero = sahooCall(".z0", nz.data());
        zero.sahooA = true;
        zero.coeffsA = sahooFeS(2.4e-4, 0);
        s.e->beamMomentumSources(zero);
        CHECK(differ(download(*s.e, nz[3], s.gT), download(*s.e, nc[3], s.gT), 0) == 0);
    }

    // 3. Both metals by Sahoo (B: S 0.002 wt%, A 4.9e-4), blended with cS:
    //    sA + (cS*(sB - sA)); then metal B constant (dsigmadT + dsigmadTDiff)
    const auto cb = sahooFeS(4.9e-4, 0.002);
    for (const bool bSahoo : {true, false})
    {
        const std::string t = bSahoo ? ".bb" : ".bc";
        const auto n = names(t);
        BeamMomentumCall mc = sahooCall(t, n.data());
        mc.blendedMarangoni = true;
        mc.surfaceFraction = "cS";
        mc.dsigmadTDiff = -2.2e-4 - (-2.4e-4);
        mc.sahooA = true;
        mc.coeffsA = c;
        mc.sahooB = bSahoo;
        mc.coeffsB = cb;
        mc.dsigmadTField = n[5].c_str();
        s.e->beamMomentumSources(mc);
        const std::vector<double> gds = download(*s.e, n[5], s.Tw);
        const std::vector<double> gMa = download(*s.e, n[3], s.gT);
        std::vector<double> rds(T.size()), rMa(gMa.size());
        for (std::size_t i = 0; i < T.size(); i++)
        {
            const double sA = sahooRef(c, T[i]);
            const double sB = bSahoo ? sahooRef(cb, T[i]) : (-2.4e-4 + mc.dsigmadTDiff);
            rds[i] = sA + (cS[i]*(sB - sA));
            marangoniBlendRef(&gA[3*i], &gT[3*i], 1e-8, rds[i], &rMa[3*i]);
        }
        INFO((bSahoo ? "B by Sahoo" : "B constant"));
        CHECK(differ(gds, rds, 1e-11) == 0);
        CHECK(differ(gMa, rMa, 1e-10) == 0);
    }

    // 4. Metal B's model without blendedMarangoni is refused
    {
        const auto n = names(".bad");
        BeamMomentumCall bad = sahooCall(".bad", n.data());
        bad.sahooB = true;
        bad.coeffsB = cb;
        CHECK_THROWS(s.e->beamMomentumSources(bad));
    }
}
