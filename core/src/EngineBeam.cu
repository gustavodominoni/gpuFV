// beamWeldFoam's physics on the engine: the beam heat source (heatSource.C).
//
// libbeamWeldFoam.so is compiled without FMA (plain -O3 for x86-64), so
// every operation of its own expressions is rounded on its own here
// (__dmul_rn, __dadd_rn, ...), in the release build as in the oracle build.

#include "EngineImpl.hpp"

#include <cmath>
#include <string>

#include <cub/block/block_reduce.cuh>

#include "device/Cuda.hpp"
#include "device/KernelTiming.hpp"
#include "fv/Fv.hpp"
#include "fv/FvMath.cuh"
#include "gpufv/Speedup.hpp"
#include "mesh/CellFaces.cuh"

namespace gpufv
{
namespace detail
{

namespace
{

__device__ inline scalar mx(const scalar a, const scalar b)
{
    return (a > b) ? a : b;
}

__device__ inline scalar mn(const scalar a, const scalar b)
{
    return (a < b) ? a : b;
}


// GPUFV_SPEEDUP bit 8: exact shortcuts of divisions whose result is known
// from the operands (the same bits as the division)

//- num/den; with skip, a zero numerator over den > 0 (also +inf; not NaN)
//  is the quotient itself: +-0/den is the numerator's signed zero
__device__ inline scalar divZeroNum
(
    const scalar num,
    const scalar den,
    const bool skip
)
{
    return (skip && num == 0 && den > 0) ? num : __ddiv_rn(num, den);
}

//- mn(mx(num/den, 0), 1); with skip and den > 0 finite: num <= 0 gives a
//  quotient <= 0 (mx makes it +0) and num >= den one >= 1 (mn makes it
//  1), without the division. NaN numerators take the division.
__device__ inline scalar clampRatio01
(
    const scalar num,
    const scalar den,
    const bool skip
)
{
    if (skip && den > 0 && ::isfinite(den))
    {
        if (num <= 0)
        {
            return 0.0;
        }
        if (num >= den)
        {
            return 1.0;
        }
    }
    return mn(mx(__ddiv_rn(num, den), 0.0), 1.0);
}

//- OpenFOAM's pos: 1 if s > 0
__device__ inline scalar posf(const scalar s)
{
    return (s > 0) ? 1.0 : 0.0;
}

//- The per-step scalars of beamIntensity (heatSource.C)
struct BeamParams
{
    scalar Q, focY, xc, zc, a, YR, pi;
};

//- beamIntensity(x, y, z, t), every operation rounded:
//  (2.0*Qnow/(sqr(w)*pi))*exp(-2.0*(sqr((x - xc)/w) + sqr((z - zc)/w))),
//  w = HS_a*sqrt(1.0 + sqr((y - focnow)/Y_R))
__device__ inline scalar beamIntensity
(
    const BeamParams& b,
    const scalar x,
    const scalar y,
    const scalar z
)
{
    const scalar q = __ddiv_rn(__dsub_rn(y, b.focY), b.YR);
    const scalar w =
        __dmul_rn(b.a, __dsqrt_rn(__dadd_rn(1.0, __dmul_rn(q, q))));
    const scalar pre =
        __ddiv_rn(__dmul_rn(2.0, b.Q), __dmul_rn(__dmul_rn(w, w), b.pi));
    const scalar u = __ddiv_rn(__dsub_rn(x, b.xc), w);
    const scalar v = __ddiv_rn(__dsub_rn(z, b.zc), w);
    const scalar arg =
        __dmul_rn(-2.0, __dadd_rn(__dmul_rn(u, u), __dmul_rn(v, v)));
    return __dmul_rn(pre, ::exp(arg));
}

//- Pointers of one location (internal or boundary values)
struct ThermoPtrs
{
    const scalar* T;
    const scalar* eps;
    const scalar* Ts;
    const scalar* Tl;
    const scalar* L;
    const scalar* rho;
    const scalar* mga;
    scalar* Qv;
    scalar* Tcorr;
    scalar* pc;
    scalar* lc;
    scalar* lcTcorr;
    scalar* ec;
    scalar* ecT;
    scalar* sink;
    const scalar* xB;   //!< metal B's mole fraction (metalB only)
};

struct ThermoConsts
{
    scalar deltaT, TvapLow, TSmooth, Tvap, R, LM, A, K, small;
    bool latent, evap;

    //- The constants keep QvFull finite and >= 0 for T >= 1 below Tvap
    //  (coldSkippable), so cold cells may skip exp and sqrt
    bool coldSkip;

    //- Cells without phase change and |rho| up to this skip lc's divisions
    //  (rho/deltaT can't overflow); -1 when deltaT or small don't allow it
    scalar rhoSkipMax;

    //- Metal B's evaporation (BeamThermoCall::metalBVapour) and its
    //  constants; coldSkipB as coldSkip for metal B. With metal B, each
    //  cold skip also needs LM/R finite (metalBColdSkip)
    bool metalB;
    scalar TvapLowB, TvapB, LMB, AB, KB;
    bool coldSkipB;
};


//- evaporativeHeatFlux (metalB.C:398-412), every operation rounded:
//  (A*exp(LM*((T - Tvap)/((R*T)*Tvap))))/sqrt(K*T)
__device__ inline scalar evaporativeHeatFlux
(
    const scalar T,
    const scalar Tvap,
    const scalar LM,
    const scalar A,
    const scalar K,
    const scalar R
)
{
    const scalar X =
        __dmul_rn
        (
            LM,
            __ddiv_rn(__dsub_rn(T, Tvap), __dmul_rn(__dmul_rn(R, T), Tvap))
        );
    return __ddiv_rn(__dmul_rn(A, ::exp(X)), __dsqrt_rn(__dmul_rn(K, T)));
}


//- Sahoo et al. (1988) dsigmadT of one metal (BeamMomentumCall::SahooCoeffs),
//  every operation rounded: with Tc = max(T, Tmin), Ka = k1a*exp(mdHR/Tc),
//    ((-A) - (RGs*log1p(Ka))) - ((GsdH*Ka)/((1 + Ka)*Tc))
//  With k1a = 0 it is exactly -A (log1p(0) = 0, 0/x = 0)
__device__ inline scalar sahooDsigmadT
(
    const BeamMomentumCall::SahooCoeffs& c,
    const scalar T
)
{
    const scalar Tc = (T < c.Tmin) ? c.Tmin : T;
    const scalar Ka = __dmul_rn(c.k1a, ::exp(__ddiv_rn(c.mdHR, Tc)));
    const scalar ads =
        __ddiv_rn
        (
            __dmul_rn(c.GsdH, Ka),
            __dmul_rn(__dadd_rn(1.0, Ka), Tc)
        );
    return __dsub_rn(__dsub_rn(-c.A, __dmul_rn(c.RGs, ::log1p(Ka))), ads);
}


//- d(evaporative flux)/dT of one metal (thermophysicalPredictor.C:167-170):
//  (Qv*((LM/(R*(T*T))) - (0.5/T))) + ((((w*pos(r))*pos(1 - r))*QvFull)/TSmooth)
//  as two terms, w the metal's mole fraction
__device__ inline void evaporationDerivative
(
    const scalar Qv,
    const scalar w,
    const scalar r,
    const scalar QvFull,
    const scalar T,
    const scalar LM,
    const scalar R,
    const scalar TSmooth,
    scalar& a,
    scalar& b
)
{
    a = __dmul_rn
        (
            Qv,
            __dsub_rn
            (
                __ddiv_rn(LM, __dmul_rn(R, __dmul_rn(T, T))),
                __ddiv_rn(0.5, T)
            )
        );
    b = __ddiv_rn
        (
            __dmul_rn
            (
                __dmul_rn(__dmul_rn(w, posf(r)), posf(__dsub_rn(1.0, r))),
                QvFull
            ),
            TSmooth
        );
}


//- Constants for which, at T >= 1 and T < Tvap, QvFull = A*exp(LM*((T -
//  Tvap)/((R*T)*Tvap)))/sqrt(K*T) (and exp(X) of pVap) is finite and >= 0:
//  X <= 0 without underflow of the denominator, sqrt(K*T) >= 1e-50
inline bool coldSkippable
(
    const scalar A,
    const scalar K,
    const scalar R,
    const scalar Tvap,
    const scalar TSmooth,
    const scalar LM
)
{
    return
        A >= 0 && A < 1e150 && K >= 1e-100 && K < 1e100
     && R > 0 && Tvap > 0 && R*Tvap > 1e-200 && R < 1e100 && Tvap < 1e100
     && TSmooth > 0 && LM > 0 && LM < 1e100;
}


//- With metal B the cold skips also need LM/(R*(T*T)) finite for T >= 1,
//  i.e. LM/R finite (R > 0)
inline bool metalBColdSkip(const scalar LM, const scalar R)
{
    return R > 0 && LM/R < 1e300;
}

__device__ void thermoSources
(
    const ThermoPtrs& p,
    const ThermoConsts& k,
    const label i
)
{
    const scalar T = p.T[i];
    const scalar eps = p.eps[i];
    const scalar Ts = p.Ts[i];
    const scalar Tl = p.Tl[i];

    // evapRamp = (T - (Tvap - TSmooth/2.0))/TSmooth
    const scalar rNum = __dsub_rn(T, k.TvapLow);

    // Cold cells (r <= 0, so T <= TvapLow < Tvap, and T >= 1): QvFull is
    // finite and >= 0 (coldSkippable), so Qv = 0*QvFull is +0 and the
    // evaporation linearisation is +0 whatever its value: QvFull is not
    // computed (no exp, sqrt, divisions; the same bits). TSmooth > 0
    // (coldSkippable), so r <= 0 when its numerator is; a numerator > 0
    // whose r underflows to +0 takes the full path, which gives the same
    // +0s. Cold cells don't need r (mx(r, 0) is +0 for any r <= 0).
    const bool cold = k.coldSkip && rNum <= 0 && T >= 1;
    const scalar r = cold ? 0.0 : __ddiv_rn(rNum, k.TSmooth);

    // QvFull = (A*exp(LM*((T - Tvap)/((R*T)*Tvap))))/sqrt(K*T)
    scalar QvFull = 0;
    if (!cold)
    {
        const scalar X =
            __dmul_rn
            (
                k.LM,
                __ddiv_rn
                (
                    __dsub_rn(T, k.Tvap),
                    __dmul_rn(__dmul_rn(k.R, T), k.Tvap)
                )
            );
        QvFull =
            __ddiv_rn(__dmul_rn(k.A, ::exp(X)), __dsqrt_rn(__dmul_rn(k.K, T)));
    }

    // Qv = min(max(evapRamp, 0), 1)*QvFull
    scalar Qv = __dmul_rn(mn(mx(r, 0.0), 1.0), QvFull);

    // Metal B (Raoult's law): Qv = ((1 - xB)*Qv) + ((xB*clamp(rB))*QvFullB).
    // A cold metal B (rB <= 0, T >= 1) skips QvFullB: its finite value
    // multiplies (xB*+0) = +0 (xB in [0, 1]), as 0 does
    scalar xB = 0, QvA = 0, QvB = 0, rB = 0, QvFullB = 0;
    bool coldB = true;
    if (k.metalB)
    {
        xB = p.xB[i];
        QvA = __dmul_rn(__dsub_rn(1.0, xB), Qv);
        const scalar rNumB = __dsub_rn(T, k.TvapLowB);
        coldB = k.coldSkipB && rNumB <= 0 && T >= 1;
        rB = coldB ? 0.0 : __ddiv_rn(rNumB, k.TSmooth);
        if (!coldB)
        {
            QvFullB = evaporativeHeatFlux(T, k.TvapB, k.LMB, k.AB, k.KB, k.R);
        }
        QvB = __dmul_rn(__dmul_rn(xB, mn(mx(rB, 0.0), 1.0)), QvFullB);
        Qv = __dadd_rn(QvA, QvB);
    }
    p.Qv[i] = Qv;

    // Tcorr = ((TLiquidus - TSolidus)*epsilon) + TSolidus
    p.Tcorr[i] = __dadd_rn(__dmul_rn(__dsub_rn(Tl, Ts), eps), Ts);

    // Qv*magGradAlpha*thermalDamper (1)
    const scalar mga = p.mga[i];
    p.sink[i] = __dmul_rn(__dmul_rn(Qv, mga), 1.0);

    if (k.latent)
    {
        const scalar pc =
            mx
            (
                __dmul_rn(posf(__dsub_rn(1.0, eps)), posf(__dsub_rn(T, Ts))),
                __dmul_rn(posf(eps), posf(__dsub_rn(Tl, T)))
            );
        p.pc[i] = pc;
        const scalar rho = p.rho[i];
        scalar lc;
        if (pc == 0 && ::fabs(rho) <= k.rhoSkipMax)
        {
            // No phase change (pc is +0 or 1): (+-0*rhoByDeltaT)/deltaTm
            // is a zero whose sign is that of (pc*L)*rho, since deltaT > 0,
            // rho/deltaT does not overflow (rhoSkipMax) and deltaTm >=
            // small > 0. NaN and infinite rho take the full path.
            lc = __dmul_rn(__dmul_rn(pc, p.L[i]), rho);
        }
        else
        {
            const scalar deltaTm = mx(__dsub_rn(Tl, Ts), k.small);
            const scalar rhoByDeltaT = __ddiv_rn(rho, k.deltaT);
            lc = __ddiv_rn
            (
                __dmul_rn(__dmul_rn(pc, p.L[i]), rhoByDeltaT), deltaTm
            );
        }
        p.lc[i] = lc;
        p.lcTcorr[i] = __dmul_rn(lc, p.Tcorr[i]);
    }

    if (k.evap)
    {
        // max(Qv*((LM/(R*sqr(T))) - (0.5/T))
        //   + (((pos(r)*pos(1 - r))*QvFull)/TSmooth), 0). Cold cells: the
        // first term is +-0 (or NaN), the second +0, and max(x, 0) of
        // their sum is +0
        scalar dQvdT = 0;
        if (k.metalB)
        {
            // max(((t1 + t2) + t3) + t4, 0). Cold metal A: t1 = QvA*(finite)
            // = +-0 and t2 = +0, so t1 + t2 = +0 exactly (t2 is never -0).
            // Cold metal B: t3 = +-0, t4 = +0, and with S = t1 + t2 (never
            // -0) (S + t3) + t4 equals (S + 0) + 0 bit for bit
            scalar t12 = 0, t3 = 0, t4 = 0;
            if (!cold)
            {
                scalar t1, t2;
                evaporationDerivative
                (
                    QvA, __dsub_rn(1.0, xB), r, QvFull, T, k.LM, k.R,
                    k.TSmooth, t1, t2
                );
                t12 = __dadd_rn(t1, t2);
            }
            if (!coldB)
            {
                evaporationDerivative
                (
                    QvB, xB, rB, QvFullB, T, k.LMB, k.R, k.TSmooth, t3, t4
                );
            }
            dQvdT = mx(__dadd_rn(__dadd_rn(t12, t3), t4), 0.0);
        }
        else if (!cold)
        {
            const scalar a =
                __dmul_rn
                (
                    Qv,
                    __dsub_rn
                    (
                        __ddiv_rn(k.LM, __dmul_rn(k.R, __dmul_rn(T, T))),
                        __ddiv_rn(0.5, T)
                    )
                );
            const scalar b =
                __ddiv_rn
                (
                    __dmul_rn
                    (
                        __dmul_rn(posf(r), posf(__dsub_rn(1.0, r))),
                        QvFull
                    ),
                    k.TSmooth
                );
            dQvdT = mx(__dadd_rn(a, b), 0.0);
        }
        const scalar ec = __dmul_rn(__dmul_rn(dQvdT, mga), 1.0);
        p.ec[i] = ec;
        p.ecT[i] = __dmul_rn(ec, T);
    }
}


//- beamEpsilonUpdate's internal values with both maxima of the residual
//  reduced in the same kernel (GPUFV_THERMAL_FUSED bit 2). The maximum is
//  exact, so any order gives the same bits; the values are >= +0, whose
//  bit patterns order as the values do.
constexpr int epsBlock = 256;

struct EpsPtrs
{
    scalar* e;
    const scalar* t;
    const scalar* tc;
    const scalar* p;
    const scalar* ts;
    const scalar* tl;
    scalar* delta;      //!< |epsilon - epsilon_old|, or null
};

__global__ void __launch_bounds__(epsBlock) epsilonUpdateMax
(
    const EpsPtrs a,
    const label n,
    const scalar relax,
    const scalar small,
    unsigned long long* maxBits,
    const bool skip
)
{
    using Reduce = cub::BlockReduce<unsigned long long, epsBlock>;
    __shared__ typename Reduce::TempStorage tmp;

    const label i = label(blockIdx.x)*epsBlock + label(threadIdx.x);
    unsigned long long b1 = 0;
    unsigned long long b2 = 0;
    if (i < n)
    {
        // The operations of beamEpsilonUpdate's parallelFor
        const scalar e0 = a.e[i];
        const scalar deltaTm = mx(__dsub_rn(a.tl[i], a.ts[i]), small);
        const scalar inc =
            divZeroNum
            (
                __dmul_rn(__dmul_rn(relax, a.p[i]), __dsub_rn(a.t[i], a.tc[i])),
                deltaTm,
                skip
            );
        const scalar e1 = mx(mn(__dadd_rn(e0, inc), 1.0), 0.0);
        a.e[i] = e1;
        const scalar r1 = ::fabs(__dsub_rn(e1, e0));
        if (a.delta)
        {
            a.delta[i] = r1;
        }
        const scalar eq =
            clampRatio01(__dsub_rn(a.t[i], a.ts[i]), deltaTm, skip);
        const scalar r2 = ::fabs(__dsub_rn(eq, e1));
        b1 = static_cast<unsigned long long>(__double_as_longlong(r1));
        b2 = static_cast<unsigned long long>(__double_as_longlong(r2));
    }
    b1 = Reduce(tmp).Reduce(b1, cub::Max());
    __syncthreads();
    b2 = Reduce(tmp).Reduce(b2, cub::Max());
    if (threadIdx.x == 0)
    {
        if (b1)
        {
            atomicMax(maxBits, b1);
        }
        if (b2)
        {
            atomicMax(maxBits + 1, b2);
        }
    }
}

} // namespace


int EngineImpl::beamViscousDissipation
(
    const char* result,
    const char* muName,
    const char* gradUName,
    const char* divPhiName
)
{
    requireMesh("beamViscousDissipation");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamViscousDissipation";
    const Field& mu = namedField(muName, what);
    const Field& g = namedField(gradUName, what);
    const Field& dv = namedField(divPhiName, what);
    if
    (
        mu.kind != FieldKind::volScalar || g.kind != FieldKind::volTensor
     || dv.kind != FieldKind::volScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamViscousDissipation: mu and divPhi vol scalars, gradU a vol"
            " tensor"
        );
    }
    const int r = resultField(result, FieldKind::volScalar, {&mu, &g, &dv});
    Field& R = field(r);

    auto run = [&]
    (
        const label n, const scalar* m, const scalar* gu, const scalar* d,
        scalar* out
    )
    {
        if (n == 0)
        {
            return;
        }
        parallelFor
        (
            n,
            [=] __device__ (const label i)
            {
                const scalar mi = m[i];
                // s = ((2.0/3.0)*mu)*div(phi), subtracted on the diagonal
                const scalar s = __dmul_rn(__dmul_rn(2.0/3.0, mi), d[i]);
                scalar sum = 0;
                for (int k = 0; k < 9; k++)
                {
                    const int row = k/3;
                    const int col = k%3;
                    const scalar gk = gu[std::size_t(k)*n + i];
                    const scalar gt = gu[std::size_t(3*col + row)*n + i];
                    // (mu*gradU) + (mu*gradU.T())
                    scalar t = __dadd_rn(__dmul_rn(mi, gk), __dmul_rn(mi, gt));
                    if (row == col)
                    {
                        t = __dsub_rn(t, s);
                    }
                    const scalar prod = __dmul_rn(t, gk);
                    sum = (k == 0) ? prod : __dadd_rn(sum, prod);
                }
                out[i] = sum;
            },
            stream_
        );
    };
    run
    (
        R.nInternal, mu.internal.data(), g.internal.data(), dv.internal.data(),
        R.internal.data()
    );
    run
    (
        R.nBoundary, mu.boundary.data(), g.boundary.data(), dv.boundary.data(),
        R.boundary.data()
    );
    return r;
}


void EngineImpl::beamThermoSources(const BeamThermoCall& call)
{
    requireMesh("beamThermoSources");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamThermoSources";
    const Field& T = namedField(call.T, what);
    const Field& eps = namedField(call.epsilon, what);
    const Field& Ts = namedField(call.TSolidus, what);
    const Field& Tl = namedField(call.TLiquidus, what);
    const Field& L = namedField(call.LatentHeat, what);
    const Field& rho = namedField(call.rho, what);
    const Field& mga = namedField(call.magGradAlpha, what);
    for (const Field* f : {&T, &eps, &Ts, &Tl, &L, &rho, &mga})
    {
        if (f->kind != FieldKind::volScalar)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "beamThermoSources: " + f->name + " is not a vol scalar"
            );
        }
    }
    const std::initializer_list<const Field*> in =
        {&T, &eps, &Ts, &Tl, &L, &rho, &mga};
    Field& Qv = field(resultField(call.Qv, FieldKind::volScalar, in));
    Field& Tc = field(resultField(call.Tcorr, FieldKind::volScalar, in));
    Field& pc = field(resultField(call.phaseChange, FieldKind::volScalar, in));
    Field& lc = field(resultField(call.lc, FieldKind::volScalar, in));
    Field& lcT = field(resultField(call.lcTcorr, FieldKind::volScalar, in));
    Field& ec = field(resultField(call.ec, FieldKind::volScalar, in));
    Field& ecT = field(resultField(call.ecT, FieldKind::volScalar, in));
    Field& sink = field(resultField(call.sink, FieldKind::volScalar, in));

    ThermoConsts k;
    k.deltaT = call.deltaT;
    k.TvapLow = call.TvapLow;
    k.TSmooth = call.TSmooth;
    k.Tvap = call.Tvap;
    k.R = call.R;
    k.LM = call.LM;
    k.A = call.A;
    k.K = call.K;
    k.small = call.small;
    k.latent = call.latentLinearisation;
    k.evap = call.evaporationLinearisation;
    k.coldSkip = coldSkippable(k.A, k.K, k.R, k.Tvap, k.TSmooth, k.LM);
    k.rhoSkipMax =
        (k.deltaT > 0 && k.deltaT < 1e8 && k.small > 0) ? k.deltaT*1e300 : -1.0;

    k.metalB = call.metalBVapour;
    k.TvapLowB = call.TvapLowB;
    k.TvapB = call.TvapB;
    k.LMB = call.LMB;
    k.AB = call.AB;
    k.KB = call.KB;
    k.coldSkipB = false;
    const Field* xB = nullptr;
    if (k.metalB)
    {
        xB = &namedField(call.moleFraction, what);
        if (xB->kind != FieldKind::volScalar)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                "beamThermoSources: " + xB->name + " is not a vol scalar"
            );
        }
        // A cold metal's derivative term Qv*(LM/(R*(T*T)) - 0.5/T) must be
        // +-0, not NaN: finite for T >= 1 when LM/R is
        k.coldSkip = k.coldSkip && metalBColdSkip(k.LM, k.R);
        k.coldSkipB =
            coldSkippable(k.AB, k.KB, k.R, k.TvapB, k.TSmooth, k.LMB)
         && metalBColdSkip(k.LMB, k.R);
    }

    for (int loc = 0; loc < 2; loc++)
    {
        const bool internal = (loc == 0);
        const label n = internal ? T.nInternal : T.nBoundary;
        if (n == 0)
        {
            continue;
        }
        auto ptr = [&](const Field& f)
        {
            return internal ? f.internal.data() : f.boundary.data();
        };
        auto out = [&](Field& f)
        {
            return internal ? f.internal.data() : f.boundary.data();
        };
        ThermoPtrs p;
        p.T = ptr(T);
        p.eps = ptr(eps);
        p.Ts = ptr(Ts);
        p.Tl = ptr(Tl);
        p.L = ptr(L);
        p.rho = ptr(rho);
        p.mga = ptr(mga);
        p.Qv = out(Qv);
        p.Tcorr = out(Tc);
        p.pc = out(pc);
        p.lc = out(lc);
        p.lcTcorr = out(lcT);
        p.ec = out(ec);
        p.ecT = out(ecT);
        p.sink = out(sink);
        p.xB = xB ? ptr(*xB) : nullptr;
        parallelFor
        (
            n,
            [=] __device__ (const label i) { thermoSources(p, k, i); },
            stream_
        );
    }
}


bool EngineImpl::beamLatentRhs(const BeamLatentRhsCall& call)
{
    requireMesh("beamLatentRhs");
    if (!(thermalFused_ & 4u))
    {
        return false;
    }
    const char* what = "beamLatentRhs";
    const Field& eps = namedField(call.epsilon, what);
    const Field& rho = namedField(call.rho, what);
    const Field& phi = namedField(call.flux, what);
    const Field& L = namedField(call.LatentHeat, what);
    if
    (
        eps.kind != FieldKind::volScalar || rho.kind != FieldKind::volScalar
     || L.kind != FieldKind::volScalar || phi.kind != FieldKind::surfaceScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamLatentRhs: epsilon, rho and LatentHeat vol scalars, the flux"
            " a surface scalar"
        );
    }

    // The schemes the separate calls look up: fvc::div(phi, vf) with
    // "div(rhoPhi,epsilon1)", fvc::ddt(rho, vf) with "ddt(rho,epsilon1)"
    const fv::DivScheme ds =
        schemes_.div("div(" + phi.name + ',' + eps.name + ')');
    if (ds.interp.kind != fv::InterpKind::linear || ds.interp.corrected())
    {
        return false;
    }
    schemes_.ddt("ddt(" + rho.name + ',' + eps.name + ')');
    if (!(deltaT_ > 0))
    {
        throw Error(ErrorCode::invalidState, "beamLatentRhs: deltaT not set");
    }
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));

    // The old times in fvc::ddt's order
    const fv::VolIn e = volIn(eps, false);
    const fv::VolIn e0 = volIn(oldTimeOf(eps), false);
    const fv::VolIn r = volIn(rho, false);
    const fv::VolIn r0 = volIn(oldTimeOf(rho), false);
    const fv::SurfIn ph = surfIn(phi);

    Field& dv =
        field(resultField(call.divergence, FieldKind::volScalar, {&eps, &phi}));
    Field& R = field(resultField(call.result, FieldKind::volScalar, {&L, &eps}));

    const MeshPtrs m = mesh_->ptrs();
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;
    const scalar rDeltaT = 1.0/deltaT_;
    const scalar* w = m.weights;
    const scalar* Li = L.internal.data();
    const scalar* Lb = L.boundary.data();
    scalar* dvi = dv.internal.data();
    scalar* dvb = dv.boundary.data();
    scalar* Ri = R.internal.data();
    scalar* Rb = R.boundary.data();

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            // fvc::ddt(rho, epsilon), as fvcDdt
            const scalar ddt = rDeltaT*(r.in[c]*e.in[c] - r0.in[c]*e0.in[c]);

            // fvc::div(rhoPhi, epsilon): the linear interpolate (fused as
            // fv::interpolate's default), the flux product (multiplySurface,
            // rounded) and surfaceIntegrate's sum in its face order
            scalar acc = 0;
            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label nb)
            {
                if (f < nI)
                {
                    const scalar vP = e.in[own ? c : nb];
                    const scalar vN = e.in[own ? nb : c];
                    const scalar v =
                        __dmul_rn(ph.in[f], fv::fmaOF(w[f], vP - vN, vN));
                    if (own)
                    {
                        acc += v;
                    }
                    else
                    {
                        acc -= v;
                    }
                }
                else
                {
                    const label b = f - nI;
                    const scalar sb = m.boundaryFaceEmpty[b] ? 0 : e.bnd[b];
                    acc += __dmul_rn(ph.bnd[b], sb);
                }
            });
            const scalar div = fv::divSkipZero(acc, m.V[c]);
            dvi[c] = div;

            // TRHS.sum = ddt + div; TRHS = LatentHeat*TRHS.sum
            Ri[c] = __dmul_rn(Li[c], __dadd_rn(ddt, div));
        },
        stream_
    );

    // fvc::div's boundary values, then the boundary values of the sum and
    // the product
    fv::correctResultBoundary(m, 1, dvi, dvb, true, stream_);
    if (nB > 0)
    {
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                const scalar ddt =
                    m.boundaryFaceEmpty[b]
                  ? 0
                  : rDeltaT*(r.bnd[b]*e.bnd[b] - r0.bnd[b]*e0.bnd[b]);
                Rb[b] = __dmul_rn(Lb[b], __dadd_rn(ddt, dvb[b]));
            },
            stream_
        );
    }
    return true;
}


void EngineImpl::beamMomentumSources(const BeamMomentumCall& call)
{
    requireMesh("beamMomentumSources");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamMomentumSources";
    const Field& eps = namedField(call.epsilon, what);
    const Field& epsAvg = namedField(call.epsilonAverage, what);
    const Field& gA = namedField(call.gradAlpha, what);
    const Field& gT = namedField(call.gradT, what);
    const Field& T = namedField(call.T, what);
    for (const Field* f : {&eps, &epsAvg, &T})
    {
        if (f->kind != FieldKind::volScalar)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                std::string(what) + ": " + f->name + " is not a vol scalar"
            );
        }
    }
    for (const Field* f : {&gA, &gT})
    {
        if (f->kind != FieldKind::volVector)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                std::string(what) + ": " + f->name + " is not a vol vector"
            );
        }
    }
    const std::initializer_list<const Field*> in = {&eps, &epsAvg, &gA, &gT, &T};
    Field& mask = field(resultField(call.mask, FieldKind::volScalar, in));
    Field& DC = field(resultField(call.DC, FieldKind::volScalar, in));
    Field& mga = field(resultField(call.magGradAlpha, FieldKind::volScalar, in));
    Field& Ma = field(resultField(call.Marangoni, FieldKind::volVector, in));
    Field& pVap = field(resultField(call.pVap, FieldKind::volScalar, in));

    const BeamMomentumCall k = call;
    const bool coldSkip =
        coldSkippable(0, 1, k.R, k.Tvap, k.TSmooth, k.LM);

    // The temperature-dependent dsigmadT (gpuFV 2026-11-23, off by
    // default) and the optional field of the coefficient used
    const bool sahoo = k.sahooA || k.sahooB;
    if (k.sahooB && !k.blendedMarangoni)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            std::string(what) + ": metal B's Sahoo dsigmadT needs blendedMarangoni"
        );
    }
    Field* dsdT =
        (sahoo && k.dsigmadTField)
      ? &field(resultField(k.dsigmadTField, FieldKind::volScalar, in))
      : nullptr;

    // Metal B's inputs (each flag off by default)
    if (k.solutal && !k.blendedMarangoni)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            std::string(what) + ": solutal needs blendedMarangoni"
        );
    }
    auto metalBField = [&](const bool on, const char* name, const FieldKind kind)
        -> const Field*
    {
        if (!on)
        {
            return nullptr;
        }
        const Field& f = namedField(name, what);
        if (f.kind != kind)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                std::string(what) + ": " + f.name + " is not a vol "
              + (kind == FieldKind::volScalar ? "scalar" : "vector")
            );
        }
        return &f;
    };
    const Field* cS =
        metalBField(k.blendedMarangoni, k.surfaceFraction, FieldKind::volScalar);
    const Field* gcS =
        metalBField(k.solutal, k.gradSurfaceFraction, FieldKind::volVector);
    const Field* xBf =
        metalBField(k.metalBVapour, k.moleFraction, FieldKind::volScalar);
    const bool coldSkipB =
        coldSkippable(0, 1, k.R, k.TvapB, k.TSmooth, k.LMB);

    // GPUFV_SPEEDUP bit 8: DC of a zero mask (solid or masked cells: most
    // of the domain) is this constant, the same operations on the host; a
    // zero gradAlpha (away from the interface) needs no sqrt or division;
    // r <= 0 needs no division
    const bool skip = speedup(speedupBeamShortcuts);
    const scalar dcSolid =
        (k.DarcyLarge*(1.0*1.0))/((0.0*(0.0*0.0)) + k.DarcySmall);
    const bool nHatSkip = skip && k.deltaN > 0 && std::isfinite(k.deltaN);

    for (int loc = 0; loc < 2; loc++)
    {
        const bool internal = (loc == 0);
        const label n = internal ? T.nInternal : T.nBoundary;
        if (n == 0)
        {
            continue;
        }
        auto in1 = [&](const Field& f)
        {
            return internal ? f.internal.data() : f.boundary.data();
        };
        auto out = [&](Field& f)
        {
            return internal ? f.internal.data() : f.boundary.data();
        };
        const scalar* e = in1(eps);
        const scalar* ea = in1(epsAvg);
        const scalar* ga = in1(gA);
        const scalar* gt = in1(gT);
        const scalar* t = in1(T);
        scalar* m = out(mask);
        scalar* dc = out(DC);
        scalar* mg = out(mga);
        scalar* ma = out(Ma);
        scalar* pv = out(pVap);
        const scalar* cs = cS ? in1(*cS) : nullptr;
        const scalar* gcs = gcS ? in1(*gcS) : nullptr;
        const scalar* xb = xBf ? in1(*xBf) : nullptr;
        scalar* ds = dsdT ? out(*dsdT) : nullptr;
        parallelFor
        (
            n,
            [=] __device__ (const label i)
            {
                // Mask: the internal loop of updateProperties.C; the
                // boundary values stay 0
                const scalar mi =
                    internal ? ((ea[i] <= k.maskThreshold) ? 0.0 : e[i]) : 0.0;
                m[i] = mi;

                // DC = (large*sqr(1 - m))/(pow3(m) + small)
                if (skip && mi == 0)
                {
                    dc[i] = dcSolid;
                }
                else
                {
                    const scalar om = __dsub_rn(1.0, mi);
                    dc[i] =
                        divZeroNum
                        (
                            __dmul_rn(k.DarcyLarge, __dmul_rn(om, om)),
                            __dadd_rn(__dmul_rn(mi, __dmul_rn(mi, mi)), k.DarcySmall),
                            skip
                        );
                }

                // magGradAlpha, nHatM
                const scalar a[3] = {ga[i], ga[std::size_t(n) + i], ga[std::size_t(2)*n + i]};
                const scalar g[3] = {gt[i], gt[std::size_t(n) + i], gt[std::size_t(2)*n + i]};
                scalar mag;
                scalar nh[3];
                if (nHatSkip && a[0] == 0 && a[1] == 0 && a[2] == 0)
                {
                    // sqrt(+0) and +-0/deltaN: the components' signed zeros
                    mag = 0.0;
                    for (int j = 0; j < 3; j++)
                    {
                        nh[j] = a[j];
                    }
                }
                else
                {
                    mag =
                        ::sqrt
                        (
                            __dadd_rn
                            (
                                __dadd_rn(__dmul_rn(a[0], a[0]), __dmul_rn(a[1], a[1])),
                                __dmul_rn(a[2], a[2])
                            )
                        );
                    const scalar den = __dadd_rn(mag, k.deltaN);
                    for (int j = 0; j < 3; j++)
                    {
                        nh[j] = __ddiv_rn(a[j], den);
                    }
                }
                mg[i] = mag;

                if (k.blendedMarangoni)
                {
                    // Metal B: gs = (dsigmadT + cS*dsigmadTDiff)*gradT
                    // [+ sigmaDiff*grad(cS)], Marangoni = (gs - nHatM*(nHatM
                    // & gs))*mag
                    scalar sm;
                    if (sahoo)
                    {
                        // sA + (cS*(sB - sA)), each metal's coefficient
                        // from its model
                        const scalar sA =
                            k.sahooA ? sahooDsigmadT(k.coeffsA, t[i]) : k.dsigmadT;
                        const scalar sB =
                            k.sahooB
                          ? sahooDsigmadT(k.coeffsB, t[i])
                          : __dadd_rn(k.dsigmadT, k.dsigmadTDiff);
                        sm = __dadd_rn(sA, __dmul_rn(cs[i], __dsub_rn(sB, sA)));
                        if (ds)
                        {
                            ds[i] = sm;
                        }
                    }
                    else
                    {
                        sm = __dadd_rn(k.dsigmadT, __dmul_rn(cs[i], k.dsigmadTDiff));
                    }
                    scalar gs[3];
                    for (int j = 0; j < 3; j++)
                    {
                        gs[j] = __dmul_rn(sm, g[j]);
                        if (k.solutal)
                        {
                            gs[j] =
                                __dadd_rn
                                (
                                    gs[j],
                                    __dmul_rn(k.sigmaDiff, gcs[std::size_t(j)*n + i])
                                );
                        }
                    }
                    const scalar d =
                        __dadd_rn
                        (
                            __dadd_rn(__dmul_rn(nh[0], gs[0]), __dmul_rn(nh[1], gs[1])),
                            __dmul_rn(nh[2], gs[2])
                        );
                    for (int j = 0; j < 3; j++)
                    {
                        ma[std::size_t(j)*n + i] =
                            __dmul_rn(__dsub_rn(gs[j], __dmul_rn(nh[j], d)), mag);
                    }
                }
                else
                {
                    // Marangoni = (dsigmadT*(gradT - nHatM*(nHatM & gradT)))*mag,
                    // dsigmadT from metal A's model
                    const scalar sA =
                        k.sahooA ? sahooDsigmadT(k.coeffsA, t[i]) : k.dsigmadT;
                    if (ds)
                    {
                        ds[i] = sA;
                    }
                    const scalar d =
                        __dadd_rn
                        (
                            __dadd_rn(__dmul_rn(nh[0], g[0]), __dmul_rn(nh[1], g[1])),
                            __dmul_rn(nh[2], g[2])
                        );
                    for (int j = 0; j < 3; j++)
                    {
                        const scalar tang = __dsub_rn(g[j], __dmul_rn(nh[j], d));
                        ma[std::size_t(j)*n + i] =
                            __dmul_rn(__dmul_rn(sA, tang), mag);
                    }
                }

                // pVap = ((clamp(r)*0.54)*p0)*exp(X). Cold cells (r <= 0,
                // T >= 1): exp(X) is finite and >= 0 (coldSkippable) and
                // multiplies a signed zero, so 1 gives the same bits
                const scalar Ti = t[i];
                // r <= 0 is read only as r <= 0 and through mx(r, 0) = +0
                const scalar rNum = __dsub_rn(Ti, k.TvapLow);
                const scalar r =
                    (skip && rNum <= 0 && k.TSmooth > 0)
                  ? 0.0
                  : __ddiv_rn(rNum, k.TSmooth);
                scalar expX = 1;
                if (!(coldSkip && r <= 0 && Ti >= 1))
                {
                    const scalar X =
                        __dmul_rn
                        (
                            k.LM,
                            __ddiv_rn
                            (
                                __dsub_rn(Ti, k.Tvap),
                                __dmul_rn(__dmul_rn(k.R, Ti), k.Tvap)
                            )
                        );
                    expX = ::exp(X);
                }
                if (k.metalBVapour)
                {
                    // Raoult: pVapFactor*((((1 - xB)*clamp(r))*(p0*exp(X)))
                    // + ((xB*clamp(rB))*(p0*exp(XB)))). A cold metal's
                    // exp is finite and >= 0 and multiplies a +0 (xB in
                    // [0, 1]), so 1 gives the same bits, as above
                    const scalar x = xb[i];
                    const scalar rB =
                        __ddiv_rn(__dsub_rn(Ti, k.TvapLowB), k.TSmooth);
                    scalar expXB = 1;
                    if (!(coldSkipB && rB <= 0 && Ti >= 1))
                    {
                        const scalar XB =
                            __dmul_rn
                            (
                                k.LMB,
                                __ddiv_rn
                                (
                                    __dsub_rn(Ti, k.TvapB),
                                    __dmul_rn(__dmul_rn(k.R, Ti), k.TvapB)
                                )
                            );
                        expXB = ::exp(XB);
                    }
                    const scalar tA =
                        __dmul_rn
                        (
                            __dmul_rn(__dsub_rn(1.0, x), mn(mx(r, 0.0), 1.0)),
                            __dmul_rn(k.p0, expX)
                        );
                    const scalar tB =
                        __dmul_rn
                        (
                            __dmul_rn(x, mn(mx(rB, 0.0), 1.0)),
                            __dmul_rn(k.p0, expXB)
                        );
                    pv[i] = __dmul_rn(k.pVapFactor, __dadd_rn(tA, tB));
                }
                else
                {
                    pv[i] =
                        __dmul_rn
                        (
                            __dmul_rn(__dmul_rn(mn(mx(r, 0.0), 1.0), k.pVapFactor), k.p0),
                            expX
                        );
                }
            },
            stream_
        );
    }
}


scalar EngineImpl::beamEpsilonUpdate(const BeamEpsilonCall& call)
{
    requireMesh("beamEpsilonUpdate");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamEpsilonUpdate";
    Field& eps = namedField(call.epsilon, what);
    const Field& T = namedField(call.T, what);
    const Field& Tc = namedField(call.Tcorr, what);
    const Field& pc = namedField(call.phaseChange, what);
    const Field& Ts = namedField(call.TSolidus, what);
    const Field& Tl = namedField(call.TLiquidus, what);

    const scalar relax = call.relax;
    const scalar small = call.small;
    const label n = eps.nInternal;

    // Both maxima in the slots (zeroed: +0 is below every value)
    scalar* slot = reductions_.slots(2, stream_);

    // GPUFV_SPEEDUP bit 8: no division for a zero increment (no phase
    // change) or a clamped equilibrium fraction
    const bool skip = speedup(speedupBeamShortcuts);

    // Bit 2: the internal values and their maxima in one kernel, the
    // delta written there; the boundary values as below
    const bool fused = (thermalFused_ & 2u) && n > 0;
    fv::ScratchPool::Handle h;
    scalar* r1 = nullptr;
    scalar* r2 = nullptr;
    if (fused)
    {
        EpsPtrs a;
        a.e = eps.internal.data();
        a.t = T.internal.data();
        a.tc = Tc.internal.data();
        a.p = pc.internal.data();
        a.ts = Ts.internal.data();
        a.tl = Tl.internal.data();
        a.delta =
            call.delta
          ? field(resultField(call.delta, FieldKind::volScalar, {&eps}))
                .internal.data()
          : nullptr;
        const int kt =
            kernelTiming::enabled()
          ? kernelTiming::begin("beamEpsilonUpdate::fused", stream_) : -1;
        const unsigned nBlocks = unsigned((n + epsBlock - 1)/epsBlock);
        epsilonUpdateMax<<<nBlocks, epsBlock, 0, stream_>>>
        (
            a, n, relax, small, reinterpret_cast<unsigned long long*>(slot),
            skip
        );
        GPUFV_CUDA_CHECK(cudaGetLastError());
        if (kt >= 0)
        {
            kernelTiming::end(kt, stream_);
        }
    }
    else
    {
        h = scratch_.acquire(std::size_t(2)*n);
        r1 = h.data();
        r2 = r1 + n;
    }

    for (int loc = fused ? 1 : 0; loc < 2; loc++)
    {
        const bool internal = (loc == 0);
        const label m = internal ? eps.nInternal : eps.nBoundary;
        if (m == 0)
        {
            continue;
        }
        auto ptr = [&](const Field& f)
        {
            return internal ? f.internal.data() : f.boundary.data();
        };
        scalar* e = internal ? eps.internal.data() : eps.boundary.data();
        const scalar* t = ptr(T);
        const scalar* tc = ptr(Tc);
        const scalar* p = ptr(pc);
        const scalar* ts = ptr(Ts);
        const scalar* tl = ptr(Tl);
        scalar* o1 = internal ? r1 : nullptr;
        scalar* o2 = internal ? r2 : nullptr;
        parallelFor
        (
            m,
            [=] __device__ (const label i)
            {
                const scalar e0 = e[i];
                const scalar deltaTm = mx(__dsub_rn(tl[i], ts[i]), small);
                // epsilon + (((relax*phaseChange)*(T - Tcorr))/deltaTm)
                const scalar inc =
                    divZeroNum
                    (
                        __dmul_rn(__dmul_rn(relax, p[i]), __dsub_rn(t[i], tc[i])),
                        deltaTm,
                        skip
                    );
                const scalar e1 = mx(mn(__dadd_rn(e0, inc), 1.0), 0.0);
                e[i] = e1;
                if (o1)
                {
                    o1[i] = ::fabs(__dsub_rn(e1, e0));
                    const scalar eq =
                        clampRatio01(__dsub_rn(t[i], ts[i]), deltaTm, skip);
                    o2[i] = ::fabs(__dsub_rn(eq, e1));
                }
            },
            stream_
        );
    }

    if (!fused)
    {
        if (call.delta)
        {
            Field& D =
                field(resultField(call.delta, FieldKind::volScalar, {&eps}));
            GPUFV_CUDA_CHECK
            (
                cudaMemcpyAsync
                (
                    D.internal.data(), r1, std::size_t(n)*sizeof(scalar),
                    cudaMemcpyDeviceToDevice, stream_
                )
            );
        }
        deviceMaxTo(r1, n, slot);
        deviceMaxTo(r2, n, slot + 1);
    }

    // One readback for both maxima
    const scalar* hs = reductions_.fetch(2, stream_);
    const scalar a = hs[0];
    const scalar b = hs[1];
    return (a > b) ? a : b;
}


void EngineImpl::beamTemperatureMatrix(const BeamTemperatureMatrixCall& call)
{
    requireMesh("beamTemperatureMatrix");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamTemperatureMatrix";

    MatrixEntry& t = matrix(call.target);
    const MatrixEntry& b = matrix(call.base);
    if
    (
        call.target == call.base || t.psi != b.psi || b.M->nCmpt() != 1
     || t.M->nCmpt() != 1 || !b.M->hasDiag() || !t.M->hasDiag()
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamTemperatureMatrix: target must be a copy of a scalar base"
            " matrix with a diagonal"
        );
    }
    if (!call.sink || !call.TRHS || !call.lc || !call.lcTcorr)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamTemperatureMatrix: sink, TRHS, lc and lcTcorr are required"
        );
    }
    if (bool(call.ec) != bool(call.ecT))
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamTemperatureMatrix: ec and ecT go together"
        );
    }
    auto in = [&](const char* name) -> const scalar*
    {
        const Field& f = namedField(name, what);
        if (f.kind != FieldKind::volScalar)
        {
            throw Error
            (
                ErrorCode::invalidArgument,
                std::string(what) + ": " + f.name + " is not a vol scalar"
            );
        }
        return f.internal.data();
    };
    const scalar* sink = in(call.sink);
    const scalar* trhs = in(call.TRHS);
    const scalar* lc = in(call.lc);
    const scalar* lct = in(call.lcTcorr);
    const scalar* ec = call.ec ? in(call.ec) : nullptr;
    const scalar* ect = call.ec ? in(call.ecT) : nullptr;

    // What the fvMatrix constructors of the source terms do first
    updateCoeffs(field(t.psi));

    const MeshPtrs m = mesh_->ptrs();
    const label nC = m.nCells;
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;
    const scalar* D0 = b.M->diagC();
    const scalar* S0 = b.M->sourceC();
    scalar* D = t.M->diag(stream_);
    scalar* S = t.M->source();
    const scalar* ic0 = b.M->internalCoeffsC();

    // The source matrices start from zeroed coefficients. A zero the
    // compiler cannot see, so that "zero + V*c" is contracted (or not) as
    // fvmSp's diag += V*c on a zeroed diagonal is.
    const scalar zero = 0;

    // The relax in this pass (bit 1), as relaxN<1>. Its diagonal dominance
    // uses the sum of the off-diagonal magnitudes, which the source terms,
    // relax and the solve leave unchanged: summed once per target matrix.
    const scalar relax = call.relax;
    const bool fuseRelax = relax > 0 && (thermalFused_ & 1u);
    const scalar* sumOff = nullptr;
    const scalar* psi = nullptr;
    if (fuseRelax)
    {
        if
        (
            !call.sameOffDiag || tmSumOffTarget_ != call.target
         || tmSumOff_.size() != std::size_t(nC)
        )
        {
            if (tmSumOff_.size() != std::size_t(nC))
            {
                tmSumOff_.resize(nC);
            }
            const bool offDiag = t.M->hasLower() || t.M->hasUpper();
            const scalar* L = offDiag ? t.M->lowerC() : nullptr;
            const scalar* U = offDiag ? t.M->upperC() : nullptr;
            scalar* so = tmSumOff_.data();
            parallelFor
            (
                nC,
                [=] __device__ (const label c)
                {
                    // sumMagOffDiag: neighbour += mag(Lower), owner +=
                    // mag(Upper)
                    scalar sum = 0.0;
                    if (offDiag)
                    {
                        forEachCellFaceNb
                        (
                            m, c,
                            [&](const label f, const bool own, const label)
                        {
                            if (f < nI)
                            {
                                sum += fv::ofMag(own ? U[f] : L[f]);
                            }
                        });
                    }
                    so[c] = sum;
                },
                stream_
            );
            tmSumOffTarget_ = call.target;
        }
        sumOff = tmSumOff_.data();
        psi = field(t.psi).internal.data();
    }

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            const scalar V = m.V[c];

            // rhs = Su(sink) + Su(TRHS) (source -= V*s, no FMA); TEqn += rhs
            const scalar r1 = __dsub_rn(zero, __dmul_rn(V, sink[c]));
            const scalar r2 = __dsub_rn(zero, __dmul_rn(V, trhs[c]));
            scalar s = __dadd_rn(S0[c], __dadd_rn(r1, r2));

            // TEqn += (Sp(lc) == lcTcorr)
            const scalar dl = zero + V*lc[c];
            scalar d = __dadd_rn(D0[c], dl);
            s = __dadd_rn(s, __dadd_rn(zero, __dmul_rn(V, lct[c])));

            // TEqn += (Sp(ec) == ecT)
            if (ec)
            {
                const scalar de = zero + V*ec[c];
                d = __dadd_rn(d, de);
                s = __dadd_rn(s, __dadd_rn(zero, __dmul_rn(V, ect[c])));
            }

            // TEqn.relax(relax), relaxN<1>'s operations on the D and S
            // just computed, with the boundary coefficients the kernel
            // below sets
            if (sumOff)
            {
                const scalar Dr = d;
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f >= nI)
                    {
                        const scalar icb = __dadd_rn(ic0[f - nI], zero);
                        d += fv::cmptMaxMag<1>(&icb);
                    }
                });
                d = fv::ofMax(fv::ofMag(d), sumOff[c]);
                d /= relax;
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f >= nI)
                    {
                        const scalar icb = __dadd_rn(ic0[f - nI], zero);
                        d -= fv::cmptMin<1>(&icb);
                    }
                });
                const scalar dD = d - Dr;
                s += __dmul_rn(dD, psi[c]);
            }

            D[c] = d;
            S[c] = s;
        },
        stream_
    );

    // Boundary coefficients: base's plus the source matrices' zeros
    if (nB > 0)
    {
        const scalar* bc0 = b.M->boundaryCoeffsC();
        scalar* ic = t.M->internalCoeffs();
        scalar* bc = t.M->boundaryCoeffs();
        parallelFor
        (
            nB,
            [=] __device__ (const label i)
            {
                ic[i] = __dadd_rn(ic0[i], zero);
                bc[i] = __dadd_rn(bc0[i], zero);
            },
            stream_
        );
    }

    // The relax as its own pass (GPUFV_THERMAL_FUSED without bit 1)
    if (relax > 0 && !fuseRelax)
    {
        t.M->relax(relax, field(t.psi).internal.data(), stream_);
    }
}


label EngineImpl::beamHeatSource(const BeamHeatSourceCall& call)
{
    requireMesh("beamHeatSource");
    GPUFV_CUDA_CHECK(cudaSetDevice(device_));
    const char* what = "beamHeatSource";

    const Field& alpha = namedField(call.alpha, what);
    const Field& yDim = namedField(call.yDim, what);
    if
    (
        alpha.kind != FieldKind::volScalar
     || yDim.kind != FieldKind::volScalar
    )
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "beamHeatSource: alpha and yDim must be vol scalars"
        );
    }
    const Columns* columns = mesh_->columns();
    if (!columns || columns->summary.axis != Axis::y)
    {
        throw Error
        (
            ErrorCode::invalidState,
            "beamHeatSource: build the columns along y first (buildColumns)"
        );
    }

    const int r = resultField(call.result, FieldKind::volScalar, {&alpha, &yDim});
    Field& R = field(r);

    const MeshPtrs m = mesh_->ptrs();
    const label n = m.nCells;
    const label nCols = columns->summary.nColumns;
    const label* off = mesh_->columnOffsetsDevice();
    const label* cells = mesh_->columnCellsDevice();
    const scalar* a = alpha.internal.data();
    const scalar* yd = yDim.internal.data();
    scalar* s = R.internal.data();

    // sourceTerm_ = 0
    parallelFor(n, [=] __device__ (const label c) { s[c] = 0; }, stream_);

    label* count = nullptr;
    if (call.count)
    {
        deposits_.resize(1);
        count = deposits_.data();
        GPUFV_CUDA_CHECK(cudaMemsetAsync(count, 0, sizeof(label), stream_));
    }

    const scalar cutoff = call.cutoff;
    const scalar Q = call.Q;
    const scalar focY = call.focY;
    const scalar xc = call.xc;
    const scalar zc = call.zc;
    const scalar ha = call.a;
    const scalar YR = call.YR;
    // constant::mathematical::pi
    const scalar pi = 3.14159265358979323846;

    BeamParams bp;
    bp.Q = Q;
    bp.focY = focY;
    bp.xc = xc;
    bp.zc = zc;
    bp.a = ha;
    bp.YR = YR;
    bp.pi = pi;

    parallelFor
    (
        nCols,
        [=] __device__ (const label col)
        {
            // The first cell of the column (ascending y) above the cutoff
            label hit = -1;
            for (label i = off[col]; i < off[col + 1]; i++)
            {
                if (a[cells[i]] > cutoff)
                {
                    hit = cells[i];
                    break;
                }
            }
            if (hit < 0 || !(yd[hit] > 1e-12))
            {
                return;
            }

            // .../yDim_
            s[hit] =
                __ddiv_rn
                (
                    beamIntensity(bp, m.Cx[hit], m.Cy[hit], m.Cz[hit]), yd[hit]
                );
            if (count)
            {
                atomicAdd(reinterpret_cast<int*>(count), 1);
            }
        },
        stream_
    );

    // BeamProfile: the intensity at every cell centre (internal values;
    // boundary values: calculated patches keep theirs)
    if (call.profile)
    {
        Field& P =
            field(resultField(call.profile, FieldKind::volScalar, {&alpha, &yDim}));
        scalar* p = P.internal.data();
        parallelFor
        (
            n,
            [=] __device__ (const label c)
            {
                p[c] = beamIntensity(bp, m.Cx[c], m.Cy[c], m.Cz[c]);
            },
            stream_
        );
    }

    if (!count)
    {
        return -1;
    }
    label hostCount = 0;
    GPUFV_CUDA_CHECK
    (
        cudaMemcpyAsync
        (
            &hostCount, count, sizeof(label), cudaMemcpyDeviceToHost, stream_
        )
    );
    GPUFV_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return hostCount;
}

} // namespace detail
} // namespace gpufv
