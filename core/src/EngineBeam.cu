// beamWeldFoam's physics on the engine: the beam heat source (heatSource.C).
//
// libbeamWeldFoam.so is compiled without FMA (plain -O3 for x86-64), so
// every operation of its own expressions is rounded on its own here
// (__dmul_rn, __dadd_rn, ...), in the release build as in the oracle build.

#include "EngineImpl.hpp"

#include <string>

#include "device/Cuda.hpp"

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
};

struct ThermoConsts
{
    scalar deltaT, TvapLow, TSmooth, Tvap, R, LM, A, K, small;
    bool latent, evap;

    //- The constants keep QvFull finite and >= 0 for T >= 1 below Tvap
    //  (coldSkippable), so cold cells may skip exp and sqrt
    bool coldSkip;
};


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
    const scalar r = __ddiv_rn(__dsub_rn(T, k.TvapLow), k.TSmooth);

    // Cold cells (r <= 0, so T <= TvapLow < Tvap, and T >= 1): QvFull is
    // finite and >= 0 (coldSkippable), so Qv = 0*QvFull is +0 and the
    // evaporation linearisation is +0 whatever its value: QvFull is not
    // computed (no exp, sqrt, divisions; the same bits)
    const bool cold = k.coldSkip && r <= 0 && T >= 1;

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
    const scalar Qv = __dmul_rn(mn(mx(r, 0.0), 1.0), QvFull);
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
        const scalar deltaTm = mx(__dsub_rn(Tl, Ts), k.small);
        const scalar rhoByDeltaT = __ddiv_rn(p.rho[i], k.deltaT);
        const scalar lc =
            __ddiv_rn(__dmul_rn(__dmul_rn(pc, p.L[i]), rhoByDeltaT), deltaTm);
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
        if (!cold)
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
        parallelFor
        (
            n,
            [=] __device__ (const label i) { thermoSources(p, k, i); },
            stream_
        );
    }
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
                const scalar om = __dsub_rn(1.0, mi);
                dc[i] =
                    __ddiv_rn
                    (
                        __dmul_rn(k.DarcyLarge, __dmul_rn(om, om)),
                        __dadd_rn(__dmul_rn(mi, __dmul_rn(mi, mi)), k.DarcySmall)
                    );

                // magGradAlpha, nHatM
                const scalar a[3] = {ga[i], ga[std::size_t(n) + i], ga[std::size_t(2)*n + i]};
                const scalar g[3] = {gt[i], gt[std::size_t(n) + i], gt[std::size_t(2)*n + i]};
                const scalar mag =
                    ::sqrt
                    (
                        __dadd_rn
                        (
                            __dadd_rn(__dmul_rn(a[0], a[0]), __dmul_rn(a[1], a[1])),
                            __dmul_rn(a[2], a[2])
                        )
                    );
                mg[i] = mag;
                const scalar den = __dadd_rn(mag, k.deltaN);
                scalar nh[3];
                for (int j = 0; j < 3; j++)
                {
                    nh[j] = __ddiv_rn(a[j], den);
                }

                // Marangoni = (dsigmadT*(gradT - nHatM*(nHatM & gradT)))*mag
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
                        __dmul_rn(__dmul_rn(k.dsigmadT, tang), mag);
                }

                // pVap = ((clamp(r)*0.54)*p0)*exp(X). Cold cells (r <= 0,
                // T >= 1): exp(X) is finite and >= 0 (coldSkippable) and
                // multiplies a signed zero, so 1 gives the same bits
                const scalar Ti = t[i];
                const scalar r = __ddiv_rn(__dsub_rn(Ti, k.TvapLow), k.TSmooth);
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
                pv[i] =
                    __dmul_rn
                    (
                        __dmul_rn(__dmul_rn(mn(mx(r, 0.0), 1.0), k.pVapFactor), k.p0),
                        expX
                    );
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

    fv::ScratchPool::Handle h = scratch_.acquire(std::size_t(2)*n);
    scalar* r1 = h.data();
    scalar* r2 = r1 + n;

    for (int loc = 0; loc < 2; loc++)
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
                    __ddiv_rn
                    (
                        __dmul_rn(__dmul_rn(relax, p[i]), __dsub_rn(t[i], tc[i])),
                        deltaTm
                    );
                const scalar e1 = mx(mn(__dadd_rn(e0, inc), 1.0), 0.0);
                e[i] = e1;
                if (o1)
                {
                    o1[i] = ::fabs(__dsub_rn(e1, e0));
                    const scalar eq =
                        mn(mx(__ddiv_rn(__dsub_rn(t[i], ts[i]), deltaTm), 0.0), 1.0);
                    o2[i] = ::fabs(__dsub_rn(eq, e1));
                }
            },
            stream_
        );
    }

    if (call.delta)
    {
        Field& D = field(resultField(call.delta, FieldKind::volScalar, {&eps}));
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                D.internal.data(), r1, std::size_t(n)*sizeof(scalar),
                cudaMemcpyDeviceToDevice, stream_
            )
        );
    }

    // Both maxima, then one readback
    scalar* slot = reductions_.slots(2, stream_);
    deviceMaxTo(r1, n, slot);
    deviceMaxTo(r2, n, slot + 1);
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
    const label nB = m.nBoundaryFaces;
    const scalar* D0 = b.M->diagC();
    const scalar* S0 = b.M->sourceC();
    scalar* D = t.M->diag(stream_);
    scalar* S = t.M->source();

    // The source matrices start from zeroed coefficients. A zero the
    // compiler cannot see, so that "zero + V*c" is contracted (or not) as
    // fvmSp's diag += V*c on a zeroed diagonal is.
    const scalar zero = 0;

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

            D[c] = d;
            S[c] = s;
        },
        stream_
    );

    // Boundary coefficients: base's plus the source matrices' zeros
    if (nB > 0)
    {
        const scalar* ic0 = b.M->internalCoeffsC();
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
