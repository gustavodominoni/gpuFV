// Face interpolation: scheme weights, interpolate, corrections,
// dotInterpolate, and simple surface-field helpers.

#include "device/Cuda.hpp"
#include "fv/ConstraintEval.cuh"
#include "fv/Fv.hpp"
#include "fv/FvMath.cuh"
#include "mesh/FaceLoops.cuh"

namespace gpufv
{
namespace fv
{

namespace
{

[[noreturn]] void badComponents(const char* where, const int n)
{
    throw Error
    (
        ErrorCode::internal,
        std::string(where) + ": unsupported number of components "
      + std::to_string(n)
    );
}


//- NVDTVD::r of the face (limitedSchemes/LimitedScheme/NVDTVD.H)
__device__ inline scalar nvdtvdR
(
    const scalar faceFlux,
    const scalar phiP,
    const scalar phiN,
    const scalar* gradcP,
    const scalar* gradcN,
    const scalar* d
)
{
    const scalar gradf = phiN - phiP;

    scalar gradcf;
    if (faceFlux > 0)
    {
        gradcf = dot(d, gradcP);
    }
    else
    {
        gradcf = dot(d, gradcN);
    }

    if (ofMag(gradcf) >= 1000*ofMag(gradf))
    {
        return 2*1000*ofSign(gradcf)*ofSign(gradf) - 1;
    }
    else
    {
        // 2*(gradcf/gradf) - 1, fused
        return fmaOF(2, gradcf/gradf, -1);
    }
}


template<int N>
void interpolateN
(
    const MeshPtrs m,
    const scalar* wIn,
    const VolIn vf,
    SurfOut sf,
    const bool fused,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelForInternalFaces
    (
        m,
        [=] __device__ (const label f, const label P, const label Nb)
        {
            const scalar w = wIn[f];
            for (int d = 0; d < N; d++)
            {
                const scalar vP = vf.in[d*nC + P];
                const scalar vN = vf.in[d*nC + Nb];
                sf.in[d*nI + f] =
                    fused ? fmaOF(w, vP - vN, vN) : w*(vP - vN) + vN;
            }
        },
        stream
    );

    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            const bool empty = m.boundaryFaceEmpty[b];
            for (int d = 0; d < N; d++)
            {
                sf.bnd[d*nB + b] = empty ? 0 : vf.bnd[d*nB + b];
            }
        },
        stream
    );
}


template<int N>
void linearUpwindCorrectionN
(
    const MeshPtrs m,
    const SurfIn flux,
    const scalar* grad,
    SurfOut corr,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelForInternalFaces
    (
        m,
        [=] __device__ (const label f, const label P, const label Nb)
        {
            const label celli = (flux.in[f] > 0) ? P : Nb;

            // (Cf - C[celli]) & grad[celli]
            const scalar delta[3] =
            {
                m.Cfx[f] - m.Cx[celli],
                m.Cfy[f] - m.Cy[celli],
                m.Cfz[f] - m.Cz[celli]
            };

            if (N == 1)
            {
                const scalar g[3] =
                {
                    grad[celli], grad[nC + celli], grad[2*nC + celli]
                };
                corr.in[f] = dot(delta, g);
            }
            else
            {
                scalar T[9];
                for (int k = 0; k < 9; k++)
                {
                    T[k] = grad[k*nC + celli];
                }
                scalar r[3];
                dotVT(delta, T, r);
                for (int d = 0; d < 3; d++)
                {
                    corr.in[d*nI + f] = r[d];
                }
            }
        },
        stream
    );

    parallelFor
    (
        N*nB,
        [=] __device__ (const label i)
        {
            corr.bnd[i] = 0;
        },
        stream
    );
}


template<int N>
void dotInterpolateLinearN
(
    const MeshPtrs m,
    const scalar* vx,
    const scalar* vy,
    const scalar* vz,
    const VolIn vf,
    SurfOut s,
    cudaStream_t stream
)
{
    constexpr int R = N/3;  // components of the result
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelForInternalFaces
    (
        m,
        [=] __device__ (const label f, const label P, const label Nb)
        {
            const scalar w = m.weights[f];
            const scalar v[3] = {vx[f], vy[f], vz[f]};

            scalar val[N];
            for (int d = 0; d < N; d++)
            {
                const scalar vP = vf.in[d*nC + P];
                const scalar vN = vf.in[d*nC + Nb];
                val[d] = fmaOF(w, vP - vN, vN);
            }

            if (R == 1)
            {
                s.in[f] = dot(v, val);
            }
            else
            {
                scalar r[3];
                dotVT(v, val, r);
                for (int d = 0; d < R; d++)
                {
                    s.in[d*nI + f] = r[d];
                }
            }
        },
        stream
    );

    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            const label f = nI + b;
            if (m.boundaryFaceEmpty[b])
            {
                for (int d = 0; d < R; d++)
                {
                    s.bnd[d*nB + b] = 0;
                }
                return;
            }

            const scalar v[3] = {vx[f], vy[f], vz[f]};
            scalar val[N];
            for (int d = 0; d < N; d++)
            {
                val[d] = vf.bnd[d*nB + b];
            }

            // psf = pSf & vf.boundaryField() is a per-patch field operation
            if (R == 1)
            {
                s.bnd[b] = dotPatch(v, val, m.boundaryFaceTail[b]);
            }
            else
            {
                scalar r[3];
                dotVT(v, val, r);
                for (int d = 0; d < R; d++)
                {
                    s.bnd[d*nB + b] = r[d];
                }
            }
        },
        stream
    );
}

} // namespace


void schemeWeights
(
    const MeshPtrs& meshRef,
    const InterpScheme& scheme,
    const SurfIn& flux,
    const VolIn& vf,
    const scalar* gradVf,
    SurfOut weights,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;
    const SurfIn phi = flux;
    const VolIn v = vf;

    if (scheme.kind == InterpKind::upwind || scheme.kind == InterpKind::linearUpwind)
    {
        // pos0(faceFlux), internal and boundary
        parallelFor
        (
            nI,
            [=] __device__ (const label f)
            {
                weights.in[f] = ofPos0(phi.in[f]);
            },
            stream
        );
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                weights.bnd[b] =
                    m.boundaryFaceEmpty[b] ? 0 : ofPos0(phi.bnd[b]);
            },
            stream
        );
        return;
    }

    if (scheme.kind == InterpKind::vanLeer)
    {
        if (vf.nCmpt != 1)
        {
            throw Error
            (
                ErrorCode::unsupported,
                "vanLeer is only supported for scalar fields"
            );
        }

        parallelForInternalFaces
        (
            m,
            [=] __device__ (const label f, const label own, const label nei)
            {
                const scalar gradcP[3] =
                    {gradVf[own], gradVf[nC + own], gradVf[2*nC + own]};
                const scalar gradcN[3] =
                    {gradVf[nei], gradVf[nC + nei], gradVf[2*nC + nei]};
                const scalar d[3] =
                {
                    m.Cx[nei] - m.Cx[own],
                    m.Cy[nei] - m.Cy[own],
                    m.Cz[nei] - m.Cz[own]
                };

                const scalar r =
                    nvdtvdR(phi.in[f], v.in[own], v.in[nei], gradcP, gradcN, d);
                // r <= 0 (never -inf): lim is +0 without the division
                const scalar lim =
                    (r <= 0) ? 0.0 : (r + ofMag(r))/(1 + ofMag(r));

                // limiter*CDweights + (1.0 - limiter)*pos0(faceFlux), fused
                weights.in[f] =
                    fmaOF(lim, m.weights[f], (1.0 - lim)*ofPos0(phi.in[f]));
            },
            stream
        );
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                // Boundary limiter is 1 on non-coupled patches
                const scalar lim = 1.0;
                weights.bnd[b] =
                    m.boundaryFaceEmpty[b]
                  ? 0
                  : fmaOF(lim, m.weights[nI + b], (1.0 - lim)*ofPos0(phi.bnd[b]));
            },
            stream
        );
        return;
    }

    throw Error
    (
        ErrorCode::internal,
        "schemeWeights called for the linear scheme"
    );
}


void interpolate
(
    const MeshPtrs& mesh,
    const scalar* wIn,
    const VolIn& vf,
    SurfOut sf,
    cudaStream_t stream,
    const bool fused
)
{
    switch (vf.nCmpt)
    {
        case 1: interpolateN<1>(mesh, wIn, vf, sf, fused, stream); break;
        case 3: interpolateN<3>(mesh, wIn, vf, sf, fused, stream); break;
        case 9: interpolateN<9>(mesh, wIn, vf, sf, fused, stream); break;
        default: badComponents("interpolate", vf.nCmpt);
    }
}


void linearUpwindCorrection
(
    const MeshPtrs& mesh,
    const SurfIn& flux,
    const scalar* grad,
    const int nCmpt,
    SurfOut corr,
    cudaStream_t stream
)
{
    switch (nCmpt)
    {
        case 1: linearUpwindCorrectionN<1>(mesh, flux, grad, corr, stream); break;
        case 3: linearUpwindCorrectionN<3>(mesh, flux, grad, corr, stream); break;
        default: badComponents("linearUpwindCorrection", nCmpt);
    }
}


void addSurface
(
    const MeshPtrs& m,
    SurfOut a,
    const SurfIn& bIn,
    cudaStream_t stream
)
{
    const SurfIn b = bIn;
    const label nI = m.nInternalFaces*b.nCmpt;
    const label nB = m.nBoundaryFaces*b.nCmpt;

    parallelFor
    (
        nI,
        [=] __device__ (const label i)
        {
            a.in[i] = a.in[i] + b.in[i];
        },
        stream
    );
    parallelFor
    (
        nB,
        [=] __device__ (const label i)
        {
            a.bnd[i] = a.bnd[i] + b.bnd[i];
        },
        stream
    );
}


void dotInterpolateLinear
(
    const MeshPtrs& mesh,
    const scalar* vx,
    const scalar* vy,
    const scalar* vz,
    const VolIn& vf,
    SurfOut s,
    cudaStream_t stream
)
{
    switch (vf.nCmpt)
    {
        case 3: dotInterpolateLinearN<3>(mesh, vx, vy, vz, vf, s, stream); break;
        case 9: dotInterpolateLinearN<9>(mesh, vx, vy, vz, vf, s, stream); break;
        default: badComponents("dotInterpolateLinear", vf.nCmpt);
    }
}


void interfaceCompressionFlux
(
    const MeshPtrs& meshRef,
    const CompressionFluxArgs& args,
    cudaStream_t stream
)
{
    const MeshPtrs m = meshRef;
    const CompressionFluxArgs A = args;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;
    const bool withFlux = A.flux.in != nullptr;

    if (m.fp32 & Fp32Kernel::compressionFlux)
    {
        // The same face values with the vanLeer limiter (r, the limiter and
        // the weight) and the compression term in FP32: within about 1e-7
        // of the jump across the face of the FP64 path's values
        const float cAlpha = float(A.cAlpha);
        parallelForInternalFaces
        (
            m,
            [=] __device__ (const label f, const label own, const label nei)
            {
                const scalar phiF = A.phi.in[f];
                const scalar vP = A.alpha[own];
                const scalar vN = A.alpha[nei];
                const scalar dv = vP - vN;

                // NVDTVD::r from the upwind cell's gradient: the dot
                // product in FP64, the rest in FP32 (where gradf underflows
                // in float, the limited part of the face value, w*(vP - vN),
                // is negligible)
                const label u = phiF > 0 ? own : nei;
                const scalar d[3] =
                {
                    m.Cx[nei] - m.Cx[own],
                    m.Cy[nei] - m.Cy[own],
                    m.Cz[nei] - m.Cz[own]
                };
                const scalar gc[3] =
                    {A.grad[u], A.grad[nC + u], A.grad[2*nC + u]};
                const float gradcf = float(dot(d, gc));
                const float gradf = float(vN - vP);
                const float r =
                    fabsf(gradcf) >= 1000*fabsf(gradf)
                  ? float
                    (
                        2*1000*(gradcf >= 0 ? 1 : -1)*(gradf >= 0 ? 1 : -1)
                      - 1
                    )
                  : 2*(gradcf/gradf) - 1;
                const float lim =
                    (r <= 0) ? 0.0f : (r + fabsf(r))/(1 + fabsf(r));
                const float wv =
                    lim*float(m.weights[f])
                  + (1 - lim)*(phiF >= 0 ? 1.0f : 0.0f);
                scalar x = fmaOF(scalar(wv), dv, vN);

                // vfc = cAlpha*sign(phi)*vff*(1 - vff)*nHatf/magSf with the
                // linear vff in FP64
                const float v = float(fmaOF(m.weights[f], dv, vN));
                const float c =
                    cAlpha*(phiF >= 0 ? 1.0f : -1.0f)*v*(1 - v)
                   *(float(A.nHatf[f])/float(m.magSf[f]));
                x = x + scalar(c);
                x = (x > 0.0) ? x : 0.0;
                x = (x < 1.0) ? x : 1.0;
                A.result.in[f] = x;

                if (withFlux)
                {
                    const scalar un = __dmul_rn(phiF, x);
                    A.flux.in[f] = un;
                    A.corr.in[f] = un - A.base.in[f];
                }
            },
            stream
        );
    }
    else
    {
        parallelForInternalFaces
        (
            m,
            [=] __device__ (const label f, const label own, const label nei)
            {
                const scalar phiF = A.phi.in[f];
                const scalar vP = A.alpha[own];
                const scalar vN = A.alpha[nei];

                // schemeWeights (vanLeer)
                const scalar gradcP[3] =
                    {A.grad[own], A.grad[nC + own], A.grad[2*nC + own]};
                const scalar gradcN[3] =
                    {A.grad[nei], A.grad[nC + nei], A.grad[2*nC + nei]};
                const scalar d[3] =
                {
                    m.Cx[nei] - m.Cx[own],
                    m.Cy[nei] - m.Cy[own],
                    m.Cz[nei] - m.Cz[own]
                };
                const scalar r = nvdtvdR(phiF, vP, vN, gradcP, gradcN, d);
                // r <= 0 (r is never -inf): r + |r| is +0 and lim = +0
                // without the division (the same bits)
                const scalar lim =
                    (r <= 0) ? 0.0 : (r + ofMag(r))/(1 + ofMag(r));
                const scalar wv =
                    fmaOF(lim, m.weights[f], (1.0 - lim)*ofPos0(phiF));

                // interpolate (fused) with the vanLeer weights
                scalar x = fmaOF(wv, vP - vN, vN);

                // vff: the linear interpolate
                const scalar wl = m.weights[f];
                const scalar v =
                    A.fusedLinear
                  ? fmaOF(wl, vP - vN, vN)
                  : wl*(vP - vN) + vN;

                // vfc = cAlpha*sign(phi)*vff*(1 - vff)*nHatf/magSf, then
                // (x + vfc).maxMin(0, 1) (EngineImpl::interfaceCompression)
                scalar c = __dmul_rn(A.cAlpha, phiF >= 0 ? 1.0 : -1.0);
                c = __dmul_rn(c, v);
                c = __dmul_rn(c, 1.0 - v);
                c = __dmul_rn(c, A.nHatf[f]);
                // Away from the interface c is a signed zero, and c/|Sf|
                // is c
                const scalar magSf = m.magSf[f];
                if (!(c == 0 && magSf > 0 && ::isfinite(magSf)))
                {
                    c = c/magSf;
                }
                x = __dadd_rn(x, c);
                x = (x > 0.0) ? x : 0.0;
                x = (x < 1.0) ? x : 1.0;
                A.result.in[f] = x;

                if (withFlux)
                {
                    const scalar un = __dmul_rn(phiF, x);
                    A.flux.in[f] = un;
                    A.corr.in[f] = un - A.base.in[f];
                }
            },
            stream
        );
    }

    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            // interpolate: 0 on empty faces (left so by the compression),
            // the boundary value otherwise, then + 0 and the clamp
            scalar x = 0;
            if (!m.boundaryFaceEmpty[b])
            {
                x = __dadd_rn(A.alphaB[b], 0.0);
                x = (x > 0.0) ? x : 0.0;
                x = (x < 1.0) ? x : 1.0;
            }
            A.result.bnd[b] = x;

            if (withFlux)
            {
                const scalar un = __dmul_rn(A.phi.bnd[b], x);
                A.flux.bnd[b] = un;
                A.corr.bnd[b] = un - A.base.bnd[b];
            }
        },
        stream
    );
}


void multiplySurface
(
    const MeshPtrs& m,
    const SurfIn& aIn,
    const SurfIn& bIn,
    SurfOut out,
    cudaStream_t stream
)
{
    const SurfIn a = aIn;
    const SurfIn b = bIn;
    const int nc = b.nCmpt;
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;

    parallelFor
    (
        nc*nI,
        [=] __device__ (const label i)
        {
            out.in[i] = a.in[i % nI]*b.in[i];
        },
        stream
    );
    parallelFor
    (
        nc*nB,
        [=] __device__ (const label i)
        {
            out.bnd[i] = a.bnd[i % nB]*b.bnd[i];
        },
        stream
    );
}


namespace
{

template<int N>
void correctResultBoundaryN
(
    const MeshPtrs m,
    const scalar* in,
    scalar* bnd,
    const bool extrapolate,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelFor
    (
        nB,
        [=] __device__ (const label b)
        {
            if (m.boundaryFaceEmpty[b])
            {
                return;
            }
            const label c = m.owner[nI + b];
            const PatchConstraint k =
                static_cast<PatchConstraint>(m.boundaryFaceConstraint[b]);

            if (k == PatchConstraint::none)
            {
                if (extrapolate)
                {
                    for (int d = 0; d < N; d++)
                    {
                        bnd[d*nB + b] = in[d*nC + c];
                    }
                }
                return;
            }

            scalar iF[N];
            for (int d = 0; d < N; d++)
            {
                iF[d] = in[d*nC + c];
            }
            scalar v[N];
            constraintValue<N>(m, b, k, iF, v);
            for (int d = 0; d < N; d++)
            {
                bnd[d*nB + b] = v[d];
            }
        },
        stream
    );
}

} // namespace


void correctResultBoundary
(
    const MeshPtrs& mesh,
    const int nCmpt,
    const scalar* in,
    scalar* bnd,
    const bool extrapolate,
    cudaStream_t stream
)
{
    switch (nCmpt)
    {
        case 1: correctResultBoundaryN<1>(mesh, in, bnd, extrapolate, stream); break;
        case 3: correctResultBoundaryN<3>(mesh, in, bnd, extrapolate, stream); break;
        case 9: correctResultBoundaryN<9>(mesh, in, bnd, extrapolate, stream); break;
        default: badComponents("correctResultBoundary", nCmpt);
    }
}

} // namespace fv
} // namespace gpufv
