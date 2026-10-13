// Implicit operators (fvm): Euler ddt, Gauss laplacian, Gauss convection
// and the Sp/Su/SuSp sources, with OpenFOAM-13's operation order
// (EulerDdtScheme.C, gaussLaplacianSchemes.C, gaussConvectionScheme.C,
// fvmSup.C).

#include "fv/FvMatrix.hpp"

#include "bc/BoundaryCoeffs.cuh"
#include "device/Cuda.hpp"
#include "fv/FvMath.cuh"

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
        ErrorCode::unsupported,
        std::string(where) + ": fields with " + std::to_string(n)
      + " components are not supported"
    );
}


//- source -= V*surfaceIntegrate(ssf): ssf has N components
void subtractVolIntegral
(
    FvMatrix& M,
    const SurfIn& ssf,
    ScratchPool& pool,
    cudaStream_t stream
)
{
    const MeshPtrs m = M.mesh();
    const int nc = ssf.nCmpt;
    const label nC = m.nCells;

    ScratchPool::Handle div = pool.acquire(std::size_t(nc)*nC);
    VolOut divOut;
    divOut.in = div.data();
    surfaceIntegrate(m, ssf, nullptr, divOut, false, stream);

    // fvm.source() -= mesh.V()*fvc::div(...)().primitiveField()
    scalar* S = M.source();
    const scalar* dv = div.data();
    parallelFor
    (
        nc*nC,
        [=] __device__ (const label i)
        {
            S[i] = S[i] - m.V[i % nC]*dv[i];
        },
        stream
    );
}


//- Laplacian boundary coefficients: ic = gammaMagSf*gradientInternalCoeffs,
//  bc = -gammaMagSf*gradientBoundaryCoeffs
template<int N>
void laplacianBoundaryN
(
    const MeshPtrs m,
    const scalar* gmsB,
    const VolIn vf,
    scalar* ic,
    scalar* bcf,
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
            scalar pif[N], pb[N], gic[N], gbc[N];
            for (int d = 0; d < N; d++)
            {
                pif[d] = vf.in[d*nC + c];
                pb[d] = vf.bnd[d*nB + b];
            }
            patchGradientCoeffs<N>(vf.bc, m, b, pif, pb, gic, gbc);

            const scalar g = gmsB[b];
            const scalar mg = -g;
            for (int d = 0; d < N; d++)
            {
                ic[d*nB + b] = g*gic[d];
                bcf[d*nB + b] = mg*gbc[d];
            }
        },
        stream
    );
}


//- Convection boundary coefficients: ic = phi*valueInternalCoeffs,
//  bc = -phi*valueBoundaryCoeffs
template<int N>
void divBoundaryN
(
    const MeshPtrs m,
    const SurfIn phi,
    const VolIn vf,
    scalar* ic,
    scalar* bcf,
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
            scalar pif[N], pb[N], vic[N], vbc[N];
            for (int d = 0; d < N; d++)
            {
                pif[d] = vf.in[d*nC + c];
                pb[d] = vf.bnd[d*nB + b];
            }
            patchValueCoeffs<N>(vf.bc, m, b, pif, pb, vic, vbc);

            const scalar p = phi.bnd[b];
            const scalar mp = -p;
            for (int d = 0; d < N; d++)
            {
                ic[d*nB + b] = p*vic[d];
                bcf[d*nB + b] = mp*vbc[d];
            }
        },
        stream
    );
}


//- Gauss linear gradient of vf into scratch memory (3*nCmpt components)
ScratchPool::Handle gradient
(
    const MeshPtrs& m,
    const VolIn& vf,
    ScratchPool& pool,
    VolIn& gradIn,
    cudaStream_t stream
)
{
    const int ng = 3*vf.nCmpt;
    ScratchPool::Handle h =
        pool.acquire(std::size_t(ng)*(m.nCells + m.nBoundaryFaces));
    VolOut g;
    g.in = h.data();
    g.bnd = h.data() + std::size_t(ng)*m.nCells;
    gaussGrad(m, vf, g, stream);

    gradIn.in = g.in;
    gradIn.bnd = g.bnd;
    gradIn.nCmpt = ng;
    return h;
}

} // namespace


// * * * * * * * * * * * * * * * * * fvm::ddt  * * * * * * * * * * * * * * //

void fvmDdt
(
    FvMatrix& M,
    const scalar rDeltaT,
    const scalar* vf0,
    const DdtCoeff& rho,
    cudaStream_t stream
)
{
    const MeshPtrs m = M.mesh();
    const label nC = m.nCells;
    const int nc = M.nCmpt();
    scalar* D = M.diag(stream);
    scalar* S = M.source();

    switch (rho.kind)
    {
        case DdtCoeff::Kind::none:
        {
            // diag = rDeltaT*V; source = rDeltaT*vf0*V
            parallelFor
            (
                nC,
                [=] __device__ (const label c) { D[c] = rDeltaT*m.V[c]; },
                stream
            );
            parallelFor
            (
                nc*nC,
                [=] __device__ (const label i)
                {
                    S[i] = rDeltaT*vf0[i]*m.V[i % nC];
                },
                stream
            );
            break;
        }

        case DdtCoeff::Kind::uniform:
        {
            // diag = rDeltaT*rho*V; source = rDeltaT*rho*vf0*V
            const scalar rDeltaTrho = rDeltaT*rho.value;
            parallelFor
            (
                nC,
                [=] __device__ (const label c) { D[c] = rDeltaTrho*m.V[c]; },
                stream
            );
            parallelFor
            (
                nc*nC,
                [=] __device__ (const label i)
                {
                    S[i] = rDeltaTrho*vf0[i]*m.V[i % nC];
                },
                stream
            );
            break;
        }

        case DdtCoeff::Kind::field:
        {
            // diag = rDeltaT*rho*V; source = rDeltaT*rho0*vf0*V
            const scalar* r = rho.rho;
            const scalar* r0 = rho.rho0;
            parallelFor
            (
                nC,
                [=] __device__ (const label c)
                {
                    D[c] = rDeltaT*r[c]*m.V[c];
                },
                stream
            );
            parallelFor
            (
                nc*nC,
                [=] __device__ (const label i)
                {
                    const label c = i % nC;
                    S[i] = rDeltaT*r0[c]*vf0[i]*m.V[c];
                },
                stream
            );
            break;
        }
    }
}


// * * * * * * * * * * * * * * * fvm::laplacian * * * * * * * * * * * * * * //

void fvmLaplacian
(
    FvMatrix& M,
    const SurfIn& gammaIn,
    const scalar gammaValue,
    const bool corrected,
    const bool fluxRequired,
    const VolIn& vf,
    ScratchPool& pool,
    cudaStream_t stream,
    const VolIn* grad
)
{
    const MeshPtrs m = M.mesh();
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;
    const int nc = vf.nCmpt;

    if (nc != M.nCmpt())
    {
        throw Error(ErrorCode::internal, "fvmLaplacian: component mismatch");
    }
    if (grad && grad->nCmpt != 3*nc)
    {
        throw Error
        (
            ErrorCode::internal, "fvmLaplacian: gradient component mismatch"
        );
    }

    // gammaMagSf = gamma*magSf
    ScratchPool::Handle gmsH = pool.acquire(std::size_t(nI) + nB);
    scalar* gmsIn = gmsH.data();
    scalar* gmsB = gmsH.data() + nI;
    {
        const SurfIn gamma = gammaIn;
        const bool uniform = (gamma.in == nullptr);
        parallelFor
        (
            nI,
            [=] __device__ (const label f)
            {
                gmsIn[f] = (uniform ? gammaValue : gamma.in[f])*m.magSf[f];
            },
            stream
        );
        parallelFor
        (
            nB,
            [=] __device__ (const label b)
            {
                gmsB[b] =
                    m.boundaryFaceEmpty[b]
                  ? 0
                  : (uniform ? gammaValue : gamma.bnd[b])*m.magSf[nI + b];
            },
            stream
        );
    }

    // upper = deltaCoeffs*gammaMagSf (corrected and uncorrected snGrad
    // both use the non-orthogonal delta coefficients); negSumDiag
    {
        scalar* U = M.upper(stream);
        parallelFor
        (
            nI,
            [=] __device__ (const label f)
            {
                U[f] = m.nonOrthDeltaCoeffs[f]*gmsIn[f];
            },
            stream
        );
    }
    M.negSumDiag(stream);

    switch (nc)
    {
        case 1:
            laplacianBoundaryN<1>
            (
                m, gmsB, vf, M.internalCoeffs(), M.boundaryCoeffs(), stream
            );
            break;
        case 3:
            laplacianBoundaryN<3>
            (
                m, gmsB, vf, M.internalCoeffs(), M.boundaryCoeffs(), stream
            );
            break;
        default:
            badComponents("fvm::laplacian", nc);
    }

    if (!corrected)
    {
        return;
    }

    // correction = nonOrthCorrectionVectors & linear(grad(vf)) (the
    // caller's gradient, if given)
    VolIn gradIn;
    ScratchPool::Handle gradH;
    if (grad)
    {
        gradIn = *grad;
    }
    else
    {
        gradH = gradient(m, vf, pool, gradIn, stream);
    }

    ScratchPool::Handle corrH = pool.acquire(std::size_t(nc)*(nI + nB));
    SurfOut corr;
    corr.in = corrH.data();
    corr.bnd = corrH.data() + std::size_t(nc)*nI;
    dotInterpolateLinear(m, m.corrx, m.corry, m.corrz, gradIn, corr, stream);

    // gammaMagSf*correction, stored as the face-flux correction when the
    // flux is required
    ScratchPool::Handle ffcH;
    SurfOut ffc;
    if (fluxRequired)
    {
        ffc = M.faceFluxCorrection(stream);
    }
    else
    {
        ffcH = pool.acquire(std::size_t(nc)*(nI + nB));
        ffc.in = ffcH.data();
        ffc.bnd = ffcH.data() + std::size_t(nc)*nI;
    }

    SurfIn gms;
    gms.in = gmsIn;
    gms.bnd = gmsB;
    gms.nCmpt = 1;
    SurfIn corrIn;
    corrIn.in = corr.in;
    corrIn.bnd = corr.bnd;
    corrIn.nCmpt = nc;
    multiplySurface(m, gms, corrIn, ffc, stream);

    SurfIn ffcIn;
    ffcIn.in = ffc.in;
    ffcIn.bnd = ffc.bnd;
    ffcIn.nCmpt = nc;
    subtractVolIntegral(M, ffcIn, pool, stream);
}


// * * * * * * * * * * * * * * * * * fvm::div  * * * * * * * * * * * * * * //

void fvmDiv
(
    FvMatrix& M,
    const SurfIn& phiIn,
    const InterpScheme& scheme,
    const bool fluxRequired,
    const VolIn& vf,
    ScratchPool& pool,
    cudaStream_t stream,
    const VolIn* grad
)
{
    const MeshPtrs m = M.mesh();
    const label nI = m.nInternalFaces;
    const label nB = m.nBoundaryFaces;
    const int nc = vf.nCmpt;
    const SurfIn phi = phiIn;

    if (nc != M.nCmpt())
    {
        throw Error(ErrorCode::internal, "fvmDiv: component mismatch");
    }
    if (grad && grad->nCmpt != 3*nc)
    {
        throw Error(ErrorCode::internal, "fvmDiv: gradient component mismatch");
    }

    // Gradient of vf for the limiter (vanLeer) or the correction
    // (linearUpwind); both use the Gauss linear gradient of vf (the
    // caller's, if given)
    VolIn gradIn;
    ScratchPool::Handle gradH;
    if (scheme.limited() || scheme.corrected())
    {
        if (grad)
        {
            gradIn = *grad;
        }
        else
        {
            gradH = gradient(m, vf, pool, gradIn, stream);
        }
    }

    // Interpolation weights
    const scalar* w = m.weights;
    ScratchPool::Handle wH;
    if (scheme.kind != InterpKind::linear)
    {
        wH = pool.acquire(std::size_t(nI) + nB);
        SurfOut wOut;
        wOut.in = wH.data();
        wOut.bnd = wH.data() + nI;
        schemeWeights(m, scheme, phi, vf, gradIn.in, wOut, stream);
        w = wH.data();
    }

    // lower = -weights*faceFlux; upper = lower + faceFlux; negSumDiag
    {
        scalar* L = M.lower(stream);
        scalar* U = M.upper(stream);
        parallelFor
        (
            nI,
            [=] __device__ (const label f)
            {
                const scalar l = (-w[f])*phi.in[f];
                L[f] = l;
                U[f] = l + phi.in[f];
            },
            stream
        );
    }
    M.negSumDiag(stream);

    switch (nc)
    {
        case 1:
            divBoundaryN<1>
            (
                m, phi, vf, M.internalCoeffs(), M.boundaryCoeffs(), stream
            );
            break;
        case 3:
            divBoundaryN<3>
            (
                m, phi, vf, M.internalCoeffs(), M.boundaryCoeffs(), stream
            );
            break;
        default:
            badComponents("fvm::div", nc);
    }

    if (!scheme.corrected())
    {
        return;
    }

    // faceFlux*correction(vf): source -= V*surfaceIntegrate(...), stored as
    // the face-flux correction when the flux is required
    ScratchPool::Handle corrH = pool.acquire(std::size_t(nc)*(nI + nB));
    SurfOut corr;
    corr.in = corrH.data();
    corr.bnd = corrH.data() + std::size_t(nc)*nI;
    linearUpwindCorrection(m, phi, gradIn.in, nc, corr, stream);

    ScratchPool::Handle ffcH;
    SurfOut ffc;
    if (fluxRequired)
    {
        ffc = M.faceFluxCorrection(stream);
    }
    else
    {
        ffcH = pool.acquire(std::size_t(nc)*(nI + nB));
        ffc.in = ffcH.data();
        ffc.bnd = ffcH.data() + std::size_t(nc)*nI;
    }

    SurfIn corrIn;
    corrIn.in = corr.in;
    corrIn.bnd = corr.bnd;
    corrIn.nCmpt = nc;
    multiplySurface(m, phi, corrIn, ffc, stream);

    SurfIn ffcIn;
    ffcIn.in = ffc.in;
    ffcIn.bnd = ffc.bnd;
    ffcIn.nCmpt = nc;
    subtractVolIntegral(M, ffcIn, pool, stream);
}


// * * * * * * * * * * * * * * * * fvm sources  * * * * * * * * * * * * * * //

void fvmSp
(
    FvMatrix& M,
    const scalar* sp,
    const scalar spValue,
    cudaStream_t stream
)
{
    const MeshPtrs m = M.mesh();
    scalar* D = M.diag(stream);

    // diag += V*sp
    if (sp)
    {
        parallelFor
        (
            m.nCells,
            [=] __device__ (const label c) { D[c] += m.V[c]*sp[c]; },
            stream
        );
    }
    else
    {
        parallelFor
        (
            m.nCells,
            [=] __device__ (const label c) { D[c] += m.V[c]*spValue; },
            stream
        );
    }
}


void fvmSu(FvMatrix& M, const scalar* su, cudaStream_t stream)
{
    // source -= V*su
    M.addSource(su, true, stream);
}


void fvmSuSp
(
    FvMatrix& M,
    const scalar* s,
    const scalar* psi,
    cudaStream_t stream
)
{
    const MeshPtrs m = M.mesh();
    const label nC = m.nCells;
    const int nc = M.nCmpt();
    scalar* D = M.diag(stream);
    scalar* S = M.source();

    // diag += V*max(s, 0); source -= V*min(s, 0)*psi
    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            D[c] += m.V[c]*ofMax(s[c], scalar(0));
            const scalar vm = m.V[c]*ofMin(s[c], scalar(0));
            for (int d = 0; d < nc; d++)
            {
                S[d*nC + c] -= vm*psi[d*nC + c];
            }
        },
        stream
    );
}

} // namespace fv
} // namespace gpufv
