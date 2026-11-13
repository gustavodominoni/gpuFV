// Geometric multigrid for single structured blocks (see StructuredMg.hpp).

#include "linsolve/StructuredMg.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "device/Cuda.hpp"
#include "device/KernelTiming.hpp"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{
namespace linsolve
{

namespace
{

//- The largest coarsest level, solved with its dense inverse
constexpr label maxCoarsest = 64;


//- A level's matrix, for kernels, in the cycle's precision Real (double,
//  or float for the FP32 cycle)
template<class Real>
struct LevelPtrsT
{
    label nx, ny, nz;
    const Real* D;
    const Real* ux;
    const Real* uy;
    const Real* uz;
    const Real* lx;
    const Real* ly;
    const Real* lz;
};

using LevelPtrs = LevelPtrsT<scalar>;


LevelPtrs ptrs(const StructuredMg::Level& L, const bool symmetric)
{
    const scalar* u = L.u.data();
    const scalar* l = symmetric ? u : L.l.data();
    return
    {
        L.nx, L.ny, L.nz, L.D,
        u, u + L.n, u + 2*L.n,
        l, l + L.n, l + 2*L.n
    };
}


//- The FP32 copy of a level's matrix
LevelPtrsT<float> ptrs32(const StructuredMg::Level& L, const bool symmetric)
{
    const float* u = L.u32.data();
    const float* l = symmetric ? u : L.l32.data();
    return
    {
        L.nx, L.ny, L.nz, L.D32.data(),
        u, u + L.n, u + 2*L.n,
        l, l + L.n, l + 2*L.n
    };
}


//- r[i] = a[i] converted, for n values
template<class To, class From>
void convert(const label n, const From* a, To* r, cudaStream_t stream)
{
    parallelFor(n, [=] __device__ (const label i) { r[i] = To(a[i]); }, stream);
}


//- sum over the cell's neighbours of A[c][nb]*x[nb]
template<class Real>
__device__ inline Real neighbourSum
(
    const LevelPtrsT<Real>& L,
    const Real* x,
    const label c,
    const label i,
    const label j,
    const label k
)
{
    const label nxy = L.nx*L.ny;
    Real s = 0;
    if (i > 0) s += L.lx[c - 1]*x[c - 1];
    if (i < L.nx - 1) s += L.ux[c]*x[c + 1];
    if (j > 0) s += L.ly[c - L.nx]*x[c - L.nx];
    if (j < L.ny - 1) s += L.uy[c]*x[c + L.nx];
    if (k > 0) s += L.lz[c - nxy]*x[c - nxy];
    if (k < L.nz - 1) s += L.uz[c]*x[c + nxy];
    return s;
}


//- The finest level's coefficients by direction from the face
//  coefficients (blockMesh numbering: the cell's +x, +y, +z faces follow
//  structuredFaceStart)
void fineCoefficients
(
    const LduSystem& A,
    const label nx,
    const label ny,
    const label nz,
    scalar* u,
    scalar* l,
    cudaStream_t stream
)
{
    const label n = nx*ny*nz;
    const scalar* U = A.upper;
    const scalar* Lw = A.lower;
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            const label i = c % nx;
            const label j = (c/nx) % ny;
            const label k = c/(nx*ny);
            const label f = structuredFaceStart(nx, ny, nz, i, j, k);
            const label ox = i < nx - 1;
            const label oy = j < ny - 1;
            const label oz = k < nz - 1;
            u[c] = ox ? U[f] : 0;
            u[n + c] = oy ? U[f + ox] : 0;
            u[2*n + c] = oz ? U[f + ox + oy] : 0;
            if (l)
            {
                l[c] = ox ? Lw[f] : 0;
                l[n + c] = oy ? Lw[f + ox] : 0;
                l[2*n + c] = oz ? Lw[f + ox + oy] : 0;
            }
        },
        stream
    );
}


//- Galerkin coarse operator of 2x2x2 aggregation: the coarse cell's
//  diagonal sums its fine cells' diagonals and the couplings between them;
//  its coupling to the next aggregate in a direction sums the couplings of
//  its fine cells on that side
void galerkin
(
    const LevelPtrs F,
    const label cx,
    const label cy,
    const label cz,
    scalar* Dc,
    scalar* uc,
    scalar* lc,
    cudaStream_t stream
)
{
    const label nc = cx*cy*cz;
    parallelFor
    (
        nc,
        [=] __device__ (const label C)
        {
            const label I = C % cx;
            const label J = (C/cx) % cy;
            const label K = C/(cx*cy);
            const label i1 = ::min(2*I + 1, F.nx - 1);
            const label j1 = ::min(2*J + 1, F.ny - 1);
            const label k1 = ::min(2*K + 1, F.nz - 1);

            scalar d = 0;
            scalar ux = 0, uy = 0, uz = 0, lx = 0, ly = 0, lz = 0;
            for (label k = 2*K; k <= k1; k++)
            {
                for (label j = 2*J; j <= j1; j++)
                {
                    for (label i = 2*I; i <= i1; i++)
                    {
                        const label c = i + F.nx*(j + F.ny*k);
                        d += F.D[c];
                        if (i < F.nx - 1)
                        {
                            if (i < i1)
                            {
                                d += F.ux[c] + F.lx[c];
                            }
                            else
                            {
                                ux += F.ux[c];
                                lx += F.lx[c];
                            }
                        }
                        if (j < F.ny - 1)
                        {
                            if (j < j1)
                            {
                                d += F.uy[c] + F.ly[c];
                            }
                            else
                            {
                                uy += F.uy[c];
                                ly += F.ly[c];
                            }
                        }
                        if (k < F.nz - 1)
                        {
                            if (k < k1)
                            {
                                d += F.uz[c] + F.lz[c];
                            }
                            else
                            {
                                uz += F.uz[c];
                                lz += F.lz[c];
                            }
                        }
                    }
                }
            }
            Dc[C] = d;
            uc[C] = ux;
            uc[nc + C] = uy;
            uc[2*nc + C] = uz;
            if (lc)
            {
                lc[C] = lx;
                lc[nc + C] = ly;
                lc[2*nc + C] = lz;
            }
        },
        stream
    );
}


//- One Gauss-Seidel update of the cells of one colour ((i + j + k) % 2);
//  zeroGuess: x is zero on the other colour (the first sweep from x = 0)
template<class Real>
void sweep
(
    const LevelPtrsT<Real> L,
    Real* x,
    const Real* b,
    const int colour,
    const bool zeroGuess,
    cudaStream_t stream
)
{
    const label nx2 = (L.nx + 1)/2;
    parallelFor
    (
        nx2*L.ny*L.nz,
        [=] __device__ (const label t)
        {
            const label jk = t/nx2;
            const label j = jk % L.ny;
            const label k = jk/L.ny;
            const label i = 2*(t % nx2) + ((j + k + colour) & 1);
            if (i >= L.nx)
            {
                return;
            }
            const label c = i + L.nx*jk;
            Real s = b[c];
            if (!zeroGuess)
            {
                s -= neighbourSum(L, x, c, i, j, k);
            }
            x[c] = s/L.D[c];
        },
        stream
    );
}


//- neighbourSum with the neighbours' values from x(di, dj, dk)
template<class Real, class X>
__device__ inline Real neighbourSumAt
(
    const LevelPtrsT<Real>& L,
    const X& x,
    const label c,
    const label i,
    const label j,
    const label k
)
{
    const label nxy = L.nx*L.ny;
    Real s = 0;
    if (i > 0) s += L.lx[c - 1]*x(-1, 0, 0);
    if (i < L.nx - 1) s += L.ux[c]*x(1, 0, 0);
    if (j > 0) s += L.ly[c - L.nx]*x(0, -1, 0);
    if (j < L.ny - 1) s += L.uy[c]*x(0, 1, 0);
    if (k > 0) s += L.lz[c - nxy]*x(0, 0, -1);
    if (k < L.nz - 1) s += L.uz[c]*x(0, 0, 1);
    return s;
}


// The fused sweep's x-y tile per block (plus a one-cell halo); its z-chunk
// is a launch parameter (GPUFV_GMG_FUSED_TZ)
constexpr int fsTx = 16;
constexpr int fsTy = 16;

//- One full Gauss-Seidel sweep (colour first, then the other) in one
//  kernel, xOut from xIn. Every neighbour of a cell has the other colour,
//  so the first colour reads only xIn and the second only the first
//  colour's new values: each block recomputes the first colour on a
//  one-cell halo around its x-y tile and on the plane below its z-chunk,
//  keeps three planes of it in shared memory and marches up the chunk.
//  No block reads what another writes. Same per-cell arithmetic as two
//  sweep() calls (colour first, then the other), so the same bits.
template<class Real>
__global__ void __launch_bounds__((fsTx + 2)*(fsTy + 2)) fullSweepKernel
(
    const LevelPtrsT<Real> L,
    const Real* __restrict__ xIn,
    Real* __restrict__ xOut,
    const Real* __restrict__ b,
    const int first,
    const bool zeroGuess,
    const int tz
)
{
    __shared__ Real p[3][fsTy + 2][fsTx + 2];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const label i = label(blockIdx.x)*fsTx + tx - 1;
    const label j = label(blockIdx.y)*fsTy + ty - 1;
    const label k0 = label(blockIdx.z)*tz;
    const label k1 = ::min(k0 + label(tz), L.nz);
    const label nxy = L.nx*L.ny;
    const bool inBlock = i >= 0 && i < L.nx && j >= 0 && j < L.ny;
    const bool owned =
        inBlock && tx >= 1 && tx <= fsTx && ty >= 1 && ty <= fsTy;

    // The first colour's new value at (i, j, k) into plane k's slot
    const auto firstColour = [&](const label k)
    {
        if (inBlock && ((i + j + k + first) & 1) == 0)
        {
            const label c = i + L.nx*(j + L.ny*k);
            Real s = b[c];
            if (!zeroGuess)
            {
                s -= neighbourSum(L, xIn, c, i, j, k);
            }
            p[k % 3][ty][tx] = s/L.D[c];
        }
    };

    if (k0 > 0)
    {
        firstColour(k0 - 1);
    }
    firstColour(k0);
    for (label k = k0; k < k1; k++)
    {
        if (k + 1 < L.nz)
        {
            firstColour(k + 1);
        }
        __syncthreads();
        if (owned)
        {
            const label c = i + L.nx*(j + L.ny*k);
            if (((i + j + k + first) & 1) == 0)
            {
                xOut[c] = p[k % 3][ty][tx];
            }
            else
            {
                const auto x = [&](const int di, const int dj, const int dk)
                {
                    return p[(k + dk + 3) % 3][ty + dj][tx + di];
                };
                Real s = b[c];
                s -= neighbourSumAt(L, x, c, i, j, k);
                xOut[c] = s/L.D[c];
            }
        }
        __syncthreads();
    }
}


template<class Real>
void fullSweep
(
    const LevelPtrsT<Real> L,
    const Real* xIn,
    Real* xOut,
    const Real* b,
    const int first,
    const bool zeroGuess,
    const int tz,
    cudaStream_t stream
)
{
    const dim3 grid
    (
        (L.nx + fsTx - 1)/fsTx,
        (L.ny + fsTy - 1)/fsTy,
        (L.nz + tz - 1)/tz
    );
    const int slot =
        kernelTiming::enabled()
      ? kernelTiming::begin("linsolve::fullSweep", stream) : -1;
    fullSweepKernel<<<grid, dim3(fsTx + 2, fsTy + 2), 0, stream>>>
    (
        L, xIn, xOut, b, first, zeroGuess, tz
    );
    GPUFV_CUDA_CHECK(cudaGetLastError());
    if (slot >= 0)
    {
        kernelTiming::end(slot, stream);
    }
}


//- bc = R (b - A x): the residual summed over each aggregate
template<class Real>
void restrictResidual
(
    const LevelPtrsT<Real> F,
    const Real* x,
    const Real* b,
    const label cx,
    const label cy,
    const label cz,
    Real* bc,
    cudaStream_t stream
)
{
    parallelFor
    (
        cx*cy*cz,
        [=] __device__ (const label C)
        {
            const label I = C % cx;
            const label J = (C/cx) % cy;
            const label K = C/(cx*cy);
            const label i1 = ::min(2*I + 1, F.nx - 1);
            const label j1 = ::min(2*J + 1, F.ny - 1);
            const label k1 = ::min(2*K + 1, F.nz - 1);
            Real s = 0;
            for (label k = 2*K; k <= k1; k++)
            {
                for (label j = 2*J; j <= j1; j++)
                {
                    for (label i = 2*I; i <= i1; i++)
                    {
                        const label c = i + F.nx*(j + F.ny*k);
                        s += b[c] - F.D[c]*x[c] - neighbourSum(F, x, c, i, j, k);
                    }
                }
            }
            bc[C] = s;
        },
        stream
    );
}


//- v = A x on a level
void levelAmul
(
    const LevelPtrs L,
    const scalar* x,
    scalar* v,
    cudaStream_t stream
)
{
    parallelFor
    (
        L.nx*L.ny*L.nz,
        [=] __device__ (const label c)
        {
            const label i = c % L.nx;
            const label j = (c/L.nx) % L.ny;
            const label k = c/(L.nx*L.ny);
            v[c] = L.D[c]*x[c] + neighbourSum(L, x, c, i, j, k);
        },
        stream
    );
}


//- K-cycle step 1: r2 = b - (alpha1/rho1) v1, with s = {rho1, alpha1}
void kResidual
(
    const label n,
    const scalar* b,
    const scalar* v1,
    const scalar* s,
    scalar* r2,
    cudaStream_t stream
)
{
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            const scalar a = s[0] != 0 ? s[1]/s[0] : 0;
            r2[c] = b[c] - a*v1[c];
        },
        stream
    );
}


//- K-cycle step 2: x = (alpha1/rho1 - gamma*alpha2/(rho1*rho2)) c1
//  + (alpha2/rho2) c2, rho2 = beta - gamma^2/rho1, with s = {rho1, alpha1,
//  gamma, beta, alpha2}; x = (alpha1/rho1) c1 if rho2 vanishes
void kCombine
(
    const label n,
    const scalar* c1,
    const scalar* c2,
    const scalar* s,
    scalar* x,
    cudaStream_t stream
)
{
    parallelFor
    (
        n,
        [=] __device__ (const label c)
        {
            const scalar rho1 = s[0], alpha1 = s[1];
            const scalar gamma = s[2], beta = s[3], alpha2 = s[4];
            if (rho1 == 0)
            {
                x[c] = 0;
                return;
            }
            const scalar rho2 = beta - gamma*gamma/rho1;
            if (!(rho2 > 1e-14*::fabs(beta)))
            {
                x[c] = alpha1/rho1*c1[c];
                return;
            }
            x[c] =
                (alpha1/rho1 - gamma*alpha2/(rho1*rho2))*c1[c]
              + alpha2/rho2*c2[c];
        },
        stream
    );
}


//- x += scale*P xc: each fine cell takes its aggregate's correction
template<class Real>
void prolong
(
    const LevelPtrsT<Real> F,
    Real* x,
    const label cx,
    const label cy,
    const Real* xc,
    const Real scale,
    cudaStream_t stream
)
{
    parallelFor
    (
        F.nx*F.ny*F.nz,
        [=] __device__ (const label c)
        {
            const label i = c % F.nx;
            const label j = (c/F.nx) % F.ny;
            const label k = c/(F.nx*F.ny);
            const label C = (i >> 1) + cx*((j >> 1) + cy*(k >> 1));
            x[c] = fma(scale, xc[C], x[c]);
        },
        stream
    );
}


//- Dense inverse of a level's matrix (in place Gauss-Jordan, no pivoting:
//  the matrices are diagonally dominant). A pivot below 1e-13 of the
//  largest diagonal (a singular level) zeroes its row and column instead,
//  which leaves that component of the solution 0.
__global__ void invertLevel(const LevelPtrs L, scalar* M)
{
    const label n = L.nx*L.ny*L.nz;
    __shared__ scalar dmax;
    __shared__ scalar rp;

    for (label r = threadIdx.x; r < n; r += blockDim.x)
    {
        scalar* row = M + r*n;
        for (label c = 0; c < n; c++)
        {
            row[c] = 0;
        }
        const label i = r % L.nx;
        const label j = (r/L.nx) % L.ny;
        const label k = r/(L.nx*L.ny);
        const label nxy = L.nx*L.ny;
        row[r] = L.D[r];
        if (i > 0) row[r - 1] = L.lx[r - 1];
        if (i < L.nx - 1) row[r + 1] = L.ux[r];
        if (j > 0) row[r - L.nx] = L.ly[r - L.nx];
        if (j < L.ny - 1) row[r + L.nx] = L.uy[r];
        if (k > 0) row[r - nxy] = L.lz[r - nxy];
        if (k < L.nz - 1) row[r + nxy] = L.uz[r];
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        scalar m = 0;
        for (label r = 0; r < n; r++)
        {
            m = ::fmax(m, ::fabs(M[r*n + r]));
        }
        dmax = m;
    }
    __syncthreads();

    for (label p = 0; p < n; p++)
    {
        if (threadIdx.x == 0)
        {
            const scalar piv = M[p*n + p];
            rp = ::fabs(piv) > 1e-13*dmax ? 1/piv : 0;
            M[p*n + p] = 1;
        }
        __syncthreads();
        for (label c = threadIdx.x; c < n; c += blockDim.x)
        {
            M[p*n + c] *= rp;
        }
        __syncthreads();
        for (label r = threadIdx.x; r < n; r += blockDim.x)
        {
            if (r != p)
            {
                const scalar f = M[r*n + p];
                M[r*n + p] = 0;
                for (label c = 0; c < n; c++)
                {
                    M[r*n + c] -= f*M[p*n + c];
                }
            }
        }
        __syncthreads();
    }
}


//- x = M b, M dense n x n
template<class Real>
void denseSolve
(
    const Real* M,
    const label n,
    Real* x,
    const Real* b,
    cudaStream_t stream
)
{
    parallelFor
    (
        n,
        [=] __device__ (const label r)
        {
            Real s = 0;
            for (label c = 0; c < n; c++)
            {
                s += M[r*n + c]*b[c];
            }
            x[r] = s;
        },
        stream
    );
}


int envInt(const char* name, const int deflt)
{
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : deflt;
}


scalar envScalar(const char* name, const scalar deflt)
{
    const char* v = std::getenv(name);
    return v && *v ? std::atof(v) : deflt;
}

} // namespace


void structuredCoefficients
(
    const LduSystem& A,
    const label n[3],
    scalar* u,
    scalar* l,
    cudaStream_t stream
)
{
    fineCoefficients(A, n[0], n[1], n[2], u, l, stream);
}


StructuredMg::StructuredMg(const label n[3])
{
    const DeviceBucketScope bucketScope(DeviceBucket::multigrid);
    label nx = n[0], ny = n[1], nz = n[2];
    for (;;)
    {
        Level L;
        L.nx = nx;
        L.ny = ny;
        L.nz = nz;
        L.n = nx*ny*nz;
        const bool coarsest =
            L.n <= maxCoarsest || (nx == 1 && ny == 1 && nz == 1);
        if (!levels_.empty())
        {
            L.Dbuf.resize(L.n);
            L.x.resize(L.n);
            L.b.resize(L.n);
            L.D = L.Dbuf.data();
        }
        L.u.resize(3*std::size_t(L.n));
        levels_.push_back(std::move(L));
        if (coarsest)
        {
            break;
        }
        nx = (nx + 1)/2;
        ny = (ny + 1)/2;
        nz = (nz + 1)/2;
    }
    if (levels_.back().n > maxCoarsest)
    {
        throw Error
        (
            ErrorCode::unsupported,
            "structured multigrid: the coarsest level has more than "
          + std::to_string(maxCoarsest) + " cells"
        );
    }
    const label nc = levels_.back().n;
    coarsestInverse_.resize(std::size_t(nc)*nc);

    // Defaults: the fastest of the settings compared on EB_3D_coarse's
    // p_rgh systems (docs/status.md)
    nPre_ = defaultPre_ = envInt("GPUFV_GMG_PRE", 3);
    nPost_ = defaultPost_ = envInt("GPUFV_GMG_POST", 3);
    scale_ = envScalar("GPUFV_GMG_SCALE", 1.5);
    nK_ = envInt("GPUFV_GMG_KCYCLE", 0);
    useGraph_ = envInt("GPUFV_GMG_GRAPH", 1) != 0;
    fp32_ = envInt("GPUFV_GMG_FP32", 1) != 0;
    fused_ = envInt("GPUFV_GMG_FUSED", 0) != 0;
    fusedLevels_ = envInt("GPUFV_GMG_FUSED_LEVELS", 99);
    fusedTz_ = std::max(envInt("GPUFV_GMG_FUSED_TZ", 8), 1);

    if (fp32_)
    {
        for (Level& L : levels_)
        {
            L.D32.resize(L.n);
            L.u32.resize(3*std::size_t(L.n));
            L.x32.resize(L.n);
            L.b32.resize(L.n);
            if (fused_)
            {
                L.x32b.resize(L.n);
            }
        }
        coarsestInverse32_.resize(std::size_t(nc)*nc);
    }

    for (int l = 1; l <= nK_ && l + 1 < int(levels_.size()); l++)
    {
        levels_[l].kWork.resize(5*std::size_t(levels_[l].n));
        levels_[l].kScalars.resize(5);
    }
}


StructuredMg::~StructuredMg()
{
    if (graphExec_)
    {
        cudaGraphExecDestroy(graphExec_);
    }
}


void StructuredMg::update(const LduSystem& A, cudaStream_t stream)
{
    const DeviceBucketScope bucketScope(DeviceBucket::multigrid);
    symmetric_ = A.lower == A.upper;

    Level& F = levels_[0];
    F.D = A.diag;
    if (!symmetric_)
    {
        for (Level& L : levels_)
        {
            L.l.resize(3*std::size_t(L.n));
        }
    }
    fineCoefficients
    (
        A, F.nx, F.ny, F.nz, F.u.data(),
        symmetric_ ? nullptr : F.l.data(), stream
    );

    for (std::size_t i = 1; i < levels_.size(); i++)
    {
        Level& C = levels_[i];
        galerkin
        (
            ptrs(levels_[i - 1], symmetric_), C.nx, C.ny, C.nz,
            C.Dbuf.data(), C.u.data(), symmetric_ ? nullptr : C.l.data(),
            stream
        );
    }

    invertLevel<<<1, 64, 0, stream>>>
    (
        ptrs(levels_.back(), symmetric_), coarsestInverse_.data()
    );
    GPUFV_CUDA_CHECK(cudaGetLastError());

    // The FP32 cycle's copies, rounded from the FP64 hierarchy
    if (fp32_)
    {
        for (Level& L : levels_)
        {
            convert(L.n, L.D, L.D32.data(), stream);
            convert(3*L.n, L.u.data(), L.u32.data(), stream);
            if (!symmetric_)
            {
                L.l32.resize(3*std::size_t(L.n));
                convert(3*L.n, L.l.data(), L.l32.data(), stream);
            }
        }
        const label nc = levels_.back().n;
        convert
        (
            nc*nc, coarsestInverse_.data(), coarsestInverse32_.data(), stream
        );
    }
}


void StructuredMg::cycle
(
    const std::size_t level,
    scalar* x,
    const scalar* b,
    cudaStream_t stream
)
{
    const Level& L = levels_[level];
    const LevelPtrs P = ptrs(L, symmetric_);

    if (level + 1 == levels_.size())
    {
        denseSolve(coarsestInverse_.data(), L.n, x, b, stream);
        return;
    }

    if (nPre_ <= 0)
    {
        GPUFV_CUDA_CHECK
        (
            cudaMemsetAsync(x, 0, L.n*sizeof(scalar), stream)
        );
    }
    for (int s = 0; s < nPre_; s++)
    {
        sweep(P, x, b, 0, s == 0, stream);
        sweep(P, x, b, 1, false, stream);
    }

    Level& C = levels_[level + 1];
    restrictResidual(P, x, b, C.nx, C.ny, C.nz, C.b.data(), stream);
    if (C.kWork.size())
    {
        kcycle(level + 1, C.x.data(), C.b.data(), stream);
    }
    else
    {
        cycle(level + 1, C.x.data(), C.b.data(), stream);
    }
    prolong(P, x, C.nx, C.ny, C.x.data(), scale_, stream);

    for (int s = 0; s < nPost_; s++)
    {
        sweep(P, x, b, 1, false, stream);
        sweep(P, x, b, 0, false, stream);
    }
}


float* StructuredMg::cycle32
(
    const std::size_t level,
    float* x,
    const float* b,
    cudaStream_t stream
)
{
    Level& L = levels_[level];
    const LevelPtrsT<float> P = ptrs32(L, symmetric_);

    if (level + 1 == levels_.size())
    {
        denseSolve(coarsestInverse32_.data(), L.n, x, b, stream);
        return x;
    }

    // The fused sweeps write the other buffer
    const bool fused = fused_ && int(level) < fusedLevels_;
    float* y = x == L.x32.data() ? L.x32b.data() : L.x32.data();

    if (nPre_ <= 0)
    {
        GPUFV_CUDA_CHECK
        (
            cudaMemsetAsync(x, 0, L.n*sizeof(float), stream)
        );
    }
    for (int s = 0; s < nPre_; s++)
    {
        if (fused)
        {
            fullSweep(P, x, y, b, 0, s == 0, fusedTz_, stream);
            std::swap(x, y);
        }
        else
        {
            sweep(P, x, b, 0, s == 0, stream);
            sweep(P, x, b, 1, false, stream);
        }
    }

    Level& C = levels_[level + 1];
    restrictResidual(P, x, b, C.nx, C.ny, C.nz, C.b32.data(), stream);
    const float* xc = cycle32(level + 1, C.x32.data(), C.b32.data(), stream);
    prolong(P, x, C.nx, C.ny, xc, float(scale_), stream);

    for (int s = 0; s < nPost_; s++)
    {
        if (fused)
        {
            fullSweep(P, x, y, b, 1, false, fusedTz_, stream);
            std::swap(x, y);
        }
        else
        {
            sweep(P, x, b, 1, false, stream);
            sweep(P, x, b, 0, false, stream);
        }
    }
    return x;
}


void StructuredMg::applyDirect
(
    const scalar* r,
    scalar* w,
    cudaStream_t stream
)
{
    if (!fp32_)
    {
        cycle(0, w, r, stream);
        return;
    }
    Level& F = levels_[0];
    convert(F.n, r, F.b32.data(), stream);
    const float* x = cycle32(0, F.x32.data(), F.b32.data(), stream);
    convert(F.n, x, w, stream);
}


void StructuredMg::kcycle
(
    const std::size_t level,
    scalar* x,
    const scalar* b,
    cudaStream_t stream
)
{
    Level& L = levels_[level];
    const LevelPtrs P = ptrs(L, symmetric_);
    const label n = L.n;
    scalar* c1 = L.kWork.data();
    scalar* c2 = c1 + n;
    scalar* v1 = c2 + n;
    scalar* v2 = v1 + n;
    scalar* r2 = v2 + n;
    scalar* s = L.kScalars.data();

    cycle(level, c1, b, stream);
    levelAmul(P, c1, v1, stream);
    reductions_.sumProdTo(c1, v1, n, s, stream);
    reductions_.sumProdTo(c1, b, n, s + 1, stream);
    kResidual(n, b, v1, s, r2, stream);

    cycle(level, c2, r2, stream);
    levelAmul(P, c2, v2, stream);
    reductions_.sumProdTo(c2, v1, n, s + 2, stream);
    reductions_.sumProdTo(c2, v2, n, s + 3, stream);
    reductions_.sumProdTo(c2, r2, n, s + 4, stream);
    kCombine(n, c1, c2, s, x, stream);
}


void StructuredMg::apply(const scalar* r, scalar* w, cudaStream_t stream)
{
    // (The legacy default stream cannot be captured)
    if (!useGraph_ || nK_ > 0 || stream == nullptr)
    {
        applyDirect(r, w, stream);
        return;
    }

    // The kernels' arguments are fixed at capture: the vectors, the
    // finest level's diagonal (the system's) and lower coefficients, the
    // sweep counts and the coarse correction factor. The levels' own
    // buffers never move after construction.
    const Level& F = levels_[0];
    GraphKey key;
    key.r = r;
    key.w = w;
    key.D = F.D;
    key.l = F.l.data();
    key.symmetric = symmetric_;
    key.fp32 = fp32_;
    key.nPre = nPre_;
    key.nPost = nPost_;
    key.scale = scale_;
    key.stream = stream;

    if (!graphExec_ || !(key == graphKey_))
    {
        cudaGraph_t graph = nullptr;
        GPUFV_CUDA_CHECK
        (
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)
        );
        try
        {
            applyDirect(r, w, stream);
        }
        catch (...)
        {
            cudaStreamEndCapture(stream, &graph);
            if (graph)
            {
                cudaGraphDestroy(graph);
            }
            throw;
        }
        GPUFV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        if (graphExec_)
        {
            cudaGraphExecDestroy(graphExec_);
            graphExec_ = nullptr;
        }
        const cudaError_t err = cudaGraphInstantiate(&graphExec_, graph, 0);
        cudaGraphDestroy(graph);
        GPUFV_CUDA_CHECK(err);
        graphKey_ = key;
    }
    GPUFV_CUDA_CHECK(cudaGraphLaunch(graphExec_, stream));
}


void StructuredMg::Amul
(
    const scalar* x,
    scalar* v,
    cudaStream_t stream
) const
{
    levelAmul(ptrs(levels_[0], symmetric_), x, v, stream);
}


StructuredMg& StructuredMgCache::get(const std::string& field, const label n[3])
{
    std::unique_ptr<StructuredMg>& p = map_[field];
    if (!p)
    {
        p = std::make_unique<StructuredMg>(n);
    }
    return *p;
}

} // namespace linsolve
} // namespace gpufv
