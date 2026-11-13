// fvMatrix algebra and derived fields (fvMatrix.C, fvScalarMatrix.C,
// lduMatrix*.C of OpenFOAM-13), with OpenFOAM's operation order.
//
// OpenFOAM's face loops (for each face: owner -= ..., neighbour -= ...;
// then for each patch face: faceCell += ...) are evaluated as per-cell
// gathers over the cell's faces in ascending face order, which applies the
// same operations to each cell in the same order.

#include "fv/FvMatrix.hpp"

#include "device/Cuda.hpp"
#include "fv/FvMath.cuh"
#include "mesh/CellFaces.cuh"
#include "mesh/FaceLoops.cuh"

namespace gpufv
{
namespace fv
{

namespace
{

void copyDevice
(
    scalar* dst,
    const scalar* src,
    const std::size_t n,
    cudaStream_t stream
)
{
    if (n)
    {
        GPUFV_CUDA_CHECK
        (
            cudaMemcpyAsync
            (
                dst, src, n*sizeof(scalar), cudaMemcpyDeviceToDevice, stream
            )
        );
    }
}


//- Resize to n and zero
void zeroBuffer(DeviceBuffer<scalar>& b, const std::size_t n, cudaStream_t stream)
{
    const DeviceBucketScope bucketScope(DeviceBucket::matrices);
    b.resize(n);
    b.setZero(stream);
}


//- Resize to the size of src and copy
void copyBuffer
(
    DeviceBuffer<scalar>& dst,
    const DeviceBuffer<scalar>& src,
    cudaStream_t stream
)
{
    const DeviceBucketScope bucketScope(DeviceBucket::matrices);
    dst.resize(src.size());
    copyDevice(dst.data(), src.data(), src.size(), stream);
}


//- a = a + b, or a = a - b
void addArrays
(
    scalar* a,
    const scalar* b,
    const label n,
    const bool subtract,
    cudaStream_t stream
)
{
    if (subtract)
    {
        parallelFor
        (
            n,
            [=] __device__ (const label i) { a[i] = a[i] - b[i]; },
            stream
        );
    }
    else
    {
        parallelFor
        (
            n,
            [=] __device__ (const label i) { a[i] = a[i] + b[i]; },
            stream
        );
    }
}


//- a = b, or a = -b
void assignArray
(
    scalar* a,
    const scalar* b,
    const label n,
    const bool negate,
    cudaStream_t stream
)
{
    if (negate)
    {
        parallelFor
        (
            n,
            [=] __device__ (const label i) { a[i] = -b[i]; },
            stream
        );
    }
    else
    {
        copyDevice(a, b, n, stream);
    }
}


void negateArray(scalar* a, const label n, cudaStream_t stream)
{
    parallelFor
    (
        n,
        [=] __device__ (const label i) { a[i] = -a[i]; },
        stream
    );
}


[[noreturn]] void badComponents(const char* where, const int n)
{
    throw Error
    (
        ErrorCode::unsupported,
        std::string(where) + ": matrices of " + std::to_string(n)
      + "-component fields are not supported"
    );
}


//- relax(alpha) for N components
template<int N>
void relaxN
(
    const MeshPtrs m,
    const scalar alpha,
    const bool offDiag,
    scalar* D,
    scalar* S,
    const scalar* L,
    const scalar* U,
    const scalar* ic,
    const scalar* psi,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            // D0 = D
            const scalar D0 = D[c];
            scalar d = D0;

            // sumMagOffDiag: neighbour += mag(Lower), owner += mag(Upper)
            scalar sumOff = 0.0;
            if (offDiag)
            {
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label)
                {
                    if (f < nI)
                    {
                        sumOff += ofMag(own ? U[f] : L[f]);
                    }
                });
            }

            // Non-coupled boundaries: D += cmptMax(cmptMag(iCoeffs))
            forEachCellFace(m, c, [&](const label f)
            {
                if (f >= nI)
                {
                    const label b = f - nI;
                    scalar icb[N];
                    for (int j = 0; j < N; j++)
                    {
                        icb[j] = ic[j*nB + b];
                    }
                    d += cmptMaxMag<N>(icb);
                }
            });

            // D = max(mag(D), sumOff); D /= alpha
            d = ofMax(ofMag(d), sumOff);
            d /= alpha;

            // D -= cmptMin(iCoeffs)
            forEachCellFace(m, c, [&](const label f)
            {
                if (f >= nI)
                {
                    const label b = f - nI;
                    scalar icb[N];
                    for (int j = 0; j < N; j++)
                    {
                        icb[j] = ic[j*nB + b];
                    }
                    d -= cmptMin<N>(icb);
                }
            });

            D[c] = d;

            // S += (D - D0)*psi: the product is a separate field in
            // OpenFOAM, so it is rounded before the sum (no FMA)
            const scalar dD = d - D0;
            for (int j = 0; j < N; j++)
            {
                S[j*nC + c] += __dmul_rn(dD, psi[j*nC + c]);
            }
        },
        stream
    );
}


//- A() internal values for N components
template<int N>
void AN
(
    const MeshPtrs m,
    const scalar* D,
    const scalar* ic,
    scalar* out,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            // D() = diag + cmptAv(internalCoeffs) over the boundary faces
            scalar d = D[c];
            forEachCellFace(m, c, [&](const label f)
            {
                if (f >= nI)
                {
                    const label b = f - nI;
                    scalar icb[N];
                    for (int j = 0; j < N; j++)
                    {
                        icb[j] = ic[j*nB + b];
                    }
                    d += cmptAv<N>(icb);
                }
            });
            out[c] = d/m.V[c];
        },
        stream
    );
}


//- H() internal values for N components
template<int N>
void HN
(
    const MeshPtrs m,
    const bool offDiag,
    const scalar* L,
    const scalar* U,
    const scalar* S,
    const scalar* ic,
    const scalar* bc,
    const scalar* psi,
    scalar* out,
    cudaStream_t stream
)
{
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;

    parallelFor
    (
        nC,
        [=] __device__ (const label c)
        {
            for (int j = 0; j < N; j++)
            {
                // lduMatrix::H(psi): neighbour -= lower*psi[owner],
                // owner -= upper*psi[neighbour]. OpenFOAM's compiled code
                // fuses these for scalars but not for vectors.
                scalar lduH = 0;
                if (offDiag)
                {
                    forEachCellFaceNb
                    (
                        m, c,
                        [&](const label f, const bool own, const label nb)
                    {
                        if (f >= nI)
                        {
                            return;
                        }
                        const scalar a = own ? U[f] : L[f];
                        const scalar p = psi[j*nC + nb];
                        if (N == 1)
                        {
                            lduH = fmaOF(-a, p, lduH);
                        }
                        else
                        {
                            lduH -= a*p;
                        }
                    });
                }

                scalar h;
                if (N == 1)
                {
                    // fvScalarMatrix::H(): lduH + source
                    h = lduH + S[c];
                }
                else
                {
                    // boundaryDiagCmpt = -(sum of internalCoeffs[j]) +
                    // sum of cmptAv(internalCoeffs)
                    scalar bd = 0.0;
                    forEachCellFace(m, c, [&](const label f)
                    {
                        if (f >= nI)
                        {
                            bd += ic[j*nB + (f - nI)];
                        }
                    });
                    bd = -bd;
                    forEachCellFace(m, c, [&](const label f)
                    {
                        if (f >= nI)
                        {
                            const label b = f - nI;
                            scalar icb[N];
                            for (int i = 0; i < N; i++)
                            {
                                icb[i] = ic[i*nB + b];
                            }
                            bd += cmptAv<N>(icb);
                        }
                    });

                    h = bd*psi[j*nC + c];
                    h += lduH + S[j*nC + c];
                }

                // addBoundarySource
                forEachCellFace(m, c, [&](const label f)
                {
                    if (f >= nI)
                    {
                        h += bc[j*nB + (f - nI)];
                    }
                });

                out[j*nC + c] = h/m.V[c];
            }
        },
        stream
    );
}

} // namespace


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * //

FvMatrix::FvMatrix
(
    const MeshPtrs& mesh,
    const int nCmpt,
    cudaStream_t stream
)
:
    mesh_(mesh),
    nCmpt_(nCmpt)
{
    reset(nCmpt, stream);
}


void FvMatrix::reset(const int nCmpt, cudaStream_t stream)
{
    if (nCmpt != 1 && nCmpt != 3)
    {
        badComponents("FvMatrix", nCmpt);
    }

    nCmpt_ = nCmpt;
    hasDiag_ = false;
    hasLower_ = false;
    hasUpper_ = false;
    hasFaceFluxCorrection_ = false;

    zeroBuffer(source_, std::size_t(nCmpt_)*mesh_.nCells, stream);
    zeroBuffer(internalCoeffs_, std::size_t(nCmpt_)*mesh_.nBoundaryFaces, stream);
    zeroBuffer(boundaryCoeffs_, std::size_t(nCmpt_)*mesh_.nBoundaryFaces, stream);
}


void FvMatrix::assign(const FvMatrix& A, cudaStream_t stream)
{
    if (&A == this)
    {
        return;
    }

    nCmpt_ = A.nCmpt_;
    hasDiag_ = A.hasDiag_;
    hasLower_ = A.hasLower_;
    hasUpper_ = A.hasUpper_;
    hasFaceFluxCorrection_ = A.hasFaceFluxCorrection_;

    if (hasDiag_)
    {
        copyBuffer(diag_, A.diag_, stream);
    }
    if (hasLower_)
    {
        copyBuffer(lower_, A.lower_, stream);
    }
    if (hasUpper_)
    {
        copyBuffer(upper_, A.upper_, stream);
    }
    copyBuffer(source_, A.source_, stream);
    copyBuffer(internalCoeffs_, A.internalCoeffs_, stream);
    copyBuffer(boundaryCoeffs_, A.boundaryCoeffs_, stream);
    if (hasFaceFluxCorrection_)
    {
        copyBuffer(ffcIn_, A.ffcIn_, stream);
        copyBuffer(ffcBnd_, A.ffcBnd_, stream);
    }
}


// * * * * * * * * * * * * * * * Coefficient access  * * * * * * * * * * * //

scalar* FvMatrix::diag(cudaStream_t stream)
{
    if (!hasDiag_)
    {
        zeroBuffer(diag_, mesh_.nCells, stream);
        hasDiag_ = true;
    }
    return diag_.data();
}


scalar* FvMatrix::upper(cudaStream_t stream)
{
    if (!hasUpper_)
    {
        if (hasLower_)
        {
            copyBuffer(upper_, lower_, stream);
        }
        else
        {
            zeroBuffer(upper_, mesh_.nInternalFaces, stream);
        }
        hasUpper_ = true;
    }
    return upper_.data();
}


scalar* FvMatrix::lower(cudaStream_t stream)
{
    if (!hasLower_)
    {
        if (hasUpper_)
        {
            copyBuffer(lower_, upper_, stream);
        }
        else
        {
            zeroBuffer(lower_, mesh_.nInternalFaces, stream);
        }
        hasLower_ = true;
    }
    return lower_.data();
}


SurfOut FvMatrix::faceFluxCorrection(cudaStream_t stream)
{
    if (!hasFaceFluxCorrection_)
    {
        zeroBuffer(ffcIn_, std::size_t(nCmpt_)*mesh_.nInternalFaces, stream);
        zeroBuffer(ffcBnd_, std::size_t(nCmpt_)*mesh_.nBoundaryFaces, stream);
        hasFaceFluxCorrection_ = true;
    }
    SurfOut s;
    s.in = ffcIn_.data();
    s.bnd = ffcBnd_.data();
    return s;
}


// * * * * * * * * * * * * * * * * * Algebra  * * * * * * * * * * * * * * * //

void FvMatrix::negSumDiag(cudaStream_t stream)
{
    if (!hasLower_ && !hasUpper_)
    {
        return;
    }

    const MeshPtrs m = mesh_;
    const label nI = m.nInternalFaces;
    const scalar* L = lowerC();
    const scalar* U = upperC();
    scalar* D = diag(stream);

    // Diag[l] -= Lower, Diag[u] -= Upper
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar d = D[c];
            forEachCellFaceNb
            (
                m, c,
                [&](const label f, const bool own, const label)
            {
                if (f < nI)
                {
                    d -= own ? L[f] : U[f];
                }
            });
            D[c] = d;
        },
        stream
    );
}


void FvMatrix::add
(
    const FvMatrix& A,
    const bool subtract,
    cudaStream_t stream
)
{
    if (&A == this)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "fvMatrix: adding a matrix to itself"
        );
    }
    if (A.nCmpt_ != nCmpt_)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "fvMatrix: incompatible matrices (different field types)"
        );
    }

    const label nC = mesh_.nCells;
    const label nI = mesh_.nInternalFaces;
    const label nB = mesh_.nBoundaryFaces;

    // lduMatrix::operator+= / operator-=
    if (A.hasDiag_)
    {
        addArrays(diag(stream), A.diag_.data(), nC, subtract, stream);
    }

    if (symmetric() && A.symmetric())
    {
        addArrays(upper(stream), A.upperC(), nI, subtract, stream);
    }
    else if (symmetric() && A.asymmetric())
    {
        if (hasUpper_)
        {
            lower(stream);
        }
        else
        {
            upper(stream);
        }
        addArrays(upper(stream), A.upperC(), nI, subtract, stream);
        addArrays(lower(stream), A.lowerC(), nI, subtract, stream);
    }
    else if (asymmetric() && A.symmetric())
    {
        const scalar* a = A.hasUpper_ ? A.upper_.data() : A.lower_.data();
        addArrays(lower(stream), a, nI, subtract, stream);
        addArrays(upper(stream), a, nI, subtract, stream);
    }
    else if (asymmetric() && A.asymmetric())
    {
        addArrays(lower(stream), A.lowerC(), nI, subtract, stream);
        addArrays(upper(stream), A.upperC(), nI, subtract, stream);
    }
    else if (diagonal())
    {
        if (A.hasUpper_)
        {
            assignArray(upper(stream), A.upper_.data(), nI, subtract, stream);
        }
        if (A.hasLower_)
        {
            assignArray(lower(stream), A.lower_.data(), nI, subtract, stream);
        }
    }
    // A diagonal (or another combination): off-diagonals unchanged

    // fvMatrix: source, boundary coefficients, face-flux correction
    addArrays(source_.data(), A.source_.data(), nCmpt_*nC, subtract, stream);
    addArrays
    (
        internalCoeffs_.data(), A.internalCoeffs_.data(), nCmpt_*nB,
        subtract, stream
    );
    addArrays
    (
        boundaryCoeffs_.data(), A.boundaryCoeffs_.data(), nCmpt_*nB,
        subtract, stream
    );

    if (hasFaceFluxCorrection_ && A.hasFaceFluxCorrection_)
    {
        addArrays(ffcIn_.data(), A.ffcIn_.data(), nCmpt_*nI, subtract, stream);
        addArrays(ffcBnd_.data(), A.ffcBnd_.data(), nCmpt_*nB, subtract, stream);
    }
    else if (A.hasFaceFluxCorrection_)
    {
        const SurfOut ffc = faceFluxCorrection(stream);
        assignArray(ffc.in, A.ffcIn_.data(), nCmpt_*nI, subtract, stream);
        assignArray(ffc.bnd, A.ffcBnd_.data(), nCmpt_*nB, subtract, stream);
    }
}


void FvMatrix::negate(cudaStream_t stream)
{
    const label nC = mesh_.nCells;
    const label nI = mesh_.nInternalFaces;
    const label nB = mesh_.nBoundaryFaces;

    if (hasLower_)
    {
        negateArray(lower_.data(), nI, stream);
    }
    if (hasUpper_)
    {
        negateArray(upper_.data(), nI, stream);
    }
    if (hasDiag_)
    {
        negateArray(diag_.data(), nC, stream);
    }
    negateArray(source_.data(), nCmpt_*nC, stream);
    negateArray(internalCoeffs_.data(), nCmpt_*nB, stream);
    negateArray(boundaryCoeffs_.data(), nCmpt_*nB, stream);
    if (hasFaceFluxCorrection_)
    {
        negateArray(ffcIn_.data(), nCmpt_*nI, stream);
        negateArray(ffcBnd_.data(), nCmpt_*nB, stream);
    }
}


void FvMatrix::addSource
(
    const scalar* su,
    const bool plus,
    cudaStream_t stream
)
{
    const MeshPtrs m = mesh_;
    const label nC = m.nCells;
    scalar* S = source_.data();

    if (plus)
    {
        // source() -= V*su
        parallelFor
        (
            nCmpt_*nC,
            [=] __device__ (const label i)
            {
                // V*su is a separate field in OpenFOAM: no FMA
                S[i] = S[i] - __dmul_rn(m.V[i % nC], su[i]);
            },
            stream
        );
    }
    else
    {
        // source() += V*su
        parallelFor
        (
            nCmpt_*nC,
            [=] __device__ (const label i)
            {
                S[i] = S[i] + __dmul_rn(m.V[i % nC], su[i]);
            },
            stream
        );
    }
}


// * * * * * * * * * * * * * * * * Operations  * * * * * * * * * * * * * * //

void FvMatrix::relax
(
    const scalar alpha,
    const scalar* psi,
    cudaStream_t stream
)
{
    if (alpha <= 0)
    {
        return;
    }

    const bool offDiag = hasLower_ || hasUpper_;
    scalar* D = diag(stream);
    const scalar* L = offDiag ? lowerC() : nullptr;
    const scalar* U = offDiag ? upperC() : nullptr;

    switch (nCmpt_)
    {
        case 1:
            relaxN<1>
            (
                mesh_, alpha, offDiag, D, source_.data(), L, U,
                internalCoeffs_.data(), psi, stream
            );
            break;
        case 3:
            relaxN<3>
            (
                mesh_, alpha, offDiag, D, source_.data(), L, U,
                internalCoeffs_.data(), psi, stream
            );
            break;
        default:
            badComponents("relax", nCmpt_);
    }
}


void FvMatrix::setReference
(
    const label cell,
    const scalar value,
    cudaStream_t stream
)
{
    if (nCmpt_ != 1)
    {
        throw Error
        (
            ErrorCode::unsupported,
            "setReference is implemented for scalar matrices"
        );
    }
    if (cell < 0)
    {
        return;
    }
    if (cell >= mesh_.nCells)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "setReference: cell " + std::to_string(cell) + " out of range"
        );
    }

    scalar* D = diag(stream);
    scalar* S = source_.data();

    // source()[celli] += diag()[celli]*value (fused);
    // diag()[celli] += diag()[celli]
    parallelFor
    (
        1,
        [=] __device__ (const label)
        {
            S[cell] = fmaOF(D[cell], value, S[cell]);
            D[cell] += D[cell];
        },
        stream
    );
}


void FvMatrix::A(VolOut out, cudaStream_t stream) const
{
    if (!hasDiag_)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "fvMatrix::A(): diagPtr_ unallocated"
        );
    }

    switch (nCmpt_)
    {
        case 1:
            AN<1>(mesh_, diag_.data(), internalCoeffs_.data(), out.in, stream);
            break;
        case 3:
            AN<3>(mesh_, diag_.data(), internalCoeffs_.data(), out.in, stream);
            break;
        default:
            badComponents("A", nCmpt_);
    }
    correctResultBoundary(mesh_, 1, out.in, out.bnd, true, stream);
}


void FvMatrix::H
(
    const scalar* psi,
    const label* solutionD,
    VolOut out,
    cudaStream_t stream
) const
{
    const bool offDiag = hasLower_ || hasUpper_;
    const scalar* L = offDiag ? lowerC() : nullptr;
    const scalar* U = offDiag ? upperC() : nullptr;

    switch (nCmpt_)
    {
        case 1:
            HN<1>
            (
                mesh_, offDiag, L, U, source_.data(), internalCoeffs_.data(),
                boundaryCoeffs_.data(), psi, out.in, stream
            );
            break;
        case 3:
            HN<3>
            (
                mesh_, offDiag, L, U, source_.data(), internalCoeffs_.data(),
                boundaryCoeffs_.data(), psi, out.in, stream
            );
            break;
        default:
            badComponents("H", nCmpt_);
    }
    correctResultBoundary(mesh_, nCmpt_, out.in, out.bnd, true, stream);

    // Components of empty directions are zero (vector fields only)
    if (nCmpt_ == 3)
    {
        const label nC = mesh_.nCells;
        const label nB = mesh_.nBoundaryFaces;
        for (int d = 0; d < 3; d++)
        {
            if (solutionD[d] == -1)
            {
                scalar* in = out.in + std::size_t(d)*nC;
                scalar* bnd = out.bnd + std::size_t(d)*nB;
                parallelFor
                (
                    nC,
                    [=] __device__ (const label c) { in[c] = 0; },
                    stream
                );
                parallelFor
                (
                    nB,
                    [=] __device__ (const label b) { bnd[b] = 0; },
                    stream
                );
            }
        }
    }
}


void FvMatrix::H1(VolOut out, cudaStream_t stream) const
{
    const MeshPtrs m = mesh_;
    const label nI = m.nInternalFaces;
    const bool offDiag = hasLower_ || hasUpper_;
    const scalar* L = offDiag ? lowerC() : nullptr;
    const scalar* U = offDiag ? upperC() : nullptr;
    scalar* o = out.in;

    // lduMatrix::H1(): neighbour -= lower, owner -= upper; then /V
    parallelFor
    (
        m.nCells,
        [=] __device__ (const label c)
        {
            scalar h = 0.0;
            if (offDiag)
            {
                forEachCellFaceNb
                (
                    m, c,
                    [&](const label f, const bool own, const label)
                {
                    if (f < nI)
                    {
                        h -= own ? U[f] : L[f];
                    }
                });
            }
            o[c] = h/m.V[c];
        },
        stream
    );
    correctResultBoundary(m, 1, out.in, out.bnd, true, stream);
}


void FvMatrix::flux
(
    const scalar* psi,
    SurfOut out,
    cudaStream_t stream
) const
{
    if (!hasLower_ && !hasUpper_)
    {
        throw Error
        (
            ErrorCode::invalidArgument,
            "fvMatrix::flux(): cannot calculate faceH, the matrix does not"
            " have any off-diagonal coefficients"
        );
    }

    const MeshPtrs m = mesh_;
    const int nc = nCmpt_;
    const label nI = m.nInternalFaces;
    const label nC = m.nCells;
    const label nB = m.nBoundaryFaces;
    const scalar* L = lowerC();
    const scalar* U = upperC();
    const scalar* ic = internalCoeffs_.data();
    const scalar* bc = boundaryCoeffs_.data();

    // faceH: Upper*psi[u] - Lower*psi[l] (not fused in OpenFOAM's code)
    parallelForInternalFaces
    (
        m,
        [=] __device__ (const label f, const label P, const label Nb)
        {
            for (int d = 0; d < nc; d++)
            {
                out.in[d*nI + f] =
                    U[f]*psi[d*nC + Nb]
                  - L[f]*psi[d*nC + P];
            }
        },
        stream
    );

    // Boundary: cmptMultiply(internalCoeffs, patchInternalField)
    // - boundaryCoeffs
    parallelFor
    (
        nc*nB,
        [=] __device__ (const label i)
        {
            const label b = i % nB;
            const label d = i / nB;
            out.bnd[i] =
                m.boundaryFaceEmpty[b]
              ? 0
              : ic[i]*psi[d*nC + m.owner[nI + b]] - bc[i];
        },
        stream
    );

    if (hasFaceFluxCorrection_)
    {
        addSurface(m, out, faceFluxCorrectionC(), stream);
    }
}

} // namespace fv
} // namespace gpufv
