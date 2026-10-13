// Finite-volume matrix with OpenFOAM's fvMatrix/lduMatrix semantics.
//
// Coefficients are stored per face like OpenFOAM's LDU format: diag per
// cell, lower/upper per internal face, the source per cell and component,
// and the boundary internal/boundary coefficients per boundary face and
// component. The presence flags reproduce lduMatrix's lazily allocated
// lower/upper/diag pointers, so matrix algebra follows the same branches
// (symmetric, asymmetric, diagonal) as OpenFOAM.

#pragma once

#include "fv/Fv.hpp"

namespace gpufv
{
namespace fv
{

class FvMatrix
{
    MeshPtrs mesh_;
    int nCmpt_;

    bool hasDiag_ = false;
    bool hasLower_ = false;
    bool hasUpper_ = false;
    bool hasFaceFluxCorrection_ = false;

    DeviceBuffer<scalar> diag_;      //!< [nCells]
    DeviceBuffer<scalar> lower_;     //!< [nInternalFaces]
    DeviceBuffer<scalar> upper_;     //!< [nInternalFaces]
    DeviceBuffer<scalar> source_;    //!< [nCmpt*nCells]
    DeviceBuffer<scalar> internalCoeffs_;   //!< [nCmpt*nBoundary]
    DeviceBuffer<scalar> boundaryCoeffs_;   //!< [nCmpt*nBoundary]
    DeviceBuffer<scalar> ffcIn_;     //!< [nCmpt*nInternalFaces]
    DeviceBuffer<scalar> ffcBnd_;    //!< [nCmpt*nBoundary]

    //- In serial, OpenFOAM tests lower/upper by allocation and size
    bool lowerSet() const
    {
        return hasLower_ && mesh_.nInternalFaces > 0;
    }

    bool upperSet() const
    {
        return hasUpper_ && mesh_.nInternalFaces > 0;
    }

public:

    //- An empty matrix (no coefficients, zero source and boundary
    //  coefficients), as OpenFOAM's fvMatrix constructor makes
    FvMatrix(const MeshPtrs& mesh, int nCmpt, cudaStream_t stream);

    FvMatrix(const FvMatrix&) = delete;
    FvMatrix& operator=(const FvMatrix&) = delete;

    //- Make the matrix empty again for nCmpt components, keeping the
    //  device buffers (no allocation when the sizes are unchanged)
    void reset(int nCmpt, cudaStream_t stream);

    //- *this = A (a copy, buffers reused when possible)
    void assign(const FvMatrix& A, cudaStream_t stream);

    const MeshPtrs& mesh() const
    {
        return mesh_;
    }

    int nCmpt() const
    {
        return nCmpt_;
    }

    bool hasDiag() const
    {
        return hasDiag_;
    }

    bool hasLower() const
    {
        return hasLower_;
    }

    bool hasUpper() const
    {
        return hasUpper_;
    }

    bool hasFaceFluxCorrection() const
    {
        return hasFaceFluxCorrection_;
    }

    bool symmetric() const
    {
        return !lowerSet() && upperSet();
    }

    bool asymmetric() const
    {
        return lowerSet() && upperSet();
    }

    bool diagonal() const
    {
        return !lowerSet() && !upperSet();
    }


    // lduMatrix access with OpenFOAM's allocation semantics

        //- diag(): allocated (zero) on first non-const access
        scalar* diag(cudaStream_t stream);

        //- upper(): a copy of lower, or zero, on first non-const access
        scalar* upper(cudaStream_t stream);

        //- lower(): a copy of upper, or zero, on first non-const access
        scalar* lower(cudaStream_t stream);

        const scalar* diagC() const
        {
            return diag_.data();
        }

        //- const upper(): the lower coefficients if upper is unallocated
        const scalar* upperC() const
        {
            return hasUpper_ ? upper_.data() : lower_.data();
        }

        //- const lower(): the upper coefficients when symmetric
        const scalar* lowerC() const
        {
            return hasLower_ ? lower_.data() : upper_.data();
        }

        scalar* source()
        {
            return source_.data();
        }

        const scalar* sourceC() const
        {
            return source_.data();
        }

        scalar* internalCoeffs()
        {
            return internalCoeffs_.data();
        }

        const scalar* internalCoeffsC() const
        {
            return internalCoeffs_.data();
        }

        scalar* boundaryCoeffs()
        {
            return boundaryCoeffs_.data();
        }

        const scalar* boundaryCoeffsC() const
        {
            return boundaryCoeffs_.data();
        }

        //- The face-flux correction, allocated (zero) on first access
        SurfOut faceFluxCorrection(cudaStream_t stream);

        SurfIn faceFluxCorrectionC() const
        {
            SurfIn s;
            s.in = ffcIn_.data();
            s.bnd = ffcBnd_.data();
            s.nCmpt = nCmpt_;
            return s;
        }


    // Algebra (fvMatrix operators)

        //- lduMatrix::negSumDiag()
        void negSumDiag(cudaStream_t stream);

        //- *this += A, or *this -= A
        void add(const FvMatrix& A, bool subtract, cudaStream_t stream);

        void negate(cudaStream_t stream);

        //- plus: source -= V*su (fvm + su); otherwise source += V*su
        //  (fvm == su, fvm - su). su has nCmpt components per cell.
        void addSource(const scalar* su, bool plus, cudaStream_t stream);


    // Operations

        //- fvMatrix::relax(alpha) with psi the internal values of the
        //  solved-for field
        void relax(scalar alpha, const scalar* psi, cudaStream_t stream);

        //- fvMatrix::setReference for a scalar matrix
        void setReference(label cell, scalar value, cudaStream_t stream);

        //- A() = D()/V with extrapolated boundary values
        void A(VolOut out, cudaStream_t stream) const;

        //- H() of the field psi, with OpenFOAM's validComponents zeroing
        void H
        (
            const scalar* psi,
            const label* solutionD,
            VolOut out,
            cudaStream_t stream
        ) const;

        //- H1()
        void H1(VolOut out, cudaStream_t stream) const;

        //- flux() of the field psi (internal values psi)
        void flux(const scalar* psi, SurfOut out, cudaStream_t stream) const;
};


// * * * * * * * * * * * * * * Implicit operators * * * * * * * * * * * * * //

//- Density of fvm::ddt: none, uniform (value) or a vol field with its old
//  time (rho0 = rho when the field keeps no old time)
struct DdtCoeff
{
    enum class Kind
    {
        none,
        uniform,
        field
    };

    Kind kind = Kind::none;
    scalar value = 1;
    const scalar* rho = nullptr;
    const scalar* rho0 = nullptr;
};

//- fvm::ddt (Euler) into an empty matrix: diag = rDeltaT*[rho]*V,
//  source = rDeltaT*[rho0]*vf0*V
void fvmDdt
(
    FvMatrix& M,
    scalar rDeltaT,
    const scalar* vf0,
    const DdtCoeff& rho,
    cudaStream_t stream
);

//- fvm::laplacian(gamma, vf) (Gauss linear, corrected or uncorrected) into
//  an empty matrix. gamma is the face coefficient (the caller interpolates
//  a vol coefficient); with gamma.in null the coefficient is gammaValue.
//  With fluxRequired, the non-orthogonal correction is stored as the
//  face-flux correction.
void fvmLaplacian
(
    FvMatrix& M,
    const SurfIn& gamma,
    scalar gammaValue,
    bool corrected,
    bool fluxRequired,
    const VolIn& vf,
    ScratchPool& pool,
    cudaStream_t stream,
    const VolIn* grad = nullptr
);

//- fvm::div(phi, vf) (Gauss with the interpolation scheme) into an empty
//  matrix. linearUpwind adds its explicit correction to the source (and
//  stores it as the face-flux correction with fluxRequired). grad, if
//  given, is the Gauss linear gradient of vf (gaussGrad), which limited and
//  corrected schemes use; otherwise it is computed.
void fvmDiv
(
    FvMatrix& M,
    const SurfIn& phi,
    const InterpScheme& scheme,
    bool fluxRequired,
    const VolIn& vf,
    ScratchPool& pool,
    cudaStream_t stream,
    const VolIn* grad = nullptr
);

//- fvm::Sp: diag += V*sp (sp null: the uniform value spValue)
void fvmSp
(
    FvMatrix& M,
    const scalar* sp,
    scalar spValue,
    cudaStream_t stream
);

//- fvm::Su: source -= V*su (su with nCmpt components per cell)
void fvmSu(FvMatrix& M, const scalar* su, cudaStream_t stream);

//- fvm::SuSp: diag += V*max(s, 0), source -= V*min(s, 0)*psi
void fvmSuSp
(
    FvMatrix& M,
    const scalar* s,
    const scalar* psi,
    cudaStream_t stream
);

} // namespace fv
} // namespace gpufv
