// Internal interface of the finite-volume operators.
//
// Plain C++ declarations of the kernel launchers (implemented in the .cu
// files of this directory), so the engine can call them. All arrays are
// device pointers in component-major layout: component d of item i is at
// [d*n + i], with n = nCells (vol internal), nInternalFaces (surface
// internal) or nBoundaryFaces (boundary values, both kinds of field).
// Tensors have 9 components, row-major (xx, xy, xz, yx, ...).
//
// Summation orders follow OpenFOAM's face loops: every cell gathers its
// faces in ascending face order, which is the order in which OpenFOAM's
// owner/neighbour loops followed by the patch loops visit them.

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "bc/BoundarySet.hpp"
#include "device/DeviceBuffer.hpp"
#include "fv/Schemes.hpp"
#include "mesh/UnstructuredMesh.hpp"

namespace gpufv
{
namespace fv
{

// * * * * * * * * * * * * * * * * Field views  * * * * * * * * * * * * * * //

//- A vol field given to an operator
struct VolIn
{
    const scalar* in = nullptr;
    const scalar* bnd = nullptr;
    int nCmpt = 1;
    BcPtrs bc;      //!< its boundary conditions
};

//- A surface field given to an operator
struct SurfIn
{
    const scalar* in = nullptr;
    const scalar* bnd = nullptr;
    int nCmpt = 1;
};

struct VolOut
{
    scalar* in = nullptr;
    scalar* bnd = nullptr;
};

struct SurfOut
{
    scalar* in = nullptr;
    scalar* bnd = nullptr;
};


// * * * * * * * * * * * * * * * * Scratch memory  * * * * * * * * * * * * * //

//- Reusable device scratch buffers. Buffers are released when their handle
//  goes out of scope; since all work is ordered on one stream, a released
//  buffer can be reused by the next operator immediately. Allocation only
//  happens while the pool grows, so a repeated sequence of operators
//  allocates nothing after its first execution.
class ScratchPool
{
    struct Slot
    {
        DeviceBuffer<scalar> buf;
        bool busy = false;
    };

    std::vector<std::unique_ptr<Slot>> slots_;

public:

    class Handle
    {
        Slot* slot_ = nullptr;

    public:

        Handle() = default;

        explicit Handle(Slot* slot)
        :
            slot_(slot)
        {}

        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;

        Handle(Handle&& h) noexcept
        :
            slot_(h.slot_)
        {
            h.slot_ = nullptr;
        }

        Handle& operator=(Handle&& h) noexcept
        {
            if (this != &h)
            {
                if (slot_)
                {
                    slot_->busy = false;
                }
                slot_ = h.slot_;
                h.slot_ = nullptr;
            }
            return *this;
        }

        ~Handle()
        {
            if (slot_)
            {
                slot_->busy = false;
            }
        }

        scalar* data() const
        {
            return slot_ ? slot_->buf.data() : nullptr;
        }
    };

    //- A buffer of at least n scalars
    Handle acquire(const std::size_t n)
    {
        const DeviceBucketScope bucketScope(DeviceBucket::scratch);
        Slot* best = nullptr;
        for (const std::unique_ptr<Slot>& s : slots_)
        {
            if
            (
                !s->busy
             && s->buf.size() >= n
             && (!best || s->buf.size() < best->buf.size())
            )
            {
                best = s.get();
            }
        }
        if (!best)
        {
            for (const std::unique_ptr<Slot>& s : slots_)
            {
                if (!s->busy)
                {
                    best = s.get();
                    break;
                }
            }
            if (!best)
            {
                slots_.push_back(std::make_unique<Slot>());
                best = slots_.back().get();
            }
            best->buf.resize(n ? n : 1);
        }
        best->busy = true;
        return Handle(best);
    }
};


// * * * * * * * * * * * * * * Interpolation  * * * * * * * * * * * * * * * //

//- Weights of an upwind-type scheme (upwind: pos0(flux); vanLeer:
//  limiter*w + (1 - limiter)*pos0(flux), with gradVf the Gauss gradient of
//  the (scalar) field for the limiter)
void schemeWeights
(
    const MeshPtrs& mesh,
    const InterpScheme& scheme,
    const SurfIn& flux,
    const VolIn& vf,
    const scalar* gradVf,
    SurfOut weights,
    cudaStream_t stream
);

//- sf = w*(vP - vN) + vN on internal faces, the boundary values of vf on
//  boundary faces (zero on empty-patch faces). fused: the multiply-add is
//  fused, as in fvc::interpolate; linearInterpolate (fvc::average(vf))
//  is not fused in OpenFOAM's compiled code.
void interpolate
(
    const MeshPtrs& mesh,
    const scalar* wIn,
    const VolIn& vf,
    SurfOut sf,
    cudaStream_t stream,
    bool fused = true
);

//- linearUpwind correction (Cf - C_upwind) & grad(vf)_upwind on internal
//  faces, zero on boundary faces. grad has 3*nCmpt components per cell.
void linearUpwindCorrection
(
    const MeshPtrs& mesh,
    const SurfIn& flux,
    const scalar* grad,
    int nCmpt,
    SurfOut corr,
    cudaStream_t stream
);

//- a += b over internal and boundary faces
void addSurface
(
    const MeshPtrs& mesh,
    SurfOut a,
    const SurfIn& b,
    cudaStream_t stream
);

//- s = v & (w*(vfP - vfN) + vfN) with linear weights, and v_b & vf_b on
//  boundary faces. v is a surface vector given as 3 SoA arrays over all
//  faces (Sf or the non-orthogonal correction vectors); vf has 3 or 9
//  components, the result 1 or 3.
void dotInterpolateLinear
(
    const MeshPtrs& mesh,
    const scalar* vx,
    const scalar* vy,
    const scalar* vz,
    const VolIn& vf,
    SurfOut s,
    cudaStream_t stream
);

//- Operands of interfaceCompressionFlux
struct CompressionFluxArgs
{
    const scalar* alpha = nullptr;   //!< [nCells]
    const scalar* alphaB = nullptr;  //!< [nBoundaryFaces]
    const scalar* grad = nullptr;    //!< [3*nCells] Gauss linear grad(alpha)
    SurfIn phi;                      //!< the face flux
    const scalar* nHatf = nullptr;   //!< internal faces
    scalar cAlpha = 1;
    bool fusedLinear = true;         //!< vff as fma (see interpolate)
    SurfOut result;                  //!< the compressed face values
    SurfOut flux;                    //!< optional (in null: not computed)
    SurfOut corr;                    //!< with flux: flux - base
    SurfIn base;
};

//- interfaceCompression's face values (vanLeer weights, interpolate, the
//  linear vff, the compression term, then max(x, 0), min(x, 1)) in one face
//  pass, each step with the rounding of the separate passes; optionally
//  flux = phi*result (FieldOp::multiply) and corr = flux - base
//  (FieldOp::subtract) on internal and boundary faces
void interfaceCompressionFlux
(
    const MeshPtrs& mesh,
    const CompressionFluxArgs& args,
    cudaStream_t stream
);


// * * * * * * * * * * * * * * * * Gradients  * * * * * * * * * * * * * * * //

//- Gauss linear gradient of a scalar (3 components) or vector (9) field,
//  with OpenFOAM's boundary values (patch-internal plus the normal snGrad
//  correction)
void gaussGrad
(
    const MeshPtrs& mesh,
    const VolIn& vf,
    VolOut grad,
    cudaStream_t stream
);


// * * * * * * * * * * * * * * Surface normal gradient  * * * * * * * * * * //

//- deltaCoeffs*(vN - vP) on internal faces, the patch snGrad() on boundary
//  faces. nonOrth selects the non-orthogonal delta coefficients.
void snGradUncorrected
(
    const MeshPtrs& mesh,
    bool nonOrth,
    const VolIn& vf,
    SurfOut sn,
    cudaStream_t stream
);


// * * * * * * * * * * * * * * * Integration  * * * * * * * * * * * * * * * //

//- out = surfaceIntegrate(scale*ssf), i.e. the sum over the cell faces
//  (+owner, -neighbour, +boundary) divided by V. With scale (a surface
//  scalar), each face value is scale*ssf. With extrapolate, boundary
//  values are set to the owner-cell values.
void surfaceIntegrate
(
    const MeshPtrs& mesh,
    const SurfIn& ssf,
    const SurfIn* scale,
    VolOut out,
    bool extrapolate,
    cudaStream_t stream
);

//- out = surfaceSum(ssf) (internal values only)
void surfaceSum
(
    const MeshPtrs& mesh,
    const SurfIn& ssf,
    scalar* out,
    cudaStream_t stream
);

//- fvc::average(ssf): surfaceSum(magSf*ssf)/surfaceSum(magSf), boundary
//  values of ssf
void average
(
    const MeshPtrs& mesh,
    const SurfIn& ssf,
    VolOut out,
    cudaStream_t stream
);

//- fvc::average(vf) = average(linearInterpolate(vf)) with every product,
//  sum and the division rounded on their own in both core builds, as
//  OpenFOAM's compiled code evaluates them (docs/fma-contraction.md: neither
//  linearInterpolate nor surfaceSum(magSf*ssf) is fused). interpolate(fused
//  = false) and average may be contracted by the release build, which the
//  epsilon1 mask tolerates (a threshold); metal B's surface fraction needs
//  the exact values. sf: scratch for the face values (nInternalFaces +
//  nBoundaryFaces).
void averageVolRounded
(
    const MeshPtrs& mesh,
    const VolIn& vf,
    SurfOut sf,
    VolOut out,
    cudaStream_t stream
);

//- inv(surfaceSum(SfHat*Sf)) per cell (9 components), with OpenFOAM's
//  treatment of empty directions, and SfHat = Sf/magSf of every face
//  ([3*nFaces], component-major): mesh constants of fvc::reconstruct
void reconstructInverse
(
    const MeshPtrs& mesh,
    scalar* invT,
    scalar* sfHat,
    scalar* work,
    cudaStream_t stream
);

//- fvc::reconstruct of a surface scalar field (invT and sfHat from
//  reconstructInverse)
void reconstruct
(
    const MeshPtrs& mesh,
    const scalar* invT,
    const scalar* sfHat,
    const SurfIn& ssf,
    VolOut out,
    cudaStream_t stream
);


// * * * * * * * * * * * * * * * * Time  * * * * * * * * * * * * * * * * * //

//- fvc::ddt: rDeltaT*(vf - vf0), or rDeltaT*(rho*vf - rho0*vf0)
void fvcDdt
(
    const MeshPtrs& mesh,
    scalar rDeltaT,
    const VolIn& vf,
    const VolIn& vf0,
    const VolIn* rho,
    const VolIn* rho0,
    VolOut out,
    cudaStream_t stream
);

//- fvc::ddtCorr(U, phi) of the Euler scheme
void ddtCorr
(
    const MeshPtrs& mesh,
    scalar rDeltaT,
    const VolIn& U0,
    const SurfIn& phi0,
    SurfOut out,
    cudaStream_t stream
);


// * * * * * * * * * * * * * * * * Helpers  * * * * * * * * * * * * * * * * //

//- out = a*b face by face (a surface scalar, b any surface field)
void multiplySurface
(
    const MeshPtrs& mesh,
    const SurfIn& a,
    const SurfIn& b,
    SurfOut out,
    cudaStream_t stream
);

//- correctBoundaryConditions() of an operator result: on constraint
//  patches (symmetry, symmetryPlane) the constraint condition's value, on
//  the other patches the owner-cell value (extrapolatedCalculated) when
//  extrapolate is set, otherwise unchanged (calculated). Empty-patch faces
//  are left unchanged. nCmpt: 1, 3 or 9.
void correctResultBoundary
(
    const MeshPtrs& mesh,
    int nCmpt,
    const scalar* in,
    scalar* bnd,
    bool extrapolate,
    cudaStream_t stream
);

} // namespace fv
} // namespace gpufv
